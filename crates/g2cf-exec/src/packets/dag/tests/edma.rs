// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

fn copy(a: usize, b: usize, after: Vec<usize>) -> Node {
    Node {
        op: Operation::Edma(
            EdmaTransfer::linear(matrix(a), matrix(b), 8192, Element::Bf16).unwrap(),
        ),
        after,
    }
}

#[test]
fn linear_ranks_cover_each_byte_once_and_empty_ranks_still_signal() {
    let sram = Arena::sram(crate::arena::SRAM_BYTES).unwrap().backing();
    for n in [1u32, 4, 5, 6, 7, 64, 127, 128] {
        let t = EdmaTransfer::linear(matrix(1), sram, n * 128, Element::U8).unwrap();
        assert_eq!(t.bytes(), u64::from(n) * 128);
        let nodes = [Node {
            op: Operation::Edma(t),
            after: vec![],
        }];
        let d = Dag::new(&nodes, &[data(), sram], commands(), &[], &pool()).unwrap();
        assert_eq!(d.increments(), 1);
        assert_eq!(d.edma_counter(), 5);
        let issued = d.edma_issues().unwrap();
        assert_eq!(issued.len(), n.min(5) as usize);
        assert_eq!(issued.iter().map(|i| i.bytes).sum::<u32>(), n * 128);
        assert_eq!(d.counters(), [0, 0]);
        assert_eq!(d.configuration().len(), 28);
        assert_eq!(d.dispatch_nodes(0), Some([0].as_slice()));
        let Dispatch::Single(job, 1, 1) = d.dispatches[0] else {
            panic!("expected ranked copy")
        };
        assert_eq!(job.program_bytes, 40);
        let w = words(&d, 0);
        let mut done = 0u64;
        for r in 0..5 {
            let p = &w[10 * r..10 * r + 10];
            if r >= n as usize {
                assert_eq!(p[..6], qman_nop().repeat(3));
            } else {
                let bytes = p[0];
                assert_eq!(bytes, (n / 5 + u32::from((r as u32) < n % 5)) * 128);
                assert_eq!(p[1], 0x8900_0000);
                assert_eq!(
                    u64::from(p[2]) | u64::from(p[3]) << 32,
                    matrix(1).address() + done
                );
                assert_eq!(
                    u64::from(p[4]) | u64::from(p[5]) << 32,
                    sram.address() + done
                );
                done += u64::from(bytes);
            }
            assert_eq!(p[6..], [0x8000_0001, 0xa300_0000, 0xfc50_0808, 0x1000_007f]);
            let base = (job.ecb - BASE as u32) as usize / 4 + (1 + r) * 64;
            assert_eq!(w[base + 2], r as u32 * 40);
        }
        assert_eq!(done, t.bytes());
    }
}

#[test]
fn edma_activity_uses_only_nonpadding_slots_and_requires_matching_source() {
    use crate::trace::{Engine, activity::*};
    use std::time::Duration;
    let t = EdmaTransfer::linear(matrix(0), matrix(1), 128, Element::U8).unwrap();
    let d = build(&[Node {
        op: Operation::Edma(t),
        after: vec![],
    }])
    .unwrap();
    let issues = d.edma_issues().unwrap();
    assert_eq!(issues.len(), 1);
    assert_eq!(d.edma_workers(), 5);
    let expected = [Expected::edma(&issues[0], 7, 45, 1)];
    let manifest = Manifest {
        capture_id: 9,
        groups: &[Engine::Edma],
        expected: &expected,
    };
    let source = Source::Edma { rank: 0 };
    let stream = Stream {
        source,
        integrity: Integrity::Complete,
        first_serial: 2,
        next_serial: 4,
        clock: Some(SourceClock {
            bits: 8,
            hz: 50_000_000,
            at_before: 252,
            at_after: 6,
        }),
    };
    let begin = Event {
        capture_id: 9,
        source,
        serial: 2,
        token: 45,
        fragment: 0,
        edge: Edge::Start,
        raw_tick: 254,
    };
    let end = Event {
        serial: 3,
        edge: Edge::Complete,
        raw_tick: 3,
        ..begin
    };
    let capture = Capture {
        capture_id: 9,
        integrity: Integrity::Complete,
        reference: ReferenceClock {
            before: 1,
            after: 11,
            hz: 50_000_000,
            elapsed: Duration::from_nanos(200),
            tolerance_ppm: 0,
        },
        streams: &[stream],
        events: &[begin, end],
    };
    let report = validate(manifest, capture).unwrap();
    assert_eq!(report.inclusive_ticks(&[Engine::Edma]), Some(5));
    assert_eq!(report.segments[0].work.occurrence, 7);
    assert!(report.idle().is_none());
    assert!(
        validate(
            manifest,
            Capture {
                events: &[begin],
                ..capture
            }
        )
        .is_err()
    );
    let inactive = Source::Edma { rank: 1 };
    assert!(
        validate(
            manifest,
            Capture {
                events: &[
                    Event {
                        source: inactive,
                        ..begin
                    },
                    Event {
                        source: inactive,
                        ..end
                    }
                ],
                streams: &[Stream {
                    source: inactive,
                    ..stream
                }],
                ..capture
            }
        )
        .is_err()
    );
}

#[test]
fn isolated_capture_requires_each_padded_rank_to_be_observed_empty() {
    use crate::trace::{Engine, activity::*};
    use std::time::Duration;

    // Synthetic clock and decoder inputs. The manifest comes from real
    // ranked command images covering each possible active-rank count.
    for lines in 1..=5 {
        let t = EdmaTransfer::linear(matrix(0), matrix(1), lines * 128, Element::U8).unwrap();
        let d = build(&[Node {
            op: Operation::Edma(t),
            after: vec![],
        }])
        .unwrap();
        let issues = d.edma_issues().unwrap();
        let expected: Vec<_> = issues.iter().map(|i| Expected::edma(i, 3, 99, 1)).collect();
        let manifest = Manifest {
            capture_id: 17,
            groups: &[Engine::Edma],
            expected: &expected,
        };
        let mut streams = Vec::new();
        let mut events = Vec::new();
        for rank in 0..5 {
            let source = Source::Edma { rank };
            let first_serial = 10 + u64::from(rank);
            let mut next_serial = first_serial;
            if u32::from(rank) < lines {
                for (edge, raw_tick) in [(Edge::Start, 255), (Edge::Complete, 2)] {
                    events.push(Event {
                        capture_id: 17,
                        source,
                        token: 99,
                        fragment: 0,
                        edge,
                        raw_tick,
                        serial: next_serial,
                    });
                    next_serial += 1;
                }
            }
            streams.push(Stream {
                source,
                first_serial,
                next_serial,
                integrity: Integrity::Complete,
                clock: Some(SourceClock {
                    bits: 8,
                    hz: 50_000_000,
                    at_before: 252,
                    at_after: 6,
                }),
            });
        }
        streams.reverse();
        let capture = Capture {
            capture_id: 17,
            integrity: Integrity::Complete,
            reference: ReferenceClock {
                before: 0,
                after: 10,
                hz: 50_000_000,
                elapsed: Duration::from_nanos(200),
                tolerance_ppm: 0,
            },
            streams: &streams,
            events: &events,
        };
        let report = validate_edma_probe(&issues, manifest, capture).unwrap();
        assert_eq!(report.segments.len(), lines as usize);
        assert_eq!(report.inclusive_ticks(&[Engine::Edma]), Some(3));
        assert!(report.idle().is_none());
        // The general validator retains its original active-stream contract.
        assert_eq!(validate(manifest, capture).is_ok(), lines == 5);
        assert!(
            validate_edma_probe(
                &issues,
                manifest,
                Capture {
                    streams: &streams[1..],
                    ..capture
                }
            )
            .is_err()
        );
        assert!(validate_edma_probe(&issues[1..], manifest, capture).is_err());
        let mut bad = expected.clone();
        bad[0].work.ordinal += 1;
        assert!(
            validate_edma_probe(
                &issues,
                Manifest {
                    expected: &bad,
                    ..manifest
                },
                capture
            )
            .is_err()
        );
        if lines > 1 {
            let mut bad = expected.clone();
            bad[1].work.occurrence += 1;
            assert!(
                validate_edma_probe(
                    &issues,
                    Manifest {
                        expected: &bad,
                        ..manifest
                    },
                    capture
                )
                .is_err()
            );
        }
        let replace = |slot: usize, stream: Stream| {
            let mut changed = streams.clone();
            changed[slot] = stream;
            assert!(
                validate_edma_probe(
                    &issues,
                    manifest,
                    Capture {
                        streams: &changed,
                        ..capture
                    }
                )
                .is_err()
            );
        };
        let active = streams[4];
        replace(
            4,
            Stream {
                next_serial: active.first_serial,
                ..active
            },
        );
        if lines < 5 {
            let pad = streams[0];
            replace(0, streams[1]);
            replace(
                0,
                Stream {
                    source: Source::Edma { rank: 5 },
                    ..pad
                },
            );
            replace(0, Stream { clock: None, ..pad });
            replace(
                0,
                Stream {
                    integrity: Integrity::Dropped,
                    ..pad
                },
            );
            replace(
                0,
                Stream {
                    next_serial: pad.first_serial + 1,
                    ..pad
                },
            );
            replace(
                0,
                Stream {
                    next_serial: pad.first_serial - 1,
                    ..pad
                },
            );
            let mut bad = events.clone();
            bad[0].source = pad.source;
            assert!(
                validate_edma_probe(
                    &issues,
                    manifest,
                    Capture {
                        events: &bad,
                        ..capture
                    }
                )
                .is_err()
            );
        }
    }
}

#[test]
fn edma_manifest_refuses_bad_opcode_length_padding_receipt_and_rank_list() {
    let t = EdmaTransfer::linear(matrix(0), matrix(1), 128, Element::U8).unwrap();
    let mut d = build(&[Node {
        op: Operation::Edma(t),
        after: vec![],
    }])
    .unwrap();
    let original = d.image.clone();
    for offset in [
        0,
        4,
        8,
        16,
        24,
        40 + 4,
        40 + 16,
        40 + 24,
        256,
        256 + 256 + 8,
        256 + 5 * 256 + 8,
    ] {
        d.image[offset] ^= 1;
        assert!(d.edma_issues().is_err(), "byte {offset}");
        d.image.copy_from_slice(&original);
    }
    // Every rank agrees, but the sole receipt is unaligned, beyond the
    // last short SOB, or points at a nonexistent fifth SM.
    for addr in [SM + 1, SM + 0x8000, SM + 2 * 0x20_0000] {
        for rank in 0..5 {
            let pos = rank * 40 + 32;
            d.image[pos..pos + 8].copy_from_slice(&addr.to_le_bytes());
        }
        assert_eq!(d.edma_issues(), Err(PacketError::Sync));
    }
    d.image = original;
    assert_eq!(d.edma_issues().unwrap().len(), 1);
    d.image.truncate(255);
    assert!(d.edma_issues().is_err());
}

#[test]
fn edma_manifest_checks_all_rank_sync_and_dispatch_counts() {
    let nodes = [copy(0, 1, vec![]), copy(1, 2, vec![0])];
    // Last short SOB and last five ARM rows, on every legal SM.
    for core in 0..4 {
        let sm = 0x1000_007f_fc10_0000 + core * 0x20_0000;
        let p = SyncPool::new(sm, 8189, 3, 2041, 7).unwrap();
        let d = Dag::new(&nodes, &[data()], commands(), &[], &p).unwrap();
        assert_eq!(d.edma_issues().unwrap().len(), 10);
    }
    let mut d = build(&nodes).unwrap();
    let Dispatch::Single(mut job, 1, 1) = d.dispatches[1] else {
        panic!("expected a gated eDMA copy");
    };
    let start = (job.program - BASE) as usize;
    let stride = job.program_bytes as usize;
    let arm = words(&d, start / PAGE)[0];
    let original = d.image.clone();
    // Mutate every rank consistently, preserving the ARM address stride.
    for (word, value) in [
        (0, arm & 0xffff),       // zero target
        (0, arm | (1 << 16)),    // equality
        (0, arm | 0xff00),       // no selected SOB
        (0, arm & !0xff00),      // eight selected SOBs
        (2, SM as u32 + 0xe001), // unaligned
        (2, SM as u32 + 0xdffc), // below MON_ARM
        (2, SM as u32 + 0xfff0), // rank four past the last row
        (3, 0),                  // wrong aperture
        (4, 0),                  // invalid fence
        (14, SM as u32 + 4),     // different receipt from the first dispatch
    ] {
        for rank in 0..5 {
            let pos = start + rank * stride + 4 * word;
            let v = if word == 2 {
                value + 4 * rank as u32
            } else {
                value
            };
            d.image[pos..pos + 4].copy_from_slice(&v.to_le_bytes());
        }
        assert_eq!(d.edma_issues(), Err(PacketError::Sync), "{word} {value:#x}");
        d.image.copy_from_slice(&original);
    }
    d.image[start + stride + 8] ^= 4;
    assert_eq!(d.edma_issues(), Err(PacketError::Sync));
    d.image = original;
    d.edma_counter -= 5;
    assert!(d.edma_issues().is_err());
    d.edma_counter += 5;
    job.completions = 0;
    d.dispatches[1] = Dispatch::Single(job, 1, 1);
    assert!(d.edma_issues().is_err());
}

#[test]
fn pitched_edges_and_padding_are_checked() {
    let test = |rows, n, pitches| {
        EdmaTransfer::pitched(matrix(0), matrix(1), rows, n, pitches, Element::Bf16)
    };
    let op = test(7, 256, [384, 512]).unwrap();
    let d = build(&[Node {
        op: Operation::Edma(op),
        after: vec![],
    }])
    .unwrap();
    let issues = d.edma_issues().unwrap();
    assert_eq!(issues.len(), 7);
    for (r, issue) in issues.iter().enumerate() {
        assert_eq!(issue.dispatch, 0);
        assert_eq!(issue.rank as usize, r % 5);
        assert_eq!(issue.ordinal as usize, r / 5);
        assert_eq!(issue.src, matrix(0).address() + 384 * r as u64);
        assert_eq!(issue.dst, matrix(1).address() + 512 * r as u64);
        assert_eq!(issue.bytes, 256);
    }
    let w = words(&d, 0);
    for rank in 0..5 {
        for i in 0..2 {
            let r = rank + i * 5;
            let pos = rank * 16 + i * 6;
            if r < 7 {
                assert_eq!(w[pos], 256);
                assert_eq!(w[pos + 2], matrix(0).address() as u32 + r as u32 * 384);
                assert_eq!(w[pos + 4], matrix(1).address() as u32 + r as u32 * 512);
            } else {
                assert_eq!(w[pos..pos + 6], qman_nop().repeat(3));
            }
        }
    }
    for (rows, n, pitches) in [
        (0, 128, [128; 2]),
        (2, 127, [128; 2]),
        (2, 128, [129, 256]),
        (3, 256, [128, 256]),
        (33, 256, [256, 512]),
        (u32::MAX, 128, [u32::MAX - 127; 2]),
    ] {
        assert!(test(rows, n, pitches).is_err());
    }
    let unaligned = matrix(0).subspan(1, 8192).unwrap();
    assert!(EdmaTransfer::linear(unaligned, matrix(1), 128, Element::U8).is_err());
    assert!(EdmaTransfer::linear(matrix(0), matrix(0), 8192, Element::U8).is_err());
    assert!(build(&[copy(1, 2, vec![]), product(2, 3, 4, vec![])]).is_err());
    assert!(build(&[copy(1, 2, vec![]), copy(0, 2, vec![0])]).is_err());
    assert!(build(&[copy(1, 2, vec![]), copy(2, 3, vec![0])]).is_ok());
    let mut nodes = vec![copy(1, 2, vec![]), product(2, 3, 4, vec![])];
    nodes = Dag::with_data_dependencies(nodes, &[data()]).unwrap();
    assert_eq!(nodes[1].after, [0]);
    assert!(build(&nodes).is_ok());
    let mut bad = copy(1, 2, vec![]);
    bad.op =
        Operation::Edma(EdmaTransfer::linear(matrix(1), matrix(2), 8192, Element::U8).unwrap());
    assert!(build(&[bad, product(2, 3, 4, vec![0])]).is_err());
    assert!(
        Dag::new(
            &[copy(1, 2, vec![])],
            &[matrix(1)],
            commands(),
            &[],
            &pool()
        )
        .is_err()
    );
}

#[test]
fn three_group_barrier_and_gated_copy_reconstruct_all_five_ranks() {
    let k = kernel(&[0; 32]);
    let nodes = [
        product(0, 1, 2, vec![]),
        Node {
            op: add_from(&k, 3, 4, Cache::Prefetch),
            after: vec![],
        },
        copy(5, 6, vec![]),
        copy(2, 7, vec![0, 1, 2]),
        product(7, 6, 8, vec![2, 3]),
    ];
    let d = Dag::new_independent(&nodes, &[data()], commands(), &[(code(), &k)], &pool()).unwrap();
    assert_eq!(d.three_way_dispatches(), 1);
    assert_eq!(d.counters(), [4, 24]);
    assert_eq!(d.edma_counter(), 10);
    let issued = d.edma_issues().unwrap();
    assert_eq!(issued.len(), 10);
    assert!(
        issued[..5]
            .iter()
            .all(|i| i.dispatch == 0 && i.ordinal == 0)
    );
    assert!(
        issued[5..]
            .iter()
            .all(|i| i.dispatch == issued[5].dispatch && i.dispatch > 0 && i.ordinal == 0)
    );
    assert_eq!(d.dispatch_nodes(0), Some([0, 1, 2].as_slice()));
    assert_eq!(d.increments(), 6);
    let cc = d
        .enqueue(Ccb::new(0, 256, 4).unwrap(), 1, CG, [4, 24], 128)
        .unwrap()
        .finish()
        .unwrap();
    let alloc = cc
        .iter()
        .position(|word| word & 31 == 6 && word >> 28 == 3)
        .unwrap();
    assert_eq!(cc[alloc + 1], 0x020100);
    assert_eq!((cc[alloc] >> 9) & 0x3fff, 34);
    let Dispatch::Single(job, 1, 1) = d.dispatches[3] else {
        panic!("expected second copy")
    };
    let page = words(&d, ((job.program - BASE) / 4096) as usize);
    for rank in 0..5 {
        let start = rank * job.program_bytes as usize / 4;
        for (i, (sob, target)) in [(0, 2), (1, 24), (2, 5)].into_iter().enumerate() {
            let plan = pool()
                .monitor_plan(sob, 2, target, Group::Edma, None)
                .unwrap();
            assert_eq!(
                plan.configuration()[rank * 4 + 1].1,
                0xfc1c_a2dc + (rank as u32 / 2) * 0x20_0000 + (rank as u32 % 2) * 0x1_0000
            );
            let at = start + i * 6;
            assert_eq!(page[at..at + 4], pool().arm_message(&plan, rank));
            assert_eq!(page[at + 4..at + 6], qman_fence3());
        }
    }
    // No dependent step may be absorbed into its producer's outer barrier.
    let dep = [copy(1, 2, vec![]), product(2, 3, 4, vec![0])];
    let ordered = Dag::new_fast_sync(&dep, &[data()], commands(), &[], &pool()).unwrap();
    assert_eq!(ordered.increments(), 3);
    assert_eq!(ordered.three_way_dispatches(), 0);
    assert_eq!(words(&ordered, 1)[0], 0x000a_fb40);
    assert!(
        Dag::new(
            &dep,
            &[data()],
            commands(),
            &[],
            &SyncPool::new(SM, 512, 8, 640, 6).unwrap()
        )
        .is_err()
    );
}

#[test]
fn independent_prefills_share_a_pipeline_and_exactly_one_rank_release() {
    let k = kernel(&[0; 32]);
    let make = || {
        [
            copy(1, 6, vec![]),
            product(0, 1, 2, vec![]),
            Node {
                op: add_from(&k, 3, 4, Cache::Prefetch),
                after: vec![],
            },
            copy(5, 7, vec![]),
            product(4, 5, 8, vec![2]),
        ]
    };
    let cook = |nodes: &[Node]| {
        Dag::new_pipelined_short(nodes, &[data()], commands(), &[(code(), &k)], &pool())
    };
    let d = cook(&make()).unwrap();
    assert_eq!(d.increments(), 1);
    assert_eq!(d.counters(), [0, 0]);
    assert_eq!(d.edma_counter(), 5);
    assert_eq!(d.dispatch_nodes(0), Some([0, 1, 2, 3, 4].as_slice()));
    assert_eq!(d.edma_issues().unwrap().len(), 10);
    let Dispatch::Three([_, _, (j, 1, 1)]) = d.dispatches[0] else {
        panic!("expected 3 lists")
    };
    assert_eq!(j.group, Group::Edma);
    assert_eq!(j.program_bytes, 64);
    let w = words(&d, ((j.program - BASE) / 4096) as usize);
    for rank in 0..5 {
        let p = &w[16 * rank..16 * (rank + 1)];
        for (i, src, dst) in [(0, 1, 6), (6, 5, 7)] {
            let off = (13 * rank) as u64 * 128;
            assert_eq!(p[i], if rank < 4 { 13 * 128 } else { 12 * 128 });
            assert_eq!(p[i + 1], 0x8900_0000);
            assert_eq!(
                u64::from(p[i + 2]) | (u64::from(p[i + 3]) << 32),
                matrix(src).address() + off
            );
            assert_eq!(
                u64::from(p[i + 4]) | (u64::from(p[i + 5]) << 32),
                matrix(dst).address() + off
            );
        }
        assert_eq!(
            p[12..],
            [0x8000_0001, 0xa300_0000, 0xfc50_0808, 0x1000_007f]
        );
    }
    let ccb = d
        .enqueue(Ccb::new(0, 256, 4).unwrap(), 1, CG, [4, 24], 128)
        .unwrap()
        .finish()
        .unwrap();
    let alloc = ccb
        .iter()
        .position(|v| v & 31 == 6 && v >> 28 == 3)
        .unwrap();
    assert_eq!((ccb[alloc] >> 9) & 0x3fff, 34);
    for (child, dep) in [(0, 1), (4, 3), (1, 0), (3, 0)] {
        let mut n = make();
        n[child].after.push(dep);
        assert!(cook(&n).is_err());
    }
    let mut n = make();
    n[3] = copy(5, 6, vec![]);
    assert!(cook(&n).is_err());
    let mut n = make();
    n[4] = product(4, 7, 8, vec![2]);
    assert!(cook(&n).is_err());
    assert!(cook(&[copy(0, 1, vec![])]).is_err());
}
