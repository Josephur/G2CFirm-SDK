// SPDX-License-Identifier: MIT OR Apache-2.0
//! Protocol fixtures only. No hardware trace snapshots are bundled.
use super::*;
use std::time::Duration;

#[test]
fn arm_d4_formatter_example_and_deferred_id_change() {
    // Arm IHI 0029D D4.2.1, Figure D4-2. The ID at byte 4 is delayed
    // by one data byte and bits 3,4 of the flags restore two data LSBs.
    let input = [
        7, 0xaa, 0xa6, 0xa7, 0x2b, 0xa8, 0x54, 0x52, 0x52, 0x54, 7, 0xca, 0xc6, 0xc7, 0xc8, 0x1c,
    ];
    let mut streams = BTreeMap::<_, Vec<_>>::new();
    formatter::split(&input, |id, value| {
        streams.entry(id).or_default().extend(value);
        Ok(())
    })
    .unwrap();
    assert_eq!(streams.len(), 2);
    assert_eq!(
        streams[&3],
        [0xaa, 0xa6, 0xa7, 0xa8, 0xca, 0xc6, 0xc7, 0xc8]
    );
    assert_eq!(streams[&0x15], [0x55, 0x52, 0x53, 0x54]);
    let mut raw = [0; 32];
    raw[0] = 1; // explicit null source
    raw[14] = 9; // change to ID 4 at the end of a frame
    raw[18] = 1; // return to null
    raw[31] = 1;
    let mut payload = Vec::new();
    formatter::split(&raw, |id, byte| {
        assert_eq!(id, 4);
        payload.extend(byte);
        Ok(())
    })
    .unwrap();
    assert_eq!(payload, [1, 0]);
    for n in [0, 1, 15, 17, 31] {
        assert!(formatter::split(&raw[..n], |_, _| Ok(())).is_err());
    }
    for bad in [0, 2, 0xe1, 0xfb, 0xff] {
        raw[0] = bad;
        assert!(formatter::split(&raw, |_, _| Ok(())).is_err());
    }
    raw[0] = 3;
    raw[15] = 1;
    assert!(formatter::split(&raw, |_, _| Ok(())).is_err());
}

const REF: ReferenceClock = ReferenceClock {
    before: u64::MAX - 15,
    after: 16,
    hz: 1_000_000,
    elapsed: Duration::from_micros(32),
    tolerance_ppm: 0,
};
const CLOCK: SourceClock = SourceClock {
    bits: 8,
    hz: 1_000_000,
    at_before: 240,
    at_after: 16,
};
const TPC: Expected = Expected {
    signal: Signal::TpcContext,
    input: Input::Hardware,
    pairs: 1,
};
const ROUTE: Stream = Stream {
    trace_id: 7,
    stm_index: 0,
    event_control: 7,
    hardware_mask: 0x18,
    stimulus_mask: 0,
    integrity: Integrity::Complete,
    clock: Some(CLOCK),
};

// Literal STPv2 byte string. ASYNC, VERSION 3, FREQ 0x000f4240,
// M8 0x80, D4MTS 3 (t=0xf3), D4MTS 4 (partial t=0xe), NULL.
const WIRE: [u8; 25] = [
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x0f, 0x0f, 0x30, 0x0f, 0x08, 0x00,
    0x4f, 0x42, 0x10, 0x08, 0x3d, 0xf2, 0xd3, 0x14, 0x0e,
];

// Test producer that puts one source per frame and pads in STM NULLs.
// Separate Arm vector above exercises actual in-frame source changes.
fn frames(id: u8, bytes: &[u8]) -> Vec<u8> {
    let mut out = vec![];
    for chunk in bytes.chunks(14) {
        let mut f = [0u8; 16];
        f[0] = 2 * id + 1;
        for (i, byte) in chunk.iter().copied().enumerate() {
            let col = i + 1;
            f[col] = byte;
            if col & 1 == 0 {
                f[15] |= (byte & 1) << (col / 2);
                f[col] &= !1;
            }
        }
        out.extend(f);
    }
    out
}

// Nibbles in protocol order. The test strings supply opcodes, lengths,
// payloads and timestamps directly, independently of the decoder.
fn wire(s: &str) -> Vec<u8> {
    let mut data: Vec<_> = s
        .chars()
        .filter(|c| !c.is_whitespace())
        .map(|c| c.to_digit(16).unwrap() as u8)
        .collect();
    if data.len() % 2 == 1 {
        data.push(0)
    }
    data.chunks_exact(2).map(|p| p[0] | p[1] << 4).collect()
}

fn stream(body: &str) -> Vec<u8> {
    wire(&format!("fffffffffffffffffffff0 f003 f08000f4240 {body}"))
}

fn manifest(expected: &[Expected]) -> Manifest<'_> {
    Manifest {
        capture_id: 11,
        expected,
    }
}

fn capture<'a>(frames: &'a [u8], streams: &'a [Stream]) -> Capture<'a> {
    Capture {
        capture_id: 11,
        reference: REF,
        streams,
        frames,
        capacity_bytes: 4096,
        written_bytes: frames.len() as u64,
        integrity: Integrity::Complete,
    }
}

#[test]
fn sealed_edma_slot_requires_all_five_sources_and_rejects_phantom_pairs() {
    use crate::arena::Arena;
    use crate::packets::{
        SyncPool,
        dag::{Dag, EdmaTransfer, Node, Operation},
    };
    use crate::tpc::Element;
    let hbm = |off: u64, len: u64| {
        Arena::hbm(0x1001_6000_5000_0000 + off, len)
            .unwrap()
            .backing()
    };
    let pool = SyncPool::new(0x1000_007f_fc50_0000, 512, 8, 640, 24).unwrap();
    let issues = |n: u32| {
        let transfer = EdmaTransfer::linear(
            hbm(16 << 20, 4096),
            hbm(17 << 20, 4096),
            n * 128,
            Element::U8,
        )
        .unwrap();
        let nodes = [Node {
            op: Operation::Edma(transfer),
            after: vec![],
        }];
        Dag::new(
            &nodes,
            &[hbm(16 << 20, 2 << 20)],
            hbm(0, 8 << 20),
            &[],
            &pool,
        )
        .unwrap()
        .edma_issues()
        .unwrap()
    };
    let sources = [37, 38, 53, 54, 69].map(|index| Stream {
        trace_id: index as u8,
        stm_index: index,
        hardware_mask: 0x60000,
        ..ROUTE
    });
    for lines in 1..=5 {
        let issued = issues(lines);
        let jobs = edma_probe(&issued, Dma::Descriptor).unwrap();
        let raw = |active: usize| {
            sources
                .iter()
                .enumerate()
                .flat_map(|(rank, route)| {
                    let body = if rank < active {
                        "180 8112fc 812208"
                    } else {
                        ""
                    };
                    frames(route.trace_id, &stream(body))
                })
                .collect::<Vec<_>>()
        };
        let check = |n| decode(manifest(&jobs), capture(&raw(n), &sources));
        let result = check(lines as usize).unwrap();
        assert_eq!(result.pairs.len(), lines as usize);
        assert_eq!(result.signal_coverage.unwrap().span_ticks, 12);
        assert!(check(lines as usize - 1).is_err());
        if lines < 5 {
            assert!(check(lines as usize + 1).is_err());
        }
        assert!(
            decode(
                manifest(&jobs),
                capture(&raw(lines as usize), &sources[..4])
            )
            .is_err()
        );
    }
    let issue = issues(1)[0];
    assert!(edma_probe(&[], Dma::Descriptor).is_err());
    assert!(edma_probe(&[issue, issue], Dma::Read).is_err());
    for bad in [
        EdmaIssue { rank: 5, ..issue },
        EdmaIssue {
            dispatch: 1,
            ..issue
        },
        EdmaIssue {
            ordinal: 1,
            ..issue
        },
        EdmaIssue { bytes: 0, ..issue },
        EdmaIssue {
            dst: issue.src,
            ..issue
        },
    ] {
        assert!(edma_probe(&[bad], Dma::Write).is_err());
    }
}

#[test]
fn serialized_signal_pairs_wrap_and_calibrate_without_work_tokens() {
    assert_eq!(stream("180 d32f3 d41e"), WIRE);
    let mut raw = frames(7, &WIRE);
    raw.extend(frames(9, &stream("180 fc22fa fc4206")));
    // Descriptor HW 17/18 in two marked eight-bit packets.
    raw.extend(frames(12, &stream("180 8112fc 812208")));
    // No events on this source. Still require its independent alignment.
    raw.extend(frames(19, &stream("")));
    let jobs = [
        TPC,
        Expected {
            signal: Signal::MmeRead { sbte: 3 },
            ..TPC
        },
        Expected {
            signal: Signal::Edma {
                rank: 4,
                boundary: Dma::Descriptor,
            },
            ..TPC
        },
        Expected {
            signal: Signal::Edma {
                rank: 1,
                boundary: Dma::Descriptor,
            },
            pairs: 0,
            ..TPC
        },
    ];
    let routes = [
        Stream {
            trace_id: 9,
            stm_index: 33,
            hardware_mask: 6,
            ..ROUTE
        },
        Stream {
            trace_id: 12,
            stm_index: 69,
            hardware_mask: 0x60000,
            ..ROUTE
        },
        ROUTE,
        Stream {
            trace_id: 19,
            stm_index: 38,
            hardware_mask: 0x60000,
            ..ROUTE
        },
    ];
    let report = decode(manifest(&jobs), capture(&raw, &routes)).unwrap();
    assert_eq!(report.measured_hz, 1_000_000);
    assert_eq!(report.pairs.len(), 3);
    for (p, (a, b)) in report.pairs.iter().zip([(3, 14), (10, 22), (12, 24)]) {
        assert_eq!(p.start.reference_tick.wrapping_sub(REF.before), a);
        assert_eq!(p.end.reference_tick.wrapping_sub(REF.before), b);
        assert!(p.start.stimulus.is_none() && p.end.stimulus.is_none());
    }
    let bins = report.signal_coverage.unwrap();
    assert_eq!(bins.ticks[7], 2);
    assert_eq!(bins.span_ticks, 21);
    assert_eq!(bins.union_ticks(Engine::Mme), 12);
    assert_eq!(bins.union_ticks(Engine::Edma), 12);
    assert_eq!(bins.union_ticks(Engine::Tpc), 11);
    let mut changed = jobs;
    changed[3].pairs = 1;
    assert!(decode(manifest(&changed), capture(&raw, &routes)).is_err());
    assert!(decode(manifest(&jobs), capture(&raw, &routes[..3])).is_err());
    raw.extend(frames(19, &stream("180 8112fc 812208")));
    assert!(decode(manifest(&jobs), capture(&raw, &routes)).is_err());
}

#[test]
fn stimulus_numbers_retain_payload_and_do_not_alias_hardware_events() {
    let jobs = [Expected {
        signal: Signal::MmeWrite { buffer: 1 },
        input: Input::Stimulus { master: 0x17 },
        pairs: 1,
    }];
    let routes = [Stream {
        stm_index: 35,
        hardware_mask: 0,
        stimulus_mask: 12,
        clock: Some(SourceClock {
            bits: 64,
            at_before: 0x12340,
            at_after: 0x12360,
            ..CLOCK
        }),
        ..ROUTE
    }];
    // SP2 D32MTS, SP3 D16TS. The latter changes only the timestamp's low byte.
    let raw = frames(
        7,
        &stream("117 302 a12345678 e0000000000012341 303 f5ab12 250"),
    );
    let obs = decode(manifest(&jobs), capture(&raw, &routes)).unwrap();
    let p = obs.pairs[0];
    assert_eq!(p.start.raw_tick, 0x12341);
    assert_eq!(p.end.raw_tick, 0x12350);
    assert_eq!(
        p.start.stimulus,
        Some(Payload {
            bits: 32,
            value: 0x12345678,
            marked: true
        })
    );
    assert_eq!(
        p.end.stimulus,
        Some(Payload {
            bits: 16,
            value: 0xab12,
            marked: false
        })
    );
    for input in [
        Input::Hardware,
        Input::Stimulus { master: 0x80 },
        Input::Stimulus { master: 0x16 },
    ] {
        assert!(
            decode(
                manifest(&[Expected { input, ..jobs[0] }]),
                capture(&raw, &routes)
            )
            .is_err()
        );
    }
}

#[test]
fn rejects_loss_protocol_errors_estimated_times_and_qman_signals() {
    let run = |data: &[u8]| decode(manifest(&[TPC]), capture(&frames(7, data), &[ROUTE]));
    for n in 0..WIRE.len() {
        assert!(run(&WIRE[..n]).is_err(), "truncated at {n}");
    }
    for offset in [0, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19] {
        let mut changed = WIRE;
        changed[offset] ^= 1;
        assert!(run(&changed).is_err(), "corrupt sync or rate at {offset}");
    }
    for body in [
        "180 201 d32f3 d41e",         // MERR
        "180 d32f3 d41e f201",        // GERR, even after complete data
        "180 f83 e2f3 d41e",          // no attached start timestamp
        "180 d32f3 fd4 e2fe",         // delayed flag for end
        "180 d13f3 d41e",             // QMAN fence resolved
        "180 d22f3 d41e",             // TPC got execute command
        "180 d32f3 d51e",             // SM message is not HALT
        "180 f4182f3 d41e",           // two simultaneous bits
        "180 fc02f3 d41e",            // no event bits
        "180 903032f3 d41e",          // marked value exceeds 8 bits
        "180 308 d32f3 d41e",         // channel 8
        "180 301 fc82f3 d41e",        // event bitmap is banked
        "180 f30100 300 d32f3 d41e",  // high channel bits survive C8
        "180 d313 d41e",              // partial first timestamp
        "180 d3f d41e",               // length 15 is reserved
        "180 d42f3 d31e",             // reversed
        "180 d32f3 d32f5 d41e",       // no work token for nesting
        "180 d32f3 d410",             // regression
        "180 d32f3 d40",              // equal endpoints
        "180 d32f0 d41e",             // stale start
        "180 d32f3 d4210",            // end on reference edge
        "180 d32f3 d41e 180",         // dangling master
        "180 d32f3 d41e 300",         // dangling channel
        "180 d32f3 d41e d32ff d4201", // extra pair
        "180 d32f3 d41e ff0",         // truncated alignment
        "180 d32f3 d41e f07",         // unexpected trigger
    ] {
        assert!(run(&stream(body)).is_err(), "accepted {body}");
    }
    // Explicitly permitted bitsets have their own timestamp.
    let raw = stream("180 fc82f3 f4101e");
    let p = run(&raw).unwrap().pairs[0];
    assert_eq!((p.start.raw_tick, p.end.raw_tick), (0xf3, 0xfe));
}

#[test]
fn transport_config_and_clock_cannot_be_inferred_from_payload() {
    let raw = frames(7, &WIRE);
    let evidence = [ROUTE];
    let good = capture(&raw, &evidence);
    let m = manifest(&[TPC]);
    for c in [
        Capture {
            capture_id: 3,
            ..good
        },
        Capture {
            integrity: Integrity::Dropped,
            ..good
        },
        Capture {
            integrity: Integrity::Unknown,
            ..good
        },
        Capture {
            integrity: Integrity::Overflow,
            ..good
        },
        Capture {
            capacity_bytes: good.written_bytes,
            ..good
        },
        Capture {
            capacity_bytes: 15,
            ..good
        },
        Capture {
            written_bytes: 16,
            ..good
        },
        Capture {
            written_bytes: 48,
            ..good
        },
        Capture {
            reference: ReferenceClock {
                elapsed: Duration::from_micros(33),
                ..REF
            },
            ..good
        },
    ] {
        assert!(decode(m, c).is_err());
    }
    for route in [
        Stream {
            stm_index: 1,
            ..ROUTE
        },
        Stream {
            trace_id: 0,
            ..ROUTE
        },
        Stream {
            trace_id: 0x70,
            ..ROUTE
        },
        Stream {
            trace_id: 8,
            ..ROUTE
        },
        Stream {
            hardware_mask: 0x1c,
            ..ROUTE
        },
        Stream {
            stimulus_mask: 2,
            ..ROUTE
        },
        Stream {
            event_control: 3,
            ..ROUTE
        }, // no HE error detection
        Stream {
            integrity: Integrity::Dropped,
            ..ROUTE
        },
        Stream {
            integrity: Integrity::Unknown,
            ..ROUTE
        },
        Stream {
            integrity: Integrity::Overflow,
            ..ROUTE
        },
        Stream {
            clock: None,
            ..ROUTE
        },
        Stream {
            clock: Some(SourceClock {
                at_after: 15,
                ..CLOCK
            }),
            ..ROUTE
        },
        Stream {
            clock: Some(SourceClock {
                hz: 2_000_000,
                at_after: 48,
                ..CLOCK
            }),
            ..ROUTE
        },
        Stream {
            clock: Some(SourceClock {
                bits: 5,
                at_before: 0,
                at_after: 0,
                ..CLOCK
            }),
            ..ROUTE
        },
    ] {
        assert!(decode(m, capture(&raw, &[route])).is_err());
    }
    assert!(decode(manifest(&[Expected { pairs: 2, ..TPC }]), good).is_err());
    assert!(decode(manifest(&[TPC, TPC]), capture(&raw, &[ROUTE, ROUTE])).is_err());
    let extra = Stream {
        trace_id: 9,
        stm_index: 30,
        hardware_mask: 6,
        ..ROUTE
    };
    let job = Expected {
        signal: Signal::MmeRead { sbte: 0 },
        pairs: 0,
        ..TPC
    };
    for bad in [
        extra,
        Stream {
            trace_id: 7,
            ..extra
        },
        Stream {
            stm_index: 0,
            ..extra
        },
    ] {
        // Even an expected-empty source needs an independently decoded
        // alignment, frequency and loss report.
        assert!(decode(manifest(&[TPC, job]), capture(&raw, &[ROUTE, bad])).is_err());
    }
    let empty = frames(9, &stream(""));
    let report = decode(manifest(&[job]), capture(&empty, &[extra])).unwrap();
    assert!(report.pairs.is_empty() && report.signal_coverage.is_none());
}

#[test]
fn clocks_reset_at_alignment_and_only_exact_units_survive() {
    let mut source = WIRE.to_vec();
    source.extend(stream("180 d32ff d4202"));
    let raw = frames(7, &source);
    let m = [Expected { pairs: 2, ..TPC }];
    let result = decode(manifest(&m), capture(&raw, &[ROUTE])).unwrap();
    assert_eq!(result.pairs[1].end.reference_tick, 2);
    let gaps = result.signal_coverage.unwrap().gaps;
    assert_eq!(gaps.len(), 1);
    assert_eq!(gaps[0], 11..12);
    let mut corrupt = WIRE.to_vec();
    corrupt.extend(stream("180 d31f d4202"));
    assert!(decode(manifest(&m), capture(&frames(7, &corrupt), &[ROUTE])).is_err());
    // Source at 2 MHz, 1 MHz reference. Two 56-bit timestamp updates.
    let routes = [Stream {
        clock: Some(SourceClock {
            bits: 56,
            hz: 2_000_000,
            at_before: 0,
            at_after: 64,
        }),
        ..ROUTE
    }];
    for (first, ok) in [(2, true), (3, false)] {
        let data = wire(&format!(
            "fffffffffffffffffffff0 f003 f08001e8480 180 d3d0000000000000{first} d4d0000000000000c"
        ));
        let result = decode(manifest(&[TPC]), capture(&frames(7, &data), &routes));
        assert_eq!(result.is_ok(), ok);
        if let Ok(r) = result {
            assert_eq!(r.signal_coverage.unwrap().span_ticks, 5);
        }
    }
}

#[test]
fn gaudi2_stm_indices_and_distinct_hw_and_sp_tables() {
    use Dma::*;
    let he = Input::Hardware;
    let sp = Input::Stimulus { master: 1 };
    for (rank, index) in [37, 38, 53, 54, 69].into_iter().enumerate() {
        for (boundary, hw, sw) in [(Descriptor, 17, 6), (Read, 23, 12), (Write, 25, 14)] {
            let s = Signal::Edma {
                rank: rank as u8,
                boundary,
            };
            assert_eq!(s.selector(), Ok(index));
            assert_eq!(s.ports(he), Ok([hw, hw + 1]));
            assert_eq!(s.ports(sp), Ok([sw, sw + 1]));
        }
    }
    for channel in 0..2 {
        let p = Signal::Pdma {
            channel,
            boundary: Descriptor,
        };
        assert_eq!(p.selector(), Ok(93 + u16::from(channel)));
        assert_eq!(p.ports(he), Ok([17, 18]));
    }
    for sbte in 0..5 {
        let s = Signal::MmeRead { sbte };
        assert_eq!(s.selector(), Ok(30 + u16::from(sbte)));
        assert_eq!(s.ports(he), Ok([1, 2]));
        assert_eq!(s.ports(sp), Ok([0, 1]));
    }
    for signal in [
        Signal::MmeRead { sbte: 5 },
        Signal::MmeWrite { buffer: 2 },
        Signal::Edma {
            rank: 5,
            boundary: Write,
        },
        Signal::Pdma {
            channel: 2,
            boundary: Read,
        },
    ] {
        assert!(signal.selector().is_err());
        assert!(signal.ports(he).is_err());
        assert!(signal.ports(sp).is_err());
    }
}

#[test]
fn explicit_master_zero_reset_resync_and_stale_channel_controls() {
    let reference = ReferenceClock {
        before: 0x12340,
        after: 0x12380,
        hz: 1_000_000,
        elapsed: Duration::from_micros(64),
        tolerance_ppm: 0,
    };
    let clock = SourceClock {
        bits: 64,
        hz: 1_000_000,
        at_before: 0x12340,
        at_after: 0x12380,
    };
    let route0 = Stream {
        stm_index: 35,
        hardware_mask: 0,
        stimulus_mask: 3, // SP0/SP1 for MmeWrite { buffer: 0 }
        clock: Some(clock),
        ..ROUTE
    };
    let job0 = |pairs| Expected {
        signal: Signal::MmeWrite { buffer: 0 },
        input: Input::Stimulus { master: 0 },
        pairs,
    };
    let run0 = |pairs, bytes: &[u8]| {
        let raw = frames(7, bytes);
        decode(
            manifest(&[job0(pairs)]),
            Capture {
                reference,
                ..capture(&raw, &[route0])
            },
        )
    };

    // Positive: explicit M8 0x00, resync between pairs (resets master, channel
    // and timestamp width), explicit M8 0x00 again (channel defaults to 0),
    // and mid-pair M8 0x00 resetting channel 1 back to 0 without ASYNC.
    let mut good_m0 = stream("100 a12345678 e0000000000012341 301 f5ab12 245");
    good_m0.extend(stream(
        "100 f4cd e0000000000012348 301 b0123456789abcdef 250",
    ));
    good_m0.extend(wire("100 f4ef 255 301 f53456 260"));
    let obs = run0(3, &good_m0).unwrap();
    assert_eq!(obs.pairs.len(), 3);
    assert_eq!(
        obs.pairs[0].start.stimulus,
        Some(Payload {
            bits: 32,
            value: 0x1234_5678,
            marked: true,
        })
    );
    assert_eq!(
        obs.pairs[0].end.stimulus,
        Some(Payload {
            bits: 16,
            value: 0xab12,
            marked: false,
        })
    );
    assert_eq!(
        obs.pairs[1].start.stimulus,
        Some(Payload {
            bits: 8,
            value: 0xcd,
            marked: false,
        })
    );
    assert_eq!(
        obs.pairs[1].end.stimulus,
        Some(Payload {
            bits: 64,
            value: 0x0123_4567_89ab_cdef,
            marked: true,
        })
    );
    assert_eq!(
        obs.pairs[2].start.stimulus,
        Some(Payload {
            bits: 8,
            value: 0xef,
            marked: false,
        })
    );
    assert_eq!(
        obs.pairs[2].end.stimulus,
        Some(Payload {
            bits: 16,
            value: 0x3456,
            marked: false,
        })
    );
    assert_eq!(
        obs.pairs
            .iter()
            .map(|p| (p.start.raw_tick, p.end.raw_tick))
            .collect::<Vec<_>>(),
        vec![(0x12341, 0x12345), (0x12348, 0x12350), (0x12355, 0x12360)]
    );

    // Positive: mid-pair ASYNC resync on master 0 with explicit M8 0x00 + C8 0x01
    // and full-width timestamp preserves monotonic continuity.
    let mut mid_pair_m0 = stream("100 a12345678 e0000000000012342");
    mid_pair_m0.extend(stream("100 301 f5ab12 e0000000000012349"));
    let obs_mid = run0(1, &mid_pair_m0).unwrap();
    assert_eq!(obs_mid.pairs[0].start.raw_tick, 0x12342);
    assert_eq!(obs_mid.pairs[0].end.raw_tick, 0x12349);

    // Positive: expected-empty master 0 stream accepts sync and resync only.
    let mut empty_m0 = stream("");
    empty_m0.extend(stream(""));
    let obs_empty = run0(0, &empty_m0).unwrap();
    assert!(obs_empty.pairs.is_empty() && obs_empty.signal_coverage.is_none());

    // Negative: missing initial M8, pre-master C8/C16, wrong master, dangling M8/C8
    // on master 0 streams (including expected-empty).
    for (pairs, body) in [
        (1, "a12345678 e0000000000012341 301 f5ab12 250"), // no initial M8
        (1, "300 a12345678 e0000000000012341 301 f5ab12 250"), // C8 before M8
        (1, "f30000 a12345678 e0000000000012341 301 f5ab12 250"), // C16 before M8
        (1, "300 100 a12345678 e0000000000012341 301 f5ab12 250"), // stray C8 before M8
        (1, "101 a12345678 e0000000000012341 301 f5ab12 250"), // wrong master 1
        (1, "180 a12345678 e0000000000012341 301 f5ab12 250"), // hardware master on SP
        (1, "100 100 a12345678 e0000000000012341 301 f5ab12 250"), // repeated M8
        (1, "100 301 100 a12345678 e0000000000012341 301 f5ab12 250"), // overwritten C8 by M8
        (1, "100 305 300 a12345678 e0000000000012341 301 f5ab12 250"), // overwritten C8 by C8
        (
            1,
            "100 f30100 300 a12345678 e0000000000012341 301 f5ab12 250",
        ), // overwritten C16 by C8
        (1, "100 a12345678 e0000000000012341 301 f5ab12 250 100"), // dangling M8 at EOF
        (1, "100 a12345678 e0000000000012341 301 f5ab12 250 300"), // dangling C8 at EOF
        (0, "100"),                                        // dangling M8 on empty
        (0, "300"),                                        // pre-master C8 on empty
        (0, "a12345678 e0000000000012341"),                // unattributed data on empty
        (1, "100 200 a12345678 e0000000000012341 301 f5ab12 250"), // MERR on master 0
        (1, "100 a12345678 e0000000000012341 301 f5ab12 250 f200"), // GERR after pair
    ] {
        assert!(
            run0(pairs, &stream(body)).is_err(),
            "accepted master-0: {body}"
        );
    }

    // Negative: missing post-ASYNC M8, pre-master C8 after ASYNC, timestamp
    // regression, zero-length, compressed timestamp and wrong FREQ across ASYNC.
    let resync_cases = [
        (
            2,
            "100 a12345678 e0000000000012341 301 f5ab12 245",
            "a87654321 e0000000000012348 301 f5cd34 250", // missing M8 after resync
        ),
        (
            1,
            "100 a12345678 e0000000000012341",
            "301 f5ab12 e0000000000012348", // mid-pair C8 without M8 after resync
        ),
        (
            1,
            "100 a12345678 e0000000000012341",
            "301 100 301 f5ab12 e0000000000012348", // stray C8 before M8 after resync
        ),
        (
            1,
            "100 a12345678 e0000000000012341 301",
            "100 301 f5ab12 e0000000000012348", // dangling C8 before ASYNC
        ),
        (
            1,
            "100 a12345678 e0000000000012348",
            "100 301 f5ab12 e0000000000012347", // timestamp regression across resync
        ),
        (
            1,
            "100 a12345678 e0000000000012348",
            "100 301 f5ab12 e0000000000012348", // zero-length pair across resync
        ),
        (
            1,
            "100 a12345678 e0000000000012341",
            "100 301 f5ab12 248", // compressed TS after resync
        ),
        (
            2,
            "100 a12345678 e0000000000012341 301 f5ab12 245",
            "100 a87654321 e0000000000012344 301 f5cd34 250", // pair-2 start regresses across resync
        ),
    ];
    for (pairs, before, after) in resync_cases {
        let mut raw = stream(before);
        raw.extend(stream(after));
        assert!(
            run0(pairs, &raw).is_err(),
            "accepted resync case: {before} || {after}"
        );
    }

    // Negative: wrong FREQ or Gray-code VERSION 4 on mid-stream ASYNC resync.
    for bad_resync in [
        "fffffffffffffffffffff0 f003 f08001e8480 100 301 f5ab12 e0000000000012349",
        "fffffffffffffffffffff0 f004 f08000f4240 100 301 f5ab12 e0000000000012349",
    ] {
        let mut raw = stream("100 a12345678 e0000000000012342");
        raw.extend(wire(bad_resync));
        assert!(run0(1, &raw).is_err(), "accepted bad resync: {bad_resync}");
    }

    // Stale channel checks on non-zero stimulus master (MmeWrite buffer 1, SP2/SP3).
    let route1 = Stream {
        stimulus_mask: 12, // SP2/SP3
        ..route0
    };
    let job1 = Expected {
        signal: Signal::MmeWrite { buffer: 1 },
        input: Input::Stimulus { master: 0x17 },
        pairs: 1,
    };
    let run1 = |bytes: &[u8]| {
        let raw = frames(7, bytes);
        decode(
            manifest(&[job1]),
            Capture {
                reference,
                ..capture(&raw, &[route1])
            },
        )
    };
    // Positive: C16 selects SP2, C8 updates low byte to SP3.
    let ok_c16 = stream("117 f30002 a12345678 e0000000000012341 303 f5ab12 250");
    assert_eq!(run1(&ok_c16).unwrap().pairs.len(), 1);
    // Negative: M8 or ASYNC clears SP2 back to channel 0; relying on stale SP2/SP3 fails.
    let mut stale_after_resync = stream("117 302 a12345678 e0000000000012341");
    stale_after_resync.extend(stream("117 f5ab12 e0000000000012350"));
    assert!(run1(&stale_after_resync).is_err());
    let stale_after_m8 = stream("117 302 a12345678 e0000000000012341 117 f5ab12 250");
    assert!(run1(&stale_after_m8).is_err());
    // Negative: pre-master C8/C16 on non-zero stimulus master, and overwritten channel.
    for bad in [
        "302 117 302 a12345678 e0000000000012341 303 f5ab12 250",
        "f30002 117 302 a12345678 e0000000000012341 303 f5ab12 250",
        "117 305 302 a12345678 e0000000000012341 303 f5ab12 250",
        "117 f30102 f30002 a12345678 e0000000000012341 303 f5ab12 250",
        "117 302 a12345678 e0000000000012341 303 117 303 f5ab12 250",
    ] {
        assert!(run1(&stream(bad)).is_err(), "accepted stale SP17: {bad}");
    }

    // Hardware event stream (master 0x80): mid-pair ASYNC resync requires M8 0x80
    // and full timestamp; pre-master C8/C16 and missing M8 fail.
    let run_he = |bytes: &[u8]| decode(manifest(&[TPC]), capture(&frames(7, bytes), &[ROUTE]));
    let mut he_resync_ok = stream("180 d32f3");
    he_resync_ok.extend(stream("180 d42fe"));
    let he_obs = run_he(&he_resync_ok).unwrap();
    assert_eq!(he_obs.pairs[0].start.raw_tick, 0xf3);
    assert_eq!(he_obs.pairs[0].end.raw_tick, 0xfe);

    let mut he_resync_no_m8 = stream("180 d32f3");
    he_resync_no_m8.extend(stream("d42fe"));
    assert!(run_he(&he_resync_no_m8).is_err());

    let mut he_resync_c8_before_m8 = stream("180 d32f3");
    he_resync_c8_before_m8.extend(stream("300 180 d42fe"));
    assert!(run_he(&he_resync_c8_before_m8).is_err());

    let mut he_resync_regress = stream("180 d32f8");
    he_resync_regress.extend(stream("180 d42f7"));
    assert!(run_he(&he_resync_regress).is_err());

    for bad_he in [
        "d32f3 d41e",             // missing initial M8 0x80
        "300 180 d32f3 d41e",     // C8 before initial M8 0x80
        "f30000 180 d32f3 d41e",  // C16 before initial M8 0x80
        "180 180 d32f3 d41e",     // consecutive M8 0x80
        "180 301 180 d32f3 d41e", // overwritten C8 by M8
        "180 301 300 d32f3 d41e", // overwritten C8 by C8
    ] {
        assert!(
            run_he(&stream(bad_he)).is_err(),
            "accepted bad HE: {bad_he}"
        );
    }
}

#[test]
fn independent_raw_stpv2_vectors_verify_msn_first_nibble_order() {
    // 1. Arm CoreSight STM-500 TRM (ARM DDI 0528B, §2.12 Table 2-6, p. 2-24):
    //    C8(0x14 = SP20) + D32TS(0x12345678) + TS(4 nibbles, 0x1234).
    //    ATB doublewords: 0x21487654_3216F413, 0xXXXXXXXX_XXXXXX43.
    const SYNC_1MHZ_M8_17: [u8; 20] = [
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x0f, // ASYNC
        0x0f, 0x30, // VERSION 3
        0x0f, 0x08, 0x00, 0x4f, 0x42, 0x10, 0x71, // FREQ 1_000_000 (0x000f4240) + M8 0x17
    ];
    const ARM_DDI_0528B_TABLE_2_6: [u8; 9] = [0x13, 0xf4, 0x16, 0x32, 0x54, 0x76, 0x48, 0x21, 0x43];
    // Closing packet on SP21: C8(0x15) + D8TS(0xab) + TS(1 nibble, 0x8 -> 0x1238) + NULL.
    const ARM_CLOSE_SP21: [u8; 4] = [0x13, 0xf5, 0xa4, 0x1b];
    const ARM_CLOSE_TS: [u8; 1] = [0x08];
    let mut arm_bytes = Vec::new();
    arm_bytes.extend_from_slice(&SYNC_1MHZ_M8_17);
    arm_bytes.extend_from_slice(&ARM_DDI_0528B_TABLE_2_6);
    arm_bytes.extend_from_slice(&ARM_CLOSE_SP21);
    arm_bytes.extend_from_slice(&ARM_CLOSE_TS);
    let mut arm_events = Vec::new();
    stm::decode(
        &arm_bytes,
        stm::Profile {
            master: Some(0x17),
            ports: [20, 21],
            bits: 16,
            hz: 1_000_000,
        },
        |opening, tick, payload| {
            arm_events.push((opening, tick, payload));
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(
        arm_events,
        vec![
            (
                true,
                0x1234,
                Some(Payload {
                    bits: 32,
                    value: 0x1234_5678,
                    marked: false,
                })
            ),
            (
                false,
                0x1238,
                Some(Payload {
                    bits: 8,
                    value: 0xab,
                    marked: false,
                })
            ),
        ]
    );
}

#[test]
fn all_stimulus_widths_and_compressed_timestamps() {
    // Independent synthetic raw bytes. After the first 56-bit timestamp
    // the packets replace 1, 2, 3, 2, 3, 1 and 2 low nibbles respectively.
    // Some packets cross a half-byte boundary. Do not use the decoder or
    // a packet encoder to derive the expected payloads or timestamps.
    let mut bytes = stream("117");
    bytes.extend_from_slice(&[
        0x4f, 0xc5, 0x9d, 0x6a, 0xc4, 0x82, 0xb0, 0xda, 0x20, 0x02, 0x5f, 0xc3, 0x1b, 0x41, 0x6f,
        0xe8, 0xa6, 0x43, 0x9d, 0x62, 0xfb, 0xd7, 0x62, 0xce, 0x04, 0xf5, 0xb8, 0x97, 0x13, 0x3a,
        0x67, 0x83, 0x29, 0x82, 0x91, 0x65, 0x14, 0x83, 0x10, 0x9a, 0x6c, 0x34, 0x03, 0x1b, 0xb9,
        0x4c, 0x05, 0x30, 0x19, 0x2a, 0xe6, 0x4b, 0x87, 0x92, 0x0a,
    ]);
    let mut events = Vec::new();
    stm::decode(
        &bytes,
        stm::Profile {
            master: Some(0x17),
            ports: [0, 1],
            bits: 56,
            hz: 1_000_000,
        },
        |opening, tick, payload| {
            let p = payload.unwrap();
            assert!(opening);
            events.push((tick, p.bits, p.marked, p.value));
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(
        events,
        [
            (0x009a_64c2_80ba_d022, 8, false, 0x5c),
            (0x009a_64c2_80ba_d024, 16, false, 0x3cb1),
            (0x009a_64c2_80ba_d06b, 32, false, 0x8e6a_34d9),
            (0x009a_64c2_80ba_d763, 64, false, 0xd26e_c405_f8b7_931a),
            (0x009a_64c2_80ba_d781, 8, true, 0x92),
            (0x009a_64c2_80ba_d801, 16, true, 0x5641),
            (0x009a_64c2_80ba_d809, 32, true, 0x9c64_330b),
            (0x009a_64c2_80ba_d89a, 64, true, 0xc450_0391_a26e_b478),
        ]
    );
}

#[test]
fn full_timestamp_then_channel_switch_and_compressed_close() {
    // At 19.2 MHz use a 64-bit TS on port 0 and a two-nibble update on
    // port 1. The 32-tick calibration interval is 1666.67 ns.
    let wide_stream = wire(concat!(
        "fffffffffffffffffffff0 f003 f08 0124f800 141 ",
        "f6 582bc714 e 000000914567129a 0 301 f6 56cb29a1 2 a9",
    ));
    let wide_ref = ReferenceClock {
        before: 0x0000_0091_4567_1290,
        after: 0x0000_0091_4567_12b0,
        hz: 19_200_000,
        elapsed: Duration::from_nanos(1_667),
        tolerance_ppm: 500,
    };
    let wide_route = Stream {
        trace_id: 0x20,
        stm_index: 35,
        event_control: 7,
        hardware_mask: 0,
        stimulus_mask: 3,
        integrity: Integrity::Complete,
        clock: Some(SourceClock {
            bits: 64,
            hz: 19_200_000,
            at_before: wide_ref.before,
            at_after: wide_ref.after,
        }),
    };
    let wide_job = Expected {
        signal: Signal::MmeWrite { buffer: 0 },
        input: Input::Stimulus { master: 0x41 },
        pairs: 1,
    };
    let wide_raw = frames(0x20, &wide_stream);
    let wide_obs = decode(
        manifest(&[wide_job]),
        Capture {
            reference: wide_ref,
            ..capture(&wide_raw, &[wide_route])
        },
    )
    .unwrap();
    let p = wide_obs.pairs[0];
    assert_eq!(p.start.raw_tick, 0x0000_0091_4567_129a);
    assert_eq!(p.end.raw_tick, 0x0000_0091_4567_12a9);
    assert_eq!(
        p.start.stimulus,
        Some(Payload {
            bits: 32,
            value: 0x582b_c714,
            marked: false,
        })
    );
    assert_eq!(
        p.end.stimulus,
        Some(Payload {
            bits: 32,
            value: 0x56cb_29a1,
            marked: false,
        })
    );
}

#[test]
fn reject_nibble_swapped_hardware_events() {
    //    - eDMA Descriptor HE 17 (0x11) -> HE 18 (0x12) via D8MTS and unmarked D32TS
    //    - TPC context HE 3 (0x08, D4TS) -> HE 4 (0x10, D8TS)
    let edma_route = Stream {
        trace_id: 12,
        stm_index: 69,
        hardware_mask: 0x60000,
        ..ROUTE
    };
    let edma_job = Expected {
        signal: Signal::Edma {
            rank: 4,
            boundary: Dma::Descriptor,
        },
        ..TPC
    };
    // Exact raw bytes: ASYNC + VERSION 3 + FREQ(1MHz) + M8(0x80) +
    //   D8MTS(0x11) TS(2)=0xfc + D8MTS(0x12) TS(2)=0x08.
    const EDMA_MARKED_MSN: [u8; 26] = [
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x0f, // ASYNC
        0x0f, 0x30, // VERSION 3
        0x0f, 0x08, 0x00, 0x4f, 0x42, 0x10, 0x08, // FREQ 1_000_000 + M8 0x80
        0x18, 0x21, 0xcf, // D8MTS 0x11, TS(2) 0xfc
        0x18, 0x22, 0x80, // D8MTS 0x12, TS(2) 0x08
    ];
    let edma_obs = decode(
        manifest(&[edma_job]),
        capture(&frames(12, &EDMA_MARKED_MSN), &[edma_route]),
    )
    .unwrap();
    assert_eq!(edma_obs.pairs[0].start.raw_tick, 0xfc);
    assert_eq!(edma_obs.pairs[0].end.raw_tick, 0x08);

    // Negative: swapping D8MTS 0x12 nibbles to LSN-first (0x21 = event 33) MUST fail.
    let mut edma_marked_lsn = EDMA_MARKED_MSN;
    edma_marked_lsn[23] = 0x28; // opcode 8, first nibble 2
    edma_marked_lsn[24] = 0x21; // second nibble 1, TS len 2
    assert!(
        decode(
            manifest(&[edma_job]),
            capture(&frames(12, &edma_marked_lsn), &[edma_route])
        )
        .is_err()
    );

    // Unmarked D32TS bitmasks for eDMA Descriptor HE 17 (0x00020000) / HE 18 (0x00040000).
    let edma_unmarked_msn = stream("180 f6000200002fc f600040000208");
    assert_eq!(
        decode(
            manifest(&[edma_job]),
            capture(&frames(12, &edma_unmarked_msn), &[edma_route])
        )
        .unwrap()
        .pairs
        .len(),
        1
    );
    // Negative: LSN-reversed bitmasks decode as bits 13/14 (outside HE 17/18) and MUST fail.
    let edma_unmarked_lsn = stream("180 f6000020002fc f600004000208");
    assert!(
        decode(
            manifest(&[edma_job]),
            capture(&frames(12, &edma_unmarked_lsn), &[edma_route])
        )
        .is_err()
    );

    // Unmarked TPC HE 3 (D4TS 0x8) -> HE 4 (D8TS 0x10) as raw bytes; LSN-swapped 0x01 fails.
    const TPC_UNMARKED_MSN: [u8; 26] = [
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x0f, // ASYNC
        0x0f, 0x30, // VERSION 3
        0x0f, 0x08, 0x00, 0x4f, 0x42, 0x10, 0x08, // FREQ 1_000_000 + M8 0x80
        0xcf, 0x28, 0x3f, // D4TS 0x8 (bit 3), TS(2) 0xf3
        0x4f, 0x01, 0xe1, // D8TS 0x10 (bit 4), TS(1) 0xe -> 0xfe
    ];
    let tpc_obs = decode(
        manifest(&[TPC]),
        capture(&frames(7, &TPC_UNMARKED_MSN), &[ROUTE]),
    )
    .unwrap();
    assert_eq!(
        (
            tpc_obs.pairs[0].start.raw_tick,
            tpc_obs.pairs[0].end.raw_tick
        ),
        (0xf3, 0xfe)
    );
    let mut tpc_unmarked_lsn = TPC_UNMARKED_MSN;
    tpc_unmarked_lsn[24] = 0x10; // LSN-swapped 0x10 -> nibbles 0, 1 (decodes as 0x01 = bit 0)
    assert!(
        decode(
            manifest(&[TPC]),
            capture(&frames(7, &tpc_unmarked_lsn), &[ROUTE])
        )
        .is_err()
    );
}
