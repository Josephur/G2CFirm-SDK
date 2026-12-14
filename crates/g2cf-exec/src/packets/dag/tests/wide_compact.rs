// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use crate::tpc::{KernelSpec, Operand, U32Slice};

fn publisher_code() -> Span {
    span(13 << 20, 65536)
}

fn publisher(words: u32, offset: u64, after: Vec<usize>) -> Node {
    let slice = U32Slice {
        output: 0,
        offset_scalar: 0,
        words,
    };
    let auth = KernelSpec {
        text_sha384: sha384(&[0; 64]),
        operands: &[Operand::Output(Element::U32)],
        scalar_words: 1,
        validate: |_, _, _| Ok(()),
    }
    .authenticate_u32_slice(Kernel::binary(&[0; 64]).unwrap(), slice)
    .unwrap();
    let (dst, off) = slice
        .descriptor(
            matrix(32),
            matrix(32)
                .subspan(4 * offset, 4 * u64::from(words))
                .unwrap(),
        )
        .unwrap();
    Node {
        op: Operation::Tpc(
            auth.launch(
                &[data(), publisher_code()],
                publisher_code(),
                &[dst],
                &[off],
                IndexSpace {
                    base: [0; 5],
                    grid: [1; 5],
                    box_size: [1; 5],
                    first_tpc: 0,
                },
                Cache::Prefetch,
            )
            .unwrap(),
        ),
        after,
    }
}

fn train(slots: u32, offset: u64, dst: usize, after: Vec<usize>) -> Node {
    let len = u64::from(slots) * 128;
    Node {
        op: Operation::CompactMme(
            CompactTrain::packed(
                64,
                64,
                1,
                slots,
                &[(slots, Input::Bf16)],
                matrix(7).subspan(0, len).unwrap(),
                matrix(8),
                1,
                matrix(dst).subspan(0, len).unwrap(),
                matrix(32)
                    .subspan(4 * offset, 4 * u64::from(slots))
                    .unwrap(),
            )
            .unwrap(),
        ),
        after,
    }
}

fn prepare(nodes: &[Node], policy: Fusion, depth: u32) -> Result<Dag> {
    let pages = Dag::page_count(nodes)?;
    Dag::new_with_capabilities(
        nodes,
        &[data()],
        span(0, (pages * PAGE) as u64),
        &[
            KernelBinding::from_authenticated(code(), &kernel(&[0; 32])),
            KernelBinding::from_authenticated(publisher_code(), &kernel(&[0; 64])),
        ],
        &pool(),
        None,
        Signaling::Fused {
            table: Some(span(10 << 20, PAGE as u64)),
            depth,
            policy,
        },
    )
}

fn wide(nodes: &[Node]) -> Result<Dag> {
    prepare(nodes, Fusion::WidePairs, 128)
}

fn view(d: &Dag, addr: u64, words: usize) -> Vec<u32> {
    let i = (addr - d.storage.address()) as usize;
    d.image[i..i + 4 * words]
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

fn check_table(old: &Dag, d: &Dag) {
    let a = old.compact_plan().unwrap();
    let b = d.compact_plan().unwrap();
    assert_eq!(a.table_bytes, b.table_bytes);
    assert_eq!(a.passthrough_zero_spans, b.passthrough_zero_spans);
    assert_eq!(a.resets_wd_seq, b.resets_wd_seq);
    assert_eq!(a.total_mme_wds, b.total_mme_wds);
    assert_eq!(a.compact_wds, b.compact_wds);
    assert_eq!(old.stock_mme_wds(), d.stock_mme_wds());
    assert_eq!(a.cfg.flags, b.cfg.flags);
    assert_eq!(a.cfg.router_hbm_off, b.cfg.router_hbm_off);
    assert_eq!(a.cfg.router_entries, b.cfg.router_entries);
}

// Independently decode all static descriptor offsets and lengths on both
// CPs. This also covers the static descriptor crossing each 256 B boundary.
fn programs(d: &Dag, job: Job, dynamic: u32, stride: u32, cp: u32) -> Vec<Vec<u32>> {
    let mut output = Vec::new();
    let base = (job.program & !0xffff_ffff) | u64::from(job.ecb);
    let list = view(
        d,
        base + 256 * u64::from(dynamic + stride * cp),
        64 * stride as usize,
    );
    assert_eq!(list[0], (stride << 16) | 32);
    let mut i = 1;
    while list[i] != 0x101 {
        if list[i] & 15 == 1 {
            i += 1 + (list[i] >> 9) as usize;
            continue;
        }
        assert_ne!(i % 64, 63);
        assert_eq!(list[i] & 0xffff, 0xfe15);
        let bytes = (list[i] >> 16) & 8191;
        assert!(bytes > 0 && bytes.is_multiple_of(8));
        output.push(view(
            d,
            job.program + u64::from(list[i + 1]),
            (bytes / 4) as usize,
        ));
        i += 2;
    }
    output
}

#[test]
fn prefix_keeps_every_route_wait_descriptor_and_cursor_slot() {
    for slots in 1..=64u32 {
        for fp32 in [false, true] {
            let lead = if fp32 {
                let c = Fp32Matrix::new(matrix(2).address(), 16384, 64);
                let g = Fp32Gemm::new(1, 64, 64, BLayout::Kn, bf(0), bf(1), c).unwrap();
                Node {
                    op: Operation::Fp32(g),
                    after: vec![],
                }
            } else {
                product(0, 1, 2, vec![])
            };
            let nodes = [
                lead,
                publisher(slots, 1, vec![]),
                train(slots, 1, 9, vec![1]),
            ];
            let old = prepare(&nodes, Fusion::PlannedFastSync, 128).unwrap();
            let d = wide(&nodes).unwrap();
            check_table(&old, &d);
            let r = d.schedule_report().unwrap();
            if slots == 64 {
                assert_eq!(
                    r.blocked_compact_pairs,
                    [(
                        2,
                        PairBlock::Tiles {
                            product: 0,
                            count: 65
                        }
                    )]
                );
                assert_eq!(old.image(), d.image());
                continue;
            }
            assert!(r.blocked_compact_pairs.is_empty());
            assert_eq!(r.groups.len(), 1);
            assert_eq!(
                r.groups[0].kind,
                WorkKind::PublicationWithProduct { product: 0 }
            );
            assert_eq!(r.groups[0].nodes, [0, 1, 2]);
            assert_eq!(d.counters(), [2, 24]);
            assert_eq!(d.increments() + 1, old.increments());
            assert_eq!(d.independent_pairs(), 0);
            let [
                Dispatch::Prefixed([(t, 1, 1), (m, dynamic, stride)]),
                Dispatch::Single(st, 1, 1),
                Dispatch::Single(sm, 1, 1),
            ] = *d.dispatches.as_slice()
            else {
                panic!()
            };
            assert_eq!(
                [t.group, m.group, st.group, sm.group],
                [Group::Tpc, Group::Mme, Group::Tpc, Group::Mme]
            );
            assert!(st.context.is_none() && sm.context.is_none());
            let mut gate = mme_context(CMD_COMMIT);
            gate[1] |= 1 << 24;
            gate[2] = 32;
            let ctx = view(&d, m.context.unwrap(), 18);
            assert_eq!(ctx[..9], gate);
            assert_eq!(ctx[9..], mme_context(CMD_COMMIT));
            let base = m.program & !0xffff_ffff | u64::from(m.ecb);
            let wd = view(&d, base, 5 + slots as usize);
            assert_eq!(wd[0], (dynamic << 16) | 32);
            assert_eq!(&wd[1..4], &[0x101, 0x4853, 0]);
            for (i, &w) in wd[4..].iter().enumerate() {
                // Only WD 0 consumes the DMA, only WD 1 waits on TPC.
                assert_eq!(
                    w,
                    0x12 | (u32::from(i == 0) << 5) | (u32::from(i != 1) << 11)
                );
            }
            let Dispatch::Fused([_, (prior, od, os)]) = old.dispatches[1] else {
                panic!()
            };
            for cp in 0..2 {
                let per_cp = programs(&d, m, dynamic, stride, cp);
                let desc = match &nodes[0].op {
                    Operation::Gemm(g) => g.descriptor(0, cp, 0),
                    Operation::Fp32(g) => g.descriptor(0, cp, 0),
                    _ => panic!(),
                }
                .unwrap();
                assert_eq!(per_cp[0], mme_program(desc.words()).unwrap());
                assert_eq!(per_cp[1..], programs(&old, prior, od, os, cp));
                assert_eq!(per_cp.len(), slots as usize + 1);
            }
            assert_eq!(d.independent_endpoints(), [true, false]);
            d.marked(span(9 << 20, PAGE as u64)).unwrap();
            worker_trace::check_streams(&d, 26);
        }
    }
}

fn tpc(i: usize, after: Vec<usize>) -> Node {
    Node {
        op: add_from(&kernel(&[0; 32]), 20, 40 + i, Cache::Prefetch),
        after,
    }
}

#[test]
fn separate_train_and_tpc_list_in_either_order_cover_the_whole_window() {
    for n in 1..=8 {
        for slots in 1..=64 {
            for tpc_first in [true, false] {
                let mut nodes = vec![train(slots, 0, 9, vec![])];
                for i in 0..n {
                    let prev = if i == 0 {
                        vec![]
                    } else {
                        vec![i - usize::from(tpc_first)]
                    };
                    nodes.push(tpc(i, prev));
                }
                if tpc_first {
                    nodes.rotate_left(1);
                }
                let d = wide(&nodes).unwrap();
                let old = prepare(&nodes, Fusion::PlannedFastSync, 128).unwrap();
                check_table(&old, &d);
                assert!(d.compact_plan().unwrap().resets_wd_seq);
                assert_eq!(d.independent_pairs(), 1);
                assert_eq!(d.counters(), [2, if tpc_first { 0 } else { 24 }]);
                assert_eq!(d.increments() + 1, old.increments());
                let r = d.schedule_report().unwrap();
                assert!(r.blocked_compact_pairs.is_empty());
                let [pair] = &r.groups[..] else { panic!() };
                assert_eq!(
                    pair.kind,
                    WorkKind::IndependentCompact {
                        compact: if tpc_first { n } else { 0 }
                    }
                );
                assert!(pair.nodes.iter().copied().eq(0..=n));
                let Dispatch::Independent([(m, dc, sc), (t, 1, 1)]) = d.dispatches[0] else {
                    panic!()
                };
                let [Dispatch::Single(st, 1, 1), ..] = d.dispatches[1..] else {
                    panic!()
                };
                assert_eq!(
                    (m.group, t.group, st.group),
                    (Group::Mme, Group::Tpc, Group::Mme)
                );
                assert_eq!(view(&d, m.context.unwrap(), 9), mme_context(CMD_COMMIT));
                let od = usize::from(tpc_first);
                let Dispatch::Single(prior, dyn_c, st_c) = old.dispatches[od] else {
                    panic!()
                };
                for cp in 0..2 {
                    assert_eq!(
                        programs(&d, m, dc, sc, cp),
                        programs(&old, prior, dyn_c, st_c, cp)
                    );
                }
                for i in 0..n {
                    let wd = view(&d, t.context.unwrap() + 88 * i as u64, 22);
                    assert_eq!(wd[15] & (1 << 16), u32::from(i != 0) << 16);
                    assert_eq!(
                        wd[17] & 0xffff,
                        match i {
                            0 => 0,
                            1 => 32,
                            _ => 1,
                        }
                    );
                }
                if [1, 31, 32, 60, 61, 63, 64].contains(&slots) {
                    worker_trace::check_streams(&d, 26);
                    d.marked(span(9 << 20, PAGE as u64)).unwrap();
                }
            }
        }
    }
}

#[test]
fn all_crossing_edges_veto_overlap_even_at_a_far_endpoint() {
    for tpc_first in [true, false] {
        for mask in 0u32..256 {
            let mut nodes = (0..8)
                .map(|i| {
                    tpc(
                        i,
                        if !tpc_first && mask & (1 << i) != 0 {
                            vec![0]
                        } else {
                            vec![]
                        },
                    )
                })
                .collect::<Vec<_>>();
            let after = (0..8)
                .filter(|i| tpc_first && mask & (1 << i) != 0)
                .collect();
            let m = train(8, 0, 9, after);
            let compact = if tpc_first { 8 } else { 0 };
            nodes.insert(compact, m);
            let d = wide(&nodes).unwrap();
            assert_eq!(d.independent_pairs(), usize::from(mask == 0));
            let report = d.schedule_report().unwrap();
            if mask != 0 {
                let endpoint = mask.trailing_zeros() as usize;
                let (from, to) = if tpc_first {
                    (endpoint, 8)
                } else {
                    (0, endpoint + 1)
                };
                assert_eq!(
                    report.blocked_compact_pairs,
                    [(compact, PairBlock::Edge { from, to })]
                );
            }
        }
    }
    for mask in 0..4 {
        let mut nodes = [
            product(0, 1, 2, vec![]),
            publisher(8, 1, vec![]),
            train(8, 1, 9, vec![1]),
        ];
        if mask & 1 != 0 {
            nodes[1].after.push(0);
        }
        if mask & 2 != 0 {
            nodes[2].after.push(0);
        }
        let d = wide(&nodes).unwrap();
        let r = d.schedule_report().unwrap();
        assert_eq!(
            d.dispatches
                .iter()
                .any(|s| matches!(s, Dispatch::Prefixed(_))),
            mask == 0
        );
        if mask != 0 {
            let to = if mask & 1 != 0 { 1 } else { 2 };
            assert_eq!(
                r.blocked_compact_pairs,
                [(2, PairBlock::Edge { from: 0, to })]
            );
        }
    }
}

#[test]
fn aliases_missing_producers_and_bypass_writes_cannot_hide_in_a_pair() {
    let mut nodes = [
        product(7, 1, 2, vec![]),
        publisher(8, 1, vec![]),
        train(8, 1, 9, vec![1]),
    ];
    let d = wide(&nodes).unwrap();
    assert_eq!(
        d.schedule_report().unwrap().blocked_compact_pairs,
        [(2, PairBlock::Overlap { left: 0, right: 2 })]
    );
    nodes[0] = product(0, 1, 2, vec![]);
    nodes[2].after.clear();
    assert!(matches!(wide(&nodes), Err(PacketError::Address)));
    nodes[2].after.push(1);
    nodes[1] = publisher(9, 0, vec![]);
    assert!(matches!(wide(&nodes), Err(PacketError::Address)));
    nodes[1] = publisher(8, 1, vec![]);
    nodes[0] = product(0, 1, 7, vec![]);
    assert!(matches!(wide(&nodes), Err(PacketError::Address)));
    let mut pair = [train(8, 0, 9, vec![]), tpc(0, vec![])];
    pair[1].op = add_from(&kernel(&[0; 32]), 8, 20, Cache::Prefetch);
    let d = wide(&pair).unwrap();
    assert_eq!(
        d.schedule_report().unwrap().blocked_compact_pairs,
        [(0, PairBlock::Overlap { left: 0, right: 1 })]
    );
    pair[1].op = add_from(&kernel(&[0; 32]), 9, 20, Cache::Prefetch);
    assert!(matches!(wide(&pair), Err(PacketError::Address)));
    pair[1].op = add_from(&kernel(&[0; 32]), 20, 9, Cache::Prefetch);
    assert!(matches!(wide(&pair), Err(PacketError::Address)));
}

#[test]
fn every_worker_release_and_compact_proof_survives_depth_four_and_ring_wrap() {
    let nodes = [
        product(0, 1, 2, vec![]),
        product(0, 1, 3, vec![0]),
        publisher(16, 2, vec![0]),
        train(8, 2, 9, vec![2]),
        train(8, 10, 10, vec![2, 3]),
        tpc(0, vec![3]),
        product(0, 1, 4, vec![1, 4, 5]),
    ];
    let old = prepare(&nodes, Fusion::PlannedFastSync, 128).unwrap();
    let d = prepare(&nodes, Fusion::WidePairs, 4).unwrap();
    check_table(&old, &d);
    let report = d.schedule_report().unwrap();
    assert!(report.order().eq(0..nodes.len()));
    assert_eq!(
        report.groups[1].kind,
        WorkKind::PublicationWithProduct { product: 1 }
    );
    assert_eq!(
        report.groups[2].kind,
        WorkKind::IndependentCompact { compact: 4 }
    );
    assert!(report.blocked_compact_pairs.is_empty());
    assert_eq!(
        d.windows
            .iter()
            .map(|w| (w.end, w.stock, w.routed, w.counters))
            .collect::<Vec<_>>(),
        [
            (1, 1, 0, [0, 0]),
            (4, 2, 8, [2, 24]),
            (7, 2, 16, [4, 48]),
            (9, 3, 16, [6, 48])
        ]
    );
    for (i, target) in [(1, 0), (4, 24)] {
        let (t, m) = match d.dispatches[i] {
            Dispatch::Prefixed([(t, 1, 1), (m, 1, 1)])
            | Dispatch::Independent([(m, 1, 1), (t, 1, 1)]) => (t, m),
            _ => panic!(),
        };
        assert_eq!(view(&d, t.program, 2), qman_fence3());
        for cp in 0..2 {
            let list = programs(&d, m, 1, 1, cp);
            let p = &list[0];
            assert_eq!(p.len(), 48 + 184 + usize::from(target != 0) * 6);
            for j in 0..12 {
                let addr = sync::fence_address(Group::Tpc, 2 * j + cp);
                let start = 4 * j as usize;
                assert_eq!(p[start..start + 4], sync::message(addr, 1));
            }
            if target != 0 {
                let plan = pool().monitor_plan(1, 0, target, Group::Mme, None).unwrap();
                assert_eq!(p[48..52], pool().arm_message(&plan, cp as usize));
                assert_eq!(p[52..54], qman_fence3());
            }
        }
    }
    let Dispatch::Single(m, 1, 1) = d.dispatches[7] else {
        panic!()
    };
    for cp in 0..2 {
        let p = &programs(&d, m, 1, 1, cp)[0];
        let plan = pool().monitor_plan(1, 0, 48, Group::Mme, None).unwrap();
        assert_eq!(p[..4], pool().arm_message(&plan, cp as usize));
        assert_eq!(p[4..6], qman_fence3());
    }
    let ccbs = d
        .window_ccbs(Ccb::new(u32::MAX - 3, 256, 4).unwrap(), 1, CG, [4, 24], 4)
        .unwrap();
    let mut all = Vec::new();
    for c in ccbs {
        all.extend(c.finish().unwrap());
    }
    let barrier = 6 | (1 << 5) | (29 << 9) | (3 << 23) | (2 << 28);
    assert_eq!(all.iter().filter(|&&w| w == barrier).count(), 2);
    assert!(!all.contains(&(barrier | (1 << 25))));
    worker_trace::check_streams(&d, 56);
    assert!(matches!(
        prepare(&nodes, Fusion::WidePairs, 3),
        Err(PacketError::Completion)
    ));
}

#[test]
fn oversized_lead_prefix_is_not_silently_truncated() {
    for n in 25usize..=26 {
        let mut nodes = (0..n)
            .map(|i| product(0, 1, 100 + i, vec![]))
            .collect::<Vec<_>>();
        nodes.extend([
            product(0, 1, 2, (0..n).collect()),
            publisher(8, n as u64 + 1, vec![0]),
            train(8, n as u64 + 1, 9, vec![n + 1]),
        ]);
        let d = wide(&nodes).unwrap();
        let report = d.schedule_report().unwrap();
        if n == 25 {
            assert_eq!(
                report.groups.last().unwrap().kind,
                WorkKind::PublicationWithProduct { product: n }
            );
        } else {
            assert_eq!(report.blocked_compact_pairs, [(n + 2, PairBlock::Gates(n))]);
        }
    }
}

#[test]
fn product_lists_stop_at_fenced_routes_and_preserve_the_complete_cursor() {
    for n in 2..=64 {
        let mut nodes = (0..n)
            .map(|i| product(0, 1, 40 + i, vec![]))
            .collect::<Vec<_>>();
        // An explicit join consumes every predecessor. There is no
        // independent prefix available even at the end of a long list.
        nodes.push(publisher(8, n as u64, (0..n).collect()));
        nodes.push(train(8, n as u64, 9, vec![n]));
        let control = prepare(&nodes, Fusion::PlannedFastSync, 128).unwrap();
        let d = wide(&nodes).unwrap();
        check_table(&control, &d);
        let report = d.schedule_report().unwrap();
        assert!(report.order().eq(0..n + 2));
        assert_eq!(report.groups.len(), n.div_ceil(31) + 1);
        for (j, g) in report.groups.iter().take(n.div_ceil(31)).enumerate() {
            let len = (n - 31 * j).min(31);
            assert_eq!(g.nodes.len(), len);
            assert_eq!(
                g.kind,
                if len == 1 {
                    WorkKind::Matrix
                } else {
                    WorkKind::MatrixRun
                }
            );
        }
        assert_eq!(report.groups.last().unwrap().kind, WorkKind::Publication);
        assert_eq!(
            control.increments() - d.increments(),
            (n - n.div_ceil(31)) as u32
        );
        // Now the final product is independent. The remaining list
        // must end before it, with that WD occupying the original slot.
        nodes[n].after.pop();
        let d = wide(&nodes).unwrap();
        check_table(&control, &d);
        let r = d.schedule_report().unwrap();
        assert!(r.order().eq(0..n + 2));
        assert_eq!(
            r.groups.last().unwrap().kind,
            WorkKind::PublicationWithProduct { product: n - 1 }
        );
    }
}

#[test]
fn wide_fork_uses_full_list_capacity_and_reserves_a_free_publisher_neighbor() {
    let k = kernel(&[0; 32]);
    for n in [2, 3, 8, 9, 16, 31] {
        for blocked in [false, true] {
            let mut nodes = triples(&k, 1);
            nodes.extend((1..n).map(|i| product(3, 1, 100 + i, vec![1])));
            let offset = n as u64 + 1;
            let writer = nodes.len();
            let last = writer - 1;
            nodes.push(publisher(
                8,
                offset,
                if blocked { vec![last] } else { vec![2] },
            ));
            nodes.push(train(8, offset, 9, vec![writer]));
            let d = wide(&nodes).unwrap();
            let report = d.schedule_report().unwrap();
            assert_eq!(
                report.groups[0].kind,
                WorkKind::MatrixToTpc { first_reader: 2 }
            );
            let readers = if blocked { n } else { n - 1 };
            assert_eq!(report.groups[1].nodes, (2..readers + 2).collect::<Vec<_>>());
            assert_eq!(
                report.groups[1].kind,
                if readers == 1 {
                    WorkKind::Matrix
                } else {
                    WorkKind::MatrixRun
                }
            );
            let Dispatch::Single(job, dyn_c, st_c) = d.dispatches[2] else {
                panic!()
            };
            for cp in 0..2 {
                let lists = programs(&d, job, dyn_c, st_c, cp);
                let arm = pool().monitor_plan(1, 0, 24, Group::Mme, None).unwrap();
                assert_eq!(lists[0][..4], pool().arm_message(&arm, cp as usize));
                assert_eq!(lists[0][4..6], qman_fence3());
            }
            if blocked {
                assert_eq!(report.groups[2].kind, WorkKind::Publication);
                assert_eq!(
                    report.blocked_compact_pairs,
                    [(
                        writer + 1,
                        PairBlock::Edge {
                            from: last,
                            to: writer
                        }
                    )]
                );
            } else {
                assert_eq!(
                    report.groups[2].kind,
                    WorkKind::PublicationWithProduct { product: last }
                );
                assert!(report.blocked_compact_pairs.is_empty());
            }
            assert_eq!(d.compact_plan().unwrap().total_mme_wds, n as u32 + 9);
        }
    }
}

#[test]
fn route_signals_keep_the_reset_dispatch_the_terminal_dispatch_and_every_external_wait() {
    let trimmed = |nodes: &[Node]| prepare(nodes, Fusion::RoutedSync, 128).unwrap();
    let one = [publisher(8, 0, vec![]), train(8, 0, 9, vec![0])];
    let old = wide(&one).unwrap();
    let d = trimmed(&one);
    assert!(d.compact_plan().unwrap().resets_wd_seq);
    assert_eq!(d.image(), old.image());
    assert_eq!((d.increments(), d.counters()), (3, [2, 24]));

    for slots in 1..=64 {
        for prefix in [false, true] {
            // A routed tail has no external consumer of its writer.
            // Its MME must still publish after the virtual wait.
            let nodes = [
                product(0, 1, 2, vec![]),
                publisher(slots, 1, if prefix { vec![] } else { vec![0] }),
                train(slots, 1, 9, vec![1]),
            ];
            let old = wide(&nodes).unwrap();
            let d = trimmed(&nodes);
            check_table(&old, &d);
            assert_eq!(d.schedule_report(), old.schedule_report());
            assert_eq!(d.increments() + 1, old.increments());
            assert_eq!(d.counters(), [2, 0]);
            let end = d.image.len() - PAGE;
            assert_eq!(d.image[..end], old.image[..end]);
            assert_eq!(d.image[end..], old.image[end + PAGE..]);
            let Dispatch::Single(tail, 1, 1) = d.dispatches.last().unwrap() else {
                panic!()
            };
            assert_eq!(tail.group, Group::Mme);
            assert!(tail.context.is_none());
            assert_eq!(view(&d, tail.program, 4), pool().signal(0).unwrap());
        }
    }

    // One writer, two trains. The first train still consumes the virtual
    // wait and the second still needs a physical target on both CPs.
    let nodes = [
        publisher(16, 0, vec![]),
        train(8, 0, 9, vec![0]),
        train(8, 8, 10, vec![0, 1]),
        tpc(0, vec![1]),
        product(0, 1, 2, vec![2, 3]),
    ];
    let old = wide(&nodes).unwrap();
    let d = prepare(&nodes, Fusion::RoutedSync, 4).unwrap();
    check_table(&old, &d);
    assert_eq!(d.schedule_report(), old.schedule_report());
    assert_eq!(d.counters(), [2, 48]);
    assert_eq!(d.increments() + 2, old.increments());
    assert_eq!(
        d.windows
            .iter()
            .map(|w| (w.end, w.routed, w.stock, w.counters))
            .collect::<Vec<_>>(),
        [(2, 8, 0, [0, 24]), (4, 16, 0, [0, 48]), (6, 16, 1, [2, 48])]
    );
    let [
        Dispatch::Fused([_, (first, ..)]),
        Dispatch::Single(signal, ..),
        Dispatch::Independent([(second, ds, ss), (reader, ..)]),
        Dispatch::Single(..),
        Dispatch::Single(last, dl, sl),
        Dispatch::Single(..),
    ] = *d.dispatches.as_slice()
    else {
        panic!()
    };
    let mut wait = mme_context(CMD_COMMIT);
    wait[1] |= 1 << 24;
    wait[2] = 32;
    assert_eq!(view(&d, first.context.unwrap(), 9), wait);
    assert_eq!(view(&d, signal.program, 4), pool().signal(1).unwrap());
    assert_eq!(view(&d, reader.program, 2), qman_fence3());
    for cp in 0..2 {
        let p = &programs(&d, second, ds, ss, cp)[0];
        for rank in 0..12 {
            let addr = sync::fence_address(Group::Tpc, rank * 2 + cp);
            let i = rank as usize * 4;
            assert_eq!(p[i..i + 4], sync::message(addr, 1));
        }
        let last = programs(&d, last, dl, sl, cp);
        for (wait, target) in [(&p[48..], 24), (&last[0][..], 48)] {
            let arm = pool().monitor_plan(1, 0, target, Group::Mme, None).unwrap();
            assert_eq!(wait[..4], pool().arm_message(&arm, cp as usize));
            assert_eq!(wait[4..6], qman_fence3());
        }
    }
    worker_trace::check_streams(&d, 54);
}

#[test]
fn routed_sync_removes_only_unobserved_publications_including_inside_an_overlap() {
    for width in [1, 8, 16, 31, 62, 63] {
        for blocked in [false, true] {
            let mut nodes = vec![
                product(0, 1, 2, vec![]),
                publisher(width, 1, if blocked { vec![0] } else { vec![] }),
                train(width, 1, 9, vec![1]),
                product(0, 1, 3, vec![0, 2]),
            ];
            for external in [false, true] {
                if external {
                    nodes[3].after.push(1);
                }
                let old = wide(&nodes).unwrap();
                let d = prepare(&nodes, Fusion::RoutedSync, 128).unwrap();
                check_table(&old, &d);
                assert_eq!(old.schedule_report(), d.schedule_report());
                assert_eq!(d.counters(), [2, if external { 24 } else { 0 }]);
                assert_eq!(d.increments() + 2 - u32::from(external), old.increments());
                let Dispatch::Single(reader, dc, sc) = d.dispatches[d.dispatches.len() - 2] else {
                    panic!()
                };
                for cp in 0..2 {
                    let list = programs(&d, reader, dc, sc, cp);
                    if external {
                        let arm = pool().monitor_plan(1, 0, 24, Group::Mme, None).unwrap();
                        assert_eq!(list[0][..4], pool().arm_message(&arm, cp as usize));
                        assert_eq!(list[0][4..6], qman_fence3());
                    } else {
                        assert_eq!(list[0].len(), 184);
                    }
                }
            }
        }
    }
}

#[test]
fn copy_and_publication_keep_three_physical_targets_across_windows() {
    let copy = |a, b, after| Node {
        op: Operation::Edma(
            EdmaTransfer::linear(matrix(a), matrix(b), 8192, Element::Bf16).unwrap(),
        ),
        after,
    };
    for policy in [Fusion::Independent, Fusion::FastSync] {
        for first in [true, false] {
            let nodes = if first {
                vec![
                    copy(14, 15, vec![]),
                    publisher(8, 0, vec![]),
                    train(8, 0, 9, vec![1]),
                    copy(15, 16, vec![0, 1, 2]),
                ]
            } else {
                vec![
                    publisher(8, 0, vec![]),
                    train(8, 0, 9, vec![0]),
                    copy(14, 15, vec![]),
                    copy(15, 16, vec![0, 1, 2]),
                ]
            };
            let dag = prepare(&nodes, policy, 4).unwrap();
            assert_eq!(dag.three_way_dispatches(), 1);
            assert_eq!(dag.counters(), [2, 24]);
            assert_eq!(dag.edma_counter(), 10);
            assert_eq!(dag.windows.len(), 2);
            assert_eq!(
                dag.windows[0],
                Window {
                    end: 3,
                    edma: 5,
                    edma_bank: 0,
                    stock: 0,
                    routed: 8,
                    counters: [2, 24]
                }
            );
            assert_eq!(
                dag.windows[1],
                Window {
                    end: 4,
                    edma: 10,
                    edma_bank: 0,
                    stock: 0,
                    routed: 8,
                    counters: [2, 24]
                }
            );
            assert!(matches!(
                prepare(&nodes, policy, 3),
                Err(PacketError::Completion)
            ));
        }
        let chain = [
            copy(14, 15, vec![]),
            publisher(8, 0, vec![0]),
            train(8, 0, 9, vec![1]),
            copy(15, 16, vec![2]),
        ];
        let dag = prepare(&chain, policy, 5).unwrap();
        assert_eq!(dag.three_way_dispatches(), 0);
        assert_eq!(
            dag.windows.iter().map(|w| w.edma).collect::<Vec<_>>(),
            [5, 5, 10]
        );
        // Both release CPs must first wait for all five copy completions.
        let Dispatch::Single(relay, ..) = dag.dispatches[1] else {
            panic!("missing TPC relay")
        };
        let plan = pool().monitor_plan(2, 0, 5, Group::Mme, None).unwrap();
        assert_eq!(view(&dag, relay.program, 4), pool().arm_message(&plan, 0));
    }
}
