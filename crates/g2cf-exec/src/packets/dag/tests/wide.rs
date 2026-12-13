// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

fn tpc(k: &Authenticated<'_>, output: usize) -> Node {
    Node {
        op: add_from(k, 0, output, Cache::Prefetch),
        after: vec![],
    }
}

fn weights() -> Span {
    span(40 << 20, 16 << 20)
}

fn big(output: usize, fp32: bool, reduce: bool) -> Node {
    let a = Bf16Matrix::new(matrix(1).address(), 8192, 4096);
    let b = Bf16Matrix::new(weights().address(), weights().bytes(), 2048);
    let op = if fp32 {
        let c = Fp32Matrix::new(matrix(output).address(), 8192, 2048);
        let g = Fp32Gemm::new(1, 4096, 2048, BLayout::Kn, a, b, c).unwrap();
        if reduce {
            Operation::Reduction(PairedReduction::fp32(g).unwrap())
        } else {
            Operation::Fp32(g)
        }
    } else {
        let c = Bf16Matrix::new(matrix(output).address(), 4096, 2048);
        let g = Gemm::bf16(1, 4096, 2048, a, b, c).unwrap();
        if reduce {
            Operation::Reduction(PairedReduction::bf16(g).unwrap())
        } else {
            Operation::Gemm(g)
        }
    };
    Node { op, after: vec![] }
}

fn wide(nodes: &[Node], k: &Authenticated<'_>) -> Result<Dag> {
    Dag::new_wide_pairs(
        nodes,
        &[data(), weights()],
        commands(),
        &[(code(), k)],
        &pool(),
    )
}

#[test]
fn every_size_and_input_order_preserve_worker_commands_and_credit_limits() {
    let k = kernel(&[0; 32]);
    for matrices in 2..=8 {
        for launches in 1..=8 {
            for tpc_first in [false, true] {
                let mut nodes = (0..matrices)
                    .map(|i| product(0, 1, 2 + i, vec![]))
                    .collect::<Vec<_>>();
                nodes.extend((0..launches).map(|i| tpc(&k, 40 + i)));
                if tpc_first {
                    nodes.rotate_left(matrices);
                }
                let d = wide(&nodes, &k).unwrap();
                assert_eq!(
                    (d.increments(), d.independent_pairs(), d.stock_mme_wds()),
                    (1, 1, matrices as u32)
                );
                let report = d.schedule_report().unwrap();
                assert!(report.order().eq(0..nodes.len()));
                let [group] = report.groups.as_slice() else {
                    panic!()
                };
                assert_eq!(
                    group.kind,
                    WorkKind::IndependentRun {
                        first_product: if tpc_first { launches } else { 0 },
                        products: matrices,
                        descriptors: matrices as u32
                    }
                );
                let [Dispatch::Independent([(m, 1, 1), (t, 1, 1)])] = d.dispatches.as_slice()
                else {
                    panic!()
                };
                assert_eq!((m.group, t.group), (Group::Mme, Group::Tpc));
                let units = d
                    .image
                    .chunks_exact(4)
                    .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                    .collect::<Vec<_>>();
                for cp in 0..2 {
                    for (i, node) in nodes
                        .iter()
                        .filter(|n| matches!(n.op, Operation::Gemm(_)))
                        .enumerate()
                    {
                        let Operation::Gemm(g) = &node.op else {
                            unreachable!()
                        };
                        let at = 184 * (cp * matrices + i);
                        let program =
                            mme_program(g.descriptor(0, cp as u32, 0).unwrap().words()).unwrap();
                        assert_eq!(units[at..at + 184], program);
                    }
                }
                worker_trace::check_streams(&d, 26);
                let encode = |depth| {
                    d.enqueue(
                        Ccb::new(u32::MAX - 3, 256, 4).unwrap(),
                        1,
                        CG,
                        [4, 24],
                        depth,
                    )
                };
                assert!(matches!(encode(1), Err(PacketError::Completion)));
                let cmd = encode(2).unwrap().finish().unwrap();
                let expected = 6 | (1 << 5) | (29 << 9) | (3 << 23) | (2 << 28);
                assert_eq!(cmd.iter().filter(|&&w| w == expected).count(), 1);
                assert!(!cmd.contains(&(expected | (1 << 25))));
            }
        }
    }
}

#[test]
fn two_tile_products_and_indivisible_reductions_preserve_both_static_programs() {
    let k = kernel(&[0; 32]);
    for fp32 in [false, true] {
        for reduce in [false, true] {
            for reverse in [false, true] {
                let mut nodes = vec![big(4, fp32, reduce)];
                nodes.extend((0..8).map(|i| tpc(&k, 20 + i)));
                if reverse {
                    nodes.rotate_left(1);
                }
                let product = if reverse { 8 } else { 0 };
                let d = wide(&nodes, &k).unwrap();
                let base = Dag::new_planned_fast_sync(
                    &nodes,
                    &[data(), weights()],
                    commands(),
                    &[(code(), &k)],
                    &pool(),
                )
                .unwrap();
                assert_eq!(base.independent_pairs(), 0);
                assert_eq!(
                    (d.increments(), d.independent_pairs(), d.stock_mme_wds()),
                    (1, 1, 2)
                );
                assert_eq!(d.tpc_train_lengths(), [8]);
                let [Dispatch::Independent([(m, 1, 1), _])] = d.dispatches.as_slice() else {
                    panic!()
                };
                let report = d.schedule_report().unwrap();
                assert_eq!(
                    report.groups[0].kind,
                    if reduce {
                        WorkKind::IndependentReduction { product }
                    } else {
                        WorkKind::IndependentRun {
                            first_product: product,
                            products: 1,
                            descriptors: 2,
                        }
                    }
                );
                let raw = words(&d, 0);
                for engine in 0..2 {
                    for i in 0..2 {
                        let desc = match &nodes[product].op {
                            Operation::Reduction(r) => r.descriptors(engine).unwrap()[i].clone(),
                            Operation::Gemm(g) => g.descriptor(i as u32, engine, 0).unwrap(),
                            Operation::Fp32(g) => g.descriptor(i as u32, engine, 0).unwrap(),
                            _ => unreachable!(),
                        };
                        let at = (engine as usize * 2 + i) * 184;
                        assert_eq!(raw[at..at + 184], mme_program(desc.words()).unwrap());
                    }
                }
                let ctx = ((m.context.unwrap() - BASE) / 4) as usize;
                let ecb = ((m.ecb - BASE as u32) / 4) as usize;
                let full = mme_context(CMD_COMMIT);
                if reduce {
                    let mut part = full;
                    part[1] = 1;
                    assert_eq!(raw[ctx..ctx + 9], part);
                    assert_eq!(raw[ctx + 9..ctx + 18], full);
                } else {
                    assert_eq!(raw[ctx..ctx + 9], full);
                }
                assert_eq!((raw[ecb + 2] >> 8) & 1023, if reduce { 72 } else { 36 });
                assert_eq!(raw[ecb + 4], 2 | (1 << 4) | (1 << 5));
                assert_eq!(raw[ecb + 5], 2 | (1 << 4) | (u32::from(reduce) << 11));
                worker_trace::check_streams(&d, 26);
            }
        }
    }
}

#[test]
fn stage_forks_keep_every_control_and_relay_across_successive_lists() {
    let k = kernel(&[0; 32]);
    for (products, adds, reverse, large) in [
        (2, 1, false, None),
        (4, 4, true, None),
        (8, 8, false, None),
        (1, 4, false, Some((false, false))),
        (1, 8, true, Some((true, false))),
        (1, 4, true, Some((false, true))),
        (1, 8, false, Some((true, true))),
    ] {
        let mut nodes = Vec::new();
        let mut after = Vec::new();
        const STAGES: usize = 10;
        for _ in 0..STAGES {
            let start = nodes.len();
            let first = start + if reverse { 0 } else { products };
            for _ in 0..products {
                let c = nodes.len() + 4;
                let mut m = if let Some((fp32, red)) = large {
                    big(c, fp32, red)
                } else {
                    product(0, 1, c, vec![])
                };
                m.after = after.clone();
                nodes.push(m);
            }
            for j in 0..adds {
                let mut t = tpc(&k, nodes.len() + 4);
                t.after = if j == 0 {
                    after.clone()
                } else {
                    vec![first + j - 1]
                };
                nodes.push(t);
            }
            if reverse {
                nodes[start..].rotate_left(products);
            }
            after = (start..nodes.len()).collect();
        }
        let d = wide(&nodes, &k).unwrap();
        let original = Dag::new_planned_fast_sync(
            &nodes,
            &[data(), weights()],
            commands(),
            &[(code(), &k)],
            &pool(),
        )
        .unwrap();
        assert!(original.increments() < 128);
        assert!(original.increments() > d.increments());
        let expected = large.map_or(products, |(_, red)| 1 + usize::from(!red));
        let original_tpc_lists = STAGES * adds
            - original
                .tpc_train_lengths()
                .iter()
                .map(|&size| usize::from(size) - 1)
                .sum::<usize>();
        worker_trace::check_streams(&original, 24 * original_tpc_lists + STAGES * 2 * expected);
        worker_trace::check_streams(&d, STAGES * 26);
        assert_eq!(d.independent_pairs(), STAGES, "{products} {adds} {reverse}");
        assert_eq!(d.increments(), 2 * STAGES as u32 - 1);
        assert_eq!(d.counters(), [0, (STAGES as u32 - 1) * 24]);
        assert_eq!(d.schedule_report().unwrap().groups.len(), STAGES);
        for i in 1..STAGES {
            let Dispatch::Independent([(m, 1, 1), (t, 1, 1)]) = d.dispatches[2 * i] else {
                panic!()
            };
            let wds = if large.is_some() { 2 } else { products };
            let stride = (wds * 184 + 54) * 4;
            let offset = (m.program - BASE) as usize;
            assert_eq!(m.program_bytes, 952);
            for cp in 0..2 {
                let pos = offset + cp * stride;
                let words = d.image[pos..pos + 216]
                    .chunks_exact(4)
                    .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
                    .collect::<Vec<_>>();
                for rank in 0..12 {
                    assert_eq!(
                        words[4 * rank..4 * rank + 4],
                        sync::message(sync::fence_address(Group::Tpc, (2 * rank + cp) as u32), 1)
                    );
                }
                let arm = pool()
                    .monitor_plan(1, 0, 24 * i as u32, Group::Mme, None)
                    .unwrap();
                assert_eq!(words[48..52], pool().arm_message(&arm, cp));
                assert_eq!(words[52..54], qman_fence3());
            }
            assert_eq!(
                words(&d, (t.program - BASE) as usize / PAGE)[..2],
                qman_fence3()
            );
        }
    }
}

#[test]
fn reject_missing_data_edges_and_never_hide_an_internal_ordering_requirement() {
    let k = kernel(&[0; 32]);
    let mut nodes = [
        tpc(&k, 3),
        product(0, 1, 4, vec![]),
        product(3, 1, 5, vec![]),
    ];
    assert!(matches!(wide(&nodes, &k), Err(PacketError::Address)));
    nodes[2].after = vec![0];
    let d = wide(&nodes, &k).unwrap();
    assert_eq!(d.independent_pairs(), 1);
    let report = d.schedule_report().unwrap();
    assert_eq!(report.groups[0].nodes, [0, 1]);
    assert_eq!(report.groups[1].nodes, [2]);
    nodes[2] = product(0, 1, 4, vec![0, 1]);
    assert!(matches!(wide(&nodes, &k), Err(PacketError::Address)));

    // Implicit serialization inside a list must never stand in for a
    // cross-list dependency. The last TPC is a control-only predecessor.
    let mut nodes = (0..8).map(|i| tpc(&k, 20 + i)).collect::<Vec<_>>();
    let mut r = big(2, false, true);
    r.after = vec![7];
    nodes.push(r);
    let d = wide(&nodes, &k).unwrap();
    assert_eq!(d.independent_pairs(), 0);
    assert_eq!(d.counters(), [0, 24]);
    let reason = d.schedule_report().unwrap().groups[0].kind;
    assert_eq!(reason, WorkKind::Tpc(PairBlock::Edge { from: 7, to: 8 }));

    let mut large = vec![tpc(&k, 31)];
    large.push(Node {
        op: Operation::Gemm(
            Gemm::contiguous(
                513,
                64,
                64,
                Input::Bf16,
                matrix(2).address(),
                matrix(12).address(),
                matrix(16).address(),
            )
            .unwrap(),
        ),
        after: vec![],
    });
    let d = wide(&large, &k).unwrap();
    assert_eq!(d.stock_mme_wds(), 9);
    assert_eq!(d.independent_pairs(), 0);
    assert_eq!(
        d.schedule_report().unwrap().groups[0].kind,
        WorkKind::Tpc(PairBlock::Tiles {
            product: 1,
            count: 9
        })
    );
}

#[test]
fn standalone_matrix_lists_keep_every_input_gate_and_wait_for_all_consumers() {
    let k = kernel(&[0; 32]);
    for n in 2..=64usize {
        // A TPC producer, any number of completely independent products,
        // then a TPC joining the entire set. Distinct outputs make a missed
        // final read visible even if the shared input address is unchanged.
        let mut nodes = vec![tpc(&k, 2)];
        for j in 0..n {
            nodes.push(product(2, 1, 3 + j, vec![0]));
        }
        nodes.push(Node {
            op: add_from(&k, 3 + n - 1, 80, Cache::Resident),
            after: (1..=n).collect(),
        });
        let d = wide(&nodes, &k).unwrap();
        let count = n.div_ceil(31);
        let r = d.schedule_report().unwrap();
        assert_eq!(d.independent_pairs(), 0);
        assert_eq!(d.stock_mme_wds(), n as u32);
        assert_eq!(d.increments(), 4 + count as u32);
        assert_eq!(r.groups.len(), 2 + count);
        assert!(r.order().eq(0..n + 2));
        for (part, g) in r.groups[1..=count].iter().enumerate() {
            let size = (n - 31 * part).min(31);
            assert_eq!(g.nodes.len(), size);
            assert_eq!(
                g.kind,
                if size == 1 {
                    WorkKind::Matrix
                } else {
                    WorkKind::MatrixRun
                }
            );
            let Dispatch::Single(job, 1, 1) = d.dispatches[2 + part] else {
                panic!()
            };
            assert_eq!(job.group, Group::Mme);
            // The first CP pair acquires the TPC signal. Later matrix
            // lists all follow the same fenced group.
            assert_eq!(job.program_bytes, 736 + 24 * u32::from(part == 0));
        }
        let Dispatch::Single(relay, 1, 1) = d.dispatches[2 + count] else {
            panic!()
        };
        assert!(relay.context.is_none() && relay.per_engine && relay.program_bytes == 192);
        worker_trace::check_streams(&d, 48 + 2 * count);
        d.marked(span(9 << 20, PAGE as u64)).unwrap();
    }
}

#[test]
fn keep_distinct_edges_and_preserve_explicit_pair_opportunities() {
    let k = kernel(&[0; 32]);
    let nodes = [
        product(0, 1, 2, vec![]),
        product(0, 1, 3, vec![]),
        product(0, 1, 4, vec![0, 1]),
        product(0, 1, 5, vec![1, 0]),
        product(0, 1, 6, vec![4]),
        product(0, 1, 7, vec![4]),
    ];
    assert!(matches!(wide(&nodes, &k), Err(PacketError::Job)));
    let mut nodes = nodes;
    nodes[4].after = vec![2];
    nodes[5].after = vec![2];
    let d = wide(&nodes, &k).unwrap();
    assert_eq!(
        d.schedule_report()
            .unwrap()
            .groups
            .iter()
            .map(|g| g.nodes.clone())
            .collect::<Vec<_>>(),
        [vec![0, 1], vec![2], vec![3], vec![4, 5]]
    );
    nodes[5].op = product(6, 1, 7, vec![]).op;
    assert!(matches!(wide(&nodes, &k), Err(PacketError::Address)));
    nodes[5].after = vec![4];
    let d = wide(&nodes, &k).unwrap();
    assert_eq!(d.increments(), 5);
    let nodes = [
        product(0, 1, 3, vec![]),
        product(0, 1, 4, vec![]),
        tpc(&k, 5),
    ];
    let d = wide(&nodes, &k).unwrap();
    assert_eq!(d.independent_pairs(), 1);
    assert_eq!(d.increments(), 1);
}

#[test]
fn fp32_disjoint_operand_partitions_keep_both_layouts_and_no_implicit_edges() {
    let k = kernel(&[0; 32]);
    for layout in [BLayout::Kn, BLayout::Nk] {
        let mut nodes = vec![tpc(&k, 2)];
        for half in 0..2 {
            let base = matrix(2).address() + half * 4096;
            let a = Bf16Matrix::new(base, 2048, 64);
            let b = Bf16Matrix::new(
                base + 2048,
                2048,
                if layout == BLayout::Kn { 16 } else { 64 },
            );
            let c = Fp32Matrix::new(matrix(3 + half as usize).address(), 1024, 16);
            let g = Fp32Gemm::new(16, 64, 16, layout, a, b, c).unwrap();
            nodes.push(Node {
                op: Operation::Fp32(g),
                after: vec![0],
            });
        }
        let d = wide(&nodes, &k).unwrap();
        let r = d.schedule_report().unwrap();
        assert_eq!(r.groups[1].kind, WorkKind::MatrixRun);
        assert_eq!(r.groups[1].nodes, [1, 2]);
        let Dispatch::Single(m, 1, 1) = d.dispatches[2] else {
            panic!()
        };
        let p = words(&d, ((m.program - BASE) as usize) / PAGE);
        for cp in 0..2 {
            let base = cp * (6 + 2 * 184);
            let mon = pool().monitor_plan(1, 0, 24, Group::Mme, None).unwrap();
            assert_eq!(p[base..base + 4], pool().arm_message(&mon, cp));
            assert_eq!(p[base + 4..base + 6], qman_fence3());
            for i in 0..2 {
                let Operation::Fp32(g) = &nodes[1 + i].op else {
                    panic!()
                };
                let off = base + 6 + i * 184;
                let desc = g.descriptor(0, cp as u32, 0).unwrap();
                assert_eq!(p[off..off + 184], mme_program(desc.words()).unwrap());
            }
        }
        worker_trace::check_streams(&d, 26);
        nodes[2].after.clear();
        assert!(matches!(wide(&nodes, &k), Err(PacketError::Address)));
    }
}

#[test]
fn distinguish_product_tiles_from_one_paired_reduction_and_skip_static_lists() {
    use DispatchInfo::{Signal, TpcRelay, Work};
    let k = kernel(&[0; 32]);
    let mut nodes = [big(2, true, false), tpc(&k, 40), big(3, false, true)];
    nodes[1].after = vec![0];
    nodes[2].after = vec![1];
    let d = wide(&nodes, &k).unwrap();
    assert_eq!(
        d.dispatch_map().unwrap(),
        [
            Work { group: 0, tile: 0 },
            Work { group: 0, tile: 1 },
            TpcRelay,
            Work { group: 1, tile: 0 },
            Signal(Group::Tpc),
            Work { group: 2, tile: 0 }
        ]
    );
    worker_trace::check_streams(&d, 30);
    let report = d.schedule_report().unwrap();
    let mut bad = d.dispatches.clone();
    bad.remove(1);
    assert!(report.index_dispatches(&nodes, &bad).is_err());
    bad.push(d.dispatches[0]);
    assert!(report.index_dispatches(&nodes, &bad).is_err());
    let mut extra = d.dispatches.clone();
    extra.push(d.dispatches[0]);
    assert!(report.index_dispatches(&nodes, &extra).is_err());
    let plain = Dag::new(
        &nodes,
        &[data(), weights()],
        commands(),
        &[(code(), &k)],
        &pool(),
    )
    .unwrap();
    assert!(plain.schedule_report().is_none());
    assert_eq!(
        plain.dispatch_map().unwrap().len(),
        plain.increments() as usize
    );
    assert_eq!(plain.dispatch_nodes(0), Some([0].as_slice()));
    assert_eq!(plain.dispatch_nodes(1), Some([0].as_slice()));
    assert!(plain.dispatch_nodes(2).is_none());
    worker_trace::check_streams(&plain, 30);
    assert!(plain.dispatch_nodes(usize::MAX).is_none());
    let compact = wide(&[big(2, true, false), tpc(&k, 40)], &k).unwrap();
    assert_eq!(
        compact.dispatch_map().unwrap(),
        [Work { group: 0, tile: 0 }]
    );
    worker_trace::check_streams(&compact, 26);
}
