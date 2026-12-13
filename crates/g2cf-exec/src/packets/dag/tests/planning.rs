// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

fn plan(nodes: &[Node], k: &Authenticated<'_>) -> Result<Dag> {
    Dag::new_planned(nodes, &[data()], commands(), &[(code(), k)], &pool())
}
fn tpc(k: &Authenticated<'_>, src: usize, dst: usize, after: Vec<usize>) -> Node {
    Node {
        op: add_from(k, src, dst, Cache::Prefetch),
        after,
    }
}

#[test]
fn scattered_triples_equal_the_existing_hand_ordered_commands_including_wrap() {
    let k = kernel(&[0; 32]);
    for n in [1, 2, 7, 8, 9, 16, 23] {
        let mut nodes = triples(&k, n);
        nodes.sort_by_key(|node| match node.op {
            Operation::Tpc(_) => 1,
            _ if node.after.is_empty() => 0,
            _ => 2,
        });
        for (input, node) in nodes[n..].iter_mut().enumerate() {
            node.after = vec![input];
        }
        let d = plan(&nodes, &k).unwrap();
        let report = d.schedule_report().unwrap();
        assert_eq!(report.validated_order, (0..3 * n).collect::<Vec<_>>());
        assert!(report.blocked_chains.is_empty());
        assert!(
            report
                .order()
                .eq((0..n).flat_map(|i| [i, n + i, 2 * n + i]))
        );
        assert_eq!(d.fused_chains(), n);
        assert_eq!(d.increments(), n as u32);
        assert_eq!(d.stock_mme_wds(), 2 * n as u32);
        let reference = Dag::new_independent(
            &triples(&k, n),
            &[data()],
            commands(),
            &[(code(), &k)],
            &pool(),
        )
        .unwrap();
        assert_eq!(d.image(), reference.image());
        assert!(reference.schedule_report().is_none());
        for pi in [0, 248, 65532, u32::MAX - 3] {
            let ccb = |d: &Dag| {
                d.enqueue(Ccb::new(pi, 256, 4).unwrap(), 1, CG, [4, 24], 128)
                    .unwrap()
                    .finish()
                    .unwrap()
            };
            assert_eq!(ccb(&d), ccb(&reference));
        }
    }
}

#[test]
fn monitors_and_control_only_dependencies_remain_explicit() {
    let k = kernel(&[0; 32]);
    let mut nodes = triples(&k, 1);
    nodes.push(product(2, 1, 5, vec![0]));
    let d = plan(&nodes, &k).unwrap();
    let r = d.schedule_report().unwrap();
    assert_eq!(
        r.blocked_chains,
        [(1, ChainBlock::Consumers { node: 0, count: 2 })]
    );
    assert_eq!(r.groups[1].kind, WorkKind::Independent { product: 3 });
    nodes[3].after.push(1);
    let protected = plan(&nodes, &k).unwrap();
    assert_eq!(
        protected.schedule_report().unwrap().groups[1].kind,
        WorkKind::Tpc(PairBlock::Edge { from: 0, to: 1 })
    );
    assert_eq!(d.fused_chains(), 0);
    nodes.pop();
    nodes[2].after = vec![0, 1];
    let d = plan(&nodes, &k).unwrap();
    assert_eq!(
        d.schedule_report().unwrap().blocked_chains,
        [(1, ChainBlock::Join(2))]
    );
    nodes[2] = product(0, 1, 4, vec![1]);
    assert_eq!(
        plan(&nodes, &k)
            .unwrap()
            .schedule_report()
            .unwrap()
            .blocked_chains,
        [(1, ChainBlock::Views)]
    );
    nodes[1].after.clear();
    assert!(matches!(plan(&nodes, &k), Err(PacketError::Address)));
    nodes[1].after = vec![0];
    nodes[1].op = add_from(&k, 2, 3, Cache::Resident);
    assert!(matches!(plan(&nodes, &k), Err(PacketError::Job)));
    nodes[1].op = add_from(&k, 2, 3, Cache::Prefetch);
    nodes[0].after.push(1);
    assert!(matches!(plan(&nodes, &k), Err(PacketError::Job)));
    nodes[0].after.clear();
    assert!(Dag::new_planned(&nodes, &[data()], commands(), &[], &pool()).is_err());
    assert!(Dag::new_planned(&nodes, &[data()], span(0, 4096), &[(code(), &k)], &pool()).is_err());
}

#[test]
fn hidden_pairs_can_move_in_either_direction_but_never_through_control_edges() {
    let k = kernel(&[0; 32]);
    let mut nodes = [
        product(0, 1, 2, vec![]),
        product(0, 1, 3, vec![]),
        tpc(&k, 3, 4, vec![1]),
    ];
    let d = plan(&nodes, &k).unwrap();
    assert_eq!(d.independent_pairs(), 1);
    assert!(d.schedule_report().unwrap().order().eq([1, 0, 2]));
    nodes[1].after = vec![0];
    let d = plan(&nodes, &k).unwrap();
    assert_eq!(d.independent_pairs(), 0);
    assert!(d.schedule_report().unwrap().order().eq([0, 1, 2]));
    let mut nodes = [
        tpc(&k, 0, 2, vec![]),
        product(2, 1, 3, vec![0]),
        product(0, 1, 4, vec![]),
    ];
    let d = plan(&nodes, &k).unwrap();
    assert_eq!(d.independent_pairs(), 1);
    assert!(d.schedule_report().unwrap().order().eq([0, 2, 1]));
    nodes[2].after = vec![1];
    let d = plan(&nodes, &k).unwrap();
    assert_eq!(d.independent_pairs(), 0);
    assert!(d.schedule_report().unwrap().order().eq([0, 1, 2]));
}

#[test]
fn consecutive_tpc_cache_order_survives_matrices_between_lists_and_input_permutation() {
    let k = kernel(&[0; 32]);
    let mut nodes = [
        tpc(&k, 2, 3, vec![2]),
        product(0, 1, 4, vec![]),
        tpc(&k, 0, 2, vec![]),
        product(0, 1, 5, vec![0]),
        tpc(&k, 3, 6, vec![0]),
    ];
    for i in [0, 4] {
        nodes[i].op = if i == 0 {
            add_from(&k, 2, 3, Cache::Resident)
        } else {
            add_from(&k, 3, 6, Cache::Resident)
        };
    }
    let d = plan(&nodes, &k).unwrap();
    let r = d.schedule_report().unwrap();
    assert_eq!(r.validated_order, [1, 2, 0, 3, 4]);
    assert!(r.order().eq([1, 2, 0, 4, 3]));
    assert_eq!(d.independent_pairs(), 1);
    assert_eq!(d.tpc_train_lengths(), [3]);
    nodes[4].after.push(3);
    let d = plan(&nodes, &k).unwrap();
    assert!(d.schedule_report().unwrap().order().eq([1, 2, 0, 3, 4]));
    assert_eq!(d.tpc_train_lengths(), [2]);
}

#[test]
fn overlapping_triples_use_one_product_only_once() {
    let k = kernel(&[0; 32]);
    let mut nodes = triples(&k, 1);
    nodes.extend([tpc(&k, 4, 5, vec![2]), product(5, 1, 6, vec![3])]);
    let d = plan(&nodes, &k).unwrap();
    let r = d.schedule_report().unwrap();
    assert_eq!(d.fused_chains(), 1);
    assert_eq!(r.blocked_chains, [(3, ChainBlock::Overlap(2))]);
    assert!(r.order().eq(0..5));
}

#[test]
fn all_four_node_op_and_control_dags_are_topological_and_keep_all_tpcs() {
    let k = kernel(&[0; 32]);
    for ops in 0..16 {
        for edges in 0..64 {
            let mut bit = 0;
            let mut nodes = Vec::new();
            for i in 0..4 {
                let deps = (0..i)
                    .filter(|_| {
                        let take = edges & (1 << bit) != 0;
                        bit += 1;
                        take
                    })
                    .collect();
                nodes.push(if ops & (1 << i) == 0 {
                    product(0, 1, i + 2, deps)
                } else {
                    tpc(&k, 0, i + 2, deps)
                });
            }
            let d =
                plan(&nodes, &k).unwrap_or_else(|e| panic!("ops={ops} edges={edges} error={e:?}"));
            let order: Vec<_> = d.schedule_report().unwrap().order().collect();
            let mut seen = [false; 4];
            for &id in &order {
                assert!(!seen[id] && nodes[id].after.iter().all(|&dep| seen[dep]));
                seen[id] = true;
            }
            assert_eq!(seen, [true; 4]);
            let tpcs = |i: &usize| ops & (1 << i) != 0;
            assert!(order.into_iter().filter(tpcs).eq((0..4).filter(tpcs)));
        }
    }
}

fn compact(before: u64) -> Node {
    Node {
        op: Operation::CompactMme(
            CompactTrain::packed(
                64,
                64,
                1,
                8,
                &[(8, Input::Bf16)],
                matrix(80).subspan(0, 1024).unwrap(),
                matrix(81),
                1,
                matrix(82).subspan(0, 1024).unwrap(),
                matrix(83).subspan(before * 4, 32).unwrap(),
            )
            .unwrap(),
        ),
        after: vec![],
    }
}

#[test]
fn compact_intervals_keep_route_positions_and_terminal_signal_with_a_delayed_chain() {
    let k = kernel(&[0; 32]);
    let nodes = [
        product(0, 1, 2, vec![]),
        product(0, 1, 3, vec![]),
        tpc(&k, 2, 4, vec![0]),
        product(4, 1, 5, vec![2]),
        compact(3),
        product(0, 1, 6, vec![]),
        tpc(&k, 6, 7, vec![5]),
        product(0, 1, 8, vec![]),
        product(7, 1, 9, vec![6]),
    ];
    let build = |nodes: &[Node], policy, depth| {
        Dag::new_with_capabilities(
            nodes,
            &[data()],
            commands(),
            &[KernelBinding::from_authenticated(code(), &k)],
            &pool(),
            None,
            Signaling::Fused {
                table: Some(span(10 << 20, 4096)),
                depth,
                policy,
            },
        )
    };
    let control = build(&nodes, Fusion::Independent, 128).unwrap();
    let d = build(&nodes, Fusion::Planned, 3).unwrap();
    assert_eq!(d.fused_chains(), 2);
    assert_eq!(d.stock_mme_wds(), 6);
    let r = d.schedule_report().unwrap();
    assert!(r.order().eq([1, 0, 2, 3, 4, 7, 5, 6, 8]));
    assert_eq!(
        d.compact_plan().unwrap().table_bytes,
        control.compact_plan().unwrap().table_bytes
    );
    assert_eq!(
        d.compact_plan().unwrap().passthrough_zero_spans,
        control.compact_plan().unwrap().passthrough_zero_spans
    );
    assert_eq!(
        words(&d, d.image.len() / PAGE - 1)[..4],
        pool().signal(0).unwrap()
    );
    assert!(d.windows.len() >= 3);
    assert_eq!(d.windows.last().unwrap().routed, 8);
    assert_eq!(d.windows.last().unwrap().stock, 6);
    assert!(matches!(
        build(&nodes, Fusion::Planned, 2),
        Err(PacketError::Completion)
    ));
    let split = [
        product(0, 1, 2, vec![]),
        compact(1),
        tpc(&k, 2, 3, vec![0]),
        product(3, 1, 4, vec![2]),
    ];
    let d = build(&split, Fusion::Planned, 128).unwrap();
    assert_eq!(d.fused_chains(), 0);
    let r = d.schedule_report().unwrap();
    assert_eq!(r.blocked_chains, [(2, ChainBlock::Boundary)]);
    assert!(r.order().eq(0..4));
}

#[test]
fn long_stock_intervals_split_before_the_shared_signal_exceeds_depth() {
    let mut nodes: Vec<_> = (2..12).map(|i| product(0, 1, i, vec![])).collect();
    let mut train = compact(10);
    train.after = (0..10).collect();
    nodes.push(train);
    let d = Dag::new_with_capabilities(
        &nodes,
        &[data()],
        commands(),
        &[],
        &pool(),
        None,
        Signaling::Fused {
            table: Some(span(10 << 20, 4096)),
            depth: 5,
            policy: Fusion::Planned,
        },
    )
    .unwrap();
    assert!(d.schedule_report().unwrap().order().eq(0..11));
    assert_eq!(
        d.windows.iter().map(|w| w.end).collect::<Vec<_>>(),
        [4, 8, 12, 16]
    );
    assert_eq!(d.counters(), [10, 0]);
    assert_eq!(d.windows.last().unwrap().stock, 10);
    assert_eq!(d.windows.last().unwrap().routed, 8);
    let ccbs = d
        .window_ccbs(Ccb::new(65532, 256, 4).unwrap(), 1, CG, [4, 24], 5)
        .unwrap();
    assert_eq!(ccbs.len(), 4);
}

#[test]
fn split_ordinary_groups_for_every_windowed_policy_without_splitting_lists() {
    let k = kernel(&[0; 32]);
    let table = span(10 << 20, 4096);
    let stock = {
        let mut nodes = (2..12)
            .map(|i| product(0, 1, i, vec![]))
            .collect::<Vec<_>>();
        let mut end = compact(10);
        end.after = (0..10).collect();
        nodes.push(end);
        nodes
    };
    // Distinct partial rounds with fresh code loads require distinct
    // lists. Only the first TPC needs a relay on fast policies. This
    // fixture exercises lowering only.
    let mut relayed = vec![product(0, 1, 2, vec![])];
    for i in 0..12 {
        let tensors = [2, i + 3].map(|j| Tensor::dense(matrix(j), &[128, 32]).unwrap());
        let launch = k
            .launch(
                &[data(), code()],
                code(),
                &tensors,
                &[0x3f80],
                IndexSpace {
                    base: [0; 5],
                    grid: [1, 32, 1, 1, 1],
                    box_size: [1, 2, 1, 1, 1],
                    first_tpc: (i % 2) as u32,
                },
                Cache::Prefetch,
            )
            .unwrap();
        relayed.push(Node {
            op: Operation::Tpc(launch),
            after: vec![0],
        });
    }
    let mut end = compact(1);
    end.after = (1..=12).collect();
    relayed.push(end);
    for depth in 4..=8 {
        let fused = |policy| Signaling::Fused {
            table: Some(table),
            depth,
            policy,
        };
        let basic =
            |pair_relays| Signaling::CompactWindowed(table, WindowPolicy { depth, pair_relays });
        for policy in [
            basic(false),
            basic(true),
            fused(Fusion::Chains),
            fused(Fusion::Trains),
            fused(Fusion::Independent),
            fused(Fusion::FastSync),
            fused(Fusion::Planned),
            fused(Fusion::PlannedFastSync),
            fused(Fusion::WidePairs),
            fused(Fusion::RoutedSync),
            fused(Fusion::LongRuns),
        ] {
            for (nodes, wds) in [(&stock, 10), (&relayed, 1)] {
                let d = Dag::new_with_capabilities(
                    nodes,
                    &[data()],
                    commands(),
                    &[KernelBinding::from_authenticated(code(), &k)],
                    &pool(),
                    None,
                    policy,
                )
                .unwrap();
                assert!(d.tpc_train_lengths().is_empty());
                let first = Ccb::new(u32::MAX - 3, 256, 4).unwrap();
                let ccbs = if d.windows.is_empty() {
                    vec![d.enqueue(first, 1, CG, [4, 24], depth).unwrap()]
                } else {
                    d.window_ccbs(first, 1, CG, [4, 24], depth).unwrap()
                };
                assert_eq!(ccbs.len(), d.windows.len().max(1));
                let mut start = 0;
                for window in &d.windows {
                    assert!((1..depth).contains(&(window.end - start)));
                    start = window.end;
                }
                if let Some(w) = d.windows.last() {
                    assert_eq!(
                        (w.end, w.stock, w.routed, w.counters),
                        (d.increments(), wds, 8, d.counters())
                    );
                }
                if depth == 5
                    && wds == 10
                    && matches!(
                        policy,
                        Signaling::Fused {
                            policy: Fusion::FastSync | Fusion::PlannedFastSync,
                            ..
                        }
                    )
                {
                    // No signal for the ten stock products. Four of
                    // them fit, with the mandatory free CG slot.
                    assert_eq!(d.windows[0].end, 4);
                }
                if wds == 1 {
                    assert!(ccbs.len() > 1);
                    assert_eq!(d.dispatches.iter().filter(|d| matches!(
                        d, Dispatch::Single(job, 1, 1) if job.group == Group::Tpc && job.context.is_some()
                    )).count(), 12);
                }
            }
        }
    }
}
