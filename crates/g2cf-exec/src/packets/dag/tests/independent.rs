// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

fn compile(nodes: &[Node], k: &Authenticated<'_>) -> Result<Dag> {
    Dag::new_independent(nodes, &[data()], commands(), &[(code(), k)], &pool())
}

fn add_node(k: &Authenticated<'_>, src: usize, dst: usize, after: Vec<usize>) -> Node {
    Node {
        op: add_from(k, src, dst, Cache::Prefetch),
        after,
    }
}

#[test]
fn single_barrier_has_both_completion_targets_and_both_trace_endpoints() {
    let k = kernel(&[0; 32]);
    let mut nodes = [product(0, 1, 2, vec![]), add_node(&k, 0, 3, vec![])];
    let control =
        Dag::new_tpc_trains(&nodes, &[data()], commands(), &[(code(), &k)], &pool()).unwrap();
    assert_eq!((control.increments(), control.independent_pairs()), (2, 0));
    for _ in 0..2 {
        let graph = compile(&nodes, &k).unwrap();
        assert_eq!(graph.image(), control.image());
        assert_eq!((graph.increments(), graph.counters()), (1, [0, 0]));
        assert_eq!((graph.independent_pairs(), graph.fused_chains()), (1, 0));
        let ccb = |n| graph.enqueue(Ccb::new(0, 256, 4).unwrap(), 1, CG, [4, 24], n);
        assert!(matches!(ccb(1), Err(PacketError::Completion)));
        let cmd = ccb(2).unwrap().finish().unwrap();
        // One predecessor + four MME and 24 TPC completions. Both
        // groups share the one allocated and released compute SO set.
        assert_eq!(
            cmd[16..19],
            [6 | (1 << 5) | (29 << 9) | (3 << 23) | (2 << 28), 0x100, 0]
        );
        assert_eq!(cmd[25..27], [3 | (1 << 5) | (2 << 24), 0x100]);
        let marked = graph.marked(span(9 << 20, PAGE as u64)).unwrap();
        assert_eq!(marked.independent_endpoints(), [true, true]);
        let page = words(&marked, 0);
        for (i, ctl) in [0x83100000, 0xa3100000]
            .into_iter()
            .cycle()
            .take(4)
            .enumerate()
        {
            assert_eq!(page[128 + 4 * i + 1], ctl);
            assert_eq!(
                page[128 + 4 * i + 2],
                (BASE as u32 + (9 << 20)) + 128 * i as u32
            );
        }
        let (_, slots) = graph
            .worker_markers(span(9 << 20, 3 * PAGE as u64))
            .unwrap();
        assert_eq!(slots.len(), 26);
        for (i, slot) in slots.iter().enumerate() {
            assert_eq!(slot.dispatch, 0);
            assert_eq!(slot.group, if i < 2 { Group::Mme } else { Group::Tpc });
            assert_eq!(slot.rank, if i < 2 { i } else { i - 2 } as u32);
        }
        nodes.swap(0, 1);
    }
}

#[test]
fn both_fork_branches_wait_then_signal_the_join_in_validated_order() {
    let k = kernel(&[0; 32]);
    let nodes = [
        product(3, 4, 5, vec![1, 2]),
        add_node(&k, 2, 4, vec![3]),
        product(2, 1, 3, vec![3]),
        product(0, 1, 2, vec![]),
    ];
    let d = compile(&nodes, &k).unwrap();
    assert_eq!(
        (d.increments(), d.independent_pairs(), d.counters()),
        (6, 1, [4, 24])
    );
    assert_eq!(d.independent_endpoints(), [false; 2]);
    let Dispatch::Independent([(m, 1, 1), (t, 1, 1)]) = d.dispatches[2] else {
        panic!()
    };
    let control =
        Dag::new_tpc_trains(&nodes, &[data()], commands(), &[(code(), &k)], &pool()).unwrap();
    // Separate encoder order is M, S, relay, T, S, M, S, join.
    let relay = words(&control, 2);
    let product = words(&control, 5);
    let fused = words(&d, 2);
    assert_eq!(m.program_bytes, 244 * 4);
    for rank in 0..2 {
        let a = rank * 244;
        assert_eq!(&fused[a..a + 54], &relay[54 * rank..54 * rank + 54]);
        assert_eq!(
            &fused[a + 54..a + 244],
            &product[190 * rank..190 * rank + 190]
        );
    }
    let words_tpc = t.program_bytes as usize / 4;
    assert_eq!(&words(&d, 3)[..words_tpc], &words(&control, 3)[..words_tpc]);
    assert_eq!(&words(&d, 3)[..2], qman_fence3());
    assert_eq!(&words(&d, 4)[..4], pool().signal(0).unwrap());
    assert_eq!(&words(&d, 5)[..4], pool().signal(1).unwrap());
    let join = words(&d, 6);
    for rank in [0, 196] {
        assert_eq!([join[rank], join[rank + 6]], [0x30fd40, 0x8fe40]);
    }
}

#[test]
fn check_all_edges_inside_a_train_in_both_directions() {
    let k = kernel(&[0; 32]);
    for len in 1..=8 {
        for reverse in [false, true] {
            let mut nodes: Vec<_> = (0..len).map(|i| add_node(&k, 0, i + 3, vec![])).collect();
            let m = if reverse { len } else { 0 };
            nodes.insert(m, product(0, 1, 2, vec![]));
            let d = compile(&nodes, &k).unwrap();
            assert_eq!((d.independent_pairs(), d.increments()), (1, 1));
            assert_eq!(
                d.tpc_train_lengths(),
                if len > 1 { vec![len as u8] } else { vec![] }
            );
            for i in 0..len {
                let (child, parent) = if reverse { (m, i) } else { (i + 1, m) };
                nodes[child].after = vec![parent];
                let blocked = compile(&nodes, &k).unwrap();
                let control =
                    Dag::new_tpc_trains(&nodes, &[data()], commands(), &[(code(), &k)], &pool())
                        .unwrap();
                assert_eq!(blocked.independent_pairs(), 0);
                assert_eq!(blocked.increments(), control.increments());
                assert_eq!(blocked.image(), control.image());
                nodes[child].after.clear();
            }
        }
    }
}

#[test]
fn pairing_preserves_rejections_and_prioritizes_a_complete_chain() {
    let k = kernel(&[0; 32]);
    for (src, dst) in [(2, 3), (0, 2), (3, 0)] {
        let nodes = [product(0, 1, 2, vec![]), add_node(&k, src, dst, vec![])];
        assert!(matches!(compile(&nodes, &k), Err(PacketError::Address)));
    }
    let mut nodes = triples(&k, 1);
    nodes[1].after = vec![1];
    nodes[2].after = vec![2];
    nodes.insert(
        0,
        Node {
            op: add_from(&k, 0, 5, Cache::Resident),
            after: vec![],
        },
    );
    assert!(matches!(compile(&nodes, &k), Err(PacketError::Job)));
    nodes[0] = add_node(&k, 0, 5, vec![]);
    let d = compile(&nodes, &k).unwrap();
    assert_eq!((d.independent_pairs(), d.fused_chains()), (0, 1));
    let mut nodes = [product(0, 1, 2, vec![]), add_node(&k, 0, 3, vec![])];
    nodes[0].op = Operation::Fp32(
        Fp32Gemm::new(
            64,
            64,
            64,
            BLayout::Kn,
            bf(0),
            bf(1),
            Fp32Matrix::new(matrix(2).address(), 16384, 64),
        )
        .unwrap(),
    );
    assert_eq!(compile(&nodes, &k).unwrap().independent_pairs(), 1);
    let wide = |i| Bf16Matrix::new(matrix(i).address(), 16384, 64);
    nodes[0].op = Operation::Gemm(Gemm::bf16(65, 64, 64, wide(0), bf(1), wide(2)).unwrap());
    let d = compile(&nodes, &k).unwrap();
    assert_eq!((d.independent_pairs(), d.increments()), (0, 3));
}

#[test]
fn compact_windows_drain_only_after_complete_pairs_or_fall_back() {
    let k = kernel(&[0; 32]);
    let nodes = [
        product(0, 1, 2, vec![]),
        product(2, 1, 3, vec![0]),
        add_node(&k, 2, 4, vec![0]),
        Node {
            op: Operation::CompactMme(
                CompactTrain::packed(
                    64,
                    64,
                    1,
                    8,
                    &[(8, Input::Bf16)],
                    matrix(3).subspan(0, 1024).unwrap(),
                    matrix(12),
                    1,
                    matrix(13).subspan(0, 1024).unwrap(),
                    matrix(90).subspan(8, 32).unwrap(),
                )
                .unwrap(),
            ),
            after: vec![1, 2],
        },
    ];
    let build = |nodes: &[Node], depth, policy| {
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
        .unwrap()
    };
    let d = build(&nodes, 4, Fusion::Independent);
    assert_eq!(d.independent_pairs(), 1);
    assert_eq!(
        d.windows,
        [
            Window {
                edma: 0,
                edma_bank: 0,
                end: 2,
                counters: [2, 0],
                stock: 1,
                routed: 0
            },
            Window {
                edma: 0,
                edma_bank: 0,
                end: 5,
                counters: [4, 24],
                stock: 2,
                routed: 0
            },
            Window {
                edma: 0,
                edma_bank: 0,
                end: 7,
                counters: [6, 24],
                stock: 2,
                routed: 8
            }
        ]
    );
    let ccbs = d
        .window_ccbs(Ccb::new(u32::MAX - 255, 256, 4).unwrap(), 1, CG, [4, 24], 4)
        .unwrap();
    assert_eq!(ccbs.len(), 3);
    // Without incoming TPC waits the two original groups fit in two
    // credits each. A pair with both outgoing signals would need three.
    let mut nodes = nodes;
    nodes[2] = add_node(&k, 0, 4, vec![]);
    let small = build(&nodes, 3, Fusion::Independent);
    let control = build(&nodes, 3, Fusion::Trains);
    assert_eq!(small.independent_pairs(), 0);
    assert_eq!(small.windows, control.windows);
    assert_eq!(small.image(), control.image());
    assert_eq!(small.counters(), d.counters());
}

#[test]
fn relay_budget_keeps_distinct_thresholds_and_falls_back_before_overflow() {
    let k = kernel(&[0; 32]);
    for count in [24, 25] {
        let mut nodes = chain(26);
        nodes.push(product(27, 0, 28, vec![25]));
        nodes.push(add_node(&k, 1, 29, (0..count).collect()));
        let d = compile(&nodes, &k).unwrap();
        let control =
            Dag::new_tpc_trains(&nodes, &[data()], commands(), &[(code(), &k)], &pool()).unwrap();
        assert_eq!(d.counters(), control.counters());
        if count == 25 {
            assert_eq!(d.independent_pairs(), 0);
            assert_eq!(d.image(), control.image());
            continue;
        }
        assert_eq!(d.independent_pairs(), 1);
        assert_eq!(d.independent_endpoints(), [false, true]);
        let Some(Dispatch::Independent([(m, ..), _])) = d.dispatches.last() else {
            panic!()
        };
        assert_eq!(m.program_bytes, 1528);
        let page = words(&d, 52);
        let original = words(&control, 52);
        let relay = words(&control, 53);
        for rank in 0..2 {
            let i = 382 * rank;
            assert_eq!(&page[i..i + 192], &relay[rank * 192..rank * 192 + 192]);
            assert_eq!(
                &page[i + 192..i + 382],
                &original[rank * 190..rank * 190 + 190]
            );
        }
        assert_eq!(&page[764..768], &[0; 4]);
        d.marked(span(9 << 20, PAGE as u64)).unwrap();
    }
}
