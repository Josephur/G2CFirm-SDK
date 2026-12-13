// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

fn planned(k: &Authenticated<'_>, nodes: &[Node]) -> Result<Dag> {
    Dag::new_planned(nodes, &[data()], commands(), &[(code(), k)], &pool())
}

fn branch_graph(k: &Authenticated<'_>) -> Vec<Node> {
    // The first two readers fill the two halves of matrix(4). Their join
    // reads the complete dense tensor, then fans out to two full readers
    // and a third product with a control dependency only.
    let mut nodes = triples(k, 1);
    let right = Bf16Matrix::new(matrix(4).address() + 8192, 8192, 64);
    let joined = Bf16Matrix::new(matrix(5).address(), 16384, 128);
    let bank = Bf16Matrix::new(matrix(10).address(), 16384, 64);
    let reader = |i| Node {
        op: Operation::Gemm(Gemm::bf16(64, 128, 64, joined, bank, bf(i)).unwrap()),
        after: vec![4],
    };
    nodes.extend([
        Node {
            op: Operation::Gemm(Gemm::bf16(64, 64, 64, bf(3), bf(1), right).unwrap()),
            after: vec![1],
        },
        Node {
            op: Operation::Tpc(
                k.launch(
                    &[data(), code()],
                    code(),
                    &[4, 5].map(|i| Tensor::dense(matrix(i), &[128, 64]).unwrap()),
                    &[0x3f80],
                    IndexSpace {
                        base: [0; 5],
                        grid: [1, 64, 1, 1, 1],
                        box_size: [1, 4, 1, 1, 1],
                        first_tpc: 0,
                    },
                    Cache::Resident,
                )
                .unwrap(),
            ),
            after: vec![2, 3],
        },
        reader(6),
        reader(7),
        product(0, 1, 8, vec![4]),
    ]);
    nodes
}

#[test]
fn both_cps_wait_on_the_fenced_first_reader_at_fan_out_and_join() {
    let k = kernel(&[0; 32]);
    let nodes = branch_graph(&k);
    let (Operation::Gemm(a), Operation::Gemm(b), Operation::Tpc(t), Operation::Gemm(c)) =
        (&nodes[2].op, &nodes[3].op, &nodes[4].op, &nodes[5].op)
    else {
        unreachable!()
    };
    assert_eq!(c.tile_count(), 1);
    chain::validate_join(&[data()], commands(), a, b, t, c).unwrap();
    let old =
        Dag::new_independent(&nodes, &[data()], commands(), &[(code(), &k)], &pool()).unwrap();
    assert_eq!(old.fused_chains(), 0);
    let d = planned(&k, &nodes).unwrap();
    let r = d.schedule_report().unwrap();
    assert!(r.order().eq(0..8));
    assert!(r.blocked_chains.is_empty(), "{r:?}");
    assert_eq!(
        r.branches,
        [
            Branch {
                tpc: 1,
                other_input: None,
                other_consumers: vec![3]
            },
            Branch {
                tpc: 4,
                other_input: Some(2),
                other_consumers: vec![6, 7]
            },
        ]
    );
    assert_eq!(d.fused_chains(), 2);
    assert_eq!(d.stock_mme_wds(), 6);
    assert_eq!(d.increments(), 6);
    assert_eq!(d.counters(), [4, 0]);
    assert_eq!(d.image().1.len(), 8 * PAGE);
    for page in [2, 5] {
        assert_eq!(words(&d, page)[..4], pool().signal(0).unwrap());
    }
    // Duplicate edges to the same completed producer share one target.
    for (page, bytes, target) in [(3, 2 * 736 + 24, 2), (6, 736 + 24, 4), (7, 736 + 24, 4)] {
        let row = words(&d, page);
        for cp in 0..2 {
            let mon = pool().monitor_plan(0, 0, target, Group::Mme, None).unwrap();
            let index = cp * bytes / 4;
            assert_eq!(row[index..index + 4], pool().arm_message(&mon, cp));
            assert_eq!(row[index + 4..index + 6], qman_fence3());
        }
    }
    for (mme, tpc) in [(0, 1), (3, 4)] {
        assert_eq!(words(&d, mme)[CONTEXT / 4 + 11], 32);
        assert_eq!(words(&d, tpc)[CONTEXT / 4 + 17], 1 << 16);
    }
    assert_eq!(
        d.worker_markers(span(9 << 20, 8 * PAGE as u64))
            .unwrap()
            .1
            .len(),
        56
    );
    for start in [0, 65532, u32::MAX - 3] {
        assert!(
            d.enqueue(Ccb::new(start, 256, 4).unwrap(), 1, CG, [4, 24], 7)
                .is_ok()
        );
        assert!(matches!(
            d.enqueue(Ccb::new(start, 256, 4).unwrap(), 1, CG, [4, 24], 6),
            Err(PacketError::Completion)
        ));
    }
}

#[test]
fn reject_holes_and_missing_producers_and_leave_partial_readers_unfused() {
    let k = kernel(&[0; 32]);
    let mut nodes = branch_graph(&k);
    nodes[4].after.pop();
    assert!(matches!(planned(&k, &nodes), Err(PacketError::Address)));
    nodes[4].after.push(3);
    nodes[3] = product(3, 1, 9, vec![1]);
    assert!(matches!(planned(&k, &nodes), Err(PacketError::Address)));
    let mut nodes = branch_graph(&k);
    nodes[6] = product(5, 1, 7, vec![4]);
    let d = planned(&k, &nodes).unwrap();
    assert_eq!(d.fused_chains(), 1);
    assert_eq!(d.schedule_report().unwrap().branches[0].tpc, 1);
    let mut nodes = branch_graph(&k);
    nodes[6].after.push(5);
    let d = planned(&k, &nodes).unwrap();
    assert_eq!(d.fused_chains(), 1);
    nodes[3].after.push(2);
    assert_eq!(planned(&k, &nodes).unwrap().fused_chains(), 0);
}

#[test]
fn the_first_sink_still_signals_for_all_other_readers() {
    let k = kernel(&[0; 32]);
    let mut nodes = triples(&k, 1);
    nodes.extend((5..=9).map(|i| product(3, 1, i, vec![1])));
    let d = planned(&k, &nodes).unwrap();
    assert_eq!(d.increments(), 7);
    assert_eq!(d.counters(), [2, 0]);
    assert_eq!(
        d.schedule_report().unwrap().branches[0]
            .other_consumers
            .len(),
        5
    );
    let mon = pool().monitor_plan(0, 0, 2, Group::Mme, None).unwrap();
    for page in 3..8 {
        assert_eq!(words(&d, page)[..4], pool().arm_message(&mon, 0));
    }
}

#[test]
fn infer_both_halves_and_every_reader_without_removing_a_control_edge() {
    let k = kernel(&[0; 32]);
    let reference = branch_graph(&k);
    let mut input = branch_graph(&k);
    for node in &mut input[..7] {
        node.after.clear();
    }
    let linked = Dag::with_data_dependencies(input, &[data()]).unwrap();
    for (i, node) in linked.iter().enumerate() {
        assert_eq!(node.after, reference[i].after);
    }
    let expected = planned(&k, &reference).unwrap();
    let actual = planned(&k, &linked).unwrap();
    assert_eq!(actual.image(), expected.image());
    assert_eq!(actual.schedule_report(), expected.schedule_report());
    let mut gap = branch_graph(&k);
    gap[3] = product(3, 1, 9, vec![]);
    assert!(matches!(
        Dag::with_data_dependencies(gap, &[data()]),
        Err(PacketError::Address)
    ));
}

#[test]
fn omit_only_redundant_inferred_edges_and_reject_unordered_aliases() {
    let make = |control| {
        vec![
            product(0, 1, 2, vec![]),
            product(2, 1, 3, vec![]),
            product(2, 3, 4, control),
        ]
    };
    let link = |v| Dag::with_data_dependencies(v, &[data()]);
    let result = link(make(vec![])).unwrap();
    assert_eq!(result[1].after, [0]);
    assert_eq!(result[2].after, [1]);
    assert_eq!(link(make(vec![0])).unwrap()[2].after, [0, 1]);
    assert_eq!(link(make(vec![1, 0])).unwrap()[2].after, [1, 0]);
    for deps in [vec![0, 0], vec![2], vec![3]] {
        assert!(matches!(link(make(deps)), Err(PacketError::Job)));
    }
    let mut alias = make(vec![]);
    alias.swap(0, 1);
    assert!(matches!(link(alias), Err(PacketError::Address)));
    let mut double = make(vec![]);
    double.push(product(0, 1, 2, vec![]));
    assert!(matches!(link(double), Err(PacketError::Address)));
    assert!(matches!(
        Dag::with_data_dependencies(make(vec![]), &[matrix(0)]),
        Err(PacketError::Address)
    ));
    assert!(matches!(link(vec![]), Err(PacketError::Empty)));
}

#[test]
fn fast_sync_keeps_the_two_mandatory_broadcasts_and_both_physical_waits() {
    let k = kernel(&[0; 32]);
    let nodes = branch_graph(&k);
    let planned = planned(&k, &nodes).unwrap();
    let combined =
        Dag::new_planned_fast_sync(&nodes, &[data()], commands(), &[(code(), &k)], &pool())
            .unwrap();
    assert_eq!(combined.counters(), [4, 0]);
    // The only changed bytes are the dynamic DMA and its WD waits.
    let mut expected = planned.image().1.to_vec();
    for page in [0, 3] {
        let start = page * PAGE + ECB;
        let list = &mut expected[start..start + 256];
        list[8..].fill(0);
        let dma = 3 | (1 << 4) | (2 << 5) | (72 << 8);
        chain::write_words(&mut list[8..], &[dma, 0, 0x32, 0x812, 1 | (57 << 9)]).unwrap();
    }
    assert_eq!(combined.image().1, expected);
    assert_eq!(combined.schedule_report(), planned.schedule_report());

    // Remove one reader of the second fork. A joined triple must
    // retain a real signal for the first half even without a first fork.
    let mut nodes = branch_graph(&k);
    nodes[1].op = add_from(&k, 0, 3, Cache::Prefetch);
    nodes[1].after.clear();
    nodes[0] = product(0, 1, 12, vec![]);
    nodes.truncate(6);
    let joined =
        Dag::new_planned_fast_sync(&nodes, &[data()], commands(), &[(code(), &k)], &pool())
            .unwrap();
    assert_eq!(joined.fused_chains(), 1);
    let report = joined.schedule_report().unwrap();
    assert_eq!(report.branches[0].other_input, Some(2));
    assert_eq!(joined.counters()[0], 2);
}

#[test]
fn a_fork_signal_cannot_alias_a_tpc_wait_or_hide_behind_its_larger_threshold() {
    use validate::ScheduleStep::Single;
    let k = kernel(&[0; 32]);
    let nodes = [
        product(0, 1, 2, vec![]),
        Node {
            op: add(&k, 3, Cache::Prefetch),
            after: vec![0],
        },
        product(3, 1, 4, vec![1]),
        Node {
            op: add(&k, 5, Cache::Resident),
            after: vec![0],
        },
    ];
    let mut signals = Signals::new(
        &nodes,
        &[Single(0), Single(1), Single(2), Single(3)],
        Signaling::Fused {
            policy: Fusion::PlannedFastSync,
            depth: 0,
            table: None,
        },
    );
    for bad in [(0, 0), (1, 24), (0, 0x8000)] {
        signals.targets[2] = bad;
        assert!(matches!(signals.share_fork(1, 2), Err(PacketError::Sync)));
    }
    signals.targets[2] = (0, 2);
    signals.share_fork(1, 2).unwrap();
    signals.targets[3] = (1, 24);
    let a = signals.gates(&pool(), Group::Mme, &[3], None).unwrap();
    assert!(!a[0].is_empty());
    let expected = build_gates(&pool(), &[2], &signals.targets, None).unwrap();
    for _ in 0..3 {
        assert_eq!(
            signals.gates(&pool(), Group::Mme, &[1], None).unwrap(),
            expected
        );
    }
    signals.targets[1] = (1, 24);
    assert!(matches!(
        signals.gates(&pool(), Group::Mme, &[1], None),
        Err(PacketError::Sync)
    ));
}

#[test]
fn successive_forks_prefer_complete_chains_to_reordering_for_pairs() {
    let k = kernel(&[0; 32]);
    for n in [2, 16] {
        let mut nodes = Vec::new();
        for i in 0..n {
            let j = nodes.len();
            let after: Vec<_> = j.checked_sub(1).into_iter().collect();
            nodes.extend([
                product(j, 80, j + 1, after.clone()),
                product(j, 80, j + 2, after),
                Node {
                    op: add_from(
                        &k,
                        j + 2,
                        j + 3,
                        if i == 0 {
                            Cache::Prefetch
                        } else {
                            Cache::Resident
                        },
                    ),
                    after: vec![j + 1],
                },
            ]);
        }
        let a = planned(&k, &nodes).unwrap();
        let b = Dag::new_planned_fast_sync(&nodes, &[data()], commands(), &[(code(), &k)], &pool())
            .unwrap();
        assert_eq!(a.schedule_report(), b.schedule_report());
        assert!(b.schedule_report().unwrap().order().eq(0..3 * n));
        assert_eq!(b.fused_chains(), n - 1);
        assert_eq!(b.independent_pairs(), 0);
        let branches = &b.schedule_report().unwrap().branches;
        assert_eq!(branches.len(), n - 1);
        for (i, fork) in branches.iter().enumerate() {
            assert_eq!(fork.tpc, 3 * i + 2);
            assert_eq!(fork.other_consumers, [3 * i + 4]);
        }
        for d in [&a, &b] {
            assert_eq!(
                d.worker_markers(span(9 << 20, (d.worker_pages() * PAGE) as u64))
                    .unwrap()
                    .1
                    .len(),
                28 * n - 2 * (n - 1)
            );
        }
    }
}

#[test]
fn both_branch_proofs_survive_window_splits_before_a_fenced_partial_publication() {
    use crate::tpc::{KernelSpec, Operand, U32Slice};
    static TEXT: [u8; 32] = [0; 32];
    let k = kernel(&TEXT);
    let routes = matrix(32);
    let slice = U32Slice {
        output: 0,
        offset_scalar: 0,
        words: 16,
    };
    let auth = KernelSpec {
        text_sha384: sha384(&TEXT),
        operands: &[Operand::Output(Element::U32)],
        scalar_words: 1,
        validate: |_, _, _| Ok(()),
    }
    .authenticate_u32_slice(Kernel::binary(&TEXT).unwrap(), slice)
    .unwrap();
    let location = span(13 << 20, 65536);
    let (dst, off) = slice
        .descriptor(routes, routes.subspan(24, 64).unwrap())
        .unwrap();
    let mut nodes = branch_graph(&k);
    nodes.push(Node {
        op: Operation::Tpc(
            auth.launch(
                &[data(), location],
                location,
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
        after: vec![5, 6, 7],
    });
    for i in 0..2 {
        nodes.push(Node {
            op: Operation::CompactMme(
                CompactTrain::packed(
                    64,
                    64,
                    1,
                    8,
                    &[(8, Input::Bf16)],
                    matrix(6).subspan(0, 1024).unwrap(),
                    matrix(20),
                    1,
                    matrix(21 + i).subspan(0, 1024).unwrap(),
                    routes.subspan(24 + 32 * i as u64, 32).unwrap(),
                )
                .unwrap(),
            ),
            after: if i == 0 { vec![8] } else { vec![8, 9] },
        });
    }
    nodes.push(product(0, 1, 23, vec![10]));
    let build = |nodes: &[Node], policy, depth| {
        Dag::new_with_capabilities(
            nodes,
            &[data()],
            commands(),
            &[
                KernelBinding::from_authenticated(code(), &k),
                KernelBinding::from_authenticated(location, &auth),
            ],
            &pool(),
            None,
            Signaling::Fused {
                table: Some(span(10 << 20, 4096)),
                depth,
                policy,
            },
        )
    };
    let old = build(&nodes, Fusion::Trains, 128).unwrap();
    let reference = old.compact_plan().unwrap();
    for depth in [6, 7, 10, 128] {
        let graph = build(&nodes, Fusion::PlannedFastSync, depth).unwrap();
        assert_eq!(graph.fused_chains(), 0);
        let report = graph.schedule_report().unwrap();
        assert_eq!(report.branches.len(), 2);
        assert!(report.order().eq(0..12));
        assert!(
            report
                .groups
                .iter()
                .any(|g| g.kind == WorkKind::Publication && g.nodes == [8, 9])
        );
        assert_eq!(graph.stock_mme_wds(), 7);
        check_forward_slots(&graph, &nodes);
        assert!(graph.marked(span(8 << 20, PAGE as u64)).is_ok());
        assert_eq!(
            graph.compact_plan().unwrap().table_bytes,
            reference.table_bytes
        );
        assert_eq!(
            graph.compact_plan().unwrap().passthrough_zero_spans,
            reference.passthrough_zero_spans
        );
        if depth < 128 {
            assert!(graph.windows.len() > 1);
            let last = graph.windows.last().unwrap();
            assert_eq!((last.stock, last.routed), (7, 16));
            assert_eq!(last.counters, graph.counters());
        }
        assert_eq!(
            words(&graph, graph.image().1.len() / PAGE - 1)[..4],
            pool().signal(0).unwrap()
        );
        worker_trace::check_streams(&graph, 60 + 24 + 2 * 3 - 4);
    }
    nodes[8].after.remove(0);
    assert!(matches!(
        build(&nodes, Fusion::PlannedFastSync, 128),
        Err(PacketError::Address)
    ));
}

#[test]
fn advance_a_reader_across_control_siblings_without_eliding_their_waits() {
    let k = kernel(&[0; 32]);
    let original = branch_graph(&k);
    let mut nodes = branch_graph(&k);
    nodes[5..].rotate_right(1);
    nodes.insert(6, product(0, 1, 14, vec![4]));
    let mut hand = branch_graph(&k);
    hand[6..].rotate_right(1);
    hand.insert(7, product(0, 1, 14, vec![4]));
    for build in [Dag::new_planned, Dag::new_planned_fast_sync] {
        let make =
            |ns: &[Node]| build(ns, &[data()], commands(), &[(code(), &k)], &pool()).unwrap();
        let d = make(&nodes);
        let report = d.schedule_report().unwrap();
        assert!(report.order().eq([0, 1, 2, 3, 4, 7, 5, 6, 8]));
        assert_eq!(report.branches[1].other_consumers, [5, 6, 8]);
        assert_eq!(d.image(), make(&hand).image());
        assert_eq!(d.counters(), make(&original).counters());
        assert_eq!(d.increments(), make(&original).increments() + 1);
    }
    nodes[7].after.push(6);
    let d = planned(&k, &nodes).unwrap();
    assert_eq!(d.fused_chains(), 1);
    let order = d.schedule_report().unwrap().order().collect::<Vec<_>>();
    assert!(order.iter().position(|&id| id == 6) < order.iter().position(|&id| id == 7));
}

fn check_forward_slots(d: &Dag, nodes: &[Node]) {
    let read_words = |addr: u64, count: usize| {
        let start = (addr - d.image().0.address()) as usize;
        d.image().1[start..start + 4 * count]
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect::<Vec<_>>()
    };
    for (i, tpc, reader, target) in [(0, 1, 2, 24), (4, 4, 5, 48)] {
        let Dispatch::Forward([(m, 1, 1), (t, 1, 1)]) = d.dispatches[i] else {
            panic!()
        };
        let Operation::Tpc(launch) = &nodes[tpc].op else {
            panic!()
        };
        assert_eq!((m.group, t.group), (Group::Mme, Group::Tpc));
        assert_eq!(read_words(m.context.unwrap(), 9), mme_context(CMD_COMMIT));
        let mut expected = *launch.context();
        expected[15] |= 2 << 16;
        expected[17] = 1 << 16;
        assert_eq!(read_words(t.context.unwrap(), 22), expected);
        assert_eq!(
            read_words(t.program, launch.program().len()),
            launch.program()
        );
        let Dispatch::Single(signal, 1, 1) = d.dispatches[i + 1] else {
            panic!()
        };
        assert_eq!(signal.group, Group::Tpc);
        assert_eq!(read_words(signal.program, 4), pool().signal(1).unwrap());
        let Dispatch::Single(next, 1, 1) = d.dispatches[i + 2] else {
            panic!()
        };
        let mon = pool().monitor_plan(1, 0, target, Group::Mme, None).unwrap();
        for cp in 0..2 {
            let stride = u64::from(next.program_bytes) + if tpc == 4 { 2 * 736 } else { 0 };
            let words = read_words(next.program + stride * cp as u64, 6);
            assert_eq!(words[..4], pool().arm_message(&mon, cp));
            assert_eq!(words[4..], qman_fence3());
        }
        assert!(d.schedule_report().unwrap().groups.iter().any(|g| {
            g.nodes == [tpc - 1, tpc]
                && g.kind
                    == WorkKind::MatrixToTpc {
                        first_reader: reader,
                    }
        }));
    }
    let Dispatch::Single(half, 1, 1) = d.dispatches[3] else {
        panic!()
    };
    assert_eq!(half.group, Group::Mme);
    assert_eq!(read_words(half.program, 4), pool().signal(0).unwrap());
    let Dispatch::Forward([(other, ..), _]) = d.dispatches[4] else {
        panic!()
    };
    let mon = pool().monitor_plan(0, 0, 2, Group::Mme, None).unwrap();
    for cp in 0..2 {
        let words = read_words(
            other.program + u64::from(other.program_bytes) * cp as u64,
            6,
        );
        assert_eq!(words[..4], pool().arm_message(&mon, cp));
        assert_eq!(words[4..], qman_fence3());
    }
    let Dispatch::Fused([(publisher, ..), (train, ..)]) = d.dispatches[8] else {
        panic!()
    };
    assert_eq!((publisher.group, train.group), (Group::Tpc, Group::Mme));
    let mut gated = mme_context(CMD_COMMIT);
    gated[1] |= 1 << 24;
    gated[2] = 32;
    assert_eq!(read_words(train.context.unwrap(), 9), gated);
}

#[test]
fn stock_sibling_programs_have_one_gate_pair_and_full_descriptors_for_each_rank() {
    let mon = pool().monitor_plan(1, 0, 72, Group::Mme, None).unwrap();
    let gates = [0, 1].map(|cp| {
        let mut g = pool().arm_message(&mon, cp).to_vec();
        g.extend(qman_fence3());
        g
    });
    let nodes = (0..31)
        .map(|i| product(2 * i, 80, 2 * i + 1, vec![]))
        .collect::<Vec<_>>();
    for n in 2..=31 {
        let mut d = Dag::empty(commands(), false, None, n as u32);
        let ids = (0..n).collect::<Vec<_>>();
        let (job, 1, 1) = d.stage_stock_run(&nodes, &ids, &gates).unwrap() else {
            panic!()
        };
        let w = d
            .image()
            .1
            .chunks_exact(4)
            .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
            .collect::<Vec<_>>();
        assert_eq!(job.group, Group::Mme);
        assert_eq!(job.program_bytes, 760);
        assert_eq!(job.program, BASE);
        let ecb = (job.ecb - BASE as u32) as usize / 4;
        assert_eq!(w[ecb..ecb + 4], [0x10020, 0x101, 0x2453, 0]);
        assert_eq!(w[ecb + 4], 0x32);
        assert!(w[ecb + 5..ecb + 4 + n].iter().all(|&cmd| cmd == 0x12));
        let mut pos = 0;
        for (engine, gate) in gates.iter().enumerate() {
            let stat = ecb + (1 + engine) * 64;
            assert_eq!(w[stat], 0x10020);
            for (i, node) in nodes[..n].iter().enumerate() {
                let index = stat + 1 + i * 2;
                let bytes = if i == 0 { 760 } else { 736 };
                assert_eq!(w[index], 0x2000_fe15 | (bytes << 16));
                assert_eq!(w[index + 1], (4 * pos) as u32);
                if i == 0 {
                    assert_eq!(&w[pos..pos + gate.len()], gate);
                    pos += gate.len();
                }
                let Operation::Gemm(g) = &node.op else {
                    unreachable!()
                };
                assert_eq!(w[pos..pos + 2], [91, 0xc2b0_0800]);
                assert_eq!(
                    &w[pos + 2..pos + 184],
                    g.descriptor(0, engine as u32, 0).unwrap().words()
                );
                pos += 184;
            }
            assert_eq!(w[stat + 1 + 2 * n], 0x101);
        }
        assert_eq!(job.context, Some(BASE + 4 * pos as u64));
        assert_eq!(w[pos..pos + 9], mme_context(CMD_COMMIT));
        assert_eq!(ecb, (pos + 9).next_multiple_of(64));
        assert!(w.len() <= n * PAGE / 4);
        d.dispatches.push(Dispatch::Single(job, 1, 1));
        worker_trace::check_streams(&d, 2);
    }
    for n in [0, 1, 65, usize::MAX] {
        assert!(Train::stock_pages(n, 6).is_err());
    }
    assert!(Train::stock_pages(2, usize::MAX).is_err());
}
