// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

fn exchange_nodes(n: usize) -> (ExchangePlan, Vec<Node>) {
    let steps: Vec<_> = (0..n).map(|i| ExchangeStepSpec::all_gather(
        vec![matrix(2); 2],
        vec![vec![None, Some(matrix(4+i))], vec![Some(matrix(4+i)), None]],
    )).collect();
    let plan = ExchangePlan::build(&[0, 2], &steps, &[matrix(0); 2], &[matrix(1); 2], 0).unwrap();
    let mut nodes = vec![];
    for k in 0..n {
        nodes.push(Node { op: Operation::ExternalSignal(plan.signal_op(0,k).unwrap()),
            after: (2*k).checked_sub(1).into_iter().collect() });
        nodes.push(Node { op: Operation::ExternalWait(plan.wait_op(0,k).unwrap()), after: vec![2*k] });
    }
    plan.append_closing_nodes(0, &mut nodes, vec![2*n-1]).unwrap();
    (plan, nodes)
}

#[test]
fn exchange_credits_and_pools() {
    for n in [1, 2, 59, 60, 511, 512] {
        let (plan, nodes) = exchange_nodes(n);
        plan.validate_dag(0, &nodes).unwrap();
        let d = build(&nodes).unwrap();
        let budget = plan.sob_budget(false);
        assert!(budget.is_valid());
        assert_eq!(d.counters(), [4 * n.next_multiple_of(2) as u32, 0]);
        assert!(d.counters()[0] <= budget.max_compute_mme_sob_value);
        assert_eq!(d.external_exchanges(), n.next_multiple_of(2) as u32);
        assert!(d.increments() < 128);
        d.enqueue(Ccb::new(0, 256, 64).unwrap(), 1, CG, [4,24], 128).unwrap().finish().unwrap();
        assert!(matches!(Dag::new_grouped(&nodes, &[data()], commands(), &[], &pool()),
            Err(PacketError::UnsupportedExchangePath)));
        assert!(matches!(Dag::new(&nodes, &[data()], commands(), &[],
            &SyncPool::new(SM,4000,8,640,24).unwrap()), Err(PacketError::Sync)));
    }
}

#[test]
fn raw_dag_rejects_a_513th_exchange() {
    let (plan, mut nodes) = exchange_nodes(512);
    assert_eq!(build(&nodes).unwrap().external_exchanges(), 512);

    // Bypass the plan builder's own limit. Exchanges 2 and 512 use the
    // same trigger and arrival banks (periods three and two).
    let mut signal = plan.signal_op(0, 2).unwrap();
    let mut wait = plan.wait_op(0, 2).unwrap();
    signal.exchange_id = 512;
    wait.exchange_id = 512;
    wait.writes = vec![matrix(4 + 512)];
    let next = nodes.len();
    nodes.push(Node { op: Operation::ExternalSignal(signal), after: vec![next - 1] });
    nodes.push(Node { op: Operation::ExternalWait(wait), after: vec![next] });
    assert!(matches!(
        build(&nodes),
        Err(PacketError::Exchange(ExchangeError::ExchangeOrder { exchange_id: 0 }))
    ));
}

#[test]
fn exchange_order_and_buffer_mutations() {
    let (plan, mut nodes) = exchange_nodes(2);
    nodes[2].after = vec![0];
    assert!(build(&nodes).is_err());
    nodes[1].after = vec![2];
    nodes[3].after.push(1);
    assert!(plan.validate_dag(0, &nodes).is_err());
    let pair = plan.clone().with_two_in_flight().unwrap();
    pair.validate_dag(0, &nodes).unwrap();
    build(&nodes).unwrap();
    assert!(verify_matching_schedule_digests(&[plan.schedule_digest(), pair.schedule_digest()]).is_err());
    nodes[1].after.clear();
    assert!(build(&nodes).is_err());
    let k = kernel(&[0; 32]);
    let (_, mut nodes) = exchange_nodes(2);
    let compile = |nodes: &[Node]| Dag::new_reusing(nodes, &[data()], &[data()], commands(), &[(code(), &k)], &pool());
    nodes.push(Node { op: add_from(&k, 4, 9, Cache::Prefetch), after: vec![1] });
    compile(&nodes).unwrap();
    nodes[4].after.clear();
    assert!(compile(&nodes).is_err());
    nodes[4] = Node { op: add_from(&k, 8, 2, Cache::Prefetch), after: vec![1] };
    assert!(compile(&nodes).is_err());
    nodes[4] = product(4, 8, 3, vec![1]);
    compile(&nodes).unwrap();
    nodes[4].after.clear();
    assert!(compile(&nodes).is_err());
    let (_, mut nodes) = exchange_nodes(2);
    let Operation::ExternalWait(w) = &mut nodes[3].op else { unreachable!() };
    w.writes = vec![matrix(4)];
    assert!(compile(&nodes).is_err());
    assert!(matches!(ExchangePlan::build(&[0,1], &[ExchangeStepSpec::all_gather(
        vec![matrix(2);2], vec![vec![None,Some(matrix(3))],vec![]])],
        &[matrix(0);2], &[matrix(1);2], 0), Err(ExchangeError::NonAllToAllUnsupported)));
    for waiter in [ExchangeWaiter::Tpc(0), ExchangeWaiter::ComputeEdma(1)] {
        let (_, mut nodes) = exchange_nodes(2);
        let Operation::ExternalWait(w) = &mut nodes[1].op else { unreachable!() };
        w.waiter = waiter;
        assert!(matches!(build(&nodes), Err(PacketError::Exchange(ExchangeError::UnsupportedWaiter(_)))));
    }
}

#[test]
fn exchange_reuse_requires_a_matching_wait_and_explicit_boundary() {
    let (one, _) = exchange_nodes(1);
    let moved = ExchangePlan::build(&[0, 2], &[ExchangeStepSpec::all_gather(
        vec![matrix(2); 2], vec![vec![None, Some(matrix(4))], vec![Some(matrix(4)), None]],
    )], &[matrix(0); 2], &[matrix(1), matrix(7)], 0).unwrap();
    assert_ne!(one.schedule_digest(), moved.schedule_digest());
    assert!(one.with_two_in_flight().is_err());
    let (pair, mut nodes) = exchange_nodes(2);
    let k = kernel(&[0;32]);
    let compile = |nodes: &[Node]| Dag::new_reusing(nodes, &[data()], &[data()], commands(),
        &[(code(), &k)], &pool());
    // Even an ancestor of the first signal cannot consume fresh exchange 1 data.
    nodes.push(Node {op: add_from(&k, 5, 9, Cache::Prefetch), after: vec![]});
    nodes[0].after = vec![4];
    assert!(compile(&nodes).is_err());
    nodes[0].after.clear();
    nodes[4] = Node {op: add_from(&k, 4, 9, Cache::Prefetch), after: vec![3]};
    compile(&nodes).unwrap();
    let mut boundary = ProgramBoundarySpans::from_dag_nodes(&nodes, &[data()], false).unwrap();
    assert!(matches!(validate_cross_step_receive_reuse(&[boundary.clone()]),
        Err(ExchangeError::CrossStepReceiveReuse {..})));
    boundary.inter_step_barrier = true;
    validate_cross_step_receive_reuse(&[boundary]).unwrap();
    assert!(pair.clone().with_two_in_flight().unwrap().with_inter_step_barrier(false)
        .validate_dag(0, &nodes).is_err());
    let Operation::ExternalSignal(sig) = &mut nodes[0].op else { unreachable!() };
    sig.timestamp = Some(matrix(2));
    assert!(compile(&nodes).is_err());
}

#[test]
fn broadcast_send_recv_reduce_scatter_and_nine_mib_bounds() {
    use crate::packets::dag::{
        DEFAULT_STRIPE_CUTOFF_BYTES, DirectedTransfer, MAX_EXCHANGE_BYTES,
        SIGNAL_ONLY_DUMMY_BYTES,
    };

    // Broadcast: root 1 -> peers 0, 2, 3 on 4 cards, verifying dummies and schedule_digest.
    let n = 4usize;
    let dummy_tx = vec![matrix(0); n];
    let dummy_rx = vec![matrix(1); n];
    let bcast_rx = vec![Some(matrix(4)), None, Some(matrix(4)), Some(matrix(4))];
    let bcast = ExchangeStepSpec::broadcast(n, 1, matrix(2), bcast_rx.clone()).unwrap();
    let plan = ExchangePlan::build(&[0, 1, 2, 3], &[bcast], &dummy_tx, &dummy_rx, 0).unwrap();
    assert_eq!(plan.total_exchange_count(), 2); // auto closing exchange appended
    assert_eq!(plan.signal_op(1, 0).unwrap().reads, vec![matrix(2)]);
    assert!(plan.signal_op(0, 0).unwrap().reads.is_empty());
    assert!(plan.wait_op(1, 0).unwrap().writes.is_empty());
    assert_eq!(plan.wait_op(0, 0).unwrap().writes, vec![matrix(4)]);
    // Non-root sender emits 64-byte signal-only dummy write.
    let (descs_nonroot, _) = plan.build_port_descs(0, 1, 0).unwrap();
    assert_eq!(descs_nonroot[0].bytes, SIGNAL_ONLY_DUMMY_BYTES);
    // Root sender emits real striped payload.
    let (descs_root, _) = plan.build_port_descs(1, 0, 0).unwrap();
    assert!(descs_root[0].bytes > SIGNAL_ONLY_DUMMY_BYTES);
    // Changing root changes schedule_digest.
    let bcast_r0 = ExchangeStepSpec::broadcast(
        n,
        0,
        matrix(2),
        vec![None, Some(matrix(4)), Some(matrix(4)), Some(matrix(4))],
    )
    .unwrap();
    let plan_r0 = ExchangePlan::build(&[0, 1, 2, 3], &[bcast_r0], &dummy_tx, &dummy_rx, 0).unwrap();
    assert_ne!(plan.schedule_digest(), plan_r0.schedule_digest());
    // Fail-closed broadcast checks: bad root, root recv Some, missing peer recv, length mismatch.
    assert!(ExchangeStepSpec::broadcast(n, 4, matrix(2), bcast_rx.clone()).is_err());
    assert!(ExchangeStepSpec::broadcast(
        n,
        1,
        matrix(2),
        vec![Some(matrix(4)), Some(matrix(4)), Some(matrix(4)), Some(matrix(4))]
    )
    .is_err());
    assert!(ExchangeStepSpec::broadcast(n, 1, matrix(2), vec![None, None, Some(matrix(4)), Some(matrix(4))]).is_err());

    // send_recv: single pair + ring + fail-closed self-send / duplicate / overlap.
    let ring: Vec<DirectedTransfer> = (0..n)
        .map(|c| DirectedTransfer {
            src_card: c,
            dst_card: (c + 1) % n,
            send_span: matrix(2),
            recv_span: matrix(4),
        })
        .collect();
    let sr = ExchangeStepSpec::send_recv(n, &ring).unwrap();
    let sr_plan = ExchangePlan::build(&[0, 1, 2, 3], &[sr], &dummy_tx, &dummy_rx, 0).unwrap();
    for c in 0..n {
        assert_eq!(sr_plan.signal_op(c, 0).unwrap().reads, vec![matrix(2)]);
        assert_eq!(sr_plan.wait_op(c, 0).unwrap().writes, vec![matrix(4)]);
    }
    let (active_ring, _) = sr_plan.build_port_descs(0, 1, 0).unwrap();
    let (inactive_ring, _) = sr_plan.build_port_descs(0, 2, 0).unwrap();
    assert!(active_ring[0].bytes > SIGNAL_ONLY_DUMMY_BYTES);
    assert_eq!(inactive_ring[0].bytes, SIGNAL_ONLY_DUMMY_BYTES);
    // Self-send, out-of-range, duplicate edge, overlapping send/recv must fail closed.
    assert!(ExchangeStepSpec::send_recv(
        n,
        &[DirectedTransfer {
            src_card: 1,
            dst_card: 1,
            send_span: matrix(2),
            recv_span: matrix(4),
        }]
    )
    .is_err());
    assert!(ExchangeStepSpec::send_recv(
        n,
        &[DirectedTransfer {
            src_card: 0,
            dst_card: 4,
            send_span: matrix(2),
            recv_span: matrix(4),
        }]
    )
    .is_err());
    assert!(ExchangeStepSpec::send_recv(
        n,
        &[
            DirectedTransfer { src_card: 0, dst_card: 1, send_span: matrix(2), recv_span: matrix(4) },
            DirectedTransfer { src_card: 0, dst_card: 1, send_span: matrix(3), recv_span: matrix(5) },
        ]
    )
    .is_err());
    let overlap_sr = ExchangeStepSpec::send_recv(
        2,
        &[
            DirectedTransfer { src_card: 0, dst_card: 1, send_span: matrix(2), recv_span: matrix(2) },
            DirectedTransfer { src_card: 1, dst_card: 0, send_span: matrix(2), recv_span: matrix(2) },
        ],
    )
    .unwrap();
    assert!(ExchangePlan::build(&[0, 1], &[overlap_sr], &dummy_tx[..2], &dummy_rx[..2], 0).is_err());

    // reduce_scatter: distinct per-destination shards, A4 multi-span send safety, fail-closed checks.
    let mut rs_tx = vec![vec![None; n]; n];
    let mut rs_rx = vec![vec![None; n]; n];
    for src in 0..n {
        for (i, dst) in (0..n).filter(|&d| d != src).enumerate() {
            rs_tx[src][dst] = Some(matrix(2 + i));
        }
        for (i, peer) in (0..n).filter(|&p| p != src).enumerate() {
            rs_rx[src][peer] = Some(matrix(6 + i));
        }
    }
    let rs = ExchangeStepSpec::reduce_scatter(rs_tx.clone(), rs_rx.clone()).unwrap();
    let rs_plan = ExchangePlan::build(&[0, 1, 2, 3], &[rs], &dummy_tx, &dummy_rx, 0).unwrap();
    assert_eq!(rs_plan.signal_op(0, 0).unwrap().reads.len(), 3);
    assert_eq!(rs_plan.wait_op(0, 0).unwrap().writes.len(), 3);
    // Changing one directed shard address changes schedule_digest.
    let mut rs_tx2 = rs_tx.clone();
    rs_tx2[0][3] = Some(matrix(10));
    let rs2 = ExchangeStepSpec::reduce_scatter(rs_tx2, rs_rx.clone()).unwrap();
    let rs_plan2 = ExchangePlan::build(&[0, 1, 2, 3], &[rs2], &dummy_tx, &dummy_rx, 0).unwrap();
    assert_ne!(rs_plan.schedule_digest(), rs_plan2.schedule_digest());
    // Duplicate outgoing shard in reduce_scatter refused.
    let mut dup_tx = rs_tx.clone();
    dup_tx[0][2] = dup_tx[0][1];
    assert!(ExchangeStepSpec::reduce_scatter(dup_tx, rs_rx.clone()).is_err());
    // Diagonal Some refused.
    let mut diag_tx = rs_tx;
    diag_tx[0][0] = Some(matrix(10));
    assert!(ExchangeStepSpec::reduce_scatter(diag_tx, rs_rx).is_err());

    // 9 MiB, 32 MiB, and 64 MiB (MAX_EXCHANGE_BYTES) succeed; > 64 MiB fails closed.
    let big_arena = Arena::hbm(0x1001_6000_8000_0000, 256 << 20).unwrap().backing();
    let dtx = big_arena.subspan(0, 64).unwrap();
    let drx = big_arena.subspan(4096, ExchangePlan::dummy_sink_bytes(2)).unwrap();
    for bytes in [9u64 << 20, 32u64 << 20, u64::from(MAX_EXCHANGE_BYTES)] {
        let tx = big_arena.subspan(1 << 20, bytes).unwrap();
        let rx = big_arena.subspan(96 << 20, bytes).unwrap();
        let step = ExchangeStepSpec::all_gather(
            vec![tx; 2],
            vec![vec![None, Some(rx)], vec![Some(rx), None]],
        );
        let p = ExchangePlan::build(&[0, 1], &[step], &[dtx; 2], &[drx; 2], DEFAULT_STRIPE_CUTOFF_BYTES)
            .unwrap();
        assert_eq!(p.steps()[0].active_lanes, 0b111);
        let total: u32 = (0..3u8)
            .map(|lane| p.build_port_descs(0, 1, lane).unwrap().0[0].bytes)
            .sum();
        assert_eq!(u64::from(total), bytes);
    }
    let too_big = u64::from(MAX_EXCHANGE_BYTES) + 256;
    let tx_bad = big_arena.subspan(1 << 20, too_big).unwrap();
    let rx_bad = big_arena.subspan(96 << 20, too_big).unwrap();
    let bad_step = ExchangeStepSpec::all_gather(
        vec![tx_bad; 2],
        vec![vec![None, Some(rx_bad)], vec![Some(rx_bad), None]],
    );
    assert!(matches!(
        ExchangePlan::build(&[0, 1], &[bad_step], &[dtx; 2], &[drx; 2], 0),
        Err(ExchangeError::BadBufferSpan)
    ));
}
