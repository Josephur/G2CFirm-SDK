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
    for waiter in [ExchangeWaiter::Tpc(0), ExchangeWaiter::ComputeEdma(0)] {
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
