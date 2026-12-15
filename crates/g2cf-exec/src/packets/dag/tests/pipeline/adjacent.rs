// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

fn independent_ops(n: usize, tpc_first: bool) -> Vec<Node> {
    let k = kernel(&[0; 32]);
    (0..n)
        .map(|i| {
            if (i % 2 == 0) == tpc_first {
                Node {
                    op: add(&k, i + 5, Cache::Prefetch),
                    after: vec![],
                }
            } else {
                product(0, 2, i + 5, vec![])
            }
        })
        .collect()
}

fn closure(nodes: &[Node]) -> Vec<u64> {
    let mut earlier = Vec::new();
    for (i, node) in nodes.iter().enumerate() {
        let mut mask = 0u64;
        for (q, &p) in node.after.iter().enumerate() {
            assert!(p < i && !node.after[..q].contains(&p));
            mask |= 1u64 << p | earlier[p];
        }
        earlier.push(mask);
    }
    earlier
}

#[test]
fn all_five_op_partial_orders_keep_other_paths_and_explicit_edges() {
    // Ten possible arcs. The four adjacent ones may each be absent,
    // mandatory or requested as an ordering hint. All others are hard.
    for first in [true, false] {
        let template = independent_ops(5, first);
        for mut config in 0..(3_u32.pow(4) * 2_u32.pow(6)) {
            let mut hint = Vec::new();
            let mut nodes = template.clone();
            for (i, node) in nodes.iter_mut().enumerate() {
                for p in 0..i {
                    let radix = if i == p + 1 { 3 } else { 2 };
                    match config % radix {
                        1 => node.after.push(p),
                        2 => hint.push(i),
                        _ => {}
                    }
                    config /= radix;
                }
            }
            let result = Dag::with_adjacent_pairs(nodes.clone(), &[data()], &hint).unwrap();
            for (old, new) in nodes.iter().zip(&result) {
                assert!(new.after.starts_with(&old.after));
            }
            for &i in &hint {
                nodes[i].after.push(i - 1);
            }
            let mut expected = closure(&nodes);
            let mut last = None;
            for &i in &hint {
                if last != Some(i - 1) {
                    expected[i] &= !(1 << (i - 1));
                    last = Some(i);
                }
            }
            assert_eq!(closure(&result), expected);
        }
    }
}

#[test]
fn paired_lists_keep_waits_through_wrap_and_cut() {
    let k = kernel(&[0; 32]);
    for count in [2, 4, 62, 64, 66, 126, 128, 130, 258] {
        for first in [true, false] {
            let mut nodes = independent_ops(count, first);
            for i in (2..count).step_by(2) {
                nodes[i].after.push(i - 1);
            }
            let hints: Vec<_> = (1..count).step_by(2).collect();
            let nodes = Dag::with_adjacent_pairs(nodes, &[data()], &hints).unwrap();
            for (p, q) in nodes.chunks_exact(2).enumerate() {
                for node in q {
                    let mut parents = node.after.clone();
                    parents.sort_unstable();
                    assert_eq!(
                        parents,
                        ((2 * p).saturating_sub(2)..2 * p).collect::<Vec<_>>()
                    );
                }
            }
            let d =
                Dag::new_mixed_pipeline(&nodes, &[data()], commands(), &[(code(), &k)], &pool())
                    .unwrap();
            audit_long_pipeline(&d, &nodes);
        }
    }
}

#[test]
fn hard_edges_and_real_data_never_become_optional() {
    let k = kernel(&[0; 32]);
    let t = |src, dst| Node {
        op: add_from(&k, src, dst, Cache::Prefetch),
        after: vec![],
    };
    for ordered in [
        vec![t(2, 3), product(3, 1, 4, vec![])],
        vec![product(0, 1, 2, vec![]), t(2, 3)],
        vec![product(0, 1, 2, vec![]), product(0, 1, 3, vec![])],
        vec![t(0, 2), t(0, 3)],
        vec![t(0, 2), product(0, 1, 3, vec![0])],
    ] {
        let result = Dag::with_adjacent_pairs(ordered, &[data()], &[1]).unwrap();
        assert_eq!(result[1].after, [0]);
    }
    for bad in [&[0][..], &[4], &[2, 1], &[1, 1], &[usize::MAX]] {
        assert!(Dag::with_adjacent_pairs(independent_ops(4, true), &[data()], bad).is_err());
    }
    for bad in [
        vec![t(0, 2), product(0, 1, 2, vec![])],
        vec![t(0, 2), product(2, 1, 0, vec![])],
    ] {
        assert!(matches!(
            Dag::with_adjacent_pairs(bad, &[data()], &[1]),
            Err(PacketError::Address)
        ));
    }
    // A legal full fan-in would need one more parent to preserve the join.
    let cap = CONTEXT / (2 * 24);
    let mut nodes = independent_ops(cap + 2, true);
    nodes[cap + 1].after = (1..=cap).collect();
    assert!(matches!(
        Dag::with_adjacent_pairs(nodes, &[data()], &[1]),
        Err(PacketError::Length)
    ));
}

#[test]
fn a_pair_can_straddle_a_mixed_list_boundary() {
    let k = kernel(&[0; 32]);
    for first in [true, false] {
        // First, one unpaired op. Then pair (1,2), (3,4), ... . The
        // first lane reaches 64 at #126 and the second at #127. Thus
        // the next descriptor #128 overflows the first lane mid-pair.
        let mut nodes = independent_ops(135, first);
        for i in (1..135).step_by(2) {
            nodes[i].after.push(i - 1);
        }
        let hints: Vec<_> = (2..135).step_by(2).collect();
        let nodes = Dag::with_adjacent_pairs(nodes, &[data()], &hints).unwrap();
        let d = Dag::new_mixed_pipeline(&nodes, &[data()], commands(), &[(code(), &k)], &pool())
            .unwrap();
        let map = d.dispatch_map().unwrap();
        let mut batches = (0..map.len())
            .filter_map(|i| d.dispatch_nodes(i))
            .filter(|s| !s.is_empty());
        assert_eq!(batches.next().unwrap().last(), Some(&127));
        assert_eq!(batches.next().unwrap().first(), Some(&128));
        assert!(!nodes[128].after.contains(&127));
        audit_long_pipeline(&d, &nodes);
    }
}

#[test]
fn a_failed_hint_does_not_shadow_the_next_eligible_pair() {
    let k = kernel(&[0; 32]);
    let t = |src, dst| Node {
        op: add_from(&k, src, dst, Cache::Prefetch),
        after: vec![],
    };
    for input in [
        vec![t(0, 2), product(2, 1, 3, vec![]), t(0, 4)],
        vec![product(0, 1, 2, vec![]), product(0, 1, 3, vec![]), t(2, 4)],
        vec![product(0, 1, 2, vec![]), t(2, 3), product(2, 1, 4, vec![])],
        vec![t(0, 2), t(0, 3), product(2, 1, 4, vec![])],
    ] {
        let result = Dag::with_adjacent_pairs(input, &[data()], &[1, 2]).unwrap();
        assert_eq!(closure(&result), [0, 1, 1]);
        Dag::new_mixed_pipeline(&result, &[data()], commands(), &[(code(), &k)], &pool()).unwrap();
    }
}

#[test]
fn right_parent_budget_includes_hints_and_fork_edges() {
    let cap = CONTEXT / (2 * 24);
    let mut nodes = independent_ops(cap + 3, true);
    let r = cap + 2;
    nodes[r - 1].after = (0..cap).collect();
    let build = |nodes| Dag::with_adjacent_pairs(nodes, &[data()], &[r]);
    let exact = build(nodes.clone()).unwrap();
    let mut parents = exact[r].after.clone();
    parents.sort_unstable();
    assert_eq!(parents, (0..cap).collect::<Vec<_>>());
    nodes[r].after = vec![cap];
    assert!(matches!(build(nodes.clone()), Err(PacketError::Length)));
    nodes[r].after = (0..cap).collect();
    assert!(matches!(build(nodes), Err(PacketError::Length)));
}
