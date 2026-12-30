// SPDX-License-Identifier: MIT OR Apache-2.0
//! Compare the returned parent lists before reordering the graph.
//! IDs 0..4 produce one line each. Node 4 is an unrelated control.
//! Node 5 reads the four lines, 6 replaces them, and 7 reads the new value.
use super::*;

fn input(edges: u32, explicit: u32) -> Vec<Transfer> {
    let mut nodes = Vec::new();
    let mut bit = 1;
    for i in 0..4 {
        let mut parents = Vec::new();
        for j in 0..i {
            if edges & bit != 0 {
                parents.push(j);
            }
            bit <<= 1;
        }
        nodes.push(copy(16, i as u32, 1, &parents));
    }
    nodes.push(copy(24, 25, 1, &[]));
    let mut controls = vec![4];
    controls.extend((0..4).rev().filter(|j| explicit & (1 << j) != 0));
    nodes.push(copy(0, 8, 4, &controls));
    nodes.push(copy(20, 0, 4, &[5]));
    nodes.push(copy(0, 12, 4, &[]));
    nodes
}

// Encode the returned nodes themselves as well as the reconstructed
// transfers, so a change of the operation at an ID cannot hide behind
// a correct list of parents.
fn same_image(cap: u32, copies: &[Transfer], linked: &[Node]) {
    let (_, nodes, data, scratch) = instantiate(cap, 4, copies);
    let expected = encode(&nodes, data, scratch).unwrap();
    let actual = encode(linked, data, scratch).unwrap();
    assert!(actual.image() == expected.image());
}

fn infer(mut copies: Vec<Transfer>) -> Vec<Transfer> {
    let (_, nodes, data, scratch) = instantiate(32, 4, &copies);
    let linked = Dag::with_tiled_reuse(nodes, &[data], scratch.as_slice()).unwrap();
    assert_eq!(linked.len(), copies.len());

    // A producer needs a direct wait exactly when no other producer
    // names it and it is not already explicit. Any longer path from
    // another producer must end in such a direct edge.
    let mut expected = copies[5].after.clone();
    for p in 0..4 {
        if copies[..=5].iter().all(|t| !t.after.contains(&p)) {
            expected.push(p);
        }
    }
    copies[5].after = expected;
    copies[7].after = vec![6];
    for (id, (transfer, node)) in copies.iter_mut().zip(&linked).enumerate() {
        assert_eq!(node.after, transfer.after, "unexpected parents at {id}");
        transfer.after.clone_from(&node.after);
    }
    same_image(32, &copies, &linked);
    copies
}

// The three final nodes must each reach all earlier IDs, including
// the unrelated control. Send the actual returned edges to reach.rt.
fn reach(copies: &[Transfer], source: usize, expected: &str) -> (String, String) {
    let rank = |id| copies.len() - id;
    let count = copies.iter().map(|t| t.after.len()).sum::<usize>();
    let mut row = format!("reach {} {count}", rank(source));
    for (i, t) in copies.iter().enumerate() {
        for &p in &t.after {
            write!(row, " {} {}", rank(i), rank(p)).unwrap();
        }
    }
    write!(row, " {source}").unwrap();
    for i in 0..source {
        write!(row, " {}", rank(i)).unwrap();
    }
    (row, expected.into())
}

fn remap(copies: &[Transfer], order: &[usize]) -> Vec<Transfer> {
    let mut ids = vec![0; copies.len()];
    for (id, &old) in order.iter().enumerate() {
        ids[old] = id;
    }
    order
        .iter()
        .map(|&old| {
            let mut t = copies[old].clone();
            for p in &mut t.after {
                *p = ids[*p];
            }
            t
        })
        .collect()
}

// Cross the 64- and 128-node word boundaries both in the inferred
// producer IDs and in the shuffled constructor.
fn padded(rows: &mut Vec<(String, String)>) {
    let wanted = infer(input(0b10_1001, 1));
    for pad in (56..=66).chain(120..=130) {
        let mut copies: Vec<_> = (0..pad).map(|i| copy(24, 32 + i as u32, 1, &[])).collect();
        let mut original = input(0b10_1001, 1);
        for t in &mut original {
            for p in &mut t.after {
                *p += pad;
            }
        }
        copies.extend(original);
        let (_, nodes, data, scratch) = instantiate(256, 4, &copies);
        let linked = Dag::with_tiled_reuse(nodes, &[data], scratch.as_slice()).unwrap();
        assert_eq!(linked.len(), copies.len());
        for (i, node) in linked.iter().enumerate() {
            if i < pad {
                assert!(node.after.is_empty());
            } else {
                let expected: Vec<_> = wanted[i - pad].after.iter().map(|p| p + pad).collect();
                assert_eq!(node.after, expected);
            }
            copies[i].after.clone_from(&node.after);
        }
        same_image(256, &copies, &linked);
        for want in ["ok", "address"] {
            if want == "address" {
                copies[pad + 5].after.retain(|&p| p != pad + 3);
            }
            let reverse: Vec<_> = (0..copies.len()).rev().collect();
            for variant in [&copies, &remap(&copies, &reverse)] {
                let sample = case(256, 4, variant);
                assert_eq!(sample.1, want, "{}", sample.0);
                rows.push(sample);
            }
        }
    }
}

pub(super) fn cases() -> Vec<(String, String)> {
    let mut rows = Vec::new();
    let mut seed = 0x965e_2781_u32;
    for edges in 0..64 {
        for explicit in 0..16 {
            let good = infer(input(edges, explicit));
            for source in 5..=7 {
                rows.push(reach(&good, source, "ok"));
            }
            let mut control = good.clone();
            control[5].after.retain(|&p| p != 4);
            let mut missing = good.clone();
            missing[5].after.retain(|&p| p != 3);
            let mut stale = good.clone();
            stale[7].after = vec![5];
            let mut cycle = good.clone();
            cycle[0].after.push(7);
            for (graph, source) in [(&control, 5), (&missing, 5), (&stale, 7)] {
                rows.push(reach(graph, source, "invalid-certificate"));
            }

            let natural = std::array::from_fn(|i| i);
            let mut shuffled = natural;
            for i in (1..8).rev() {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                shuffled.swap(i, seed as usize % (i + 1));
            }
            // In reverse order the unrelated control has ID 3, the
            // original index of the producer removed in the third case.
            for order in [natural, [7, 6, 5, 4, 3, 2, 1, 0], shuffled] {
                for (graph, want) in [
                    (&good, "ok"),
                    (&control, "ok"),
                    (&missing, "address"),
                    (&stale, "address"),
                    (&cycle, "job"),
                ] {
                    let sample = case(32, 4, &remap(graph, &order));
                    assert_eq!(sample.1, want, "{}", sample.0);
                    rows.push(sample);
                }
            }
        }
    }
    padded(&mut rows);
    assert_eq!(rows.len(), 21_592);
    rows
}
