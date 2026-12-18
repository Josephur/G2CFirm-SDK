// SPDX-License-Identifier: MIT OR Apache-2.0
//! Ordered reuse of declared scratch: a slot is rewritten only after every
//! earlier reader and writer of it, and later readers see the newest store.
use super::*;
use crate::packets::dag::parallel::GraphNodes;

fn kn(count: u32, [a, b, c]: [Span; 3]) -> Node {
    batch(count, [128; 3], BLayout::Kn, [a, b, c])
}

fn compile(nodes: &[Node], buffers: &[Span], reuse: &[Span]) -> Result<Dag> {
    Dag::compile(
        &GraphNodes::plain(nodes).reusing(reuse),
        buffers,
        commands(),
        &[],
        &pool(),
        None,
        Signaling::Fused {
            table: None,
            depth: 5,
            policy: Fusion::WindowedTiled,
        },
    )
}

// Two rounds through one scratch slot: store, read, store again, read.
fn rounds(buffers: [Span; 5]) -> Vec<Node> {
    let [a, w, s, x, y] = buffers;
    vec![
        kn(8, [a, w, s]),
        kn(8, [s, w, x]),
        kn(8, [a, w, s]),
        kn(8, [s, w, y]),
    ]
}

#[test]
fn ordered_rewrites_of_declared_scratch_follow_every_earlier_view() {
    let buffers = [0, 1, 2, 3, 4].map(slot);
    let s = buffers[2];
    let mut nodes = rounds(buffers);
    nodes[2].after = vec![1];
    let nodes = Dag::with_tiled_reuse(nodes, &buffers, &[s]).unwrap();
    // The second reader waits for the newest store only.
    assert_eq!(nodes[1].after, [0]);
    assert_eq!(nodes[2].after, [1]);
    assert_eq!(nodes[3].after, [2]);
    let d = compile(&nodes, &buffers, &[s]).unwrap();
    check_registers(&d, &nodes, &[]);
    // Without the declaration both steps keep single assignment.
    assert_eq!(
        Dag::with_tiled_dependencies(nodes.clone(), &buffers).err(),
        Some(PacketError::Address)
    );
    assert_eq!(
        compile(&nodes, &buffers, &[]).err(),
        Some(PacketError::Address)
    );
    // A declaration elsewhere does not cover this slot.
    assert_eq!(
        compile(&nodes, &buffers, &[buffers[4]]).err(),
        Some(PacketError::Address)
    );
    // The rewrite may not race the earlier reader ...
    let mut racing = nodes.clone();
    racing[2].after.clear();
    assert_eq!(
        Dag::with_tiled_reuse(racing.clone(), &buffers, &[s]).err(),
        Some(PacketError::Address)
    );
    assert_eq!(
        compile(&racing, &buffers, &[s]).err(),
        Some(PacketError::Address)
    );
    // ... and a later reader may not skip the newest store.
    let mut stale = nodes.clone();
    stale[3].after = vec![1];
    assert_eq!(
        compile(&stale, &buffers, &[s]).err(),
        Some(PacketError::Address)
    );
}

#[test]
fn reuse_rejects_partial_cover_and_foreign_spans_and_admits_tpc_stores() {
    let buffers = [0, 1, 2, 3, 4].map(slot);
    let [a, w, s, x, _] = buffers;
    // The rewrite must contain every earlier view of its bytes.
    let mut partial = rounds(buffers);
    partial[2] = kn(4, [a, w, s]);
    partial[2].after = vec![1];
    assert_eq!(
        Dag::with_tiled_reuse(partial, &buffers, &[s]).err(),
        Some(PacketError::Address)
    );
    // A TPC store can rewrite the slot as well. (Neither launch builder
    // admits an operation that reads the bytes it writes.)
    let auth = copy_kernel();
    let kernels = [KernelBinding::from_authenticated(code(), &auth)];
    let dims = [128, 128, 8];
    let mut fresh = rounds(buffers);
    fresh[2] = copy(&auth, a, s, dims);
    fresh[2].after = vec![1];
    let fresh = Dag::with_tiled_reuse(fresh, &buffers, &[s]).unwrap();
    assert_eq!(fresh[3].after, [2]);
    let tiled = |nodes: &[Node], reuse: &[Span]| {
        Dag::compile(
            &GraphNodes::plain(nodes).reusing(reuse),
            &buffers,
            commands(),
            &kernels,
            &pool(),
            None,
            Signaling::Fused {
                table: None,
                depth: 5,
                policy: Fusion::WindowedTiled,
            },
        )
    };
    assert!(tiled(&fresh, &[s]).is_ok());
    assert_eq!(tiled(&fresh, &[]).err(), Some(PacketError::Address));
    // Declared spans must lie inside owned buffers.
    let outside = span(1 << 30, 1 << 20);
    assert_eq!(
        Dag::with_tiled_reuse(rounds(buffers), &buffers, &[outside]).err(),
        Some(PacketError::Address)
    );
    // Untouched declarations change nothing for single assignment.
    let plain = vec![kn(8, [a, w, s]), kn(8, [s, w, x])];
    let edges = |nodes: Vec<Node>| nodes.into_iter().map(|n| n.after).collect::<Vec<_>>();
    let inferred = Dag::with_tiled_reuse(plain.clone(), &buffers, &[s]).unwrap();
    let ordinary = Dag::with_tiled_dependencies(plain, &buffers).unwrap();
    assert_eq!(edges(inferred), edges(ordinary));
}

#[test]
fn a_rewrite_seeds_new_updates_after_the_old_sum_is_read() {
    let buffers = [0, 1, 2, 3, 4].map(slot);
    let [a, w, s, x, y] = buffers;
    let add = || {
        let mut node = kn(8, [w, a, s]);
        let Operation::DenseF32(g) = &mut node.op else {
            unreachable!()
        };
        *g = g.add_to_output().unwrap();
        node
    };
    // Store, add and read. Then the same three steps in the same slot.
    let mut nodes = vec![
        kn(8, [a, w, s]),
        add(),
        kn(8, [s, w, x]),
        kn(8, [a, w, s]),
        add(),
        kn(8, [s, w, y]),
    ];
    nodes[3].after = vec![2];
    let nodes = Dag::with_tiled_reuse(nodes, &buffers, &[s]).unwrap();
    let after: Vec<_> = nodes.iter().map(|n| n.after.as_slice()).collect();
    // Each update follows its own seed and each reader its own update.
    assert_eq!(after, [&[][..], &[0], &[1], &[2], &[3], &[4]]);
    let d = compile(&nodes, &buffers, &[s]).unwrap();
    assert!(d.updates_outputs());
    check_registers(&d, &nodes, &[]);
    // The second seed may not replace a sum that is still being read, and
    // an update never takes the place of the rewrite.
    let mut racing = nodes.clone();
    racing[3].after = vec![1];
    assert_eq!(
        compile(&racing, &buffers, &[s]).err(),
        Some(PacketError::Address)
    );
    let mut missing = nodes;
    missing.remove(3);
    missing[3].after = vec![2];
    missing[4].after = vec![3];
    assert_eq!(
        compile(&missing, &buffers, &[s]).err(),
        Some(PacketError::Address)
    );
}
