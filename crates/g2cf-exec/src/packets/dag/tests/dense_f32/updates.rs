// SPDX-License-Identifier: MIT OR Apache-2.0
//! Explicit FP32 selections: a K half is an ordinary store, an output
//! update adds once to a single dense FP32 seed written in the same graph.
use super::*;
use crate::packets::dag::validate::{Access, accesses, check_seed_of};
use g2cf_mme_desc::{DenseF32Selection, KHalf};

fn kn(count: u32, [a, b, c]: [Span; 3]) -> Node {
    batch(count, [128; 3], BLayout::Kn, [a, b, c])
}

fn update(mut node: Node) -> Node {
    let Operation::DenseF32(g) = node.op else {
        unreachable!()
    };
    node.op = Operation::DenseF32(g.add_to_output().unwrap());
    node
}

// K×M A and K×N B, as required by a K half.
fn half(count: u32, [a, b, c]: [Span; 3], half: Option<KHalf>) -> Node {
    let view = |s: Span| Fp32Matrix::new(s.address(), s.bytes(), 128);
    let g = DenseF32Batch::transposed_a(count, [128; 3], BLayout::Kn, view(a), view(b), view(c))
        .unwrap();
    Node {
        op: Operation::DenseF32(half.map_or(g, |h| g.k_half(h).unwrap())),
        after: vec![],
    }
}

fn infer(nodes: Vec<Node>, buffers: &[Span]) -> Result<Vec<Node>> {
    Dag::with_tiled_dependencies(nodes, buffers)
}

// Each node after its predecessor: every write is ordered, so only the
// validator's own rules can reject the graph.
fn serial(mut nodes: Vec<Node>) -> Vec<Node> {
    for (i, node) in nodes.iter_mut().enumerate().skip(1) {
        node.after = vec![i - 1];
    }
    nodes
}

#[test]
fn update_follows_one_seed_and_every_reader_follows_the_update() {
    let buffers = [0, 1, 2, 3, 4].map(slot);
    let [a, w, c, u, y] = buffers;
    // Members i.. of C, up to the end of its slot.
    let from = |i: u64| c.subspan(i << 16, (256 - i) << 16).unwrap();
    for count in [8, 16, 48, 96, 192] {
        let nodes = vec![
            kn(count, [a, w, c]),
            update(kn(count, [a, w, c])),
            kn(count, [c, w, u]),
        ];
        let nodes = infer(nodes, &buffers).unwrap();
        assert_eq!(
            (&nodes[1].after[..], &nodes[2].after[..]),
            (&[0][..], &[1][..])
        );
        let d = stock(&nodes, &buffers, &[]).unwrap();
        assert!(d.updates_outputs());
        assert_eq!((d.issued_mme_wds, d.increments()), (3, 1));
        check_registers(&d, &nodes, &[]);
        // The update waits for its seed. A reader waits for the update.
        let mut early = nodes.clone();
        early[1].after.clear();
        assert_eq!(
            stock(&early, &buffers, &[]).err(),
            Some(PacketError::Address)
        );
        // Even as a sink, an update waits for its seed.
        let sink = nodes[..2].to_vec();
        assert!(stock(&sink, &buffers, &[]).is_ok());
        let mut racing = sink.clone();
        racing[1].after.clear();
        assert_eq!(
            stock(&racing, &buffers, &[]).err(),
            Some(PacketError::Address)
        );
        let mut stale = nodes.clone();
        stale[2].after = vec![0];
        assert_eq!(
            stock(&stale, &buffers, &[]).err(),
            Some(PacketError::Address)
        );
    }
    // Four disjoint updates slice one seed. The reader waits for all four.
    let mut nodes = vec![kn(192, [a, w, c])];
    nodes.extend([48, 96, 0, 144].map(|i| update(kn(48, [a, w, from(i)]))));
    nodes.push(kn(192, [c, w, u]));
    let nodes = infer(nodes, &buffers).unwrap();
    for node in &nodes[1..5] {
        assert_eq!(node.after, [0]);
    }
    assert_eq!(nodes[5].after, [1, 2, 3, 4]);
    let d = stock(&nodes, &buffers, &[]).unwrap();
    check_registers(&d, &nodes, &[]);
    for i in 1..5 {
        let mut partial = nodes.clone();
        partial[5].after.retain(|&p| p != i);
        partial[5].after.push(0);
        assert_eq!(
            stock(&partial, &buffers, &[]).err(),
            Some(PacketError::Address)
        );
    }
    // A reader of one updated quarter needs only that update.
    let mut one = nodes[..5].to_vec();
    one.push(kn(48, [from(96), w, u]));
    assert_eq!(infer(one, &buffers).unwrap()[5].after, [2]);

    for bad in [
        // No seed in the graph: a caller-initialized output.
        vec![update(kn(48, [a, w, c]))],
        vec![kn(48, [a, w, c]), update(kn(48, [a, w, u]))],
        // A read is not a seed.
        vec![kn(48, [c, w, u]), update(kn(48, [a, w, c]))],
        // A second update of the same bytes.
        vec![
            kn(48, [a, w, c]),
            update(kn(48, [a, w, c])),
            update(kn(48, [a, w, c])),
        ],
        vec![
            kn(96, [a, w, c]),
            update(kn(48, [a, w, from(48)])),
            update(kn(48, [a, w, from(1)])),
        ],
        // Beyond the seed.
        vec![kn(48, [a, w, c]), update(kn(48, [a, w, from(1)]))],
        // A reader of the seed before the update.
        vec![
            kn(48, [a, w, c]),
            kn(48, [c, y, u]),
            update(kn(48, [a, w, c])),
        ],
        // A region recomposed from two seeds.
        vec![
            kn(48, [a, w, c]),
            kn(48, [a, w, from(48)]),
            update(kn(96, [a, w, c])),
        ],
        // An update cannot seed another, nor be overwritten.
        vec![
            kn(48, [a, w, c]),
            update(kn(48, [a, w, c])),
            kn(48, [a, w, c]),
        ],
        // Ordinary single assignment is unchanged.
        vec![kn(48, [a, w, c]), kn(48, [a, w, c])],
    ] {
        assert_eq!(
            infer(bad.clone(), &buffers).err(),
            Some(PacketError::Address)
        );
        assert_eq!(
            stock(&serial(bad), &buffers, &[]).err(),
            Some(PacketError::Address)
        );
    }
}

#[test]
fn only_tiled_inference_and_plain_stock_windows_admit_updates() {
    let buffers = [data(), slot(0), slot(1), slot(2), slot(3)];
    let [_, a, w, c, u] = buffers;
    let nodes = vec![
        kn(48, [a, w, c]),
        update(kn(48, [a, w, c])),
        kn(48, [c, w, u]),
    ];
    let ordered = serial(nodes.clone());
    let job = Some(PacketError::Job);
    assert_eq!(
        Dag::with_data_dependencies(nodes.clone(), &buffers).err(),
        job
    );
    assert_eq!(
        Dag::with_parallel_dependencies(nodes.clone(), &[], &buffers).err(),
        job
    );
    assert_eq!(
        Dag::with_adjacent_pairs(nodes.clone(), &buffers, &[1]).err(),
        job
    );
    assert_eq!(
        Dag::with_adjacent_pairs(nodes.clone(), &buffers, &[]).err(),
        job
    );
    assert!(infer(nodes, &buffers).is_ok());
    assert!(stock(&ordered, &buffers, &[]).is_ok());

    // Every other policy refuses an FP32 batch, selected or not.
    let sync = Some(PacketError::Sync);
    assert_eq!(
        Dag::new(&ordered, &buffers, commands(), &[], &pool()).err(),
        sync
    );
    assert_eq!(
        Dag::new_grouped(&ordered, &buffers, commands(), &[], &pool()).err(),
        sync
    );
    assert_eq!(
        Dag::new_tiled_mixed_pipeline(&ordered, &buffers, commands(), &[], &pool()).err(),
        sync
    );
    for policy in [
        Fusion::MixedPipeline,
        Fusion::MixedThroughput,
        Fusion::TiledMixed,
        Fusion::ShortPrograms,
        Fusion::Pipelined,
    ] {
        let signaling = Signaling::Fused {
            table: None,
            depth: 5,
            policy,
        };
        let built = Dag::new_with_capabilities(
            &ordered,
            &buffers,
            commands(),
            &[],
            &pool(),
            None,
            signaling,
        );
        assert_eq!(built.err(), sync);
    }
    let table = Signaling::Fused {
        table: Some(span(10 << 20, 1 << 20)),
        depth: 5,
        policy: Fusion::WindowedTiled,
    };
    let built =
        Dag::new_with_capabilities(&ordered, &buffers, commands(), &[], &pool(), None, table);
    assert_eq!(built.err(), sync);

    // An ordinary neighbour must clear the memory-add flag on each engine.
    let out = Fp32Matrix::new(matrix(8).address(), 16384, 64);
    let fp32 = Fp32Gemm::new(64, 64, 64, BLayout::Kn, bf(3), bf(4), out).unwrap();
    for other in [product(0, 1, 2, vec![]).op, Operation::Fp32(fp32)] {
        let other = Node {
            op: other,
            after: vec![],
        };
        let control = vec![kn(48, [a, w, c]), kn(48, [c, w, u]), other.clone()];
        let control = infer(control, &buffers).unwrap();
        assert!(stock(&control, &buffers, &[]).is_ok());
        let mut mixed = ordered.clone();
        mixed.push(other);
        let graph = stock(&mixed, &buffers, &[]).unwrap();
        assert!(graph.updates_outputs());
        check_registers(&graph, &mixed, &[]);
    }
}

#[test]
fn a_dense_tpc_store_seeds_disjoint_updates_and_a_tpc_reads_them() {
    let auth = copy_kernel();
    let kernels = [KernelBinding::from_authenticated(code(), &auth)];
    let buffers = [0, 1, 2, 3, 4].map(slot);
    let [src, a, w, c, dst] = buffers;
    let quarter = |i: u64| c.subspan(i * (48 << 16), 48 << 16).unwrap();
    let mut nodes = vec![copy(&auth, src, c, [128, 128, 192])];
    nodes.extend((0..4).map(|i| update(kn(48, [a, w, quarter(i)]))));
    nodes.push(copy(&auth, c, dst, [128, 128, 192]));
    let nodes = infer(nodes, &buffers).unwrap();
    for node in &nodes[1..5] {
        assert_eq!(node.after, [0]);
    }
    assert_eq!(nodes[5].after, [1, 2, 3, 4]);
    let d = stock(&nodes, &buffers, &kernels).unwrap();
    assert!(d.updates_outputs());
    assert_eq!((d.issued_mme_wds, d.increments()), (4, 1));
    check_registers(&d, &nodes, &[]);
    // A TPC store of a strided or partial view is not a seed.
    let partial = copy(&auth, src, c.subspan(0, 96 << 16).unwrap(), [128, 128, 96]);
    let bad = vec![partial, update(kn(192, [a, w, c]))];
    assert_eq!(infer(bad, &buffers).err(), Some(PacketError::Address));
}

#[test]
fn seed_rules_cover_every_overlap_format_and_extent() {
    let buffers = [0, 1].map(slot);
    let [c, other] = buffers;
    let view = |span, write, kind, dense| Access {
        span,
        write,
        kind,
        dense,
        axes: vec![],
        raw_bytes: false,
    };
    let out = view(
        c.subspan(1 << 16, 2 << 16).unwrap(),
        true,
        Element::F32,
        true,
    );
    let seed = view(c, true, Element::F32, true);
    assert_eq!(check_seed_of(&out, &[(7, seed.clone())]), Ok(7));
    let elsewhere = view(other, true, Element::F32, true);
    assert_eq!(
        check_seed_of(&out, &[(1, elsewhere.clone()), (4, seed.clone())]),
        Ok(4)
    );
    let reader = view(c.subspan(0, 1 << 16).unwrap(), false, Element::F32, true);
    // Adjacent to the destination, but not overlapping it.
    assert_eq!(
        check_seed_of(&out, &[(4, seed.clone()), (5, reader)]),
        Ok(4)
    );
    for previous in [
        vec![],
        vec![(1, elsewhere)],
        vec![(4, view(c, false, Element::F32, true))],
        vec![(4, view(c, true, Element::F32, false))],
        vec![(4, view(c, true, Element::Bf16, true))],
        vec![(4, view(c, true, Element::U32, true))],
        vec![(
            4,
            view(c.subspan(0, 2 << 16).unwrap(), true, Element::F32, true),
        )],
        vec![
            (4, seed.clone()),
            (5, view(out.span, false, Element::F32, true)),
        ],
        vec![(4, seed.clone()), (5, out.clone())],
    ] {
        assert_eq!(check_seed_of(&out, &previous), Err(PacketError::Address));
    }
    for bad in [
        view(out.span, false, Element::F32, true),
        view(out.span, true, Element::F32, false),
        view(out.span, true, Element::Bf16, true),
    ] {
        assert_eq!(
            check_seed_of(&bad, &[(4, seed.clone())]),
            Err(PacketError::Address)
        );
    }
}

// A K half declares the same whole-stack footprint as the full product.
// It is an ordinary store, so it may seed an update. Neither selection
// leaves a register behind for the next descriptor in a list.
#[test]
fn k_halves_store_ordinarily_and_lists_restore_unselected_registers() {
    let buffers = [0, 1, 2, 3, 4, 5].map(slot);
    let [a, w, c, u, y, z] = buffers;
    for h in [KHalf::Lower, KHalf::Upper] {
        let full = half(96, [a, w, c], None);
        let part = half(96, [a, w, c], Some(h));
        let [Operation::DenseF32(g), Operation::DenseF32(s)] = [&full.op, &part.op] else {
            unreachable!()
        };
        assert_eq!(s.selection(), Some(DenseF32Selection::KHalf(h)));
        let [x, y_] = [g, s].map(|p| accesses(&Operation::DenseF32(*p), &buffers).unwrap());
        assert_eq!(x.len(), y_.len());
        for (l, r) in x.iter().zip(&y_) {
            assert_eq!(
                (l.span, l.write, l.kind, l.dense),
                (r.span, r.write, r.kind, r.dense)
            );
            assert_eq!(l.axes, r.axes);
        }
    }
    let nodes = vec![
        half(96, [a, w, c], Some(KHalf::Upper)),
        half(96, [a, w, u], None),
        update(kn(96, [a, w, c])),
        half(96, [a, w, y], Some(KHalf::Lower)),
        kn(96, [a, w, z]),
        kn(96, [c, u, slot(6)]),
    ];
    let buffers = [0, 1, 2, 3, 4, 5, 6].map(slot);
    let nodes = infer(nodes, &buffers).unwrap();
    assert_eq!(nodes[2].after, [0]);
    assert_eq!(nodes[5].after, [1, 2]);
    let d = stock(&nodes, &buffers, &[]).unwrap();
    assert!(d.updates_outputs());
    assert_eq!((d.issued_mme_wds, d.increments()), (6, 1));
    // Replays each delta against the exact selected or ordinary words.
    check_registers(&d, &nodes, &[]);
    // A K half alone needs no seed and no graph restriction.
    let alone = [half(8, [a, w, c], Some(KHalf::Lower))];
    let d = stock(&alone, &buffers, &[]).unwrap();
    assert!(!d.updates_outputs());
    check_registers(&d, &alone, &[]);
    assert_eq!(
        Dag::new(&alone, &buffers, commands(), &[], &pool()).err(),
        Some(PacketError::Sync)
    );
}

#[test]
fn updated_programs_refuse_marker_worker_and_split_trace_images() {
    let buffers = [0, 1, 2, 3].map(slot);
    let [a, w, c, u] = buffers;
    let control = infer(vec![kn(48, [a, w, c]), kn(48, [c, w, u])], &buffers).unwrap();
    let nodes = vec![
        kn(48, [a, w, c]),
        update(kn(48, [a, w, c])),
        kn(48, [c, w, u]),
    ];
    let nodes = infer(nodes, &buffers).unwrap();
    let plain = stock(&control, &buffers, &[]).unwrap();
    let d = stock(&nodes, &buffers, &[]).unwrap();
    assert!(!plain.updates_outputs() && d.updates_outputs());
    let marks = |g: &Dag| span(8 << 20, (g.marker_pages() * PAGE) as u64);
    let workers = |g: &Dag| span(9 << 20, (g.worker_pages() * PAGE) as u64);
    let packed = |g: &Dag| span(9 << 20, (g.worker_layout_pages(true) * PAGE) as u64);
    assert!(plain.marked(marks(&plain)).is_ok());
    assert!(plain.worker_markers(workers(&plain)).is_ok());
    assert!(plain.worker_layout(packed(&plain), true).is_ok());
    let split = plain.split_queue_trace_pages();
    assert_ne!(split.err(), Some(PacketError::Job));
    let job = Some(PacketError::Job);
    assert_eq!(d.marked(marks(&d)).err(), job);
    assert_eq!(d.worker_markers(workers(&d)).err(), job);
    assert_eq!(d.worker_layout(packed(&d), true).err(), job);
    assert_eq!(d.split_queue_trace_pages().err(), job);
    if let Ok(pages) = split {
        let storage = span(9 << 20, (pages * PAGE) as u64);
        assert!(plain.split_worker_markers(storage).is_ok());
        assert_eq!(d.split_worker_markers(storage).err(), job);
    }
}

// Neighbours in one list are encoded as register deltas. Each strict
// product must select its type, and each ordinary one must restore it.
#[test]
fn strict_and_ordinary_neighbours_each_load_their_own_type() {
    let buffers = [0, 1, 2, 3, 4, 5, 6, 7].map(slot);
    let [a, w, c, u, x, y, z, last] = buffers;
    let build = |strict: bool| {
        let nodes = vec![
            kn(96, [a, w, c]),
            kn(96, [a, w, u]),
            kn(96, [a, w, x]),
            update(kn(96, [a, w, c])),
            update(kn(96, [a, w, u])),
            half(96, [a, w, y], Some(KHalf::Upper)),
            kn(96, [a, w, z]),
            kn(96, [c, u, last]),
        ];
        let mut nodes = infer(nodes, &buffers).unwrap();
        for id in [1, 3, 5, 6] {
            let Operation::DenseF32(g) = &mut nodes[id].op else {
                unreachable!()
            };
            if strict {
                *g = g.strict();
            }
        }
        nodes
    };
    let [plain, mixed] = [false, true].map(build);
    let graphs = [&plain, &mixed].map(|nodes| {
        let d = stock(nodes, &buffers, &[]).unwrap();
        check_registers(&d, nodes, &[]);
        d
    });
    // Only the static programs grow. Work and completions are the same.
    assert_eq!(
        graphs
            .each_ref()
            .map(|d| (d.issued_mme_wds, d.increments())),
        [(8, 1); 2]
    );
    assert_ne!(graphs[0].image, graphs[1].image);
    for (l, r) in plain.iter().zip(&mixed) {
        assert_eq!(l.after, r.after);
        let [l, r] = [l, r].map(|n| accesses(&n.op, &buffers).unwrap());
        assert_eq!(l.len(), r.len());
        for (l, r) in l.iter().zip(&r) {
            assert_eq!(
                (l.span, l.write, l.kind, l.dense, &l.axes),
                (r.span, r.write, r.kind, r.dense, &r.axes)
            );
        }
    }
}
