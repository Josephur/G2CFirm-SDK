// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

fn table() -> Span {
    span(10 << 20, PAGE as u64)
}

fn windowed(depth: u32) -> Signaling {
    Signaling::CompactWindowed(
        table(),
        WindowPolicy {
            depth,
            pair_relays: false,
        },
    )
}

fn encode(nodes: &[Node], pages: usize, signaling: Signaling) -> Result<Dag> {
    Dag::new_with_capabilities(
        nodes,
        &[span(16 << 20, 72 << 20)],
        span(96 << 20, (pages * PAGE) as u64),
        &[KernelBinding::from_authenticated(code(), &kernel(&[0; 32]))],
        &pool(),
        None,
        signaling,
    )
}

// Only the very last product reads the routed result. The intervening
// control chain must carry the dependency across every window.
fn long_graph(n: usize) -> Vec<Node> {
    let train = CompactTrain::packed(
        64,
        64,
        64,
        1,
        &[(1, Input::Bf16)],
        matrix(0).subspan(0, 8192).unwrap(),
        matrix(1),
        1,
        matrix(2).subspan(0, 8192).unwrap(),
        matrix(4100).subspan(0, 4).unwrap(),
    )
    .unwrap();
    let mut nodes = vec![Node {
        op: Operation::CompactMme(train),
        after: vec![],
    }];
    for i in 1..n {
        nodes.push(product(
            if i + 1 == n { 2 } else { 0 },
            1,
            i + 2,
            vec![i - 1],
        ));
    }
    nodes
}

#[test]
fn large_windowed_graph_keeps_transitive_edges_page_and_ring_checks() {
    let n = 1601;
    let mut nodes = long_graph(n);
    let build = |nodes: &[Node], signaling| encode(nodes, 2 * n, signaling);
    let d = build(&nodes, windowed(128)).unwrap();
    assert_eq!(d.image().0.bytes(), (2 * n * PAGE) as u64);
    assert_eq!(d.counters(), [2 * n as u32, 0]);
    let mut previous = 0;
    for w in &d.windows {
        assert!((1..128).contains(&(w.end - previous)));
        assert_eq!(w.counters, [w.end, 0]);
        assert_eq!((w.routed, w.stock), (1, w.end / 2 - 1));
        previous = w.end;
    }
    assert_eq!(previous, d.increments());
    let first = || Ccb::new(u32::MAX - 3, 256, 4).unwrap();
    // At four-byte submission alignment the split adds no padding.
    // All encoded commands, fetch-boundary NOPs and barriers must match,
    // even across PI wrap and a graph larger than the physical ring.
    let parts = d.stream_batches(first(), 1, CG, [4, 24], 128).unwrap();
    assert_eq!(parts.iter().map(|(_, n)| *n).sum::<u32>(), d.increments());
    assert!(parts.iter().all(|(_, n)| (1..=42).contains(n)));
    let words: Vec<_> = parts.into_iter().flat_map(|(words, _)| words).collect();
    assert!(words.len() * 4 > RING);
    let baseline: Vec<_> = d
        .window_ccbs(first(), 1, CG, [4, 24], 128)
        .unwrap()
        .into_iter()
        .flat_map(|ccb| ccb.finish().unwrap())
        .collect();
    assert_eq!(words, baseline);
    assert!(d.stream_batches(first(), 1, CG, [4, 24], 1).is_err());
    assert!(d.stream_batches(first(), 1, CG, [4, 23], 128).is_err());
    let ccbs = d.window_ccbs(first(), 1, CG, [4, 24], 128).unwrap();
    assert_eq!(ccbs.len(), d.windows.len());
    for ccb in ccbs {
        let bytes = ccb.finish().unwrap().len() * 4;
        assert!((1..=RING - 256).contains(&bytes));
    }
    assert!(matches!(
        d.window_ccbs(first(), 1, CG, [4, 24], 126),
        Err(PacketError::Completion)
    ));
    // Even when the credit budget allows the cut, a single overlong CCB fails.
    let wide = build(&nodes, windowed(2048)).unwrap();
    assert!(matches!(
        wide.window_ccbs(first(), 1, CG, [4, 24], 2048),
        Err(PacketError::Length)
    ));
    assert!(matches!(
        encode(&nodes, 2 * n - 1, windowed(128)),
        Err(PacketError::Length)
    ));
    for signaling in [
        Signaling::Compact(table()),
        Signaling::CompactGrouped(table()),
    ] {
        assert!(matches!(build(&nodes, signaling), Err(PacketError::Length)));
    }
    let fused = Signaling::Fused {
        table: Some(table()),
        depth: 128,
        policy: Fusion::Trains,
    };
    assert_eq!(build(&nodes, fused).unwrap().windows, d.windows);
    nodes[n / 2].after.clear();
    assert!(matches!(
        build(&nodes, windowed(128)),
        Err(PacketError::Address)
    ));
    nodes[n / 2].after.push(n - 1);
    assert!(matches!(
        build(&nodes, windowed(128)),
        Err(PacketError::Job)
    ));
}

#[test]
fn stock_stays_single_ring_and_windowed_closure_is_bounded_before_allocation() {
    let count = (RING - 256) / 56;
    let nodes = chain(count + 1);
    let stock = Signaling::Fused {
        table: None,
        depth: 128,
        policy: Fusion::Trains,
    };
    assert!(encode(&nodes[..count], 2 * count, stock).is_ok());
    for signaling in [Signaling::PerNode, Signaling::Grouped, stock] {
        assert!(matches!(
            encode(&nodes, 2 * count + 2, signaling),
            Err(PacketError::Length)
        ));
    }
    // A malformed edge distinguishes the boundary from an oversize refusal.
    let mut large = long_graph(4097);
    large[0].after.push(usize::MAX);
    assert!(matches!(
        encode(&large[..4096], 8192, windowed(128)),
        Err(PacketError::Job)
    ));
    assert!(matches!(
        encode(&large, 8194, windowed(128)),
        Err(PacketError::Length)
    ));
}

#[test]
fn short_sob_overflow_fails_across_drained_windows() {
    let k = kernel(&[0; 32]);
    let mut nodes = long_graph(2);
    let limit = (0x7fff / Group::Tpc.engines()) as usize;
    for i in 0..=limit {
        let t = k
            .launch(
                &[span(16 << 20, 72 << 20), code()],
                code(),
                &[i + 3, i + 4].map(|j| Tensor::dense(matrix(j), &[128, 32]).unwrap()),
                &[0x4000],
                IndexSpace {
                    base: [0; 5],
                    grid: [1, 32, 1, 1, 1],
                    box_size: [1, 2, 1, 1, 1],
                    first_tpc: 0,
                },
                Cache::Prefetch,
            )
            .unwrap();
        nodes.push(Node {
            op: Operation::Tpc(t),
            after: vec![i + 1],
        });
    }
    let build = |n| encode(&nodes[..2 + n], 3 * n + 4, windowed(128));
    let last = build(limit).unwrap();
    assert_eq!(last.windows.last().unwrap().counters, [4, 32760]);
    assert!(matches!(build(limit + 1), Err(PacketError::Sync)));
}

#[test]
fn dependency_builder_also_accepts_a_windowed_compact_graph() {
    let buffers = [span(16 << 20, 72 << 20)];
    let nodes = Dag::with_data_dependencies(long_graph(1601), &buffers).unwrap();
    assert_eq!(nodes.last().unwrap().after, [1599]);
    for policy in [
        Fusion::PlannedFastSync,
        Fusion::WidePairs,
        Fusion::RoutedSync,
        Fusion::LongRuns,
    ] {
        let d = encode(
            &nodes,
            2 * nodes.len(),
            Signaling::Fused {
                table: Some(table()),
                depth: 128,
                policy,
            },
        )
        .unwrap();
        assert!(d.schedule_report().unwrap().order().eq(0..1601));
        let w = d.windows.last().unwrap();
        assert_eq!((w.stock, w.routed, w.end), (1600, 1, d.increments()));
    }
    for input in [long_graph(4097), chain((RING - 256) / 56 + 1)] {
        assert!(matches!(
            Dag::with_data_dependencies(input, &buffers),
            Err(PacketError::Length)
        ));
    }
}

#[test]
fn tiled_dependencies_bound_logical_nodes_and_check_the_actual_single_ring() {
    let buffers = &[span(16 << 20, 72 << 20)];
    let depth = 128;
    let tiled = Signaling::Fused {
        table: None,
        depth,
        policy: Fusion::TiledMixed,
    };
    let control = Signaling::Fused {
        table: None,
        depth,
        policy: Fusion::MixedThroughput,
    };
    let max = (RING - 256) / 56;
    for n in [max + 1, 4096] {
        let mut nodes = chain(n);
        for node in &mut nodes {
            node.after.clear();
        }
        assert_eq!(
            Dag::with_data_dependencies(nodes.clone(), buffers).err(),
            Some(PacketError::Length)
        );
        let nodes = Dag::with_tiled_dependencies(nodes, buffers).unwrap();
        for (i, node) in nodes.iter().enumerate().skip(1) {
            assert!(node.after.contains(&(i - 1)));
        }
        assert_eq!(
            encode(&nodes, 2 * n, control).err(),
            Some(PacketError::Length)
        );
        let d = encode(&nodes, 2 * n, tiled).unwrap();
        assert_eq!(d.stock_mme_wds, n as u32);
        assert_eq!(d.issued_mme_wds, n as u32);
        assert_eq!(d.increments(), n.div_ceil(64) as u32);
        assert!(d.windows.is_empty());
        for (i, ids) in (0..n).collect::<Vec<_>>().chunks(64).enumerate() {
            assert_eq!(d.dispatch_nodes(i), Some(ids));
        }
        for start in [0, 244, u32::MAX - 3] {
            let first = || Ccb::new(start, 256, 4).unwrap();
            let words = d
                .enqueue(first(), 1, CG, [4, 24], depth)
                .unwrap()
                .finish()
                .unwrap();
            assert!((1..=RING - 256).contains(&(words.len() * 4)));
            assert_eq!(
                d.enqueue(first(), 1, CG, [4, 24], d.increments()).err(),
                Some(PacketError::Completion)
            );
        }
        assert_eq!(encode(&nodes, 1, tiled).err(), Some(PacketError::Length));
    }
    let mut over = chain(4097);
    over[0].after.push(usize::MAX);
    assert_eq!(
        Dag::with_tiled_dependencies(over.clone(), buffers).err(),
        Some(PacketError::Length)
    );
    assert_eq!(encode(&over, 8194, tiled).err(), Some(PacketError::Length));
    over.pop();
    assert_eq!(
        Dag::with_tiled_dependencies(over.clone(), buffers).err(),
        Some(PacketError::Job)
    );
    assert_eq!(encode(&over, 8192, tiled).err(), Some(PacketError::Job));
}
