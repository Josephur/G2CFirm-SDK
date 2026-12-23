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
        Err(PacketError::CommandSpace)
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
        assert_eq!(
            encode(&nodes, 1, tiled).err(),
            Some(PacketError::CommandSpace)
        );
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

fn stock_windows(depth: u32) -> Signaling {
    Signaling::Fused {
        table: None,
        depth,
        policy: Fusion::WindowedTiled,
    }
}

#[test]
fn stock_tiled_windows_preserve_the_command_stream_and_all_credit_boundaries() {
    let nodes = chain(64 * 9 + 1);
    let reference = encode(
        &nodes,
        nodes.len() * 2,
        Signaling::Fused {
            table: None,
            depth: 128,
            policy: Fusion::TiledMixed,
        },
    )
    .unwrap();
    assert_eq!(reference.increments(), 10);
    for depth in [5, 6, 9, 10, 11, 128] {
        let d = encode(&nodes, nodes.len() * 2, stock_windows(depth)).unwrap();
        assert_eq!(d.image(), reference.image());
        assert_eq!(d.increments(), reference.increments());
        assert_eq!(d.windows.is_empty(), depth > d.increments());
        if d.windows.is_empty() {
            continue;
        }
        assert_eq!(d.windows.len() as u32, d.increments().div_ceil(depth - 1));
        let mut start = 0;
        for w in &d.windows {
            assert_eq!(w.end, (start + depth - 1).min(d.increments()));
            assert_eq!(w.stock, (w.end * 64).min(nodes.len() as u32));
            assert_eq!(
                (w.routed, w.edma, w.edma_bank, w.counters),
                (0, 0, 0, [0; 2])
            );
            start = w.end;
        }
        for pi in [0, 244, u32::MAX - 3] {
            let first = || Ccb::new(pi, 256, 4).unwrap();
            assert_eq!(
                reference.enqueue(first(), 1, CG, [4, 24], depth).err(),
                Some(PacketError::Completion)
            );
            let words: Vec<_> = d
                .window_ccbs(first(), 1, CG, [4, 24], depth)
                .unwrap()
                .into_iter()
                .flat_map(|ccb| ccb.finish().unwrap())
                .collect();
            let direct = reference
                .enqueue(first(), 1, CG, [4, 24], 128)
                .unwrap()
                .finish()
                .unwrap();
            assert_eq!(words, direct);
        }
    }
    for depth in [0, 1, 4] {
        assert_eq!(
            encode(&nodes, nodes.len() * 2, stock_windows(depth)).err(),
            Some(PacketError::Completion)
        );
    }
    assert_eq!(
        encode(&long_graph(3), 6, stock_windows(8)).err(),
        Some(PacketError::Sync)
    );
    let routed = Signaling::Fused {
        table: Some(table()),
        depth: 8,
        policy: Fusion::WindowedTiled,
    };
    assert_eq!(
        encode(&nodes, nodes.len() * 2, routed).err(),
        Some(PacketError::Sync)
    );
}

#[test]
fn stock_tiled_windows_keep_physical_releases_with_their_producers() {
    let k = kernel(&[0; 32]);
    let nodes: Vec<_> = (0..900)
        .map(|i: usize| {
            let after = i.checked_sub(1).into_iter().collect();
            if i.is_multiple_of(2) {
                product(i + 1, 0, i + 2, after)
            } else {
                Node {
                    op: add_from(&k, i + 1, i + 2, Cache::Prefetch),
                    after,
                }
            }
        })
        .collect();
    let graph = encode(&nodes, 2 * nodes.len(), stock_windows(6)).unwrap();
    assert!(graph.windows.len() > 1);
    let mut previous = Window::default();
    for w in &graph.windows {
        assert!((1..6).contains(&(w.end - previous.end)));
        assert!(w.stock > previous.stock);
        assert!(
            w.counters
                .iter()
                .zip(previous.counters)
                .all(|(&now, old)| now >= old)
        );
        assert_eq!(w.routed, 0);
        previous = *w;
    }
    assert_eq!(previous.stock, 450);
    assert_eq!(previous.end, graph.increments());
    assert_eq!(previous.counters, graph.counters());
    assert_ne!(previous.counters, [0; 2]);
    let first = || Ccb::new(244, 256, 4).unwrap();
    let words: Vec<_> = graph
        .window_ccbs(first(), 1, CG, [4, 24], 6)
        .unwrap()
        .into_iter()
        .flat_map(|ccb| ccb.finish().unwrap())
        .collect();
    assert_eq!(
        words,
        graph
            .enqueue(first(), 1, CG, [4, 24], 128)
            .unwrap()
            .finish()
            .unwrap()
    );
}

#[test]
fn stock_tiled_windows_cover_releases_after_two_tile_dependencies() {
    const K: usize = 128;
    const N: usize = 4224;
    const LD: usize = N + 128;
    const SLOT: usize = 2 * N + 256;

    // Pitched weights force a fully released stock product. Interleaving
    // dense products also exercises the virtual signal for the second tile.
    let buffers = [span(16 << 20, 72 << 20)];
    let auth = kernel(&[0; 32]);
    let row = |i: usize| span((24 << 20) + (i * SLOT) as u64, (2 * N) as u64);
    for interleave in [false, true] {
        let last = 1 + (0x7fff / Group::Tpc.engines()) as usize;
        for n in [1, 37, 131, 263, last, last + 1] {
            if interleave && n >= last {
                continue;
            }
            let mut nodes = Vec::new();
            for i in 0..n {
                let (off, ld) = if interleave && i.is_multiple_of(2) {
                    (20, N)
                } else {
                    (16, LD)
                };
                let g = Gemm::bf16(
                    1,
                    K as u32,
                    N as u32,
                    Bf16Matrix::new(row(i * 2).address(), (K * 2) as u64, K as u32),
                    Bf16Matrix::new(
                        span(off << 20, (2 * ld * K) as u64).address(),
                        (2 * ld * K) as u64,
                        ld as u32,
                    ),
                    Bf16Matrix::new(row(i * 2 + 1).address(), (N * 2) as u64, N as u32),
                )
                .unwrap();
                assert_eq!(g.tile_count(), 2);
                let t = auth
                    .launch(
                        &[buffers[0], code()],
                        code(),
                        &[2 * i + 1, 2 * i + 2].map(|j| Tensor::dense(row(j), &[128, 33]).unwrap()),
                        &[if i.is_multiple_of(2) { 0x3f80 } else { 0xbf80 }],
                        IndexSpace {
                            base: [0; 5],
                            grid: [1, 33, 1, 1, 1],
                            box_size: [1, 3, 1, 1, 1],
                            first_tpc: 0,
                        },
                        Cache::Prefetch,
                    )
                    .unwrap();
                nodes.push(Node {
                    op: Operation::Gemm(g),
                    after: vec![],
                });
                nodes.push(Node {
                    op: Operation::Tpc(t),
                    after: vec![],
                });
            }
            let nodes = Dag::with_tiled_dependencies(nodes, &buffers).unwrap();

            let result = encode(&nodes, 6 * n + 8, stock_windows(128));
            if n > last {
                assert_eq!(result.err(), Some(PacketError::Sync));
                continue;
            }
            let graph = result.unwrap();
            let n = n as u32;
            let (credits, releases) = if interleave {
                (5 * (n / 2) + 1, n / 2)
            } else {
                (5 * n - 1, n - 1)
            };
            assert_eq!(graph.stock_mme_wds(), 2 * n);
            assert_eq!(graph.increments(), credits);
            assert_eq!(graph.counters(), [0, 24 * releases]);
            assert_eq!(graph.windows.is_empty(), credits < 128);
            let first = || Ccb::new(244, 256, 4).unwrap();
            if graph.windows.is_empty() {
                graph
                    .enqueue(first(), 1, CG, [4, 24], 128)
                    .unwrap()
                    .finish()
                    .unwrap();
                continue;
            }
            let chunks = graph.window_ccbs(first(), 1, CG, [4, 24], 128).unwrap();
            assert_eq!(chunks.len(), graph.windows.len());
            let strict: Vec<_> = chunks
                .into_iter()
                .flat_map(|x| x.finish().unwrap())
                .collect();
            let batches = graph.stream_batches(first(), 1, CG, [4, 24], 128).unwrap();
            assert_eq!(batches.iter().map(|(_, n)| n).sum::<u32>(), credits);
            assert_eq!(
                strict,
                batches
                    .into_iter()
                    .flat_map(|(words, _)| words)
                    .collect::<Vec<_>>()
            );
        }
    }
}

#[test]
fn a_short_command_run_is_not_an_invalid_length() {
    // Products and launches alternate, so the image is smaller than the bound.
    let k = kernel(&[0; 32]);
    let mixed: Vec<_> = (0..96)
        .map(|i| match i % 3 {
            2 => Node {
                op: add_from(&k, i - 1, 100 + i, Cache::Prefetch),
                after: vec![],
            },
            _ => product(200, 201, i, vec![]),
        })
        .collect();
    let mixed = Dag::with_data_dependencies(mixed, &[span(16 << 20, 72 << 20)]).unwrap();
    // Far more than eight nodes share a page here.
    let products: Vec<_> = (0..128).map(|i| product(0, 1, 2 + i, vec![])).collect();
    let fused = |policy| Signaling::Fused {
        table: None,
        depth: 128,
        policy,
    };
    for nodes in [&mixed, &products] {
        let bound = Dag::page_count(nodes).unwrap();
        for policy in [
            Fusion::Chains,
            Fusion::Trains,
            Fusion::Independent,
            Fusion::Planned,
            Fusion::PlannedFastSync,
            Fusion::WidePairs,
            Fusion::LongRuns,
            Fusion::ShortPrograms,
            Fusion::Pipelined,
            Fusion::PipelinedShort,
            Fusion::LongPipeline,
            Fusion::MixedThroughput,
            Fusion::TiledMixed,
            Fusion::WindowedTiled,
            Fusion::FastSync,
        ] {
            let full = encode(nodes, bound, fused(policy)).unwrap();
            let used = full.image.len() / PAGE;
            assert!(used <= bound);
            if matches!(policy, Fusion::WindowedTiled) {
                assert!(used < bound);
            }
            for pages in [used, (used + 1).min(bound)] {
                let d = encode(nodes, pages, fused(policy)).unwrap();
                assert_eq!(d.image, full.image);
            }
            for pages in [used - 1, used / 2, used / 4, 1] {
                if (1..used).contains(&pages) {
                    assert_eq!(
                        encode(nodes, pages, fused(policy)).err(),
                        Some(PacketError::CommandSpace),
                        "policy {} in {pages} of {used} pages",
                        policy as u8
                    );
                }
            }
        }
    }
    let used = encode(&products, 256, stock_windows(128)).unwrap();
    assert!(used.image.len() / PAGE < products.len() / 8);

    // A program that is invalid by itself keeps its error in any run.
    let mut wide = chain(70);
    wide[69].after = (0..69).collect();
    let mut cyclic = products.clone();
    cyclic[0].after = vec![0];
    for pages in [1, 64, 512] {
        for (bad, error) in [
            (&wide, PacketError::Length),
            (&chain(4097), PacketError::Length),
            (&cyclic, PacketError::Job),
        ] {
            assert_eq!(
                encode(bad, pages, stock_windows(128)).err(),
                Some(error),
                "{pages} pages"
            );
        }
    }
    // An overlong page program is invalid even with no page left for it.
    let mut empty = Dag::empty(span(0, PAGE as u64), false, None, 0);
    empty.image.resize(PAGE, 0);
    let words = vec![0; CONTEXT / 4 + 1];
    assert_eq!(
        empty.stage_page(Group::Mme, &words, false, None).err(),
        Some(PacketError::Length)
    );
    assert_eq!(
        empty.stage_page(Group::Mme, &words[..8], false, None).err(),
        Some(PacketError::CommandSpace)
    );
}

#[test]
fn a_routed_list_with_a_matrix_lead_reports_a_short_command_run() {
    // The lead, the TPC writer and the routed train share one dispatch.
    let mut nodes: Vec<_> = (0..64).map(|i| product(0, 1, 40 + i, vec![])).collect();
    nodes.push(long_runs::route_writer(8, 64, (0..63).collect()));
    nodes.push(long_runs::compact_train(8, 64, 9, vec![64]));
    let run = |pages: usize| {
        Dag::new_with_capabilities(
            &nodes,
            &[data()],
            span(0, (pages * PAGE) as u64),
            &[
                KernelBinding::from_authenticated(code(), &kernel(&[0; 32])),
                KernelBinding::from_authenticated(long_runs::pub_code(), &kernel(&[0; 64])),
            ],
            &pool(),
            None,
            Signaling::Fused {
                table: Some(table()),
                depth: 128,
                policy: Fusion::LongRuns,
            },
        )
    };
    let full = run(Dag::page_count(&nodes).unwrap()).unwrap();
    assert!(matches!(full.dispatches[1], Dispatch::Prefixed(_)));
    let used = full.image.len() / PAGE;
    assert_eq!(run(used).unwrap().image, full.image);
    for pages in 1..used {
        assert_eq!(run(pages).err(), Some(PacketError::CommandSpace), "{pages}");
    }
}
