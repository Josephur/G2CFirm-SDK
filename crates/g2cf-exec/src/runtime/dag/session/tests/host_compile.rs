// SPDX-License-Identifier: MIT OR Apache-2.0
//! The host-only compilation against the plan of an owning Compact session.
use super::page_bound::Graphs;
use super::*;
use crate::packets::PacketError;
use g2cf_proto::mme_indirect::{CAP_ALL, CAP_COMPACT_PITCHES, CAP_COMPACT_SRAM_B};

const DEPTH: u32 = 128;

fn words(nodes: &[Node]) -> u64 {
    nodes
        .iter()
        .map(|n| match &n.op {
            Operation::Gemm(g) => u64::from(g.tile_count()),
            Operation::Fp32(g) => u64::from(g.tile_count()),
            Operation::Reduction(_) => 2,
            Operation::CompactMme(t) => u64::from(t.slots()),
            _ => 0,
        })
        .sum()
}

/// Everything `prepare_tiled_mixed_pipeline` does before its first upload,
/// in the same order, for an owner with these limits.
fn session(state: &ResidentState, nodes: &[Node], depth: u32, caps: u32) -> Result<Dag> {
    let signaling = Signaling::Fused {
        table: None,
        depth,
        policy: Fusion::TiledMixed,
    };
    let (_, pages, dag) = state.plan_dag(nodes, &sync_pool(), signaling)?;
    assert_eq!(pages, dag.command_pages());
    if let Some(plan) = dag.compact_plan() {
        plan.validate_caps(caps)?;
    }
    dag.preflight(Ccb::new(0, 256, 4)?, 1, CG, [4, 24], depth)?;
    Ok(dag)
}

fn host(
    state: &ResidentState,
    nodes: &[Node],
    kernels: &[(Span, &Authenticated<'_>)],
    depth: u32,
    caps: u32,
) -> std::result::Result<Dag, PacketError> {
    let bound = Dag::command_pages_upper_bound(nodes)?;
    let commands = state.shared.find_command_slot(bound, true).unwrap().1;
    let owner = CompactOwner {
        table: state.compact.as_ref().unwrap().table_pool,
        depth,
        caps,
    };
    let pool = sync_pool();
    Dag::new_tiled_mixed_routed(nodes, &state.data_buffers, commands, kernels, &pool, owner)
}

fn packet_error<T>(r: Result<T>) -> PacketError {
    *r.err().unwrap().downcast_ref::<PacketError>().unwrap()
}

/// Compare both results in full, or both refusals.
fn same(host: std::result::Result<Dag, PacketError>, live: Result<Dag>, what: &str) -> Option<Dag> {
    let live = match live {
        Ok(live) => live,
        Err(e) => {
            let e = packet_error::<()>(Err(e));
            assert_eq!(host.err(), Some(e), "{what}");
            return None;
        }
    };
    let host = host.unwrap_or_else(|e| panic!("{what}: {e}"));
    assert_eq!(host.image(), live.image(), "{what}");
    assert_eq!(host.windows, live.windows, "{what}");
    assert_eq!(host.window_increments(), live.window_increments());
    assert_eq!(host.command_pages(), live.command_pages());
    assert_eq!(host.compact_records(), live.compact_records());
    assert_eq!(host.configuration(), live.configuration());
    assert_eq!(host.counters(), live.counters());
    match (host.compact_plan(), live.compact_plan()) {
        (None, None) => {}
        (Some(a), Some(b)) => {
            assert_eq!(a.cfg, b.cfg, "{what}");
            assert_eq!(a.table_span, b.table_span);
            assert_eq!(a.table_bytes, b.table_bytes, "{what}");
            assert_eq!(a.passthrough_zero_spans, b.passthrough_zero_spans);
        }
        _ => panic!("{what}: only one result has a run table"),
    }
    Some(host)
}

#[test]
fn host_result_equals_the_plan_of_the_session() {
    // Kinds of Graphs::add. 6 is a routed product.
    let menus: [&[usize]; 6] = [
        &[6],
        &[0, 1, 3],
        &[0, 1, 2, 3, 5],
        &[0, 3, 6],
        &[1, 5, 6],
        &[0, 1, 2, 3, 5, 6],
    ];
    let k = table_free_kernel();
    // [routed only, ordinary only, mixed] programs, and split ones.
    let (mut equal, mut split, mut refused) = ([0; 3], 0, 0);
    for seed in 0..90u64 {
        let mut g = Graphs::new(seed);
        let menu = menus[seed as usize % menus.len()];
        for _ in 0..1 + g.rng.below(24) {
            // Route words of the next train, after all MME work before it.
            g.routed = 4 * words(&g.nodes);
            let kind = menu[g.rng.below(menu.len())];
            if kind != 6 || g.routed + 256 <= 4096 {
                g.add(kind);
            }
        }
        let (state, nodes) = (g.state, g.nodes);
        if nodes.is_empty() {
            continue;
        }
        let kernels = [(state.staged_kernels[0].span, &k)];
        for depth in [0, 1, 5, 16, DEPTH] {
            let what = format!("seed {seed} depth {depth}");
            let live = session(&state, &nodes, depth, CAP_ALL);
            let host = host(&state, &nodes, &kernels, depth, CAP_ALL);
            let Some(dag) = same(host, live, &what) else {
                refused += 1;
                continue;
            };
            let windows = dag.window_increments();
            assert!(windows.iter().all(|&n| 0 < n && n < depth), "{what}");
            assert_eq!(windows.iter().sum::<u32>(), dag.increments());
            assert_eq!(dag.command_pages() * PAGE as usize, dag.image().1.len());
            let trains = nodes
                .iter()
                .filter(|n| matches!(n.op, Operation::CompactMme(_)))
                .count();
            assert_eq!(dag.compact_records().is_some(), trains > 0);
            let class = match trains {
                0 => 1,
                n if n == nodes.len() => 0,
                _ => 2,
            };
            equal[class] += 1;
            split += usize::from(windows.len() > 1);
        }
    }
    println!("equal {equal:?} [routed, ordinary, mixed], {split} split, {refused} refused by both");
    assert!(equal.iter().all(|&n| n > 20) && split > 20 && refused > 40);
}

#[test]
fn record_counts_match_the_session_up_to_the_limit() {
    let mut state = make_compact_state(HBM_BASE, 16 << 20, 4 << 20);
    for records in [1, 64, 65, 512, COMPACT_MAX_RUNS] {
        let nodes = capacity::table_nodes(&mut state, records);
        let live = session(&state, &nodes, DEPTH, CAP_ALL);
        let dag = same(host(&state, &nodes, &[], DEPTH, CAP_ALL), live, "records").unwrap();
        assert_eq!(dag.compact_records(), Some(records));
    }
    let nodes = capacity::table_nodes(&mut state, COMPACT_MAX_RUNS + 1);
    let live = session(&state, &nodes, DEPTH, CAP_ALL);
    assert_eq!(packet_error(live), PacketError::Length);
    let host = host(&state, &nodes, &[], DEPTH, CAP_ALL);
    assert_eq!(host.err(), Some(PacketError::Length));
}

// 2,048 rows of K × N weights have 32 tiles. Above 64 rows this policy gives
// each of them its own completion.
fn tall_products(state: &mut ResidentState, products: usize) -> Vec<Node> {
    let mut hbm = |bytes| {
        let data = state.alloc_data(Memory::Hbm, bytes, PAGE).unwrap();
        data.address()
    };
    let (a, b) = (hbm(2048 * 64 * 2), hbm(64 * 64 * 2));
    (0..products)
        .map(|_| {
            let c = hbm(2048 * 64 * 2);
            let g = Gemm::contiguous(2048, 64, 64, Input::Bf16, a, b, c).unwrap();
            assert_eq!(g.tile_count(), 32);
            Node {
                op: Operation::Gemm(g),
                after: vec![],
            }
        })
        .collect()
}

#[test]
fn too_many_completions_without_a_routed_product_fail_on_the_host() {
    let mut state = make_compact_state(HBM_BASE, 16 << 20, 4 << 20);
    let mut nodes = tall_products(&mut state, 4);
    let compile = |nodes: &[Node], depth| host(&state, nodes, &[], depth, CAP_ALL);
    let one = compile(&nodes[..1], DEPTH).unwrap();
    assert_eq!(one.window_increments(), [32]);
    assert_eq!(one.compact_records(), None);
    // 128 completions and a completion group of 128.
    let live = session(&state, &nodes, DEPTH, CAP_ALL);
    let many = PacketError::Tiles {
        node: 0,
        tiles: 32,
        completions: 32,
        total: 128,
        limit: 127,
    };
    assert_eq!(packet_error(live), many);
    let e = compile(&nodes, DEPTH).err().unwrap();
    assert_eq!(e, many);
    // The count at a larger depth says how much has to go.
    assert_eq!(compile(&nodes, 129).unwrap().window_increments(), [128]);
    // One routed product beside them, and the owner splits the program.
    let [a, b, c] = [256, 8192, 256].map(|n| state.alloc_data(Memory::Hbm, n, PAGE).unwrap());
    let routes = state.alloc_compact_routes(4096).unwrap();
    let train = CompactTrain::packed(
        64,
        64,
        1,
        2,
        &[(2, Input::Bf16)],
        a.span(),
        b.span(),
        1,
        c.span(),
        routes.subspan(4 * 128, 8).unwrap(),
    );
    nodes.push(Node {
        op: Operation::CompactMme(train.unwrap()),
        after: vec![],
    });
    let live = session(&state, &nodes, DEPTH, CAP_ALL);
    let compiled = host(&state, &nodes, &[], DEPTH, CAP_ALL);
    let dag = same(compiled, live, "with a train").unwrap();
    assert!(dag.window_increments().len() > 1);
    assert!(dag.increments() > DEPTH);
    assert_eq!(dag.compact_records(), Some(2));
}

#[test]
fn a_published_route_waits_for_its_kernel_as_in_the_session() {
    static TEXT: [u8; 32] = [0; 32];
    let mut spec = crate::tpc::U32_ROUTE;
    spec.text_sha384 = sha384(&TEXT);
    let kernel = spec.authenticate(Kernel::binary(&TEXT).unwrap()).unwrap();
    let mut state = make_compact_state(HBM_BASE, 64 << 20, 4 << 20);
    let staged = stage_offline(&mut state, &kernel);
    let [source, a, b, c, d] = [256, 8192, 8192, 8192, 8192]
        .map(|n| state.alloc_data(Memory::Hbm, n, PAGE).unwrap().span());
    let routes = state.alloc_compact_routes(260).unwrap();
    let published = routes.subspan(0, 256).unwrap();
    let launch = state
        .bind_tpc_launch(
            staged,
            &kernel,
            &[source, published].map(|s| Tensor::dense(s, &[64, 1]).unwrap()),
            &[64, 255],
            IndexSpace {
                base: [0; 5],
                grid: [1; 5],
                box_size: [1; 5],
                first_tpc: 0,
            },
            Cache::Prefetch,
        )
        .unwrap();
    let [m, k, n] = [64; 3];
    let product = Gemm::contiguous(m, k, n, Input::Bf16, a.address(), b.address(), d.address());
    let runs = [(64, Input::Bf16)];
    let train = CompactTrain::packed(k, n, 1, 64, &runs, a, b, 1, c, published).unwrap();
    let node = |op, after| Node { op, after };
    let mut nodes = vec![
        node(Operation::Tpc(launch), vec![]),
        node(Operation::CompactMme(train), vec![0]),
        node(Operation::Gemm(product.unwrap()), vec![1]),
    ];
    let kernels = [(staged.span, &kernel)];
    let live = session(&state, &nodes, DEPTH, CAP_ALL);
    let dag = same(host(&state, &nodes, &kernels, DEPTH, CAP_ALL), live, "ok").unwrap();
    assert_eq!(dag.compact_records(), Some(2));
    // Without the edge both refuse, and so does a host without the kernel.
    nodes[1].after = vec![];
    let live = session(&state, &nodes, DEPTH, CAP_ALL);
    assert!(same(host(&state, &nodes, &kernels, DEPTH, CAP_ALL), live, "edge").is_none());
    nodes[1].after = vec![0];
    let missing = host(&state, &nodes, &[], DEPTH, CAP_ALL);
    assert_eq!(missing.err(), Some(PacketError::Job));
}

#[test]
fn a_product_moved_past_a_routed_pass_is_a_wrong_route_base() {
    let mut g = Graphs::new(0);
    let [a, x, y, c] = [0; 4].map(|_| g.hbm(8192));
    let w = g.weights.span();
    let routes = g.state.alloc_compact_routes(64).unwrap();
    let product = |from: Span, to: Span| {
        let addr = [from, w, to].map(|s| s.address());
        let g = Gemm::contiguous(64, 64, 64, Input::Bf16, addr[0], addr[1], addr[2]);
        Operation::Gemm(g.unwrap())
    };
    let train = |out: Span, at: u64, word: u64| {
        CompactTrain::packed(
            64,
            64,
            1,
            2,
            &[(2, Input::Bf16)],
            a.subspan(0, 256).unwrap(),
            w.subspan(0, 8192).unwrap(),
            1,
            out.subspan(at, 256).unwrap(),
            routes.subspan(4 * word, 8).unwrap(),
        )
        .map(Operation::CompactMme)
        .unwrap()
    };
    let graph = |ops: Vec<Operation>| -> Vec<Node> {
        ops.into_iter()
            .map(|op| Node { op, after: vec![] })
            .collect()
    };
    let both = |ops| {
        let nodes = graph(ops);
        let live = session(&g.state, &nodes, DEPTH, CAP_ALL);
        same(host(&g.state, &nodes, &[], DEPTH, CAP_ALL), live, "order").ok_or_else(|| {
            let host = host(&g.state, &nodes, &[], DEPTH, CAP_ALL);
            host.err().unwrap()
        })
    };
    // Words 0 and 3 belong to the products, 1..3 and 4..6 to the trains.
    let ok = both(vec![
        product(a, x),
        train(c, 0, 1),
        product(a, y),
        train(c, 256, 4),
    ]);
    assert_eq!(ok.unwrap().compact_records(), Some(4));
    // The second product now runs after the second train.
    let moved = both(vec![
        product(a, x),
        train(c, 0, 1),
        train(c, 256, 4),
        product(a, y),
    ]);
    let e = moved.err().unwrap();
    assert_eq!(e, PacketError::RouteBase);
    assert!(e.to_string().contains("route_base"), "{e}");
    assert!(!e.to_string().contains("device address"), "{e}");
    // A single train whose array would begin before the buffer, and one
    // whose last product has no word left in it.
    let early = both(vec![product(a, x), train(c, 0, 0)]);
    assert_eq!(early.err(), Some(PacketError::RouteBase));
    let late = both(vec![train(c, 0, 14), product(a, x)]);
    assert_eq!(late.err(), Some(PacketError::RouteBase));
    // An operand outside every buffer keeps its own error.
    let nodes = graph(vec![train(c, 0, 0)]);
    let owner = CompactOwner {
        table: g.state.compact.as_ref().unwrap().table_pool,
        depth: DEPTH,
        caps: CAP_ALL,
    };
    let commands = g.state.shared.find_command_slot(8, true).unwrap().1;
    let foreign = [routes.span()];
    let r = Dag::new_tiled_mixed_routed(&nodes, &foreign, commands, &[], &sync_pool(), owner);
    assert_eq!(r.err(), Some(PacketError::Address));
}

#[test]
fn capabilities_and_lookup_kernels_are_admitted_as_in_a_session() {
    // Row pitches need an image that reports them.
    let mut state = make_compact_state(HBM_BASE, 64 << 20, 4 << 20);
    let mut hbm = |bytes| state.alloc_data(Memory::Hbm, bytes, PAGE).unwrap().span();
    let (a, b, c) = (hbm(64 * 192 * 2), hbm(1024 * 128 * 2), hbm(64 * 2048 * 4));
    let g = Fp32Gemm::new(
        64,
        128,
        1024,
        BLayout::Nk,
        Bf16Matrix::new(a.address(), a.bytes(), 192),
        Bf16Matrix::new(b.address(), b.bytes(), 128),
        Fp32Matrix::new(c.address(), c.bytes(), 2048),
    )
    .unwrap();
    let routes = state
        .alloc_compact_routes(4 * u64::from(g.tile_count()))
        .unwrap();
    let nodes = [Node {
        op: Operation::CompactMme(CompactTrain::from_fp32(g, routes.span()).unwrap()),
        after: vec![],
    }];
    let pitched = CAP_ALL | CAP_COMPACT_SRAM_B | CAP_COMPACT_PITCHES;
    for (caps, admitted) in [(CAP_ALL, false), (pitched, true)] {
        let live = session(&state, &nodes, DEPTH, caps);
        let dag = same(host(&state, &nodes, &[], DEPTH, caps), live, "caps");
        assert_eq!(dag.is_some(), admitted);
    }
    // An unused H6 kernel does not matter. A used one needs its session.
    let lookup = lookup_kernel();
    let window = stage_offline(&mut state, &lookup).span;
    let kernels = [(window, &lookup)];
    let live = session(&state, &nodes, DEPTH, pitched);
    same(
        host(&state, &nodes, &kernels, DEPTH, pitched),
        live,
        "unused",
    )
    .unwrap();
}

#[test]
fn reusing_host_compile_matches_session_plan_byte_for_byte() {
    let mut state = make_compact_state(HBM_BASE, 64 << 20, 8 << 20);
    let k = table_free_kernel();
    let staged = stage_offline(&mut state, &k);
    let bank0 = state.alloc_data(Memory::Sram, 16384, PAGE).unwrap();
    let bank1 = state.alloc_data(Memory::Sram, 16384, PAGE).unwrap();
    let src_tpc = state.alloc_data(Memory::Hbm, 16384, PAGE).unwrap();
    let a = state.alloc_data(Memory::Hbm, 4 * 4 * 64 * 2, PAGE).unwrap();
    let c_pool = state.alloc_data(Memory::Hbm, 4 << 20, PAGE).unwrap();
    let routes = state.alloc_compact_routes(4096).unwrap();

    let reuse = [bank0.span(), bank1.span()];
    let binder = DagBinder { state: &state };
    let mut raw = Vec::new();
    let mut readers: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
    let mut c_off = 0u64;
    let mut wd_cursor = 0u64;
    for r in 0..10usize {
        let b = r % 2;
        let bank = reuse[b];
        let cache = if r == 0 {
            Cache::Prefetch
        } else {
            Cache::Resident
        };
        let launch = binder
            .tpc_launch(
                staged,
                &k,
                &[
                    Tensor::dense(src_tpc.span(), &[128, 64]).unwrap(),
                    Tensor::dense(bank, &[128, 64]).unwrap(),
                ],
                &[0x4000],
                IndexSpace {
                    base: [0; 5],
                    grid: [1, 64, 1, 1, 1],
                    box_size: [1, 3, 1, 1, 1],
                    first_tpc: 0,
                },
                cache,
            )
            .unwrap();
        raw.push(Node {
            op: Operation::Tpc(launch),
            after: std::mem::take(&mut readers[b]),
        });
        let c = c_pool.span().subspan(c_off, 4 * 4 * 64 * 2).unwrap();
        c_off += 4096;
        let tr = CompactTrain::with_layout(
            64,
            64,
            4,
            4,
            &[(4, Input::Bf16)],
            a.span(),
            bank,
            2,
            64 * 64 * 2,
            c,
            routes.span().subspan(wd_cursor * 4, 16).unwrap(),
            BLayout::Kn,
            [64, 64, 64],
        )
        .unwrap();
        let id = raw.len();
        raw.push(Node {
            op: Operation::CompactMme(tr),
            after: vec![],
        });
        readers[b].push(id);
        wd_cursor += 4;
    }

    let nodes = binder.with_tiled_reuse(raw, &reuse).unwrap();
    let caps = CAP_ALL | CAP_COMPACT_SRAM_B | CAP_COMPACT_PITCHES;
    let kernels = [(staged.span, &k)];
    for depth in [8, DEPTH] {
        let input = GraphNodes::plain(&nodes).reusing(&reuse);
        let signaling = Signaling::Fused {
            table: None,
            depth,
            policy: Fusion::TiledMixed,
        };
        let (_, pages, live_dag, _) = state
            .plan_dag_with_sharing(&input, &sync_pool(), signaling, false, EarlyEnd::Never)
            .unwrap();
        assert_eq!(pages, live_dag.command_pages());
        let bound = Dag::command_pages_upper_bound(&nodes).unwrap();
        let commands = state.shared.find_command_slot(bound, true).unwrap().1;
        let owner = CompactOwner {
            table: state.compact.as_ref().unwrap().table_pool,
            depth,
            caps,
        };
        let host_dag = Dag::new_tiled_mixed_routed_reusing(
            &nodes,
            &state.data_buffers,
            &reuse,
            commands,
            &kernels,
            &sync_pool(),
            owner,
        );
        same(host_dag, Ok(live_dag), "reusing tiled mixed").unwrap();

        // MixedThroughput (`prepare_mixed_pipeline_reusing`) also plans cleanly.
        let throughput = Signaling::Fused {
            table: None,
            depth,
            policy: Fusion::MixedThroughput,
        };
        let (_, t_pages, t_dag, _) = state
            .plan_dag_with_sharing(&input, &sync_pool(), throughput, false, EarlyEnd::Never)
            .unwrap();
        assert_eq!(t_pages, t_dag.command_pages());
        assert_eq!(t_dag.compact_records(), Some(10));
    }

    // Foreign reuse span is refused by both binder and offline constructor.
    let foreign = Arena::hbm(HBM_BASE + (1 << 30), 16384).unwrap().backing();
    assert!(binder.with_tiled_reuse(nodes.clone(), &[foreign]).is_err());
    let bound = Dag::command_pages_upper_bound(&nodes).unwrap();
    let commands = state.shared.find_command_slot(bound, true).unwrap().1;
    let owner = CompactOwner {
        table: state.compact.as_ref().unwrap().table_pool,
        depth: DEPTH,
        caps,
    };
    assert_eq!(
        Dag::new_tiled_mixed_routed_reusing(
            &nodes,
            &state.data_buffers,
            &[foreign],
            commands,
            &kernels,
            &sync_pool(),
            owner,
        )
        .err(),
        Some(PacketError::Address)
    );
}
