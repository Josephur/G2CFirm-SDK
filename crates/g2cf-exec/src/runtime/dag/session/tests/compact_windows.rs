// SPDX-License-Identifier: MIT OR Apache-2.0
//! Stock tiled windows on an owner that also holds Compact MME programs.
use super::page_bound::Graphs;
use super::*;
use g2cf_mme_desc::{DenseF32Batch, Fp8Matrix};

const DEPTH: u32 = 128;

fn node(op: Operation, after: Vec<usize>) -> Node {
    Node { op, after }
}

/// One product of each kind that only this policy admits, two rewrites of
/// `slot`, an update in place and more one-tile products than one window
/// holds. `g` supplies the owner and disjoint storage.
fn windowed(g: &mut Graphs, slot: Span) -> Vec<Node> {
    let bf = |s: Span, columns| Bf16Matrix::new(s.address(), s.bytes(), columns);
    let f32s = |s: Span, columns| Fp32Matrix::new(s.address(), s.bytes(), columns);
    let mut nodes = vec![];

    let bytes = 8 * 64 * 64 * 4;
    let [a, b, x, y] = [0; 4].map(|_| g.hbm(bytes));
    let batch = |from, to| {
        let [from, by, to] = [from, b, to].map(|s| f32s(s, 64));
        DenseF32Batch::new(8, [64; 3], BLayout::Kn, from, by, to).unwrap()
    };
    let update = batch(a, y).add_to_output().unwrap();
    nodes.push(node(Operation::DenseF32(batch(a, slot)), vec![]));
    nodes.push(node(Operation::DenseF32(batch(slot, x)), vec![0]));
    nodes.push(node(Operation::DenseF32(batch(x, slot)), vec![1]));
    nodes.push(node(Operation::DenseF32(batch(slot, y)), vec![2]));
    nodes.push(node(Operation::DenseF32(update), vec![3]));

    // Hardware loops over rows, on both engines and on split rows.
    let (m, k, n) = (4096, 256, 512);
    let [a, b] = [m * k * 2, n * k * 2].map(|v| g.hbm(v));
    let c = g.hbm(m * n * 4);
    let [m, k, n] = [m, k, n].map(|v| v as u32);
    let row = Fp32Gemm::new(m, k, n, BLayout::Nk, bf(a, k), bf(b, k), f32s(c, n));
    let row = row.unwrap().with_row_loop().unwrap();
    assert!(row.requires_stock_tiling() && row.tile_count() == 1);
    nodes.push(node(Operation::Fp32(row), vec![]));

    let (m, k, n) = (1024, 4096, 256);
    let [a, b] = [m * k, n * k].map(|v| g.hbm(v));
    let c = g.hbm(m * n * 4);
    let fp8 = |s: Span, columns| Fp8Matrix::new(s.address(), s.bytes(), columns, 7);
    let [m, k, n] = [m, k, n].map(|v| v as u32);
    let split = Fp32Gemm::fp8_143(m, k, n, BLayout::Kn, fp8(a, k), fp8(b, n), f32s(c, n));
    let split = split.unwrap().with_split_loop(true).unwrap();
    assert!(split.requires_stock_tiling() && split.tile_count() == 1);
    nodes.push(node(Operation::Fp32(split), vec![]));

    // Dense BF16 panel in one column walk, and repeated long columns.
    let (m, k, n) = (512, 128, 9216);
    let [a, b, c] = [m * k, n * k, m * n].map(|v| g.hbm(2 * v));
    let [m, k, n] = [m, k, n].map(|v| v as u32);
    let panel = Gemm::bf16_panel_nk(m, k, n, bf(a, k), bf(b, k), bf(c, n)).unwrap();
    let panel = panel.with_panel_walk(512, n, false).unwrap();
    assert!(panel.requires_stock_tiling());
    nodes.push(node(Operation::Gemm(panel), vec![]));
    let (m, k, n) = (16, 128, 32768);
    let [a, b, c] = [m * k, n * k, m * n].map(|v| g.hbm(2 * v));
    let [m, k, n] = [m, k, n].map(|v| v as u32);
    let long = Gemm::bf16_long_nk(m, k, n, bf(a, k), bf(b, k), bf(c, n)).unwrap();
    let long = long.with_repeated_nk(8192).unwrap();
    nodes.push(node(Operation::Gemm(long), vec![]));

    // Two tiles each. Above 64 rows this layout keeps a dispatch per tile.
    for _ in 0..80 {
        let (a, c) = (g.hbm(2 * 128 * 128), g.hbm(2 * 128 * 128));
        let [a, b, c] = [a.address(), g.weights.address(), c.address()];
        let two = Gemm::contiguous(128, 128, 128, Input::Bf16, a, b, c).unwrap();
        assert_eq!(two.tile_count(), 2);
        nodes.push(node(Operation::Gemm(two), vec![]));
    }
    // A product, a kernel and a product that depend on each other.
    let first = nodes.len();
    g.nodes.clear();
    g.add(5);
    nodes.extend(g.nodes.drain(..).map(|mut n| {
        n.after.iter_mut().for_each(|i| *i += first);
        n
    }));
    nodes
}

fn train(g: &mut Graphs) -> Vec<Node> {
    g.nodes.clear();
    g.add(6);
    let mut nodes = std::mem::take(&mut g.nodes);
    // Trains must not wait for a node of another graph.
    nodes[0].after.clear();
    nodes
}

fn prepare(g: &mut Graphs, nodes: &[Node], reuse: &[Span], s: Signaling) -> Result<PreparedDag> {
    let input = GraphNodes::plain(nodes).reusing(reuse);
    let (first, pages, graph, shared) =
        g.state
            .plan_dag_with_sharing(&input, &sync_pool(), s, true, EarlyEnd::Never)?;
    g.state
        .commit_prepared_with_table(first, pages, graph, shared)
}

#[test]
fn a_compact_owner_prepares_every_windowed_product_beside_its_trains() {
    let mut g = Graphs::new(1);
    let slot = g.state.alloc_compact_routes(8 * 64 * 64 * 4).unwrap();
    let nodes = windowed(&mut g, slot.span());
    let reuse = [slot.span()];
    let routed = train(&mut g);
    let compact = prepare(&mut g, &routed, &[], Signaling::Grouped).unwrap();
    let tables = g.state.compact.as_ref().unwrap().free_table_runs();

    let signaling = Signaling::tiled_windows(DEPTH);
    let p = prepare(&mut g, &nodes, &reuse, signaling).unwrap();
    // A stock program: no run table, and every descriptor is expected as
    // passthrough at each of the window boundaries.
    assert!(!p.uses_compact_mme() && p.compact_table_id.is_none());
    assert_eq!(g.state.compact.as_ref().unwrap().free_table_runs(), tables);
    let windows = &p.graph.windows;
    assert!(windows.len() > 1 && windows.iter().all(|w| w.routed == 0));
    assert!(windows.windows(2).all(|w| w[0].stock < w[1].stock));
    assert_eq!(windows.last().unwrap().stock, p.graph.stock_mme_wds());
    assert_eq!(
        Dag::tiled_window_pages(&nodes, &reuse, DEPTH),
        Ok(p.command_pages())
    );
    g.state
        .validate_sequence(&[&compact, &p, &compact])
        .unwrap();

    // The commands of a stock owner, byte for byte.
    let stock = Dag::compile(
        &GraphNodes::plain(&nodes).reusing(&reuse),
        &g.state.data_buffers,
        p.graph.image().0,
        &[g.state.staged_kernels[0].binding()],
        &sync_pool(),
        None,
        signaling,
    )
    .unwrap();
    assert_eq!(stock.image(), p.graph.image());
    assert_eq!(stock.windows, p.graph.windows);
}

// Route storage and the run tables share one window. The owner remembers
// all writes there, and ordered rewrites of scratch repeat some of them.
#[test]
fn rewritten_scratch_in_the_route_window_is_recorded_once() {
    let mut g = Graphs::new(1);
    let slot = g.state.alloc_compact_routes(8 * 64 * 64 * 4).unwrap();
    let nodes = windowed(&mut g, slot.span());
    let reuse = [slot.span()];
    let input = GraphNodes::plain(&nodes).reusing(&reuse);
    let writes: Vec<_> = packets::dag::graph_accesses(&input, &g.state.data_buffers)
        .unwrap()
        .into_iter()
        .filter_map(|(s, write)| write.then_some(s))
        .collect();
    let repeated = writes.iter().filter(|s| s.overlaps(slot.span())).count();
    assert_eq!(repeated, 2);
    let once = disjoint_route_writes(writes.clone()).unwrap();
    assert!(Span::disjoint(&once) && once.len() == writes.len() - 2);
    // Still a conflict with a zero word that a train reserves in there.
    let word = slot.subspan(4096, 4).unwrap();
    assert!(overlaps_reserved(&once, &[word]));
}

#[test]
fn a_graph_with_a_train_is_refused_and_leaves_the_owner_unchanged() {
    let mut g = Graphs::new(1);
    let routed = train(&mut g);
    let slot = g.hbm(8 * 64 * 64 * 4);
    let mut mixed = windowed(&mut g, slot);
    mixed.truncate(1);
    mixed.push(routed[0].clone());
    let signaling = Signaling::tiled_windows(DEPTH);
    let stock = make_state(16 << 20, 1 << 20);
    for nodes in [&routed, &mixed] {
        let pages = g.state.shared.page_owner.clone();
        let why = prepare(&mut g, nodes, &[], signaling).err().unwrap();
        assert!(why.to_string().contains("exclude Compact MME"), "{why}");
        assert_eq!(g.state.shared.page_owner, pages);
        let compact = g.state.compact.as_ref().unwrap();
        assert!(compact.table_slots.is_empty());
        g.state.check_healthy().unwrap();
        // The same words on an owner without the firmware.
        let why = stock
            .plan_dag(nodes, &sync_pool(), signaling)
            .err()
            .unwrap();
        assert!(why.to_string().contains("exclude Compact MME"), "{why}");
        stock.check_healthy().unwrap();
    }
    // The train itself is fine under a policy that takes it.
    prepare(&mut g, &routed, &[], Signaling::Grouped).unwrap();
    // The row loops stay limited to this policy on a Compact owner.
    let nodes = windowed(&mut g, slot);
    let row = [nodes[5].clone()];
    assert!(prepare(&mut g, &row, &[], Signaling::Grouped).is_err());
    prepare(&mut g, &row, &[], signaling).unwrap();
}
