// SPDX-License-Identifier: MIT OR Apache-2.0
//! The offline page count against the pages of images that the owning
//! allocator builds, and the placement of those images in a used arena.
use super::page_bound::{Graphs, Rng};
use super::*;
use crate::packets::PacketError;
use g2cf_mme_desc::DenseF32Batch;

const STOCK_DEPTH: u32 = 128;
/// Everything the policy admits, and tiled products alone.
const MENUS: [&[usize]; 6] = [
    &[0],
    &[1, 7],
    &[3, 5],
    &[8, 3],
    &[0, 1, 2, 3, 5],
    &[0, 1, 3, 5, 7, 8],
];

impl Graphs {
    fn add_stock(&mut self, kind: usize) {
        let after = self.after();
        match kind {
            // Native FP32 batch.
            7 => {
                let count = [1, 8, 48][self.rng.below(3)];
                let bytes = u64::from(count) * 128 * 128 * 4;
                let (a, c) = (self.hbm(bytes), self.hbm(bytes));
                let view = |address| Fp32Matrix::new(address, bytes, 128);
                let batch = DenseF32Batch::new(
                    count,
                    [128; 3],
                    BLayout::Kn,
                    view(a.address()),
                    view(self.weights.address()),
                    view(c.address()),
                );
                self.push(Operation::DenseF32(batch.unwrap()), after);
            }
            // N×K product, from one list to several lists of 64 tiles.
            8 => {
                let (m, k) = (64, 128);
                let n = [512, 8192, 65536, 131072][self.rng.below(4)];
                let (a, c) = (self.hbm(m * k * 2), self.hbm(m * n * 2));
                let bf = |address, rows: u64, cols: u64| {
                    Bf16Matrix::new(address, rows * cols * 2, cols as u32)
                };
                let g = Gemm::bf16_long_nk(
                    m as u32,
                    k as u32,
                    n as u32,
                    bf(a.address(), m, k),
                    bf(self.weights.address(), n, k),
                    bf(c.address(), m, n),
                );
                self.push(Operation::Gemm(g.unwrap()), after);
            }
            _ => self.add(kind),
        }
    }
}

fn graph(seed: u64, steps: usize, gaps: Option<Rng>) -> Graphs {
    let mut g = Graphs::new(seed);
    g.gaps = gaps;
    let menu = MENUS[seed as usize % MENUS.len()];
    for _ in 0..1 + g.rng.below(steps) {
        let kind = menu[g.rng.below(menu.len())];
        g.add_stock(kind);
    }
    g
}

fn plan(state: &ResidentState, nodes: &[Node], depth: u32) -> Result<(usize, usize, Dag)> {
    state.plan_dag(nodes, &sync_pool(), Signaling::tiled_windows(depth))
}

fn packet_error<T>(r: Result<T>) -> PacketError {
    *r.err().unwrap().downcast_ref::<PacketError>().unwrap()
}

#[test]
fn count_equals_the_pages_that_the_owner_builds() {
    let (mut equal, mut refused, mut pages, mut bound) = (0, 0, 0, 0);
    let (mut windows, mut by_depth) = (0, 0);
    for seed in 0..120 {
        let Graphs { state, nodes, .. } = graph(seed, 24, None);
        let mut sizes = std::collections::BTreeSet::new();
        for depth in [5, 6, 16, STOCK_DEPTH] {
            let count = Dag::tiled_window_pages(&nodes, &[], depth);
            match plan(&state, &nodes, depth) {
                Ok((_, built, dag)) => {
                    assert_eq!(count, Ok(built), "seed {seed} depth {depth}");
                    windows += usize::from(dag.windows.len() > 1);
                    sizes.insert(built);
                    equal += 1;
                    pages += built;
                    bound += Dag::command_pages_upper_bound(&nodes).unwrap();
                }
                // The same refusal, for example a group above the depth.
                other => {
                    assert_eq!(count, Err(packet_error(other)), "seed {seed} depth {depth}");
                    refused += 1;
                }
            }
        }
        by_depth += usize::from(sizes.len() > 1);
    }
    println!(
        "equal {equal}, refused by both {refused}, split into windows {windows}, \
         {by_depth} graphs vary with the depth, {pages} pages of a bound of {bound}"
    );
    assert!(equal > 300 && refused > 20 && windows > 20);
    assert!(4 * pages < bound);
}

// Descriptor lists write only the registers that change, so their length
// can depend on the operand addresses. Measure how much that matters.
#[test]
fn other_data_addresses_move_the_count_by_a_page_at_most() {
    let (mut changed, mut layouts, mut largest) = (0, 0, 0);
    for seed in 0..60 {
        let count = |gaps| {
            let nodes = graph(seed, 48, gaps).nodes;
            Dag::tiled_window_pages(&nodes, &[], STOCK_DEPTH)
        };
        // Long tiled products can exceed a window. Other tests cover that.
        let Ok(base) = count(None) else { continue };
        largest = largest.max(base);
        for layout in 1..5 {
            let other = count(Some(Rng(0x1234_5678_9abc_def1 * layout))).unwrap();
            layouts += 1;
            changed += usize::from(other != base);
            assert!(other.abs_diff(base) <= 1, "seed {seed}: {base} and {other}");
        }
    }
    println!("{changed} of {layouts} layouts changed the count, largest {largest} pages");
    assert!(layouts > 100);
}

#[test]
fn count_follows_declared_reuse_and_dependency_chains() {
    let mut g = Graphs::new(0);
    let [a, slot, x, y] = [0; 4].map(|_| g.hbm(8 * 128 * 128 * 4));
    let w = g.weights.span();
    let batch = |from: Span, to: Span, after| {
        let view = |s: Span| Fp32Matrix::new(s.address(), 8 * 128 * 128 * 4, 128);
        let g = DenseF32Batch::new(8, [128; 3], BLayout::Kn, view(from), view(w), view(to));
        Node {
            op: Operation::DenseF32(g.unwrap()),
            after,
        }
    };
    let nodes = [
        batch(a, slot, vec![]),
        batch(slot, x, vec![0]),
        batch(a, slot, vec![1]),
        batch(slot, y, vec![2]),
    ];
    let reuse = [slot];
    let input = GraphNodes::plain(&nodes).reusing(&reuse);
    let signaling = Signaling::tiled_windows(STOCK_DEPTH);
    let (_, pages, ..) = g
        .state
        .plan_dag_with_sharing(&input, &sync_pool(), signaling, false, EarlyEnd::Never)
        .unwrap();
    assert_eq!(
        Dag::tiled_window_pages(&nodes, &reuse, STOCK_DEPTH),
        Ok(pages)
    );
    // Both refuse the rewrite without its declaration, and a missing edge.
    assert_eq!(
        Dag::tiled_window_pages(&nodes, &[], STOCK_DEPTH),
        Err(PacketError::Address)
    );
    assert_eq!(
        packet_error(plan(&g.state, &nodes, STOCK_DEPTH)),
        PacketError::Address
    );
    let mut racing = nodes.clone();
    racing[2].after.clear();
    assert_eq!(
        Dag::tiled_window_pages(&racing, &reuse, STOCK_DEPTH),
        Err(PacketError::Address)
    );
}

#[test]
fn count_refuses_what_the_policy_cannot_build() {
    let count = |nodes: &[Node], depth| Dag::tiled_window_pages(nodes, &[], depth);
    assert_eq!(count(&[], STOCK_DEPTH), Err(PacketError::Empty));
    // Compute eDMA and Compact trains, alone and beside a product.
    for kind in [4, 6] {
        let mut g = Graphs::new(1);
        for kinds in [&[kind][..], &[0, kind]] {
            g.nodes.clear();
            kinds.iter().for_each(|&k| g.add_stock(k));
            assert_eq!(count(&g.nodes, STOCK_DEPTH), Err(PacketError::Sync));
            assert!(plan(&g.state, &g.nodes, STOCK_DEPTH).is_err());
        }
    }
    let mut g = Graphs::new(1);
    g.add_stock(5);
    for depth in 0..5 {
        assert_eq!(count(&g.nodes, depth), Err(PacketError::Completion));
    }
    assert!(count(&g.nodes, 5).is_ok());
    // A lost data edge, a cycle and an index past the end.
    let first = g.nodes[1].after.clone();
    for (after, error) in [
        (vec![], PacketError::Address),
        (vec![2], PacketError::Job),
        (vec![9], PacketError::Job),
    ] {
        g.nodes[1].after = after;
        assert_eq!(count(&g.nodes, STOCK_DEPTH), Err(error));
    }
    g.nodes[1].after = first;
    let many = vec![g.nodes[0].clone(); 4097];
    assert_eq!(count(&many, STOCK_DEPTH), Err(PacketError::Length));

    // Only an owning session can bind a kernel that needs H6.
    let mut state = make_state(4 << 20, 1 << 20);
    let k = lookup_kernel();
    let staged = stage_offline(&mut state, &k);
    state
        .set_verified_h6(fake_verified_h6(state.h6_reserved))
        .unwrap();
    let views = [0; 2].map(|_| {
        let b = state.alloc_data(Memory::Hbm, 6144, CACHE_LINE).unwrap();
        Tensor::dense(b.span(), &[64, 24]).unwrap()
    });
    let space = IndexSpace {
        base: [0; 5],
        grid: [1, 24, 1, 1, 1],
        box_size: [1; 5],
        first_tpc: 0,
    };
    let launch = state.bind_tpc_launch(staged, &k, &views, &[], space, Cache::Prefetch);
    let nodes = [Node {
        op: Operation::Tpc(launch.unwrap()),
        after: vec![],
    }];
    assert!(plan(&state, &nodes, STOCK_DEPTH).is_ok());
    assert_eq!(count(&nodes, STOCK_DEPTH), Err(PacketError::Sync));
}

/// `n` independent products of one tile each. Large bounds, small images.
fn products(state: &mut ResidentState, n: usize) -> Vec<Node> {
    let [a, b] = [0; 2].map(|_| state.alloc_data(Memory::Hbm, 8192, PAGE).unwrap());
    let matrix = |b: ResidentBuffer| Bf16Matrix::new(b.address(), 8192, 64);
    (0..n)
        .map(|_| {
            let c = state.alloc_data(Memory::Hbm, 8192, PAGE).unwrap();
            let g = Gemm::bf16(64, 64, 64, matrix(a), matrix(b), matrix(c));
            Node {
                op: Operation::Gemm(g.unwrap()),
                after: vec![],
            }
        })
        .collect()
}

fn count(nodes: &[Node]) -> usize {
    Dag::tiled_window_pages(nodes, &[], STOCK_DEPTH).unwrap()
}

fn prepare(state: &mut ResidentState, nodes: &[Node]) -> Result<PreparedDag> {
    let (first, pages, graph) = plan(state, nodes, STOCK_DEPTH)?;
    state.commit_prepared(first, pages, graph)
}

#[test]
fn the_counts_add_up_to_exactly_the_arena_that_a_fresh_load_needs() {
    let mut state = make_state(16 << 20, 1 << 20);
    let all = products(&mut state, 200);
    let sets = [&all[..], &all[..3], &all[..130], &all[..64], &all[..1]];
    let need: usize = sets.iter().map(|n| count(n)).sum();
    let bound: usize = sets
        .iter()
        .map(|n| Dag::command_pages_upper_bound(n).unwrap())
        .sum();
    let total = state.shared.total_command_pages();
    assert!(need < total && total < bound);
    for (free, fits) in [(need, true), (need - 1, false)] {
        state
            .shared
            .commit_command_slot(0, total - free, u64::MAX)
            .unwrap();
        let mut live = vec![];
        for (i, nodes) in sets.iter().enumerate() {
            let before = state.shared.page_owner.clone();
            match prepare(&mut state, nodes) {
                Ok(p) => live.push(p),
                Err(e) => {
                    assert!(!fits && i == sets.len() - 1, "program {i}");
                    assert_eq!(packet_error::<()>(Err(e)), PacketError::CommandSpace);
                    assert_eq!(state.shared.page_owner, before);
                    state.check_healthy().unwrap();
                }
            }
        }
        assert_eq!(live.len(), sets.len() - usize::from(!fits));
        for p in live {
            state.release_prepared(p).unwrap();
        }
        state
            .shared
            .release_command_slot(0, total - free, u64::MAX)
            .unwrap();
        assert_eq!(state.shared.free_command_pages(), total);
    }
}

// A small program whose bound exceeds a hole used to skip it and cut into
// the longest run. A large program was then refused despite enough pages.
#[test]
fn small_programs_fill_small_holes_and_leave_the_long_run_whole() {
    let mut state = make_state(16 << 20, 1 << 20);
    let all = products(&mut state, 256);
    let small = &all[..40];
    let (few, many) = (count(small), count(&all));
    assert!(few < many && Dag::command_pages_upper_bound(small).unwrap() > many);
    let hole = prepare(&mut state, small).unwrap();
    let wall = prepare(&mut state, &all[..1]).unwrap();
    // Leave exactly the large program's pages above both.
    let total = state.shared.total_command_pages();
    let used = hole.pages + wall.pages;
    let (at, fill) = (used + many, total - used - many);
    state
        .shared
        .commit_command_slot(at, fill, u64::MAX)
        .unwrap();
    state.release_prepared(hole).unwrap();

    let p = prepare(&mut state, small).unwrap();
    assert_eq!((p.first_page, p.pages), (0, few));
    let image = p.graph.image();
    assert_eq!(image.0.address(), state.shared.backing.address());
    // The moved image is the one that a direct encoding at this slot gives.
    let direct = Dag::compile(
        &GraphNodes::plain(small),
        &state.data_buffers,
        image.0,
        &[],
        &sync_pool(),
        None,
        Signaling::tiled_windows(STOCK_DEPTH),
    )
    .unwrap();
    assert_eq!(direct.image(), image);
    let large = prepare(&mut state, &all).unwrap();
    assert_eq!((large.first_page, large.pages), (used, many));
    assert_eq!(state.shared.free_command_pages(), 0);
    for p in [&p, &wall, &large] {
        state.validate_prepared(p).unwrap();
    }
    for p in [p, wall, large] {
        state.release_prepared(p).unwrap();
    }
    assert_eq!(state.shared.free_command_pages(), at);
}

// Random loads and releases. A program is refused exactly when no free run
// holds its count, and otherwise takes the first run that does.
#[test]
fn a_used_arena_admits_a_program_exactly_when_a_run_holds_its_count() {
    let mut state = make_state(16 << 20, MIN_SHARED_BYTES);
    let all = products(&mut state, 256);
    let sizes: Vec<_> = [1, 20, 65, 129, 193, 256]
        .map(|n| (n, count(&all[..n])))
        .to_vec();
    let total = state.shared.total_command_pages();
    let mut rng = Rng(0x5eed_1234_5678_9abc);
    let mut live: Vec<PreparedDag> = vec![];
    let (mut loaded, mut full, mut split) = (0, 0, 0);
    for _ in 0..600 {
        if !live.is_empty() && rng.below(5) < 2 {
            let p = live.swap_remove(rng.below(live.len()));
            state.release_prepared(p).unwrap();
            continue;
        }
        let (n, pages) = sizes[rng.below(sizes.len())];
        let before = state.shared.page_owner.clone();
        let expected = before
            .windows(pages)
            .position(|run| run.iter().all(|&owner| owner == 0));
        match prepare(&mut state, &all[..n]) {
            Ok(p) => {
                assert_eq!((Some(p.first_page), p.pages), (expected, pages));
                live.push(p);
                loaded += 1;
            }
            Err(e) => {
                assert_eq!(expected, None);
                assert_eq!(packet_error::<()>(Err(e)), PacketError::CommandSpace);
                assert_eq!(state.shared.page_owner, before);
                full += 1;
                split += usize::from(state.shared.free_command_pages() >= pages);
            }
        }
        let kept: usize = live.iter().map(|p| p.pages).sum();
        assert_eq!(state.shared.free_command_pages(), total - kept);
        live.iter()
            .for_each(|p| assert!(state.validate_prepared(p).is_ok()));
    }
    println!("loaded {loaded}, refused {full}, of these {split} only for lack of a run");
    assert!(loaded > 100 && full > 20 && split > 0);
    for p in live {
        state.release_prepared(p).unwrap();
    }
    assert_eq!(state.shared.free_command_pages(), total);
}
