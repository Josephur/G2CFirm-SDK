// SPDX-License-Identifier: MIT OR Apache-2.0
//! The public page bound against the pages that preparation really keeps.
use super::*;
use crate::packets::dag::EdmaTransfer;
use g2cf_mme_desc::PairedReduction;

const FUSIONS: [Fusion; 26] = [
    Fusion::Chains,
    Fusion::Trains,
    Fusion::Independent,
    Fusion::EdmaPipeline,
    Fusion::EdmaRetire,
    Fusion::Planned,
    Fusion::PlannedFastSync,
    Fusion::WidePairs,
    Fusion::RoutedSync,
    Fusion::LongRuns,
    Fusion::Pipelined,
    Fusion::PipelinedShort,
    Fusion::ReductionPipeline,
    Fusion::LongPipeline,
    Fusion::RoutedPipeline,
    Fusion::MixedPipeline,
    Fusion::BalancedMixed,
    Fusion::MixedThroughput,
    Fusion::TiledMixed,
    Fusion::WindowedTiled,
    Fusion::ReusedContexts,
    Fusion::ShortPrograms,
    Fusion::FastSync,
    // Repeat the policies with the most packing, at the smallest CG depth.
    Fusion::MixedPipeline,
    Fusion::TiledMixed,
    Fusion::ReusedContexts,
];

fn policies() -> Vec<Signaling> {
    let windowed = |pair_relays| {
        Signaling::Windowed(WindowPolicy {
            depth: 128,
            pair_relays,
        })
    };
    let mut all = vec![
        Signaling::PerNode,
        Signaling::Grouped,
        Signaling::Chains,
        windowed(false),
        windowed(true),
    ];
    all.extend(
        FUSIONS
            .iter()
            .enumerate()
            .map(|(i, &policy)| Signaling::Fused {
                table: None,
                depth: if i < 23 { 128 } else { 5 },
                policy,
            }),
    );
    all
}

pub(super) struct Rng(pub(super) u64);

impl Rng {
    pub(super) fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as usize % n
    }
}

pub(super) struct Graphs {
    pub(super) state: ResidentState,
    pub(super) rng: Rng,
    kernel: StagedKernel,
    pub(super) weights: ResidentBuffer,
    // Trains in one graph need consecutive route words.
    routes: ResidentBuffer,
    pub(super) routed: u64,
    ordered: bool,
    /// Draws unused space ahead of each buffer, to vary addresses alone.
    pub(super) gaps: Option<Rng>,
    pub(super) nodes: Vec<Node>,
}

impl Graphs {
    pub(super) fn new(seed: u64) -> Self {
        let mut state = make_compact_state(HBM_BASE, 512 << 20, 8 << 20);
        let kernel = stage_offline(&mut state, &table_free_kernel());
        // Large enough for every B below. All products only read it.
        let weights = state.alloc_data(Memory::Hbm, 32 << 20, PAGE).unwrap();
        let routes = state.alloc_compact_routes(4096).unwrap();
        Self {
            state,
            rng: Rng(0x9e37_79b9_7f4a_7c15 ^ (seed + 1)),
            kernel,
            weights,
            routes,
            routed: 0,
            // Some policies only take independent work.
            ordered: seed.is_multiple_of(2),
            gaps: None,
            nodes: Vec::new(),
        }
    }

    pub(super) fn hbm(&mut self, bytes: u64) -> Span {
        if let Some(rng) = &mut self.gaps {
            let bytes = (1 + rng.below(8192) as u64) * CACHE_LINE;
            self.state
                .alloc_data(Memory::Hbm, bytes, CACHE_LINE)
                .unwrap();
        }
        self.state
            .alloc_data(Memory::Hbm, bytes, PAGE)
            .unwrap()
            .span()
    }

    // Any subset of earlier nodes is a valid set of extra control edges.
    pub(super) fn after(&mut self) -> Vec<usize> {
        let keep = if self.ordered {
            [0, 1, 4][self.rng.below(3)]
        } else {
            0
        };
        (0..self.nodes.len())
            .filter(|_| self.rng.below(4) < keep)
            .collect()
    }

    pub(super) fn push(&mut self, op: Operation, after: Vec<usize>) -> usize {
        self.nodes.push(Node { op, after });
        self.nodes.len() - 1
    }

    fn gemm(&self, dims: [u32; 3], a: Span, c: Span) -> Operation {
        let [m, k, n] = dims;
        Operation::Gemm(
            Gemm::contiguous(
                m,
                k,
                n,
                Input::Bf16,
                a.address(),
                self.weights.address(),
                c.address(),
            )
            .unwrap(),
        )
    }

    fn tpc(&self, src: Span, dst: Span) -> Operation {
        let space = IndexSpace {
            base: [0; 5],
            grid: [1, 32, 1, 1, 1],
            box_size: [1, 2, 1, 1, 1],
            first_tpc: 0,
        };
        let tensors = [src, dst].map(|s| Tensor::dense(s, &[128, 32]).unwrap());
        Operation::Tpc(
            self.state
                .bind_tpc_launch(
                    self.kernel,
                    &table_free_kernel(),
                    &tensors,
                    &[0x4000],
                    space,
                    Cache::Prefetch,
                )
                .unwrap(),
        )
    }

    pub(super) fn add(&mut self, kind: usize) {
        let after = self.after();
        match kind {
            // One tile up to dozens, with short edges in M and N.
            0 => {
                let m = [1, 4, 64, 100, 300][self.rng.below(5)];
                let k = [64, 1024, 2048][self.rng.below(3)];
                let n = [64, 512, 2048, 5000][self.rng.below(4)];
                let a = self.hbm(u64::from(m * k) * 2);
                let c = self.hbm(u64::from(m * n) * 2);
                let op = self.gemm([m, k, n], a, c);
                self.push(op, after);
            }
            1 => {
                let n = [64, 1024, 4096][self.rng.below(3)];
                let (a, c) = (self.hbm(24 * 64 * 2), self.hbm(24 * u64::from(n) * 4));
                let g = Fp32Gemm::new(
                    24,
                    64,
                    n,
                    BLayout::Kn,
                    Bf16Matrix::new(a.address(), a.bytes(), 64),
                    Bf16Matrix::new(self.weights.address(), 128 * u64::from(n), n),
                    Fp32Matrix::new(c.address(), c.bytes(), n),
                )
                .unwrap();
                self.push(Operation::Fp32(g), after);
            }
            2 => {
                let (a, c) = (self.hbm(4 * 4096 * 2), self.hbm(4 * 2048 * 2));
                let g = Gemm::contiguous(
                    4,
                    4096,
                    2048,
                    Input::Bf16,
                    a.address(),
                    self.weights.address(),
                    c.address(),
                )
                .unwrap();
                let op = Operation::Reduction(PairedReduction::bf16(g).unwrap());
                self.push(op, after);
            }
            3 => {
                let (a, c) = (self.hbm(8192), self.hbm(8192));
                let op = self.tpc(a, c);
                self.push(op, after);
            }
            4 => {
                let bytes = [4096, 256 << 10, 3 << 20][self.rng.below(3)];
                let (a, c) = (self.hbm(bytes), self.hbm(bytes));
                let t = EdmaTransfer::linear(a, c, bytes as u32, Element::Bf16).unwrap();
                self.push(Operation::Edma(t), after);
            }
            // A complete product, kernel, product chain with private edges.
            5 => {
                let [a, x, y, c] = [0; 4].map(|_| self.hbm(8192));
                let op = self.gemm([64; 3], a, x);
                let first = self.push(op, after);
                let op = self.tpc(x, y);
                let mid = self.push(op, vec![first]);
                let op = self.gemm([64; 3], y, c);
                self.push(op, vec![mid]);
            }
            _ => {
                let slots = 1 + self.rng.below(64) as u32;
                let len = u64::from(slots) * 128;
                let (a, c) = (self.hbm(len), self.hbm(len));
                let words = u64::from(slots) * 4;
                let routes = self.routes.subspan(self.routed, words).unwrap();
                self.routed += words;
                let t = CompactTrain::packed(
                    64,
                    64,
                    1,
                    slots,
                    &[(slots, Input::Bf16)],
                    a,
                    self.weights.subspan(0, 8192).unwrap(),
                    1,
                    c,
                    routes,
                )
                .unwrap();
                self.push(Operation::CompactMme(t), after);
            }
        }
    }
}

#[test]
fn page_bound_covers_every_policy_and_exactly_that_many_free_pages_suffice() {
    let policies = policies();
    let mut prepared = vec![0usize; policies.len()];
    let mut tight = 0;
    // Homogeneous graphs reach the policies that refuse mixed ones.
    let menus: [&[usize]; 9] = [
        &[0],
        &[2],
        &[3],
        &[4],
        &[5],
        &[6],
        &[0, 1, 3, 5],
        &[0, 1, 2, 3, 4, 5],
        &[0, 3, 5, 6],
    ];
    for seed in 0..180u64 {
        let mut g = Graphs::new(seed);
        let menu = menus[seed as usize % menus.len()];
        for _ in 0..1 + g.rng.below(9) {
            let kind = menu[g.rng.below(menu.len())];
            g.add(kind);
        }
        let Graphs {
            mut state, nodes, ..
        } = g;
        let bound = Dag::command_pages_upper_bound(&nodes).unwrap();
        // Leave exactly the bound free, at the top of the command region.
        let total = state.shared.total_command_pages();
        state
            .shared
            .commit_command_slot(0, total - bound, u64::MAX)
            .unwrap();
        assert_eq!(state.shared.free_command_pages(), bound);
        for (i, &signaling) in policies.iter().enumerate() {
            // Not every policy admits every graph. Lack of pages is never
            // the reason, so the same graph fails with ample storage too.
            let (first, pages, graph) = match state.plan_dag(&nodes, &sync_pool(), signaling) {
                Ok(plan) => plan,
                Err(why) => {
                    state
                        .shared
                        .release_command_slot(0, total - bound, u64::MAX)
                        .unwrap();
                    assert!(
                        state.plan_dag(&nodes, &sync_pool(), signaling).is_err(),
                        "seed {seed} policy {i} needs more than {bound} pages: {why}"
                    );
                    state
                        .shared
                        .commit_command_slot(0, total - bound, u64::MAX)
                        .unwrap();
                    continue;
                }
            };
            assert!((1..=bound).contains(&pages), "seed {seed} policy {i}");
            assert!(graph.image().1.len() <= bound * PAGE as usize);
            tight += usize::from(pages == bound);
            let p = state.commit_prepared(first, pages, graph).unwrap();
            assert_eq!(state.shared.free_command_pages(), bound - pages);
            state.release_prepared(p).unwrap();
            prepared[i] += 1;
        }
    }
    println!("prepared per policy {prepared:?}, at the bound {tight}");
    assert!(prepared.iter().all(|&n| n >= 6), "{prepared:?}");
    assert!(tight > 0);
}

#[test]
fn page_bound_refuses_unusable_lists() {
    assert!(matches!(
        Dag::command_pages_upper_bound(&[]),
        Err(packets::PacketError::Empty)
    ));
    let mut g = Graphs::new(7);
    for kind in [2, 4, 6] {
        g.nodes.clear();
        g.add(kind);
        assert!(Dag::command_pages_upper_bound(&g.nodes).is_ok());
        // More gates than any engine can hold. Only the length matters.
        g.nodes[0].after = vec![0; 1 << 16];
        assert!(
            Dag::command_pages_upper_bound(&g.nodes).is_err(),
            "kind {kind}"
        );
    }
}

#[test]
fn one_constant_covers_a_kernel_that_needs_h6() {
    let mut state = make_state(4 << 20, 1 << 20);
    let k = lookup_kernel();
    let staged = stage_offline(&mut state, &k);
    let proof = fake_verified_h6(state.h6_reserved);
    state.set_verified_h6(proof).unwrap();
    let mut views = Vec::new();
    for _ in 0..3 {
        let b = state.alloc_data(Memory::Hbm, 6144, CACHE_LINE).unwrap();
        views.push(Tensor::dense(b.span(), &[64, 24]).unwrap());
    }
    let space = IndexSpace {
        base: [0; 5],
        grid: [1, 24, 1, 1, 1],
        box_size: [1; 5],
        first_tpc: 0,
    };
    let nodes: Vec<_> = (0..2)
        .map(|i| Node {
            op: Operation::Tpc(
                state
                    .bind_tpc_launch(staged, &k, &views[i..i + 2], &[], space, Cache::Prefetch)
                    .unwrap(),
            ),
            after: (0..i).collect(),
        })
        .collect();
    let bound = Dag::command_pages_upper_bound(&nodes).unwrap();
    assert!(bound <= nodes.len() * Dag::TPC_NODE_PAGES);
    assert_eq!(
        Dag::command_pages_upper_bound(&nodes[1..]).unwrap(),
        Dag::TPC_NODE_PAGES
    );
    let p = prepare_offline(&mut state, &nodes).unwrap();
    assert!(p.needs_h6() && p.pages <= bound);
}

#[test]
fn compact_arena_reaches_every_page_up_to_the_pool_limit() {
    let limit = MAX_COMPACT_SHARED_BYTES;
    let wide = MAX_COMPACT_WIDE_SHARED_BYTES;
    assert_eq!(limit + COMPACT_SETUP_PAGES * PAGE, 128 << 20);
    assert_eq!(wide + COMPACT_SETUP_PAGES * PAGE, 224 << 20);
    let sizes = [
        64 << 20,
        (64 << 20) + PAGE,
        80 << 20,
        96 << 20,
        limit,
        limit + PAGE,
        160 << 20,
        wide,
    ];
    for bytes in sizes {
        let mut state = make_compact_state(HBM_BASE, 16 << 20, bytes);
        let k = table_free_kernel();
        let window = stage_offline(&mut state, &k).span;
        let base = SHARED_BASE + COMPACT_SETUP_PAGES * PAGE;
        assert!(window.address() + window.bytes() <= base + bytes);
        let nodes = capacity::table_nodes(&mut state, 65);
        let total = state.shared.total_command_pages();
        let free = state.shared.free_command_pages();
        assert_eq!(free, total);
        let bound = Dag::command_pages_upper_bound(&nodes).unwrap();
        // First page, across both old limits when they are inside, and the top.
        let old = ((64_u64 << 20) / PAGE) as usize - 2;
        let default_pool = (limit / PAGE) as usize - 2;
        for start in [0, old, default_pool, total - bound] {
            if start + bound > total {
                continue;
            }
            if start > 0 {
                state
                    .shared
                    .commit_command_slot(0, start, u64::MAX)
                    .unwrap();
            }
            let p = prepare_offline(&mut state, &nodes).unwrap();
            assert_eq!(p.first_page, start);
            assert_eq!(p.command_span().address(), base + start as u64 * PAGE);
            assert!(p.command_span().address() + p.command_span().bytes() <= window.address());
            state.validate_prepared(&p).unwrap();
            state.release_prepared(p).unwrap();
            if start > 0 {
                state
                    .shared
                    .release_command_slot(0, start, u64::MAX)
                    .unwrap();
            }
            assert_eq!(state.shared.free_command_pages(), free);
        }
    }
}
