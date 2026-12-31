// SPDX-License-Identifier: MIT OR Apache-2.0
//! Tiles of one FP32 product against one-tile products of the same views.
use super::super::dense_f32::{copy, copy_kernel};
use super::*;
use g2cf_mme_desc::Fp32Gemm;

/// How a product is cut. Every choice completes K in each tile.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Cut {
    /// The constructor's rows and columns. Column tiles have a strided C.
    Plain,
    Block(u32),
    Split,
    Tall,
}

#[derive(Clone, Copy, Debug)]
struct Shape {
    dims: [u32; 3],
    layout: BLayout,
    cut: Cut,
    fp8: bool,
    /// Extra elements in each row of A, B and C.
    gap: u32,
}

const fn shape(dims: [u32; 3], layout: BLayout, cut: Cut) -> Shape {
    Shape {
        dims,
        layout,
        cut,
        fp8: false,
        gap: 0,
    }
}

const A: u64 = BASE + (64 << 20);
const B: u64 = BASE + (128 << 20);
const C: u64 = BASE + (704 << 20);

impl Shape {
    fn pitches(self) -> [u32; 3] {
        let [_, k, n] = self.dims;
        let b = if self.layout == BLayout::Nk { k } else { n };
        [k, b, n].map(|v| v + self.gap)
    }

    /// `rows` × `cols` of the whole product, starting at `first`, with
    /// the output at `c`.
    fn part(self, (c, ldc): (u64, u32), first: [u32; 2], [rows, cols]: [u32; 2]) -> Fp32Gemm {
        let k = self.dims[1];
        let [lda, ldb, _] = self.pitches();
        let bytes = if self.fp8 { 1 } else { 2 };
        let step = if self.layout == BLayout::Nk { ldb } else { 1 };
        let extent =
            |r: u32, pitch: u32, w: u32| u64::from(r - 1) * u64::from(pitch) + u64::from(w);
        let (b_rows, b_width) = if self.layout == BLayout::Nk {
            (cols, k)
        } else {
            (k, cols)
        };
        let a = A + u64::from(first[0]) * u64::from(lda) * bytes;
        let b = B + u64::from(first[1]) * u64::from(step) * bytes;
        let c = Fp32Matrix::new(c, 4 * extent(rows, ldc, cols), ldc);
        let a_bytes = bytes * extent(rows, lda, k);
        let b_bytes = bytes * extent(b_rows, ldb, b_width);
        let g = if self.fp8 {
            Fp32Gemm::fp8_143(
                rows,
                k,
                cols,
                self.layout,
                Fp8Matrix::new(a, a_bytes, lda, 7),
                Fp8Matrix::new(b, b_bytes, ldb, 7),
                c,
            )
        } else {
            Fp32Gemm::new(
                rows,
                k,
                cols,
                self.layout,
                Bf16Matrix::new(a, a_bytes, lda),
                Bf16Matrix::new(b, b_bytes, ldb),
                c,
            )
        }
        .unwrap();
        let cut = match self.cut {
            Cut::Plain => Some(g.without_short_rows()),
            Cut::Block(h) => g.with_row_block(h),
            Cut::Split => g.with_split_rows(),
            Cut::Tall => g.with_tall_rows(),
        };
        // A short last block is an ordinary tile already.
        assert!(cut.is_some() || rows < 96);
        cut.unwrap_or(g)
    }

    fn whole(self, c: u64) -> Fp32Gemm {
        let [m, _, n] = self.dims;
        self.part((c, self.pitches()[2]), [0, 0], [m, n])
    }

    fn c_bytes(self) -> u64 {
        u64::from(self.dims[0]) * u64::from(self.pitches()[2]) * 4
    }

    fn grid(self, c: u64) -> Vec<([u32; 2], [u32; 2])> {
        let [m, _, n] = self.dims;
        let [h, w] = self.whole(c).tile_shape();
        let mut out = vec![];
        for row in (0..m).step_by(h as usize) {
            for col in (0..n).step_by(w as usize) {
                out.push(([row, col], [h.min(m - row), w.min(n - col)]));
            }
        }
        out
    }

    /// The tiles of `whole` as products of their own, in tile order.
    fn tiles(self, c: u64) -> Vec<Fp32Gemm> {
        let whole = self.whole(c);
        let ldc = self.pitches()[2];
        let mut out = vec![];
        for (first, size) in self.grid(c) {
            let at = c + 4 * (u64::from(first[0]) * u64::from(ldc) + u64::from(first[1]));
            let g = self.part((at, ldc), first, size);
            assert_eq!(g.tile_count(), 1);
            for cp in 0..2 {
                assert_eq!(
                    whole.descriptor(out.len() as u32, cp, 0),
                    g.descriptor(0, cp, 0),
                    "{self:?} tile {} engine {cp}",
                    out.len()
                );
            }
            out.push(g);
        }
        assert_eq!(out.len(), whole.tile_count() as usize);
        out
    }

    /// As `tiles`, each with a dense output plane of its own. Column tiles
    /// need this as separate products, since their rows interleave in C.
    fn planes(self, c: u64) -> Vec<Fp32Gemm> {
        let mut at = c;
        self.grid(c)
            .into_iter()
            .map(|(first, size)| {
                let g = self.part((at, size[1]), first, size);
                assert_eq!(g.tile_count(), 1);
                at += u64::from(size[0] * size[1]) * 4;
                g
            })
            .collect()
    }

    fn interleaves(self, c: u64) -> bool {
        self.dims[0] > 1 && self.whole(c).tile_shape()[1] < self.dims[2]
    }
}

fn free(g: Fp32Gemm) -> Node {
    Node {
        op: Operation::Fp32(g),
        after: vec![],
    }
}

fn build(nodes: &[Node], policy: Fusion, depth: u32) -> Result<Dag> {
    let auth = copy_kernel();
    let kernels = [KernelBinding::from_authenticated(code(), &auth)];
    let signaling = Signaling::Fused {
        table: None,
        depth,
        policy,
    };
    let room = span(64 << 20, 1300 << 20);
    Dag::new_with_capabilities(
        nodes,
        &[room],
        commands(),
        &kernels,
        &pool(),
        None,
        signaling,
    )
}

fn pages(d: &Dag) -> usize {
    d.image().1.len() / PAGE
}

const CUTS: [Shape; 14] = {
    use BLayout::{Kn, Nk};
    [
        shape([2048, 512, 4096], Nk, Cut::Block(512)),
        shape([1056, 1024, 512], Nk, Cut::Block(256)),
        shape([480, 128, 256], Nk, Cut::Block(128)),
        shape([2048, 4096, 256], Kn, Cut::Split),
        shape([1040, 256, 128], Kn, Cut::Split),
        // Dense BF16 only.
        shape([1024, 32768, 256], Kn, Cut::Split),
        shape([100, 16384, 128], Kn, Cut::Plain),
        shape([1536, 4096, 512], Kn, Cut::Tall),
        shape([640, 256, 128], Nk, Cut::Tall),
        // Column tiles, including partial last rows and columns.
        shape([128, 2048, 8192], Kn, Cut::Plain),
        shape([100, 128, 9000], Kn, Cut::Plain),
        shape([64, 1024, 65536], Nk, Cut::Plain),
        shape([33, 8192, 5000], Nk, Cut::Plain),
        shape([1, 64, 4097], Kn, Cut::Plain),
    ]
};

fn cuts() -> impl Iterator<Item = Shape> {
    CUTS.into_iter().flat_map(|s| {
        let fp8 = Shape { fp8: true, ..s };
        let gap = Shape { gap: 64, ..s };
        let both = Shape { gap: 64, ..fp8 };
        let long = s.dims[1] > 8192;
        let plain = s.cut == Cut::Plain && !long;
        let whole_lines = s.dims[1].is_multiple_of(128);
        [
            Some(s),
            ((s.cut == Cut::Split && !long) || (plain && whole_lines)).then_some(fp8),
            plain.then_some(gap),
            (plain && whole_lines).then_some(both),
        ]
        .into_iter()
        .flatten()
    })
}

#[test]
fn any_cut_encodes_the_same_commands_as_its_one_tile_products() {
    for s in cuts() {
        let one: Vec<_> = s.tiles(C).into_iter().map(free).collect();
        let whole = [free(s.whole(C))];
        let count = one.len() as u32;
        assert!((2..=64).contains(&count), "{s:?} has {count} tiles");
        for policy in [Fusion::TiledMixed, Fusion::WindowedTiled] {
            let d = build(&whole, policy, 128).unwrap();
            let same = build(&one, policy, 128);
            if s.interleaves(C) {
                assert_eq!(same.err(), Some(PacketError::Address));
            } else {
                assert_eq!(d.image(), same.unwrap().image());
            }
            assert_eq!((d.increments(), d.issued_mme_wds), (1, count));
            assert_eq!(d.stock_mme_wds, count);
            check_registers(&d, &whole, &[]);
            check_marked_and_workers(&d, 2);
        }
        // The ordinary mixed builder keeps the earlier lowering.
        let old = build(&whole, Fusion::MixedPipeline, 128).unwrap();
        assert_eq!((old.increments(), pages(&old)), (count, count as usize));
    }
}

#[test]
fn readers_of_a_whole_strided_output_wait_for_its_last_tile() {
    let auth = copy_kernel();
    for s in cuts().filter(|s| s.gap == 0) {
        let g = s.whole(C);
        let count = g.tile_count();
        let [m, _, n] = s.dims;
        let c = Arena::hbm(C, s.c_bytes()).unwrap().backing();
        let dst = Arena::hbm(C + (256 << 20), s.c_bytes()).unwrap().backing();
        let mut nodes = vec![free(g), copy(&auth, c, dst, [n, m, 1])];
        assert_eq!(
            build(&nodes, Fusion::TiledMixed, 128).err(),
            Some(PacketError::Address)
        );
        nodes[1].after = vec![0];
        let d = build(&nodes, Fusion::TiledMixed, 128).unwrap();
        assert_eq!(
            (d.increments(), d.dispatch_nodes(0)),
            (1, Some(&[0, 1][..]))
        );
        check_registers(&d, &nodes, &[]);
        let Dispatch::Pipeline([_, t]) = d.dispatches[0] else {
            panic!("expected one mixed list")
        };
        let t = read(&d, t.0.context.unwrap(), 22);
        assert_eq!((t[15] >> 16 & 3, t[17]), (2, count << 16));
    }
}

/// Independent, equal products next to each other, each with one reader.
fn graph(s: Shape, products: u64, whole: bool) -> Vec<Node> {
    let auth = copy_kernel();
    let step = s.c_bytes().next_multiple_of(4096);
    assert!(products * step <= 640 << 20);
    let mut nodes = vec![];
    for i in 0..products {
        let c = C + i * step;
        let first = nodes.len();
        if whole {
            nodes.push(free(s.whole(c)));
        } else {
            nodes.extend(s.planes(c).into_iter().map(free));
        }
        // A node takes at most 64 edges.
        let after: Vec<_> = (first.max(nodes.len().saturating_sub(48))..nodes.len()).collect();
        // Control edges let both forms share one reader.
        let [src, dst] = [0, 1].map(|j| Arena::hbm(A + (32 << 20) + (2 * i + j) * 65536, 65536));
        let [src, dst] = [src, dst].map(|v| v.unwrap().backing());
        nodes.push(Node {
            after,
            ..copy(&auth, src, dst, [64, 64, 1])
        });
    }
    nodes
}

/// Dispatches and pages of one dispatch per tile, of the shared lists, and
/// of the same tiles as products of their own.
#[test]
fn pages_and_completions_do_not_depend_on_the_cut() {
    use BLayout::{Kn, Nk};
    for (s, products, tiles, want) in [
        // Row blocks, split rows, then column tiles with a strided C.
        (
            shape([2048, 512, 4096], Nk, Cut::Block(512)),
            8,
            4,
            [(48, 48), (1, 3), (1, 3)],
        ),
        (
            shape([2048, 4096, 256], Kn, Cut::Split),
            16,
            4,
            [(96, 96), (1, 4), (1, 4)],
        ),
        (
            shape([512, 128, 16384], Kn, Cut::Plain),
            2,
            32,
            [(68, 68), (1, 4), (1, 4)],
        ),
        (
            shape([512, 128, 65536], Nk, Cut::Plain),
            2,
            128,
            [(260, 260), (4, 14), (4, 14)],
        ),
        // Sizes that do not divide a list. A product that fits one list is
        // never split over two, which can cost or save a list.
        (
            shape([256, 2048, 10240], Kn, Cut::Plain),
            4,
            40,
            [(168, 168), (4, 12), (5, 13)],
        ),
        (
            shape([64, 2048, 98304], Kn, Cut::Plain),
            4,
            96,
            [(392, 392), (8, 24), (8, 24)],
        ),
    ] {
        assert_eq!(s.whole(C).tile_count(), tiles);
        let whole = graph(s, products, true);
        let one = graph(s, products, false);
        let got = [
            build(&whole, Fusion::MixedPipeline, 0),
            build(&whole, Fusion::TiledMixed, 0),
            build(&one, Fusion::TiledMixed, 0),
        ]
        .map(|d| {
            let d = d.unwrap();
            (d.increments() as usize, pages(&d))
        });
        assert_eq!(got, want, "{s:?}");
    }
}

/// A 1024-column tile per step, `count` in total.
fn columns(count: u32) -> Fp32Gemm {
    let n = count * 1024 - 100;
    // A pitched A keeps the tiles at 1024 columns for a small K.
    let s = shape([64, 64, n], BLayout::Kn, Cut::Plain);
    let g = Shape { gap: 64, ..s }.whole(C);
    assert_eq!(g.tile_count(), count);
    g
}

fn chain(count: u32) -> Vec<Node> {
    let auth = copy_kernel();
    let small = |i: u64| {
        let at = Arena::hbm(A + (32 << 20) + i * 65536, 65536);
        at.unwrap().backing()
    };
    let link = |i: u64, after| Node {
        after,
        ..copy(&auth, small(2 * i), small(2 * i + 1), [64, 64, 1])
    };
    let mut nodes = vec![link(0, vec![]), free(columns(count)), link(1, vec![1])];
    nodes[1].after = vec![0];
    nodes
}

#[test]
fn wide_products_wait_once_and_share_only_their_last_list() {
    for count in [2, 63, 64, 65, 66, 127, 128, 129, 192, 193] {
        let nodes = chain(count);
        for policy in [Fusion::TiledMixed, Fusion::WindowedTiled] {
            let d = build(&nodes, policy, 128).unwrap();
            assert_eq!((d.issued_mme_wds, d.stock_mme_wds), (count, count));
            check_registers(&d, &nodes, &[]);
            let mut work = vec![];
            for (i, entry) in d.dispatch_map().unwrap().iter().enumerate() {
                if let DispatchInfo::Work { tile, .. } = *entry {
                    work.push((tile, d.dispatch_nodes(i).unwrap().to_vec(), i));
                }
            }
            let (last, ids, i) = work.pop().unwrap();
            let full = (count - 1) / 64;
            assert_eq!(last, 64 * full);
            let Dispatch::Pipeline([m, t]) = d.dispatches[i] else {
                panic!("{count} tiles: no shared list")
            };
            // The reader waits for the ordinal of the last tile here.
            let wds = (count - last) as usize;
            let start = t.0.context.unwrap();
            let t = read(&d, start + if full == 0 { 88 } else { 0 }, 22);
            assert_eq!((t[15] >> 16 & 3, t[17]), (2, (wds as u32) << 16));
            let mut waits = read(&d, m.0.context.unwrap(), 9 * wds);
            if full == 0 {
                assert_eq!(ids, [0, 1, 2]);
                assert_eq!((waits[1] >> 24 & 3, waits[2]), (1, 32));
                waits.drain(..9);
                assert_eq!(d.increments(), 1);
            } else {
                assert_eq!(ids, [1, 2]);
                assert_eq!(work.remove(0).1, [0]);
                for (j, (tile, ids, _)) in work.iter().enumerate() {
                    assert_eq!((*tile, &ids[..]), (64 * j as u32, &[1][..]));
                }
                // One signal of the first kernel, none for the tiles.
                assert_eq!(d.counters(), [0, 24]);
                assert_eq!(d.increments(), full + 3);
            }
            for w in waits.chunks_exact(9) {
                assert_eq!(w, mme_context(CMD_COMMIT));
            }
        }
    }
}

#[test]
fn a_product_beyond_the_completion_depth_is_named() {
    let limit = |tiles, completions, total, depth: u32| {
        Some(PacketError::Tiles {
            node: 1,
            tiles,
            completions,
            total,
            limit: depth - 1,
        })
    };
    let enqueue = |d: &Dag, depth| {
        let ccb = Ccb::new(0, 256, 4).unwrap();
        d.enqueue(ccb, 1, CG, [4, 24], depth).map(|_| ())
    };
    // One publication. The earlier lowering needs a dispatch per tile.
    let nodes = chain(128);
    let old = build(&nodes, Fusion::MixedPipeline, 128).unwrap();
    let total = old.increments();
    assert_eq!(enqueue(&old, 128).err(), limit(128, 128, total, 128));
    let new = build(&nodes, Fusion::TiledMixed, 128).unwrap();
    assert_eq!(enqueue(&new, 128), Ok(()));
    assert_eq!(enqueue(&new, 4).err(), limit(128, 2, 4, 4));
    let text = enqueue(&old, 128).unwrap_err().to_string();
    assert!(text.contains("128 tiles of the product at node 1 take 128"));
    // Stock windows never cut between the lists of one product. The last
    // list stands alone when its readers might not fit.
    let nodes = chain(6 * 64);
    for depth in [5, 6, 7, 8, 9, 10, 11] {
        let d = build(&nodes, Fusion::WindowedTiled, depth);
        if depth < 7 {
            assert_eq!(d.err(), limit(384, 6, 6, depth));
            continue;
        }
        let d = d.unwrap();
        check_registers(&d, &nodes, &[]);
        assert_eq!(d.issued_mme_wds, 384);
        let mut end = 0;
        for w in &d.windows {
            assert!((1..depth).contains(&(w.end - end)));
            end = w.end;
        }
        let shared = d.dispatch_nodes(d.increments() as usize - 1) == Some(&[1, 2]);
        assert_eq!(shared, depth >= 10);
    }
    // A program of small lists keeps the general error.
    let nodes: Vec<_> = (0..2).map(|i| product(0, 1, 2 + i, vec![])).collect();
    let nodes = [&nodes[..], &chain(2)[2..3]].concat();
    let nodes: Vec<_> = nodes
        .into_iter()
        .map(|n| Node { after: vec![], ..n })
        .collect();
    let d = Dag::new_with_capabilities(
        &nodes[..2],
        &[data()],
        commands(),
        &[],
        &pool(),
        None,
        Signaling::PerNode,
    )
    .unwrap();
    assert_eq!(enqueue(&d, 2).err(), Some(PacketError::Completion));
}

/// Tiles between routed trains. Each keeps its own zero route word.
#[test]
fn routed_programs_count_every_tile_and_share_the_last_list() {
    for count in [2, 58, 60, 61, 62, 63, 64, 65, 66, 122, 128, 129, 190] {
        let nodes = [
            route_writer(3, 0, vec![]),
            compact_train(3, 0, 10, vec![0]),
            Node {
                op: Operation::Fp32(columns(count)),
                after: vec![1],
            },
            route_writer(3, u64::from(count + 3), vec![2]),
            compact_train(3, u64::from(count + 3), 11, vec![3]),
            product(0, 1, 12, vec![4]),
        ];
        let room = Some(span(64 << 20, 1160 << 20));
        let base = prepare_compact(&nodes, room, Fusion::MixedThroughput, 128);
        if count > 127 {
            assert!(
                matches!(base, Err(PacketError::Tiles { node: 2, tiles, .. }) if tiles == count)
            );
        }
        for depth in [8, 128] {
            let d = prepare_compact(&nodes, room, Fusion::TiledMixed, depth).unwrap();
            assert_eq!(d.issued_mme_wds, count + 7);
            if let Ok(base) = &base {
                assert_same_compact_table(base, &d);
                assert!(d.increments() < base.increments());
            }
            check_registers(&d, &nodes, &[]);
            let mut end = 0;
            for w in &d.windows {
                assert!((1..depth).contains(&(w.end - end)));
                end = w.end;
            }
            if let Some(last) = d.windows.last() {
                assert_eq!((last.stock, last.routed), (count + 1, 6));
                assert_eq!(end, d.increments());
            }
            if (65..=122).contains(&count) && depth == 128 {
                // The tail of the product, both writers and the train.
                let i = d.increments() as usize;
                let joined = (0..i).any(|j| d.dispatch_nodes(j) == Some(&[2, 3, 4, 5]));
                assert!(joined, "{count}");
            }
        }
    }
}
