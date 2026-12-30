// SPDX-License-Identifier: MIT OR Apache-2.0
//! Products over rows of B that hold several heads: strided B, the two
//! halves on the diagonal and who may read their output.
use super::mixed_pipeline::check_registers;
use super::*;
use crate::tpc::{KernelSpec, Operand};
use g2cf_mme_desc::{Fp8Matrix, Fp32Gemm};

const A_AT: u64 = BASE + (64 << 20);
pub(super) const B_AT: u64 = BASE + (128 << 20);
pub(super) const C_AT: u64 = BASE + (256 << 20);

pub(super) fn buffers() -> [Span; 2] {
    [data(), span(64 << 20, 1160 << 20)]
}

pub(super) fn product(
    [m, k, n]: [u32; 3],
    layout: BLayout,
    fp8: bool,
    fp32: bool,
    ldb: u32,
) -> Operation {
    let rows = if layout == BLayout::Nk { n } else { k };
    let size = |rows: u32, step: u32, bytes: u32| u64::from(rows) * u64::from(step * bytes);
    let c = Fp32Matrix::new(C_AT, size(m, n, 4), n);
    let half = Bf16Matrix::new(C_AT, size(m, n, 2), n);
    if fp8 {
        let a = Fp8Matrix::new(A_AT, size(m, k, 1), k, 7);
        let b = Fp8Matrix::new(B_AT, size(rows, ldb, 1), ldb, 7);
        if fp32 {
            Operation::Fp32(Fp32Gemm::fp8_143(m, k, n, layout, a, b, c).unwrap())
        } else {
            Operation::Gemm(Gemm::fp8_143(m, k, n, layout, a, b, half).unwrap())
        }
    } else {
        let a = Bf16Matrix::new(A_AT, size(m, k, 2), k);
        let b = Bf16Matrix::new(B_AT, size(rows, ldb, 2), ldb);
        if fp32 {
            Operation::Fp32(Fp32Gemm::new(m, k, n, layout, a, b, c).unwrap())
        } else {
            let long = k > 1024;
            let g = if long {
                Gemm::bf16_long_nk
            } else {
                Gemm::bf16_nk
            };
            Operation::Gemm(g(m, k, n, a, b, half).unwrap())
        }
    }
}

pub(super) fn halves(op: Operation) -> Operation {
    match op {
        Operation::Gemm(g) => Operation::Gemm(g.with_diagonal_halves().unwrap()),
        Operation::Fp32(g) => Operation::Fp32(g.with_diagonal_halves().unwrap()),
        _ => unreachable!(),
    }
}

/// Copy `rows` rows of `width` FP32 elements, `pitch` apart, out of C.
fn reader(first: u64, [width, rows, pitch]: [u32; 3], after: Vec<usize>) -> Node {
    let src = span(C_AT - BASE + 4 * first, 1 << 20);
    let dst = span(512 << 20, 1 << 20);
    let kind = Element::F32;
    let copy = EdmaTransfer::pitched(src, dst, rows, 4 * width, [4 * pitch, 4 * width], kind);
    Node {
        op: Operation::Edma(copy.unwrap()),
        after,
    }
}

fn infer(nodes: Vec<Node>) -> Result<Vec<Vec<usize>>> {
    Dag::with_data_dependencies(nodes, &buffers())
        .map(|nodes| nodes.into_iter().map(|n| n.after).collect())
}

#[test]
fn only_the_two_blocks_of_a_value_product_count_as_written() {
    let (m, n) = (32, 512);
    let after = |first, view| {
        let op = halves(product([m, 1024, n], BLayout::Kn, true, true, 1024));
        infer(vec![
            Node { op, after: vec![] },
            reader(first, view, vec![]),
        ])
    };
    let second = 16 * 512 + 256;
    // Each block as a whole, with the edge that its reader needs.
    for first in [0, second] {
        assert_eq!(after(first, [256, 16, 512]), Ok(vec![vec![], vec![0]]));
    }
    // The bytes between the last row of one block and the first row of the
    // other belong to neither. They keep the contents that the caller left,
    // so a reader of them alone has no producer.
    assert_eq!(after(15 * 512 + 256, [512, 1, 512]), Ok(vec![vec![]; 2]));
    for (first, view) in [
        // All of C, one row of it, and the other half of the rows.
        (0, [512, 32, 512]),
        (0, [512, 1, 512]),
        (31 * 512, [512, 1, 512]),
        (256, [256, 16, 512]),
        (16 * 512, [256, 16, 512]),
        // Views over both blocks, or past the end of one.
        (0, [256, 32, 512]),
        (0, [256, 17, 512]),
        (0, [288, 16, 512]),
        (second - 32, [288, 16, 512]),
        // A writer with gaps serves no part of its rows, as before.
        (0, [256, 1, 256]),
        (128, [128, 16, 512]),
    ] {
        let got = after(first, view);
        assert_eq!(got, Err(PacketError::Address), "{first} {view:?}");
    }
    // The ordinary product writes every element.
    let op = product([m, 1024, n], BLayout::Kn, true, true, 1024);
    for (first, view) in [
        (0, [512, 32, 512]),
        (256, [256, 16, 512]),
        (128, [128, 16, 512]),
    ] {
        let nodes = vec![
            Node {
                op: op.clone(),
                after: vec![],
            },
            reader(first, view, vec![]),
        ];
        assert_eq!(infer(nodes), Ok(vec![vec![], vec![0]]));
    }
}

#[test]
fn score_halves_store_every_row_in_full() {
    let op = halves(product([32, 1024, 512], BLayout::Nk, false, true, 1024));
    for view in [[512, 32, 512], [128, 32, 512]] {
        let nodes = vec![
            Node {
                op: op.clone(),
                after: vec![],
            },
            reader(0, view, vec![]),
        ];
        assert_eq!(infer(nodes), Ok(vec![vec![], vec![0]]));
    }
}

#[test]
fn strided_columns_of_a_dense_cache_write_reach_a_product() {
    // Two copies fill the cache of 512 rows by 1024, then a product reads
    // 256 columns of every row, across both of them.
    let half = 256 * 1024;
    let fill = |part: u64| {
        let src = span((600 << 20) + part * half, half);
        let dst = span(B_AT - BASE + part * half, half);
        Node {
            op: Operation::Edma(
                EdmaTransfer::linear(src, dst, half as u32, Element::Fp8_143).unwrap(),
            ),
            after: vec![],
        }
    };
    let read = |column: u64, rows: u32| {
        let a = Fp8Matrix::new(A_AT, 512 * 256, 256, 7);
        let b = Fp8Matrix::new(B_AT + column, 2 * half - column, 1024, 7);
        let c = Bf16Matrix::new(C_AT, 512 * 512 * 2, 512);
        let g = Gemm::fp8_143(512, 256, 512, BLayout::Nk, a, b, c).unwrap();
        Node {
            op: Operation::Gemm(g.with_row_block(rows).unwrap()),
            after: vec![],
        }
    };
    for column in [0, 256, 768] {
        let got = infer(vec![fill(0), fill(1), read(column, 512)]);
        assert_eq!(got, Ok(vec![vec![], vec![], vec![0, 1]]));
        // Half of the rows would come from no operation of the graph.
        for part in [0, 1] {
            let got = infer(vec![fill(part), read(column, 512)]);
            assert_eq!(got, Err(PacketError::Address));
        }
    }
}

#[test]
fn halves_and_strided_walks_replay_their_descriptors_in_every_list() {
    let auth = kernel(&[0; 32]);
    let mut ops = vec![];
    for fp8 in [false, true] {
        for m in [16, 256, 512, 2048] {
            for k in [512, 1024, 2048] {
                for fp32 in [false, true] {
                    // Longer BF16 reductions with a BF16 store have at most
                    // 256 rows.
                    if m > 256 && k > 1024 && !fp8 && !fp32 {
                        continue;
                    }
                    ops.push(halves(product([m, k, 4096], BLayout::Nk, fp8, fp32, 2048)));
                }
            }
            for n in [512, 1024] {
                ops.push(halves(product([m, 4096, n], BLayout::Kn, fp8, true, 1024)));
            }
        }
        let Operation::Fp32(g) = product([2048, 2048, 256], BLayout::Kn, fp8, true, 1024) else {
            unreachable!()
        };
        ops.push(Operation::Fp32(g.with_split_rows().unwrap()));
        ops.push(Operation::Fp32(g.with_split_loop(true).unwrap()));
        let Operation::Fp32(g) = product([2048, 256, 4096], BLayout::Nk, fp8, true, 1024) else {
            unreachable!()
        };
        ops.push(Operation::Fp32(g.with_row_block(512).unwrap()));
        ops.push(Operation::Fp32(g.with_row_loop().unwrap()));
    }
    for op in ops {
        let tiles = match &op {
            Operation::Gemm(g) => g.tile_count(),
            Operation::Fp32(g) => g.tile_count(),
            _ => unreachable!(),
        };
        let nodes = [Node { op, after: vec![] }];
        let d = Dag::new_with_capabilities(
            &nodes,
            &buffers(),
            commands(),
            &[KernelBinding::from_authenticated(code(), &auth)],
            &pool(),
            None,
            Signaling::Fused {
                table: None,
                depth: 5,
                policy: Fusion::WindowedTiled,
            },
        )
        .unwrap();
        assert_eq!((d.issued_mme_wds, d.stock_mme_wds), (tiles, tiles));
        assert_eq!(d.increments(), 1);
        check_registers(&d, &nodes, &[]);
    }
}

// A route word patches one A, B and C base for both engines, while halves
// give each engine its own.
#[test]
fn routed_trains_refuse_halves() {
    let Operation::Fp32(g) = product([64, 512, 512], BLayout::Nk, false, true, 512) else {
        unreachable!()
    };
    let routes = |g: &Fp32Gemm| span(48 << 20, u64::from(g.tile_count()) * 4);
    assert!(CompactTrain::from_fp32(g, routes(&g)).is_ok());
    let g = g.with_diagonal_halves().unwrap();
    assert_eq!(g.tile_count(), 1);
    assert_eq!(
        CompactTrain::from_fp32(g, routes(&g)).err(),
        Some(PacketError::Job)
    );
}

/// One launch that reads `src` as `axes` of FP32 elements.
pub(super) fn fold(auth: &Authenticated<'_>, src: Span, axes: [(u32, u32); 5], after: Vec<usize>) -> Node {
    let [size, stride] = [axes.map(|a| a.0), axes.map(|a| a.1)];
    let buffer = src;
    let read = Tensor {
        buffer,
        size,
        stride,
    };
    let answer = Tensor::dense(span(700 << 20, 1 << 20), &[64, 1]).unwrap();
    let space = IndexSpace {
        base: [0; 5],
        grid: [1; 5],
        box_size: [1; 5],
        first_tpc: 0,
    };
    let [data, wide] = buffers();
    let launch = auth.launch(
        &[data, wide, code()],
        code(),
        &[read, answer],
        &[],
        space,
        Cache::Prefetch,
    );
    Node {
        op: Operation::Tpc(launch.unwrap()),
        after,
    }
}

pub(super) const FOLD: KernelSpec<'static> = KernelSpec {
    text_sha384: [0; 48],
    operands: &[Operand::Input(Element::F32), Operand::Output(Element::F32)],
    scalar_words: 0,
    validate: |_, _, _| Ok(()),
};

fn value([m, n]: [u32; 2], at: u64) -> Operation {
    let a = Bf16Matrix::new(A_AT, u64::from(m) * 4096 * 2, 4096);
    let b = Bf16Matrix::new(B_AT, 4096 * u64::from(n) * 2, n);
    let c = Fp32Matrix::new(at, u64::from(m) * u64::from(n) * 4, n);
    Operation::Fp32(Fp32Gemm::new(m, 4096, n, BLayout::Kn, a, b, c).unwrap())
}

/// Value products of 4,096 keys whose outputs lie one after the other in C.
fn stacked([m, n]: [u32; 2], count: u32) -> Vec<Node> {
    (0..count)
        .map(|i| {
            let bytes = u64::from(m) * u64::from(n) * 4;
            Node {
                op: halves(value([m, n], C_AT + u64::from(i) * bytes)),
                // A chain at a distance keeps the last wait short.
                after: i.checked_sub(16).into_iter().map(|p| p as usize).collect(),
            }
        })
        .collect()
}

#[test]
fn one_view_reads_the_blocks_of_many_value_products() {
    let text = [0; 32];
    let spec = KernelSpec {
        text_sha384: sha384(&text),
        ..FOLD
    };
    let auth = spec.authenticate(Kernel::binary(&text).unwrap()).unwrap();
    let [data, wide] = buffers();
    let run = |nodes: Vec<Node>| Dag::with_tiled_reuse(nodes, &[data, wide], &[]);
    // [rows of a head, heads of a product, columns of a product]
    for [rows, heads, n] in [
        [96, 2, 512],
        [6, 4, 1024],
        [48, 4, 1024],
        [4, 8, 1024],
        [64, 4, 512],
    ] {
        for count in [1, 2, 64, 128] {
            let m = rows * heads;
            let area = u64::from(count) * u64::from(m) * u64::from(n) * 4;
            let src = span(C_AT - BASE, area);
            let on = |size: u32, step: u32| (size, if size == 1 { 0 } else { step });
            let half = heads / 2;
            let view = [
                (n / 2, 1),
                on(rows, n),
                on(half, rows * n),
                (2, half * rows * n + n / 2),
                on(count, m * n),
            ];
            let mut nodes = stacked([m, n], count);
            let open: Vec<usize> = (count.saturating_sub(16)..count)
                .map(|i| i as usize)
                .collect();
            nodes.push(fold(&auth, src, view, vec![]));
            let got = run(nodes.clone()).unwrap();
            assert_eq!(got.last().unwrap().after, open);
            let kernels = [(code(), &auth)];
            let whole =
                Dag::new_tiled_mixed_pipeline(&got, &[data, wide], commands(), &kernels, &pool());
            assert!(
                whole.is_ok(),
                "{rows} {heads} {n} {count}: {:?}",
                whole.err()
            );
            // The edges must be there when the graph is built.
            nodes.last_mut().unwrap().after = open[1..].to_vec();
            let short =
                Dag::new_tiled_mixed_pipeline(&nodes, &[data, wide], commands(), &kernels, &pool());
            assert_eq!(short.err(), Some(PacketError::Address));

            let refused = |src: Span, view: [(u32, u32); 5], skip: Option<usize>| {
                let mut nodes = stacked([m, n], count);
                if let Some(i) = skip {
                    // The product goes somewhere else.
                    nodes[i].op = halves(value([m, n], (600 << 20) + BASE));
                }
                nodes.push(fold(&auth, src, view, vec![]));
                assert_eq!(run(nodes).err(), Some(PacketError::Address), "{view:?}");
            };
            // All of C, 64 columns of each block, one row less of each, both
            // blocks at the other's columns, and a view with a product too few.
            let dense = [(n, 1), (m, n), on(count, m * n), (1, 0), (1, 0)];
            refused(src, dense, None);
            refused(src, [(64, 1), view[1], view[2], view[3], view[4]], None);
            refused(
                src,
                [view[0], on(rows - 1, n), view[2], view[3], view[4]],
                None,
            );
            let other = src
                .subspan(u64::from(n) * 2, area - u64::from(n) * 2)
                .unwrap();
            refused(
                other,
                [
                    view[0],
                    view[1],
                    view[2],
                    (2, half * rows * n - n / 2),
                    view[4],
                ],
                None,
            );
            if count > 1 {
                for i in [0, count as usize / 2, count as usize - 1] {
                    refused(src, view, Some(i));
                }
            }
        }
    }
}

#[test]
fn a_view_of_blocks_waits_for_their_newest_writers_only() {
    let text = [0; 32];
    let spec = KernelSpec {
        text_sha384: sha384(&text),
        ..FOLD
    };
    let auth = spec.authenticate(Kernel::binary(&text).unwrap()).unwrap();
    let [m, n] = [192, 512];
    let bytes = u64::from(m) * u64::from(n) * 4;
    let src = span(C_AT - BASE, 2 * bytes);
    let view = [(256, 1), (96, 512), (1, 0), (2, 96 * 512 + 256), (2, m * n)];
    let run = |again: Operation, after: Vec<usize>, reuse: &[Span]| {
        let mut nodes = stacked([m, n], 2);
        // The first block of the first product is read before its area is
        // written again.
        nodes.push(reader(0, [256, 96, 512], vec![]));
        nodes.push(Node { op: again, after });
        nodes.push(fold(&auth, src, view, vec![]));
        Dag::with_tiled_reuse(nodes, &buffers(), reuse)
    };
    let product = halves(value([m, n], C_AT));
    let copy = |kind| {
        let from = span(600 << 20, bytes);
        let to = src.subspan(0, bytes).unwrap();
        Operation::Edma(EdmaTransfer::linear(from, to, bytes as u32, kind).unwrap())
    };
    for again in [product.clone(), copy(Element::F32)] {
        let nodes = run(again, vec![2], &[src]).unwrap();
        assert_eq!(nodes[2].after, [0]);
        assert_eq!(nodes[4].after, [1, 3]);
    }
    for (again, after, reuse) in [
        // The newest contents have another format.
        (copy(Element::U32), vec![2], &[src][..]),
        // Not declared, or beside the earlier reader.
        (product.clone(), vec![2], &[]),
        (product, vec![0], &[src]),
    ] {
        assert_eq!(run(again, after, reuse).err(), Some(PacketError::Address));
    }
}

/// The rule against a map of who stored each element: a view that passes has
/// only elements that ancestors stored in its format, and a view of whole
/// blocks passes whenever that holds.
#[test]
fn views_of_blocks_match_a_map_of_the_stored_elements() {
    use super::super::validate::{Access, axes, check_read_of};
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut roll = |n: u32| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 33) as u32 % n
    };
    let area = span(C_AT - BASE, 1 << 20);
    let access = |first: u32, dims: &[(u32, u32)], write, kind: Element| {
        let end: u32 = dims.iter().map(|a| (a.0 - 1) * a.1).sum::<u32>() + 1;
        let count: u32 = dims.iter().map(|a| a.0).product();
        let [at, bytes] = [first, end].map(|n| u64::from(n) * 4);
        Access {
            span: area.subspan(at, bytes).unwrap(),
            write,
            kind,
            dense: count == end,
            axes: axes(dims.iter().copied()),
            raw_bytes: false,
        }
    };
    let cells = |first: u32, dims: &[(u32, u32)]| {
        dims.iter().fold(vec![first], |all, &(n, step)| {
            all.iter()
                .flat_map(|a| (0..n).map(move |i| a + i * step))
                .collect()
        })
    };
    let (mut passed, mut refused) = (0, 0);
    for _ in 0..20_000 {
        // Products of `m` rows by `n` columns, of which one can be missing,
        // plain, no ancestor, or of another format.
        let (half, n, count) = (1 + roll(3), 4 * (1 + roll(2)), 1 + roll(4));
        let m = 2 * half;
        let (mut stored, mut previous) = (vec![None; 512], vec![]);
        let mut ancestors = vec![];
        for p in 0..count {
            let odd = roll(12);
            ancestors.push(odd != 1);
            if odd == 0 {
                continue;
            }
            let kind = if odd == 2 { Element::U32 } else { Element::F32 };
            let good = ![1, 2].contains(&odd);
            let first = p * m * n;
            let block = [(n / 2, 1), (half, n)];
            let blocks = match odd {
                3 => vec![(first, vec![(m * n, 1)])],
                4 => vec![(first, block.to_vec())],
                _ => vec![
                    (first, block.to_vec()),
                    (first + half * n + n / 2, block.to_vec()),
                ],
            };
            for (first, dims) in blocks {
                for c in cells(first, &dims) {
                    assert!(stored[c as usize].replace(good).is_none());
                }
                previous.push((p as usize, access(first, &dims, true, kind)));
            }
        }
        let exact = roll(3) > 0;
        let (first, dims) = if exact {
            (
                0,
                vec![(n / 2, 1), (half, n), (2, half * n + n / 2), (count, m * n)],
            )
        } else {
            let wide = [n / 2, n, 1 + roll(n)][roll(3) as usize];
            let rows = 1 + roll(m);
            let step = [half * n + n / 2, m * n, half * n][roll(3) as usize];
            let mut dims = vec![(wide, 1), (rows, n)];
            if u64::from(step) > u64::from((rows - 1) * n + wide - 1) {
                dims.push((1 + roll(3), step));
            }
            (roll(m * n), dims)
        };
        let read: Vec<_> = cells(first, &dims)
            .into_iter()
            .map(|c| stored[c as usize])
            .collect();
        let view = access(first, &dims, false, Element::F32);
        let touched = previous.iter().any(|(_, old)| old.span.overlaps(view.span));
        let all = read.iter().all(|c| *c == Some(true));
        match check_read_of(&view, &ancestors, &previous) {
            Ok(()) => {
                assert!(all || !touched, "{dims:?} from {first}");
                passed += 1;
            }
            Err(_) => {
                assert!(!(exact && all), "{dims:?} from {first}");
                refused += 1;
            }
        }
    }
    assert!(passed > 2_000 && refused > 2_000, "{passed} {refused}");
}
