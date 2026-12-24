// SPDX-License-Identifier: MIT OR Apache-2.0
//! Products over rows of B that hold several heads: strided B, the two
//! halves on the diagonal and who may read their output.
use super::mixed_pipeline::check_registers;
use super::*;
use g2cf_mme_desc::{Fp8Matrix, Fp32Gemm};

const A_AT: u64 = BASE + (64 << 20);
const B_AT: u64 = BASE + (128 << 20);
const C_AT: u64 = BASE + (256 << 20);

fn buffers() -> [Span; 2] {
    [data(), span(64 << 20, 1160 << 20)]
}

fn product([m, k, n]: [u32; 3], layout: BLayout, fp8: bool, fp32: bool, ldb: u32) -> Operation {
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

fn halves(op: Operation) -> Operation {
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
