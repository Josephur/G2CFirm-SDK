// SPDX-License-Identifier: MIT OR Apache-2.0
//! Rows of B further apart than their width, in the walks that once
//! required dense rows. Only the row coordinate of B may change.
extern crate std;

use super::replay::{TENSOR_B, b_reads, check_fields};
use super::*;
use BLayout::{Kn, Nk};
use std::vec::Vec;

fn matrices([m, k, n]: [u32; 3], layout: BLayout, fp8: bool, fp32: bool, ldb: u32) -> Gemm {
    let input = if fp8 { FP8 } else { Input::Bf16 };
    let rows = if layout == Nk { n } else { k };
    let size = |rows: u32, step: u32, bytes: u32| u64::from(rows) * u64::from(step * bytes);
    let el = input.bytes();
    let out = if fp32 { 4 } else { 2 };
    Gemm::checked(
        [m, k, n],
        input,
        layout,
        fp32,
        [
            (A, size(m, k, el), k),
            (B, size(rows, ldb, el), ldb),
            (C, size(m, n, out), n),
        ],
        MAX_BF16_K,
    )
    .unwrap()
}

/// Every word outside the B tensor and its AGUs is that of dense rows, and
/// each access meets the same row and column of B in the same iteration.
fn same_walk(dense: &Gemm, apart: &Gemm) {
    let [m, k, n] = dense.dimensions();
    let label = std::format!("{m}x{k}x{n} {:?} {:?}", dense.input(), dense.layout.rows);
    let ([_, near, _], [_, far, _]) = (dense.row_strides(), apart.row_strides());
    assert_eq!(dense.tile_count(), apart.tile_count(), "{label}");
    let (_, bytes) = apart.matrix_spans()[1];
    for tile in 0..dense.tile_count() {
        for engine in 0..2 {
            let one = dense.descriptor(tile, engine, 0).unwrap();
            let two = apart.descriptor(tile, engine, 0).unwrap();
            let (x, y) = (one.words(), two.words());
            check_fields(y);
            let ports = x[10] >> 16 & 0x1f;
            for i in 0..WORDS {
                let agu = (85..135).contains(&i) && ports >> ((i - 85) / 10) & 1 == 1;
                if (TENSOR_B..TENSOR_B + 22).contains(&i) || agu {
                    continue;
                }
                let base = i == 6 || i == 7;
                assert!(base || x[i] == y[i], "{label} word {i}");
            }
            let reads = |d, step: u32| {
                let mut out = Vec::new();
                b_reads(d, |r| {
                    assert_eq!(r.flat % u64::from(step), 0, "{label}");
                    out.push((r.iteration, r.column, r.flat / u64::from(step)));
                });
                out
            };
            let first = |d, g: &Gemm, step: u32| {
                let at = address(d, 6) - g.matrix_spans()[1].0;
                let row = u64::from(step * g.input().bytes());
                assert_eq!(at % row, 0, "{label}");
                at / row
            };
            assert_eq!(first(x, dense, near), first(y, apart, far), "{label}");
            let seen = reads(y, far);
            assert_eq!(reads(x, near), seen, "{label}");
            // (a narrow short tile leaves engine 1 without reads)
            let last = seen.iter().map(|r| r.2 + first(y, apart, far)).max();
            let end = last.map_or(0, |row| row * u64::from(far) + u64::from(near))
                * u64::from(apart.input().bytes());
            assert!(end <= bytes, "{label}");
        }
    }
}

fn compare(shape: [u32; 3], layout: BLayout, fp8: bool, fp32: bool, opt: impl Fn(Gemm) -> Gemm) {
    let width = if layout == Nk { shape[1] } else { shape[2] };
    let dense = opt(matrices(shape, layout, fp8, fp32, width));
    for ldb in [width + 128, 2 * width, 8 * width, 65536] {
        let apart = opt(matrices(shape, layout, fp8, fp32, ldb));
        assert_eq!(apart.row_strides()[1], ldb);
        same_walk(&dense, &apart);
    }
}

fn transposed_rows(fp8: bool) {
    {
        for fp32 in [false, true] {
            for k in [128, 256, 1024] {
                for (m, n) in [
                    (96, 128),
                    (512, 4096),
                    (800, 1536),
                    (2048, 512),
                    (1024, 256),
                ] {
                    let shape = [m, k, n];
                    compare(shape, Nk, fp8, fp32, |g| g);
                    for rows in [128, 256, 512] {
                        compare(shape, Nk, fp8, fp32, |g| g.with_row_block(rows).unwrap());
                    }
                }
                for m in [1024, 4096, 8192] {
                    compare([m, k, 512], Nk, fp8, fp32, |g| g.with_row_loop().unwrap());
                }
                // Taller plans take their row blocks at construction.
                compare([4096, k, 1024], Nk, fp8, fp32, |g| g);
            }
        }
    }
}

#[test]
fn bf16_row_blocks_and_loops_move_only_the_rows_of_b() {
    transposed_rows(false);
}

#[test]
fn fp8_row_blocks_and_loops_move_only_the_rows_of_b() {
    transposed_rows(true);
}

#[test]
fn split_rows_and_loops_move_only_the_rows_of_b() {
    for fp8 in [false, true] {
        for n in [128, 256] {
            for (m, k) in [(16, 256), (512, 4096), (528, 1024), (2048, 2048)] {
                compare([m, k, n], Kn, fp8, true, |g| {
                    Fp32Gemm(g).with_split_rows().unwrap().0
                });
            }
            for (m, k, keep) in [(1024, 4096, false), (4096, 2048, true), (8192, 1024, true)] {
                compare([m, k, n], Kn, fp8, true, |g| {
                    Fp32Gemm(g).with_split_loop(keep).unwrap().0
                });
            }
        }
    }
    // Longer split reductions ran on dense rows only.
    let long = |ldb| Fp32Gemm(matrices([512, 8192, 256], Kn, false, true, ldb)).with_split_rows();
    assert!(long(256).is_some() && long(512).is_none());
}

#[test]
fn strides_of_b_are_whole_lines_and_the_rest_stays_dense() {
    // (the first stride of each pair is half a 128-byte line off)
    for (fp8, off) in [(false, 32), (true, 64)] {
        let nk = |ldb| matrices([1024, 256, 512], Nk, fp8, true, ldb);
        assert!(nk(256 + off).with_row_block(256).is_none());
        assert!(nk(256 + off).with_row_loop().is_none());
        assert!(nk(256 + 2 * off).with_row_block(256).is_some());
        assert!(nk(256 + 2 * off).with_row_loop().is_some());
        let kn = |ldb| Fp32Gemm(matrices([1024, 1024, 256], Kn, fp8, true, ldb));
        assert!(kn(256 + off).with_split_rows().is_none());
        assert!(kn(256 + off).with_split_loop(true).is_none());
        assert!(kn(256 + 2 * off).with_split_rows().is_some());
        assert!(kn(256 + 2 * off).with_split_loop(true).is_some());
    }
}
