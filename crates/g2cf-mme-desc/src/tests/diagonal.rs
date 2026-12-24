// SPDX-License-Identifier: MIT OR Apache-2.0
//! The two blocks of the diagonal products, replayed from register words.
extern crate std;

use super::replay::{TENSOR_A, a_reads, b_reads, c_writes, check_fields};
use super::*;
use crate::BLayout::{Kn, Nk};
use std::collections::BTreeMap;

fn plan([m, k, n]: [u32; 3], layout: BLayout, fp8: bool, fp32: bool, ldb: u32) -> Gemm {
    let el = if fp8 { 1 } else { 2 };
    let size = |rows: u32, step: u32, el: u64| u64::from(rows) * u64::from(step) * el;
    let b_rows = if layout == Nk { n } else { k };
    let (a, b) = (size(m, k, el), size(b_rows, ldb, el));
    let c = (C, size(m, n, if fp32 { 4 } else { 2 }), n);
    let g = if fp8 {
        Gemm::checked_fp8(
            [m, k, n],
            layout,
            Fp8Matrix::new(A, a, k, 7),
            Fp8Matrix::new(B, b, ldb, 7),
            c,
            fp32,
        )
    } else {
        Gemm::checked_bf16(
            [m, k, n],
            Bf16Matrix::new(A, a, k),
            Bf16Matrix::new(B, b, ldb),
            c,
            layout,
            fp32,
        )
    }
    .unwrap();
    if layout == Nk {
        g.with_diagonal_halves().unwrap()
    } else {
        Fp32Gemm(g).with_diagonal_halves().unwrap().0
    }
}

/// Engine e writes every line of its rows (and, over K×N storage, of its half of the columns) once,
/// reads exactly those rows of A, and of B every row in its half of K, or every line of all K rows
/// in its half of the columns.
fn walk(g: &Gemm) {
    let [m, k, n] = g.dimensions();
    let [lda, ldb, ldc] = g.row_strides();
    let (el, out) = (u64::from(g.input().bytes()), u64::from(g.layout.c_bytes()));
    let nk = g.b_layout() == Nk;
    let mut lines = BTreeMap::new();
    for tile in 0..g.tile_count() {
        for engine in 0..2u32 {
            let desc = g.descriptor(tile, engine, 0).unwrap();
            let d = desc.words();
            check_fields(d);
            let first = engine * (m / 2) + tile * 128;
            let own = if nk { k / 2 } else { k };
            let shift = if nk { u64::from(engine * own) * el } else { 0 };
            assert_eq!(
                address(d, 4),
                A + u64::from(first) * u64::from(lda) * el + shift
            );
            assert_eq!(address(d, 6), B + shift);
            assert_eq!(address(d, 2), C + u64::from(first) * u64::from(ldc) * out);
            assert_eq!(d[TENSOR_A + 10], own, "the reduction");
            let rows = (m / 2 - tile * 128).min(128);
            let mut wrote = std::collections::BTreeSet::new();
            c_writes(d, |w| {
                let row = (w.flat / u64::from(ldc)) as u32;
                assert_eq!((w.flat % u64::from(ldc), w.column % 128), (0, 0));
                assert!(row < rows, "row {row} of {rows}");
                wrote.insert(row);
                *lines.entry((first + row, w.column / 128)).or_insert(0) += 1;
            });
            let mut read = std::collections::BTreeSet::new();
            a_reads(d, |r| {
                assert_eq!((r.flat % u64::from(lda), r.column), (0, 0));
                assert!(read.insert((r.iteration, (r.flat / u64::from(lda)) as u32)));
            });
            assert!(
                read.iter().map(|r| r.1).eq(wrote.iter().copied()),
                "rows of A and C"
            );
            if nk {
                let mut keys = std::vec![0u8; n as usize];
                b_reads(d, |r| {
                    assert_eq!((r.flat % u64::from(ldb), r.column), (0, 0));
                    keys[(r.flat / u64::from(ldb)) as usize] += 1;
                });
                assert!(keys.iter().all(|&x| x == 1), "every row of B once");
            } else {
                // One access is a line of 128 bytes: 64 columns in BF16, 128 in FP8.
                let step = 128 / el as u32;
                let mut cells = BTreeMap::new();
                b_reads(d, |r| {
                    assert_eq!((r.flat % u64::from(ldb), r.column % step), (0, 0));
                    *cells
                        .entry(((r.flat / u64::from(ldb)) as u32, r.column / step))
                        .or_insert(0) += 1;
                });
                let own = engine * n / 2 / step..(engine + 1) * n / 2 / step;
                let all = (0..k).flat_map(|row| own.clone().map(move |line| (row, line)));
                assert!(
                    all.eq(cells.keys().copied()) && cells.values().all(|&x| x == 1),
                    "every line of its columns of B once"
                );
            }
        }
    }
    let expected = |row: u32| {
        if nk {
            0..n / 128
        } else {
            let e = row / (m / 2);
            e * n / 256..(e + 1) * n / 256
        }
    };
    for row in 0..m {
        for line in 0..n / 128 {
            let want = i32::from(expected(row).contains(&line));
            assert_eq!(
                lines.get(&(row, line)).copied().unwrap_or(0),
                want,
                "row {row} line {line}"
            );
        }
    }
}

const HEIGHTS: [u32; 13] = [2, 6, 16, 32, 96, 128, 130, 192, 256, 258, 384, 512, 2048];

fn scores(fp8: bool, fp32: bool) {
    for m in HEIGHTS {
        for n in [512, 1024, 2048, 3072, 4096] {
            for k in [256, 512, 1024, 2048] {
                walk(&plan([m, k, n], Nk, fp8, fp32, k));
                walk(&plan([m, k, n], Nk, fp8, fp32, 2 * k));
            }
        }
    }
}

fn values(fp8: bool) {
    for m in HEIGHTS {
        for n in [512, 1024] {
            for k in [256, 512, 4096] {
                for ldb in [n, 2 * n, n + 128] {
                    walk(&plan([m, k, n], Kn, fp8, true, ldb));
                }
            }
        }
    }
}

#[test]
fn each_engine_scores_its_own_half_of_bf16_keys() {
    scores(false, false);
}

#[test]
fn each_engine_scores_its_own_half_of_bf16_keys_in_fp32() {
    scores(false, true);
}

#[test]
fn each_engine_scores_its_own_half_of_fp8_keys() {
    scores(true, false);
}

#[test]
fn each_engine_scores_its_own_half_of_fp8_keys_in_fp32() {
    scores(true, true);
}

#[test]
fn each_engine_mixes_its_own_half_of_bf16_values() {
    values(false);
}

#[test]
fn each_engine_mixes_its_own_half_of_fp8_values() {
    values(true);
}

#[test]
fn other_shapes_are_refused() {
    let nk = |m, k, n| {
        let el = 2;
        let size = |r: u32, s: u32| u64::from(r) * u64::from(s) * el;
        Gemm::checked_bf16(
            [m, k, n],
            Bf16Matrix::new(A, size(m, k), k),
            Bf16Matrix::new(B, size(n, k), k),
            (C, size(m, n), n),
            Nk,
            false,
        )
        .unwrap()
        .with_diagonal_halves()
    };
    assert!(nk(32, 1024, 4096).is_some());
    let kn = |stride: u32| {
        let size = |r: u32, s: u32, el: u64| u64::from(r) * u64::from(s) * el;
        Fp32Gemm::new(
            32,
            4096,
            512,
            Kn,
            Bf16Matrix::new(A, size(32, 4096, 2), 4096),
            Bf16Matrix::new(B, size(4096, stride, 2), stride),
            Fp32Matrix::new(C, size(32, 512, 4), 512),
        )
        .unwrap()
        .with_diagonal_halves()
    };
    // (rows of B a part of a 128-byte line apart)
    assert!(kn(512).is_some() && kn(1024).is_some() && kn(544).is_none());
    for [m, k, n] in [
        [31, 1024, 4096],
        [32, 128, 4096],
        [32, 384, 4096],
        [32, 1024, 256],
        [32, 1024, 4608],
    ] {
        assert!(nk(m, k, n).is_none(), "{m} {k} {n}");
    }
}

#[test]
fn halves_keep_the_qualified_formats_heights_and_stores() {
    let any = |m, bias, layout| {
        let el = 1;
        let size = |r: u32, s: u32| u64::from(r) * u64::from(s) * el;
        let (k, n) = (512, 512);
        Fp32Gemm::fp8_143(
            m,
            k,
            n,
            layout,
            Fp8Matrix::new(A, size(m, k), k, bias),
            Fp8Matrix::new(B, size(n, k), k, 7),
            Fp32Matrix::new(C, 4 * size(m, n), n),
        )
        .unwrap()
        .with_diagonal_halves()
    };
    for layout in [Kn, Nk] {
        let g = any(2048, 7, layout).unwrap();
        assert!(g.is_diagonal_halves() && g.0.is_diagonal_halves());
        for bias in [11, 15] {
            assert!(any(2048, bias, layout).is_none(), "another exponent bias");
        }
        // Another bias of A changes one word of each descriptor.
        let low = any(2048, 3, layout).unwrap();
        assert_eq!(low.tile_count(), g.tile_count());
        for tile in 0..g.tile_count() {
            for engine in 0..2 {
                let [x, y] = [low, g].map(|g| g.descriptor(tile, engine, 0).unwrap());
                super::fp8_rows::only_the_bias_differs(x.words(), y.words(), [3, 7]);
            }
        }
    }
    // Plans above 2048 rows exist, but not as halves.
    assert!(any(2560, 7, Nk).is_none());
    // Halves replace a repeated walk and a repeated walk replaces them.
    let size = |r: u32, s: u32| u64::from(r) * u64::from(s) * 2;
    let (m, k, n) = (16, 1024, 4096);
    let g = Gemm::bf16_nk(
        m,
        k,
        n,
        Bf16Matrix::new(A, size(m, k), k),
        Bf16Matrix::new(B, size(n, k), k),
        Bf16Matrix::new(C, size(m, n), n),
    )
    .unwrap();
    let (halves, repeated) = (
        g.with_diagonal_halves().unwrap(),
        g.with_repeated_nk(4096).unwrap(),
    );
    assert!(!g.is_diagonal_halves() && !repeated.is_diagonal_halves());
    assert_eq!(repeated.with_diagonal_halves(), Some(halves));
    assert_eq!(halves.with_repeated_nk(4096), Some(repeated));
    walk(&halves);
}
