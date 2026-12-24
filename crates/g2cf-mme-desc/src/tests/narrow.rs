// SPDX-License-Identifier: MIT OR Apache-2.0
//! Row mappings with 128 or 256 output columns, replayed from the
//! descriptor words. Checks which engine owns each row, the A rows it
//! reads and the whole B operand.
extern crate std;

use super::replay::{self, Lines, check_fields};
use super::*;
use BLayout::{Kn, Nk};
use std::{vec, vec::Vec};

fn bf(address: u64, rows: u32, stride: u32) -> Bf16Matrix {
    Bf16Matrix::new(address, u64::from(rows) * u64::from(stride) * 2, stride)
}

fn f32m(address: u64, rows: u32, stride: u32) -> Fp32Matrix {
    Fp32Matrix::new(address, u64::from(rows) * u64::from(stride) * 4, stride)
}

fn wide_at([m, k, n]: [u32; 3], [a, b, c]: [u64; 3]) -> Result<Gemm, LayoutError> {
    Gemm::bf16_nk(m, k, n, bf(a, m, k), bf(b, n, k), bf(c, m, n))
}

fn wide(shape: [u32; 3]) -> Result<Gemm, LayoutError> {
    wide_at(shape, [A, B, C])
}

fn direct([m, k, n]: [u32; 3], layout: BLayout, [a, b, c]: [u64; 3]) -> Fp32Gemm {
    let (rows, ldb) = if layout == Nk { (n, k) } else { (k, n) };
    let (a, b, c) = (bf(a, m, k), bf(b, rows, ldb), f32m(c, m, n));
    Fp32Gemm::new(m, k, n, layout, a, b, c).unwrap()
}

fn bytes([m, k, n]: [u32; 3], [a, b, c]: [u64; 3], bias: u8) -> Fp32Gemm {
    let a = Fp8Matrix::new(a, u64::from(m * k), k, bias);
    let b = Fp8Matrix::new(b, u64::from(k * n), n, 7);
    Fp32Gemm::fp8_143(m, k, n, Kn, a, b, f32m(c, m, n)).unwrap()
}

/// Replay all tiles. Every output line has one writer. An engine that
/// writes also reads the matching A rows and the B columns it stores, once
/// per row step unless B is held. Returns the rows written by each engine.
pub(super) fn replay_plan(g: &Gemm) -> [Vec<u32>; 2] {
    let [m, k, n] = g.dimensions();
    let [lda, ldb, ldc] = g.row_strides();
    let [(a, _), (b, _), (c, _)] = g.matrix_spans();
    let line = 128 / g.input().bytes();
    let mut lines = Lines::new(m, n);
    let mut owned = [vec![], vec![]];
    for tile in 0..g.tile_count() {
        for engine in 0..2 {
            let desc = g.descriptor(tile, engine, 0).unwrap();
            let d = desc.words();
            check_fields(d);
            assert_eq!(address(d, 6), b);
            // Even an idle engine completes the ordinary protocol.
            assert_eq!(&d[80..85], &[0x0001_bf7f, 0, 0x8000_0001, 0, 0x8000_0001]);
            let first = |at, base, pitch: u32, width: u32| {
                let row = u64::from(pitch * width);
                assert_eq!((at - base) % row, 0);
                ((at - base) / row) as u32
            };
            let first_a = first(address(d, 4), a, lda, g.input().bytes());
            let first_c = first(address(d, 2), c, ldc, g.layout.c_bytes());
            let r = replay::rows(d, [lda, ldc], [first_a, first_c], n, &mut lines);
            assert_eq!(r.a, r.c, "tile {tile} engine {engine}");
            // One bit per line of B, whatever its storage order.
            let mut weights = vec![0u32; (k * n / line) as usize];
            replay::b_reads(d, |r| {
                let at = if g.layout.trans_b() {
                    // Each access streams K elements of one row.
                    assert_eq!(r.column, 0);
                    for i in 0..k / line {
                        weights[((r.flat as u32 / ldb) * (k / line) + i) as usize] += 1;
                    }
                    return;
                } else {
                    r.flat as u32 / ldb * (n / line) + r.column / line
                };
                assert!(r.column.is_multiple_of(line));
                weights[at as usize] += 1;
            });
            let steps = replay::loop_count(d, 0) * replay::loop_count(d, 2);
            let held = d[8] >> 8 & 1 == 1;
            let reads = match (r.c.is_empty(), held) {
                (true, _) => 0,
                (false, true) => 1,
                (false, false) => steps,
            };
            for (i, &w) in weights.iter().enumerate() {
                let i = i as u32;
                let col = if g.layout.trans_b() {
                    i / (k / line)
                } else {
                    i % (n / line) * line
                };
                // At 512 columns each engine owns one half.
                let mine = n <= 256 || col / 256 == engine;
                assert_eq!(w, if mine { reads } else { 0 }, "{tile} {engine} {col}");
            }
            owned[engine as usize].extend(r.c.iter().map(|(_, row)| *row));
        }
    }
    assert!(lines.full(m));
    owned
}

#[test]
fn transposed_blocks_keep_both_engines_active_at_128_and_256_columns() {
    for n in [128, 256] {
        for (m, k) in [(1, 128), (64, 1024), (640, 256), (2048, 128)] {
            let g = wide([m, k, n]).unwrap();
            assert_eq!(g.tile_count(), m.div_ceil(64));
            // The ordinary tiles leave engine 1 idle.
            assert_eq!(replay_plan(&g)[1], []);
        }
        for m in [
            96u32, 128, 256, 288, 512, 544, 608, 672, 800, 2048, 4096, 8192,
        ] {
            for k in [128, 1024] {
                let g = wide([m, k, n]).unwrap();
                for height in [128, 256, 512] {
                    let Some(t) = g.with_row_block(height) else {
                        assert!(m > MAX_M && height < 512);
                        continue;
                    };
                    assert_eq!(t.tile_count(), m.div_ceil(height));
                    let [one, two] = replay_plan(&t);
                    assert_eq!(one.len() + two.len(), m as usize);
                    // Engine 1 takes the odd rows of each block above 256.
                    let expected: Vec<_> = (0..m)
                        .filter(|r| {
                            let first = r / height * height;
                            r % 2 == 1 && (m - first).min(height) > 256
                        })
                        .collect();
                    let mut two = two;
                    two.sort_unstable();
                    assert_eq!(two, expected, "{m} {height}");
                }
                if m > MAX_M {
                    assert_eq!(g.with_row_block(512), Some(g));
                    assert!(g.requires_stock_tiling());
                }
                if m >= 1024 {
                    let looped = g.with_row_loop().unwrap();
                    assert_eq!(looped.tile_count(), 1);
                    assert_eq!(replay_plan(&looped).map(|r| r.len() as u32), [m / 2; 2]);
                }
            }
        }
        // The direct FP32 store uses the same geometry.
        let g = direct([4096, 256, n], Nk, [A, B, C]);
        assert_eq!(g.tile_count(), 8);
        assert_eq!(replay_plan(&g.0).map(|r| r.len()), [2048; 2]);
        let looped = g.with_row_loop().unwrap();
        assert_eq!(replay_plan(&looped.0).map(|r| r.len()), [2048; 2]);
    }
}

#[test]
fn tall_fp32_tiles_accept_128_columns_and_sram() {
    let hot = SRAM_BASE_ADDR;
    for bases in [[A, B, C], [A, hot, hot + (8 << 20)], [hot, B, C]] {
        for layout in [Kn, Nk] {
            for n in [128, 256, 512] {
                for m in [96u32, 128, 256, 352, 2048] {
                    let plain = direct([m, 512, n], layout, bases);
                    let g = plain.with_tall_rows().unwrap();
                    assert_eq!(g.tile_count(), m.div_ceil(256));
                    assert_eq!(g.row_tile_count(), m.div_ceil(256));
                    let [one, two] = replay_plan(&g.0);
                    assert_eq!(one.len(), m as usize);
                    assert_eq!(two.len(), if n == 512 { m as usize } else { 0 });
                }
            }
        }
    }
}

#[test]
fn split_planes_and_loops_accept_128_columns() {
    let hot = SRAM_BASE_ADDR;
    for bases in [[A, B, C], [hot, hot + (32 << 20), hot + (34 << 20)]] {
        for fp8 in [false, true] {
            for (m, k) in [(16, 4096), (48, 256), (512, 4096), (1040, 512)] {
                let plain = if fp8 {
                    bytes([m, k, 128], bases, 7)
                } else {
                    direct([m, k, 128], Kn, bases)
                };
                let g = plain.with_split_rows().unwrap();
                assert!(g.splits_rows());
                assert_eq!(g.tile_count(), m.div_ceil(512));
                assert_eq!(replay_plan(&g.0).map(|r| r.len() as u32), [m / 2; 2]);
                assert!(g.with_split_loop(false).is_none());
            }
            for m in [1024, 1536, 8192] {
                // Only HBM views may exceed MAX_M.
                if m > MAX_M && bases[0] == hot {
                    continue;
                }
                let plain = if fp8 {
                    bytes([m, 2048, 128], bases, 7)
                } else {
                    direct([m, 2048, 128], Kn, bases)
                };
                for keep in [false, true] {
                    let g = plain.with_split_loop(keep).unwrap();
                    assert_eq!(g.tile_count(), 1);
                    let rows = replay_plan(&g.0);
                    for (engine, mut rows) in (0..).zip(rows) {
                        rows.sort_unstable();
                        let half = m / 2;
                        assert!(rows.into_iter().eq(engine * half..(engine + 1) * half));
                    }
                }
            }
            // Retention stays limited to 4096 bytes of K per B column.
            let long = if fp8 {
                bytes([1024, 4096, 128], bases, 7)
            } else {
                direct([1024, 4096, 128], Kn, bases)
            };
            assert_eq!(long.with_split_loop(true).is_some(), fp8);
        }
    }
}

#[test]
fn refuse_other_narrow_widths_and_views() {
    let columns = Err(LayoutError::Columns);
    for n in [0, 1, 16, 64, 127, 129, 192, 320, 384, 640, 4224, 4608] {
        for m in [128, 4096] {
            assert!(wide([m, 128, n]).is_err(), "{m} {n}");
        }
        assert_eq!(wide([128, 128, n]), columns, "{n}");
        if n == 0 {
            continue;
        }
        for layout in [Kn, Nk] {
            let g = direct([1024, 256, n], layout, [A, B, C]);
            assert!(g.with_tall_rows().is_none(), "{n}");
            assert!(g.with_split_rows().is_none(), "{n}");
            assert!(g.with_split_loop(false).is_none(), "{n}");
            assert!(g.with_row_block(512).is_none(), "{n}");
        }
    }
    let address = Err(LayoutError::Matrix(Error::Address));
    let hot = SRAM_BASE_ADDR;
    for n in [128, 256] {
        assert_eq!(wide([128, 64, n]), Err(LayoutError::Reduction));
        assert_eq!(wide([128, 1152, n]), Err(LayoutError::Reduction));
        assert_eq!(wide([4097, 128, n]), Err(LayoutError::Matrix(Error::Rows)));
        // Taller plans stay in HBM. Up to MAX_M rows, SRAM is accepted.
        for bases in [[hot, B, C], [A, hot, C], [A, B, hot], [A + 64, B, C]] {
            assert_eq!(wide_at([4096, 128, n], bases), address);
        }
        for bases in [[hot, B, C], [A, hot, C], [A, B, hot]] {
            let g = wide_at([2048, 128, n], bases).unwrap();
            assert!(g.with_row_loop().is_some());
        }
        let end = hot + SRAM_SIZE;
        assert_eq!(wide_at([128, 128, n], [A, B, end - 128]), address);
        let mut short = bf(C, 4096, n);
        short.bytes -= 1;
        assert_eq!(
            Gemm::bf16_nk(4096, 128, n, bf(A, 4096, 128), bf(B, n, 128), short),
            Err(LayoutError::Capacity)
        );
        let g = wide([4096, 128, n]).unwrap();
        assert_eq!(g.descriptor(8, 0, 0), Err(Error::Tile));
        assert_eq!(g.with_b_address(hot), Err(Error::Address));
    }
    // Tall tiles need line-aligned bases inside one aperture.
    for (bases, ok) in [
        ([A, hot, C], true),
        ([A, hot + 64, C], false),
        ([hot + 64, B, C], false),
        ([A, B, hot + 64], false),
    ] {
        let g = direct([128, 256, 128], Kn, bases);
        assert_eq!(g.with_tall_rows().is_some(), ok);
        assert_eq!(g.with_split_rows().is_some(), ok);
    }
    let fp8 = bytes([128, 256, 128], [A, B, C], 7);
    assert!(fp8.with_tall_rows().is_none());
    let biased = bytes([128, 256, 128], [A, B, C], 3);
    assert!(biased.with_split_rows().is_none());
    assert!(
        direct([24, 256, 128], Kn, [A, B, C])
            .with_split_rows()
            .is_none()
    );
    assert!(
        direct([128, 256, 128], Nk, [A, B, C])
            .with_split_rows()
            .is_none()
    );
}
