// SPDX-License-Identifier: MIT OR Apache-2.0
//! Row blocks and row loops of FP8-143 N×K products. Every tile is
//! replayed from its descriptor words, against the BF16 plan of the same
//! shape and against the FP8 panel walk.
extern crate std;

use super::replay::{self, Lines, check_fields, loop_count};
use super::*;
use BLayout::{Kn, Nk};
use std::{vec, vec::Vec};

type Plan = Result<Gemm, LayoutError>;

const BASES: [u64; 3] = [A, B, C];

/// Dense operands, except for the given extra elements per row.
fn fp8(shape: [u32; 3], fp32: bool, biases: [u8; 2], gap: [u32; 3], bases: [u64; 3]) -> Plan {
    let [m, k, n] = shape;
    let [lda, ldb, ldc] = [k + gap[0], k + gap[1], n + gap[2]];
    let bytes = |rows: u32, pitch: u32| u64::from(rows) * u64::from(pitch);
    let a = Fp8Matrix::new(bases[0], bytes(m, lda), lda, biases[0]);
    let b = Fp8Matrix::new(bases[1], bytes(n, ldb), ldb, biases[1]);
    if fp32 {
        let c = Fp32Matrix::new(bases[2], 4 * bytes(m, ldc), ldc);
        Fp32Gemm::fp8_143(m, k, n, Nk, a, b, c).map(|g| g.0)
    } else {
        let c = Bf16Matrix::new(bases[2], 2 * bytes(m, ldc), ldc);
        Gemm::fp8_143(m, k, n, Nk, a, b, c)
    }
}

fn dense(shape: [u32; 3], fp32: bool) -> Plan {
    fp8(shape, fp32, [7; 2], [0; 3], BASES)
}

fn bf16([m, k, n]: [u32; 3], fp32: bool) -> Gemm {
    let bytes = |rows: u32, width: u32| u64::from(rows) * u64::from(width);
    let a = Bf16Matrix::new(A, 2 * bytes(m, k), k);
    let b = Bf16Matrix::new(B, 2 * bytes(n, k), k);
    if fp32 {
        let c = Fp32Matrix::new(C, 4 * bytes(m, n), n);
        Fp32Gemm::new(m, k, n, Nk, a, b, c).unwrap().0
    } else {
        Gemm::bf16_nk(m, k, n, a, b, Bf16Matrix::new(C, 2 * bytes(m, n), n)).unwrap()
    }
}

/// Every address stays inside its operand. Each output line has one
/// writer, which reads the same rows of A and, once per row step, all of
/// the B rows whose columns it stores.
fn replay_plan(g: &Gemm) {
    let [m, k, n] = g.dimensions();
    let [(a, a_len), (b, b_len), (c, c_len)] = g.matrix_spans();
    let apart = u64::from(g.row_strides()[1]);
    let mut lines = Lines::new(m, n);
    for tile in 0..g.tile_count() {
        for engine in 0..2 {
            let desc = g.descriptor(tile, engine, 0).unwrap();
            let d = desc.words();
            check_fields(d);
            // FP8-143 inputs, B transposed, one signal after all loops.
            assert_eq!((d[10] >> 24 & 0xf, d[10] >> 1 & 1), (12, 1));
            assert_eq!(&d[80..85], &[0x0001_bf7f, 0, 0x8000_0001, 0, 0x8000_0001]);
            let row = |at: u64, base: u64, width: u32| {
                assert_eq!((at - base) % u64::from(width), 0);
                ((at - base) / u64::from(width)) as u32
            };
            assert_eq!(address(d, 6), b);
            let first = [
                row(address(d, 4), a, k),
                row(address(d, 2), c, n * g.layout.c_bytes()),
            ];
            let r = replay::rows(d, [k, n], first, n, &mut lines);
            assert_eq!(r.a, r.c, "tile {tile} engine {engine}");
            for &(_, row) in &r.c {
                assert!(row < m);
                assert!(u64::from(row + 1) * u64::from(k) <= a_len);
                assert!(u64::from(row + 1) * u64::from(n * g.layout.c_bytes()) <= c_len);
            }
            let mut reads = vec![0u32; n as usize];
            replay::b_reads(d, |r| {
                assert_eq!((r.column, r.flat % apart), (0, 0));
                assert!(r.flat + u64::from(k) <= b_len);
                reads[(r.flat / apart) as usize] += 1;
            });
            // An engine reads each B row it stores once per row step. At
            // 256 columns or fewer a shorter block leaves engine 1 idle.
            let steps = loop_count(d, 2);
            let mut stored = vec![0u32; n as usize / 128];
            replay::c_writes(d, |w| stored[w.column as usize / 128] = steps);
            let want: Vec<_> = (0..n as usize).map(|j| stored[j / 128]).collect();
            assert_eq!(reads, want, "tile {tile} engine {engine}");
        }
    }
    assert!(lines.full(m));
    assert_eq!(g.descriptor(g.tile_count(), 0, 0), Err(Error::Tile));
}

#[test]
fn fp8_row_blocks_and_loops_replay_inside_their_operands() {
    // Whole blocks and tails of 32, 96, 160 and 288 rows.
    for m in [96, 512, 544, 608, 672, 800, 1024, 1536, 2048, 2560, 8192] {
        for (k, n) in [(128, 128), (256, 4096), (512, 512), (1024, 256)] {
            for fp32 in [false, true] {
                let g = dense([m, k, n], fp32).unwrap();
                for rows in [128, 256, 512] {
                    let Some(t) = g.with_row_block(rows) else {
                        assert!(m > MAX_M && rows < 512);
                        continue;
                    };
                    assert_eq!(t.tile_count(), m.div_ceil(rows));
                    assert_eq!(t.with_row_block(rows), Some(t));
                    assert_eq!(t.requires_stock_tiling(), m > MAX_M);
                    replay_plan(&t);
                }
                let looped = g.with_row_loop();
                assert_eq!(looped.is_some(), m >= 1024);
                if let Some(t) = looped {
                    assert_eq!(t.tile_count(), 1);
                    assert!(t.requires_stock_tiling());
                    assert_eq!(
                        loop_count(t.descriptor(0, 1, 0).unwrap().words(), 2),
                        m / 512
                    );
                    replay_plan(&t);
                }
                // Taller plans start with 512-row blocks. The others keep
                // the 64-row tiles until a block is selected.
                let count = if m > MAX_M { m / 512 } else { m.div_ceil(64) };
                assert_eq!(g.tile_count(), count);
            }
        }
    }
}

// Descriptors count elements. The two formats differ only in the input
// type, the exponent biases and the byte addresses of A and B.
#[test]
fn fp8_row_plans_keep_the_walk_of_bf16() {
    for m in [96, 800, 2048, 4096, 8192] {
        for (k, n) in [(128, 256), (256, 4096), (512, 3584), (1024, 512)] {
            for fp32 in [false, true] {
                let (byte, half) = (dense([m, k, n], fp32).unwrap(), bf16([m, k, n], fp32));
                let mut pairs = vec![];
                for rows in [128, 256, 512] {
                    let pair = (byte.with_row_block(rows), half.with_row_block(rows));
                    assert_eq!(pair.0.is_some(), pair.1.is_some());
                    pairs.extend(pair.0.zip(pair.1));
                }
                let pair = (byte.with_row_loop(), half.with_row_loop());
                assert_eq!(pair.0.is_some(), pair.1.is_some());
                pairs.extend(pair.0.zip(pair.1));
                for (x, y) in pairs {
                    assert_eq!(x.tile_count(), y.tile_count());
                    for tile in 0..x.tile_count() {
                        for engine in 0..2 {
                            let x = x.descriptor(tile, engine, 0).unwrap();
                            let y = y.descriptor(tile, engine, 0).unwrap();
                            let (x, y) = (x.words(), y.words());
                            assert_eq!(x[10] ^ y[10], (12 ^ 9) << 24);
                            assert_eq!((x[164], y[164]), (0x77, 0));
                            for i in (0..WORDS).filter(|i| !matches!(i, 4..8 | 10 | 164)) {
                                assert_eq!(x[i], y[i], "{m} {k} {n} word {i}");
                            }
                        }
                    }
                }
            }
        }
    }
}

pub(super) fn only_the_bias_differs(x: &[u32], y: &[u32], [a, b]: [u8; 2]) {
    assert_eq!((x[164], y[164]), (u32::from(a | b << 4), 0x77));
    for i in (0..WORDS).filter(|&i| i != 164) {
        assert_eq!(x[i], y[i], "word {i}");
    }
}

/// `x` at `biases` against the same plan at biases of 7.
pub(super) fn same_walk(x: &Gemm, seven: &Gemm, biases: [u8; 2]) {
    assert_eq!(x.tile_count(), seven.tile_count());
    for tile in 0..x.tile_count() {
        for engine in 0..2 {
            let [x, y] = [x, seven].map(|g| g.descriptor(tile, engine, 0).unwrap());
            only_the_bias_differs(x.words(), y.words(), biases);
        }
    }
}

#[test]
fn long_and_split_walks_take_every_bias() {
    let bytes = |rows: u32, width: u32| u64::from(rows * width);
    let ab = |m: u32, k: u32, n: u32, ldb: u32, [x, y]: [u8; 2]| {
        let a = Fp8Matrix::new(A, bytes(m, k), k, x);
        (a, Fp8Matrix::new(B, bytes(n, k), ldb, y))
    };
    let narrow = |m, biases| {
        let (a, b) = ab(m, 512, 256, 256, biases);
        let c = Fp32Matrix::new(C, 4 * bytes(m, 256), 256);
        Fp32Gemm::fp8_143(m, 512, 256, Kn, a, b, c).unwrap()
    };
    let panel = |wide, biases, hold| {
        let (m, k, n) = (512, 1152, 2048);
        let (a, b) = ab(m, k, n, k, biases);
        if wide {
            let c = Fp32Matrix::new(C, 4 * bytes(m, n), n);
            let g = Fp32Gemm::fp8_143_panel_nk(m, k, n, a, b, c).unwrap();
            g.with_panel_walk(256, 1536, hold).unwrap().0
        } else {
            let c = Bf16Matrix::new(C, 2 * bytes(m, n), n);
            let g = Gemm::fp8_143_panel_nk(m, k, n, a, b, c).unwrap();
            g.with_panel_walk(256, 1536, hold).unwrap()
        }
    };
    let repeated = |biases| {
        let (a, b) = ab(16, 2560, 4224, 2560, biases);
        let c = Bf16Matrix::new(C, 2 * bytes(16, 4224), 4224);
        let g = Gemm::fp8_143_long_nk(16, 2560, 4224, a, b, c).unwrap();
        g.with_repeated_nk(2048).unwrap()
    };
    let all = [3, 7, 11, 15].map(|a| [3, 7, 11, 15].map(|b| [a, b]));
    for biases in all.into_iter().flatten() {
        for m in [272, 1024, 4096] {
            let split = |biases| narrow(m, biases).with_split_rows().unwrap().0;
            same_walk(&split(biases), &split([7; 2]), biases);
            if m > 272 {
                let looped = |biases| narrow(m, biases).with_split_loop(true).unwrap().0;
                same_walk(&looped(biases), &looped([7; 2]), biases);
            }
        }
        for (wide, hold) in [(false, false), (false, true), (true, false), (true, true)] {
            same_walk(
                &panel(wide, biases, hold),
                &panel(wide, [7; 2], hold),
                biases,
            );
        }
        same_walk(&repeated(biases), &repeated([7; 2]), biases);
    }
}

#[test]
fn fp8_row_plans_take_every_bias() {
    let all = [3, 7, 11, 15].map(|a| [3, 7, 11, 15].map(|b| [a, b]));
    for biases in all.into_iter().flatten().filter(|&b| b != [7, 7]) {
        for [m, k, n] in [[96, 128, 128], [1024, 512, 4096], [4096, 1024, 512]] {
            for fp32 in [false, true] {
                let low = fp8([m, k, n], fp32, biases, [0; 3], BASES).unwrap();
                let seven = dense([m, k, n], fp32).unwrap();
                let walks = |g: Gemm| {
                    let blocks = [128, 256, 512].map(|rows| g.with_row_block(rows));
                    blocks.into_iter().chain([g.with_row_loop()])
                };
                for (x, y) in walks(low).zip(walks(seven)) {
                    assert_eq!(x.is_some(), y.is_some());
                    let Some((x, y)) = x.zip(y) else { continue };
                    replay_plan(&x);
                    assert_eq!(x.tile_count(), y.tile_count());
                    for tile in 0..x.tile_count() {
                        for engine in 0..2 {
                            let [x, y] = [x, y].map(|g| g.descriptor(tile, engine, 0).unwrap());
                            only_the_bias_differs(x.words(), y.words(), biases);
                        }
                    }
                }
            }
        }
    }
}

// The FP8 panel walk that holds A has run on a device with this block.
#[test]
fn fp8_row_blocks_with_a_bf16_store_equal_the_panel_walk() {
    for m in [512, 1024] {
        for k in [128, 256, 512, 1024] {
            for n in [512, 1536, 4096] {
                let g = dense([m, k, n], false).unwrap();
                let block = g.with_row_block(512).unwrap();
                let bytes = |rows: u32, width: u32| u64::from(rows * width);
                let panel = Gemm::fp8_143_panel_nk(
                    m,
                    k,
                    n,
                    Fp8Matrix::new(A, bytes(m, k), k, 7),
                    Fp8Matrix::new(B, bytes(n, k), k, 7),
                    Bf16Matrix::new(C, 2 * bytes(m, n), n),
                )
                .unwrap()
                .with_panel_walk(512, n, true)
                .unwrap();
                assert_eq!(block.tile_count(), panel.tile_count());
                for tile in 0..block.tile_count() {
                    for engine in 0..2 {
                        assert_eq!(
                            block.descriptor(tile, engine, 0),
                            panel.descriptor(tile, engine, 0)
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn fp8_row_plans_refuse_other_shapes_and_views() {
    let rows = Err(LayoutError::Matrix(Error::Rows));
    let refused = |g: Plan| {
        let g = g.unwrap();
        assert!(
            [128, 256, 512]
                .iter()
                .all(|&h| g.with_row_block(h).is_none())
        );
        assert!(g.with_row_loop().is_none());
    };
    for fp32 in [false, true] {
        for biases in [[3, 8], [0, 7], [16, 15]] {
            let g = fp8([1024, 256, 512], fp32, biases, [0; 3], BASES);
            assert_eq!(g, Err(Error::Bias.into()));
        }
        // K above 1024 and column counts that BF16 does not take either.
        for (k, n) in [
            (1152, 512),
            (2048, 4096),
            (256, 64),
            (256, 384),
            (256, 640),
            (256, 4608),
        ] {
            refused(dense([1024, k, n], fp32));
            assert_eq!(dense([4096, k, n], fp32), rows);
        }
        for gap in [[128, 0, 0], [0, 64, 0], [0, 0, 128]] {
            let at = |m| fp8([m, 256, 512], fp32, [7; 2], gap, BASES);
            refused(at(1024));
            assert_eq!(at(4096), rows);
        }
        // The rows of B may lie whole lines apart.
        for gap in [128, 768] {
            let at = |m| fp8([m, 256, 512], fp32, [7; 2], [0, gap, 0], BASES);
            replay_plan(&at(1024).unwrap().with_row_loop().unwrap());
            replay_plan(&at(4096).unwrap());
        }
        for i in 0..3 {
            let mut bases = BASES;
            bases[i] += 64;
            let at = |m| fp8([m, 256, 512], fp32, [7; 2], [0; 3], bases);
            refused(at(1024));
            assert_eq!(at(4096), Err(Error::Address.into()));
            // SRAM may hold an operand of up to MAX_M rows.
            bases[i] = SRAM_BASE_ADDR;
            let at = |m| fp8([m, 256, 512], fp32, [7; 2], [0; 3], bases);
            assert!(at(1024).unwrap().with_row_loop().is_some());
            assert_eq!(at(4096), Err(Error::Address.into()));
        }
        for m in [2049, 2304, 8192 + 512, u32::MAX] {
            let at = Fp8Matrix::new(A, u64::MAX, 256, 7);
            let c = Bf16Matrix::new(C, u64::MAX, 512);
            assert_eq!(Gemm::fp8_143(m, 256, 512, Nk, at, at, c), rows, "{m}");
        }
        for m in [96, 512, 992, 1056, 2016] {
            assert!(
                dense([m, 256, 512], fp32)
                    .unwrap()
                    .with_row_loop()
                    .is_none()
            );
        }
        for m in [64, 100, 1000] {
            refused(dense([m, 256, 512], fp32));
        }
        for h in [0, 64, 384, 1024] {
            let g = dense([1024, 256, 512], fp32).unwrap();
            assert!(g.with_row_block(h).is_none());
        }
        // Pitches beyond the signed AGU fields stop in the constructor.
        for gap in [[1 << 23, 0, 0], [0, 1 << 19, 0], [0, 0, 1 << 23]] {
            let g = fp8([4096, 256, 512], fp32, [7; 2], gap, BASES);
            assert_eq!(g, Err(LayoutError::Overflow));
        }

        let looped = dense([4096, 256, 512], fp32)
            .unwrap()
            .with_row_loop()
            .unwrap();
        assert_eq!(looped.descriptor(1, 0, 0), Err(Error::Tile));
        assert_eq!(looped.descriptor(0, 2, 0), Err(Error::Engine));
        assert_eq!(looped.descriptor(0, 0, 1), Err(Error::Sob));
        assert_eq!(looped.with_b_address(B + 64), Err(Error::Address));
        assert_eq!(looped.with_b_address(C), Err(Error::Overlap));
        replay_plan(&looped.with_b_address(B + 128).unwrap());
    }
    // One byte short of each operand.
    for i in 0..3 {
        let mut bytes = [4096 * 256, 512 * 256, 4096 * 512 * 4];
        bytes[i] -= 1;
        let g = Fp32Gemm::fp8_143(
            4096,
            256,
            512,
            Nk,
            Fp8Matrix::new(A, bytes[0], 256, 7),
            Fp8Matrix::new(B, bytes[1], 256, 7),
            Fp32Matrix::new(C, bytes[2], 512),
        );
        assert_eq!(g.err(), Some(LayoutError::Capacity));
    }
    // K×N weights keep their own mappings.
    let kn = Fp32Gemm::fp8_143(
        1024,
        256,
        256,
        Kn,
        Fp8Matrix::new(A, 1024 * 256, 256, 7),
        Fp8Matrix::new(B, 256 * 256, 256, 7),
        Fp32Matrix::new(C, 1024 * 256 * 4, 256),
    )
    .unwrap();
    assert!(kn.with_row_block(512).is_none() && kn.with_row_loop().is_none());
}

#[test]
fn largest_fp8_row_plans_fit_the_signed_fields() {
    for fp32 in [false, true] {
        let g = dense([8192, 1024, 4096], fp32).unwrap();
        assert_eq!(g.tile_count(), 16);
        replay_plan(&g);
        replay_plan(&g.with_row_loop().unwrap());
    }
}
