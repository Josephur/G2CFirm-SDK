// SPDX-License-Identifier: MIT OR Apache-2.0
//! Taller row-blocked plans and hardware row loops. Every descriptor is
//! replayed field by field, independent of the encoder.
extern crate std;

use super::replay::{self, KERNEL, Lines, REPEAT, associated, check_fields, loop_count};
use super::*;
use BLayout::{Kn, Nk};

const TALL: [u32; 4] = [2560, 3072, 6144, 8192];

fn bf(address: u64, rows: u32, stride: u32) -> Bf16Matrix {
    Bf16Matrix::new(address, u64::from(rows) * u64::from(stride) * 2, stride)
}

fn f32m(address: u64, rows: u32, stride: u32) -> Fp32Matrix {
    Fp32Matrix::new(address, u64::from(rows) * u64::from(stride) * 4, stride)
}

/// Dense BF16 A with N×K B and a BF16 or FP32 store.
fn wide(m: u32, k: u32, n: u32, fp32: bool) -> Result<Gemm, LayoutError> {
    if fp32 {
        Fp32Gemm::new(m, k, n, Nk, bf(A, m, k), bf(B, n, k), f32m(C, m, n)).map(|g| g.0)
    } else {
        Gemm::bf16_nk(m, k, n, bf(A, m, k), bf(B, n, k), bf(C, m, n))
    }
}

/// Dense BF16 or FP8-143 A with K×N B, N = 256 and an FP32 store.
fn narrow(m: u32, k: u32, byte: bool) -> Result<Fp32Gemm, LayoutError> {
    let (n, c) = (256, f32m(C, m, 256));
    if byte {
        Fp32Gemm::fp8_143(
            m,
            k,
            n,
            Kn,
            Fp8Matrix::new(A, u64::from(m * k), k, 7),
            Fp8Matrix::new(B, u64::from(k * n), n, 7),
            c,
        )
    } else {
        Fp32Gemm::new(m, k, n, Kn, bf(A, m, k), bf(B, k, n), c)
    }
}

/// Replay every tile on both engines. Each engine reads exactly the A rows
/// whose C rows it writes in the same unmasked loop step. Returns the
/// number of distinct row steps per engine.
fn replay_plan(g: &Gemm) -> u32 {
    let [m, _, n] = g.dimensions();
    let [lda, _, ldc] = g.row_strides();
    let in_bytes = u64::from(g.input().bytes());
    let out_bytes = u64::from(g.layout.c_bytes());
    let [(a, a_len), (b, _), (c, c_len)] = g.matrix_spans();
    let mut lines = Lines::new(m, n);
    let mut steps = 0;
    for tile in 0..g.tile_count() {
        for engine in 0..2 {
            let desc = g.descriptor(tile, engine, 0).unwrap();
            let d = desc.words();
            check_fields(d);
            assert_eq!(address(d, 6), b);
            // One completion per engine, after every loop.
            assert_eq!(&d[80..85], &[0x0001_bf7f, 0, 0x8000_0001, 0, 0x8000_0001]);
            let row_bytes = |base, first, pitch: u64, bytes: u64| {
                let offset = base - first;
                assert_eq!(offset % (pitch * bytes), 0);
                (offset / (pitch * bytes)) as u32
            };
            let first_a = row_bytes(address(d, 4), a, lda.into(), in_bytes);
            let first_c = row_bytes(address(d, 2), c, ldc.into(), out_bytes);
            let r = replay::rows(d, [lda, ldc], [first_a, first_c], n, &mut lines);
            assert_eq!(r.a, r.c, "tile {tile} engine {engine}");
            let last = r.c.last().unwrap().1;
            assert!(u64::from(last + 1) * u64::from(ldc) * out_bytes <= c_len);
            assert!(u64::from(r.a.last().unwrap().1 + 1) * u64::from(lda) * in_bytes <= a_len);
            let mut keys: std::vec::Vec<_> = r.c.iter().map(|(it, _)| *it).collect();
            keys.dedup();
            steps = keys.len() as u32;
        }
    }
    assert!(lines.full(m), "every output line once");
    assert_eq!(g.descriptor(g.tile_count(), 0, 0), Err(Error::Tile));
    steps
}

#[test]
fn row_loops_cover_each_row_once_and_read_matching_a_rows() {
    for m in [1024, 1536, 2048, 2560, 4096, 8192] {
        for (k, n) in [(128, 512), (256, 4096), (1024, 1536)] {
            for fp32 in [false, true] {
                let plain = wide(m, k, n, fp32).unwrap();
                let block = plain.with_row_block(512).unwrap();
                let looped = plain.with_row_loop().unwrap();
                assert_eq!(block.with_row_loop(), Some(looped));
                assert_eq!(looped.tile_count(), 1);
                let steps = m / 512;
                assert_eq!(replay_plan(&looped), steps);
                for engine in 0..2 {
                    let desc = looped.descriptor(0, engine, 0).unwrap();
                    let d = desc.words();
                    assert_eq!(loop_count(d, 2), steps);
                    // A and C advance with the row loop, B is reused.
                    assert_eq!(associated(d, 2), [2, 5, 2]);
                    assert_eq!(d[8] >> 8 & 0x3f, 0);
                    assert_eq!(d[REPEAT] >> 8 & 0xff, 0);
                    // Apart from the stack bounds, the loop count and loop 2
                    // dimensions, this is the first 512-row block.
                    let first = block.descriptor(0, engine, 0).unwrap();
                    for (i, (x, y)) in d.iter().zip(first.words()).enumerate() {
                        let stacked = [16, 17, 18, 22, 23, 26, 27, 30, 31]
                            .iter()
                            .any(|&f| i == f || i == f + 44);
                        assert!(
                            x == y || stacked || i == KERNEL || i == KERNEL + 2,
                            "word {i}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn split_loops_give_each_engine_one_half_and_can_hold_b() {
    for m in [1024, 1536, 2048, 2560, 4096, 8192] {
        for k in [256, 512, 2048, 4096] {
            for byte in [false, true] {
                let plain = narrow(m, k, byte).unwrap();
                let split = plain.with_split_rows().unwrap();
                let bytes = if byte { 1 } else { 2 };
                let steps = m / 512;
                for keep in [false, true] {
                    let Some(looped) = plain.with_split_loop(keep) else {
                        assert!(keep && k * bytes > 4096);
                        continue;
                    };
                    assert!(!keep || k * bytes <= 4096);
                    assert_eq!(split.with_split_loop(keep), Some(looped));
                    assert_eq!(looped.tile_count(), 1);
                    assert!(!looped.splits_rows());
                    assert_eq!(replay_plan(&looped.0), steps);
                    for engine in 0..2 {
                        let desc = looped.descriptor(0, engine, 0).unwrap();
                        let d = desc.words();
                        let half = u64::from(engine * m / 2);
                        assert_eq!(address(d, 2), C + half * 256 * 4);
                        assert_eq!(address(d, 4), A + half * u64::from(k * bytes));
                        assert_eq!(loop_count(d, 0), steps);
                        assert_eq!(associated(d, 0), [1, 5, 1]);
                        let hold = d[8] >> 8 & 1 == 1;
                        assert_eq!(hold, keep);
                        assert_eq!(d[REPEAT] & 0xff, 0);
                        assert_eq!(d[REPEAT] >> 8 & 0xff, if keep { steps - 1 } else { 0 });
                    }
                }
            }
        }
    }
}

#[test]
fn taller_plans_issue_whole_512_row_blocks() {
    for m in TALL {
        for fp32 in [false, true] {
            for (k, n) in [(256, 4096), (1024, 512)] {
                let g = wide(m, k, n, fp32).unwrap();
                assert_eq!(g.tile_count(), m / 512);
                assert_eq!(g.with_row_block(512), Some(g));
                for rows in [128, 256] {
                    assert!(g.with_row_block(rows).is_none());
                }
                assert!(g.with_tall_nk().is_none());
                assert_eq!(replay_plan(&g), 1);
            }
        }
        for byte in [false, true] {
            for k in [256, 4096] {
                let g = narrow(m, k, byte).unwrap();
                assert!(g.splits_rows());
                assert_eq!(g.tile_count(), m / 512);
                assert_eq!(g.row_tile_count(), m / 512);
                assert!(g.with_tall_rows().is_none());
                assert!(g.with_row_block(512).is_none());
                assert_eq!(replay_plan(&g.0), 1);
            }
        }
    }
}

#[test]
fn taller_and_looped_plans_reject_unqualified_inputs() {
    let rows = Err(LayoutError::Matrix(Error::Rows));
    let address_error = Err(LayoutError::Matrix(Error::Address));
    for m in [2049, 2304, 2816, 7680 + 256, 8192 + 512, 16384, u32::MAX] {
        assert_eq!(wide(m, 256, 512, false), rows, "{m}");
        assert_eq!(wide(m, 256, 512, true), rows, "{m}");
        assert_eq!(narrow(m, 256, false).err(), Some(Error::Rows.into()), "{m}");
    }
    let m = 4096;
    // Only the two row mappings may exceed MAX_M.
    assert_eq!(
        Gemm::bf16(m, 256, 512, bf(A, m, 256), bf(B, 256, 512), bf(C, m, 512)),
        rows
    );
    for layout in [Kn, Nk] {
        let b_rows = if layout == Kn { 256 } else { 512 };
        let ldb = if layout == Kn { 512 } else { 256 };
        let fp8 = |bias| Fp8Matrix::new(A, u64::from(m * 256), 256, bias);
        let b8 = Fp8Matrix::new(B, u64::from(b_rows * ldb), ldb, 7);
        // FP8 row blocks take every exponent bias.
        for bias in [3, 7, 11, 15] {
            let g = Gemm::fp8_143(m, 256, 512, layout, fp8(bias), b8, bf(C, m, 512));
            if layout == Nk {
                assert_eq!(g.unwrap().tile_count(), m / 512);
            } else {
                assert_eq!(g, rows);
            }
        }
    }
    assert_eq!(
        Fp32Gemm::new(
            m,
            256,
            512,
            Kn,
            bf(A, m, 256),
            bf(B, 256, 512),
            f32m(C, m, 512)
        )
        .err(),
        Some(Error::Rows.into())
    );
    assert_eq!(
        Fp32Gemm::new(
            m,
            1152,
            512,
            Nk,
            bf(A, m, 1152),
            bf(B, 512, 1152),
            f32m(C, m, 512)
        )
        .err(),
        Some(Error::Rows.into())
    );
    assert_eq!(
        Fp32Gemm::fp8_143(
            m,
            256,
            256,
            Kn,
            Fp8Matrix::new(A, u64::from(m * 256), 256, 3),
            Fp8Matrix::new(B, 256 * 256, 256, 7),
            f32m(C, m, 256)
        )
        .map(|g| g.splits_rows()),
        Ok(true)
    );
    assert_eq!(Gemm::new(m, Input::Bf16, A, B, C), Err(Error::Rows));
    assert_eq!(Gemm::contiguous(m, 512, 1024, FP8, A, B, C), rows);
    assert_eq!(
        Gemm::bf16_long_nk(
            m,
            4096,
            512,
            bf(A, m, 4096),
            bf(B, 512, 4096),
            bf(C, m, 512)
        ),
        rows
    );
    // Padded rows, SRAM and misaligned bases stay ordinary-only.
    assert_eq!(
        Gemm::bf16_nk(m, 256, 512, bf(A, m, 384), bf(B, 512, 256), bf(C, m, 512)),
        rows
    );
    let hot = SRAM_BASE_ADDR;
    assert_eq!(wide_at(m, hot, C), address_error);
    assert_eq!(wide_at(m, A + 64, C), address_error);
    assert_eq!(wide_at(m, A, C + 64), address_error);
    assert!(wide_at(m, A, C).is_ok());

    // Row loops need the 512-row block geometry and 1024..=8192 rows.
    for m in [96, 512, 992, 1056, 1600, 2016] {
        let g = wide(m, 256, 512, false).unwrap();
        assert!(g.with_row_loop().is_none(), "{m}");
    }
    let dense = Gemm::bf16_nk(
        1024,
        256,
        512,
        bf(A, 1024, 256),
        bf(B, 512, 256),
        bf(C, 1024, 512),
    )
    .unwrap();
    assert!(dense.with_row_loop().is_some());
    for g in [
        Fp32Gemm::new(
            1024,
            1152,
            512,
            Nk,
            bf(A, 1024, 1152),
            bf(B, 512, 1152),
            f32m(C, 1024, 512),
        ),
        Fp32Gemm::new(
            1024,
            256,
            4608,
            Nk,
            bf(A, 1024, 256),
            bf(B, 4608, 256),
            f32m(C, 1024, 4608),
        ),
        Fp32Gemm::new(
            1024,
            256,
            512,
            Nk,
            bf(A, 1024, 384),
            bf(B, 512, 256),
            f32m(C, 1024, 512),
        ),
        Fp32Gemm::new(
            1024,
            256,
            512,
            Kn,
            bf(A, 1024, 256),
            bf(B, 256, 512),
            f32m(C, 1024, 512),
        ),
        Fp32Gemm::new(
            1024,
            256,
            512,
            Nk,
            bf(hot + 64, 1024, 256),
            bf(B, 512, 256),
            f32m(C, 1024, 512),
        ),
    ] {
        assert!(g.unwrap().with_row_loop().is_none());
    }
    // Line-aligned device SRAM may hold any operand of a row loop.
    let end = hot + SRAM_SIZE;
    for (a, c) in [(hot, C), (A, hot), (A, end - 1024 * 512 * 4)] {
        let g = Fp32Gemm::new(
            1024,
            256,
            512,
            Nk,
            bf(a, 1024, 256),
            bf(B, 512, 256),
            f32m(c, 1024, 512),
        );
        assert_eq!(g.unwrap().with_row_loop().map(|g| g.tile_count()), Some(1));
    }
    let fp8_nk = Gemm::fp8_143(
        1024,
        256,
        512,
        Nk,
        Fp8Matrix::new(A, 1024 * 256, 256, 7),
        Fp8Matrix::new(B, 512 * 256, 256, 7),
        bf(C, 1024, 512),
    )
    .unwrap();
    assert_eq!(fp8_nk.with_row_loop().map(|g| g.tile_count()), Some(1));

    // Split loops need the split geometry, whole 512-row steps and a
    // B footprint of at most 4096 bytes per row to hold B.
    for m in [512, 1040, 1552, 2032] {
        assert!(
            narrow(m, 256, false)
                .unwrap()
                .with_split_loop(false)
                .is_none(),
            "{m}"
        );
    }
    assert!(
        narrow(1024, 4096, false)
            .unwrap()
            .with_split_loop(true)
            .is_none()
    );
    assert!(
        narrow(1024, 4096, false)
            .unwrap()
            .with_split_loop(false)
            .is_some()
    );
    assert!(
        narrow(1024, 4096, true)
            .unwrap()
            .with_split_loop(true)
            .is_some()
    );
    // Both FP8 inputs may stay in line-aligned SRAM.
    let sram = |a: u64, b: u64| {
        Fp32Gemm::fp8_143(
            1536,
            4096,
            256,
            Kn,
            Fp8Matrix::new(a, 1536 * 4096, 4096, 7),
            Fp8Matrix::new(b, 4096 * 256, 256, 7),
            f32m(C, 1536, 256),
        )
        .unwrap()
        .with_split_loop(true)
    };
    let hot = SRAM_BASE_ADDR;
    let held = sram(hot, hot + 1536 * 4096).unwrap();
    assert_eq!(held.tile_count(), 1);
    assert_eq!(replay_plan(&held.0), 3);
    assert!(sram(hot + 64, B).is_none());
    assert!(sram(A, hot + 64).is_none());
    let wide_b = Fp32Gemm::new(
        1024,
        256,
        512,
        Kn,
        bf(A, 1024, 256),
        bf(B, 256, 512),
        f32m(C, 1024, 512),
    );
    assert!(wide_b.unwrap().with_split_loop(false).is_none());
    let nk = Fp32Gemm::new(
        1024,
        256,
        256,
        Nk,
        bf(A, 1024, 256),
        bf(B, 256, 256),
        f32m(C, 1024, 256),
    );
    assert!(nk.unwrap().with_split_loop(false).is_none());
    let biased = Fp32Gemm::fp8_143(
        1024,
        256,
        256,
        Kn,
        Fp8Matrix::new(A, 1024 * 256, 256, 3),
        Fp8Matrix::new(B, 256 * 256, 256, 7),
        f32m(C, 1024, 256),
    );
    assert!(biased.unwrap().with_split_loop(false).is_some());
    let unaligned = Fp32Gemm::new(
        1024,
        256,
        256,
        Kn,
        bf(A, 1024, 256),
        bf(B, 256, 256),
        f32m(C + 64, 1024, 256),
    );
    assert!(unaligned.unwrap().with_split_loop(false).is_none());

    // Loops keep the descriptor contract of every other plan.
    let looped = narrow(2048, 512, true)
        .unwrap()
        .with_split_loop(true)
        .unwrap();
    assert_eq!(looped.descriptor(1, 0, 0), Err(Error::Tile));
    assert_eq!(looped.descriptor(0, 2, 0), Err(Error::Engine));
    assert_eq!(looped.descriptor(0, 0, 1), Err(Error::Sob));
    assert_eq!(looped.with_b_address(B + 64), Err(Error::Address));
    let moved = looped.with_b_address(B + (64 << 20)).unwrap();
    assert_eq!(
        address(moved.descriptor(0, 1, 0).unwrap().words(), 6),
        B + (64 << 20)
    );
}

fn wide_at(m: u32, a: u64, c: u64) -> Result<Gemm, LayoutError> {
    Gemm::bf16_nk(m, 256, 512, bf(a, m, 256), bf(B, 512, 256), bf(c, m, 512))
}

// The largest accepted products keep every signed field and eight-bit
// counter in range. Panels and dense FP32 batches are included.
#[test]
fn accepted_extremes_fit_signed_fields_and_loop_counters() {
    let mut plans = std::vec::Vec::new();
    for fp32 in [false, true] {
        let g = wide(8192, 1024, 4096, fp32).unwrap();
        plans.push(g.with_row_loop().unwrap());
        plans.push(g);
    }
    for byte in [false, true] {
        let g = narrow(8192, 4096, byte).unwrap();
        plans.push(g.with_split_loop(byte).unwrap().0);
        plans.push(g.0);
    }
    let n = 32768;
    let bf16 = Gemm::bf16_panel_nk(
        1024,
        32768,
        n,
        bf(A, 1024, 32768),
        bf(B, n, 32768),
        bf(C, 1024, n),
    )
    .unwrap();
    let fp8 = Gemm::fp8_143_panel_nk(
        1024,
        5120,
        n,
        Fp8Matrix::new(A, 1024 * 5120, 5120, 7),
        Fp8Matrix::new(B, u64::from(n) * 5120, 5120, 7),
        bf(C, 1024, n),
    )
    .unwrap();
    for (g, hold) in [(bf16, false), (fp8, true)] {
        for height in [256, 512] {
            let p = g.with_panel_walk(height, n, hold).unwrap();
            assert_eq!(p.tile_count(), 1024 / height);
            for engine in 0..2 {
                let desc = p.descriptor(0, engine, 0).unwrap();
                let walks = n / if height == 512 { 256 } else { 512 };
                assert_eq!(loop_count(desc.words(), 1), walks);
                assert_eq!(
                    desc.words()[REPEAT] & 0xff,
                    if hold { walks - 1 } else { 0 }
                );
            }
            plans.push(p);
        }
    }
    for g in plans {
        for tile in [0, g.tile_count() - 1] {
            for engine in 0..2 {
                check_fields(g.descriptor(tile, engine, 0).unwrap().words());
            }
        }
    }
    for [m, k, n] in (0..8).map(|bits| core::array::from_fn(|i| 64 << ((bits >> i) & 1))) {
        for layout in [Kn, Nk] {
            let ldb = if layout == Nk { k } else { n };
            let view = |address, elements: u32, stride| {
                Fp32Matrix::new(address, 4 * u64::from(elements) * 1024, stride)
            };
            let g = DenseF32Batch::new(
                1024,
                [m, k, n],
                layout,
                view(A, m * k, k),
                view(B, k * n, ldb),
                view(C, m * n, n),
            )
            .unwrap();
            let lanes = if m == 64 && n == 64 { 8 } else { 4 };
            for engine in 0..2 {
                let desc = g.descriptor(0, engine, 0).unwrap();
                check_fields(desc.words());
                assert_eq!(desc.words()[KERNEL], (1024 / lanes - 1) << 16);
            }
        }
    }
}

/// Replay a B-stationary plan across all tiles and both engines.
/// Checks every C line written once, Loop 0/1 structure, SB repeat
/// registers, A row coverage per output step, and that every active B line
/// is read ONLY ONCE across the entire M walk (B-stationary SB reuse).
fn replay_b_stationary(g: &Gemm, band: u32, width: u32) {
    let [m, k, n] = g.dimensions();
    let [lda, ldb, ldc] = g.row_strides();
    let nk = g.b_layout() == Nk;
    let in_bytes = g.input().bytes();
    let out_bytes = g.layout.c_bytes();
    let line = 128 / in_bytes;
    let [(a, a_len), (b, b_len), (c, c_len)] = g.matrix_spans();
    assert!(g.is_b_stationary() && g.requires_stock_tiling());
    assert_eq!(g.tile_count(), n.div_ceil(width));
    assert_eq!(g.layout.tile_shape(m), (m, width));

    let m_steps = m / band;
    let split = match band {
        128 => 1,
        256 => 2,
        512 => 4,
        _ => unreachable!(),
    };
    let mut lines = Lines::new(m, n);
    let c_lines = (n / 128) as usize;
    let (b_outer, b_inner) = if nk { (n, 1) } else { (k, n / line) };
    let mut b_seen = [
        std::vec![0u32; (b_outer * b_inner) as usize],
        std::vec![0u32; (b_outer * b_inner) as usize],
    ];

    for tile in 0..g.tile_count() {
        let first_col = tile * width;
        let cols = (n - first_col).min(width);
        let planes = if split != 4 && cols <= N / split / 2 {
            2
        } else {
            1
        };
        let n_step = N / split / planes;
        let n_steps = cols.div_ceil(n_step);

        for engine in 0..2 {
            let desc = g.descriptor(tile, engine, 0).unwrap();
            let d = desc.words();
            check_fields(d);
            assert_eq!(address(d, 4), a);
            let b_shift = u64::from(first_col) * u64::from(if nk { ldb } else { 1 }) * u64::from(in_bytes);
            assert_eq!(address(d, 6), b + b_shift);
            assert_eq!(address(d, 2), c + u64::from(first_col) * u64::from(out_bytes));
            assert_eq!(&d[80..85], &[0x0001_bf7f, 0, 0x8000_0001, 0, 0x8000_0001]);

            assert_eq!(loop_count(d, 0), m_steps);
            assert_eq!(loop_count(d, 1), n_steps);
            assert_eq!(associated(d, 0), [1, 5, 1]);
            assert_eq!(associated(d, 1), [5, u32::from(nk), 0]);
            // AGU B masks Loop 0 (M) and replays B from SB across all m_steps.
            assert_eq!(d[8] >> 8 & 0x3f, 1);
            assert_eq!(d[REPEAT] & 0xff, 0);
            assert_eq!(d[REPEAT] >> 8 & 0xff, m_steps - 1);

            // Track C writes shifted back into full-matrix column space.
            let mut active_cols = std::vec![false; c_lines];
            let mut c_steps = std::vec::Vec::new();
            replay::c_writes(d, |w| {
                assert_eq!(w.flat % u64::from(ldc), 0);
                assert!(w.column.is_multiple_of(128) && w.column < cols);
                let row = (w.flat / u64::from(ldc)) as u32;
                let global_col = first_col + w.column;
                assert!(row < m && global_col + 128 <= n);
                let byte_end =
                    (u64::from(row) * u64::from(ldc) + u64::from(global_col) + 128)
                        * u64::from(out_bytes);
                assert!(byte_end <= c_len);
                let _ = &mut lines; // checked via shifted replay below
                active_cols[global_col as usize / 128] = true;
                c_steps.push((w.iteration, row));
            });
            c_steps.sort_unstable();
            c_steps.dedup();

            // Shared replay::rows verifies every 128-col output line is written once.
            let mut shifted = *d;
            for port in [137, 142, 147, 152] {
                shifted[port] += first_col;
            }
            shifted[58] += first_col;
            let r = replay::rows(&shifted, [lda, ldc], [0, 0], n, &mut lines);
            assert!(r.c.iter().all(|c| r.a.contains(c)));
            if let Some(&(_, last_a)) = r.a.last() {
                assert!(u64::from(last_a + 1) * u64::from(lda) * u64::from(in_bytes) <= a_len);
            }

            // B is read ONCE per active B line per engine across the entire M walk.
            replay::b_reads(d, |r| {
                assert_eq!(r.flat % u64::from(ldb), 0);
                let local_row = (r.flat / u64::from(ldb)) as u32;
                let byte_end = b_shift
                    + (u64::from(local_row) * u64::from(ldb) + u64::from(r.column) + u64::from(line))
                        * u64::from(in_bytes);
                assert!(byte_end <= b_len);
                if nk {
                    let global_row = first_col + local_row;
                    assert!(global_row < n && r.column == 0);
                    b_seen[engine as usize][global_row as usize] += 1;
                } else {
                    let global_col = first_col + r.column;
                    assert!(local_row < k && global_col < n && global_col.is_multiple_of(line));
                    b_seen[engine as usize][(local_row * b_inner + global_col / line) as usize] += 1;
                }
            });
        }
    }
    assert!(lines.full(m), "every output line written once");
    // No engine may read any B line more than once across all `m_steps` M steps.
    // For band == 512 (split rows), both engines read every B line once;
    // for band in {128, 256} (split columns), exactly one engine reads each B line.
    let expected_total = if band == 512 { 2 } else { 1 };
    for (&c0, &c1) in b_seen[0].iter().zip(&b_seen[1]) {
        assert!(
            c0 <= 1 && c1 <= 1 && c0 + c1 == expected_total,
            "band={band} m_steps={m_steps}: engine B reads ({c0}, {c1}), expected total {expected_total}"
        );
    }
    assert_eq!(g.descriptor(g.tile_count(), 0, 0), Err(Error::Tile));
}

#[test]
fn b_stationary_full_m_walks_cover_all_rows_and_read_b_once() {
    let make = |m, k, n, layout, fp8, fp32, pad_b: u32, bases: [u64; 3]| -> Gemm {
        let b_rows = if layout == Nk { n } else { k };
        let b_width = if layout == Nk { k } else { n };
        let ldb = b_width + pad_b;
        let [a_addr, b_addr, c_addr] = bases;
        match (fp8, fp32) {
            (false, false) => Gemm::bf16_b_stationary(
                m,
                k,
                n,
                layout,
                bf(a_addr, m, k),
                bf(b_addr, b_rows, ldb),
                bf(c_addr, m, n),
            )
            .unwrap(),
            (false, true) => Fp32Gemm::bf16_b_stationary(
                m,
                k,
                n,
                layout,
                bf(a_addr, m, k),
                bf(b_addr, b_rows, ldb),
                f32m(c_addr, m, n),
            )
            .unwrap()
            .0,
            (true, false) => Gemm::fp8_143_b_stationary(
                m,
                k,
                n,
                layout,
                Fp8Matrix::new(a_addr, u64::from(m) * u64::from(k), k, 3),
                Fp8Matrix::new(b_addr, u64::from(b_rows) * u64::from(ldb), ldb, 15),
                bf(c_addr, m, n),
            )
            .unwrap(),
            (true, true) => Fp32Gemm::fp8_143_b_stationary(
                m,
                k,
                n,
                layout,
                Fp8Matrix::new(a_addr, u64::from(m) * u64::from(k), k, 11),
                Fp8Matrix::new(b_addr, u64::from(b_rows) * u64::from(ldb), ldb, 7),
                f32m(c_addr, m, n),
            )
            .unwrap()
            .0,
        }
    };

    for (m, k, n, band, width) in [
        (512, 256, 128, 128, 1024),
        (512, 256, 384, 128, 1024),
        (1024, 512, 768, 256, 1024),
        (1024, 1024, 1536, 512, 512),
        (2048, 1024, 2688, 256, 1024),
        (2048, 2688, 1024, 128, 1024),
        (4096, 1024, 1536, 512, 1024),
        (4096, 2048, 2688, 256, 3072),
        (8192, 512, 1024, 512, 1024),
    ] {
        for layout in [Kn, Nk] {
            for fp8 in [false, true] {
                for fp32 in [false, true] {
                    let g = make(m, k, n, layout, fp8, fp32, 0, [A, B, C])
                        .with_b_stationary_walk(band, width)
                        .unwrap();
                    replay_b_stationary(&g, band, width);
                }
            }
        }
    }

    // BF16 handles K up to 2752 (step 64) and FP8 handles K up to 5504 (step 128),
    // both fitting within MAX_SB_LINES = 2768 cache lines per B port, including strided B.
    let bf16_max_k = make(2048, 2752, 1024, Kn, false, false, 64, [A, B, C])
        .with_b_stationary_walk(128, 1024)
        .unwrap();
    replay_b_stationary(&bf16_max_k, 128, 1024);
    let fp8_max_k = make(2048, 5504, 1024, Nk, true, true, 128, [A, B, C])
        .with_b_stationary_walk(256, 1024)
        .unwrap();
    replay_b_stationary(&fp8_max_k, 256, 1024);

    // Opt-in from an ordinary Gemm / Fp32Gemm produces identical descriptors.
    let plain = Fp32Gemm::new(
        1024,
        512,
        1536,
        Kn,
        bf(A, 1024, 512),
        bf(B, 512, 1536),
        f32m(C, 1024, 1536),
    )
    .unwrap();
    assert!(!plain.is_b_stationary());
    let walked = plain.with_b_stationary_walk(256, 1024).unwrap();
    let direct = Fp32Gemm::bf16_b_stationary(
        1024,
        512,
        1536,
        Kn,
        bf(A, 1024, 512),
        bf(B, 512, 1536),
        f32m(C, 1024, 1536),
    )
    .unwrap()
    .with_b_stationary_walk(256, 1024)
    .unwrap();
    assert_eq!(walked, direct);
    assert_eq!(walked.tile_shape(), [1024, 1024]);
    assert_eq!(walked.row_tile_count(), 1);
    replay_b_stationary(&walked.0, 256, 1024);

    // SRAM operands (A, B, C) and with_b_address rebind to SRAM/HBM.
    let hot = SRAM_BASE_ADDR;
    let a_bytes = 1024 * 256 * 2u64;
    let b_bytes = 256 * 512 * 2u64;
    let sram_g = make(
        1024,
        256,
        512,
        Kn,
        false,
        false,
        0,
        [hot, hot + a_bytes, hot + a_bytes + b_bytes],
    )
    .with_b_stationary_walk(256, 512)
    .unwrap();
    replay_b_stationary(&sram_g, 256, 512);
    let moved_b = sram_g.with_b_address(B).unwrap();
    assert_eq!(address(moved_b.descriptor(0, 0, 0).unwrap().words(), 6), B);
    let back_to_sram = moved_b.with_b_address(hot + a_bytes).unwrap();
    assert_eq!(
        address(back_to_sram.descriptor(0, 0, 0).unwrap().words(), 6),
        hot + a_bytes
    );
    assert_eq!(sram_g.with_b_address(B + 64), Err(Error::Address));
    assert_eq!(sram_g.with_b_address(hot + a_bytes + b_bytes), Err(Error::Overlap));
}

#[test]
fn b_stationary_enforces_scratch_reuse_and_geometry_bounds() {
    // Scratch capacity ceiling (MAX_SB_LINES = 2768 cache lines per B port):
    // BF16 max K = 2752 (2752 lines); K = 2816 (2816 lines) refused.
    assert!(
        Gemm::bf16_b_stationary(
            1024,
            2752,
            512,
            Kn,
            bf(A, 1024, 2752),
            bf(B, 2752, 512),
            bf(C, 1024, 512),
        )
        .is_ok()
    );
    assert_eq!(
        Gemm::bf16_b_stationary(
            1024,
            2816,
            512,
            Kn,
            bf(A, 1024, 2816),
            bf(B, 2816, 512),
            bf(C, 1024, 512),
        ),
        Err(LayoutError::Reduction)
    );
    // FP8 max K = 5504 (2752 lines); K = 5632 (2816 lines) refused.
    assert!(
        Gemm::fp8_143_b_stationary(
            1024,
            5504,
            512,
            Nk,
            Fp8Matrix::new(A, 1024 * 5504, 5504, 7),
            Fp8Matrix::new(B, 512 * 5504, 5504, 7),
            bf(C, 1024, 512),
        )
        .is_ok()
    );
    assert_eq!(
        Gemm::fp8_143_b_stationary(
            1024,
            5632,
            512,
            Nk,
            Fp8Matrix::new(A, 1024 * 5632, 5632, 7),
            Fp8Matrix::new(B, 512 * 5632, 5632, 7),
            bf(C, 1024, 512),
        ),
        Err(LayoutError::Reduction)
    );

    // Hardware SB repeat ceiling (MAX_SB_REUSE = 240 => max 241 M steps):
    let max_m_128 = (MAX_SB_REUSE + 1) * 128; // 30_848
    let g_max_128 = Gemm::bf16_b_stationary(
        max_m_128,
        128,
        1024,
        Kn,
        bf(A, max_m_128, 128),
        bf(B, 128, 1024),
        bf(C, max_m_128, 1024),
    )
    .unwrap()
    .with_b_stationary_walk(128, 1024)
    .unwrap();
    for engine in 0..2 {
        let desc = g_max_128.descriptor(0, engine, 0).unwrap();
        check_fields(desc.words());
        assert_eq!(desc.words()[REPEAT] >> 8 & 0xff, MAX_SB_REUSE);
    }
    // 242 steps of band=128 is rejected, though band=256 (121 steps) fits.
    let over_128 = (MAX_SB_REUSE + 2) * 128;
    let g_over_128 = Gemm::bf16_b_stationary(
        over_128,
        128,
        1024,
        Kn,
        bf(A, over_128, 128),
        bf(B, 128, 1024),
        bf(C, over_128, 1024),
    )
    .unwrap();
    assert!(g_over_128.with_b_stationary_walk(128, 1024).is_none());
    assert!(g_over_128.with_b_stationary_walk(256, 1024).is_some());

    // Beyond 241 * 512 rows, no band fits MAX_SB_REUSE.
    let over_512 = (MAX_SB_REUSE + 2) * 512;
    assert_eq!(
        Gemm::bf16_b_stationary(
            over_512,
            128,
            256,
            Kn,
            bf(A, over_512, 128),
            bf(B, 128, 256),
            bf(C, over_512, 256),
        ),
        Err(Error::Rows.into())
    );

    // Invalid M, K, N, stride, alignment, overlap, capacity, band, and width.
    for bad_m in [0, 64, 128, 192, 300] {
        assert_eq!(
            Gemm::bf16_b_stationary(
                bad_m,
                128,
                256,
                Kn,
                bf(A, bad_m.max(1), 128),
                bf(B, 128, 256),
                bf(C, bad_m.max(1), 256),
            ),
            Err(Error::Rows.into()),
            "M={bad_m}"
        );
    }
    for bad_k in [0, 32, 96, 2816] {
        assert_eq!(
            Gemm::bf16_b_stationary(
                512,
                bad_k,
                256,
                Kn,
                bf(A, 512, bad_k.max(1)),
                bf(B, bad_k.max(1), 256),
                bf(C, 512, 256),
            ),
            Err(LayoutError::Reduction),
            "K={bad_k}"
        );
    }
    for bad_n in [0, 64, 192, 300] {
        assert_eq!(
            Gemm::bf16_b_stationary(
                512,
                128,
                bad_n,
                Kn,
                bf(A, 512, 128),
                bf(B, 128, bad_n.max(1)),
                bf(C, 512, bad_n.max(1)),
            ),
            Err(LayoutError::Columns),
            "N={bad_n}"
        );
    }
    // Pitched A/C or unaligned B stride.
    assert_eq!(
        Gemm::bf16_b_stationary(512, 128, 256, Kn, bf(A, 512, 256), bf(B, 128, 256), bf(C, 512, 256)),
        Err(LayoutError::Stride)
    );
    assert_eq!(
        Gemm::bf16_b_stationary(512, 128, 256, Kn, bf(A, 512, 128), bf(B, 128, 256), bf(C, 512, 384)),
        Err(LayoutError::Stride)
    );
    assert_eq!(
        Gemm::bf16_b_stationary(512, 128, 256, Kn, bf(A, 512, 128), bf(B, 128, 288), bf(C, 512, 256)),
        Err(LayoutError::Stride)
    );
    // Misaligned base, SRAM overflow, capacity, overlap, bad FP8 bias.
    assert_eq!(
        Gemm::bf16_b_stationary(512, 128, 256, Kn, bf(A + 64, 512, 128), bf(B, 128, 256), bf(C, 512, 256)),
        Err(Error::Address.into())
    );
    assert_eq!(
        Gemm::bf16_b_stationary(
            512,
            128,
            256,
            Kn,
            bf(SRAM_BASE_ADDR + SRAM_SIZE - 128, 512, 128),
            bf(B, 128, 256),
            bf(C, 512, 256),
        ),
        Err(Error::Address.into())
    );
    assert_eq!(
        Gemm::bf16_b_stationary(
            512,
            128,
            256,
            Kn,
            Bf16Matrix::new(A, 512 * 128 * 2 - 1, 128),
            bf(B, 128, 256),
            bf(C, 512, 256),
        ),
        Err(LayoutError::Capacity)
    );
    assert_eq!(
        Gemm::bf16_b_stationary(512, 128, 256, Kn, bf(A, 512, 128), bf(B, 128, 256), bf(A, 512, 256)),
        Err(Error::Overlap.into())
    );
    assert_eq!(
        Gemm::fp8_143_b_stationary(
            512,
            128,
            256,
            Kn,
            Fp8Matrix::new(A, 512 * 128, 128, 5),
            Fp8Matrix::new(B, 128 * 256, 256, 7),
            bf(C, 512, 256),
        ),
        Err(Error::Bias.into())
    );

    // Invalid (band, width) parameters on with_b_stationary_walk.
    let g = Gemm::bf16_b_stationary(
        512,
        256,
        1024,
        Kn,
        bf(A, 512, 256),
        bf(B, 256, 1024),
        bf(C, 512, 1024),
    )
    .unwrap();
    for (band, width) in [
        (0, 1024),
        (64, 1024),
        (192, 1024),
        (512, 256),       // m_steps == 1 (no reuse)
        (1024, 1024),     // invalid band
        (128, 0),         // zero width
        (128, 512),       // not multiple of 1024
        (256, 256),       // not multiple of 512
        (256, 768),       // not multiple of 512
        (128, 257 * 1024), // > 256 N-loops
    ] {
        assert!(g.with_b_stationary_walk(band, width).is_none(), "{band}x{width}");
    }
    assert_eq!(g.descriptor(g.tile_count(), 0, 0), Err(Error::Tile));
    assert_eq!(g.descriptor(0, 2, 0), Err(Error::Engine));
    assert_eq!(g.descriptor(0, 0, 1), Err(Error::Sob));
}
