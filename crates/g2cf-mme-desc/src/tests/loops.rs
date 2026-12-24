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
        // FP8 row blocks take exponent biases of 3 and 7.
        for bias in [3, 7, 11] {
            let g = Gemm::fp8_143(m, 256, 512, layout, fp8(bias), b8, bf(C, m, 512));
            if layout == Nk && bias != 11 {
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
        .err(),
        Some(Error::Rows.into())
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
    assert!(biased.unwrap().with_split_loop(false).is_none());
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
