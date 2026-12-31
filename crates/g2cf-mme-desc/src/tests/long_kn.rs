// SPDX-License-Identifier: MIT OR Apache-2.0
//! Dense BF16 K×N products with a direct FP32 store and K above 8192.
extern crate std;

use super::narrow::replay_plan;
use super::*;
use BLayout::{Kn, Nk};

const KS: [u32; 7] = [8192, 8320, 12288, 16384, 24704, 32640, 32768];

fn bf(address: u64, rows: u32, stride: u32) -> Bf16Matrix {
    Bf16Matrix::new(address, u64::from(rows) * u64::from(stride) * 2, stride)
}

fn f32m(address: u64, rows: u32, stride: u32) -> Fp32Matrix {
    Fp32Matrix::new(address, u64::from(rows) * u64::from(stride) * 4, stride)
}

fn at([m, k, n]: [u32; 3], [a, b, c]: [u64; 3]) -> Result<Fp32Gemm, LayoutError> {
    Fp32Gemm::new(m, k, n, Kn, bf(a, m, k), bf(b, k, n), f32m(c, m, n))
}

fn plan(shape: [u32; 3]) -> Fp32Gemm {
    at(shape, [A, B, C]).unwrap()
}

/// The words of one tile that depend on K, M or the tile position.
fn check_words(g: &Fp32Gemm, tile: u32, engine: u32, first: u32, rows: u32) {
    let [_, k, n] = g.dimensions();
    let desc = g.descriptor(tile, engine, 0).unwrap();
    let d = desc.words();
    // Bases, checked against the complete spans of the operands.
    let [(a, a_len), (b, b_len), (c, c_len)] = g.matrix_spans();
    let (a_row, c_row) = (u64::from(k) * 2, u64::from(n) * 4);
    let (tile_a, tile_c) = (address(d, 4), address(d, 2));
    assert_eq!(tile_a, a + u64::from(first) * a_row);
    assert_eq!(tile_c, c + u64::from(first) * c_row);
    assert_eq!(address(d, 6), b);
    assert!(tile_a + u64::from(rows) * a_row <= a + a_len);
    assert!(tile_c + u64::from(rows) * c_row <= c + c_len);
    // Dense row, valid elements and the K walk of each operand. B walks K
    // spatially, 64 elements of one row at a time.
    assert_eq!((d[14], d[15], d[24]), (k, rows * k, k));
    assert_eq!((d[36], d[37], d[46], d[47]), (n, k * n, 64, k * n));
    assert_eq!((d[50], d[136]), (n, k - 1));
    assert_eq!(2 * u64::from(d[37]), b_len);
    assert_eq!((d[58], d[59]), (n, rows * n));
    // One store and signal, without accumulation across activations.
    assert_eq!(d[10] & 0x0f80, 0x0800);
    assert_eq!((d[161] >> 16, d[162]), (0, 0));
}

#[test]
fn long_reductions_keep_one_tile_per_512_split_rows() {
    for n in [128, 256] {
        for k in KS {
            for m in [16, 64, 512, 528, 1024, 2048] {
                let g = plan([m, k, n]).with_split_rows().unwrap();
                assert!(g.splits_rows() && !g.requires_stock_tiling());
                assert_eq!(g.tile_count(), m.div_ceil(512));
                assert_eq!(g.tile_shape(), [512, 256]);
                for tile in 0..g.tile_count() {
                    let half = (m - 512 * tile).min(512) / 2;
                    for engine in 0..2 {
                        check_words(&g, tile, engine, 512 * tile + half * engine, half);
                    }
                }
            }
            // One writer per output line, matching A rows and all of B.
            let g = plan([528, k, n]).with_split_rows().unwrap();
            assert_eq!(replay_plan(&g.0).map(|r| r.len()), [264; 2]);
        }
    }
}

#[test]
fn long_reductions_use_the_ordinary_tiles_without_the_split() {
    for n in [128, 256] {
        for k in KS {
            for m in [1, 8, 64, 100, 512, 2048] {
                let g = plan([m, k, n]);
                assert_eq!(g.tile_count(), m.div_ceil(64));
                for tile in 0..g.tile_count() {
                    let rows = (m - 64 * tile).min(64);
                    for engine in 0..2 {
                        check_words(&g, tile, engine, 64 * tile, rows);
                    }
                }
            }
            for m in [1, 8, 100] {
                let [one, two] = replay_plan(&plan([m, k, n]).0);
                assert_eq!((one.len(), two.len()), (m as usize, 0));
            }
        }
    }
}

#[test]
fn every_step_of_128_is_accepted_through_the_limit() {
    for k in (8320..=MAX_DENSE_KN_K).step_by(128) {
        for engine in 0..2 {
            check_words(&plan([64, k, 256]), 0, engine, 0, 64);
            let split = plan([512, k, 256]).with_split_rows().unwrap();
            check_words(&split, 0, engine, 256 * engine, 256);
        }
    }
}

#[test]
fn refuse_everything_outside_the_dense_hbm_shapes() {
    let k = 16384;
    let reduction = Err(LayoutError::Reduction);
    let address = Err(LayoutError::Matrix(Error::Address));
    for k in [8256, 16448, 32704, 32832, 32896, 65536, u32::MAX] {
        let (a, b) = (bf(A, 8, k), bf(B, k, 256));
        assert_eq!(
            Fp32Gemm::new(8, k, 256, Kn, a, b, f32m(C, 8, 256)),
            reduction,
            "{k}"
        );
    }
    for m in [0, 2049, 2560, 4096, u32::MAX] {
        assert_eq!(at([m, k, 256], [A, B, C]), Err(Error::Rows.into()));
    }
    for n in [0, 1, 64, 127, 129, 192, 384, 512, 1024, u32::MAX] {
        assert_eq!(at([8, k, n], [A, B, C]), Err(LayoutError::Columns));
    }
    let (a, b, c) = (bf(A, 8, k), bf(B, k, 256), f32m(C, 8, 256));
    let new = |a, b, c| Fp32Gemm::new(8, k, 256, Kn, a, b, c);
    assert!(new(a, b, c).is_ok());
    // Pitches, capacity, overlap, alignment and memory.
    assert_eq!(new(bf(A, 8, k + 128), b, c), Err(LayoutError::Stride));
    assert_eq!(new(bf(A, 8, k - 128), b, c), Err(LayoutError::Stride));
    assert_eq!(new(a, bf(B, k, 384), c), Err(LayoutError::Stride));
    assert_eq!(new(a, b, f32m(C, 8, 384)), Err(LayoutError::Stride));
    for i in 0..3 {
        let (mut a, mut b, mut c) = (a, b, c);
        *[&mut a.bytes, &mut b.bytes, &mut c.bytes][i] -= 1;
        assert_eq!(new(a, b, c), Err(LayoutError::Capacity));
    }
    let b_last = B + b.bytes - 128;
    assert_eq!(new(a, b, f32m(b_last, 8, 256)), Err(Error::Overlap.into()));
    assert!(new(a, b, f32m(b_last + 128, 8, 256)).is_ok());
    for i in 0..3 {
        for base in [SRAM_BASE_ADDR, 0, u64::MAX - 127] {
            let mut bases = [A, B, C];
            bases[i] = base;
            assert_eq!(at([8, k, 256], bases), address, "{i} {base:#x}");
        }
        let mut bases = [A, B, C];
        bases[i] += 64;
        assert_eq!(at([8, k, 256], bases), address);
        // The last byte of B must stay inside the aperture.
        let mut bases = [A, B, C];
        let len = [a.bytes, b.bytes, c.bytes][i];
        bases[i] = HBM + (1 << 40) - len;
        assert!(at([8, k, 256], bases).is_ok());
        bases[i] += 128;
        assert_eq!(at([8, k, 256], bases), address);
    }
    let g = plan([512, k, 256]);
    for g in [g, g.with_split_rows().unwrap()] {
        assert_eq!(g.with_b_address(SRAM_BASE_ADDR), Err(Error::Address));
        assert_eq!(g.with_b_address(B + 2), Err(Error::Address));
        assert!(g.with_b_address(B + 128).is_ok());
    }
    // The other builders and formats keep their limits.
    let nk = Fp32Gemm::new(8, k, 256, Nk, a, bf(B, 256, k), c);
    assert_eq!(nk, reduction);
    let store = bf(C, 8, 256);
    assert_eq!(
        Gemm::bf16(8, k, 256, a, b, store),
        Err(LayoutError::Reduction)
    );
    let byte =
        |at, rows: u32, step: u32| Fp8Matrix::new(at, u64::from(rows) * u64::from(step), step, 7);
    let fp8 = |m, k| {
        Fp32Gemm::fp8_143(
            m,
            k,
            256,
            Kn,
            byte(A, m, k),
            byte(B, k, 256),
            f32m(C, m, 256),
        )
    };
    assert_eq!(fp8(8, k), reduction);
    assert!(fp8(512, 8192).unwrap().with_split_rows().is_none());
}

#[test]
fn longer_split_rows_exclude_loops_tall_stacks_and_sram() {
    for k in [4224, 8192, 8320, 32768] {
        let g = plan([1024, k, 256]);
        assert_eq!(g.with_split_rows().unwrap().tile_count(), 2);
        assert!(g.with_split_loop(false).is_none());
        assert!(g.with_split_loop(true).is_none());
        assert!(g.with_tall_rows().is_none());
        assert!(g.with_row_block(512).is_none());
        assert!(plan([24, k, 256]).with_split_rows().is_none());
        assert!(at([2560, k, 256], [A, B, C]).is_err());
    }
    // Between 4096 and 8192 the general planner also takes other views.
    assert!(plan([512, 4160, 256]).with_split_rows().is_none());
    let hot = SRAM_BASE_ADDR;
    for (k, ok) in [(4096, true), (4224, false), (8192, false)] {
        for bases in [[hot, B, C], [A, hot, C], [A, B, hot]] {
            let g = at([512, k, 256], bases).unwrap();
            assert_eq!(g.with_split_rows().is_some(), ok, "{k} {bases:x?}");
        }
    }
    let c = f32m(C, 512, 384);
    let strided = Fp32Gemm::new(512, 8192, 256, Kn, bf(A, 512, 8192), bf(B, 8192, 256), c);
    assert!(strided.unwrap().with_split_rows().is_none());
}

/// Every word of the plans at K through 8192 hashes to the value recorded
/// at the revision before longer reductions were added.
#[test]
fn earlier_plans_are_bit_identical() {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut add = |g: Fp32Gemm| {
        for tile in 0..g.tile_count() {
            for engine in 0..2 {
                for byte in g.descriptor(tile, engine, 0).unwrap().to_le_bytes() {
                    hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
                }
            }
        }
    };
    let mut plans = 0;
    for k in [64, 128, 256, 1024, 2048, 4096, 4160, 8192] {
        for n in [1, 128, 256, 300, 512, 1024, 4096] {
            for m in [1, 8, 64, 128, 512, 1040, 2048] {
                for layout in [Kn, Nk] {
                    let b = if layout == Kn {
                        bf(B, k, n)
                    } else {
                        bf(B, n, k)
                    };
                    let g = Fp32Gemm::new(m, k, n, layout, bf(A, m, k), b, f32m(C, m, n));
                    let mut g = g.unwrap();
                    if m == 128 && layout == Kn && !(k == 4096 && n == 1024) {
                        g = g.without_short_rows();
                    }
                    let split = if k <= 4096 { g.with_split_rows() } else { None };
                    for g in [Some(g), split, g.with_tall_rows(), g.with_split_loop(false)] {
                        g.into_iter().for_each(&mut add);
                        plans += u32::from(g.is_some());
                    }
                }
            }
        }
    }
    for m in [2560, 8192] {
        add(plan([m, 4096, 256]));
    }
    assert_eq!((plans, hash), (904, 1_502_610_181_273_546_823));
}
