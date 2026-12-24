// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

mod dense_f32;
mod diagonal;
mod fp32;
mod fp32_panels;
mod fp8;
mod fp8_rows;
mod geometry;
mod long_kn;
mod loops;
mod narrow;
mod nk_widths;
mod packed_nk;
mod repeated_nk;
mod replay;
mod rows;
mod short_rows;
mod strided_b;

const FP8: Input = Input::Fp8_143 {
    bias_a: 7,
    bias_b: 7,
};
const HBM: u64 = 0x1001_6000_0000_0000;
const A: u64 = HBM + 0xfff0_0000; // Cross a low-word boundary in the second tile.
const B: u64 = HBM + 0x0200_0000;
const C: u64 = HBM + 0x1_fff8_0000;

fn plan(m: u32, input: Input) -> Gemm {
    Gemm::new(m, input, A, B, C).unwrap()
}

fn address(d: &[u32; WORDS], i: usize) -> u64 {
    u64::from(d[i]) | (u64::from(d[i + 1]) << 32)
}

// FNV-1a of first-party offline Gaudi 2 register observations. SynapseAI
// 1.24.2, GEMM without transposes, K=2048, N=1024, BF16 output. Order is
// BF16 DCORE0/2 then FP8-143 DCORE0/2. Set the six relocated C/A/B address
// words to zero and hash all 728 little-endian bytes before ARC SOB patches.
// M=1024 and 2048 used the same observed geometry as the M=512 block.
#[rustfmt::skip]
const OBSERVED: &[(u32, [u64; 4])] = &[
    (  1, [0xbf22c4110510a845, 0xce71d2a93229e405, 0xf2200dd6e8c7e585, 0xd891d55dac1b4ac5]),
    (  2, [0xfd13fc55aaa17705, 0x6bf7aa0171b50ec5, 0xf4c556c71944a1e5, 0x9bb8019519b6a425]),
    (  3, [0xcb0f989f13db702e, 0xa370f9eec14dac6e, 0xe3c504fb85047a7e, 0xb864a99eb41baf3e]),
    (  5, [0x2105848d0444b2d3, 0x5425a2618e4b7693, 0xd3ad13d9cfaec3fb, 0x8ba0cfc1f59617bb]),
    (  8, [0x8bf5acd8eb95e128, 0x95b804a3eaa03768, 0x1ace3266c0c55c08, 0xb1d420110f8dcc48]),
    ( 12, [0x6d3c8bfccb4549e2, 0x0d763b1538e29522, 0x3cb59da162a5038a, 0xd62ffbb17947bf4a]),
    ( 16, [0x2bbcd4f57d30b904, 0x3a5202de899b2d44, 0x89fe70ec4225784c, 0xfede7190a436d58c]),
    ( 32, [0x728e756df06dbdad, 0x7dd3837e5eec3f6d, 0x6b0abc0ab4a7e965, 0x8374aa4e878a5c25]),
    ( 64, [0x9187b3ae83f6364f, 0xc818e472ef62530f, 0x8fc73abf1c8247df, 0x929ee8fedf2cc51f]),
    (128, [0x3839c0d6fd05ed62, 0x948c1e2fe534e9a2, 0x8a2295fcb8fcebbe, 0x5408f1a0361fecfe]),
    (256, [0x36bcf1c0a5af9b6c, 0x243cb8c626acbe6c, 0xcefec2ab9b957be8, 0x01cc052f67fba568]),
    (512, [0x50f7c7f038776870, 0xbfda0f4f6840fb94, 0xcb3afb55efe33368, 0x23f99973b111f60c]),
];

fn fingerprint(desc: Descriptor) -> u64 {
    let mut bytes = desc.to_le_bytes();
    bytes[8..32].fill(0);
    bytes.into_iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    })
}

#[test]
fn matches_offline_register_observations() {
    for &(m, expected) in OBSERVED {
        for (i, input) in [Input::Bf16, FP8].into_iter().enumerate() {
            for engine in 0..2 {
                let hash = fingerprint(plan(m, input).descriptor(0, engine, 0).unwrap());
                assert_eq!(
                    hash,
                    expected[i * 2 + engine as usize],
                    "{m} {input:?} engine {engine}"
                );
            }
        }
    }
}

#[test]
fn register_map_and_completion() {
    assert_eq!(core::mem::size_of::<Descriptor>(), 728);
    assert_eq!(
        (REG_CMD, REG_BASE, CMD_COMMIT, CMD_NULL),
        (0xb004, 0xb008, 0x03ff, 0x83ff)
    );
    for input in [Input::Bf16, FP8] {
        for engine in 0..2 {
            let sob = 0xfc10_0010 + engine * 4;
            let desc = plan(16, input).descriptor(0, engine, sob).unwrap();
            let reg = |addr: usize| desc.words()[(addr - REG_BASE as usize) / 4];
            assert_eq!(reg(0xb008) | reg(0xb00c), 0);
            assert_eq!(reg(0xb030) & 0x00ff_ffff, 0x7e0801);
            assert_eq!(reg(0xb030) >> 24, if input == FP8 { 0x9c } else { 0x99 });
            assert_eq!(reg(0xb034), 0x0102_0000);
            assert_eq!(reg(0xb044), 16 * K);
            assert_eq!(reg(0xb09c), K * N);
            assert_eq!(reg(0xb0f4), 16 * N);
            assert_eq!(reg(0xb148), 0x1bf7f);
            assert_eq!((reg(0xb14c), reg(0xb154)), (sob, sob));
            assert_eq!((reg(0xb150), reg(0xb158)), (0x8000_0001, 0x8000_0001));
            assert_eq!(reg(0xb224), 7);
            assert_eq!(reg(0xb228), if input == FP8 { 1023 } else { 2047 });
            assert_eq!(reg(0xb27c), 15);
            assert_eq!(reg(0xb298), if input == FP8 { 0x77 } else { 0 });
            assert_eq!(reg(0xb2dc), 0);
        }
    }
}

#[test]
fn all_decode_and_prefill_heights_partition_the_allocations() {
    for m in 1..=2048 {
        for input in [Input::Bf16, FP8] {
            let g = plan(m, input);
            let mut first = 0;
            for tile in 0..g.tile_count() {
                let rows = (m - first).min(512);
                for engine in 0..2 {
                    let desc = g.descriptor(tile, engine, 0).unwrap();
                    let d = desc.words();
                    assert_eq!(address(d, 2), C + u64::from(first * N * 2));
                    assert_eq!(address(d, 4), A + u64::from(first * K * input.bytes()));
                    assert_eq!(address(d, 6), B);
                    assert_eq!(d[15], rows * K);
                    assert_eq!(d[59], rows * N);
                    assert_eq!(d[162], 0); // one activation
                    assert_eq!(d[163], d[158] >> 8); // reuse A across N
                }
                first += rows;
            }
            assert_eq!(first, m);
            assert!(g.tile_count() <= 4);
        }
    }
}

// Decode the AGUs back into a per-row bit mask of 128-column output stripes.
// The model applies validElements[1] clipping and counts repeated SB reads
// only once. It checks geometry independently of the register fingerprints.
#[test]
fn each_output_stripe_has_one_writer_and_its_inputs() {
    for m in 1..=512 {
        for input in [Input::Bf16, FP8] {
            let mut output = [0_u8; 512];
            let mut weights = [0_u16; 2];
            for engine in 0..2 {
                let desc = plan(m, input).descriptor(0, engine, 0).unwrap();
                let d = desc.words();
                let mut a_rows = [false; 512];
                let mut c_rows = [false; 512];
                let loops = (d[158] >> 8) + 1;
                let a_mask = (d[10] >> 11) & 31;
                let b_mask = (d[10] >> 16) & 31;
                assert_eq!(a_mask & b_mask, 0);
                for port in 0..5 {
                    for side in 0..2 {
                        let i = 85 + 10 * port + 5 * side;
                        if a_mask & (1 << port) != 0 {
                            for t in 0..=d[135] {
                                let off = d[32] + d[i + 1] + t * d[28];
                                if off < d[15] {
                                    let seen = &mut a_rows[(off / K) as usize];
                                    assert!(!*seen);
                                    *seen = true;
                                }
                            }
                        }
                        if b_mask & (1 << port) != 0 {
                            let pack = d[50] / N;
                            assert_eq!((d[136] + 1) * pack, K);
                            assert_eq!(d[46], pack * 64);
                            let parity = d[i + 1] / N;
                            assert!(parity < pack);
                            for step in 0..loops {
                                let col = d[i] + step * d[41];
                                assert!(col < N && col.is_multiple_of(d[46]));
                                let bit = 1 << (col / 64 + parity);
                                let mask = &mut weights[engine as usize];
                                assert_eq!(*mask & bit, 0);
                                *mask |= bit;
                            }
                        }
                    }
                }
                for i in (137..157).step_by(5) {
                    for step in 0..loops {
                        let col = d[i] + step * d[63];
                        assert!(col < N && col.is_multiple_of(128));
                        let bit = 1 << (col / 128);
                        for t in 0..=d[157] {
                            let off = d[76] + d[i + 1] + t * d[72];
                            if off < d[59] {
                                let row = (off / N) as usize;
                                assert_eq!(output[row] & bit, 0);
                                output[row] |= bit;
                                c_rows[row] = true;
                            }
                        }
                    }
                }
                assert_eq!(a_rows, c_rows);
            }
            assert_eq!(weights[0] | weights[1], u16::MAX);
            assert!(output[..m as usize].iter().all(|&mask| mask == u8::MAX));
            assert!(output[m as usize..].iter().all(|&mask| mask == 0));
        }
    }
}

#[test]
fn accepts_only_gaudi2_fp8_143_bias_pairs() {
    for a in 0..=16 {
        for b in 0..=16 {
            let input = Input::Fp8_143 {
                bias_a: a,
                bias_b: b,
            };
            let g = Gemm::new(1, input, A, B, C);
            let valid = [3, 7, 11, 15];
            if valid.contains(&a) && valid.contains(&b) {
                let d = g.unwrap().descriptor(0, 0, 0).unwrap();
                assert_eq!(d.words()[164], u32::from(a | (b << 4)));
            } else {
                assert_eq!(g, Err(Error::Bias));
            }
        }
    }
}

#[test]
fn rejects_bad_shapes_indices_and_sob_destinations() {
    for m in [0, 2049, u32::MAX] {
        assert_eq!(Gemm::new(m, FP8, A, B, C), Err(Error::Rows));
    }
    let g = plan(512, FP8);
    assert_eq!(g.descriptor(1, 0, 0), Err(Error::Tile));
    assert_eq!(g.descriptor(u32::MAX, 0, 0), Err(Error::Tile));
    assert_eq!(g.descriptor(0, 2, 0), Err(Error::Engine));
    for dcore in 0..4 {
        let base = 0xfc10_0000 + 0x20_0000 * dcore;
        for sob in [base, base + 0x7ffc] {
            assert_eq!(g.descriptor(0, 1, sob).unwrap().words()[81], sob);
        }
        for bad in [base - 4, base + 2, base + 0x8000] {
            assert_eq!(g.descriptor(0, 1, bad), Err(Error::Sob));
        }
    }
    for bad in [0xf410_0000, 0xfc90_0000, u32::MAX] {
        assert_eq!(g.descriptor(0, 0, bad), Err(Error::Sob));
    }
}

#[test]
fn checks_whole_spans_alignment_and_aliases() {
    let sram_end = SRAM_BASE_ADDR + SRAM_SIZE;
    let hbm_end = HBM + (1 << 40);
    for end in [sram_end, hbm_end] {
        let last = end - u64::from(K * N);
        assert!(Gemm::new(1, FP8, A, last, C).is_ok());
        assert_eq!(Gemm::new(1, FP8, A, last + 1, C), Err(Error::Address));
        assert_eq!(Gemm::new(1, FP8, end - 1, B, C), Err(Error::Address));
        assert_eq!(Gemm::new(1, FP8, A, B, end - 2), Err(Error::Address));
    }
    let all_sram = Gemm::new(
        2048,
        Input::Bf16,
        SRAM_BASE_ADDR,
        SRAM_BASE_ADDR + 0x0080_0000,
        SRAM_BASE_ADDR + 0x00c0_0000,
    )
    .unwrap();
    assert_eq!(
        address(all_sram.descriptor(0, 1, 0).unwrap().words(), 4),
        SRAM_BASE_ADDR
    );
    for bad in [0, SRAM_BASE_ADDR - 2, HBM - 2, A + 1, u64::MAX - 1] {
        assert_eq!(Gemm::new(1, Input::Bf16, bad, B, C), Err(Error::Address));
    }
    assert_eq!(Gemm::new(1, Input::Bf16, A, B + 1, C), Err(Error::Address));
    assert_eq!(Gemm::new(1, FP8, A, B, C + 1), Err(Error::Address));
    assert_eq!(Gemm::new(1, FP8, A, B, A + 2046), Err(Error::Overlap));
    assert_eq!(Gemm::new(1, FP8, A, B, B - 2046), Err(Error::Overlap));
    assert!(Gemm::new(1, FP8, A, B, A + 2048).is_ok());
}

#[test]
fn contiguous_matches_fixed_and_supports_512x2048_in_bf16_and_fp8() {
    for input in [
        Input::Bf16,
        FP8,
        Input::Fp8_143 {
            bias_a: 7,
            bias_b: 11,
        },
        Input::Fp8_143 {
            bias_a: 3,
            bias_b: 7,
        },
    ] {
        // 2048x1024 matches Gemm::new bit-for-bit across both engines.
        for m in [1, 8, 16, 64] {
            let legacy = Gemm::new(m, input, A, B, C).unwrap();
            let contig = Gemm::contiguous(m, 2048, 1024, input, A, B, C).unwrap();
            assert_eq!(contig, legacy);
            for engine in 0..2 {
                assert_eq!(
                    contig.descriptor(0, engine, 0).unwrap(),
                    legacy.descriptor(0, engine, 0).unwrap()
                );
            }
        }
        // 512x2048 fits a single tile for M in 1..=64 with 2 N loops and full K.
        for m in [1, 7, 8, 16, 64] {
            let g = Gemm::contiguous(m, 512, 2048, input, A, B, C).unwrap();
            assert_eq!(g.dimensions(), [m, 512, 2048]);
            assert_eq!(g.row_strides(), [512, 2048, 2048]);
            assert_eq!(g.tile_count(), 1);
            for engine in 0..2 {
                let d = g.descriptor(0, engine, 0).unwrap();
                let w = d.words();
                assert_eq!(w[15], m * 512); // A validElements[1]
                assert_eq!(w[37], 512 * 2048); // B validElements[1]
                assert_eq!(w[59], m * 2048); // C validElements[1]
                assert_eq!(w[158], 1); // 2 N loops (inner loop)
                assert_eq!(w[163], 1); // repeatAMinus1 = 1
                assert_eq!(w[136], if input == Input::Bf16 { 511 } else { 255 });
            }
        }
    }
    assert_eq!(
        Gemm::contiguous(u32::MAX, u32::MAX, 1, Input::Bf16, A, B, C),
        Err(LayoutError::Overflow)
    );
    // Reject invalid FP8 K/N/bias/rows.
    assert_eq!(
        Gemm::contiguous(8, 64, 1024, FP8, A, B, C),
        Err(LayoutError::Reduction)
    );
    assert_eq!(
        Gemm::contiguous(8, 512, 512, FP8, A, B, C),
        Err(LayoutError::Columns)
    );
    assert_eq!(
        Gemm::contiguous(0, 512, 2048, FP8, A, B, C),
        Err(LayoutError::Matrix(Error::Rows))
    );
    assert_eq!(
        Gemm::contiguous(
            8,
            512,
            2048,
            Input::Fp8_143 {
                bias_a: 5,
                bias_b: 7
            },
            A,
            B,
            C
        ),
        Err(LayoutError::Matrix(Error::Bias))
    );
}
