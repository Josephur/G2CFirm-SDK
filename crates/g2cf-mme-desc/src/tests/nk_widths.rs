// SPDX-License-Identifier: MIT OR Apache-2.0
//! Packed N×K walks with K below 4096 and a partial final tile, for BF16
//! and FP8-143 inputs.
extern crate std;
use super::*;
use std::{vec, vec::Vec};

const BASE: [u64; 3] = [HBM, HBM + (8 << 30), HBM + (64 << 30)];
/// Reductions and widths that need padding on a 4096 by 512 grid.
const PAIRS: [(u32, u32); 32] = [
    (3840, 4096),
    (3840, 2048),
    (3840, 15360),
    (3840, 262144),
    (4096, 3840),
    (15360, 3840),
    (8192, 5376),
    (21504, 5376),
    (2560, 2560),
    (2560, 512),
    (2560, 10240),
    (2560, 262144),
    (1536, 1536),
    (1536, 256),
    (1536, 6144),
    (1536, 12288),
    (1536, 262144),
    (3840, 512),
    (3840, 8192),
    (8192, 3840),
    (16384, 5376),
    (2560, 2048),
    (2560, 4096),
    (2048, 2560),
    (4096, 2560),
    (10240, 2560),
    (1536, 512),
    (1536, 2048),
    (1536, 4096),
    (2048, 1536),
    (4096, 1536),
    (6144, 1536),
];
const INPUTS: [Input; 2] = [Input::Bf16, FP8];

fn views([m, k, n]: [u32; 3]) -> [Bf16Matrix; 3] {
    let [a, b, c] = BASE;
    let v = |at, rows, cols| Bf16Matrix::new(at, 2 * u64::from(rows) * u64::from(cols), cols);
    [v(a, m, k), v(b, n, k), v(c, m, n)]
}
/// The same view with one-byte elements and exactly enough capacity.
fn quant(v: Bf16Matrix, bias: u8) -> Fp8Matrix {
    Fp8Matrix::new(v.address, v.bytes / 2, v.row_stride, bias)
}
fn long(input: Input, dims: [u32; 3]) -> Result<Gemm, LayoutError> {
    let ([m, k, n], [a, b, c]) = (dims, views(dims));
    match input {
        Input::Bf16 => Gemm::bf16_long_nk(m, k, n, a, b, c),
        Input::Fp8_143 { bias_a, bias_b } => {
            Gemm::fp8_143_long_nk(m, k, n, quant(a, bias_a), quant(b, bias_b), c)
        }
    }
}
fn panel(input: Input, dims: [u32; 3]) -> Result<Gemm, LayoutError> {
    let ([m, k, n], [a, b, c]) = (dims, views(dims));
    match input {
        Input::Bf16 => Gemm::bf16_panel_nk(m, k, n, a, b, c),
        Input::Fp8_143 { bias_a, bias_b } => {
            Gemm::fp8_143_panel_nk(m, k, n, quant(a, bias_a), quant(b, bias_b), c)
        }
    }
}

/// Set one bit and reject a second visit.
fn visit<const W: usize>(seen: &mut [u64; W], i: u32) {
    let (word, bit) = (&mut seen[(i / 64) as usize], 1 << (i % 64));
    assert_eq!(*word & bit, 0, "row {i} is read twice");
    *word |= bit;
}

/// Replay the address generators of every descriptor, following the
/// partial-height, partial-width and valid-extent rules of the Gaudi 2
/// `mme_agu_simulator.cpp`. Each 128-column stripe of each C row needs
/// one writer, whose engine reads exactly the matching A and B rows.
fn check(g: Gemm) {
    let [m, k, n] = g.dimensions();
    let size = u64::from(g.input().bytes());
    let mut written = vec![0u8; (m * (n / 128)) as usize];
    for tile in 0..g.tile_count() {
        for engine in 0..2 {
            let desc = g.descriptor(tile, engine, 0).unwrap();
            let d = desc.words();
            let c0 = (address(d, 2) - BASE[2]) / 2;
            let (row0, col0) = ((c0 / u64::from(n)) as u32, (c0 % u64::from(n)) as u32);
            assert_eq!(
                address(d, 4),
                BASE[0] + size * u64::from(row0) * u64::from(k)
            );
            assert_eq!(
                address(d, 6),
                BASE[1] + size * u64::from(col0) * u64::from(k)
            );
            let (cols, rows) = (d[58], d[59] / n);
            assert!(col0 + cols <= n && row0 + rows <= m);
            assert_eq!((d[14], d[15], d[36], d[37]), (k, rows * k, k, cols * k));
            // The header marks the N loop as the one with a partial end.
            let n_loop = d[11] >> 24;
            let loops = 1 + match n_loop {
                1 => d[158] & 0xff,
                2 => d[158] >> 8,
                _ => panic!("unexpected N loop"),
            };
            // A is read once for all walks or again for each of them.
            let held = d[163] != 0;
            assert_eq!(d[163], if held { loops - 1 } else { 0 });
            assert_eq!(d[8] & 0x3f, if held { n_loop } else { 0 });
            let port = |i: usize| 85 + 10 * (i / 2) + 5 * (i % 2);
            let mut a_rows = [0u64; 8];
            for i in (0..10).filter(|i| d[10] >> (11 + i / 2) & 1 != 0) {
                let at = port(i);
                for t in 0..=d[135] {
                    let y = d[32] + d[at + 1] + t * d[28];
                    if y < d[15] && d[at + 2] < d[16] {
                        assert_eq!(y % k, 0);
                        visit(&mut a_rows, y / k);
                    }
                }
            }
            for step in 0..loops {
                let last = step + 1 == loops;
                // One walk covers at most 1024 columns, from its own offset.
                let base = step * d[63];
                let mut b_rows = [0u64; 16];
                for i in (0..10).filter(|i| d[10] >> (16 + i / 2) & 1 != 0) {
                    let at = port(i);
                    let count = if last { d[136] + 1 } else { 64 };
                    for t in 0..count {
                        let y = d[at + 1] + step * d[42] + t * d[50];
                        if y < d[37] && d[at + 2] < d[38] {
                            assert_eq!(y % k, 0);
                            visit(&mut b_rows, y / k - base);
                        }
                    }
                }
                let mut c_rows = [0u64; 8];
                let mut c_cols = [0u64; 16];
                for i in 0..4 {
                    let at = 137 + 10 * (i / 2) + 5 * (i % 2);
                    // The second port is idle on a last walk of one stripe.
                    let width = match (last, i / 2) {
                        (false, _) => 128,
                        (true, 0) => d[68].min(128),
                        (true, _) => d[68].saturating_sub(128),
                    };
                    let x = d[at] + step * d[63];
                    let width = width.min(cols.saturating_sub(x));
                    for t in 0..=d[157] {
                        let y = d[76] + d[at + 1] + t * d[72];
                        if width == 0 || y >= d[59] || d[at + 2] >= d[60] {
                            continue;
                        }
                        assert_eq!((y % n, x % 128, width), (0, 0, 128));
                        let (row, col) = (row0 + y / n, col0 + x);
                        written[(row * (n / 128) + col / 128) as usize] += 1;
                        c_rows[(y / n / 64) as usize] |= 1 << (y / n % 64);
                        c_cols[((x - base) / 64) as usize..][..2].fill(u64::MAX);
                    }
                }
                assert_eq!(b_rows, c_cols, "{g:?} tile {tile} engine {engine}");
                assert!(c_cols == [0; 16] || c_rows == a_rows);
            }
        }
    }
    assert!(written.iter().all(|&w| w == 1), "{g:?}");
}

// The tests below split the list by format and width to run in parallel.
fn listed_widths(input: Input, wide: bool) {
    let listed = PAIRS.into_iter().filter(|p| (p.1 == 262144) == wide);
    for (k, n) in listed {
        for m in 1..=16 {
            let g = long(input, [m, k, n]).unwrap();
            check(g);
            for limit in [2048, 32768] {
                let r = g.with_repeated_nk(limit);
                let fits = m.div_ceil(2) * k * input.bytes() / 128 <= 2176;
                assert_eq!(r.is_some(), n >= 2048 && fits);
                r.into_iter().for_each(check);
            }
        }
        for m in [128, 256] {
            check(long(input, [m, k, n]).unwrap().with_tall_nk().unwrap());
        }
        let g = panel(input, [512, k, n]).unwrap();
        check(g);
        for height in [256, 512] {
            for width in [512, 1536, 8192, 32768] {
                check(g.with_panel_walk(height, width, false).unwrap());
                // BF16 never holds A, even where it would fit.
                let held = g.with_panel_walk(height, width, true);
                assert_eq!(held.is_some(), input == FP8 && k <= 5120);
                held.into_iter().for_each(check);
            }
        }
    }
}

#[test]
fn listed_bf16_widths_have_one_writer_per_stripe_at_every_height() {
    listed_widths(Input::Bf16, false);
}
#[test]
fn listed_fp8_widths_have_one_writer_per_stripe_at_every_height() {
    listed_widths(FP8, false);
}
#[test]
fn widest_bf16_products_have_one_writer_per_stripe_at_every_height() {
    listed_widths(Input::Bf16, true);
}
#[test]
fn widest_fp8_products_have_one_writer_per_stripe_at_every_height() {
    listed_widths(FP8, true);
}

fn partial_tiles(input: Input) {
    for n in (128..=2560).step_by(128).chain([4096 + 128, 4096 + 896]) {
        for k in [128, 1024, 1152, 2048, 2176, 3968, 4096] {
            for m in [1, 2, 7, 16, 17, 32, 33, 64, 65, 200] {
                let g = long(input, [m, k, n]).unwrap();
                check(g);
                g.with_repeated_nk(2048).into_iter().for_each(check);
            }
            for m in [128, 256] {
                let g = long(input, [m, k, n]).unwrap().with_tall_nk().unwrap();
                assert_eq!(g.tile_count(), n.div_ceil(512));
                check(g);
            }
            for m in [256, 512, 768, 1024] {
                let g = panel(input, [m, k, n]).unwrap();
                assert_eq!(g.tile_count(), m / 256 * n.div_ceil(512));
                check(g);
                for (height, width) in [(256, 1024), (256, 4096), (512, 512), (512, 4096)] {
                    for hold in [false, input == FP8] {
                        if let Some(p) = g.with_panel_walk(height, width, hold) {
                            assert_eq!(p.tile_count(), m / height * n.div_ceil(width));
                            check(p);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn every_partial_bf16_tile_is_clipped_in_each_mapping() {
    partial_tiles(Input::Bf16);
}
#[test]
fn every_partial_fp8_tile_is_clipped_in_each_mapping() {
    partial_tiles(FP8);
}

#[test]
fn every_reduction_step_is_accepted_without_padding() {
    for k in (128..=32768).step_by(128) {
        for input in INPUTS {
            for (m, n) in [(1, 256), (16, 3840)] {
                let g = long(input, [m, k, n]).unwrap();
                assert_eq!(g.row_strides(), [k, k, n]);
                let bytes = u64::from(input.bytes()) * u64::from(k) * u64::from(n);
                assert_eq!(g.matrix_spans()[1], (BASE[1], bytes));
                check(g);
            }
            check(panel(input, [512, k, 3840]).unwrap());
        }
    }
}

#[test]
fn a_partial_tail_follows_the_repeated_groups() {
    let tails = (128..1024).step_by(128);
    for (tail, input) in tails.flat_map(|t| INPUTS.map(|i| (t, i))) {
        let g = long(input, [4, 2560, 5 * N + tail]).unwrap();
        let r = g.with_repeated_nk(2048).unwrap();
        assert_eq!((g.tile_count(), r.tile_count()), (6, 4));
        let widths: Vec<u32> = (0..4)
            .map(|t| r.descriptor(t, 0, 0).unwrap().words()[58])
            .collect();
        assert_eq!(widths, [2048, 2048, 1024, tail]);
        assert_eq!(r.descriptor(3, 1, 0), g.descriptor(5, 1, 0));
    }
}

#[test]
fn bounds_and_refusals() {
    for input in INPUTS {
        for k in [0, 64, 127, 129, 1600, 32896] {
            assert_eq!(long(input, [1, k, 512]), Err(LayoutError::Reduction));
            assert_eq!(panel(input, [512, k, 512]), Err(LayoutError::Reduction));
        }
        for n in [0, 1, 64, 127, 129, 3904] {
            assert_eq!(long(input, [1, 1536, n]), Err(LayoutError::Columns));
            assert_eq!(panel(input, [512, 1536, n]), Err(LayoutError::Columns));
        }
        assert!(panel(input, [1024, 128, 262144]).is_ok());
        let wide = [512, 1536, 262144 + 128];
        assert_eq!(panel(input, wide), Err(LayoutError::Columns));
        let g = long(input, [16, 2560, 1920]).unwrap();
        assert!(g.with_repeated_nk(2048).is_none());
        let g = long(input, [17, 2560, 3840]).unwrap();
        assert!(g.with_repeated_nk(2048).is_none());
        let g = long(input, [64, 2560, 3840]).unwrap();
        assert!(g.with_tall_nk().is_none());
        // A width is a multiple of 512 even when N is not.
        let g = panel(input, [512, 2560, 3840]).unwrap();
        assert!(g.with_panel_walk(512, 3840, false).is_none());
        let g = g.with_panel_walk(512, 3840u32.next_multiple_of(512), false);
        assert_eq!(g.unwrap().tile_count(), 1);
    }
    // One missing byte, a sub-line base or a padded pitch is refused.
    let dims @ [m, k, n] = [16, 2560, 3840];
    let run = |[a, b, c]: [Bf16Matrix; 3]| Gemm::bf16_long_nk(m, k, n, a, b, c);
    for i in 0..3 {
        let mut v = views(dims);
        v[i].bytes -= 1;
        assert_eq!(run(v), Err(LayoutError::Capacity));
        v = views(dims);
        v[i].address += 64;
        assert_eq!(run(v), Err(LayoutError::Matrix(Error::Address)));
        v = views(dims);
        v[i].row_stride += 128;
        assert_eq!(run(v), Err(LayoutError::Stride));
    }
    let [a, b, c] = views(dims);
    let base = [quant(a, 7), quant(b, 7)];
    for i in 0..2 {
        let run = |[a, b]: [Fp8Matrix; 2]| Gemm::fp8_143_long_nk(m, k, n, a, b, c);
        let mut v = base;
        v[i].bytes -= 1;
        assert_eq!(run(v), Err(LayoutError::Capacity));
        v = base;
        v[i].address += 64;
        assert_eq!(run(v), Err(LayoutError::Matrix(Error::Address)));
        v = base;
        v[i].row_stride += 128;
        assert_eq!(run(v), Err(LayoutError::Stride));
        // Every walk takes other biases.
        v = base;
        v[i].bias = 11;
        check(run(v).unwrap().with_repeated_nk(2048).unwrap());
    }
    let mixed = Input::Fp8_143 {
        bias_a: 7,
        bias_b: 11,
    };
    let g = long(mixed, [128, 2560, 640]).unwrap();
    check(g.with_tall_nk().unwrap());
    check(panel(mixed, [512, 2560, 3840]).unwrap());
    let odd = Input::Fp8_143 {
        bias_a: 7,
        bias_b: 8,
    };
    let error = Err(LayoutError::Matrix(Error::Bias));
    assert_eq!(panel(odd, [512, 2560, 3840]), error);
}
