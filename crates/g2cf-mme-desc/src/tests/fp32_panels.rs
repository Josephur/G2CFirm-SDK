// SPDX-License-Identifier: MIT OR Apache-2.0
//! N×K panels with an FP32 store. Descriptors count elements, so a plan
//! must equal the BF16 panel except for the output type and the base of C.
//! The replay then checks every byte address of the wider output.
extern crate std;

use super::replay::{self, Lines, check_fields};
use super::*;
use std::vec::Vec;

const BASE: [u64; 3] = [HBM + (1 << 20), HBM + (2 << 30), HBM + (24 << 30)];
const HOT: u64 = SRAM_BASE_ADDR;
const INPUTS: [Input; 2] = [Input::Bf16, FP8];

type Views = [(u64, u64, u32); 3];

fn views(input: Input, [m, k, n]: [u32; 3], c: u32) -> Views {
    let size =
        |rows: u32, columns: u32, el: u32| u64::from(rows) * u64::from(columns) * u64::from(el);
    let el = input.bytes();
    [
        (BASE[0], size(m, k, el), k),
        (BASE[1], size(n, k, el), k),
        (BASE[2], size(m, n, c), n),
    ]
}

fn build(input: Input, [m, k, n]: [u32; 3], v: Views) -> Result<Fp32Gemm, LayoutError> {
    let c = Fp32Matrix::new(v[2].0, v[2].1, v[2].2);
    match input {
        Input::Bf16 => {
            let [a, b] = [v[0], v[1]].map(|(at, bytes, s)| Bf16Matrix::new(at, bytes, s));
            Fp32Gemm::bf16_panel_nk(m, k, n, a, b, c)
        }
        Input::Fp8_143 { bias_a, bias_b } => {
            let a = Fp8Matrix::new(v[0].0, v[0].1, v[0].2, bias_a);
            let b = Fp8Matrix::new(v[1].0, v[1].1, v[1].2, bias_b);
            Fp32Gemm::fp8_143_panel_nk(m, k, n, a, b, c)
        }
    }
}

fn panel(input: Input, dims: [u32; 3]) -> Fp32Gemm {
    build(input, dims, views(input, dims, 4)).unwrap()
}

fn half(input: Input, dims @ [m, k, n]: [u32; 3]) -> Gemm {
    let [a, b, c] = views(input, dims, 2);
    let bf = |v: (u64, u64, u32)| Bf16Matrix::new(v.0, v.1, v.2);
    let fp = |v: (u64, u64, u32)| Fp8Matrix::new(v.0, v.1, v.2, 7);
    match input {
        Input::Bf16 => Gemm::bf16_panel_nk(m, k, n, bf(a), bf(b), bf(c)),
        _ => Gemm::fp8_143_panel_nk(m, k, n, fp(a), fp(b), bf(c)),
    }
    .unwrap()
}

/// All words but the two of C and the output type. C bases lie twice as
/// far from the start of the matrix.
fn twin(wide: &Fp32Gemm, half: &Gemm) {
    assert_eq!(wide.tile_count(), half.tile_count());
    assert_eq!(wide.requires_stock_tiling(), half.requires_stock_tiling());
    assert!(wide.is_panel() && wide.0.is_panel());
    for tile in 0..wide.tile_count() {
        for engine in 0..2 {
            let [x, y] = [
                wide.descriptor(tile, engine, 0).unwrap(),
                half.descriptor(tile, engine, 0).unwrap(),
            ];
            let (x, y) = (x.words(), y.words());
            assert_eq!((x[10] >> 28, y[10] >> 28), (10, 9));
            assert_eq!(x[10] << 4, y[10] << 4);
            assert_eq!(address(x, 2) - BASE[2], 2 * (address(y, 2) - BASE[2]));
            for i in (0..WORDS).filter(|i| !matches!(i, 2 | 3 | 10)) {
                assert_eq!(x[i], y[i], "tile {tile} engine {engine} word {i}");
            }
        }
    }
}

/// Every output line has one writer inside the bytes of C, which reads the
/// same rows of A. The replay of the BF16 panel covers the reads of B.
fn replay_plan(g: &Fp32Gemm) {
    let [m, k, n] = g.dimensions();
    let [(a, _), _, (c, c_len)] = g.matrix_spans();
    assert_eq!(c_len, 4 * u64::from(m) * u64::from(n));
    let el = u64::from(g.input().bytes());
    let mut lines = Lines::new(m, n);
    for tile in 0..g.tile_count() {
        for engine in 0..2 {
            let desc = g.descriptor(tile, engine, 0).unwrap();
            let d = desc.words();
            check_fields(d);
            let (at, row) = (address(d, 2) - c, 4 * u64::from(n));
            let (first, column) = ((at / row) as u32, (at % row / 4) as u32);
            // The row of a tile and each 128-column store of it start on a
            // whole line, and no byte offset of the tile leaves 31 bits.
            assert!(address(d, 2).is_multiple_of(128) && row.is_multiple_of(128));
            replay::c_writes(d, |w| {
                let bytes = 4 * (w.flat + u64::from(w.column));
                assert!(bytes.is_multiple_of(128) && bytes + 512 <= 1 << 31);
                assert!(at + bytes + 512 <= c_len);
            });
            let a_row = (address(d, 4) - a) / (el * u64::from(k));
            assert_eq!(a_row, u64::from(first));
            // Rows and columns through the shared replay, whose lines start
            // at column zero of a tile.
            let mut shifted = *d;
            for port in [137, 142, 147, 152] {
                shifted[port] += column;
            }
            shifted[58] += column;
            let r = replay::rows(&shifted, [k, n], [first; 2], n, &mut lines);
            assert!(r.c.iter().all(|c| r.a.contains(c)));
        }
    }
    assert!(lines.full(m));
    assert_eq!(g.descriptor(g.tile_count(), 0, 0), Err(Error::Tile));
}

const SHAPES: [[u32; 3]; 18] = [
    [256, 1152, 2048],
    [512, 1152, 640],
    [768, 1152, 2048],
    [1024, 2304, 4352],
    [1024, 8704, 1152],
    [1024, 4096, 1152],
    [1024, 128, 8192],
    [256, 128, 128],
    [512, 1152, 128],
    [768, 384, 256],
    [1024, 5120, 384],
    [512, 5248, 896],
    [256, 1152, 9216],
    [512, 5120, 17408],
    [768, 256, 33280],
    [1024, 32768, 32768],
    [1024, 128, 262144],
    [512, 1536, 262144],
];

fn walks(input: Input, dims @ [m, k, n]: [u32; 3], mut f: impl FnMut(Fp32Gemm, Gemm)) {
    let (wide, half) = (panel(input, dims), half(input, dims));
    assert_eq!(wide.tile_count(), m / 256 * n.div_ceil(512));
    f(wide, half);
    for height in [256, 512] {
        for width in [512, 1536, 8192, 17408, 32768] {
            for hold in [false, true] {
                let pair = (
                    wide.with_panel_walk(height, width, hold),
                    half.with_panel_walk(height, width, hold),
                );
                assert_eq!(pair.0.is_some(), pair.1.is_some());
                // BF16 inputs never hold A.
                let fits = m % height == 0 && (!hold || (input == FP8 && k <= 5120));
                assert_eq!(pair.0.is_some(), fits);
                let Some((x, y)) = pair.0.zip(pair.1) else {
                    continue;
                };
                assert_eq!(x.tile_shape(), [height, width]);
                assert_eq!(x.row_tile_count(), m / height);
                assert_eq!(x.tile_count(), m / height * n.div_ceil(width));
                f(x, y);
            }
        }
    }
}

#[test]
fn fp32_panels_differ_from_bf16_panels_only_in_the_store() {
    for dims in SHAPES {
        for input in INPUTS {
            walks(input, dims, |x, y| twin(&x, &y));
        }
    }
}

#[test]
fn fp32_panels_write_each_line_once_inside_their_output() {
    for dims in SHAPES {
        // The widest products repeat the walks of the narrower ones.
        if dims[2] > 100_000 {
            let g = panel(FP8, dims);
            replay_plan(&g.with_panel_walk(512, 32768, true).unwrap());
            continue;
        }
        for input in INPUTS {
            walks(input, dims, |x, _| replay_plan(&x));
        }
    }
}

#[test]
fn fp32_panels_check_the_extent_of_four_byte_elements() {
    for input in INPUTS {
        let dims @ [m, k, n] = [512, 1152, 640];
        let good = views(input, dims, 4);
        for i in 0..3 {
            let mut v = good;
            v[i].1 -= 1;
            assert_eq!(build(input, dims, v), Err(LayoutError::Capacity));
            for offset in [2, 4, 64] {
                let mut v = good;
                v[i].0 += offset;
                assert_eq!(build(input, dims, v), Err(Error::Address.into()));
            }
            for stride in [good[i].2 - 128, good[i].2 + 128] {
                let mut v = good;
                v[i] = (v[i].0, 1 << 30, stride);
                assert_eq!(build(input, dims, v), Err(LayoutError::Stride));
            }
        }
        // The capacity of a BF16 output is half of what the store needs.
        assert_eq!(
            build(input, dims, views(input, dims, 2)),
            Err(LayoutError::Capacity)
        );
        // An input behind the first half of C overlaps an FP32 store only.
        let mut v = good;
        v[0].0 = v[2].0 + 2 * u64::from(m * n);
        assert_eq!(build(input, dims, v), Err(Error::Overlap.into()));
        v[0].0 = v[2].0 + 4 * u64::from(m * n);
        assert!(build(input, dims, v).is_ok());
        for (dims, error) in [
            ([128, k, n], LayoutError::Matrix(Error::Rows)),
            ([640, k, n], LayoutError::Matrix(Error::Rows)),
            ([1280, k, n], LayoutError::Matrix(Error::Rows)),
            ([m, 64, n], LayoutError::Reduction),
            ([m, 1216, n], LayoutError::Reduction),
            ([m, 32896, n], LayoutError::Reduction),
            ([m, k, 0], LayoutError::Columns),
            ([m, k, 704], LayoutError::Columns),
            ([m, k, 262144 + 128], LayoutError::Columns),
        ] {
            assert_eq!(build(input, dims, views(input, dims, 4)), Err(error));
        }
    }
    for biases in [(7, 11), (3, 7), (15, 15)] {
        let input = Input::Fp8_143 {
            bias_a: biases.0,
            bias_b: biases.1,
        };
        let dims = [512, 1152, 640];
        let got = build(input, dims, views(input, dims, 4));
        assert_eq!(got, Err(Error::Bias.into()));
    }
}

#[test]
fn fp32_panels_read_only_a_from_sram() {
    for input in INPUTS {
        for m in [256, 512, 768, 1024] {
            let dims @ [_, _, n] = [m, 1152, 640];
            let mut v = views(input, dims, 4);
            for i in [1, 2] {
                let mut v = v;
                v[i].0 = HOT;
                assert_eq!(build(input, dims, v), Err(Error::Address.into()));
            }
            v[0].0 = HOT;
            let g = build(input, dims, v);
            if m == 768 {
                assert_eq!(g, Err(Error::Address.into()));
                continue;
            }
            let g = g.unwrap();
            assert_eq!(g.requires_stock_tiling(), m > 256);
            replay_plan(&g);
            // B stays in HBM after a rebind as well.
            assert_eq!(g.with_b_address(HOT + (32 << 20)), Err(Error::Address));
            assert_eq!(g.with_b_address(BASE[1] + 64), Err(Error::Address));
            let inside = BASE[2] + 4 * u64::from(m * n) - 128;
            assert_eq!(g.with_b_address(inside), Err(Error::Overlap));
            replay_plan(&g.with_b_address(BASE[1] + 128).unwrap());
            v[0].0 = HOT + SRAM_SIZE - 128;
            assert_eq!(build(input, dims, v), Err(Error::Address.into()));
        }
    }
}

#[test]
fn a_panel_walk_and_the_other_row_mappings_replace_each_other() {
    for input in INPUTS {
        let dims @ [m, k, n] = [1024, 512, 4096];
        let g = panel(input, dims);
        for (height, width) in [
            (0, 512),
            (128, 512),
            (1024, 512),
            (256, 0),
            (256, 640),
            (256, 32768 + 512),
        ] {
            assert!(g.with_panel_walk(height, width, false).is_none());
        }
        let [a, b, c] = views(input, dims, 4);
        let c = Fp32Matrix::new(c.0, c.1, c.2);
        let plain = if input == FP8 {
            let [a, b] = [a, b].map(|v| Fp8Matrix::new(v.0, v.1, v.2, 7));
            Fp32Gemm::fp8_143(m, k, n, BLayout::Nk, a, b, c)
        } else {
            let [a, b] = [a, b].map(|v| Bf16Matrix::new(v.0, v.1, v.2));
            Fp32Gemm::new(m, k, n, BLayout::Nk, a, b, c)
        }
        .unwrap();
        // The last call decides, whichever plan it started from.
        let walked = g.with_panel_walk(512, 4096, false).unwrap();
        for g in [g, walked] {
            assert!(g.is_panel() && !g.is_short_rows() && !g.splits_rows());
            for (from_panel, from_tiles) in [
                (g.with_row_block(256), plain.with_row_block(256)),
                (g.with_row_block(512), plain.with_row_block(512)),
                (g.with_row_loop(), plain.with_row_loop()),
                (g.with_diagonal_halves(), plain.with_diagonal_halves()),
            ] {
                let other = from_panel.unwrap();
                assert_eq!(Some(other), from_tiles);
                assert!(!other.is_panel());
                assert!(other.with_panel_walk(512, 512, false).is_none());
            }
            assert!(g.with_split_rows().is_none());
            assert!(g.with_split_loop(false).is_none());
            assert!(g.with_tall_rows().is_none(), "N = 4096");
            assert!(PairedReduction::fp32(g).is_none());
            assert_eq!(g.without_short_rows(), g);
        }
        // An ordinary product never becomes a panel by its walk alone.
        assert!(!plain.is_panel());
        assert!(plain.with_panel_walk(256, 512, false).is_none());
    }
    // The tall walk takes the narrow BF16 products.
    let g = panel(Input::Bf16, [768, 512, 256]);
    let tall = g.with_tall_rows().unwrap();
    assert!(!tall.is_panel() && tall.tile_count() == 3);
}

#[test]
fn fp32_panels_take_part_in_batches_by_their_four_byte_output() {
    let dims @ [m, _, n] = [256, 1152, 640];
    let first = panel(Input::Bf16, dims);
    let at = |c: u64| {
        let mut v = views(Input::Bf16, dims, 4);
        v[2].0 = c;
        build(Input::Bf16, dims, v).unwrap()
    };
    let bytes = 4 * u64::from(m * n);
    let plans: Vec<_> = [bytes / 2, bytes - 128, bytes]
        .map(|step| at(BASE[2] + step))
        .to_vec();
    for (second, ok) in plans.into_iter().zip([false, false, true]) {
        assert_eq!(Fp32Batch::new(&[first, second]).is_ok(), ok);
    }
}
