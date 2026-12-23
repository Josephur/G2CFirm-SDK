// SPDX-License-Identifier: MIT OR Apache-2.0
//! Independent walk of the one-pass 128-row mapping, from register words.
use super::*;

#[derive(Clone, Copy)]
struct Shape {
    dims: [u32; 3],
    layout: BLayout,
    pad: [u32; 3],
    bases: [u64; 3],
    bias: Option<u8>,
}

fn shape(n: u32, fp8: bool) -> Shape {
    Shape {
        dims: [128, 4096, n],
        layout: BLayout::Kn,
        pad: [0; 3],
        bases: [A, B, C],
        bias: fp8.then_some(7),
    }
}

impl Shape {
    fn plan(self) -> Fp32Gemm {
        let [m, k, n] = self.dims;
        let (b_rows, width) = if self.layout == BLayout::Nk {
            (n, k)
        } else {
            (k, n)
        };
        let [a, b, c] = self.bases;
        let [lda, ldb, ldc] = [k + self.pad[0], width + self.pad[1], n + self.pad[2]];
        let size = |rows: u32, step: u32| u64::from(rows) * u64::from(step);
        let c = Fp32Matrix::new(c, size(m, ldc) * 4, ldc);
        if let Some(bias) = self.bias {
            Fp32Gemm::fp8_143(
                m,
                k,
                n,
                self.layout,
                Fp8Matrix::new(a, size(m, lda), lda, bias),
                Fp8Matrix::new(b, size(b_rows, ldb), ldb, 7),
                c,
            )
        } else {
            Fp32Gemm::new(
                m,
                k,
                n,
                self.layout,
                Bf16Matrix::new(a, size(m, lda) * 2, lda),
                Bf16Matrix::new(b, size(b_rows, ldb) * 2, ldb),
                c,
            )
        }
        .unwrap()
    }
}

/// Both cores of an engine supply 64 interleaved A rows to each other. Four B
/// ports per core supply 256 columns, and FP8 ports pair up on K rows. Check
/// that every operand line is read, and every output line written, exactly
/// once per column walk and only inside the matrices.
fn walk(g: Fp32Gemm) {
    let [m, k, n] = g.dimensions();
    let bytes = g.input().bytes();
    let line = 128 / bytes;
    assert_eq!((g.tile_count(), g.row_tile_count()), (1, 1));
    let mut stored = [0u8; 128 * 16];
    for engine in 0..2 {
        let desc = g.descriptor(0, engine, 0).unwrap();
        let d = desc.words();
        assert_eq!(address(d, 2), C);
        assert_eq!(address(d, 4), A);
        assert_eq!(address(d, 6), B);
        let walks = (d[158] & 0xff) + 1;
        assert_eq!((walks, d[158] >> 8), (n / 1024, 0));
        // FP8 A stays in the input buffers. BF16 A is read again.
        let kept = bytes == 1 && walks > 1;
        assert_eq!(d[163], if kept { walks - 1 } else { 0 });
        assert_eq!(d[8] & 0x3f, u32::from(kept));
        // Only B and C advance by one full walk. A stays put.
        assert_eq!((d[19], d[41], d[63]), (0, 1024, 1024));
        assert_eq!((d[14], d[15], d[24]), (k, m * k, k));
        assert_eq!((d[36], d[37]), (n, k * n));
        assert_eq!((d[58], d[59]), (n, m * n));
        assert_eq!((d[135], d[136], d[157]), (63, k * bytes / 2 - 1, 127));
        assert_eq!((d[10] >> 11 & 31, d[10] >> 16 & 31), (1, 0x1e));

        let mut rows = [0u8; 128];
        for side in 0..2 {
            let base = d[85 + 5 * side + 1];
            assert_eq!(d[85 + 5 * side], 0);
            for i in 0..=d[135] {
                let at = base + i * d[28];
                assert!(at < d[15] && at.is_multiple_of(k));
                rows[(at / k) as usize] += 1;
            }
            // Side zero owns even rows, as in the 64-row routing.
            assert_eq!(base / k, side as u32);
        }
        assert!(rows.iter().all(|&v| v == 1));

        for walk in 0..walks {
            let mut read = [0u8; 4096 * 16];
            for side in 0..2 {
                for port in 1..5 {
                    let q = 85 + 5 * side + 10 * port;
                    for i in 0..=d[136] {
                        let row = d[q + 1] + i * d[50];
                        let col = d[q] + walk * d[41];
                        assert!(row < d[37] && row.is_multiple_of(n));
                        assert!(col < d[36] && col.is_multiple_of(line));
                        let local = (row / n) * (1024 / line) + (col - walk * 1024) / line;
                        read[local as usize] += 1;
                    }
                }
                for port in 0..2 {
                    let q = 137 + 5 * side + 10 * port;
                    for i in 0..=d[157] {
                        let row = d[76] + d[q + 1] + i * d[72];
                        let col = d[q] + walk * d[63];
                        assert!(row < d[59] && col < d[58]);
                        stored[((row + col) / 128) as usize] += 1;
                    }
                }
            }
            // Each engine reads its own half of the columns.
            for (i, &count) in read[..(k * 1024 / line) as usize].iter().enumerate() {
                let half = i as u32 % (1024 / line) / (512 / line);
                assert_eq!(u32::from(count), u32::from(half == engine));
            }
        }
    }
    assert!(stored[..(m * n / 128) as usize].iter().all(|&v| v == 1));
}

#[test]
fn one_activation_reads_each_operand_line_and_writes_c_once() {
    for fp8 in [false, true] {
        for n in [1024, 2048] {
            let g = shape(n, fp8).plan();
            assert!(g.is_short_rows());
            walk(g);
            assert_eq!(g.descriptor(1, 0, 0), Err(Error::Tile));
            assert_eq!(g.descriptor(0, 2, 0), Err(Error::Engine));
            assert_eq!(g.descriptor(0, 0, 1), Err(Error::Sob));
            for engine in 0..2 {
                // The completion protocol matches the ordinary tiles.
                let tiles = g.without_short_rows();
                assert_eq!(
                    g.descriptor(0, engine, 0).unwrap().words()[80..85],
                    tiles.descriptor(0, engine, 0).unwrap().words()[80..85]
                );
            }
        }
    }
}

#[test]
fn opt_out_restores_the_64_row_tiles() {
    for fp8 in [false, true] {
        for n in [1024, 2048] {
            let g = shape(n, fp8).plan();
            let tiles = g.without_short_rows();
            assert!(!tiles.is_short_rows());
            assert_eq!(tiles.without_short_rows(), tiles);
            assert_eq!(tiles.matrix_spans(), g.matrix_spans());
            assert_eq!(tiles.tile_count(), 2 * n / 1024);
            assert_eq!(tiles.row_tile_count(), 2);
            // Other biases never select the short mapping, so they give
            // independently constructed tiles.
            for tile in 0..tiles.tile_count() {
                for engine in 0..2 {
                    let desc = tiles.descriptor(tile, engine, 0).unwrap();
                    let d = desc.words();
                    let row = tile / (n / 1024) * 64;
                    assert_eq!(
                        address(d, 2),
                        C + u64::from(row * n + tile % (n / 1024) * 1024) * 4
                    );
                    assert_eq!((d[15], d[59]), (64 * 4096, 64 * n));
                    if fp8 {
                        let other = Shape {
                            bias: Some(11),
                            ..shape(n, true)
                        };
                        let mut want = *other.plan().descriptor(tile, engine, 0).unwrap().words();
                        want[164] = d[164];
                        assert_eq!(*d, want);
                    }
                }
            }
        }
    }
}

#[test]
fn other_products_keep_the_ordinary_tiles() {
    for fp8 in [false, true] {
        let base = shape(1024, fp8);
        let dims = [
            [64, 4096, 1024],
            [127, 4096, 1024],
            [129, 4096, 1024],
            [256, 4096, 1024],
            [128, 3968, 1024],
            [128, 4224, 1024],
            [128, 8192, 1024],
            [128, 2048, 1024],
            [128, 4096, 512],
            [128, 4096, 1023],
            [128, 4096, 1025],
            [128, 4096, 1536],
            [128, 4096, 3072],
        ];
        let mut others = [base; 13]
            .into_iter()
            .zip(dims)
            .map(|(s, dims)| Shape { dims, ..s });
        assert!(others.all(|s| !s.plan().is_short_rows()));
        let step = |i: usize, by: u64| {
            let mut s = base;
            s.bases[i] += by;
            s
        };
        for i in 0..3 {
            let mut pitched = base;
            pitched.pad[i] = 128;
            assert!(!pitched.plan().is_short_rows());
            assert!(!step(i, 4).plan().is_short_rows());
            assert!(!step(i, 64).plan().is_short_rows());
            assert!(step(i, 128).plan().is_short_rows());
            let mut hot = base;
            hot.bases[i] = SRAM_BASE_ADDR;
            assert_eq!(hot.plan().is_short_rows(), i != 2);
        }
        let nk = Shape {
            layout: BLayout::Nk,
            ..base
        };
        assert!(!nk.plan().is_short_rows());
        if fp8 {
            for bias in [3, 11, 15] {
                let other = Shape {
                    bias: Some(bias),
                    ..base
                };
                assert!(!other.plan().is_short_rows());
            }
        }
        // Unsafe B bases are refused, and other row mappings do not apply.
        let g = base.plan();
        assert_eq!(g.with_b_address(B + 64), Err(Error::Address));
        assert_eq!(g.with_b_address(C), Err(Error::Overlap));
        assert!(g.with_b_address(SRAM_BASE_ADDR).unwrap().is_short_rows());
        assert!(g.with_b_address(SRAM_BASE_ADDR + SRAM_SIZE - 128).is_err());
        assert!(g.without_short_rows().with_b_address(B + 64).is_ok());
        assert!(g.with_tall_rows().is_none() && g.with_split_rows().is_none());
    }
}
