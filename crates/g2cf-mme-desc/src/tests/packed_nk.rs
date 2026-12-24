// SPDX-License-Identifier: MIT OR Apache-2.0
//! Packed transposed right operand with a single output conversion.
use super::*;

fn plan(m: u32, k: u32, n: u32, fp8: bool) -> Result<Gemm, LayoutError> {
    let len = |r, c| u64::from(r) * u64::from(c);
    let c = Bf16Matrix::new(C, 2 * len(m, n), n);
    if fp8 {
        Gemm::fp8_143_long_nk(
            m,
            k,
            n,
            Fp8Matrix::new(A, len(m, k), k, 7),
            Fp8Matrix::new(B, len(n, k), k, 11),
            c,
        )
    } else {
        Gemm::bf16_long_nk(
            m,
            k,
            n,
            Bf16Matrix::new(A, 2 * len(m, k), k),
            Bf16Matrix::new(B, 2 * len(n, k), k),
            c,
        )
    }
}

#[test]
fn packed_nk_dimensions_preserve_one_full_reduction_and_column_offsets() {
    for fp8 in [false, true] {
        for m in [1, 2, 7, 8, 15, 16] {
            for k in (4096..=32768).step_by(128) {
                let n = 1536;
                let g = plan(m, k, n, fp8).unwrap();
                let bytes = if fp8 { 1u64 } else { 2 };
                assert_eq!(g.dimensions(), [m, k, n]);
                assert_eq!(g.b_layout(), BLayout::Nk);
                assert_eq!(g.row_strides(), [k, k, n]);
                assert_eq!(
                    g.matrix_spans(),
                    [
                        (A, bytes * u64::from(m * k)),
                        (B, bytes * u64::from(n * k)),
                        (C, u64::from(m * n * 2))
                    ]
                );
                assert_eq!(g.tile_count(), 2);
                for tile in 0..2 {
                    let cols = if tile == 0 { 1024 } else { 512 };
                    for cp in 0..2 {
                        let desc = g.descriptor(tile, cp, 0).unwrap();
                        let d = desc.words();
                        assert_eq!(address(d, 2), C + 2048 * u64::from(tile));
                        assert_eq!(address(d, 4), A);
                        assert_eq!(address(d, 6), B + bytes * 1024 * u64::from(tile * k));
                        assert_eq!((d[14], d[15], d[24]), (k, m * k, k));
                        assert_eq!(
                            (d[36], d[37], d[46], d[47], d[50]),
                            (k, k * cols, k, k * cols, k)
                        );
                        assert_eq!((d[58], d[59], d[72]), (cols, m * n, n * (1 + tile)));
                        assert_eq!(d[10] & 3, 3);
                        assert_eq!(d[10] & (1 << 21), 1 << 21);
                        assert_eq!(d[8] & 0x3f, 0);
                    }
                }
                assert_eq!(
                    g.with_b_address(B + 128).unwrap().matrix_spans()[1].0,
                    B + 128
                );
                if !fp8 || k > MAX_FP8_K {
                    assert_eq!(g.with_b_address(B + 2), Err(Error::Address));
                    // FP8-143 B stays in HBM. BF16 B may move to SRAM.
                    let sram = g.with_b_address(SRAM_BASE_ADDR);
                    if fp8 {
                        assert_eq!(sram, Err(Error::Address));
                    } else if 2 * u64::from(n * k) <= SRAM_SIZE {
                        assert_eq!(sram.unwrap().matrix_spans()[1].0, SRAM_BASE_ADDR);
                    } else {
                        assert_eq!(sram, Err(Error::Address));
                    }
                }
            }
        }
    }
}

#[test]
fn packed_nk_boundaries_and_view_checks_do_not_expand_other_constructors() {
    for fp8 in [false, true] {
        for m in [0, 257] {
            assert_eq!(
                plan(m, 8192, 512, fp8),
                Err(LayoutError::Matrix(Error::Rows))
            );
        }
        for k in [0, 64, 4128, 8321, 32896] {
            assert_eq!(plan(1, k, 512, fp8), Err(LayoutError::Reduction));
        }
        for n in [0, 64, 513] {
            assert_eq!(plan(1, 8192, n, fp8), Err(LayoutError::Columns));
        }
    }
    let k = 8320;
    let n = 512;
    let a = Bf16Matrix::new(A, 2 * k as u64, k);
    let b = Bf16Matrix::new(B, 2 * (n * k) as u64, k);
    let c = Bf16Matrix::new(C, 2 * n as u64, n);
    let run = |a, b, c| Gemm::bf16_long_nk(1, k, n, a, b, c);
    for i in 0..3 {
        let mut v = [a, b, c];
        let call = |[a, b, c]: [Bf16Matrix; 3]| run(a, b, c);
        v[i].bytes -= 1;
        assert_eq!(call(v), Err(LayoutError::Capacity));
        v = [a, b, c];
        v[i].address += 2;
        assert_eq!(call(v), Err(LayoutError::Matrix(Error::Address)));
        v = [a, b, c];
        v[i].address = SRAM_BASE_ADDR;
        if i == 1 {
            assert!(call(v).is_ok());
        } else {
            assert_eq!(call(v), Err(LayoutError::Matrix(Error::Address)));
        }
        v = [a, b, c];
        v[i].row_stride += 128;
        assert_eq!(call(v), Err(LayoutError::Stride));
    }
    assert_eq!(
        run(a, b, Bf16Matrix::new(B, c.bytes, n)),
        Err(LayoutError::Matrix(Error::Overlap))
    );
    assert_eq!(Gemm::bf16(1, k, n, a, b, c), Err(LayoutError::Reduction));
    let a = Fp8Matrix::new(A, k as u64, k, 7);
    let b = Fp8Matrix::new(B, (n * k) as u64, k, 7);
    assert_eq!(
        Gemm::fp8_143(1, k, n, BLayout::Nk, a, b, c),
        Err(LayoutError::Reduction)
    );
    assert!(Gemm::fp8_143_long_nk(1, k, n, Fp8Matrix { bias: 0, ..a }, b, c).is_err());
    assert!(Gemm::fp8_143_long_nk(1, k, n, a, Fp8Matrix { bias: 0, ..b }, c).is_err());
}

#[test]
fn packed_tall_row_tiles_preserve_k_and_restart_columns() {
    for fp in [false, true] {
        let bpe = if fp { 1 } else { 2 };
        for rows in [17u32, 32, 63, 64, 65, 127, 128, 129, 255, 256] {
            for (k, n) in [(4096, 512), (8320, 1536), (32768, 17 * 1024)] {
                let g = plan(rows, k, n, fp).unwrap();
                let cols = n.div_ceil(1024);
                assert_eq!(g.tile_count(), cols * rows.div_ceil(64));
                for tile in 0..g.tile_count() {
                    let r = (tile / cols) * 64;
                    let x = (tile % cols) * 1024;
                    let h = (rows - r).min(64);
                    let w = (n - x).min(1024);
                    for engine in 0..2 {
                        let desc = g.descriptor(tile, engine, 0).unwrap();
                        let d = desc.words();
                        assert_eq!(address(d, 2), C + 2 * u64::from(r * n + x));
                        assert_eq!(address(d, 4), A + bpe * u64::from(r * k));
                        assert_eq!(address(d, 6), B + bpe * u64::from(x * k));
                        assert_eq!((d[14], d[15], d[24]), (k, h * k, k));
                        assert_eq!((d[36], d[37], d[46], d[50]), (k, k * w, k, k));
                        assert_eq!((d[58], d[59]), (w, h * n));
                        assert_eq!(d[8] & 0x3f, 0);
                        assert_eq!(d[10] & (1 << 21), 1 << 21);
                    }
                }
            }
        }
    }
}

#[test]
fn tall_nk_agus_cover_all_input_rows_per_engine_and_each_output_once() {
    for fp in [false, true] {
        for m in [16, 64, 127, 129, 255] {
            assert!(plan(m, 4096, 512, fp).unwrap().with_tall_nk().is_none());
        }
        for m in [128, 256] {
            for k in [4096, 4224, 8192, 16512, 32768] {
                for n in [512, 1024, 4608, 16896, 33280] {
                    let base = plan(m, k, n, fp).unwrap();
                    let g = base.with_tall_nk().unwrap();
                    assert_eq!(g.matrix_spans(), base.matrix_spans());
                    assert_eq!(g.tile_count(), n / 512);
                    assert_eq!(g.with_b_address(B + 2), Err(Error::Address));
                    let bytes = if fp { 1 } else { 2 };
                    for tile in 0..g.tile_count() {
                        let col = tile * 512;
                        let mut writers = [0u8; 256];
                        let mut weights = [0u8; 512];
                        for cp in 0..2 {
                            let desc = g.descriptor(tile, cp, 0).unwrap();
                            let d = desc.words();
                            let ptr = |i: usize| u64::from(d[i]) | (u64::from(d[i + 1]) << 32);
                            assert_eq!(
                                (ptr(2), ptr(4), ptr(6)),
                                (
                                    C + u64::from(col) * 2,
                                    A,
                                    B + u64::from(col) * u64::from(k) * bytes
                                )
                            );
                            assert_eq!(
                                (d[14], d[15], d[36], d[37], d[58], d[59]),
                                (k, m * k, k, 512 * k, 512, m * n)
                            );
                            assert_eq!((d[135], d[136], d[157]), (m / 4 - 1, 63, m / 2 - 1));
                            assert_eq!((d[158], d[163], d[8] & 63), (0, 0, 0));
                            assert_eq!((d[10] >> 11 & 31, d[10] >> 16 & 31), (0x11, 0x0c));
                            let mut inputs = [0u8; 256];
                            for i in (85..135).step_by(5) {
                                let port = (i - 85) / 10;
                                let read_a = d[10] & (1 << (11 + port)) != 0;
                                let read_b = d[10] & (1 << (16 + port)) != 0;
                                if !(read_a || read_b) {
                                    continue;
                                }
                                assert_eq!((d[i], d[i + 2]), (0, 0));
                                assert_ne!(read_a, read_b);
                                let (count, step) = if read_a {
                                    (d[135], d[28])
                                } else {
                                    (d[136], d[50])
                                };
                                for t in 0..=count {
                                    let y = d[i + 1] + t * step;
                                    assert_eq!(y % k, 0);
                                    let j = y / k;
                                    if read_a {
                                        assert!(j < m);
                                        inputs[j as usize] += 1;
                                    } else {
                                        assert_eq!(j / 256, cp);
                                        weights[j as usize] += 1;
                                    }
                                }
                            }
                            assert!(inputs[..m as usize].iter().all(|&v| v == 1));
                            for i in (137..157).step_by(5) {
                                let x = d[i];
                                assert_eq!((x / 256, x % 128, d[i + 2]), (cp, 0, 0));
                                for t in 0..=d[157] {
                                    let y = d[i + 1] + t * d[72];
                                    assert_eq!(y % n, 0);
                                    assert!(y / n < m);
                                    let old = &mut writers[(y / n) as usize];
                                    let bit = 1 << (x / 128);
                                    assert_eq!(*old & bit, 0);
                                    *old |= bit;
                                }
                            }
                        }
                        assert!(weights.iter().all(|&v| v == 1));
                        assert!(writers[..m as usize].iter().all(|&v| v == 15));
                    }
                }
            }
        }
    }
}

#[test]
fn bf16_b_in_sram_changes_only_its_address() {
    let end = SRAM_BASE_ADDR + SRAM_SIZE;
    for (m, k, n, limit) in [
        (1, 128, 384, None),
        (16, 1024, 16384, Some(32768)),
        (8, 6656, 2560, Some(2048)),
        (16, 4096, 4096, Some(32768)),
        (16, 19968, 896, None),
        (256, 32768, 512, None),
    ] {
        let base = plan(m, k, n, false).unwrap();
        let hbm = limit.map_or(base, |w| base.with_repeated_nk(w).unwrap());
        let bytes = 2 * u64::from(n) * u64::from(k);
        let at = |b| {
            let len = |r: u32, c: u32| 2 * u64::from(r) * u64::from(c);
            let a = Bf16Matrix::new(A, len(m, k), k);
            let c = Bf16Matrix::new(C, len(m, n), n);
            let g = Gemm::bf16_long_nk(m, k, n, a, Bf16Matrix::new(b, bytes, k), c)?;
            Ok::<_, LayoutError>(limit.map_or(g, |w| g.with_repeated_nk(w).unwrap()))
        };
        // The first and the last place in SRAM.
        for b in [SRAM_BASE_ADDR, end - bytes] {
            let g = at(b).unwrap();
            assert_eq!(hbm.with_b_address(b), Ok(g));
            assert_eq!(g.with_b_address(B), Ok(hbm));
            assert_eq!(g.matrix_spans()[1], (b, bytes));
            assert_eq!(g.tile_count(), hbm.tile_count());
            for tile in 0..g.tile_count() {
                for engine in 0..2 {
                    let [x, y] = [g, hbm].map(|g| g.descriptor(tile, engine, 0).unwrap());
                    let (x, y) = (x.words(), y.words());
                    assert_eq!(address(x, 6) - b, address(y, 6) - B);
                    for i in (0..WORDS).filter(|i| !matches!(i, 6 | 7)) {
                        assert_eq!(x[i], y[i], "word {i}");
                    }
                }
            }
        }
        // Past either end, off a line and below the base.
        for b in [
            end - bytes + 128,
            end,
            SRAM_BASE_ADDR - 128,
            SRAM_BASE_ADDR + 64,
        ] {
            assert_eq!(at(b), Err(LayoutError::Matrix(Error::Address)), "{b:#x}");
            assert_eq!(hbm.with_b_address(b), Err(Error::Address), "{b:#x}");
        }
    }
    // Other walks and FP8-143 keep B in HBM.
    let tall = plan(128, 4096, 512, false).unwrap().with_tall_nk().unwrap();
    assert_eq!(tall.with_b_address(SRAM_BASE_ADDR), Err(Error::Address));
    let moved = plan(128, 4096, 512, false).unwrap();
    let moved = moved.with_b_address(SRAM_BASE_ADDR).unwrap();
    assert!(moved.with_tall_nk().is_none());
    let (a, c) = (
        Fp8Matrix::new(A, 8320, 8320, 7),
        Bf16Matrix::new(C, 1024, 512),
    );
    let b = Fp8Matrix::new(SRAM_BASE_ADDR, 512 * 8320, 8320, 7);
    assert_eq!(
        Gemm::fp8_143_long_nk(1, 8320, 512, a, b, c),
        Err(LayoutError::Matrix(Error::Address))
    );
}
