// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

// FNV-1a on every emitted byte, including 64-bit bases and both patched
// SOBs. Generated before the layout extension (5770bcbb, both engines).
#[test]
fn legacy_descriptor_streams() {
    let mut streams = [0xcbf2_9ce4_8422_2325u64; 3];
    let mut absorb = |index: usize, plan: Gemm| {
        for tile in 0..plan.tile_count() {
            for engine in 0..2 {
                let d = plan
                    .descriptor(tile, engine, 0xfc10_0010 + 4 * engine)
                    .unwrap();
                for byte in d.to_le_bytes() {
                    streams[index] =
                        (streams[index] ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
                }
            }
        }
    };
    for m in 1..=MAX_M {
        for input in [Input::Bf16, FP8] {
            absorb(0, plan(m, input));
        }
    }
    for m in [1, 32, 33, 64, 65, MAX_M] {
        for k in (128..=2048).step_by(128) {
            for n in (1024..=4096).step_by(1024) {
                absorb(1, Gemm::contiguous(m, k, n, FP8, A, B, C).unwrap());
            }
        }
        for k in [64, 1024, K, 4096, MAX_BF16_K] {
            for n in [1, 129, 256, 257, 512, 513, N, 2051, 4097] {
                for pad in [0, 3] {
                    let view = |address, width| Bf16Matrix::new(address, 1 << 29, width + pad);
                    absorb(
                        2,
                        Gemm::bf16(m, k, n, view(A, k), view(B, n), view(C, n)).unwrap(),
                    );
                }
            }
        }
    }
    assert_eq!(
        streams,
        [
            0xfaf7_32e1_dfeb_375d,
            0x1718_0c29_9c73_e53d,
            0xc936_4131_71d6_c5f9
        ]
    );
}

fn fp8_views(
    [m, k, n]: [u32; 3],
    order: BLayout,
    [lda, ldb, ldc]: [u32; 3],
) -> (Fp8Matrix, Fp8Matrix, Bf16Matrix, Fp32Matrix) {
    let (h, w) = if order == BLayout::Nk { (n, k) } else { (k, n) };
    let span = |rows: u32, pitch: u32, width: u32| {
        u64::from(rows - 1) * u64::from(pitch) + u64::from(width)
    };
    (
        Fp8Matrix::new(A, span(m, lda, k), lda, 7),
        Fp8Matrix::new(B, span(h, ldb, w), ldb, 7),
        Bf16Matrix::new(C, 2 * span(m, ldc, n), ldc),
        Fp32Matrix::new(C, 4 * span(m, ldc, n), ldc),
    )
}

#[test]
fn packed_apis_emit_identical_bytes() {
    let compare = |old: Gemm, new: Gemm| {
        assert_eq!(old.tile_count(), new.tile_count());
        for tile in 0..old.tile_count() {
            for engine in 0..2 {
                let bytes = |g: Gemm| {
                    g.descriptor(tile, engine, 0xfc10_0010 + engine * 4)
                        .unwrap()
                        .to_le_bytes()
                };
                assert_eq!(bytes(old), bytes(new));
            }
        }
    };
    let packed = |m, k, n| {
        let (a, b, c, _) = fp8_views([m, k, n], BLayout::Kn, [k, n, n]);
        Gemm::fp8_143(m, k, n, BLayout::Kn, a, b, c).unwrap()
    };
    for m in 1..=MAX_M {
        compare(plan(m, FP8), packed(m, K, N));
        compare(
            plan(m, Input::Bf16),
            Gemm::bf16(
                m,
                K,
                N,
                Bf16Matrix::new(A, u64::from(2 * m * K), K),
                Bf16Matrix::new(B, u64::from(2 * K * N), N),
                Bf16Matrix::new(C, u64::from(2 * m * N), N),
            )
            .unwrap(),
        );
    }
    for m in [1, 32, 33, 64, 65, MAX_M] {
        for k in (128..=2048).step_by(128) {
            for n in (1024..=4096).step_by(1024) {
                compare(
                    Gemm::contiguous(m, k, n, FP8, A, B, C).unwrap(),
                    packed(m, k, n),
                );
            }
        }
    }
}

#[test]
fn per_operand_bias_and_view_bounds() {
    for layout in [BLayout::Kn, BLayout::Nk] {
        let (m, k, n) = (3, 128, 257);
        let ldb = if layout == BLayout::Kn { n + 5 } else { k + 7 };
        let (a, b, c, d) = fp8_views([m, k, n], layout, [k + 3, ldb, n + 11]);
        let bf = |a, b, c| Gemm::fp8_143(m, k, n, layout, a, b, c);
        let fp = |a, b, d| Fp32Gemm::fp8_143(m, k, n, layout, a, b, d);
        for bias_a in [3, 7, 11, 15] {
            for bias_b in [3, 7, 11, 15] {
                let a = Fp8Matrix { bias: bias_a, ..a };
                let b = Fp8Matrix { bias: bias_b, ..b };
                let p = bf(a, b, c).unwrap();
                let q = fp(a, b, d).unwrap();
                assert_eq!(p.input(), Input::Fp8_143 { bias_a, bias_b });
                assert_eq!(q.input(), p.input());
                assert_eq!([p.b_layout(), q.b_layout()], [layout; 2]);
                assert_eq!(p.matrix_spans(), [(A, a.bytes), (B, b.bytes), (C, c.bytes)]);
                assert_eq!(q.matrix_spans(), [(A, a.bytes), (B, b.bytes), (C, d.bytes)]);
                for engine in 0..2 {
                    for desc in [p.descriptor(0, engine, 0), q.descriptor(0, engine, 0)] {
                        assert_eq!(
                            desc.unwrap().words()[(0xb298 - REG_BASE as usize) / 4],
                            u32::from(bias_a) | (u32::from(bias_b) << 4)
                        );
                    }
                }
            }
        }
        for bias in 0..=u8::MAX {
            if !matches!(bias, 3 | 7 | 11 | 15) {
                for (aa, bb) in [(Fp8Matrix { bias, ..a }, b), (a, Fp8Matrix { bias, ..b })] {
                    assert_eq!(bf(aa, bb, c), Err(Error::Bias.into()));
                    assert_eq!(fp(aa, bb, d), Err(Error::Bias.into()));
                }
            }
        }
        let b_max = if layout == BLayout::Kn {
            i32::MAX as u32 / (2 * k)
        } else {
            i32::MAX as u32 / 4096
        };
        for (aa, bb, error) in [
            (
                Fp8Matrix {
                    bytes: a.bytes - 1,
                    ..a
                },
                b,
                LayoutError::Capacity,
            ),
            (
                a,
                Fp8Matrix {
                    bytes: b.bytes - 1,
                    ..b
                },
                LayoutError::Capacity,
            ),
            (
                Fp8Matrix {
                    row_stride: k - 1,
                    ..a
                },
                b,
                LayoutError::Stride,
            ),
            (
                a,
                Fp8Matrix {
                    row_stride: k - 1,
                    ..b
                },
                LayoutError::Stride,
            ),
            (
                Fp8Matrix {
                    row_stride: i32::MAX as u32 / 256 + 1,
                    ..a
                },
                b,
                LayoutError::Overflow,
            ),
            (
                a,
                Fp8Matrix {
                    row_stride: b_max + 1,
                    ..b
                },
                LayoutError::Overflow,
            ),
            (
                a,
                Fp8Matrix {
                    address: u64::MAX - 1,
                    ..b
                },
                Error::Address.into(),
            ),
        ] {
            assert_eq!(bf(aa, bb, c), Err(error));
            assert_eq!(fp(aa, bb, d), Err(error));
        }
        // Both inputs are byte aligned. Test the last addressable byte and
        // check even unused declared capacity for aperture overrun.
        let last = Fp8Matrix {
            address: SRAM_BASE_ADDR + SRAM_SIZE - b.bytes,
            ..b
        };
        assert!(
            bf(
                Fp8Matrix {
                    address: A + 1,
                    ..a
                },
                last,
                c
            )
            .is_ok()
        );
        assert_eq!(
            bf(
                a,
                Fp8Matrix {
                    bytes: last.bytes + 1,
                    ..last
                },
                c
            ),
            Err(Error::Address.into())
        );
        assert_eq!(
            bf(
                a,
                b,
                Bf16Matrix {
                    address: C + 1,
                    ..c
                }
            ),
            Err(Error::Address.into())
        );
        assert_eq!(
            fp(
                a,
                b,
                Fp32Matrix {
                    address: C + 2,
                    ..d
                }
            ),
            Err(Error::Address.into())
        );
        for address in [A, (B + b.bytes - 1) & !3] {
            assert_eq!(
                bf(a, b, Bf16Matrix { address, ..c }),
                Err(Error::Overlap.into())
            );
            assert_eq!(
                fp(a, b, Fp32Matrix { address, ..d }),
                Err(Error::Overlap.into())
            );
        }
        assert_eq!(
            bf(
                a,
                b,
                Bf16Matrix {
                    bytes: c.bytes - 1,
                    ..c
                }
            ),
            Err(LayoutError::Capacity)
        );
        assert_eq!(
            fp(
                a,
                b,
                Fp32Matrix {
                    bytes: d.bytes - 1,
                    ..d
                }
            ),
            Err(LayoutError::Capacity)
        );
        assert_eq!(
            fp(
                a,
                b,
                Fp32Matrix {
                    row_stride: i32::MAX as u32 / 256 + 1,
                    ..d
                }
            ),
            Err(LayoutError::Overflow)
        );
        for k in [0, 64, 129, 8191, 8320] {
            assert_eq!(
                Gemm::fp8_143(m, k, n, layout, a, b, c),
                Err(LayoutError::Reduction)
            );
        }
        for m in [0, MAX_M + 1] {
            assert_eq!(
                Gemm::fp8_143(m, k, n, layout, a, b, c),
                Err(Error::Rows.into())
            );
        }
        assert_eq!(
            Gemm::fp8_143(m, k, 0, layout, a, b, c),
            Err(LayoutError::Columns)
        );
    }
}

// Reconstruct each engine's K coverage from the active B AGUs. A Kn port
// supplies one row parity for 128 columns, Nk a full K for up to 64 columns.
// Independently walk the A/C ports and require a single writer per C stripe.
fn walk(g: Gemm, c_bytes: u32) {
    let [m, k, n] = g.dimensions();
    let [lda, ldb, ldc] = g.row_strides();
    let trans = g.b_layout() == BLayout::Nk;
    let (mut row, mut col) = (0, 0);
    for tile in 0..g.tile_count() {
        let mut writers = [0u32; 64];
        let mut shape = [0; 2];
        for engine in 0..2 {
            let desc = g.descriptor(tile, engine, 0).unwrap();
            let d = desc.words();
            let (rows, cols) = (d[15] / lda, d[58]);
            if engine == 0 {
                shape = [rows, cols];
            }
            assert_eq!(shape, [rows, cols]);
            assert_eq!(address(d, 4), A + u64::from(row * lda));
            assert_eq!(
                address(d, 6),
                B + u64::from(col * if trans { ldb } else { 1 })
            );
            assert_eq!(address(d, 2), C + u64::from((row * ldc + col) * c_bytes));
            assert_eq!(d[10] >> 24, if c_bytes == 4 { 0xac } else { 0x9c });
            assert_eq!(d[10] & 3, if trans { 3 } else { 1 });
            assert_eq!((d[14], d[24], d[59]), (k, k, rows * ldc));
            let steps = d[158] + 1;
            assert_eq!(steps, cols.div_ceil(d[63]));
            assert_eq!(steps, d[163] + 1);
            if trans {
                assert_eq!(
                    (d[36], d[37], d[42], d[46], d[50]),
                    (k, cols * ldb, d[63] * ldb, k, ldb)
                );
                assert!(d[136] < 64);
            } else {
                assert_eq!(
                    (d[36], d[37], d[41], d[46], d[50], d[136] + 1),
                    (cols, k * ldb, d[63], 128, 2 * ldb, k / 2)
                );
            }
            let mut weights = [0u8; 4096];
            let mut inputs = 0u64;
            for i in (85..135).step_by(5) {
                let port = (i - 85) / 10;
                if d[10] & (1 << (11 + port)) != 0 && d[i + 2] < d[16] {
                    for t in 0..=d[135] {
                        let y = d[i + 1] + t * d[28];
                        if y < d[15] {
                            assert_eq!(y % lda, 0);
                            inputs |= 1 << (y / lda);
                        }
                    }
                }
                if d[10] & (1 << (16 + port)) == 0 || d[i + 2] >= d[38] {
                    continue;
                }
                assert_eq!(d[i + 1] % ldb, 0);
                for step in 0..steps {
                    if trans {
                        assert_eq!(d[i], 0);
                        let count = if step + 1 == steps { d[136] + 1 } else { 64 };
                        for t in 0..count {
                            let y = d[i + 1] + step * d[42] + t * d[50];
                            if y < d[37] {
                                let mask = &mut weights[(y / ldb) as usize];
                                assert_eq!(*mask, 0);
                                *mask = 3;
                            }
                        }
                    } else {
                        let x = d[i] + step * d[41];
                        let parity = d[i + 1] / ldb;
                        assert!(parity < 2);
                        assert_eq!(d[i + 1] + d[136] * d[50], (k - 2 + parity) * ldb);
                        for j in x..cols.min(x + d[46]) {
                            let mask = &mut weights[j as usize];
                            assert_eq!(*mask & (1 << parity), 0);
                            *mask |= 1 << parity;
                        }
                    }
                }
            }
            for i in (137..157).step_by(5) {
                if d[i + 2] >= d[60] {
                    continue;
                }
                for step in 0..steps {
                    let x = d[i] + step * d[63];
                    if x >= cols {
                        continue;
                    }
                    assert_eq!(x % 128, 0);
                    let active = 128.min(cols - x);
                    if step + 1 == steps {
                        assert!(d[68] >= 128 * ((i - 137) / 10) as u32 + active);
                    }
                    assert!(
                        weights[x as usize..(x + active) as usize]
                            .iter()
                            .all(|&mask| mask == 3)
                    );
                    for t in 0..=d[157] {
                        let y = d[i + 1] + t * d[72];
                        if y < d[59] {
                            assert_eq!(y % ldc, 0);
                            assert_ne!(inputs & (1 << (y / ldc)), 0);
                            let mask = &mut writers[(y / ldc) as usize];
                            let bit = 1 << (x / 128);
                            assert_eq!(*mask & bit, 0);
                            *mask |= bit;
                        }
                    }
                }
            }
        }
        let [h, w] = shape;
        let required = u32::MAX >> (32 - w.div_ceil(128));
        assert!(writers[..h as usize].iter().all(|&mask| mask == required));
        assert!(writers[h as usize..].iter().all(|&mask| mask == 0));
        col += w;
        assert!(col <= n && row + h <= m);
        if col == n {
            row += h;
            col = 0;
        }
    }
    assert_eq!((row, col), (m, 0));
}

#[test]
fn both_store_widths_clip_pitched_tails_and_walk_full_k() {
    for layout in [BLayout::Kn, BLayout::Nk] {
        for [m, k, n] in [
            [1, 128, 1],
            [3, 128, 63],
            [4, 256, 64],
            [5, 384, 65],
            [5, 512, 129],
            [7, 640, 256],
            [32, 768, 257],
            [33, 896, 321],
            [64, 1024, 512],
            [65, 1152, 513],
            [17, 2048, 1025],
            [65, 128, 1027],
            [3, 256, 4097],
            [1, MAX_FP8_K, 257],
            [MAX_M, 128, 1],
            [31, 512, 2051],
            [64, 1024, 4095],
            [33, 2176, 4096],
            [3, 8192, 8451],
        ] {
            for pad in [0, 3] {
                let ldb = if layout == BLayout::Nk { k + 7 } else { n + 7 };
                let (a, b, c, d) = fp8_views([m, k, n], layout, [k + pad, ldb, n + 11]);
                walk(Gemm::fp8_143(m, k, n, layout, a, b, c).unwrap(), 2);
                walk(Fp32Gemm::fp8_143(m, k, n, layout, a, b, d).unwrap().0, 4);
            }
        }
    }
}
