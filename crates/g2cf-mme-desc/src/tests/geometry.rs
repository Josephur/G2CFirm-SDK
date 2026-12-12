// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

fn views(m: u32, k: u32, n: u32, strides: [u32; 3]) -> [Bf16Matrix; 3] {
    let [a, b, c] = strides;
    let view = |address, rows, width, stride| {
        let bytes = ((rows as u64 - 1) * stride as u64 + width as u64) * 2;
        Bf16Matrix::new(address, bytes, stride)
    };
    [view(A, m, k, a), view(B, k, n, b), view(C, m, n, c)]
}

fn checked(m: u32, k: u32, n: u32, strides: [u32; 3]) -> Gemm {
    let [a, b, c] = views(m, k, n, strides);
    Gemm::bf16(m, k, n, a, b, c).unwrap()
}

// First-party offline SynapseAI 1.24.2 register fingerprints. Same
// normalization as OBSERVED. All rows use one paired activation.
#[rustfmt::skip]
const BF16_OBSERVED: &[(u32, u32, u32, [u64; 2])] = &[
    (1, 2048, 1024, [0xbf22c4110510a845, 0xce71d2a93229e405]),
    (1, 512, 2048, [0xa1896711354bcc9f, 0x275a54ff8e6daf5f]),
    (1, 8192, 256, [0x9a97fd8a3765b387, 0xfd1be33e7b553887]),
    (1, 4096, 1024, [0xb879cf68162eaf79, 0x1b4422877d2b0b39]),
    (1, 8192, 129, [0x92aff3f8ebe54bb8, 0xb48ea57cf8f73b78]),
    (1, 512, 641, [0x70c9e03bd49b0735, 0xe9c00e807a7a6e23]),
    (1, 512, 1025, [0xfbf4ef5de831f6eb, 0x7f5ee019632e97ab]),
    (1, 512, 3200, [0x1a189a54eb297c60, 0x9072ee0597135de9]),
    (5, 512, 321, [0x8db1fbe490254e2e, 0x1a00df330e75b2a8]),
    (1, 64, 4096, [0x65851ac5367f256f, 0x328c1f10890d4faf]),
    (16, 8192, 256, [0x3f8d4ae67983f378, 0x6fb9251f13ae6b98]),
    (33, 8192, 256, [0xa6bd8e84becbf63b, 0x1091aa623144467b]),
    (31, 4096, 512, [0x015b8266718fc6b0, 0x339c345463145af0]),
    (3, 1024, 769, [0x3224cf97b942656f, 0xc30b5a5ec0d025af]),
    (7, 1024, 2051, [0xd6653cf5e56ef9e2, 0x438020fb0fe296c4]),
    (9, 2048, 4096, [0x83fdb51e3eb54cda, 0x51d617189a7e9a1a]),
    (47, 1024, 1024, [0x0e0a93e023618db2, 0xbff8386faae79972]),
    (47, 1024, 2048, [0xb1ab14ec0d2a6378, 0xee14afb0bc98f6b8]),
    (64, 512, 2048, [0xfe99b038901ce7fc, 0x3d7e11ca4b478dbc]),
    (64, 8192, 1024, [0xba0b59e4b7a163c1, 0x07959aa0b050b301]),
];

#[test]
fn variable_products_match_offline_register_observations() {
    for &(m, k, n, expected) in BF16_OBSERVED {
        let plan = checked(m, k, n, [k, n, n]);
        assert_eq!(plan.tile_count(), 1);
        for (engine, &want) in expected.iter().enumerate() {
            let desc = plan.descriptor(0, engine as u32, 0).unwrap();
            assert_eq!(fingerprint(desc), want, "{m} × {k} × {n}, engine {engine}");
        }
    }
}

#[test]
fn original_shape_is_identical_for_all_heights_and_input_spans() {
    for m in 1..=MAX_M {
        assert_eq!(checked(m, K, N, [K, N, N]), plan(m, Input::Bf16));
        for input in [Input::Bf16, FP8] {
            let bytes = input.bytes();
            assert_eq!(
                plan(m, input).matrix_spans(),
                [
                    (A, u64::from(m * K * bytes)),
                    (B, u64::from(K * N * bytes)),
                    (C, u64::from(m * N * 2)),
                ]
            );
        }
    }
}

#[test]
fn rejects_invalid_geometry_and_views_before_emission() {
    let original = views(3, 512, 257, [541, 320, 260]);
    let [a, b, c] = original;
    let check = |[a, b, c]: [Bf16Matrix; 3]| Gemm::bf16(3, 512, 257, a, b, c);
    let product = check(original).unwrap();
    assert_eq!(product.dimensions(), [3, 512, 257]);
    assert_eq!(product.input(), Input::Bf16);
    assert_eq!(product.row_strides(), [541, 320, 260]);
    assert_eq!(plan(47, FP8).input(), FP8);
    assert_eq!(
        product.matrix_spans(),
        [
            (A, 2 * (2 * 541 + 512)),
            (B, 2 * (511 * 320 + 257)),
            (C, 2 * (2 * 260 + 257)),
        ]
    );
    for m in [0, MAX_M + 1, u32::MAX] {
        assert_eq!(Gemm::bf16(m, 512, 257, a, b, c), Err(Error::Rows.into()));
    }
    for k in [0, 1, 63, 65, 511, MAX_BF16_K + 64, u32::MAX] {
        assert_eq!(Gemm::bf16(3, k, 257, a, b, c), Err(LayoutError::Reduction));
    }
    assert_eq!(Gemm::bf16(3, 512, 0, a, b, c), Err(LayoutError::Columns));
    for index in 0..3 {
        let mut v = original;
        v[index].row_stride = [511, 256, 256][index];
        assert_eq!(check(v), Err(LayoutError::Stride));
        v[index].row_stride = u32::MAX;
        assert_eq!(check(v), Err(LayoutError::Overflow));
        v = original;
        v[index].bytes -= 1;
        assert_eq!(check(v), Err(LayoutError::Capacity));
        v[index].bytes = u64::MAX;
        assert_eq!(check(v), Err(Error::Address.into()));
        v = original;
        for base in [
            v[index].address + 1,
            0,
            u64::MAX - 1,
            SRAM_BASE_ADDR + SRAM_SIZE - 2,
            HBM + (1 << 40) - 2,
        ] {
            v[index].address = base;
            assert_eq!(check(v), Err(Error::Address.into()));
        }
    }
    for input in [a, b] {
        let last = input.address + input.bytes - 2;
        assert_eq!(
            check([a, b, Bf16Matrix { address: last, ..c }]),
            Err(Error::Overlap.into())
        );
        assert!(
            check([
                a,
                b,
                Bf16Matrix {
                    address: last + 2,
                    ..c
                }
            ])
            .is_ok()
        );
    }
    // Capacity is based at the view. An exact fit at either aperture
    // boundary is valid, but even an extra unused byte is out of range.
    for end in [HBM + (1 << 40), SRAM_BASE_ADDR + SRAM_SIZE] {
        let mut view = Bf16Matrix {
            address: end - c.bytes,
            ..c
        };
        assert!(check([a, b, view]).is_ok());
        view.bytes += 1;
        assert_eq!(check([a, b, view]), Err(Error::Address.into()));
    }
    let huge = Bf16Matrix {
        row_stride: u32::MAX,
        ..b
    };
    assert_eq!(
        Gemm::bf16(3, 512, u32::MAX, a, huge, huge),
        Err(LayoutError::Overflow)
    );
    let plan = check(original).unwrap();
    assert_eq!(plan.descriptor(1, 0, 0), Err(Error::Tile));
    assert_eq!(plan.descriptor(0, 2, 0), Err(Error::Engine));
    assert_eq!(plan.descriptor(0, 0, 2), Err(Error::Sob));
}

#[test]
fn large_row_offsets_and_column_carries_use_full_addresses() {
    let pitch = (i32::MAX as u32) / 256;
    let a = Bf16Matrix::new(HBM, 1 << 35, pitch);
    let b = Bf16Matrix::new(HBM + (1 << 36) - 128, 1 << 32, 8192);
    let c = Bf16Matrix::new(HBM + (1 << 37) - 128, 1 << 35, pitch);
    let g = Gemm::bf16(2048, 64, 8192, a, b, c).unwrap();
    let d = g.descriptor(g.tile_count() - 1, 1, 0).unwrap();
    let off = 1984 * u64::from(pitch) * 2;
    assert!(off > u64::from(u32::MAX));
    assert_eq!(address(d.words(), 4), a.address + off);
    assert_eq!(address(d.words(), 6), b.address + 7168 * 2);
    assert_eq!(address(d.words(), 2), c.address + off + 7168 * 2);
    let too_large = Bf16Matrix {
        row_stride: pitch + 1,
        ..a
    };
    assert_eq!(
        Gemm::bf16(2048, 64, 8192, too_large, b, c),
        Err(LayoutError::Overflow)
    );
}

// Independently walk both engines' five input and two output ports. Each
// output stripe must have one writer, all K weights on that engine, and an
// active A row. The bit sets cover a short tile (64 rows × 4096 columns).
fn check_tile(g: &Gemm, tile: u32, k: u32, strides: [u32; 3], origin: [u32; 2]) -> [u32; 2] {
    let [row, col] = origin;
    let [lda, ldb, ldc] = strides;
    let mut writers = [0u32; 64];
    let mut dims = [0; 2];
    for engine in 0..2 {
        let desc = g
            .descriptor(tile, engine, 0xfc10_0100 + engine * 4)
            .unwrap();
        let d = desc.words();
        assert_eq!(address(d, 4), A + u64::from(row * lda) * 2);
        assert_eq!(address(d, 6), B + u64::from(col) * 2);
        assert_eq!(address(d, 2), C + u64::from(row * ldc + col) * 2);
        let (rows, cols) = (d[15] / lda, d[36]);
        if engine == 0 {
            dims = [rows, cols];
        }
        assert_eq!(dims, [rows, cols]);
        assert_eq!((d[14], d[15], d[24]), (k, rows * lda, k));
        assert_eq!((d[37], d[50], d[136] + 1), (k * ldb, ldb, k));
        assert_eq!((d[58], d[59], d[63]), (cols, rows * ldc, d[41]));
        assert_eq!(
            (d[80], d[81], d[82]),
            (0x1bf7f, 0xfc10_0100 + engine * 4, 0x8000_0001)
        );
        let steps = d[158] + 1;
        assert_eq!(steps, d[163] + 1);
        assert_eq!(steps, cols.div_ceil(d[41]));
        assert_eq!(d[8] & 0x3f, u32::from(steps > 1));
        let mut a_rows = 0u64;
        let mut b_cols = 0u64;
        for i in (85..135).step_by(5) {
            let port = (i - 85) / 10;
            if d[10] & (1 << (11 + port)) != 0 && d[i + 2] < d[16] {
                for t in 0..=d[135] {
                    let y = d[i + 1] + t * d[28];
                    if y < d[15] {
                        assert_eq!(y % lda, 0);
                        a_rows |= 1 << (y / lda);
                    }
                }
            }
            if d[10] & (1 << (16 + port)) != 0 && d[i + 2] < d[38] {
                assert_eq!((d[46], d[i + 1]), (64, 0));
                for step in 0..steps {
                    let x = d[i] + step * d[41];
                    if x < cols {
                        assert_eq!(x % 64, 0);
                        b_cols |= 1 << (x / 64);
                    }
                }
            }
        }
        for i in (137..157).step_by(5) {
            if d[i + 2] >= d[60] {
                continue;
            }
            let port = (i - 137) as u32 / 10;
            for step in 0..steps {
                let x = d[i] + step * d[63];
                if x >= cols {
                    continue;
                }
                assert_eq!(x % 128, 0);
                let roi = if step + 1 == steps { d[68] } else { 256 };
                let active = (cols - x).min(128);
                assert!(roi >= 128 * port + active);
                for column in (x..x + active).step_by(64) {
                    assert_ne!(b_cols & (1 << (column / 64)), 0);
                }
                for t in 0..=d[157] {
                    let y = d[i + 1] + t * d[72];
                    if y < d[59] {
                        assert_eq!(y % ldc, 0);
                        assert_ne!(a_rows & (1 << (y / ldc)), 0);
                        let mask = &mut writers[(y / ldc) as usize];
                        let stripe = 1 << (x / 128);
                        assert_eq!(*mask & stripe, 0);
                        *mask |= stripe;
                    }
                }
            }
        }
    }
    let [rows, cols] = dims;
    let required = u32::MAX >> (32 - cols.div_ceil(128));
    assert!(
        writers[..rows as usize]
            .iter()
            .all(|&mask| mask == required)
    );
    assert!(writers[rows as usize..].iter().all(|&mask| mask == 0));
    dims
}

#[test]
fn every_short_tile_covers_its_strided_region_once() {
    for m in [1, 3, 16, 33, 64, 65, 129] {
        for k in [64, 512, 960, 2048, 4096, 8192] {
            for n in [
                1, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 641, 769, 1023, 1025,
                1536, 2048, 2051, 3200, 4096, 4097, 8449,
            ] {
                for strides in [[k, n, n], [k + 3, n + 7, n + 11]] {
                    let g = checked(m, k, n, strides);
                    let (mut row, mut col) = (0, 0);
                    for tile in 0..g.tile_count() {
                        let [h, w] = check_tile(&g, tile, k, strides, [row, col]);
                        assert_eq!(h, (m - row).min(64));
                        col += w;
                        assert!(col <= n);
                        if col == n {
                            row += h;
                            col = 0;
                        }
                    }
                    assert_eq!((row, col), (m, 0));
                }
            }
        }
    }
}

#[test]
fn paired_reduction_matches_both_stock_activations() {
    // Relocation-normalized 1.24.2 register observations. Apply the
    // common final register updates to each engine's own initial image.
    let [a, b, _] = views(1, 4096, 2048, [4096, 2048, 2048]);
    let fp = Fp32Gemm::new(
        1,
        4096,
        2048,
        BLayout::Kn,
        a,
        b,
        Fp32Matrix::new(C, 8192, 2048),
    )
    .unwrap();
    for (plan, expected) in [
        (
            PairedReduction::bf16(checked(1, 4096, 2048, [4096, 2048, 2048])),
            [
                [0xb7616b68dc5d2f0e, 0xa2f04c31edadd462],
                [0xd673b9bfa0a8b94e, 0x3cace61eb4811da2],
            ],
        ),
        (
            PairedReduction::fp32(fp),
            [
                [0x39c509e025fab65e, 0x45a9149c63d84e72],
                [0xf3d542423901b01e, 0x80feb1300dd0a4b2],
            ],
        ),
        (
            PairedReduction::bf16(checked(16, 4096, 2048, [4096, 2048, 2048])),
            [
                [0x4672196ca9e27946, 0xf9875db2770fffca],
                [0x3729e8502179c386, 0x3a6ec6baeed5fc8a],
            ],
        ),
    ] {
        let plan = plan.unwrap();
        for (engine, want) in expected.into_iter().enumerate() {
            let ds = plan.descriptors(engine as u32).unwrap();
            for d in &ds {
                assert_eq!([2, 4, 6].map(|i| address(d.words(), i)), [C, A, B]);
            }
            assert_eq!(ds.map(fingerprint), want);
        }
        assert_eq!(plan.descriptors(2), Err(Error::Engine));
    }
    for g in [
        checked(17, 4096, 2048, [4096, 2048, 2048]),
        checked(1, 2048, 2048, [2048, 2048, 2048]),
        checked(1, 4096, 1024, [4096, 1024, 1024]),
        checked(1, 4096, 2048, [4096, 2049, 2048]),
        plan(1, FP8),
    ] {
        assert!(PairedReduction::bf16(g).is_none());
    }
    let nk = Fp32Gemm::new(
        1,
        4096,
        2048,
        BLayout::Nk,
        a,
        Bf16Matrix::new(B, b.bytes, 4096),
        Fp32Matrix::new(C, 8192, 2048),
    )
    .unwrap();
    assert!(PairedReduction::fp32(nk).is_none());
}
