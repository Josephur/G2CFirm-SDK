// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use BLayout::{Kn, Nk};

// Paired first-party offline SynapseAI 1.24.2 observations, normalized
// as in fingerprint(). Includes partial B walks on either side of 512.
#[test]
fn direct_fp32_matches_offline_registers() {
    for (m, k, n, layout, expected) in [
        (4, 128, 1024, Kn, [0x727ccd499daa0914, 0xaa5864126dacec54]),
        (4, 128, 1024, Nk, [0x5b14fb323a69b3a4, 0xbcd4f292d8154224]),
        (5, 128, 1024, Kn, [0xccbac5b3e7fbf89a, 0xd750fc8610e6e8da]),
        (5, 128, 1024, Nk, [0xebf2bb4b265a84f6, 0xe0f6f0493638d4f6]),
        (5, 128, 1025, Kn, [0xc7be633fe26ba883, 0xb9a39ac084236d43]),
        (5, 128, 1025, Nk, [0x362ec467e85a0cb8, 0x28cea28798b3a2b8]),
        (5, 128, 129, Kn, [0xb408562c572a1366, 0x6b259f79cb8c09e]),
        (5, 128, 129, Nk, [0xf57985fe9b7cb23b, 0x4a51ba69272fd8a3]),
        (5, 128, 2051, Kn, [0x44392d23facdb81d, 0x9bd5c4b35e855457]),
        (5, 128, 2051, Nk, [0x4edffd7b3fc66c0, 0xe723e8dc7c150794]),
        (5, 128, 256, Kn, [0x71651775b4459f6b, 0xb59dd5f810a2982b]),
        (5, 128, 256, Nk, [0xf04ad21f71876646, 0x8b402e3b9cc85286]),
        (5, 128, 257, Kn, [0x6c5d005ef2a30a73, 0xf691fa10919ebf59]),
        (5, 128, 257, Nk, [0x55dfdcbc3bdabcde, 0xc6987d7f6bf9dadf]),
        (5, 128, 321, Kn, [0xe7f8d4f503e4dd59, 0x72aef15ccddd6feb]),
        (5, 128, 321, Nk, [0xaecaae6e52ff1360, 0x3f8cc21991042f16]),
        (5, 128, 513, Kn, [0x2356a89eaaf1e3cc, 0x368b29daf37d29f6]),
        (5, 128, 513, Nk, [0xee42c36d19078e54, 0xf1a99a84abb5cf9]),
        (5, 128, 641, Kn, [0xdd0c0db0aff68d25, 0x2c879ccebf864507]),
        (5, 128, 641, Nk, [0x90bc3e9d1c0dc76d, 0xcacf83de3f06315f]),
        (8, 2176, 256, Kn, [0xd360c4fbb78bfd33, 0x72a36d3e47a50db3]),
        (8, 2176, 256, Nk, [0x6524ee5efab47f66, 0x86dff86932e95826]),
        (8, 256, 2176, Kn, [0x35ab94a9094848ec, 0xf1c9cb51a8f41ffd]),
        (8, 256, 2176, Nk, [0x7367f74a784711fd, 0xe5fa7339836d6b73]),
    ] {
        let ldb = if layout == Nk { k } else { n };
        let plan = Fp32Gemm::new(
            m,
            k,
            n,
            layout,
            Bf16Matrix::new(A, u64::from(m * k * 2), k),
            Bf16Matrix::new(B, u64::from(n * k * 2), ldb),
            Fp32Matrix::new(C, u64::from(m * n * 4), n),
        )
        .unwrap();
        assert_eq!(plan.tile_count(), 1);
        assert_eq!(plan.b_layout(), layout);
        for (engine, hash) in expected.into_iter().enumerate() {
            let desc = plan.descriptor(0, engine as u32, 0).unwrap();
            let d = desc.words();
            assert_eq!(d[10] >> 24, 0xa9);
            assert_eq!(d[10] & 3, if layout == Nk { 3 } else { 1 });
            assert_eq!((d[10] >> 22) & 3, 1);
            assert_eq!(d[58], n);
            assert_eq!(d[59], m * n);
            assert_eq!(d[72], if n <= 512 { 2 * n } else { n });
            assert_eq!(
                fingerprint(desc),
                hash,
                "{m} {k} {n} {layout:?} engine {engine}"
            );
        }
    }
}

#[test]
fn pitched_tiles_use_physical_byte_offsets_and_full_k() {
    for layout in [Kn, Nk] {
        let (ldb, rows, width) = if layout == Nk {
            (131, 1027, 128)
        } else {
            (1031, 128, 1027)
        };
        let b = Bf16Matrix::new(
            HBM + (1 << 37) - 128,
            2 * ((rows - 1) * u64::from(ldb) + width),
            ldb,
        );
        let c = Fp32Matrix::new(HBM + (1 << 38) - 128, 4 * (64 * 1033 + 1027), 1033);
        let a = Bf16Matrix::new(A, 2 * (64 * 133 + 128), 133);
        let make = |a, b, c| Fp32Gemm::new(65, 128, 1027, layout, a, b, c);
        let g = make(a, b, c).unwrap();
        assert_eq!(
            g.matrix_spans(),
            [
                (a.address, a.bytes),
                (b.address, b.bytes),
                (c.address, c.bytes)
            ]
        );
        assert_eq!(g.tile_count(), 4);
        for engine in 0..2 {
            let desc = g.descriptor(3, engine, 0).unwrap();
            let d = desc.words();
            assert_eq!(address(d, 2), c.address + 4 * (64 * 1033 + 1024));
            assert_eq!(address(d, 4), a.address + 2 * 64 * 133);
            assert_eq!(
                address(d, 6),
                b.address + 2 * 1024 * if layout == Nk { 131 } else { 1 }
            );
            assert_eq!(d[14], 128);
            assert_eq!(d[58], 3);
            assert_eq!(d[68], 3);
            assert_eq!(d[139], engine * 1033);
            assert_eq!(d[136], if layout == Nk { 2 } else { 127 });
        }
        let with_b = |v| make(a, v, c);
        let with_c = |v| make(a, b, v);
        let short_b = Bf16Matrix {
            bytes: b.bytes - 1,
            ..b
        };
        let short_c = Fp32Matrix {
            bytes: c.bytes - 1,
            ..c
        };
        assert_eq!(with_b(short_b), Err(LayoutError::Capacity));
        assert_eq!(with_c(short_c), Err(LayoutError::Capacity));
        for address in [C + 2, u64::MAX - 3, SRAM_BASE_ADDR + SRAM_SIZE - 4] {
            assert_eq!(
                with_c(Fp32Matrix { address, ..c }),
                Err(Error::Address.into())
            );
        }
        let last_b = b.address + b.bytes - 4;
        let alias = Fp32Matrix {
            address: last_b & !3,
            ..c
        };
        assert_eq!(with_c(alias), Err(Error::Overlap.into()));
        let narrow_b = Bf16Matrix {
            row_stride: width as u32 - 1,
            ..b
        };
        let narrow_c = Fp32Matrix {
            row_stride: 1026,
            ..c
        };
        assert_eq!(with_b(narrow_b), Err(LayoutError::Stride));
        assert_eq!(with_c(narrow_c), Err(LayoutError::Stride));
        let huge_b = Bf16Matrix {
            row_stride: u32::MAX,
            ..b
        };
        let huge_c = Fp32Matrix {
            row_stride: u32::MAX,
            ..c
        };
        assert_eq!(with_b(huge_b), Err(LayoutError::Overflow));
        assert_eq!(with_c(huge_c), Err(LayoutError::Overflow));
    }
}

#[test]
fn independent_members_may_share_only_inputs() {
    let plan = |a, c| {
        Fp32Gemm::new(
            2,
            64,
            3,
            Nk,
            Bf16Matrix::new(a, 256, 64),
            Bf16Matrix::new(B, 384, 64),
            Fp32Matrix::new(c, 44, 8),
        )
        .unwrap()
    };
    let first = plan(A, C);
    assert_eq!(Fp32Batch::new(&[]).unwrap_err(), BatchError::Empty);
    assert!(Fp32Batch::new(&[first, plan(A, C + 44)]).is_ok());
    for other in [
        plan(A, C + 40),
        plan(A, C + 12),
        plan(C + 12, C + 512),
        plan(A + 1024, A + 252),
    ] {
        for pair in [[first, other], [other, first]] {
            assert_eq!(Fp32Batch::new(&pair).unwrap_err(), BatchError::Overlap);
        }
    }
}

// Walk transposed B independently. Each active port must fetch K dense
// elements from each of its assigned rows, including a partial final walk.
// The union across both engines must supply each C column exactly once.
#[test]
fn transposed_ports_cover_each_column_once() {
    for k in [64, 256, 2176, 8192] {
        let ldb = k + 7;
        for n in [
            1, 63, 64, 65, 129, 255, 256, 257, 319, 512, 513, 769, 1025, 2176, 4095, 4097,
        ] {
            let g = Fp32Gemm::new(
                4,
                k,
                n,
                Nk,
                Bf16Matrix::new(A, 8 * u64::from(k), k),
                Bf16Matrix::new(B, 2 * u64::from(n * ldb), ldb),
                Fp32Matrix::new(C, 16 * u64::from(n), n),
            )
            .unwrap();
            let mut seen = [false; 4097];
            for tile in 0..g.tile_count() {
                for engine in 0..2 {
                    let desc = g.descriptor(tile, engine, 0).unwrap();
                    let d = desc.words();
                    let origin = (address(d, 6) - B) / (2 * u64::from(ldb));
                    assert_eq!(address(d, 2), C + 4 * origin);
                    assert_eq!((d[36], d[46], d[50]), (k, k, ldb));
                    assert_eq!(d[37], d[58] * ldb);
                    assert_eq!(d[42], d[63] * ldb);
                    assert_eq!(d[159] & 0x1ff, 0x0d);
                    for i in (85..135).step_by(5) {
                        let port = (i - 85) / 10;
                        if d[10] & (1 << (16 + port)) == 0 || d[i + 2] >= d[38] {
                            continue;
                        }
                        assert_eq!((d[i], d[i + 1] % ldb), (0, 0));
                        for step in 0..=d[158] {
                            let first = d[i + 1] + step * d[42];
                            let height = if step == d[158] { d[136] + 1 } else { 64 };
                            for row in 0..height {
                                let y = first + row * d[50];
                                if y < d[37] {
                                    let col = origin as usize + (y / ldb) as usize;
                                    assert!(!seen[col]);
                                    seen[col] = true;
                                }
                            }
                        }
                    }
                }
            }
            assert!(seen[..n as usize].iter().all(|v| *v));
            assert!(!seen[n as usize..].iter().any(|v| *v));
        }
    }
}

// Decode COut0 from the physical port offsets. Each active port writes
// one 128-column stripe. Check the entire product, including the last
// clipped row block and the unused second engine for narrow outputs.
#[test]
fn tall_rows_write_each_fp32_stripe_exactly_once() {
    for m in (96u32..=2048).step_by(32) {
        for n in [256, 512] {
            for layout in [Kn, Nk] {
                let k = 384;
                let ldb = if layout == Nk { k } else { n };
                let g = Fp32Gemm::new(
                    m,
                    k,
                    n,
                    layout,
                    Bf16Matrix::new(A, u64::from(m * k * 2), k),
                    Bf16Matrix::new(B, u64::from(n * k * 2), ldb),
                    Fp32Matrix::new(C, u64::from(m * n * 4), n),
                )
                .unwrap()
                .with_tall_rows()
                .unwrap();
                let mut written = [0u8; 2048];
                for tile in 0..g.tile_count() {
                    for engine in 0..2 {
                        let desc = g.descriptor(tile, engine, 0).unwrap();
                        let d = desc.words();
                        let base = address(d, 2) - C;
                        assert_eq!(base % u64::from(n * 4), 0);
                        let first = (base / u64::from(n * 4)) as u32;
                        assert_eq!((d[58], d[68], d[158]), (n, 256, 0));
                        for i in (137..157).step_by(5) {
                            let clipped = d[i + 2] >= d[60];
                            assert_eq!(clipped, n == 256 && engine == 1);
                            if clipped {
                                continue;
                            }
                            let x = d[i];
                            assert!(x.is_multiple_of(128) && x + 128 <= n);
                            assert_eq!(x / 256, engine);
                            for step in 0..=d[157] {
                                let y = d[76] + d[i + 1] + step * d[72];
                                if y >= d[59] {
                                    continue;
                                }
                                assert!(y.is_multiple_of(n));
                                let row = first + y / n;
                                assert!(row < m);
                                let mask = &mut written[row as usize];
                                let stripe = 1 << (x / 128);
                                assert_eq!(*mask & stripe, 0);
                                *mask |= stripe;
                            }
                        }
                    }
                }
                let all = (1 << (n / 128)) - 1;
                assert!(written[..m as usize].iter().all(|&w| w == all));
                assert!(written[m as usize..].iter().all(|&w| w == 0));
            }
        }
    }
}
