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
                    assert_eq!(g.with_b_address(SRAM_BASE_ADDR), Err(Error::Address));
                }
            }
        }
    }
}

#[test]
fn packed_nk_boundaries_and_view_checks_do_not_expand_other_constructors() {
    for fp8 in [false, true] {
        for m in [0, 17] {
            assert_eq!(
                plan(m, 8192, 512, fp8),
                Err(LayoutError::Matrix(Error::Rows))
            );
        }
        for k in [0, 3968, 4128, 8321, 32896] {
            assert_eq!(plan(1, k, 512, fp8), Err(LayoutError::Reduction));
        }
        for n in [0, 128, 513] {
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
        assert_eq!(call(v), Err(LayoutError::Matrix(Error::Address)));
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
