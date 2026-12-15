// SPDX-License-Identifier: MIT OR Apache-2.0
//! Check the descriptor against the ungrouped column walk at every restart.
use super::*;

fn dense(m: u32, k: u32, n: u32, input: Input) -> Gemm {
    let c = Bf16Matrix::new(C, 2 * u64::from(m) * u64::from(n), n);
    let a_len = u64::from(m) * u64::from(k);
    let b_len = u64::from(n) * u64::from(k);
    match input {
        Input::Bf16 => Gemm::bf16_long_nk(
            m,
            k,
            n,
            Bf16Matrix::new(A, 2 * a_len, k),
            Bf16Matrix::new(B, 2 * b_len, k),
            c,
        ),
        Input::Fp8_143 { bias_a, bias_b } => Gemm::fp8_143_long_nk(
            m,
            k,
            n,
            Fp8Matrix::new(A, a_len, k, bias_a),
            Fp8Matrix::new(B, b_len, k, bias_b),
            c,
        ),
    }
    .unwrap()
}

#[test]
fn each_column_is_covered_once_and_a_half_tail_gets_a_clean_start() {
    for input in [Input::Bf16, FP8] {
        for m in [1, 2, 7, 8, 15, 16] {
            for walks in [2, 3, 4, 11, 16, 31, 32] {
                let limit = walks * N;
                for n in [2 * N, limit + N / 2, limit + N, 2 * limit + 3 * N + N / 2] {
                    let k = 4224;
                    let base = dense(m, k, n, input);
                    let g = base.with_repeated_nk(limit).unwrap();
                    assert_eq!(g.with_repeated_nk(limit), Some(g));
                    assert_eq!(g.dimensions(), [m, k, n]);
                    assert_eq!(g.matrix_spans(), base.matrix_spans());
                    assert_eq!(base.tile_count(), n.div_ceil(N));
                    for cp in 0..2 {
                        let mut col = 0;
                        for tile in 0..g.tile_count() {
                            let d = g.descriptor(tile, cp, 0).unwrap();
                            let w = d.words();
                            let chunk = w[58];
                            assert_eq!(address(w, 2), C + 2 * u64::from(col));
                            assert_eq!(address(w, 4), A);
                            assert_eq!(
                                address(w, 6),
                                B + u64::from(col) * u64::from(k) * u64::from(input.bytes())
                            );
                            assert_eq!(
                                (w[14], w[36], w[37], w[59], w[72]),
                                (
                                    k,
                                    k,
                                    k * chunk,
                                    m * n,
                                    if chunk == N / 2 { 2 * n } else { n }
                                )
                            );
                            assert_eq!(w[82], 0x8000_0001);
                            assert!(chunk > 0 && chunk <= limit && col + chunk <= n);
                            if chunk <= N {
                                assert_eq!(d, base.descriptor(col / N, cp, 0).unwrap());
                            } else {
                                let times = chunk / N;
                                assert_eq!(chunk % N, 0);
                                assert_eq!(w[8] & 63, 1);
                                assert_eq!((w[158], w[163]), (times - 1, times - 1));
                                assert_eq!((w[42], w[63]), (N * k, N));
                                for step in 0..times {
                                    let one = base.descriptor(col / N + step, cp, 0).unwrap();
                                    let x = one.words();
                                    assert_eq!(
                                        address(w, 2) + 2 * u64::from(w[63] * step),
                                        address(x, 2)
                                    );
                                    assert_eq!(
                                        address(w, 6)
                                            + u64::from(w[42] * step) * u64::from(input.bytes()),
                                        address(x, 6)
                                    );
                                    assert_eq!(&w[10..36], &x[10..36]);
                                    assert_eq!(&w[59..158], &x[59..158]);
                                    assert_eq!(&w[164..], &x[164..]);
                                }
                            }
                            col += chunk;
                        }
                        assert_eq!(col, n);
                        assert_eq!(g.descriptor(g.tile_count(), cp, 0), Err(Error::Tile));
                    }
                }
            }
        }
    }
}

#[test]
fn scratch_bound_counts_whole_rows_on_the_busier_port() {
    for m in 1..=16 {
        for k in (4096..=32768).step_by(128) {
            for input in [Input::Bf16, FP8] {
                let g = dense(m, k, 2048, input);
                let mut lines = [0, 0];
                for i in 0..m {
                    lines[(i % 2) as usize] += k / 128 * input.bytes();
                }
                assert_eq!(
                    g.with_repeated_nk(32768).is_some(),
                    lines.into_iter().max().unwrap() <= 2176
                );
            }
        }
    }
    let edge_k = 2176 * 64 / 8;
    for m in [15, 16] {
        assert!(
            dense(m, edge_k, 32768, Input::Bf16)
                .with_repeated_nk(32768)
                .is_some()
        );
        assert!(
            dense(m, edge_k + 128, 32768, Input::Bf16)
                .with_repeated_nk(32768)
                .is_none()
        );
    }
    let g = dense(16, 32768, 32768, FP8)
        .with_repeated_nk(32768)
        .unwrap();
    assert_eq!(g.tile_count(), 1);
    for cp in 0..2 {
        let d = g.descriptor(0, cp, 0).unwrap();
        assert_eq!(d.words()[37], 1 << 30);
        assert_eq!(d.words()[163], 31);
    }
}

#[test]
fn reject_unqualified_widths_and_rebinding() {
    let g = dense(1, 4096, 2048, FP8);
    for limit in [0, 1, 1024, 2047, 2560, 32769, 33792, u32::MAX] {
        assert!(g.with_repeated_nk(limit).is_none());
    }
    let grouped = g.with_repeated_nk(2048).unwrap();
    assert_eq!(grouped.with_b_address(SRAM_BASE_ADDR), Err(Error::Address));
    assert_eq!(grouped.with_b_address(B + 1), Err(Error::Address));
    assert_eq!(grouped.with_b_address(C), Err(Error::Overlap));
    assert_eq!(grouped.with_b_address(B + 128).unwrap().tile_count(), 1);
    assert!(
        g.with_b_address(SRAM_BASE_ADDR)
            .unwrap()
            .with_repeated_nk(2048)
            .is_none()
    );
    for other in [
        dense(17, 4096, 2048, FP8),
        dense(8, 4096, 1536, FP8),
        dense(
            16,
            4096,
            2048,
            Input::Fp8_143 {
                bias_a: 7,
                bias_b: 11,
            },
        ),
        plan(8, Input::Bf16),
    ] {
        assert!(other.with_repeated_nk(2048).is_none());
    }
}
