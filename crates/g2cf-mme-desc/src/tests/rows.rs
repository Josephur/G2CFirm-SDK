// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

fn bf(address: u64, rows: u32, stride: u32) -> Bf16Matrix {
    Bf16Matrix::new(address, u64::from(rows * stride) * 2, stride)
}

// Count writes by decoding C's AGU base, engine offset, stride, repeated
// columns and validElements clipping. Do not assume a particular row split.
fn coverage(m: u32, n: u32, bytes: u32, expected: u32, desc: impl Fn(u32, u32) -> Descriptor) {
    let stripes = &mut [0u64; MAX_M as usize][..m as usize];
    for tile in 0..expected {
        for engine in 0..2 {
            let d = desc(tile, engine);
            let d = d.words();
            let h = u64::from(n * bytes);
            let base = address(d, 2) - C;
            assert_eq!(base % h, 0);
            let first = (base / h) as usize;
            assert_eq!(d[58], n);
            assert_eq!(d[59] % n, 0);
            assert_eq!(d[72] % n, 0);
            let repetitions = (d[158] & 255) + ((d[158] >> 8) & 255) + 1;
            assert_eq!(d[163] + 1, repetitions);
            for slot in (137..157).step_by(5) {
                assert_eq!(d[slot + 2], 0);
                let stride = d[72];
                for t in 0..=d[157] {
                    let offset = d[76] + d[slot + 1] + t * stride;
                    if offset >= d[59] {
                        continue;
                    }
                    assert_eq!(offset % n, 0);
                    let row = first + (offset / n) as usize;
                    for iter in 0..repetitions {
                        let col = d[slot] + iter * d[63];
                        assert!(col.is_multiple_of(128));
                        if col >= d[58] {
                            // The second half of the last 1024-column walk
                            // can be clipped on a short final row block.
                            assert_eq!(
                                (d[63], n % 1024, iter + 1, engine),
                                (1024, 512, repetitions, 1)
                            );
                            continue;
                        }
                        let bit = 1u64 << (col / 128);
                        assert_eq!(stripes[row] & bit, 0, "row={row} column={col}");
                        stripes[row] |= bit;
                    }
                }
            }
        }
    }
    assert!(stripes.iter().all(|&v| v == (1u64 << (n / 128)) - 1));
}

#[test]
fn tall_transposed_rows_cover_both_store_widths_once() {
    for m in [
        96u32, 128, 160, 256, 288, 352, 384, 512, 544, 768, 1536, 2048,
    ] {
        for (k, n) in [(128, 512), (256, 4096), (1024, 3584)] {
            let a = bf(A, m, k);
            let b = bf(B, n, k);
            let g = Gemm::bf16_nk(m, k, n, a, b, bf(C, m, n)).unwrap();
            let p = Fp32Gemm::new(
                m,
                k,
                n,
                BLayout::Nk,
                a,
                b,
                Fp32Matrix::new(C, u64::from(m * n) * 4, n),
            )
            .unwrap();
            assert_eq!(g.tile_count(), p.tile_count());
            for height in [128u32, 256, 512] {
                let h = g.with_row_block(height).unwrap();
                let t = p.with_row_block(height).unwrap();
                let count = m.div_ceil(height);
                assert_eq!(h.tile_count(), count);
                assert_eq!(t.tile_count(), count);
                assert_eq!(t.row_tile_count(), count);
                assert_eq!(t.with_row_block(height), Some(t));
                assert_eq!(h.with_b_address(B + 2), Err(Error::Address));
                assert_eq!(h.descriptor(count, 0, 0), Err(Error::Tile));
                coverage(m, n, 2, count, |i, e| h.descriptor(i, e, 0).unwrap());
                coverage(m, n, 4, count, |i, e| t.descriptor(i, e, 0).unwrap());
                for i in 0..count {
                    for e in 0..2 {
                        let desc = t.descriptor(i, e, 0).unwrap();
                        let d = desc.words();
                        assert_eq!(address(d, 4), A + u64::from(i * height * k) * 2);
                        assert_eq!(address(d, 6), B);
                        assert_eq!(d[15], (m - i * height).min(height) * k);
                        assert_eq!(d[10] >> 28, 10);
                        assert_eq!(h.descriptor(i, e, 0).unwrap().words()[10] >> 28, 9);
                    }
                }
            }
        }
    }
}

fn narrow(m: u32, k: u32, byte: bool, bias: u8) -> Fp32Gemm {
    let n = 256;
    let c = Fp32Matrix::new(C, u64::from(m * n) * 4, n);
    if byte {
        Fp32Gemm::fp8_143(
            m,
            k,
            n,
            BLayout::Kn,
            Fp8Matrix::new(A, u64::from(m * k), k, bias),
            Fp8Matrix::new(B, u64::from(k * n), n, 7),
            c,
        )
    } else {
        Fp32Gemm::new(m, k, n, BLayout::Kn, bf(A, m, k), bf(B, k, n), c)
    }
    .unwrap()
}

#[test]
fn independent_planes_keep_the_whole_reduction_and_signal_per_engine() {
    for m in (16u32..=2048).step_by(16) {
        for k in [256, 4096] {
            for byte in [false, true] {
                let plain = narrow(m, k, byte, 7);
                let g = plain.with_split_rows().unwrap();
                assert!(g.splits_rows());
                assert!(!plain.splits_rows());
                assert_eq!(g.tile_count(), m.div_ceil(512));
                assert_eq!(g.with_b_address(B + 1), Err(Error::Address));
                assert_eq!(g.descriptor(0, 2, 0), Err(Error::Engine));
                assert_eq!(g.descriptor(0, 0, 1), Err(Error::Sob));
                coverage(m, 256, 4, g.tile_count(), |t, e| {
                    g.descriptor(t, e, 0).unwrap()
                });
                for tile in 0..g.tile_count() {
                    let half = (m - 512 * tile).min(512) / 2;
                    for engine in 0..2 {
                        let r = tile * 512 + half * engine;
                        let desc = g.descriptor(tile, engine, 0).unwrap();
                        let d = desc.words();
                        assert_eq!(address(d, 2), C + u64::from(r * 256) * 4);
                        assert_eq!(
                            address(d, 4),
                            A + u64::from(r * k) * if byte { 1 } else { 2 }
                        );
                        assert_eq!(address(d, 6), B);
                        assert_eq!((d[14], d[15]), (k, k * half));
                        assert_eq!(
                            &d[80..85],
                            &plain.descriptor(0, engine, 0).unwrap().words()[80..85]
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn refuse_unsupported_layouts_and_short_views() {
    let (m, k, n) = (384, 256, 4096);
    let [a, b, c] = [bf(A, m, k), bf(B, n, k), bf(C, m, n)];
    for i in 0..3 {
        let mut v = [a, b, c];
        v[i].bytes -= 1;
        assert!(Gemm::bf16_nk(m, k, n, v[0], v[1], v[2]).is_err());
    }
    assert_eq!(
        Gemm::bf16_nk(m, k, n, a, bf(B + 2, n, k), c),
        Err(LayoutError::Matrix(Error::Address))
    );
    for stride in [k - 64, k + 32] {
        assert_eq!(
            Gemm::bf16_nk(m, k, n, a, bf(B, n, stride), c),
            Err(LayoutError::Stride)
        );
    }
    assert!(Gemm::bf16_nk(m, k, n, a, bf(B, n, k + 128), c).is_ok());
    assert_eq!(
        Gemm::bf16_nk(m, k, n, a, b, bf(B, m, n)),
        Err(LayoutError::Matrix(Error::Overlap))
    );
    assert_eq!(
        Gemm::bf16_nk(m, k, 1537, a, b, bf(C, m, 1537)),
        Err(LayoutError::Columns)
    );
    let g = Gemm::bf16_nk(m, k, n, a, b, c).unwrap();
    for rows in [0, 64, 96, 192, 1024, u32::MAX] {
        assert!(g.with_row_block(rows).is_none());
    }
    assert!(narrow(80, 4096, false, 7).with_row_block(256).is_none());
    assert!(narrow(81, 4096, false, 7).with_split_rows().is_none());
    assert!(narrow(80, 8192, true, 7).with_split_rows().is_none());
    assert!(narrow(80, 4096, true, 3).with_split_rows().is_none());
}

fn panel(m: u32, k: u32, n: u32, fp: bool, a: u64) -> Result<Gemm, LayoutError> {
    let c = bf(C, m, n);
    if fp {
        Gemm::fp8_143_panel_nk(
            m,
            k,
            n,
            Fp8Matrix::new(a, u64::from(m * k), k, 7),
            Fp8Matrix::new(B, u64::from(n * k), k, 7),
            c,
        )
    } else {
        Gemm::bf16_panel_nk(m, k, n, bf(a, m, k), bf(B, n, k), c)
    }
}

// Reconstruct all C lanes from the two CP descriptors. A full-width
// block uses 256 bits per row, independent of the whole output width.
fn panel_coverage(g: Gemm, height: u32, width: u32, hold: bool) {
    let [m, k, n] = g.dimensions();
    let bytes = u64::from(g.input().bytes());
    let across = n.div_ceil(width);
    let mut end = 0;
    for t in 0..g.tile_count() {
        let row = t / across * height;
        let start = t % across * width;
        assert_eq!(row * n + start * height, end);
        let cols = width.min(n - start);
        let mut coverage = [[0u64; 4]; 512];
        for engine in 0..2 {
            let desc = g.descriptor(t, engine, 0).unwrap();
            let d = desc.words();
            assert_eq!(address(d, 2), C + u64::from(row * n + start) * 2);
            assert_eq!(
                address(d, 4),
                g.matrix_spans()[0].0 + u64::from(row * k) * bytes
            );
            assert_eq!(address(d, 6), B + u64::from(start * k) * bytes);
            assert_eq!((d[14], d[15], d[24]), (k, k * height, k));
            assert_eq!((d[36], d[37], d[46]), (k, k * cols, k));
            assert_eq!((d[58], d[59]), (cols, n * height));
            let walks = (d[158] >> 8) + 1;
            assert_eq!(d[158] & 0xff, 0);
            assert_eq!(walks * d[63], cols);
            assert_eq!(d[42], d[63] * k);
            assert_eq!(d[163], if hold { walks - 1 } else { 0 });
            assert_eq!(d[8] & 0x3f, if hold && walks > 1 { 2 } else { 0 });
            assert_eq!(&d[80..85], &[0x0001_bf7f, 0, 0x8000_0001, 0, 0x8000_0001]);
            for slot in (137..157).step_by(5) {
                for r in 0..=d[157] {
                    let offset = d[76] + d[slot + 1] + r * d[72];
                    assert!(offset < n * height && offset.is_multiple_of(n));
                    let line = &mut coverage[(offset / n) as usize];
                    for w in 0..walks {
                        let x = d[slot] + w * d[63];
                        assert!(x < cols && x.is_multiple_of(128));
                        let (word, bit) = ((x / 128 / 64) as usize, 1 << (x / 128 % 64));
                        assert_eq!(line[word] & bit, 0);
                        line[word] |= bit;
                    }
                }
            }
        }
        let full: [u64; 4] = core::array::from_fn(|w| {
            let bits = (cols / 128).saturating_sub(64 * w as u32).min(64);
            if bits == 64 {
                u64::MAX
            } else {
                (1 << bits) - 1
            }
        });
        assert!(coverage[..height as usize].iter().all(|&r| r == full));
        end += height * cols;
    }
    assert_eq!(end, m * n);
    assert_eq!(g.descriptor(g.tile_count(), 0, 0), Err(Error::Tile));
}
#[test]
fn panel_bases_clipping_repeat_and_reload() {
    for (m, k, n) in [
        (256, 4096, 512),
        (512, 5120, 17 * 512),
        (768, 4224, 29 * 512),
        (1024, 32768, 32768),
    ] {
        for fp in [false, true] {
            let g = panel(m, k, n, fp, A).unwrap();
            for height in [256, 512] {
                for width in [512, 3 * 512, 8192, 34 * 512, 32768] {
                    for hold in [false, true] {
                        let plan = g.with_panel_walk(height, width, hold);
                        if m % height != 0 || (hold && (!fp || k > 5120)) {
                            assert!(plan.is_none());
                            continue;
                        }
                        let t = plan.unwrap();
                        assert_eq!(t.tile_count(), m / height * n.div_ceil(width));
                        panel_coverage(t, height, width, hold);
                    }
                }
            }
        }
    }
}
#[test]
fn panel_rejects_unsafe_repeats_and_cross_aperture_views() {
    let (m, k, n) = (256, 5120, 1024);
    let g = panel(m, k, n, true, A).unwrap();
    for (h, w) in [
        (0, 512),
        (128, 512),
        (256, 0),
        (256, 256),
        (256, 513),
        (256, 32768 + 512),
        (256, 65536),
        (512, 1024),
    ] {
        assert!(g.with_panel_walk(h, w, true).is_none());
    }
    assert!(
        panel(m, k + 128, n, true, A)
            .unwrap()
            .with_panel_walk(m, 8192, true)
            .is_none()
    );
    for (mm, kk, nn) in [
        (0, k, n),
        (128, k, n),
        (m + 1, k, n),
        (1280, k, n),
        (m, 64, n),
        (m, k + 1, n),
        (m, k, n + 64),
        (m, k, 262144 + 128),
    ] {
        assert!(panel(mm, kk, nn, false, A).is_err());
        assert!(panel(mm, kk, nn, true, A).is_err());
    }
    let error = Err(LayoutError::Matrix(Error::Address));
    let hot = SRAM_BASE_ADDR;
    // Only 256-, 512- and 1024-row panels may read A from SRAM.
    assert_eq!(panel(768, k, n, false, hot), error);
    assert_eq!(panel(768, k, n, true, hot), error);
    for rows in [256, 512, 1024] {
        assert!(panel(rows, k, n, false, hot).is_ok());
        assert_eq!(panel(rows, k, n, false, hot + SRAM_SIZE - 128), error);
    }
    assert_eq!(panel(m, k, n, false, hot + SRAM_SIZE - 128), error);
    assert_eq!(panel(m, k, n, true, hot + 1), error);
    assert_eq!(g.with_b_address(hot), Err(Error::Address));
    assert_eq!(
        Gemm::bf16_panel_nk(m, k, n, bf(A, m, k), bf(hot, n, k), bf(C, m, n)),
        error
    );
    assert_eq!(
        Gemm::bf16_panel_nk(m, k, n, bf(A, m, k), bf(B, n, k), bf(hot, m, n)),
        error
    );
    assert_eq!(
        Gemm::bf16_panel_nk(m, k, n, bf(A, m, k), bf(B, n, k + 1), bf(C, m, n)),
        Err(LayoutError::Stride)
    );
    assert_eq!(
        Gemm::bf16_panel_nk(m, k, n, bf(A, m, k), bf(B, n, k), bf(A, m, n)),
        Err(LayoutError::Matrix(Error::Overlap))
    );
    assert_eq!(
        Gemm::fp8_143_panel_nk(
            m,
            k,
            n,
            Fp8Matrix::new(A, u64::from(m * k), k, 3),
            Fp8Matrix::new(B, u64::from(n * k), k, 7),
            bf(C, m, n)
        ),
        Err(LayoutError::Matrix(Error::Bias))
    );
    for fp in [true, false] {
        for (rows, width) in [(256, 8192), (512, 1024), (1024, 512)] {
            let p = panel(rows, k, n, fp, hot)
                .unwrap()
                .with_panel_walk(256, width, false)
                .unwrap();
            assert_eq!(p.matrix_spans()[0].0, hot);
            panel_coverage(p, 256, width, false);
            assert!(p.with_tall_nk().is_none());
            assert!(p.with_row_block(512).is_none());
            assert!(p.with_row_loop().is_none());
        }
    }
}
