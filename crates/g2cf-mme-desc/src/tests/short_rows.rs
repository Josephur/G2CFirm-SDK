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
            [128, 4096, 128],
            [128, 4096, 256],
            [128, 4096, 512],
            [128, 4096, 704],
            [128, 4096, 1023],
            [128, 4096, 1025],
        ];
        let mut others = [base; 10]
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

#[test]
fn generalized_short_rows_encode_and_replay_valid_kn_geometries() {
    extern crate std;
    use super::replay::{a_reads, b_reads, c_writes, check_fields};
    use std::vec;

    for fp8 in [false, true] {
        for [m, k, n] in [
            [128, 2048, 768],
            [128, 4096, 768],
            [128, 4096, 1152],
            [128, 7168, 1536],
            [128, 2048, 2688],
            [128, 4096, 2688],
            [128, 7168, 2688],
            [128, 7168, 4096],
        ] {
            let s = Shape {
                dims: [m, k, n],
                ..shape(n, fp8)
            };
            let g = s.plan();
            assert!(g.is_short_rows(), "fp8={fp8} {m}x{k}x{n}");
            assert_eq!((g.tile_count(), g.row_tile_count()), (1, 1));

            let bytes = g.input().bytes();
            let line = 128 / bytes;
            let loops = n.div_ceil(1024);
            let held = loops > 1 && k * bytes <= 4096;
            let c_lines = (n / 128) as usize;
            let mut stored = vec![0u8; m as usize * c_lines];

            for engine in 0..2 {
                let desc = g.descriptor(0, engine, 0).unwrap();
                let d = desc.words();
                check_fields(d);
                assert_eq!((address(d, 2), address(d, 4), address(d, 6)), (C, A, B));
                assert_eq!((d[158] & 0xff) + 1, loops);
                assert_eq!(d[158] >> 8, 0);
                // Tensor COut roiSize[0] (word 68) must remain 256 on multi-loop
                // short walks so earlier 1024-column iterations are not clipped.
                if loops > 1 {
                    assert_eq!(d[68], 256, "fp8={fp8} {m}x{k}x{n} engine={engine}");
                } else {
                    let want_roi = n.saturating_sub(engine * 512).clamp(1, 256);
                    assert_eq!(d[68], want_roi, "fp8={fp8} {m}x{k}x{n} engine={engine}");
                }
                assert_eq!(d[163], if held { loops - 1 } else { 0 });
                assert_eq!(d[8] & 0x3f, u32::from(held));

                let mut columns = vec![0u32; c_lines];
                c_writes(d, |w| {
                    assert!(w.flat.is_multiple_of(u64::from(n)) && w.column.is_multiple_of(128));
                    let row = (w.flat / u64::from(n)) as usize;
                    assert!(row < m as usize && w.column < n);
                    stored[row * c_lines + w.column as usize / 128] += 1;
                    columns[w.column as usize / 128] += 1;
                });
                assert!(columns.iter().all(|&c| c == 0 || c == m));

                let mut rows = vec![0u32; m as usize];
                a_reads(d, |r| {
                    assert!(r.column == 0 && r.flat.is_multiple_of(u64::from(k)));
                    rows[(r.flat / u64::from(k)) as usize] += 1;
                });
                let expected_a = if held { 1 } else { loops };
                assert!(rows.iter().all(|&r| r == expected_a));

                let b_inner = n / line;
                let mut reads = vec![0u8; (k * b_inner) as usize];
                b_reads(d, |r| {
                    assert!(r.flat.is_multiple_of(u64::from(n)));
                    let row = (r.flat / u64::from(n)) as u32;
                    assert!(row < k && r.column < n && r.column.is_multiple_of(line));
                    reads[(row * b_inner + r.column / line) as usize] += 1;
                });
                for row in 0..k {
                    for at in 0..b_inner {
                        let got = reads[(row * b_inner + at) as usize];
                        let col = at * line;
                        let used = columns[col as usize / 128] != 0;
                        assert_eq!(got, u8::from(used), "B {row},{at} engine={engine}");
                    }
                }
            }
            assert!(
                stored.iter().all(|&v| v == 1),
                "fp8={fp8} {m}x{k}x{n}: every C line written once"
            );

            // without_short_rows() restores the 64-row tiled plan cleanly.
            let plain = g.without_short_rows();
            assert!(!plain.is_short_rows());
            assert_eq!(plain.row_tile_count(), 2);
            assert_eq!(plain.tile_count(), 2 * n.div_ceil(1024));
        }
    }

    // Verify loop / SB-reuse ceiling: with K*bytes <= 4096, max_loops = MAX_SB_REUSE + 1 (241);
    // with K*bytes > 4096 (no A reuse), max_loops = 256.
    let wide_bases = [HBM, HBM + (1 << 30), HBM + (4 << 30)];
    let fp8_held_ok = Shape {
        dims: [128, 128, (MAX_SB_REUSE + 1) * 1024],
        bases: wide_bases,
        ..shape(1024, true)
    }
    .plan();
    assert!(fp8_held_ok.is_short_rows());
    let fp8_held_over = Shape {
        dims: [128, 128, (MAX_SB_REUSE + 2) * 1024],
        bases: wide_bases,
        ..shape(1024, true)
    }
    .plan();
    assert!(!fp8_held_over.is_short_rows());

    let bf16_reload_ok = Shape {
        dims: [128, 2112, 256 * 1024],
        bases: wide_bases,
        ..shape(1024, false)
    }
    .plan();
    assert!(bf16_reload_ok.is_short_rows());
    let bf16_reload_over = Shape {
        dims: [128, 2112, 257 * 1024],
        bases: wide_bases,
        ..shape(1024, false)
    }
    .plan();
    assert!(!bf16_reload_over.is_short_rows());
}

/// Slot plans with a BF16 store, as routed trains use them.
fn slot([m, k, n]: [u32; 3], layout: BLayout, fp8: bool, pad: [u32; 3]) -> Gemm {
    let (b_rows, width) = if layout == BLayout::Nk {
        (n, k)
    } else {
        (k, n)
    };
    let [lda, ldb, ldc] = [k + pad[0], width + pad[1], n + pad[2]];
    let size = |rows: u32, step: u32| u64::from(rows) * u64::from(step);
    let c = Bf16Matrix::new(C, size(m, ldc) * 2, ldc);
    if fp8 {
        Gemm::fp8_143(
            m,
            k,
            n,
            layout,
            Fp8Matrix::new(A, size(m, lda), lda, 7),
            Fp8Matrix::new(B, size(b_rows, ldb), ldb, 7),
            c,
        )
    } else {
        assert_eq!(layout, BLayout::Kn);
        Gemm::bf16(
            m,
            k,
            n,
            Bf16Matrix::new(A, size(m, lda) * 2, lda),
            Bf16Matrix::new(B, size(b_rows, ldb) * 2, ldb),
            c,
        )
    }
    .unwrap()
}

/// Replay both engines with the row count a matrix engine ARC writes into
/// `validElements[1]` of A and C. Every live output line has one writer.
/// That engine reads each live A row, and the B lines of its columns.
fn replay_slot(g: &Gemm, live: u32) {
    extern crate std;
    use super::replay::{a_reads, b_reads, c_writes, check_fields};
    use std::vec;

    let [m, k, n] = g.dimensions();
    let [lda, ldb, ldc] = g.row_strides();
    let nk = g.b_layout() == BLayout::Nk;
    let line = 128 / g.input().bytes();
    let lines = n.div_ceil(128) as usize;
    let mut stored = vec![0u8; m as usize * lines];
    assert_eq!(g.tile_count(), 1);
    for engine in 0..2 {
        let desc = g.descriptor(0, engine, 0).unwrap();
        let mut d = *desc.words();
        assert_eq!((address(&d, 2), address(&d, 4), address(&d, 6)), (C, A, B));
        assert_eq!((d[15], d[59]), (m * lda, m * ldc));
        (d[15], d[59]) = (live * lda, live * ldc);
        check_fields(&d);

        // Columns this engine stores. One port access covers 128 of them.
        let mut columns = vec![0u32; lines];
        c_writes(&d, |w| {
            assert!(w.flat.is_multiple_of(u64::from(ldc)) && w.column.is_multiple_of(128));
            let row = (w.flat / u64::from(ldc)) as usize;
            assert!(row < live as usize);
            stored[row * lines + w.column as usize / 128] += 1;
            columns[w.column as usize / 128] += 1;
        });
        assert!(columns.iter().all(|&c| c == 0 || c == live));

        let mut rows = vec![0u32; m as usize];
        a_reads(&d, |r| {
            assert!(r.column == 0 && r.flat.is_multiple_of(u64::from(lda)));
            rows[(r.flat / u64::from(lda)) as usize] += 1;
        });
        // A is read once, or again in each column step without the hold.
        let steps = rows[0];
        assert!(rows[..live as usize].iter().all(|&r| r == steps));
        assert!(rows[live as usize..].iter().all(|&r| r == 0));
        let held = k * g.input().bytes() <= 4096;
        if columns.iter().all(|&c| c == 0) {
            // Up to 256 columns, engine 1 only signals completion.
            assert!(engine == 1 && n <= 256 && steps == 0);
        } else {
            assert!(steps == 1 || (steps > 1 && !held), "K={k} N={n} {steps}");
        }

        // The reads of B do not depend on the row count.
        if live != m {
            continue;
        }
        let (outer, inner) = if nk { (n, 1) } else { (k, n.div_ceil(line)) };
        let mut reads = vec![0u32; (outer * inner) as usize];
        b_reads(&d, |r| {
            assert!(r.flat.is_multiple_of(u64::from(ldb)));
            let row = (r.flat / u64::from(ldb)) as u32;
            assert!(row < outer && r.column < if nk { k } else { n });
            reads[(row * inner + r.column / line) as usize] += 1;
        });
        for row in 0..outer {
            for at in 0..inner {
                let got = reads[(row * inner + at) as usize];
                let column = if nk { row } else { at * line };
                let used = columns[column as usize / 128] != 0;
                // B is never read twice, whatever the number of rows.
                assert!(got <= 1 && (!used || got == 1), "B {row},{at}: {got}");
            }
        }
    }
    for (i, &count) in stored.iter().enumerate() {
        let want = u8::from(i / lines < live as usize);
        assert_eq!(count, want, "row {} line {}", i / lines, i % lines);
    }
}

#[test]
fn tall_slots_read_b_once_and_clip_every_row_count() {
    use BLayout::{Kn, Nk};
    for (dims, layout, fp8, pad) in [
        ([128, 256, 256], Kn, false, [0; 3]),
        ([128, 320, 700], Kn, false, [0; 3]),
        ([128, 1024, 512], Kn, false, [0, 128, 64]),
        ([128, 2048, 1024], Kn, false, [0; 3]),
        ([128, 4096, 1024], Kn, false, [64; 3]),
        ([128, 8192, 1024], Kn, false, [0; 3]),
        ([128, 1024, 4096], Kn, false, [0; 3]),
        ([128, 384, 704], Kn, true, [0; 3]),
        ([128, 4096, 1024], Kn, true, [0; 3]),
        ([128, 8192, 1024], Kn, true, [128; 3]),
        ([128, 1024, 4096], Kn, true, [0; 3]),
        ([128, 4096, 512], Nk, true, [0; 3]),
        ([128, 2048, 700], Nk, true, [128, 256, 4]),
        ([128, 4096, 1024], Nk, true, [128, 0, 128]),
        ([65, 2048, 1024], Kn, false, [0; 3]),
        ([100, 1024, 1024], Nk, true, [0; 3]),
    ] {
        let tiles = slot(dims, layout, fp8, pad);
        let g = tiles.with_short_rows().unwrap();
        assert_eq!(g.matrix_spans(), tiles.matrix_spans());
        assert_eq!(g.row_strides(), tiles.row_strides());
        for live in [1, 31, 63, 64, 65, 127, 128] {
            replay_slot(&g, live.min(dims[0]));
        }
        // Completion and types are those of the 64-row tiles.
        for engine in 0..2 {
            let [new, old] = [g, tiles].map(|g| *g.descriptor(0, engine, 0).unwrap().words());
            assert_eq!(new[80..85], old[80..85]);
            assert_eq!(new[164], old[164]);
        }
    }
}

#[test]
fn short_slots_keep_their_walk_and_unsupported_shapes_are_refused() {
    use BLayout::{Kn, Nk};
    for (dims, layout, fp8, pad) in [
        ([1, 1024, 1024], Kn, false, [0; 3]),
        ([64, 1024, 1024], Kn, false, [0; 3]),
        ([129, 1024, 1024], Kn, false, [0; 3]),
        ([256, 1024, 1024], Kn, true, [0; 3]),
        // More than one spatial walk of the accumulators per slot.
        ([128, 2048, 1025], Kn, false, [0; 3]),
        ([128, 1024, 2048], Kn, false, [64, 0, 0]),
        ([128, 2048, 2048], Nk, true, [0; 3]),
    ] {
        let g = slot(dims, layout, fp8, pad);
        assert!(g.with_short_rows().is_none(), "{dims:?} {pad:?}");
    }
    // The mapping replaces no other one, and is not applied twice.
    let g = slot([128, 1024, 1024], Kn, false, [0; 3]);
    let tall = g.with_short_rows().unwrap();
    assert!(tall.with_short_rows().is_none());
}
