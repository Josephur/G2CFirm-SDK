// SPDX-License-Identifier: MIT OR Apache-2.0
//! Independent row-tile register replay and validation of consumer waits.

use super::*;

#[test]
fn packed_tall_tiles_cross_the_list_limit_between_tpc_work() {
    let auth = kernel(&[0; 32]);
    for (m, n, tall, count) in [
        (256u32, 18 * 1024u32, false, 72),
        (128, 33280, true, 65),
        (256, 33280, true, 65),
    ] {
        let k = 4224;
        let a = BASE + (36 << 20);
        let b = BASE + (64 << 20);
        let c = Bf16Matrix::new(BASE + (512 << 20), u64::from(2 * m * n), n);
        for fp in [false, true] {
            let g = if fp {
                Gemm::fp8_143_long_nk(
                    m,
                    k,
                    n,
                    Fp8Matrix::new(a, u64::from(m * k), k, 7),
                    Fp8Matrix::new(b, u64::from(n * k), k, 7),
                    c,
                )
            } else {
                Gemm::bf16_long_nk(
                    m,
                    k,
                    n,
                    Bf16Matrix::new(a, u64::from(2 * m * k), k),
                    Bf16Matrix::new(b, u64::from(2 * n * k), k),
                    c,
                )
            }
            .unwrap();
            let g = if tall { g.with_tall_nk().unwrap() } else { g };
            assert_eq!(g.tile_count(), count);
            let nodes = [
                Node {
                    op: add_from(&auth, 1, 0, Cache::Prefetch),
                    after: vec![],
                },
                Node {
                    op: Operation::Gemm(g),
                    after: vec![0],
                },
                Node {
                    op: add_from(&auth, 1, 2, Cache::Resident),
                    after: vec![1],
                },
            ];
            for depth in [5, 128] {
                let d = Dag::new_with_capabilities(
                    &nodes,
                    &[data(), span(32 << 20, 600 << 20)],
                    commands(),
                    &[KernelBinding::from_authenticated(code(), &auth)],
                    &pool(),
                    None,
                    Signaling::Fused {
                        table: None,
                        depth,
                        policy: Fusion::WindowedTiled,
                    },
                )
                .unwrap();
                assert_eq!(d.issued_mme_wds, count);
                assert_eq!(d.stock_mme_wds, count);
                let starts: Vec<_> = d
                    .dispatch_map()
                    .unwrap()
                    .iter()
                    .enumerate()
                    .filter_map(|(i, r)| match r {
                        DispatchInfo::Work { tile, .. } if d.dispatch_nodes(i).unwrap() == [1] => {
                            Some(*tile)
                        }
                        _ => None,
                    })
                    .collect();
                assert_eq!(starts, [0, 64]);
                assert_eq!(d.increments(), 6);
                assert_eq!(d.windows.len(), if depth == 5 { 2 } else { 0 });
                check_registers(&d, &nodes, &[]);
            }
        }
    }
}

#[test]
fn repeated_nk_resets_the_column_loop_and_signals_once_per_descriptor() {
    let auth = kernel(&[0; 32]);
    let k = 4096;
    for (width, n, count) in [
        (32768, 32768, 1),
        (32768, 32768 + 1024 + 512, 3),
        (2048, 64 * 2048 + 512, 65),
    ] {
        let base = Gemm::bf16_long_nk(
            1,
            k,
            n,
            Bf16Matrix::new(matrix(0).address(), 2 * u64::from(k), k),
            Bf16Matrix::new(BASE + (64 << 20), 2 * u64::from(k) * u64::from(n), k),
            Bf16Matrix::new(BASE + (1100 << 20), 2 * u64::from(n), n),
        )
        .unwrap();
        let g = base.with_repeated_nk(width).unwrap();
        assert_eq!(g.tile_count(), count);
        for cp in 0..2 {
            let d = g.descriptor(0, cp, 0).unwrap();
            assert_eq!(d.words()[158], width / 1024 - 1);
            assert_eq!(d.words()[163], width / 1024 - 1);
            if count == 3 {
                for j in 1..=2 {
                    assert_eq!(g.descriptor(j, cp, 0), base.descriptor(31 + j, cp, 0));
                }
            }
        }
        let nodes = [
            Node {
                op: add_from(&auth, 1, 0, Cache::Prefetch),
                after: vec![],
            },
            Node {
                op: Operation::Gemm(g),
                after: vec![0],
            },
            Node {
                op: add_from(&auth, 1, 2, Cache::Resident),
                after: vec![1],
            },
        ];
        let d = Dag::new_tiled_mixed_pipeline(
            &nodes,
            &buffers(),
            commands(),
            &[(code(), &auth)],
            &pool(),
        )
        .unwrap();
        assert_eq!((d.stock_mme_wds, d.issued_mme_wds), (count, count));
        check_registers(&d, &nodes, &[]);
        if count <= 64 {
            let Dispatch::Pipeline([_, t]) = d.dispatches[0] else {
                panic!()
            };
            let tc = read(&d, t.0.context.unwrap(), 44);
            assert_eq!(tc[22 + 15] >> 16 & 3, 2);
            assert_eq!(tc[22 + 17], count << 16);
            assert_eq!(d.increments(), 1);
        } else {
            let tiles: Vec<_> = d
                .dispatch_map()
                .unwrap()
                .iter()
                .enumerate()
                .filter_map(|(i, info)| match info {
                    DispatchInfo::Work { tile, .. } if d.dispatch_nodes(i).unwrap() == [1] => {
                        Some(*tile)
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(tiles, [0, 64]);
        }
    }
}

fn dense_row_product(m: u32, k: u32, n: u32, b: BLayout, offset: u64) -> Fp32Gemm {
    let ldb = if b == BLayout::Nk { k } else { n };
    Fp32Gemm::new(
        m,
        k,
        n,
        b,
        Bf16Matrix::new(BASE + (64 << 20), u64::from(m * k) * 2, k),
        Bf16Matrix::new(BASE + (96 << 20), u64::from(k * n) * 2, ldb),
        Fp32Matrix::new(BASE + (160 << 20) + offset, u64::from(m * n) * 4, n),
    )
    .unwrap()
}

fn stock_rows(nodes: &[Node], auth: &Authenticated<'_>, depth: u32) -> Dag {
    Dag::new_with_capabilities(
        nodes,
        &buffers(),
        commands(),
        &[KernelBinding::from_authenticated(code(), auth)],
        &pool(),
        None,
        Signaling::Fused {
            table: None,
            depth,
            policy: Fusion::WindowedTiled,
        },
    )
    .unwrap()
}

#[test]
fn stock_fp32_rows_replay_each_descriptor_and_wait_through_last_tile() {
    let auth = kernel(&[0; 32]);
    for m in [6u32, 48, 64, 65, 96, 192, 384, 768, 1536] {
        for dim in [256, 512, 1024, 2048, 4096] {
            for (layout, k, n) in [(BLayout::Nk, 256, dim), (BLayout::Kn, dim, 256)] {
                let g = dense_row_product(m, k, n, layout, 0);
                let count = g.tile_count();
                assert_eq!(count, m.div_ceil(64));
                let one = [Node {
                    op: Operation::Fp32(g),
                    after: vec![],
                }];
                let d = stock_rows(&one, &auth, 5);
                assert_eq!(d.issued_mme_wds, count);
                assert_eq!(d.increments(), 1);
                assert_eq!(d.dispatch_nodes(0), Some([0].as_slice()));
                check_registers(&d, &one, &[]);
                let mixed = Dag::new_tiled_mixed_pipeline(
                    &one,
                    &buffers(),
                    commands(),
                    &[(code(), &auth)],
                    &pool(),
                )
                .unwrap();
                assert_eq!(d.image(), mixed.image());
                let nodes = [
                    Node {
                        op: add_from(&auth, 1, 0, Cache::Prefetch),
                        after: vec![],
                    },
                    one[0].clone(),
                    Node {
                        op: add_from(&auth, 1, 2, Cache::Resident),
                        after: vec![1],
                    },
                ];
                let mut nodes = nodes;
                nodes[1].after.push(0);
                let d = stock_rows(&nodes, &auth, 5);
                assert_eq!(d.increments(), 1);
                assert_eq!(d.issued_mme_wds, count);
                check_registers(&d, &nodes, &[]);
                let Dispatch::Pipeline([a, b]) = d.dispatches[0] else {
                    panic!()
                };
                let desc = read(&d, a.0.context.unwrap(), 9 * count as usize);
                for (j, w) in desc.chunks_exact(9).enumerate() {
                    let mut expect = mme_context(CMD_COMMIT);
                    if j == 0 {
                        expect[1] |= 1 << 24;
                        expect[2] = 32;
                    }
                    assert_eq!(w, expect);
                }
                let t = read(&d, b.0.context.unwrap(), 44);
                assert_eq!(t[37] >> 16 & 3, 2);
                assert_eq!(t[39], count << 16);
            }
        }
    }
}

#[test]
fn stock_fp32_rows_cross_lists_only_between_complete_results() {
    let auth = kernel(&[0; 32]);
    for (m, lists) in [(768, 1), (1024, 1), (1025, 2), (1536, 2)] {
        let mut nodes = vec![];
        for i in 0..4 {
            let g = dense_row_product(m, 256, 512, BLayout::Nk, i * (16 << 20));
            nodes.push(Node {
                op: Operation::Fp32(g),
                after: vec![],
            });
        }
        let d = stock_rows(&nodes, &auth, 5);
        assert_eq!(d.increments(), lists);
        assert_eq!(d.issued_mme_wds, 4 * m.div_ceil(64));
        check_registers(&d, &nodes, &[]);
        let mut one = 0;
        for i in 0..lists {
            let ids = d.dispatch_nodes(i as usize).unwrap();
            for id in ids {
                assert_eq!(*id, one);
                one += 1;
            }
        }
        assert_eq!(one, 4);
    }
}

#[test]
fn stock_fp32_lists_take_other_formats_and_column_cuts() {
    let auth = kernel(&[0; 32]);
    let quant = Fp32Gemm::fp8_143(
        128,
        256,
        512,
        BLayout::Nk,
        Fp8Matrix::new(BASE + (64 << 20), 128 * 256, 256, 7),
        Fp8Matrix::new(BASE + (96 << 20), 512 * 256, 256, 7),
        Fp32Matrix::new(BASE + (160 << 20), 128 * 512 * 4, 512),
    )
    .unwrap();
    let subline = dense_row_product(128, 256, 512, BLayout::Nk, 4);
    for g in [
        quant,
        subline,
        dense_row_product(128, 2048, 4096, BLayout::Kn, 0).without_short_rows(),
    ] {
        let nodes = [Node {
            op: Operation::Fp32(g),
            after: vec![],
        }];
        let d = stock_rows(&nodes, &auth, 128);
        assert!(g.tile_count() > 1);
        assert_eq!((d.increments(), d.issued_mme_wds), (1, g.tile_count()));
        check_registers(&d, &nodes, &[]);
        let mixed = Dag::new_tiled_mixed_pipeline(
            &nodes,
            &buffers(),
            commands(),
            &[(code(), &auth)],
            &pool(),
        )
        .unwrap();
        assert_eq!(d.image(), mixed.image());
        assert_eq!(d.dispatch_map(), mixed.dispatch_map());
    }
}

#[test]
fn short_fp32_rows_join_one_list_in_both_formats() {
    let auth = kernel(&[0; 32]);
    let m = 128u32;
    for (k, n) in [
        (4096u32, 768u32),
        (4096, 1024),
        (7168, 1536),
        (4096, 2048),
        (4096, 2688),
    ] {
        for fp8 in [false, true] {
            let g = if fp8 {
                Fp32Gemm::fp8_143(
                    m,
                    k,
                    n,
                    BLayout::Kn,
                    Fp8Matrix::new(BASE + (64 << 20), u64::from(m * k), k, 7),
                    Fp8Matrix::new(BASE + (96 << 20), u64::from(k * n), n, 7),
                    Fp32Matrix::new(BASE + (160 << 20), u64::from(m * n) * 4, n),
                )
                .unwrap()
            } else {
                dense_row_product(m, k, n, BLayout::Kn, 0)
            };
            assert!(g.is_short_rows());
            let tiles = g.without_short_rows();
            for (plan, wds) in [(g, 1), (tiles, 2 * n.div_ceil(1024))] {
                let nodes = [
                    Node {
                        op: add_from(&auth, 1, 0, Cache::Prefetch),
                        after: vec![],
                    },
                    Node {
                        op: Operation::Fp32(plan),
                        after: vec![0],
                    },
                    Node {
                        op: add_from(&auth, 1, 2, Cache::Resident),
                        after: vec![1],
                    },
                ];
                let d = stock_rows(&nodes, &auth, 128);
                assert_eq!(d.issued_mme_wds, wds);
                assert_eq!(d.increments(), 1);
                check_registers(&d, &nodes, &[]);
            }
        }
    }
}

#[test]
fn tall_fp32_rows_check_both_engine_bases_and_signal_the_final_tile() {
    let auth = kernel(&[0; 32]);
    for m in [96u32, 128, 160, 224, 256, 288, 384, 768, 1536, 2048] {
        for k in [256, 512, 4096] {
            for n in [256, 512] {
                for layout in [BLayout::Kn, BLayout::Nk] {
                    let g = dense_row_product(m, k, n, layout, 0);
                    let tall = g.with_tall_rows().unwrap();
                    assert_eq!(g.matrix_spans(), tall.matrix_spans());
                    assert_eq!(tall.tile_count(), m.div_ceil(256));
                    assert_eq!(tall.tile_count(), tall.row_tile_count());
                    assert_eq!(tall.with_tall_rows(), Some(tall));
                    assert!(tall.with_b_address(BASE + (96 << 20) + 2).is_err());
                    let [a, b, c] = g.matrix_spans();
                    let mut rows = 0;
                    for tile in 0..tall.tile_count() {
                        let h = (m - rows).min(256);
                        for cp in [0u32, 1] {
                            let desc = tall.descriptor(tile, cp, 0).unwrap();
                            let d = desc.words();
                            let ptr = |i: usize| u64::from(d[i]) | (u64::from(d[i + 1]) << 32);
                            assert_eq!(ptr(2), c.0 + u64::from(4 * n * rows));
                            assert_eq!(ptr(4), a.0 + u64::from(2 * k * rows));
                            assert_eq!(ptr(6), b.0);
                            assert_eq!((d[14], d[15], d[58], d[59]), (k, h * k, n, h * n));
                            assert_eq!(d[10] >> 28, 10);
                        }
                        rows += h;
                    }
                    assert_eq!(rows, m);
                    let nodes = [
                        Node {
                            op: add_from(&auth, 1, 0, Cache::Prefetch),
                            after: vec![],
                        },
                        Node {
                            op: Operation::Fp32(tall),
                            after: vec![0],
                        },
                        Node {
                            op: add_from(&auth, 1, 2, Cache::Resident),
                            after: vec![1],
                        },
                    ];
                    let d = stock_rows(&nodes, &auth, 5);
                    assert_eq!(d.increments(), 1);
                    assert_eq!(d.issued_mme_wds, tall.tile_count());
                    check_registers(&d, &nodes, &[]);
                    let Dispatch::Pipeline([_, b]) = d.dispatches[0] else {
                        panic!()
                    };
                    assert_eq!(
                        read(&d, b.0.context.unwrap(), 44)[39],
                        tall.tile_count() << 16
                    );
                }
            }
        }
    }
}

#[test]
fn tall_fp32_stays_inside_its_contract() {
    for (m, k, n, off) in [
        (64, 256, 512, 0),
        (97, 256, 512, 0),
        (128, 256, 192, 0),
        (128, 256, 1024, 0),
        (128, 128, 256, 0),
        (128, 256, 256, 4),
        (128, 8192, 256, 0),
    ] {
        assert!(
            dense_row_product(m, k, n, BLayout::Kn, off)
                .with_tall_rows()
                .is_none()
        );
    }
    for n in [128, 256, 512] {
        let g = dense_row_product(128, 256, n, BLayout::Kn, 0);
        assert_eq!(g.with_tall_rows().map(|g| g.tile_count()), Some(1));
    }
    let pitched = Fp32Gemm::new(
        128,
        256,
        512,
        BLayout::Kn,
        Bf16Matrix::new(BASE + (64 << 20), 128 * 512 * 2, 512),
        Bf16Matrix::new(BASE + (96 << 20), 256 * 512 * 2, 512),
        Fp32Matrix::new(BASE + (160 << 20), 128 * 512 * 4, 512),
    )
    .unwrap();
    assert!(pitched.with_tall_rows().is_none());
    let quant = Fp32Gemm::fp8_143(
        128,
        256,
        512,
        BLayout::Nk,
        Fp8Matrix::new(BASE + (64 << 20), 128 * 256, 256, 7),
        Fp8Matrix::new(BASE + (96 << 20), 512 * 256, 256, 7),
        Fp32Matrix::new(BASE + (160 << 20), 128 * 512 * 4, 512),
    )
    .unwrap();
    assert!(quant.with_tall_rows().is_none());
}

#[test]
fn row_programs_replay_through_nonzero_wait_and_replacement_on_both_engines() {
    let auth = kernel(&[0; 32]);
    let m = 1536u32;
    let n = 4096u32;
    let k = 256u32;
    let half = Gemm::bf16_nk(
        m,
        k,
        n,
        Bf16Matrix::new(BASE + (64 << 20), u64::from(m * k * 2), k),
        Bf16Matrix::new(BASE + (96 << 20), u64::from(n * k * 2), k),
        Bf16Matrix::new(BASE + (160 << 20), u64::from(m * n * 2), n),
    )
    .unwrap()
    .with_row_block(512)
    .unwrap();
    let byte = Fp32Gemm::fp8_143(
        m,
        n,
        k,
        BLayout::Kn,
        Fp8Matrix::new(BASE + (64 << 20), u64::from(m * n), n, 7),
        Fp8Matrix::new(BASE + (96 << 20), u64::from(n * k), k, 7),
        Fp32Matrix::new(BASE + (160 << 20), u64::from(m * k * 4), k),
    )
    .unwrap()
    .with_split_rows()
    .unwrap();
    let fp = dense_row_product(m, k, n, BLayout::Nk, 0)
        .with_row_block(512)
        .unwrap();
    let split = dense_row_product(m, n, k, BLayout::Kn, 0)
        .with_split_rows()
        .unwrap();
    for op in [
        Operation::Gemm(half),
        Operation::Fp32(byte),
        Operation::Fp32(fp),
        Operation::Fp32(split),
    ] {
        let nodes = [
            Node {
                op: add_from(&auth, 1, 0, Cache::Prefetch),
                after: vec![],
            },
            Node { op, after: vec![0] },
            Node {
                op: add_from(&auth, 1, 2, Cache::Resident),
                after: vec![1],
            },
        ];
        let d = stock_rows(&nodes, &auth, 5);
        assert_eq!(d.increments(), 1);
        assert_eq!(d.issued_mme_wds, 3);
        assert_eq!(d.stock_mme_wds, 3);
        check_registers(&d, &nodes, &[]);
        let Dispatch::Pipeline([a, b]) = d.dispatches[0] else {
            panic!()
        };
        let contexts = read(&d, a.0.context.unwrap(), 27);
        for (j, w) in contexts.chunks_exact(9).enumerate() {
            let mut expect = mme_context(CMD_COMMIT);
            if j == 0 {
                expect[1] |= 1 << 24;
                expect[2] = 32;
            }
            assert_eq!(w, expect);
        }
        let t = read(&d, b.0.context.unwrap(), 44);
        assert_eq!(t[37] >> 16 & 3, 2);
        assert_eq!(t[39], 3 << 16);
    }
}

#[test]
fn held_reloaded_and_sram_panels_keep_both_engines_and_the_final_wait() {
    let auth = kernel(&[0; 32]);
    let hot =
        crate::arena::Arena::sram(crate::arena::SRAM_BYTES - crate::arena::SCAL_BARRIER_BYTES)
            .unwrap()
            .backing();
    // Reuse a common B. Change A location, scratch repeat, per-engine
    // layout and final clipping without resetting the register oracle.
    let buffers = [data(), span(64 << 20, 680 << 20), hot];
    let wide = 33 * 512u32;
    for cols in [512, 8192] {
        let mut nodes = vec![Node {
            op: add_from(&auth, 1, 0, Cache::Prefetch),
            after: vec![],
        }];
        let mut wds = 0;
        for (i, (m, h, reuse)) in [
            (256, 256, true),
            (1024, 512, true),
            (256, 256, false),
            (1024, 256, false),
        ]
        .into_iter()
        .enumerate()
        {
            let fp = |base, rows: u32| Fp8Matrix::new(base, u64::from(rows) * 4096, 4096, 7);
            let a = if i == 2 {
                hot.address()
            } else {
                BASE + (80 << 20)
            };
            let product = Gemm::fp8_143_panel_nk(
                m,
                4096,
                wide,
                fp(a, m),
                fp(BASE + (136 << 20), wide),
                Bf16Matrix::new(
                    BASE + ((240 + i as u64 * 48) << 20),
                    u64::from(m * wide) * 2,
                    wide,
                ),
            )
            .unwrap()
            .with_panel_walk(h, cols, reuse)
            .unwrap();
            wds += product.tile_count();
            nodes.push(Node {
                op: Operation::Gemm(product),
                after: vec![i],
            });
        }
        nodes.push(Node {
            op: add_from(&auth, 1, 2, Cache::Resident),
            after: vec![4],
        });
        let build = |buf: &[Span]| {
            Dag::new_with_capabilities(
                &nodes,
                buf,
                commands(),
                &[KernelBinding::from_authenticated(code(), &auth)],
                &pool(),
                None,
                Signaling::Fused {
                    table: None,
                    depth: 5,
                    policy: Fusion::WindowedTiled,
                },
            )
        };
        assert!(matches!(build(&buffers[..2]), Err(PacketError::Address)));
        let d = build(&buffers).unwrap();
        assert_eq!(d.stock_mme_wds, wds);
        assert_eq!(d.issued_mme_wds, wds);
        check_registers(&d, &nodes, &[]);
        if cols == 8192 {
            assert_eq!(d.increments(), 1);
            let Dispatch::Pipeline([_, t]) = d.dispatches[0] else {
                panic!()
            };
            let tc = read(&d, t.0.context.unwrap(), 44);
            assert_eq!(tc[37] >> 16 & 3, 2);
            assert_eq!(tc[39], wds << 16);
        } else {
            assert!(d.increments() > 4);
        }
    }
}

#[test]
fn short_k_and_partial_columns_share_packed_lists() {
    let auth = kernel(&[0; 32]);
    let views = |m: u32, k: u32, n: u32| {
        let at = |mib: u64, r, c| {
            let bytes = 2 * u64::from(r) * u64::from(c);
            Bf16Matrix::new(BASE + (mib << 20), bytes, c)
        };
        (at(40, m, k), at(64, n, k), at(2200, m, n))
    };
    let quant = |v: Bf16Matrix| Fp8Matrix::new(v.address, v.bytes / 2, v.row_stride, 7);
    let long = |fp8, m, k, n| {
        let (a, b, c) = views(m, k, n);
        if fp8 {
            Gemm::fp8_143_long_nk(m, k, n, quant(a), quant(b), c).unwrap()
        } else {
            Gemm::bf16_long_nk(m, k, n, a, b, c).unwrap()
        }
    };
    let panel = |fp8, m, k, n, width| {
        let (a, b, c) = views(m, k, n);
        let g = if fp8 {
            Gemm::fp8_143_panel_nk(m, k, n, quant(a), quant(b), c)
        } else {
            Gemm::bf16_panel_nk(m, k, n, a, b, c)
        };
        g.unwrap().with_panel_walk(512, width, false).unwrap()
    };
    let sram = Arena::sram(crate::arena::SRAM_BYTES).unwrap().backing();
    let check = |g: Gemm, tiled_mixed: bool, starts: &[u32]| {
        let nodes = [
            Node {
                op: add_from(&auth, 1, 0, Cache::Prefetch),
                after: vec![],
            },
            Node {
                op: Operation::Gemm(g),
                after: vec![0],
            },
            Node {
                op: add_from(&auth, 1, 2, Cache::Resident),
                after: vec![1],
            },
        ];
        let d = Dag::new_with_capabilities(
            &nodes,
            &[data(), span(32 << 20, 2600 << 20), sram],
            commands(),
            &[KernelBinding::from_authenticated(code(), &auth)],
            &pool(),
            None,
            Signaling::Fused {
                table: None,
                depth: 128,
                policy: if tiled_mixed {
                    Fusion::TiledMixed
                } else {
                    Fusion::WindowedTiled
                },
            },
        )
        .unwrap();
        assert_eq!(
            (d.stock_mme_wds, d.issued_mme_wds),
            (g.tile_count(), g.tile_count())
        );
        let map = d.dispatch_map().unwrap();
        let tiles: Vec<_> = (0..map.len())
            .filter(|&i| d.dispatch_nodes(i).is_some_and(|ids| ids.contains(&1)))
            .filter_map(|i| match map[i] {
                DispatchInfo::Work { tile, .. } => Some(tile),
                _ => None,
            })
            .collect();
        assert_eq!(tiles, starts, "{g:?}");
        // The replay reads packed lists. Unpacked tiles use the older form.
        if starts.len() == g.tile_count().div_ceil(64) as usize {
            check_registers(&d, &nodes, &[]);
        }
    };
    for (mixed, fp8) in [(false, false), (true, false), (false, true), (true, true)] {
        for (g, count) in [
            (long(fp8, 16, 3840, 15360), 15),
            (long(fp8, 1, 4096, 3840), 4),
            (
                long(fp8, 16, 2560, 2560).with_repeated_nk(32768).unwrap(),
                2,
            ),
            (long(fp8, 3, 1536, 4096 + 128), 2),
            (long(fp8, 128, 2560, 640).with_tall_nk().unwrap(), 2),
            (panel(fp8, 512, 3840, 4096 + 256, 512), 9),
        ] {
            assert_eq!(g.tile_count(), count);
            check(g, mixed, &[0]);
        }
        let wide = long(fp8, 1, 3840, 262144);
        assert_eq!(wide.tile_count(), 256);
        check(wide, mixed, &[0, 64, 128, 192]);
    }
    // Products that bf16_nk also builds keep one dispatch per tile here.
    let (a, b, c) = views(128, 1024, 512);
    let g = Gemm::bf16_nk(128, 1024, 512, a, b, c).unwrap();
    assert_eq!(g, long(false, 128, 1024, 512));
    check(g, false, &[0]);
    check(g, true, &[0, 1]);
    check(long(true, 128, 1024, 512), true, &[0]);
    // B in SRAM takes the lists of B in HBM. The narrow products that
    // bf16_nk accepted there before keep one dispatch per tile.
    let move_b = |g: Gemm| g.with_b_address(sram.address()).unwrap();
    for mixed in [false, true] {
        for g in [
            long(false, 16, 1024, 16384),
            long(false, 200, 8320, 1024),
            long(false, 1, 19968, 896),
            long(false, 16, 4096, 2560).with_repeated_nk(32768).unwrap(),
        ] {
            check(move_b(g), mixed, &[0]);
        }
        check(move_b(long(false, 256, 128, 131072)), mixed, &[0, 64]);
    }
    let narrow = move_b(long(false, 128, 1024, 256));
    check(narrow, false, &[0]);
    check(narrow, true, &[0, 1]);
}
