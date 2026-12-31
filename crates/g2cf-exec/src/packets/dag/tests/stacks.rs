// SPDX-License-Identifier: MIT OR Apache-2.0
//! Taller row blocks, hardware row loops and wide panels with A in SRAM.
//! Every MME command is replayed against its descriptor on both engines.
use super::mixed_pipeline::check_registers;
use super::*;
use g2cf_mme_desc::{BLayout, DenseF32Batch, Fp8Matrix, Fp32Gemm};

const A_AT: u64 = BASE + (64 << 20);
const B_AT: u64 = BASE + (128 << 20);
const C_AT: u64 = BASE + (256 << 20);

fn bf(address: u64, rows: u32, stride: u32) -> Bf16Matrix {
    Bf16Matrix::new(address, u64::from(rows) * u64::from(stride) * 2, stride)
}

fn f32m(address: u64, rows: u32, stride: u32) -> Fp32Matrix {
    Fp32Matrix::new(address, u64::from(rows) * u64::from(stride) * 4, stride)
}

fn fp8(address: u64, rows: u32, stride: u32) -> Fp8Matrix {
    Fp8Matrix::new(address, u64::from(rows) * u64::from(stride), stride, 7)
}

fn hot() -> Span {
    crate::arena::Arena::sram(crate::arena::SRAM_BYTES - crate::arena::SCAL_BARRIER_BYTES)
        .unwrap()
        .backing()
}

fn buffers() -> [Span; 3] {
    [data(), span(64 << 20, 1160 << 20), hot()]
}

fn stock(nodes: &[Node], buffers: &[Span], auth: &Authenticated<'_>) -> Result<Dag> {
    Dag::new_with_capabilities(
        nodes,
        buffers,
        commands(),
        &[KernelBinding::from_authenticated(code(), auth)],
        &pool(),
        None,
        Signaling::Fused {
            table: None,
            depth: 5,
            policy: Fusion::WindowedTiled,
        },
    )
}

/// N×K row loops and blocks with a BF16 or FP32 store.
fn wide(m: u32, fp32: bool, offset: u64) -> Operation {
    let (k, n) = (256, 4096);
    let (a, b) = (bf(A_AT, m, k), bf(B_AT, n, k));
    if fp32 {
        Operation::Fp32(
            Fp32Gemm::new(m, k, n, BLayout::Nk, a, b, f32m(C_AT + offset, m, n)).unwrap(),
        )
    } else {
        Operation::Gemm(Gemm::bf16_nk(m, k, n, a, b, bf(C_AT + offset, m, n)).unwrap())
    }
}

/// K×N products with N = 256 and an FP32 store.
fn narrow(m: u32, k: u32, byte: bool, offset: u64) -> Fp32Gemm {
    let c = f32m(C_AT + offset, m, 256);
    if byte {
        Fp32Gemm::fp8_143(
            m,
            k,
            256,
            BLayout::Kn,
            fp8(A_AT, m, k),
            fp8(B_AT, k, 256),
            c,
        )
    } else {
        Fp32Gemm::new(m, k, 256, BLayout::Kn, bf(A_AT, m, k), bf(B_AT, k, 256), c)
    }
    .unwrap()
}

fn tiles(op: &Operation) -> u32 {
    match op {
        Operation::Gemm(g) => g.tile_count(),
        Operation::Fp32(g) => g.tile_count(),
        _ => unreachable!(),
    }
}

// Producer, product and consumer. The consumer waits for the final
// physical signal of the product, which is its only one for a loop.
fn chain(auth: &Authenticated<'_>, op: Operation) -> Vec<Node> {
    vec![
        Node {
            op: add_from(auth, 1, 0, Cache::Prefetch),
            after: vec![],
        },
        Node { op, after: vec![0] },
        Node {
            op: add_from(auth, 1, 2, Cache::Resident),
            after: vec![1],
        },
    ]
}

#[test]
fn taller_blocks_and_row_loops_replay_one_descriptor_per_activation() {
    let auth = kernel(&[0; 32]);
    let mut ops = vec![];
    for m in [1024, 3072, 8192] {
        for fp32 in [false, true] {
            let op = wide(m, fp32, 0);
            let looped = match op {
                Operation::Gemm(g) => Operation::Gemm(g.with_row_loop().unwrap()),
                Operation::Fp32(g) => Operation::Fp32(g.with_row_loop().unwrap()),
                _ => unreachable!(),
            };
            if m > 2048 {
                ops.push((op, m / 512));
            }
            ops.push((looped, 1));
        }
        for (k, byte, keep) in [
            (4096, false, false),
            (4096, true, true),
            (2048, false, true),
        ] {
            let g = narrow(m, k, byte, 0);
            if m > 2048 {
                assert!(g.splits_rows());
                ops.push((Operation::Fp32(g), m / 512));
            }
            ops.push((Operation::Fp32(g.with_split_loop(keep).unwrap()), 1));
        }
    }
    for (op, count) in ops {
        assert_eq!(tiles(&op), count);
        let one = [Node {
            op: op.clone(),
            after: vec![],
        }];
        let d = stock(&one, &buffers(), &auth).unwrap();
        assert_eq!((d.issued_mme_wds, d.stock_mme_wds), (count, count));
        assert_eq!(d.increments(), 1);
        check_registers(&d, &one, &[]);
        let nodes = chain(&auth, op);
        let d = stock(&nodes, &buffers(), &auth).unwrap();
        assert_eq!(d.issued_mme_wds, count);
        assert_eq!(d.increments(), 1);
        check_registers(&d, &nodes, &[]);
    }
}

/// FP8-143 N×K products with a BF16 or FP32 store.
fn byte([m, k, n]: [u32; 3], fp32: bool, c: u64) -> Operation {
    let (a, b) = (fp8(A_AT, m, k), fp8(B_AT, n, k));
    if fp32 {
        Operation::Fp32(Fp32Gemm::fp8_143(m, k, n, BLayout::Nk, a, b, f32m(c, m, n)).unwrap())
    } else {
        Operation::Gemm(Gemm::fp8_143(m, k, n, BLayout::Nk, a, b, bf(c, m, n)).unwrap())
    }
}

fn blocks(op: Operation, rows: u32) -> Operation {
    match op {
        Operation::Gemm(g) => Operation::Gemm(g.with_row_block(rows).unwrap()),
        Operation::Fp32(g) => Operation::Fp32(g.with_row_block(rows).unwrap()),
        _ => unreachable!(),
    }
}

fn looped(op: Operation) -> Operation {
    match op {
        Operation::Gemm(g) => Operation::Gemm(g.with_row_loop().unwrap()),
        Operation::Fp32(g) => Operation::Fp32(g.with_row_loop().unwrap()),
        _ => unreachable!(),
    }
}

#[test]
fn fp8_row_blocks_and_loops_take_one_list_in_stock_windows() {
    let auth = kernel(&[0; 32]);
    for fp32 in [false, true] {
        let mut ops = vec![];
        for (m, k) in [
            (512, 256),
            (800, 128),
            (2048, 512),
            (4096, 512),
            (8192, 256),
        ] {
            let op = byte([m, k, 4096], fp32, C_AT);
            if m <= 2048 {
                ops.push((blocks(op.clone(), 128), m.div_ceil(128)));
            }
            ops.push((blocks(op.clone(), 512), m.div_ceil(512)));
            if m >= 1024 {
                ops.push((looped(op), 1));
            }
        }
        for (op, count) in ops {
            assert_eq!(tiles(&op), count);
            let nodes = chain(&auth, op);
            let d = stock(&nodes, &buffers(), &auth).unwrap();
            assert_eq!((d.issued_mme_wds, d.stock_mme_wds), (count, count));
            assert_eq!(d.increments(), 1);
            check_registers(&d, &nodes, &[]);
        }
        // Loops and products above 2048 rows need the stock windows.
        for op in [
            looped(byte([1024, 256, 4096], fp32, C_AT)),
            byte([2560, 256, 4096], fp32, C_AT),
        ] {
            let nodes = [Node { op, after: vec![] }];
            let policy = Signaling::Fused {
                table: None,
                depth: 8,
                policy: Fusion::TiledMixed,
            };
            let d = Dag::new_with_capabilities(
                &nodes,
                &buffers(),
                commands(),
                &[KernelBinding::from_authenticated(code(), &auth)],
                &pool(),
                None,
                policy,
            );
            assert_eq!(d.err(), Some(PacketError::Sync));
        }
    }
    // Ordinary tiled lists take FP32 blocks of any height and, as with
    // the other packed products, BF16 stores of up to 256 rows.
    for (m, fp32, completions) in [
        (256, false, 1),
        (512, false, 4),
        (256, true, 1),
        (512, true, 1),
    ] {
        let nodes = [Node {
            op: blocks(byte([m, 256, 4096], fp32, C_AT), 128),
            after: vec![],
        }];
        let d = Dag::new_with_capabilities(
            &nodes,
            &buffers(),
            commands(),
            &[KernelBinding::from_authenticated(code(), &auth)],
            &pool(),
            None,
            Signaling::Fused {
                table: None,
                depth: 8,
                policy: Fusion::TiledMixed,
            },
        )
        .unwrap();
        assert_eq!((d.issued_mme_wds, d.increments()), (m / 128, completions));
        if completions == 1 {
            check_registers(&d, &nodes, &[]);
        }
    }
    // The 64-row tiles of a BF16 store keep one completion each.
    let plain = [Node {
        op: byte([2048, 256, 4096], false, C_AT),
        after: vec![],
    }];
    assert!(matches!(
        stock(&plain, &buffers(), &auth),
        Err(PacketError::Tiles {
            tiles: 32,
            completions: 32,
            ..
        })
    ));
}

// Two products of the full height take turns in one score buffer. In parts
// of 2048 rows the first part would rewrite bytes that a reader of the
// whole buffer has seen, which the reuse check refuses.
#[test]
fn a_reused_score_buffer_is_rewritten_by_one_tall_fp8_product() {
    let shape = [4096, 512, 4096];
    let slot = span(256 << 20, 64 << 20);
    // Any later reader of the whole buffer.
    let reader = |c| {
        let view = |at| Fp32Matrix::new(at, 64 << 20, 128);
        let g = DenseF32Batch::new(
            1024,
            [128; 3],
            BLayout::Kn,
            view(C_AT),
            view(C_AT + (64 << 20)),
            view(c),
        );
        Operation::DenseF32(g.unwrap())
    };
    let free = |op| Node { op, after: vec![] };
    let score = || looped(byte(shape, true, C_AT));
    let mut nodes = vec![
        free(score()),
        free(reader(C_AT + (128 << 20))),
        free(score()),
        free(reader(C_AT + (192 << 20))),
    ];
    let all = buffers();
    assert_eq!(
        Dag::with_tiled_reuse(nodes.clone(), &all, &[slot]).err(),
        Some(PacketError::Address)
    );
    nodes[2].after = vec![1];
    let nodes = Dag::with_tiled_reuse(nodes, &all, &[slot]).unwrap();
    let after: Vec<_> = nodes.iter().map(|n| n.after.as_slice()).collect();
    assert_eq!(after, [&[][..], &[0], &[1], &[2]]);
    let half = |first: u64| {
        let (a, b) = (fp8(A_AT + first * 512, 2048, 512), fp8(B_AT, 4096, 512));
        let c = f32m(C_AT + first * 4096 * 4, 2048, 4096);
        Operation::Fp32(Fp32Gemm::fp8_143(2048, 512, 4096, BLayout::Nk, a, b, c).unwrap())
    };
    let mut parts = nodes[..2].to_vec();
    parts.push(Node {
        op: half(0),
        after: vec![1],
    });
    parts.push(Node {
        op: half(2048),
        after: vec![1],
    });
    assert_eq!(
        Dag::with_tiled_reuse(parts, &all, &[slot]).err(),
        Some(PacketError::Address)
    );
}

#[test]
fn independent_row_loops_share_one_window() {
    let auth = kernel(&[0; 32]);
    let first = wide(3072, true, 0);
    let Operation::Fp32(g) = first else {
        unreachable!()
    };
    let nodes = vec![
        Node {
            op: Operation::Fp32(g.with_row_loop().unwrap()),
            after: vec![],
        },
        Node {
            op: Operation::Fp32(
                narrow(6144, 2048, true, 64 << 20)
                    .with_split_loop(true)
                    .unwrap(),
            ),
            after: vec![],
        },
        Node {
            op: Operation::Fp32(narrow(6144, 2048, true, 128 << 20)),
            after: vec![],
        },
    ];
    let nodes = Dag::with_tiled_dependencies(nodes, &buffers()).unwrap();
    assert!(nodes.iter().all(|n| n.after.is_empty()));
    let d = stock(&nodes, &buffers(), &auth).unwrap();
    assert_eq!(d.issued_mme_wds, 1 + 1 + 12);
    check_registers(&d, &nodes, &[]);
    // Loop outputs are single assignments. A second writer of any row
    // of an earlier loop output is refused.
    let mut clash = nodes.clone();
    clash[1].op = Operation::Fp32(narrow(6144, 2048, true, 0).with_split_loop(true).unwrap());
    assert_eq!(
        Dag::with_tiled_dependencies(clash, &buffers()).err(),
        Some(PacketError::Address)
    );
}

#[test]
fn wide_panels_read_a_from_sram_up_to_1024_rows() {
    let auth = kernel(&[0; 32]);
    let hot = hot();
    let k = 4096;
    for (m, n, fp, walks) in [
        (
            512,
            34 * 512,
            true,
            [(512, 34 * 512, true), (256, 32768, false)],
        ),
        (
            1024,
            34 * 512,
            true,
            [(256, 34 * 512, true), (512, 8192, false)],
        ),
        (
            512,
            17 * 512,
            false,
            [(512, 17 * 512, false), (256, 8192, false)],
        ),
        (
            1024,
            17 * 512,
            false,
            [(512, 32768, false), (256, 17 * 512, false)],
        ),
    ] {
        let mut nodes = vec![Node {
            op: add_from(&auth, 1, 0, Cache::Prefetch),
            after: vec![],
        }];
        let mut wds = 0;
        for (i, (h, w, hold)) in walks.into_iter().enumerate() {
            let c = bf(C_AT + ((i as u64 * 64) << 20), m, n);
            let g = if fp {
                Gemm::fp8_143_panel_nk(m, k, n, fp8(hot.address(), m, k), fp8(B_AT, n, k), c)
            } else {
                Gemm::bf16_panel_nk(m, k, n, bf(hot.address(), m, k), bf(B_AT, n, k), c)
            }
            .unwrap()
            .with_panel_walk(h, w, hold)
            .unwrap();
            assert_eq!(g.tile_count(), m / h * n.div_ceil(w));
            wds += g.tile_count();
            nodes.push(Node {
                op: Operation::Gemm(g),
                after: vec![0],
            });
        }
        nodes.push(Node {
            op: add_from(&auth, 1, 2, Cache::Resident),
            after: vec![1, 2],
        });
        let all = buffers();
        assert!(matches!(
            stock(&nodes, &all[..2], &auth),
            Err(PacketError::Address)
        ));
        let d = stock(&nodes, &all, &auth).unwrap();
        assert_eq!((d.stock_mme_wds, d.issued_mme_wds), (wds, wds));
        check_registers(&d, &nodes, &[]);
    }
    // A 768-row panel keeps A in HBM.
    let c = bf(C_AT, 768, 8192);
    assert_eq!(
        Gemm::bf16_panel_nk(
            768,
            k,
            8192,
            bf(hot.address(), 768, k),
            bf(B_AT, 8192, k),
            c
        ),
        Err(g2cf_mme_desc::LayoutError::Matrix(
            g2cf_mme_desc::Error::Address
        ))
    );
}

#[test]
fn extended_walks_require_stock_windows_without_changing_older_products() {
    let auth = kernel(&[0; 32]);
    let panel = |m, a, width| {
        let (k, n) = (4096, 9216);
        Gemm::bf16_panel_nk(m, k, n, bf(a, m, k), bf(B_AT, n, k), bf(C_AT, m, n))
            .unwrap()
            .with_panel_walk(256, width, false)
            .unwrap()
    };
    let Operation::Gemm(g) = wide(1024, false, 0) else {
        unreachable!()
    };
    let plain = g.with_row_block(512).unwrap();
    assert!(!plain.requires_stock_tiling());
    assert!(!panel(256, hot().address(), 8192).requires_stock_tiling());
    assert!(!panel(1024, A_AT, 8192).requires_stock_tiling());
    assert!(
        !narrow(2048, 2048, false, 0)
            .with_split_rows()
            .unwrap()
            .requires_stock_tiling()
    );
    for op in [
        Operation::Gemm(plain.with_row_loop().unwrap()),
        Operation::Fp32(narrow(1024, 2048, false, 0).with_split_loop(true).unwrap()),
        wide(2560, false, 0),
        wide(2560, true, 0),
        Operation::Gemm(panel(256, A_AT, 9216)),
        Operation::Gemm(panel(512, hot().address(), 8192)),
    ] {
        let nodes = [Node { op, after: vec![] }];
        let all = buffers();
        stock(&nodes, &all, &auth).unwrap();
        for policy in [
            Signaling::PerNode,
            Signaling::Chains,
            Signaling::Compact(data()),
            Signaling::Fused {
                table: None,
                depth: 8,
                policy: Fusion::MixedPipeline,
            },
            Signaling::Fused {
                table: None,
                depth: 8,
                policy: Fusion::Trains,
            },
            Signaling::Fused {
                table: None,
                depth: 8,
                policy: Fusion::TiledMixed,
            },
        ] {
            assert!(matches!(
                Dag::new_with_capabilities(&nodes, &all, commands(), &[], &pool(), None, policy),
                Err(PacketError::Sync)
            ));
        }
    }
}

#[test]
fn b_stationary_full_m_walks_compile_and_replay_in_stock_windows() {
    let auth = kernel(&[0; 32]);
    let all = buffers();
    let hot_addr = all[2].address();

    let ops = [
        // Single-tile and multi-tile BF16/FP8 with BF16 or FP32 outputs, Kn and Nk.
        (
            Operation::Gemm(
                Gemm::bf16_b_stationary(
                    1024,
                    512,
                    1536,
                    BLayout::Kn,
                    bf(A_AT, 1024, 512),
                    bf(B_AT, 512, 1536),
                    bf(C_AT, 1024, 1536),
                )
                .unwrap()
                .with_b_stationary_walk(256, 1024)
                .unwrap(),
            ),
            2,
        ),
        (
            Operation::Fp32(
                Fp32Gemm::bf16_b_stationary(
                    2048,
                    1024,
                    2688,
                    BLayout::Nk,
                    bf(A_AT, 2048, 1024),
                    bf(B_AT, 2688, 1024),
                    f32m(C_AT, 2048, 2688),
                )
                .unwrap()
                .with_b_stationary_walk(256, 1536)
                .unwrap(),
            ),
            2,
        ),
        (
            Operation::Gemm(
                Gemm::fp8_143_b_stationary(
                    4096,
                    2048,
                    1024,
                    BLayout::Kn,
                    fp8(A_AT, 4096, 2048),
                    fp8(hot_addr, 2048, 1024),
                    bf(C_AT, 4096, 1024),
                )
                .unwrap()
                .with_b_stationary_walk(512, 1024)
                .unwrap(),
            ),
            1,
        ),
        (
            Operation::Fp32(
                Fp32Gemm::fp8_143_b_stationary(
                    4096,
                    1024,
                    1536,
                    BLayout::Nk,
                    fp8(A_AT, 4096, 1024),
                    fp8(B_AT, 1536, 1024),
                    f32m(C_AT, 4096, 1536),
                )
                .unwrap()
                .with_b_stationary_walk(512, 768)
                .unwrap(),
            ),
            2,
        ),
    ];

    for (op, expected_tiles) in ops {
        assert_eq!(tiles(&op), expected_tiles);
        let nodes = chain(&auth, op.clone());
        let d = stock(&nodes, &all, &auth).unwrap();
        assert_eq!(
            (d.issued_mme_wds, d.stock_mme_wds, d.increments()),
            (expected_tiles, expected_tiles, 1)
        );
        check_registers(&d, &nodes, &[]);

        // Non-stock-window policies must refuse B-stationary walks.
        let one = [Node { op, after: vec![] }];
        for policy in [
            Signaling::PerNode,
            Signaling::Chains,
            Signaling::Compact(data()),
            Signaling::Fused {
                table: None,
                depth: 8,
                policy: Fusion::MixedPipeline,
            },
            Signaling::Fused {
                table: None,
                depth: 8,
                policy: Fusion::Trains,
            },
            Signaling::Fused {
                table: None,
                depth: 8,
                policy: Fusion::TiledMixed,
            },
        ] {
            assert!(matches!(
                Dag::new_with_capabilities(&one, &all, commands(), &[], &pool(), None, policy),
                Err(PacketError::Sync)
            ));
        }
    }

    // Automatic dependency inference rejects conflicting writers of a B-stationary output.
    let g1 = Operation::Fp32(
        Fp32Gemm::bf16_b_stationary(
            1024,
            512,
            1024,
            BLayout::Kn,
            bf(A_AT, 1024, 512),
            bf(B_AT, 512, 1024),
            f32m(C_AT, 1024, 1024),
        )
        .unwrap(),
    );
    let clash = vec![
        Node {
            op: g1.clone(),
            after: vec![],
        },
        Node {
            op: g1,
            after: vec![],
        },
    ];
    assert_eq!(
        Dag::with_tiled_dependencies(clash, &all).err(),
        Some(PacketError::Address)
    );
}
