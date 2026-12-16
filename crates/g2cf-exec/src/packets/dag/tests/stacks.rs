// SPDX-License-Identifier: MIT OR Apache-2.0
//! Taller row blocks, hardware row loops and wide panels with A in SRAM.
//! Every MME command is replayed against its descriptor on both engines.
use super::mixed_pipeline::check_registers;
use super::*;
use g2cf_mme_desc::{BLayout, Fp8Matrix, Fp32Gemm};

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
