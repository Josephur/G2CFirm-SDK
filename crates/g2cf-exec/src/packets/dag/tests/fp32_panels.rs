// SPDX-License-Identifier: MIT OR Apache-2.0
//! N×K panels with a direct FP32 store: list lowering, who may read or
//! update their output, and the paths that must refuse them.
use super::mixed_pipeline::check_registers;
use super::*;
use g2cf_mme_desc::{BLayout, DenseF32Batch, Fp8Matrix, Fp32Gemm};

const A_AT: u64 = BASE + (64 << 20);
const B_AT: u64 = BASE + (128 << 20);
const C_AT: u64 = BASE + (512 << 20);
/// Eight 128×128 FP32 matrices, or 256 rows of 512 elements.
const STACK: u64 = 8 * 128 * 128 * 4;

fn hot() -> Span {
    crate::arena::Arena::sram(crate::arena::SRAM_BYTES - crate::arena::SCAL_BARRIER_BYTES)
        .unwrap()
        .backing()
}

fn buffers() -> [Span; 3] {
    [data(), span(64 << 20, 1160 << 20), hot()]
}

fn panel([m, k, n]: [u32; 3], fp8: bool, a: u64, walk: (u32, u32, bool)) -> Fp32Gemm {
    let size = |rows: u32, step: u32, bytes: u64| u64::from(rows) * u64::from(step) * bytes;
    let c = Fp32Matrix::new(C_AT, size(m, n, 4), n);
    if fp8 {
        let a = Fp8Matrix::new(a, size(m, k, 1), k, 7);
        let b = Fp8Matrix::new(B_AT, size(n, k, 1), k, 7);
        Fp32Gemm::fp8_143_panel_nk(m, k, n, a, b, c)
    } else {
        let a = Bf16Matrix::new(a, size(m, k, 2), k);
        let b = Bf16Matrix::new(B_AT, size(n, k, 2), k);
        Fp32Gemm::bf16_panel_nk(m, k, n, a, b, c)
    }
    .unwrap()
    .with_panel_walk(walk.0, walk.1, walk.2)
    .unwrap()
}

fn node(op: Operation, after: Vec<usize>) -> Node {
    Node { op, after }
}

fn lower(nodes: &[Node], buffers: &[Span], signaling: Signaling) -> Result<Dag> {
    Dag::new_with_capabilities(nodes, buffers, commands(), &[], &pool(), None, signaling)
}

fn fused(policy: Fusion, depth: u32) -> Signaling {
    Signaling::Fused {
        table: None,
        depth,
        policy,
    }
}

fn windows(nodes: &[Node], buffers: &[Span]) -> Result<Dag> {
    lower(nodes, buffers, fused(Fusion::WindowedTiled, 5))
}

fn stack(from: u64, by: u64, to: u64) -> DenseF32Batch {
    let view = |at| Fp32Matrix::new(at, STACK, 128);
    DenseF32Batch::new(8, [128; 3], BLayout::Kn, view(from), view(by), view(to)).unwrap()
}

// check_registers replays each packed list against the plan's own
// descriptors, so another walk or a missing tile would differ.
#[test]
fn stock_lists_issue_every_panel_tile() {
    for (shape, fp8, sram, walk) in [
        ([256, 4096, 4608], false, false, (256, 512, false)),
        ([768, 4096, 4608], false, false, (256, 8192, false)),
        ([1024, 2048, 17408], false, false, (512, 17408, false)),
        ([1024, 2048, 17408], false, true, (512, 17408, false)),
        ([512, 4096, 17408], true, true, (256, 17408, true)),
        ([512, 4096, 17408], true, false, (512, 8192, true)),
    ] {
        let a = if sram { hot().address() } else { A_AT };
        let g = panel(shape, fp8, a, walk);
        let tiles = shape[0] / walk.0 * shape[2].div_ceil(walk.1);
        assert_eq!(g.tile_count(), tiles);
        let nodes = [node(Operation::Fp32(g), vec![])];
        let all = buffers();
        let d = windows(&nodes, &all).unwrap();
        assert_eq!((d.stock_mme_wds, d.issued_mme_wds), (tiles, tiles));
        assert_eq!(d.increments(), 1);
        check_registers(&d, &nodes, &[]);
        if sram {
            assert_eq!(windows(&nodes, &all[..2]).err(), Some(PacketError::Address));
        }
    }
}

#[test]
fn wide_and_tall_sram_panels_need_stock_windows() {
    let all = buffers();
    for (g, only_windows) in [
        (
            panel([256, 4096, 9216], false, A_AT, (256, 9216, false)),
            true,
        ),
        (
            panel([256, 4096, 9216], false, A_AT, (256, 8192, false)),
            false,
        ),
        (
            panel(
                [512, 4096, 8192],
                false,
                hot().address(),
                (256, 8192, false),
            ),
            true,
        ),
        (
            panel(
                [256, 4096, 8192],
                false,
                hot().address(),
                (256, 8192, false),
            ),
            false,
        ),
    ] {
        assert_eq!(g.requires_stock_tiling(), only_windows);
        let nodes = [node(Operation::Fp32(g), vec![])];
        windows(&nodes, &all).unwrap();
        for signaling in [
            Signaling::PerNode,
            fused(Fusion::MixedPipeline, 8),
            fused(Fusion::Trains, 8),
            fused(Fusion::TiledMixed, 8),
        ] {
            let result = lower(&nodes, &all, signaling);
            if only_windows {
                assert_eq!(result.err(), Some(PacketError::Sync));
            } else {
                assert_eq!(result.unwrap().issued_mme_wds, g.tile_count());
            }
        }
    }
}

// The panel writes all of C as FP32, so it can seed an update, and both the
// update and any reader wait for its last tile.
#[test]
fn a_panel_seeds_output_updates() {
    let (x, y, z) = (BASE + (300 << 20), BASE + (301 << 20), BASE + (302 << 20));
    let g = panel([256, 4096, 1024], false, A_AT, (256, 512, false));
    assert_eq!((g.tile_count(), g.matrix_spans()[2].1), (2, 2 * STACK));
    let ops = [
        Operation::Fp32(g),
        Operation::DenseF32(stack(x, y, C_AT).add_to_output().unwrap()),
        Operation::DenseF32(stack(x, y, C_AT + STACK).add_to_output().unwrap()),
        Operation::DenseF32(stack(C_AT + STACK, y, z)),
    ];
    let nodes = ops.map(|op| node(op, vec![])).to_vec();
    let nodes = Dag::with_tiled_dependencies(nodes, &buffers()).unwrap();
    let after: Vec<_> = nodes.iter().map(|n| n.after.clone()).collect();
    assert_eq!(after, [vec![], vec![0], vec![0], vec![2]]);
    let d = windows(&nodes, &buffers()).unwrap();
    assert!(d.updates_outputs());
    assert_eq!(d.issued_mme_wds, 2 + 3);
    check_registers(&d, &nodes, &[]);
    let mut racing = nodes.clone();
    racing[1].after.clear();
    assert_eq!(
        windows(&racing, &buffers()).err(),
        Some(PacketError::Address)
    );
    // The last byte of C counts: a buffer one line short is refused.
    let short = [data(), span(64 << 20, (448 << 20) + 2 * STACK - 128)];
    assert_eq!(
        windows(&nodes[..1], &short).err(),
        Some(PacketError::Address)
    );
}

// A routed train rebuilds its tiles as ordinary row blocks.
#[test]
fn routed_trains_refuse_panels() {
    for (shape, walk) in [
        ([256, 1024, 512], (256, 512, false)),
        ([512, 1024, 1024], (512, 1024, false)),
    ] {
        let g = panel(shape, false, A_AT, walk);
        let routes = span(48 << 20, u64::from(g.tile_count()) * 4);
        assert_eq!(
            CompactTrain::from_fp32(g, routes).err(),
            Some(PacketError::Job)
        );
    }
}
