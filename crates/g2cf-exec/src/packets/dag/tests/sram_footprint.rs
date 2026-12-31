// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use crate::arena::{Arena, SCAL_BARRIER_BYTES, SRAM_BYTES, Span};
use g2cf_mme_desc::{BLayout, Bf16Matrix, DenseF32Batch, Fp32Gemm, Fp32Matrix, Gemm, Input};
use g2cf_proto::mme_indirect::{CAP_ALL, CAP_COMPACT_PITCHES, CAP_COMPACT_SRAM_B};

fn full_sram() -> Span {
    Arena::sram(SRAM_BYTES).unwrap().backing()
}

fn stock_sram() -> Span {
    Arena::sram(SRAM_BYTES - SCAL_BARRIER_BYTES)
        .unwrap()
        .backing()
}

fn tpc_add_op(
    k: &Authenticated<'_>,
    buffers: &[Span],
    src: Span,
    dst: Span,
    cache: Cache,
) -> Operation {
    let mut owned = buffers.to_vec();
    owned.push(code());
    Operation::Tpc(
        k.launch(
            &owned,
            code(),
            &[
                Tensor::dense(src, &[128, 32]).unwrap(),
                Tensor::dense(dst, &[128, 32]).unwrap(),
            ],
            &[0x4000],
            IndexSpace {
                base: [0; 5],
                grid: [1, 32, 1, 1, 1],
                box_size: [1, 2, 1, 1, 1],
                first_tpc: 0,
            },
            cache,
        )
        .unwrap(),
    )
}

#[test]
fn hbm_only_dag_reports_zero_sram_footprint() {
    let nodes = [product(0, 1, 2, vec![])];
    let dag = build(&nodes).unwrap();
    let fp = dag.sram_footprint();
    assert_eq!(fp.capacity_bytes(), SRAM_BYTES);
    assert_eq!(fp.used_bytes(), 0);
    assert_eq!(fp.high_water_bytes(), 0);
    assert_eq!(fp.free_bytes(), SRAM_BYTES);
    assert!(fp.is_empty());

    // Even when a stock-sram backing buffer is present in `buffers`, an HBM-only
    // graph still reports 0 used / 0 high-water against stock-sram capacity.
    let sram = stock_sram();
    let dag_stock = Dag::new(&nodes, &[data(), sram], commands(), &[], &pool()).unwrap();
    let fp_stock = dag_stock.sram_footprint();
    assert_eq!(fp_stock.capacity_bytes(), SRAM_BYTES - SCAL_BARRIER_BYTES);
    assert_eq!(fp_stock.used_bytes(), 0);
    assert_eq!(fp_stock.high_water_bytes(), 0);
    assert_eq!(fp_stock.free_bytes(), SRAM_BYTES - SCAL_BARRIER_BYTES);
    assert!(fp_stock.is_empty());
}

#[test]
fn single_and_multi_op_sram_footprints_across_mme_tpc_and_edma() {
    let sram = full_sram();
    let hbm = data();
    let k = kernel(&[0; 32]);
    let kernels = [(code(), &k)];
    let buffers = [hbm, sram];

    // Place operands in SRAM with an explicit gap so used_bytes < high_water_bytes:
    // - eDMA writes [0, 8192)
    // - MME Gemm reads A=[0, 8192), B in HBM, writes C=[16384, 24576)
    // - TPC reads [16384, 24576), writes [24576, 32768) (adjacent to C -> merges!)
    // - Second TPC (in a TPC train) reads [24576, 32768), writes [65536, 73728)
    let s0 = sram.subspan(0, 8192).unwrap();
    let s1 = sram.subspan(16384, 8192).unwrap();
    let s2 = sram.subspan(24576, 8192).unwrap();
    let s3 = sram.subspan(65536, 8192).unwrap();
    let h_in = hbm.subspan(0, 8192).unwrap();
    let h_w = hbm.subspan(8192, 8192).unwrap();

    let gemm = Gemm::bf16(
        64,
        64,
        64,
        Bf16Matrix::new(s0.address(), 8192, 64),
        Bf16Matrix::new(h_w.address(), 8192, 64),
        Bf16Matrix::new(s1.address(), 8192, 64),
    )
    .unwrap();
    let nodes = [
        Node {
            op: Operation::Edma(EdmaTransfer::linear(h_in, s0, 8192, Element::Bf16).unwrap()),
            after: vec![],
        },
        Node {
            op: Operation::Gemm(gemm),
            after: vec![0],
        },
        Node {
            op: tpc_add_op(&k, &buffers, s1, s2, Cache::Prefetch),
            after: vec![1],
        },
        Node {
            op: tpc_add_op(&k, &buffers, s2, s3, Cache::Resident),
            after: vec![2],
        },
    ];
    let dag = Dag::new(&nodes, &buffers, commands(), &kernels, &pool()).unwrap();
    let fp = dag.sram_footprint();
    // Merged union: [0, 8192) + [16384, 32768) + [65536, 73728) = 8192 + 16384 + 8192 = 32768 B.
    // High water: 73728 B. Note: the 48 MiB backing `sram` pool padding is NOT counted!
    assert_eq!(fp.capacity_bytes(), SRAM_BYTES);
    assert_eq!(fp.used_bytes(), 32768);
    assert_eq!(fp.high_water_bytes(), 73728);
    assert_eq!(fp.free_bytes(), SRAM_BYTES - 32768);
    assert!(!fp.is_empty());
    assert!(fp.used_bytes() < fp.high_water_bytes());
    assert!(fp.high_water_bytes() <= fp.capacity_bytes());

    // Multi-op TPC train (without eDMA) via fused trains also matches exact footprint.
    let tpc_nodes = [
        Node {
            op: tpc_add_op(&k, &buffers, s1, s2, Cache::Prefetch),
            after: vec![],
        },
        Node {
            op: tpc_add_op(&k, &buffers, s2, s3, Cache::Resident),
            after: vec![0],
        },
    ];
    let tpc_dag = Dag::new_fused(&tpc_nodes, &buffers, commands(), &kernels, &pool()).unwrap();
    let tpc_fp = tpc_dag.sram_footprint();
    // [16384, 32768) + [65536, 73728) = 24576 B, high water 73728 B.
    assert_eq!(tpc_fp.used_bytes(), 24576);
    assert_eq!(tpc_fp.high_water_bytes(), 73728);
}

#[test]
fn dense_f32_and_fp32_gemm_in_sram_report_exact_footprint() {
    let sram = stock_sram();
    let hbm = data();
    let buffers = [hbm, sram];

    // DenseF32Batch in SRAM: 8 batches of 128x64x64 FP32.
    let a_bytes = 8 * 128 * 64 * 4u64;
    let b_bytes = 8 * 64 * 64 * 4u64;
    let c_bytes = 8 * 128 * 64 * 4u64;
    let s_a = sram.subspan(0, a_bytes).unwrap();
    let s_b = sram.subspan(a_bytes, b_bytes).unwrap();
    let s_c = sram.subspan(a_bytes + b_bytes + 4096, c_bytes).unwrap();
    let batch = DenseF32Batch::new(
        8,
        [128, 64, 64],
        BLayout::Kn,
        Fp32Matrix::new(s_a.address(), a_bytes, 64),
        Fp32Matrix::new(s_b.address(), b_bytes, 64),
        Fp32Matrix::new(s_c.address(), c_bytes, 64),
    )
    .unwrap();
    let nodes = [Node {
        op: Operation::DenseF32(batch),
        after: vec![],
    }];
    let dag = Dag::new_with_capabilities(
        &nodes,
        &buffers,
        commands(),
        &[],
        &pool(),
        None,
        Signaling::tiled_windows(16),
    )
    .unwrap();
    let fp = dag.sram_footprint();
    assert_eq!(fp.capacity_bytes(), SRAM_BYTES - SCAL_BARRIER_BYTES);
    assert_eq!(fp.used_bytes(), a_bytes + b_bytes + c_bytes);
    assert_eq!(fp.high_water_bytes(), a_bytes + b_bytes + 4096 + c_bytes);
    assert_eq!(
        fp.free_bytes(),
        (SRAM_BYTES - SCAL_BARRIER_BYTES) - (a_bytes + b_bytes + c_bytes)
    );

    // Fp32Gemm with A in SRAM and B/C in HBM.
    let fp32 = Fp32Gemm::new(
        64,
        64,
        64,
        BLayout::Kn,
        Bf16Matrix::new(sram.address() + 4096, 8192, 64),
        Bf16Matrix::new(hbm.address(), 8192, 64),
        Fp32Matrix::new(hbm.address() + 16384, 16384, 64),
    )
    .unwrap();
    let dag_fp32 = Dag::new(
        &[Node {
            op: Operation::Fp32(fp32),
            after: vec![],
        }],
        &buffers,
        commands(),
        &[],
        &pool(),
    )
    .unwrap();
    assert_eq!(dag_fp32.sram_footprint().used_bytes(), 8192);
    assert_eq!(dag_fp32.sram_footprint().high_water_bytes(), 4096 + 8192);
}

#[test]
fn compact_train_sram_b_uses_b_accessed_not_unaccessed_pool_padding() {
    let mut hbm = Arena::hbm(0x1001_6000_8000_0000, 64 << 20).unwrap();
    let table = hbm.persistent(512 << 10, 4096).unwrap();
    let routes = hbm.persistent(4096, 4096).unwrap();
    let a = hbm.persistent(16384, 128).unwrap();
    let c = hbm.persistent(16384, 128).unwrap();
    let sram = full_sram();

    // Allocate a 1 MiB SRAM B container, but only 2 experts of 64x64 BF16 (8192 B each)
    // separated by stride 16384 B -> b_accessed = 16384 + 8192 = 24576 B!
    let b_container = sram.subspan(8192, 1 << 20).unwrap();
    let train = CompactTrain::with_layout(
        64,
        64,
        2,
        2,
        &[(2, Input::Bf16)],
        a.subspan(0, 512).unwrap(),
        b_container,
        2,
        16384,
        c.subspan(0, 512).unwrap(),
        routes.subspan(0, 8).unwrap(),
        BLayout::Kn,
        [64, 64, 64],
    )
    .unwrap();
    assert_eq!(train.b_accessed().bytes(), 24576);

    let nodes = [Node {
        op: Operation::CompactMme(train),
        after: vec![],
    }];
    let owner = CompactOwner {
        table,
        depth: 128,
        caps: CAP_ALL | CAP_COMPACT_SRAM_B | CAP_COMPACT_PITCHES,
    };
    let dag = Dag::new_tiled_mixed_routed(
        &nodes,
        &[routes, a, c, sram],
        commands(),
        &[],
        &pool(),
        owner,
    )
    .unwrap();
    let fp = dag.sram_footprint();
    assert_eq!(fp.capacity_bytes(), SRAM_BYTES);
    assert_eq!(fp.used_bytes(), 24576);
    assert_eq!(fp.high_water_bytes(), 8192 + 24576);
    assert_eq!(fp.free_bytes(), SRAM_BYTES - 24576);
}

#[test]
fn reused_and_overlapping_sram_spans_are_merged_without_double_counting() {
    let sram = full_sram();
    let hbm = data();
    let buffers = [hbm, sram];

    // Two double-buffered SRAM scratch banks:
    // bank0 = [0, 8192), bank1 = [16384, 24576) (with an 8192 B gap between them).
    // Reuse bank0 twice and read bank1 from two independent GEMMs (aliased reads +
    // ordered scratch rewrite): raw accesses sum to 5 * 8192 = 40960 B, but merged
    // union is only 2 * 8192 = 16384 B, and high-water is 24576 B.
    let bank0 = sram.subspan(0, 8192).unwrap();
    let bank1 = sram.subspan(16384, 8192).unwrap();
    let h_a0 = hbm.subspan(0, 8192).unwrap();
    let h_a1 = hbm.subspan(8192, 8192).unwrap();
    let h_c0 = hbm.subspan(16384, 8192).unwrap();
    let h_c1 = hbm.subspan(24576, 8192).unwrap();

    let g0 = Gemm::bf16(
        64,
        64,
        64,
        Bf16Matrix::new(h_a0.address(), 8192, 64),
        Bf16Matrix::new(bank1.address(), 8192, 64),
        Bf16Matrix::new(bank0.address(), 8192, 64),
    )
    .unwrap();
    let g1 = Gemm::bf16(
        64,
        64,
        64,
        Bf16Matrix::new(bank0.address(), 8192, 64),
        Bf16Matrix::new(bank1.address(), 8192, 64),
        Bf16Matrix::new(h_c0.address(), 8192, 64),
    )
    .unwrap();
    // Rewrite bank0 (declared in `reuse`) after g1 finishes reading it.
    let g2 = Gemm::bf16(
        64,
        64,
        64,
        Bf16Matrix::new(h_a1.address(), 8192, 64),
        Bf16Matrix::new(bank1.address(), 8192, 64),
        Bf16Matrix::new(bank0.address(), 8192, 64),
    )
    .unwrap();
    let g3 = Gemm::bf16(
        64,
        64,
        64,
        Bf16Matrix::new(bank0.address(), 8192, 64),
        Bf16Matrix::new(bank1.address(), 8192, 64),
        Bf16Matrix::new(h_c1.address(), 8192, 64),
    )
    .unwrap();

    let nodes = [
        Node {
            op: Operation::Gemm(g0),
            after: vec![],
        },
        Node {
            op: Operation::Gemm(g1),
            after: vec![0],
        },
        Node {
            op: Operation::Gemm(g2),
            after: vec![1],
        },
        Node {
            op: Operation::Gemm(g3),
            after: vec![2],
        },
    ];
    let dag = Dag::new_reusing(&nodes, &buffers, &[bank0], commands(), &[], &pool()).unwrap();
    let fp = dag.sram_footprint();
    assert_eq!(fp.used_bytes(), 16384);
    assert_eq!(fp.high_water_bytes(), 24576);
    assert!(fp.used_bytes() < 5 * 8192);
    assert!(fp.used_bytes() < fp.high_water_bytes());
}

#[test]
fn dynamic_base_dag_counts_static_sram_and_zero_for_hbm_only_dynamic_slots() {
    let sram = full_sram();
    let hbm = data();
    let slots = [
        DynamicBaseSlot::hbm_128(8192).unwrap(),
        DynamicBaseSlot::hbm_128(8192).unwrap(),
    ];
    let layout = DynamicBaseLayout::new(&slots, &[hbm, commands()]).unwrap();
    let dyn_a = layout.subspan(0, 0, 8192).unwrap();
    let dyn_c = layout.subspan(1, 0, 8192).unwrap();
    let static_hbm_b = hbm.subspan(0, 8192).unwrap();
    let static_sram_b = sram.subspan(4096, 8192).unwrap();

    // HBM-only dynamic DAG -> 0 SRAM.
    let hbm_gemm = Gemm::bf16(
        64,
        64,
        64,
        Bf16Matrix::new(dyn_a.address(), 8192, 64),
        Bf16Matrix::new(static_hbm_b.address(), 8192, 64),
        Bf16Matrix::new(dyn_c.address(), 8192, 64),
    )
    .unwrap();
    let dyn_hbm_dag = Dag::new_dynamic(
        &[Node {
            op: Operation::Gemm(hbm_gemm),
            after: vec![],
        }],
        &[hbm],
        &layout,
        commands(),
        &[],
        &pool(),
    )
    .unwrap();
    assert!(dyn_hbm_dag.sram_footprint().is_empty());
    assert_eq!(dyn_hbm_dag.sram_footprint().capacity_bytes(), SRAM_BYTES);
    assert_eq!(dyn_hbm_dag.sram_footprint().used_bytes(), 0);
    assert_eq!(dyn_hbm_dag.sram_footprint().high_water_bytes(), 0);

    // Dynamic HBM slots + static SRAM operand B -> exact static SRAM footprint.
    let sram_gemm = Gemm::bf16(
        64,
        64,
        64,
        Bf16Matrix::new(dyn_a.address(), 8192, 64),
        Bf16Matrix::new(static_sram_b.address(), 8192, 64),
        Bf16Matrix::new(dyn_c.address(), 8192, 64),
    )
    .unwrap();
    let dyn_sram_dag = Dag::new_dynamic(
        &[Node {
            op: Operation::Gemm(sram_gemm),
            after: vec![],
        }],
        &[hbm, sram],
        &layout,
        commands(),
        &[],
        &pool(),
    )
    .unwrap();
    let fp = dyn_sram_dag.sram_footprint();
    assert_eq!(fp.capacity_bytes(), SRAM_BYTES);
    assert_eq!(fp.used_bytes(), 8192);
    assert_eq!(fp.high_water_bytes(), 4096 + 8192);
    assert_eq!(fp.free_bytes(), SRAM_BYTES - 8192);
}

#[test]
fn sram_footprint_peak_semantics_and_capacity_mismatch_refusal() {
    let full = full_sram();
    let stock = stock_sram();

    // High used_bytes (contiguous [0, 32768)) vs high high_water_bytes (disjoint [65536, 73728)).
    let fp_dense = SramFootprint::from_spans(SRAM_BYTES, [full.subspan(0, 32768).unwrap()]).unwrap();
    let fp_high =
        SramFootprint::from_spans(SRAM_BYTES, [full.subspan(65536, 8192).unwrap()]).unwrap();
    let combined = fp_dense.peak(fp_high).unwrap();
    assert_eq!(combined.capacity_bytes(), SRAM_BYTES);
    assert_eq!(combined.used_bytes(), 32768);
    assert_eq!(combined.high_water_bytes(), 73728);
    assert_eq!(combined.free_bytes(), SRAM_BYTES - 32768);
    assert_eq!(fp_high.peak(fp_dense).unwrap(), combined);

    // Default (capacity == 0) acts as identity in both orders.
    let zero = SramFootprint::default();
    assert_eq!(zero.capacity_bytes(), 0);
    assert!(zero.is_empty());
    assert_eq!(zero.peak(fp_dense).unwrap(), fp_dense);
    assert_eq!(fp_dense.peak(zero).unwrap(), fp_dense);
    assert_eq!(zero.peak(zero).unwrap(), zero);

    // Mismatched non-zero capacities (full-sram vs stock-sram) fail closed.
    let fp_stock = SramFootprint::from_spans(
        SRAM_BYTES - SCAL_BARRIER_BYTES,
        [stock.subspan(0, 8192).unwrap()],
    )
    .unwrap();
    assert_eq!(fp_dense.peak(fp_stock), Err(PacketError::Address));
    assert_eq!(fp_stock.peak(fp_dense), Err(PacketError::Address));

    // Access extending into the reserved 2 KiB SCAL barrier fails closed under stock-sram,
    // while succeeding under full-sram.
    let barrier_touch = full
        .subspan(SRAM_BYTES - SCAL_BARRIER_BYTES, SCAL_BARRIER_BYTES)
        .unwrap();
    assert_eq!(
        SramFootprint::from_spans(SRAM_BYTES - SCAL_BARRIER_BYTES, [barrier_touch]),
        Err(PacketError::Address)
    );
    let full_top = SramFootprint::from_spans(SRAM_BYTES, [barrier_touch]).unwrap();
    assert_eq!(full_top.used_bytes(), SCAL_BARRIER_BYTES);
    assert_eq!(full_top.high_water_bytes(), SRAM_BYTES);
}
