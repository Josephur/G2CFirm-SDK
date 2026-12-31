// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use crate::arena::{SCAL_BARRIER_BYTES, SRAM_BYTES};
use crate::packets::dag::{DynamicBaseLayout, DynamicBaseSlot, EdmaTransfer};

#[test]
fn session_sram_allocated_and_prepared_sram_peak_lifecycle() {
    for sram_bytes in [SRAM_BYTES, SRAM_BYTES - SCAL_BARRIER_BYTES] {
        let mut state = make_state_sram(4 << 20, MIN_SHARED_BYTES, sram_bytes);

        // Fresh session: zero arena bump allocations, empty peak with session capacity.
        assert_eq!(state.sram_capacity(), sram_bytes);
        assert_eq!(state.sram_remaining(), sram_bytes);
        assert_eq!(state.sram_allocated(), 0);
        let initial_peak = state.prepared_sram_peak();
        assert_eq!(initial_peak.capacity_bytes(), sram_bytes);
        assert_eq!(initial_peak.used_bytes(), 0);
        assert_eq!(initial_peak.high_water_bytes(), 0);
        assert_eq!(initial_peak.free_bytes(), sram_bytes);
        assert!(initial_peak.is_empty());

        // Allocate a pooled 1 MiB SRAM span + HBM buffers.
        // Arena bump allocation updates sram_allocated/sram_remaining immediately,
        // while prepared_sram_peak remains empty until a DAG is prepared.
        let sram_pool = state.alloc_data(Memory::Sram, 1 << 20, CACHE_LINE).unwrap();
        let hbm_a = state.alloc_data(Memory::Hbm, 65536, CACHE_LINE).unwrap();
        let hbm_b = state.alloc_data(Memory::Hbm, 65536, CACHE_LINE).unwrap();
        assert_eq!(state.sram_allocated(), 1 << 20);
        assert_eq!(state.sram_remaining(), sram_bytes - (1 << 20));
        assert!(state.prepared_sram_peak().is_empty());

        // Program 1: HBM-only eDMA -> 0 SRAM used, capacity matches session.
        let p_hbm = prepare_offline(
            &mut state,
            &[Node {
                op: Operation::Edma(
                    EdmaTransfer::linear(hbm_a.span(), hbm_b.span(), 8192, Element::U8).unwrap(),
                ),
                after: vec![],
            }],
        )
        .unwrap();
        assert_eq!(p_hbm.sram_footprint().capacity_bytes(), sram_bytes);
        assert!(p_hbm.sram_footprint().is_empty());
        assert!(state.prepared_sram_peak().is_empty());

        // Program 2: accesses 32 KiB at SRAM offset 0..32768 (far below the 1 MiB pooled alloc).
        let s_low = sram_pool.subspan(0, 32768).unwrap();
        let p_dense = prepare_offline(
            &mut state,
            &[Node {
                op: Operation::Edma(
                    EdmaTransfer::linear(
                        hbm_a.subspan(0, 32768).unwrap(),
                        s_low,
                        32768,
                        Element::U8,
                    )
                    .unwrap(),
                ),
                after: vec![],
            }],
        )
        .unwrap();
        assert_eq!(p_dense.sram_footprint().capacity_bytes(), sram_bytes);
        assert_eq!(p_dense.sram_footprint().used_bytes(), 32768);
        assert_eq!(p_dense.sram_footprint().high_water_bytes(), 32768);
        assert_eq!(p_dense.sram_footprint().free_bytes(), sram_bytes - 32768);
        assert_eq!(state.prepared_sram_peak(), p_dense.sram_footprint());

        // Program 3: accesses only 8 KiB at high offset 256 KiB..264 KiB.
        // Session peak combines max(used=32 KiB) and max(high_water=264 KiB).
        let s_high = sram_pool.subspan(256 << 10, 8192).unwrap();
        let p_high = prepare_offline(
            &mut state,
            &[Node {
                op: Operation::Edma(
                    EdmaTransfer::linear(
                        hbm_a.subspan(0, 8192).unwrap(),
                        s_high,
                        8192,
                        Element::U8,
                    )
                    .unwrap(),
                ),
                after: vec![],
            }],
        )
        .unwrap();
        assert_eq!(p_high.sram_footprint().used_bytes(), 8192);
        assert_eq!(p_high.sram_footprint().high_water_bytes(), (256 << 10) + 8192);
        let peak = state.prepared_sram_peak();
        assert_eq!(peak.capacity_bytes(), sram_bytes);
        assert_eq!(peak.used_bytes(), 32768);
        assert_eq!(peak.high_water_bytes(), (256 << 10) + 8192);

        // Releasing p_dense drops session peak used_bytes to p_high's 8 KiB
        // while keeping p_high's high_water_bytes.
        state.release_prepared(p_dense).unwrap();
        assert_eq!(state.prepared_sram_peak(), p_high.sram_footprint());

        // Releasing p_high leaves only HBM-only p_hbm -> peak returns to 0.
        state.release_prepared(p_high).unwrap();
        assert!(state.prepared_sram_peak().is_empty());
        assert_eq!(state.prepared_sram_peak().capacity_bytes(), sram_bytes);

        // Prepare another SRAM program and bulk-reclaim via reset_programs():
        // prepared_sram_peak resets to empty while sram_allocated stays 1 MiB.
        let _p_again = prepare_offline(
            &mut state,
            &[Node {
                op: Operation::Edma(
                    EdmaTransfer::linear(
                        hbm_a.subspan(0, 16384).unwrap(),
                        sram_pool.subspan(4096, 16384).unwrap(),
                        16384,
                        Element::U8,
                    )
                    .unwrap(),
                ),
                after: vec![],
            }],
        )
        .unwrap();
        assert_eq!(state.prepared_sram_peak().used_bytes(), 16384);
        assert_eq!(state.prepared_sram_peak().high_water_bytes(), 4096 + 16384);

        state.reset_programs().unwrap();
        let after_reset = state.prepared_sram_peak();
        assert_eq!(after_reset.capacity_bytes(), sram_bytes);
        assert_eq!(after_reset.used_bytes(), 0);
        assert_eq!(after_reset.high_water_bytes(), 0);
        assert!(after_reset.is_empty());
        assert_eq!(state.sram_allocated(), 1 << 20);
    }
}

#[test]
fn dynamic_prepared_dag_reports_static_sram_and_updates_session_peak() {
    let sram_bytes = SRAM_BYTES - SCAL_BARRIER_BYTES;
    let mut state = make_state_sram(4 << 20, MIN_SHARED_BYTES, sram_bytes);
    let sram_weights = state.alloc_data(Memory::Sram, 16384, CACHE_LINE).unwrap();
    let hbm_weights = state.alloc_data(Memory::Hbm, 8192, CACHE_LINE).unwrap();

    let mut reserved = state.hbm.segment_spans();
    reserved.push(state.h6_reserved);
    reserved.push(state.h6_readback);
    reserved.push(state.shared.backing);
    let slots = [
        DynamicBaseSlot::hbm_128(8192).unwrap(),
        DynamicBaseSlot::hbm_128(8192).unwrap(),
    ];
    let layout = DynamicBaseLayout::new(&slots, &reserved).unwrap();
    let binder = DynamicDagBinder {
        state: &state,
        layout: &layout,
    };
    let dyn_a = binder.dynamic_subspan(0, 0, 8192).unwrap();
    let dyn_c = binder.dynamic_subspan(1, 0, 8192).unwrap();

    // Dynamic HBM-only prepared DAG reports 0 SRAM against stock-sram capacity.
    let nodes_hbm = vec![Node {
        op: Operation::Gemm(
            Gemm::bf16(
                64,
                64,
                64,
                Bf16Matrix::new(dyn_a.address(), 8192, 64),
                Bf16Matrix::new(hbm_weights.address(), 8192, 64),
                Bf16Matrix::new(dyn_c.address(), 8192, 64),
            )
            .unwrap(),
        ),
        after: vec![],
    }];
    let (first, pages, graph, shared) = state
        .plan_dag_with_options(
            &GraphNodes::plain(&nodes_hbm),
            &sync_pool(),
            Signaling::PerNode,
            false,
            EarlyEnd::Never,
            Some(&layout),
        )
        .unwrap();
    let prog_hbm = state
        .commit_prepared_with_table(first, pages, graph, shared)
        .unwrap();
    assert!(prog_hbm.has_dynamic_bases());
    assert_eq!(prog_hbm.sram_footprint().capacity_bytes(), sram_bytes);
    assert!(prog_hbm.sram_footprint().is_empty());
    assert!(state.prepared_sram_peak().is_empty());

    // Dynamic HBM slots + static SRAM operand B (at offset 8192..16384 inside sram_weights).
    let b_sram = sram_weights.subspan(8192, 8192).unwrap();
    let nodes_sram = vec![Node {
        op: Operation::Gemm(
            Gemm::bf16(
                64,
                64,
                64,
                Bf16Matrix::new(dyn_a.address(), 8192, 64),
                Bf16Matrix::new(b_sram.address(), 8192, 64),
                Bf16Matrix::new(dyn_c.address(), 8192, 64),
            )
            .unwrap(),
        ),
        after: vec![],
    }];
    let (first, pages, graph, shared) = state
        .plan_dag_with_options(
            &GraphNodes::plain(&nodes_sram),
            &sync_pool(),
            Signaling::PerNode,
            false,
            EarlyEnd::Never,
            Some(&layout),
        )
        .unwrap();
    let prog_sram = state
        .commit_prepared_with_table(first, pages, graph, shared)
        .unwrap();
    assert_eq!(prog_sram.sram_footprint().capacity_bytes(), sram_bytes);
    assert_eq!(prog_sram.sram_footprint().used_bytes(), 8192);
    assert_eq!(prog_sram.sram_footprint().high_water_bytes(), 16384);
    assert_eq!(state.prepared_sram_peak(), prog_sram.sram_footprint());

    state.release_prepared(prog_sram).unwrap();
    assert!(state.prepared_sram_peak().is_empty());
    state.release_prepared(prog_hbm).unwrap();
}
