// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use crate::packets::dag::{DynamicBaseLayout, DynamicBaseSlot, EdmaTransfer};
use crate::tpc::{Cache, IndexSpace, Tensor};

fn make_dynamic_program(
    state: &mut ResidentState,
    slots: &[DynamicBaseSlot],
    weights: ResidentBuffer,
    k_staged: Option<(StagedKernel, &Authenticated<'_>)>,
) -> Result<PreparedDag> {
    let mut reserved = state.hbm.segment_spans();
    reserved.push(state.h6_reserved);
    reserved.push(state.h6_readback);
    reserved.push(state.shared.backing);
    if let Some(c) = &state.compact {
        reserved.push(c.table_pool);
        reserved.push(c.route_backing);
        reserved.push(c.reset_nop_page);
    }
    let layout = DynamicBaseLayout::new(slots, &reserved)?;
    let binder = DynamicDagBinder {
        state,
        layout: &layout,
    };
    let a = binder.dynamic_subspan(0, 0, 8192)?;
    let c = binder.dynamic_subspan(1, 0, 8192)?;
    let d = binder.dynamic_subspan(1, 8192, 8192)?;
    let mut nodes = vec![Node {
        op: Operation::Gemm(Gemm::bf16(
            64,
            64,
            64,
            Bf16Matrix::new(a.address(), 8192, 64),
            Bf16Matrix::new(weights.address(), 8192, 64),
            Bf16Matrix::new(c.address(), 8192, 64),
        )?),
        after: vec![],
    }];
    if let Some((staged, kernel)) = k_staged {
        let tpc = binder.tpc_launch(
            staged,
            kernel,
            &[
                Tensor::dense(c, &[128, 32])?,
                Tensor::dense(d, &[128, 32])?,
            ],
            &[0x4000],
            IndexSpace {
                base: [0; 5],
                grid: [1, 32, 1, 1, 1],
                box_size: [1, 2, 1, 1, 1],
                first_tpc: 0,
            },
            Cache::Prefetch,
        )?;
        nodes.push(Node {
            op: Operation::Tpc(tpc),
            after: vec![0],
        });
    } else {
        nodes.push(Node {
            op: Operation::Edma(EdmaTransfer::linear(c, d, 8192, Element::Bf16)?),
            after: vec![0],
        });
    }
    let signaling = if k_staged.is_some() {
        Signaling::Grouped
    } else {
        Signaling::PerNode
    };
    let nodes = binder.with_data_dependencies(nodes)?;
    let (first, pages, graph, shared) = state.plan_dag_with_options(
        &GraphNodes::plain(&nodes),
        &sync_pool(),
        signaling,
        false,
        EarlyEnd::Never,
        Some(&layout),
    )?;
    state.commit_prepared_with_table(first, pages, graph, shared)
}

#[test]
fn dynamic_prepared_dag_page_accounting_and_release() {
    let mut state = make_state(4 << 20, MIN_SHARED_BYTES);
    let weights = state.alloc_data(Memory::Hbm, 8192, CACHE_LINE).unwrap();
    let k = table_free_kernel();
    let staged = stage_offline(&mut state, &k);
    let free_before = state.shared.free_command_pages();

    let slots = [
        DynamicBaseSlot::hbm_128(8192).unwrap(),
        DynamicBaseSlot::hbm_128(16384).unwrap(),
    ];
    let prog = make_dynamic_program(&mut state, &slots, weights, Some((staged, &k))).unwrap();

    assert!(prog.has_dynamic_bases());
    assert_eq!(prog.dynamic_slots(), &slots);
    assert_eq!(prog.dynamic_active_groups(), [true, true, false]);
    let prefix = prog.dynamic_prefix_page().unwrap();
    assert_eq!(prefix.bytes(), PAGE);
    assert_eq!(
        prefix.address(),
        prog.command_span().address() + prog.command_span().bytes()
    );
    assert_eq!(
        prog.command_pages() as u64,
        prog.command_span().bytes() / PAGE + 1
    );
    assert_eq!(
        state.shared.free_command_pages(),
        free_before - prog.command_pages()
    );

    // Releasing reclaims BOTH command pages AND the dedicated +1 prefix page.
    state.release_prepared(prog).unwrap();
    assert_eq!(state.shared.free_command_pages(), free_before);
}

#[test]
fn dynamic_prepared_dag_refuses_non_bases_and_flights() {
    let mut state = make_state(4 << 20, MIN_SHARED_BYTES);
    let weights = state.alloc_data(Memory::Hbm, 8192, CACHE_LINE).unwrap();
    let slots = [
        DynamicBaseSlot::hbm_128(8192).unwrap(),
        DynamicBaseSlot::hbm_128(16384).unwrap(),
    ];
    let prog = make_dynamic_program(&mut state, &slots, weights, None).unwrap();

    // Non-bases sequence validation must fail closed on dynamic PreparedDags.
    assert!(state.validate_sequence(&[&prog]).is_err());
    // Dynamic-aware sequence validation admits it.
    assert!(state.validate_sequence_allowing_dynamic(&[&prog]).is_ok());
}

#[test]
fn launch_time_ownership_and_private_reservation_refusals() {
    let mut state = make_state(4 << 20, MIN_SHARED_BYTES);
    let weights = state.alloc_data(Memory::Hbm, 8192, CACHE_LINE).unwrap();
    let lane_in = state.alloc_data(Memory::Hbm, 8192, CACHE_LINE).unwrap();
    let lane_out = state.alloc_data(Memory::Hbm, 16384, CACHE_LINE).unwrap();
    let sram = state.alloc_data(Memory::Sram, 16384, CACHE_LINE).unwrap();
    let slots = [
        DynamicBaseSlot::hbm_128(8192).unwrap(),
        DynamicBaseSlot::hbm_128(16384).unwrap(),
    ];
    let prog = make_dynamic_program(&mut state, &slots, weights, None).unwrap();

    // Owned HBM buffers pass and produce a valid prefix upload inside prefix_page.
    let upload = state
        .validate_dynamic_bindings(&prog, &[lane_in.span(), lane_out.span()])
        .unwrap()
        .unwrap();
    assert_eq!(upload.0.address(), prog.dynamic_prefix_page().unwrap().address());
    // eDMA is active -> 5 copies of (24 + 8*2 = 40 B) = 200 B.
    assert_eq!(upload.1.len(), 200);

    // Foreign HBM buffer outside state.data_buffers is refused.
    let foreign = Arena::hbm(0x1001_6009_0000_0000, 16384).unwrap().backing();
    assert!(
        state
            .validate_dynamic_bindings(&prog, &[lane_in.span(), foreign])
            .is_err()
    );
    // Private H6 reservation and shared command pool are refused.
    assert!(
        state
            .validate_dynamic_bindings(&prog, &[state.h6_reserved, lane_out.span()])
            .is_err()
    );
    assert!(
        state
            .validate_dynamic_bindings(&prog, &[state.shared.backing.subspan(0, 8192).unwrap(), lane_out.span()])
            .is_err()
    );
    // SRAM buffer is refused.
    assert!(
        state
            .validate_dynamic_bindings(&prog, &[lane_in.span(), sram.span()])
            .is_err()
    );
    // Dynamic write overlapping static weights is refused.
    assert!(
        state
            .validate_dynamic_bindings(&prog, &[lane_in.span(), weights.span()])
            .is_err()
    );

    // Static PreparedDag refuses non-empty dynamic base bindings and accepts empty bindings.
    let static_out = state.alloc_data(Memory::Hbm, 8192, CACHE_LINE).unwrap();
    let static_prog = prepare_offline(
        &mut state,
        &[Node {
            op: Operation::Edma(
                EdmaTransfer::linear(lane_in.span(), static_out.span(), 8192, Element::U8).unwrap(),
            ),
            after: vec![],
        }],
    )
    .unwrap();
    assert!(!static_prog.has_dynamic_bases());
    assert!(
        state
            .validate_dynamic_bindings(&static_prog, &[])
            .unwrap()
            .is_none()
    );
    assert!(
        state
            .validate_dynamic_bindings(&static_prog, &[lane_in.span()])
            .is_err()
    );
}

#[test]
fn dynamic_base_write_refuses_reserved_compact_passthrough_slot() {
    let mut state = make_compact_state(HBM_BASE, 4 << 20, MIN_SHARED_BYTES);
    let weights = state.alloc_data(Memory::Hbm, 8192, CACHE_LINE).unwrap();
    let a = state.alloc_data(Memory::Hbm, 8192, CACHE_LINE).unwrap();
    let c = state.alloc_data(Memory::Hbm, 8192, CACHE_LINE).unwrap();
    let c2 = state.alloc_data(Memory::Hbm, 8192, CACHE_LINE).unwrap();
    let routes = state.alloc_compact_routes(16384).unwrap();

    // Prepare a mixed stock + Compact program that reserves routes[0..4] as a passthrough zero word.
    let g = Gemm::bf16(
        64,
        64,
        64,
        Bf16Matrix::new(a.address(), 8192, 64),
        Bf16Matrix::new(weights.address(), 8192, 64),
        Bf16Matrix::new(c.address(), 8192, 64),
    )
    .unwrap();
    let train = CompactTrain::packed(
        64,
        64,
        1,
        2,
        &[(2, Input::Bf16)],
        a.span().subspan(0, 256).unwrap(),
        weights.span(),
        1,
        c2.span().subspan(0, 256).unwrap(),
        routes.span().subspan(4, 8).unwrap(),
    )
    .unwrap();
    let compact_nodes = [
        Node {
            op: Operation::Gemm(g),
            after: vec![],
        },
        Node {
            op: Operation::CompactMme(train),
            after: vec![0],
        },
    ];
    let (first, pages, graph, shared) = state
        .plan_dag_with_sharing(
            &GraphNodes::plain(&compact_nodes),
            &sync_pool(),
            Signaling::Grouped,
            false,
            EarlyEnd::Never,
        )
        .unwrap();
    let _compact_prog = state
        .commit_prepared_with_table(first, pages, graph, shared)
        .unwrap();

    // Now prepare a dynamic program whose slot 1 is WRITTEN.
    let slots = [
        DynamicBaseSlot::hbm_128(8192).unwrap(),
        DynamicBaseSlot::hbm_128(16384).unwrap(),
    ];
    let dyn_prog = make_dynamic_program(&mut state, &slots, weights, None).unwrap();

    // Binding the WRITTEN slot 1 to `routes` (which holds the reserved passthrough-zero word) must fail closed!
    let err = state
        .validate_dynamic_bindings(&dyn_prog, &[a.span(), routes.span()])
        .unwrap_err();
    assert!(
        err.to_string().contains("reserved Compact passthrough slot"),
        "unexpected error: {err}"
    );
}
