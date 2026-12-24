// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

pub(super) const POOL_RUNS: usize = COMPACT_TABLE_LINES * COMPACT_LINE_RUNS;

// One run per WD, up to 64 WDs per train. All trains share read-only
// matrices but have distinct outputs and consecutive route words.
pub(super) fn table_nodes(state: &mut ResidentState, records: u32) -> Vec<Node> {
    let a = state.alloc_data(Memory::Hbm, 64 * 128, PAGE).unwrap();
    let b = state.alloc_data(Memory::Hbm, 64 * 128, PAGE).unwrap();
    let c = state
        .alloc_data(Memory::Hbm, u64::from(records) * 128, PAGE)
        .unwrap();
    let routes = state.alloc_compact_routes(u64::from(records) * 4).unwrap();
    (0..records)
        .step_by(64)
        .map(|first| {
            let len = (records - first).min(64);
            let runs: Vec<_> = (1..=len).map(|end| (end, Input::Bf16)).collect();
            let bytes = u64::from(len) * 128;
            Node {
                op: Operation::CompactMme(
                    CompactTrain::packed(
                        64,
                        64,
                        1,
                        len,
                        &runs,
                        a.subspan(0, bytes).unwrap(),
                        b.span(),
                        1,
                        c.subspan(u64::from(first) * 128, bytes).unwrap(),
                        routes
                            .subspan(u64::from(first) * 4, u64::from(len) * 4)
                            .unwrap(),
                    )
                    .unwrap(),
                ),
                after: vec![],
            }
        })
        .collect()
}

#[test]
fn independent_compact_flight_never_splits_to_escape_cg_depth() {
    let mut state = make_compact_state(HBM_BASE, 16 << 20, 4 << 20);
    let free = state.shared.free_command_pages();
    let table_free = state.compact.as_ref().unwrap().free_table_runs();
    let nodes = table_nodes(&mut state, 256);
    let plan = |signaling| {
        let (_, _, graph, _) = state
            .plan_dag_with_sharing(
                &GraphNodes::plain(&nodes),
                &sync_pool(),
                signaling,
                false,
                EarlyEnd::Never,
            )
            .unwrap();
        graph
    };
    let graph = plan(flights::independent_signaling(128));
    assert!(graph.windows.is_empty());
    let depth = graph.increments();
    assert!(depth > 2);
    for d in [0, 1, depth - 1, depth, depth + 1, 128] {
        let fits = graph
            .enqueue(Ccb::new(0, 256, 4).unwrap(), 1, CG, [4, 24], d)
            .is_ok();
        assert_eq!(fits, d > depth);
        assert_eq!(flights::check_single_ccb(&graph, d).is_ok(), fits);
    }
    // Ordinary windowed planning succeeds at the same depth. Even if
    // a later change routes that plan to a flight, admission must fail.
    let split = plan(flights::independent_signaling(depth));
    assert!(split.windows.len() > 1);
    assert!(flights::check_single_ccb(&split, depth + 1).is_err());
    assert_eq!(state.shared.free_command_pages(), free);
    assert_eq!(
        state.compact.as_ref().unwrap().free_table_runs(),
        table_free
    );
}

#[test]
fn exact_table_lengths_and_firmware_limit() {
    let mut state = make_compact_state(HBM_BASE, 16 << 20, 4 << 20);
    let free = state.shared.free_command_pages();
    for records in 1..=COMPACT_MAX_RUNS {
        let bytes = u64::from(records) * COMPACT_RUN_BYTES as u64;
        assert_eq!(
            CompactState::table_lines(bytes).unwrap(),
            records.div_ceil(2) as usize
        );
    }
    for records in [1, 64, 65, 128, 129, 193, 257, 321, 385, 449, 512] {
        let nodes = table_nodes(&mut state, records);
        let p = prepare_offline(&mut state, &nodes).unwrap();
        let plan = p.graph.compact_plan().unwrap();
        let lines = records.div_ceil(2) as usize;
        let held = 2 * lines;
        assert_eq!(state.validate_prepared(&p).unwrap(), Some(0..lines));
        assert_eq!(
            state.compact.as_ref().unwrap().free_table_runs(),
            POOL_RUNS - held
        );
        assert_eq!(plan.cfg.table_entries, records);
        assert_eq!(plan.cfg.router_entries, records);
        assert_eq!(
            plan.table_span.bytes(),
            u64::from(records) * COMPACT_RUN_BYTES as u64
        );
        assert_eq!(plan.table_span.address(), plan.cfg.table_hbm_addr());
        for (i, row) in plan.table_bytes.chunks_exact(COMPACT_RUN_BYTES).enumerate() {
            let run = g2cf_proto::mme_indirect::G2cfMmeCompactRun::from_le_bytes(row).unwrap();
            assert_eq!(run.end as usize, i + 1);
        }
        state.release_prepared(p).unwrap();
        assert_eq!(state.shared.free_command_pages(), free);
    }
    let oversized = table_nodes(&mut state, COMPACT_MAX_RUNS + 1);
    assert!(matches!(
        prepare_offline(&mut state, &oversized)
            .err()
            .unwrap()
            .downcast_ref::<packets::PacketError>(),
        Some(packets::PacketError::Length)
    ));
    let c = state.compact.as_ref().unwrap();
    assert_eq!(c.free_table_runs(), POOL_RUNS);
    assert_eq!(state.shared.free_command_pages(), free);
    for bytes in [0, 1, 32, PAGE - 1, 8 * PAGE + 64, u64::MAX] {
        assert!(c.find_table_slot(bytes).is_err());
    }
    for span in [
        c.table_pool.subspan(64, PAGE).unwrap(),
        c.table_pool.subspan(32, 64).unwrap(),
        c.table_pool.subspan(0, 8 * PAGE + 64).unwrap(),
        Arena::hbm(c.route_backing.address() - PAGE, PAGE + 64)
            .unwrap()
            .backing(),
        c.route_backing,
        state.h6_reserved,
    ] {
        assert!(c.table_slot(span, 0).is_err());
    }
}

#[test]
fn fragmented_tables_require_an_entire_free_extent_and_reuse_with_a_new_owner() {
    let mut state = make_compact_state(HBM_BASE, 16 << 20, 8 << 20);
    let four = table_nodes(&mut state, 256);
    let eight = table_nodes(&mut state, 512);
    let mut live: Vec<_> = (0..32)
        .map(|_| Some(prepare_offline(&mut state, &four).unwrap()))
        .collect();
    for p in live.iter_mut().step_by(2) {
        state.release_prepared(p.take().unwrap()).unwrap();
    }
    let free = state.shared.free_command_pages();
    assert_eq!(state.compact.as_ref().unwrap().free_table_runs(), 64 * 64);
    assert!(prepare_offline(&mut state, &eight).is_err());
    assert_eq!(state.shared.free_command_pages(), free);
    let old = live[29].take().unwrap();
    let old_id = old.slot_id;
    state.release_prepared(old).unwrap();
    let p = prepare_offline(&mut state, &eight).unwrap();
    assert_eq!(
        state.validate_prepared(&p).unwrap(),
        Some(112 * 32..120 * 32)
    );
    let table = p.graph.compact_plan().unwrap().table_span;
    assert_eq!(
        table.address(),
        state.compact.as_ref().unwrap().table_pool.address() + 112 * PAGE
    );
    assert_ne!(p.slot_id, old_id);
    for other in live.iter().flatten() {
        state.validate_prepared(other).unwrap();
        assert!(!table.overlaps(other.graph.compact_plan().unwrap().table_span));
    }
    // A recycled interior line prevents both execution and partial release.
    state.compact.as_mut().unwrap().table_owner[116 * 32 + 1] = old_id;
    assert!(
        state
            .validate_sequence(&[live[1].as_ref().unwrap(), &p])
            .is_err()
    );
    let free = state.shared.free_command_pages();
    let owners = state.compact.as_ref().unwrap().table_owner.clone();
    assert!(state.release_prepared(p).is_err());
    assert_eq!(state.shared.free_command_pages(), free);
    assert_eq!(state.compact.as_ref().unwrap().table_owner, owners);
    state.reset_programs().unwrap();
    let fresh = prepare_offline(&mut state, &eight).unwrap();
    assert_eq!(state.validate_prepared(&fresh).unwrap(), Some(0..256));
    for old in live.into_iter().flatten() {
        assert!(state.release_prepared(old).is_err());
    }
    state.validate_prepared(&fresh).unwrap();
    state.release_prepared(fresh).unwrap();
    assert_eq!(
        state.shared.free_command_pages(),
        state.shared.total_command_pages()
    );
    assert_eq!(state.compact.as_ref().unwrap().free_table_runs(), POOL_RUNS);
}

#[test]
fn failed_commit_or_reset_does_not_change_either_owner_map() {
    let mut state = make_compact_state(HBM_BASE, 4 << 20, 1 << 20);
    let nodes = table_nodes(&mut state, 65);
    let plan = |s: &ResidentState| {
        s.plan_dag(&nodes, &sync_pool(), Signaling::PerNode)
            .unwrap()
    };
    let (first, pages, graph) = plan(&state);
    state.shared.commit_command_slot(first, pages, 100).unwrap();
    assert!(state.commit_prepared(first, pages, graph).is_err());
    assert_eq!(state.compact.as_ref().unwrap().free_table_runs(), POOL_RUNS);
    state
        .shared
        .release_command_slot(first, pages, 100)
        .unwrap();
    let (first, pages, graph) = plan(&state);
    state.compact.as_mut().unwrap().table_owner[1] = 100;
    assert!(state.commit_prepared(first, pages, graph).is_err());
    assert_eq!(
        state.shared.free_command_pages(),
        state.shared.total_command_pages()
    );
    state.compact.as_mut().unwrap().table_owner[1] = 0;
    state.next_slot_id = u64::MAX;
    assert!(prepare_offline(&mut state, &nodes).is_err());
    assert_eq!(
        state.shared.free_command_pages(),
        state.shared.total_command_pages()
    );
    assert_eq!(state.compact.as_ref().unwrap().free_table_runs(), POOL_RUNS);
    // A stale command page cannot free the corresponding table either.
    state.next_slot_id = 1;
    let p = prepare_offline(&mut state, &nodes).unwrap();
    state.shared.page_owner[p.first_page + p.pages - 1] = 100;
    let commands = state.shared.page_owner.clone();
    let tables = state.compact.as_ref().unwrap().table_owner.clone();
    assert!(state.release_prepared(p).is_err());
    assert_eq!(state.shared.page_owner, commands);
    assert_eq!(state.compact.as_ref().unwrap().table_owner, tables);
    state.reset_programs().unwrap();

    state.generation = u64::MAX;
    let p = prepare_offline(&mut state, &nodes).unwrap();
    assert!(state.reset_programs().is_err());
    state.validate_prepared(&p).unwrap();
    state.release_prepared(p).unwrap();
}

pub(super) fn prepare_offline_with_sharing(
    state: &mut ResidentState,
    nodes: &[Node],
    share: bool,
) -> Result<(PreparedDag, bool)> {
    let (first, pages, graph, shared) = state.plan_dag_with_sharing(
        &GraphNodes::plain(nodes),
        &sync_pool(),
        Signaling::PerNode,
        share,
        EarlyEnd::Never,
    )?;
    let prog = state.commit_prepared_with_table(first, pages, graph, shared)?;
    Ok((prog, shared.is_some()))
}

pub(super) fn table_nodes_with(
    records: u32,
    a: ResidentBuffer,
    b: ResidentBuffer,
    c: ResidentBuffer,
    routes: ResidentBuffer,
    input: Input,
) -> Vec<Node> {
    (0..records)
        .step_by(64)
        .map(|first| {
            let len = (records - first).min(64);
            let runs: Vec<_> = (1..=len).map(|end| (end, input)).collect();
            let bytes = u64::from(len) * 128;
            Node {
                op: Operation::CompactMme(
                    CompactTrain::packed(
                        64,
                        64,
                        1,
                        len,
                        &runs,
                        a.subspan(0, bytes).unwrap(),
                        b.span(),
                        1,
                        c.subspan(u64::from(first) * 128, bytes).unwrap(),
                        routes
                            .subspan(u64::from(first) * 4, u64::from(len) * 4)
                            .unwrap(),
                    )
                    .unwrap(),
                ),
                after: vec![],
            }
        })
        .collect()
}

#[test]
fn identical_compact_tables_share_opt_in_and_track_lifetime_safely() {
    let mut state = make_compact_state(HBM_BASE, 16 << 20, 4 << 20);
    let records: u32 = 129; // 65 lines, multi-dispatch (3 trains -> resets_wd_seq = false)
    let held = 130;
    let a0 = state.alloc_data(Memory::Hbm, 64 * 128, PAGE).unwrap();
    let a1 = state.alloc_data(Memory::Hbm, 64 * 128, PAGE).unwrap();
    let b = state.alloc_data(Memory::Hbm, 64 * 128, PAGE).unwrap();
    let c0 = state
        .alloc_data(Memory::Hbm, u64::from(records) * 128, PAGE)
        .unwrap();
    let c1 = state
        .alloc_data(Memory::Hbm, u64::from(records) * 128, PAGE)
        .unwrap();
    let routes = state.alloc_compact_routes(u64::from(records) * 4).unwrap();

    let nodes0 = table_nodes_with(records, a0, b, c0, routes, Input::Bf16);
    let nodes1 = table_nodes_with(records, a1, b, c1, routes, Input::Bf16);

    // Default (share = false): distinct table slots even for identical tables.
    let (d0, reused0) = prepare_offline_with_sharing(&mut state, &nodes0, false).unwrap();
    let (d1, reused1) = prepare_offline_with_sharing(&mut state, &nodes1, false).unwrap();
    assert!(!reused0 && !reused1);
    assert!(!d0.shares_compact_table(&d1));
    assert_ne!(d0.compact_table_id, d1.compact_table_id);
    assert_ne!(
        d0.graph.compact_plan().unwrap().table_span,
        d1.graph.compact_plan().unwrap().table_span
    );
    assert_eq!(
        state.compact.as_ref().unwrap().free_table_runs(),
        POOL_RUNS - 2 * held
    );
    assert_eq!(state.release_prepared(d0).unwrap(), Some(1));
    assert_eq!(state.release_prepared(d1).unwrap(), Some(2));
    assert_eq!(state.compact.as_ref().unwrap().free_table_runs(), POOL_RUNS);

    // Opt-in (share = true): alternating buffer sets reuse one immutable table slot.
    let (p0, reused0) = prepare_offline_with_sharing(&mut state, &nodes0, true).unwrap();
    let (p1, reused1) = prepare_offline_with_sharing(&mut state, &nodes1, true).unwrap();
    assert!(!reused0 && reused1);
    assert!(p0.shares_compact_table(&p1));
    assert!(p1.shares_compact_table(&p0));
    assert_ne!(p0.slot_id, p1.slot_id);
    assert_ne!(p0.first_page, p1.first_page);
    assert_ne!(p0.image_bytes(), p1.image_bytes());
    let plan0 = p0.graph.compact_plan().unwrap();
    let plan1 = p1.graph.compact_plan().unwrap();
    assert_eq!(plan0.table_span, plan1.table_span);
    assert_eq!(plan0.cfg, plan1.cfg);
    assert_eq!(plan0.table_bytes, plan1.table_bytes);
    let shared_id = p0.compact_table_id.unwrap();
    assert_eq!(p1.compact_table_id, Some(shared_id));
    assert_eq!(
        state.compact.as_ref().unwrap().free_table_runs(),
        POOL_RUNS - held
    );

    // Releasing p0 decrements refcount without freeing the table; p1 stays live.
    assert_eq!(state.release_prepared(p0).unwrap(), None);
    assert_eq!(
        state.compact.as_ref().unwrap().free_table_runs(),
        POOL_RUNS - held
    );
    state.validate_prepared(&p1).unwrap();

    // A third identical program while p1 is live joins the same shared table.
    let (p2, reused2) = prepare_offline_with_sharing(&mut state, &nodes0, true).unwrap();
    assert!(reused2);
    assert!(p2.shares_compact_table(&p1));
    assert_eq!(p2.compact_table_id, Some(shared_id));

    // Releasing p1 still keeps the table live for p2.
    assert_eq!(state.release_prepared(p1).unwrap(), None);
    state.validate_prepared(&p2).unwrap();

    // Releasing the final holder frees the table and returns the freed table_id.
    assert_eq!(state.release_prepared(p2).unwrap(), Some(shared_id));
    assert_eq!(state.compact.as_ref().unwrap().free_table_runs(), POOL_RUNS);

    // Preparing again after full reclamation allocates a strictly new table_id (no ABA).
    let (p3, reused3) = prepare_offline_with_sharing(&mut state, &nodes0, true).unwrap();
    assert!(!reused3);
    assert!(p3.compact_table_id.unwrap() > shared_id);
    state.reset_programs().unwrap();
    assert!(state.validate_prepared(&p3).is_err());
    assert_eq!(state.compact.as_ref().unwrap().free_table_runs(), POOL_RUNS);

    // Stock DAGs never report sharing a Compact table.
    let stock_nodes = vec![Node {
        op: Operation::Gemm(
            g2cf_mme_desc::Gemm::contiguous(
                64,
                64,
                64,
                Input::Bf16,
                a0.address(),
                b.address(),
                c0.address(),
            )
            .unwrap(),
        ),
        after: vec![],
    }];
    let (s0, s_reused) = prepare_offline_with_sharing(&mut state, &stock_nodes, true).unwrap();
    assert!(!s_reused);
    assert!(!s0.shares_compact_table(&s0));
    assert_eq!(state.release_prepared(s0).unwrap(), None);
}

#[test]
fn table_sharing_rejects_any_differing_table_or_config_byte() {
    let mut state = make_compact_state(HBM_BASE, 16 << 20, 4 << 20);
    let a0 = state.alloc_data(Memory::Hbm, 64 * 128, PAGE).unwrap();
    let a1 = state.alloc_data(Memory::Hbm, 64 * 128, PAGE).unwrap();
    let b0 = state.alloc_data(Memory::Hbm, 64 * 128, PAGE).unwrap();
    let b1 = state.alloc_data(Memory::Hbm, 64 * 128, PAGE).unwrap();
    let c0 = state.alloc_data(Memory::Hbm, 128 * 128, PAGE).unwrap();
    let c1 = state.alloc_data(Memory::Hbm, 128 * 128, PAGE).unwrap();
    let routes0 = state.alloc_compact_routes(128 * 4).unwrap();
    let routes1 = state.alloc_compact_routes(128 * 4).unwrap();

    let base_nodes = table_nodes_with(128, a0, b0, c0, routes0, Input::Bf16);
    let (base, _) = prepare_offline_with_sharing(&mut state, &base_nodes, true).unwrap();
    let plan = base.graph.compact_plan().unwrap().clone();
    let slot = CompactTableSlot::new(1, 0..64, &plan);
    assert!(slot.matches(&plan));

    // Flipping any single byte in table_bytes must reject sharing.
    for i in 0..plan.table_bytes.len() {
        let mut mutated = plan.clone();
        mutated.table_bytes[i] ^= 1;
        assert!(
            !slot.matches(&mutated),
            "table byte {i} mutation was not rejected"
        );
    }

    // Flipping any byte of G2cfMmeCtrlV1 outside table_hbm_addr_lo/hi (0x2c..0x34)
    // must reject sharing; only table_hbm_addr_lo/hi is normalized away.
    let raw_cfg = plan.cfg.to_le_bytes();
    for i in 0..G2CF_MME_CTRL_SIZE {
        let mut raw = raw_cfg;
        raw[i] ^= 1;
        let mut mutated = plan.clone();
        mutated.cfg = G2cfMmeCtrlV1::from_le_bytes(&raw).unwrap();
        if (0x2c..0x34).contains(&i) {
            assert!(
                slot.matches(&mutated),
                "table address byte {i} should normalize cleanly"
            );
        } else {
            assert!(
                !slot.matches(&mutated),
                "config byte {i:#x} mutation was not rejected"
            );
        }
    }

    // Any metadata discrepancy must also reject sharing.
    {
        let mut m = plan.clone();
        m.total_mme_wds += 1;
        assert!(!slot.matches(&m));
    }
    {
        let mut m = plan.clone();
        m.compact_wds -= 1;
        m.passthrough_wds += 1;
        assert!(!slot.matches(&m));
    }
    {
        let mut m = plan.clone();
        m.resets_wd_seq = !m.resets_wd_seq;
        assert!(!slot.matches(&m));
    }
    {
        let mut m = plan.clone();
        m.passthrough_zero_spans
            .push(routes0.subspan(0, 4).unwrap());
        assert!(!slot.matches(&m));
    }

    // End-to-end prepare_offline_with_sharing refuses to share when weight B,
    // route buffer, or run count differs.
    let diff_b = table_nodes_with(128, a1, b1, c1, routes0, Input::Bf16);
    let diff_routes = table_nodes_with(128, a1, b0, c1, routes1, Input::Bf16);
    let diff_len = table_nodes_with(64, a1, b0, c1, routes0, Input::Bf16);
    for nodes in [diff_b, diff_routes, diff_len] {
        let (other, reused) = prepare_offline_with_sharing(&mut state, &nodes, true).unwrap();
        assert!(!reused);
        assert!(!base.shares_compact_table(&other));
        state.release_prepared(other).unwrap();
    }
    state.release_prepared(base).unwrap();
}

#[test]
fn a_full_command_arena_is_reported_as_such_and_a_retry_fits_after_a_release() {
    use packets::PacketError;

    let mut state = make_state(16 << 20, MIN_SHARED_BYTES);
    let total = state.shared.total_command_pages();
    let matrix = |b: ResidentBuffer| Bf16Matrix::new(b.address(), 8192, 64);
    let [a, b] = [0; 2].map(|_| state.alloc_data(Memory::Hbm, 8192, PAGE).unwrap());
    let nodes: Vec<_> = (0..256)
        .map(|_| {
            let c = state.alloc_data(Memory::Hbm, 8192, PAGE).unwrap();
            Node {
                op: Operation::Gemm(
                    Gemm::bf16(64, 64, 64, matrix(a), matrix(b), matrix(c)).unwrap(),
                ),
                after: vec![],
            }
        })
        .collect();
    let fused = Signaling::Fused {
        table: None,
        depth: 128,
        policy: Fusion::WindowedTiled,
    };
    let (_, pages, graph) = state.plan_dag(&nodes, &sync_pool(), fused).unwrap();
    // The bound does not fit even the empty arena, but the image does.
    assert!(pages > 2 && pages < total && total < Dag::page_count(&nodes).unwrap());
    let image = graph.image().1.to_vec();
    // Leave runs of no pages, one page and one page too few.
    for free in [0, 1, pages - 1] {
        let fill = total - free;
        state.shared.commit_command_slot(0, fill, 1000).unwrap();
        let owners = state.shared.page_owner.clone();
        let next = state.next_slot_id;
        let error = state.plan_dag(&nodes, &sync_pool(), fused).err().unwrap();
        assert_eq!(
            error.downcast_ref::<PacketError>(),
            Some(&PacketError::CommandSpace),
            "{free} pages"
        );
        assert_eq!(
            error.to_string(),
            "insufficient free shared HBM command pages"
        );
        assert_eq!(state.shared.page_owner, owners);
        assert_eq!(state.next_slot_id, next);
        state.check_healthy().unwrap();
        state.shared.release_command_slot(0, fill, 1000).unwrap();
    }
    // The strict path without a shorter run reports the same error.
    let error = state
        .plan_dag(&nodes, &sync_pool(), Signaling::PerNode)
        .err()
        .unwrap();
    assert_eq!(
        error.downcast_ref::<PacketError>(),
        Some(&PacketError::CommandSpace)
    );

    // Fill the arena with real programs, release one and retry.
    let mut live = Vec::new();
    let error = loop {
        match state.plan_dag(&nodes, &sync_pool(), fused) {
            Ok((first, pages, graph)) => {
                live.push(state.commit_prepared(first, pages, graph).unwrap());
            }
            Err(e) => break e,
        }
    };
    assert_eq!(live.len(), total / pages);
    assert_eq!(
        error.downcast_ref::<PacketError>(),
        Some(&PacketError::CommandSpace)
    );
    let old = live.remove(0);
    let first = old.first_page;
    state.release_prepared(old).unwrap();
    let (at, count, graph) = state.plan_dag(&nodes, &sync_pool(), fused).unwrap();
    assert_eq!((at, count), (first, pages));
    assert_eq!(graph.image().1.len(), image.len());
    live.push(state.commit_prepared(at, count, graph).unwrap());
    for p in &live {
        state.validate_prepared(p).unwrap();
    }

    // An invalid graph keeps its own error in the full arena.
    // Only a graph without any free page is refused before validation.
    let mut wide = nodes[..70].to_vec();
    wide[69].after = (0..69).collect();
    state.release_prepared(live.pop().unwrap()).unwrap();
    let error = state.plan_dag(&wide, &sync_pool(), fused).err().unwrap();
    assert_eq!(
        error.downcast_ref::<PacketError>(),
        Some(&PacketError::Length)
    );
}
