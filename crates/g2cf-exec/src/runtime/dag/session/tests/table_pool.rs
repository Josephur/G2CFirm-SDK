// SPDX-License-Identifier: MIT OR Apache-2.0
//! Run tables of different programs in shared pages of the Compact pool.
use super::capacity::{POOL_RUNS, prepare_offline_with_sharing, table_nodes, table_nodes_with};
use super::*;
use std::ops::Range;

fn runs(p: &PreparedDag) -> Range<usize> {
    let line = p.graph.compact_plan().unwrap();
    let first = (line.table_span.address() - HBM_BASE - H6_BYTES) as usize / COMPACT_RUN_BYTES;
    first..first + line.cfg.table_entries as usize
}

fn pool(state: &ResidentState) -> &CompactState {
    state.compact.as_ref().unwrap()
}

fn is_full(e: &(dyn std::error::Error + 'static)) -> bool {
    e.downcast_ref() == Some(&packets::PacketError::CompactTableSpace)
}

#[test]
fn small_tables_share_pages_on_whole_cache_lines() {
    let mut state = make_compact_state(HBM_BASE, 16 << 20, 4 << 20);
    let mut live = vec![];
    let mut next = 0;
    // 34 runs is the largest prompt tile of the reported load.
    for records in [1, 2, 3, 20, 34, 34, 34, 64, 1] {
        let nodes = table_nodes(&mut state, records);
        let trains: usize = nodes
            .iter()
            .map(|n| match &n.op {
                Operation::CompactMme(t) => t.run_records(),
                _ => 0,
            })
            .sum();
        assert_eq!(trains, records as usize);
        let p = prepare_offline(&mut state, &nodes).unwrap();
        assert_eq!(p.compact_records(), Some(records));
        assert_eq!(runs(&p), next..next + records as usize);
        next = runs(&p).end.next_multiple_of(2);
        let plan = p.graph.compact_plan().unwrap();
        // The complete check that the host and both ARCs make of the address.
        g2cf_proto::mme_indirect::validate_ctrl_config(&plan.cfg).unwrap();
        assert!(plan.table_span.address().is_multiple_of(CACHE_LINE));
        assert_eq!(pool(&state).free_table_runs(), POOL_RUNS - next);
        live.push(p);
    }
    let page = |i: usize| i / 64;
    assert!(live[..4].iter().all(|p| page(runs(p).end - 1) == 0));
    // Tables can cross a page boundary.
    assert!(
        live.iter()
            .any(|p| page(runs(p).start) != page(runs(p).end - 1))
    );
    for (i, p) in live.iter().enumerate() {
        state.validate_prepared(p).unwrap();
        for q in &live[..i] {
            let [a, b] = [p, q].map(|p| p.graph.compact_plan().unwrap().table_span);
            assert!(!a.overlaps(b));
        }
    }
    assert_eq!(pool(&state).largest_table_runs(), 512);
}

#[test]
fn full_pool_returns_a_typed_error_and_changes_nothing() {
    let mut state = make_compact_state(HBM_BASE, 16 << 20, 8 << 20);
    let small = table_nodes(&mut state, 34);
    let large = table_nodes(&mut state, 256);
    let tiny = table_nodes(&mut state, 32);
    // One page each allowed 128 of these.
    let mut live: Vec<_> = (0..POOL_RUNS / 34)
        .map(|_| prepare_offline(&mut state, &small).unwrap())
        .collect();
    assert_eq!(live.len(), 240);
    assert_eq!(pool(&state).free_table_runs(), 32);
    assert_eq!(pool(&state).largest_table_runs(), 32);
    let before = (
        state.shared.free_command_pages(),
        pool(&state).table_owner.clone(),
        state.next_slot_id,
    );
    let e = prepare_offline(&mut state, &small).err().unwrap();
    assert!(is_full(&*e));
    // Callers matched on this text before the variant existed.
    assert!(
        e.to_string()
            .contains("insufficient contiguous Compact MME table pages")
    );
    let after = (
        state.shared.free_command_pages(),
        pool(&state).table_owner.clone(),
        state.next_slot_id,
    );
    assert_eq!(after, before);
    // An identical table needs no space. Then the last 32 records go too.
    let (twin, shared) = prepare_offline_with_sharing(&mut state, &small, true).unwrap();
    assert!(shared && twin.shares_compact_table(&live[0]));
    let last = prepare_offline(&mut state, &tiny).unwrap();
    assert_eq!(pool(&state).free_table_runs(), 0);
    assert_eq!(pool(&state).largest_table_runs(), 0);
    // The twin keeps the first table's space.
    state.release_prepared(live.remove(0)).unwrap();
    assert_eq!(pool(&state).free_table_runs(), 0);
    state.release_prepared(twin).unwrap();
    assert_eq!(pool(&state).free_table_runs(), 34);
    // Enough free records in pieces do not hold a longer table.
    for i in [100, 90, 80, 70, 60, 50, 40, 30] {
        state.release_prepared(live.remove(i)).unwrap();
    }
    assert_eq!(pool(&state).free_table_runs(), 9 * 34);
    assert_eq!(pool(&state).largest_table_runs(), 34);
    let e = prepare_offline(&mut state, &large).err().unwrap();
    assert!(is_full(&*e));
    for p in live.drain(..).chain([last]) {
        state.release_prepared(p).unwrap();
    }
    assert_eq!(pool(&state).free_table_runs(), POOL_RUNS);
    assert!(prepare_offline(&mut state, &large).is_ok());
}

/// Random loads and releases against a copy of the pool in device memory.
/// Only a fresh table writes, and no live table may ever change.
#[test]
fn reuse_never_touches_a_live_table() {
    const LENGTHS: [u32; 6] = [1, 7, 34, 44, 129, 512];
    let mut state = make_compact_state(HBM_BASE, 32 << 20, 24 << 20);
    let a = state.alloc_data(Memory::Hbm, 64 * 128, PAGE).unwrap();
    let c = state.alloc_data(Memory::Hbm, 512 * 128, PAGE).unwrap();
    let routes = state.alloc_compact_routes(512 * 4).unwrap();
    // Each weight bank gives other run records.
    let programs: Vec<_> = (0..24)
        .map(|i| {
            let b = state.alloc_data(Memory::Hbm, 64 * 128, PAGE).unwrap();
            table_nodes_with(LENGTHS[i % 6], a, b, c, routes, Input::Bf16)
        })
        .collect();
    let mut memory = vec![0xa5u8; COMPACT_TABLE_BYTES as usize];
    let mut live: Vec<PreparedDag> = vec![];
    let mut seed = 0x1234_5678u32;
    let mut random = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as usize % n
    };
    let [mut reused, mut full, mut joined] = [0; 3];
    let mut ids = vec![];
    for step in 0..500 {
        // Fill the pool first, then keep it nearly full.
        if step > 120 && random(5) < 2 && !live.is_empty() {
            let p = live.swap_remove(random(live.len()));
            let id = p.compact_table_id;
            let held = live.iter().any(|q| q.compact_table_id == id);
            let free = pool(&state).free_table_runs();
            let len = runs(&p).len().next_multiple_of(2);
            let freed = state.release_prepared(p).unwrap();
            assert_eq!(freed, id.filter(|_| !held));
            let gain = if held { 0 } else { len };
            assert_eq!(pool(&state).free_table_runs(), free + gain);
        } else {
            let i = random(programs.len());
            let records = LENGTHS[i % 6] as usize;
            let share = random(2) == 0;
            let largest = pool(&state).largest_table_runs();
            let holes: Vec<_> = pool(&state).table_holes().collect();
            match prepare_offline_with_sharing(&mut state, &programs[i], share) {
                Err(e) => {
                    assert!(is_full(&*e), "{e}");
                    assert!(largest < records);
                    full += 1;
                    continue;
                }
                Ok((p, true)) => {
                    joined += 1;
                    live.push(p);
                }
                Ok((p, false)) => {
                    assert!(largest >= records);
                    let r = runs(&p);
                    // The tightest hole, from its start.
                    let need = records.div_ceil(2);
                    let best = holes.iter().filter(|h| h.len() >= need);
                    let best = best.min_by_key(|h| h.len()).unwrap();
                    assert_eq!(r.start, 2 * best.start);
                    let id = p.compact_table_id.unwrap();
                    assert!(ids.last().is_none_or(|&last| id > last));
                    ids.push(id);
                    let bytes = &p.graph.compact_plan().unwrap().table_bytes;
                    let at = r.start * 64..r.end * 64;
                    reused += usize::from(memory[at.clone()].iter().any(|&b| b != 0xa5));
                    memory[at].copy_from_slice(bytes);
                    live.push(p);
                }
            }
        }
        let mut owners = std::collections::BTreeMap::new();
        for p in &live {
            state.validate_prepared(p).unwrap();
            let r = runs(p);
            let bytes = &p.graph.compact_plan().unwrap().table_bytes;
            assert_eq!(&memory[r.start * 64..r.end * 64], &bytes[..], "step {step}");
            owners.insert(p.compact_table_id, r.len().next_multiple_of(2));
        }
        let held: usize = owners.values().sum();
        assert_eq!(pool(&state).free_table_runs(), POOL_RUNS - held);
    }
    assert!(
        reused > 50 && full > 20 && joined > 20,
        "{reused} {full} {joined}"
    );
    state.reset_programs().unwrap();
    assert_eq!(pool(&state).free_table_runs(), POOL_RUNS);
    assert!(live.iter().all(|p| state.validate_prepared(p).is_err()));
}
