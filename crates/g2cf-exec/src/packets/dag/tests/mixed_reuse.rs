// SPDX-License-Identifier: MIT OR Apache-2.0
//! Ordered SRAM bank reuse inside a single mixed-pipeline program holding
//! Compact MME trains: multi-round schedules, refusal rules, byte-for-byte
//! parity for existing programs, independent encoded-packet wait/signal replay
//! (including mutation checks), and credit/list/graph-size limits.

use super::mixed_pipeline::check_registers;
use super::*;
use crate::arena::{Arena, SRAM_BYTES, Span};
use crate::packets::dag::mme_replay::replay_mme_contexts;
use crate::packets::dag::parallel::GraphNodes;
use crate::packets::dag::validate::{self, Access, MAX_WINDOWED_NODES};
use crate::tpc::{Element, IndexSpace, Tensor};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Gemm, Input};
use g2cf_proto::mme_indirect::{
    CAP_ALL, CAP_COMPACT_EARLY_END, CAP_COMPACT_PITCHES, CAP_COMPACT_ROWS_128, CAP_COMPACT_SRAM_B,
    COMPACT_MAX_RUNS, COMPACT_SLOT_BYTES,
};

const SRAM_B_CAPS: u32 =
    CAP_ALL | CAP_COMPACT_SRAM_B | CAP_COMPACT_PITCHES | CAP_COMPACT_EARLY_END | CAP_COMPACT_ROWS_128;

fn read_u32s(d: &Dag, addr: u64, len: usize) -> std::result::Result<Vec<u32>, String> {
    let base = d.storage.address();
    let off = usize::try_from(addr.checked_sub(base).ok_or("addr below command base")?)
        .map_err(|_| "offset overflow")?;
    let bytes = len.checked_mul(4).ok_or("len overflow")?;
    let slice = d
        .image
        .get(off..off + bytes)
        .ok_or_else(|| format!("out of bounds read at {addr:#x} ({bytes} B)"))?;
    Ok(slice
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect())
}

fn patch_u32(d: &mut Dag, addr: u64, value: u32) {
    let off = (addr - d.storage.address()) as usize;
    d.image[off..off + 4].copy_from_slice(&value.to_le_bytes());
}

fn or_into(dst: &mut [bool], src: &[bool]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d |= s;
    }
}

/// Independent encoded-packet wait/signal replayer.
///
/// Decodes every dispatch directly from `d.image` and `d.dispatches` (without
/// trusting the host planner's internal state):
/// - MME dynamic lists via `mme_replay::replay_mme_contexts`
/// - TPC dynamic lists via independent `SCHED_DMA` / `WD_FENCE_AND_EXE` FIFO replay
/// - Static ECB WD 0 programs for both MME CPs (`MON_ARM` + `qman_fence3`)
///   and TPC broadcast `qman_fence3` (`CPU_INDEX_ALL`)
/// - Static `Signal(MME/TPC)` and `TpcRelay` (24-rank fence credits) dispatches
/// - Per-slot virtual MME SOB ordinals (marking a multi-slot Compact train or
///   multi-tile product complete ONLY at its final physical slot!)
/// - 32-SOB physical TPC virtual SOB wraparound guards
///
/// Proves from the encoded bytes alone that:
/// 1. Every declared `node.after` edge is satisfied before that node starts.
/// 2. For every rewrite touching a declared `reuse` span, EVERY earlier reader
///    (including every slot of every Compact train) and earlier writer whose
///    span overlaps that write has signalled BEFORE the rewrite can start.
pub(super) fn replay_waits_and_rewrites(
    d: &Dag,
    nodes: &[Node],
    buffers: &[Span],
    reuse: &[Span],
    pool: &SyncPool,
) -> std::result::Result<(), String> {
    let n_total = nodes.len();
    let node_accesses: Vec<Vec<Access>> = nodes
        .iter()
        .map(|n| validate::accesses(&n.op, buffers).map_err(|e| format!("accesses: {e}")))
        .collect::<std::result::Result<_, _>>()?;
    let mut done = [vec![false; n_total], vec![false; n_total]];
    let mut all_finished = vec![false; n_total];
    let mut tpc_signals: Vec<Vec<bool>> = Vec::new();
    let mut mme_signals: Vec<Vec<bool>> = Vec::new();
    let mut relayed: Option<Vec<bool>> = None;
    // Live views currently active in reused spans: `(node_id, span, write)`.
    let mut live_reused: Vec<(usize, Span, bool)> = Vec::new();

    let map = d.dispatch_map().ok_or("dispatch_map missing")?;
    if map.len() != d.dispatches.len() {
        return Err("dispatch_map length mismatch".into());
    }

    for (idx, &info) in map.iter().enumerate() {
        match info {
            DispatchInfo::Signal(Group::Tpc) => {
                let Dispatch::Single(job, 1, 1) = d.dispatches[idx] else {
                    return Err(format!("dispatch {idx}: expected single TPC signal"));
                };
                if job.context.is_some() {
                    return Err(format!("dispatch {idx}: TPC signal has context"));
                }
                let want = pool.signal(1).map_err(|e| e.to_string())?;
                if read_u32s(d, job.program, 4)? != want {
                    return Err(format!("dispatch {idx}: bad TPC signal packet"));
                }
                tpc_signals.push(done[1].clone());
                continue;
            }
            DispatchInfo::Signal(Group::Mme) => {
                let Dispatch::Single(job, 1, 1) = d.dispatches[idx] else {
                    return Err(format!("dispatch {idx}: expected single MME signal"));
                };
                if job.context.is_some() {
                    return Err(format!("dispatch {idx}: MME signal has context"));
                }
                let want = pool.signal(0).map_err(|e| e.to_string())?;
                if read_u32s(d, job.program, 4)? != want {
                    return Err(format!("dispatch {idx}: bad MME signal packet"));
                }
                mme_signals.push(done[0].clone());
                continue;
            }
            DispatchInfo::TpcRelay => {
                let Dispatch::Single(job, 1, 1) = d.dispatches[idx] else {
                    return Err(format!("dispatch {idx}: expected single TpcRelay"));
                };
                if job.context.is_some() || !job.per_engine || job.program_bytes != 192 {
                    return Err(format!("dispatch {idx}: malformed TpcRelay job"));
                }
                for cp in 0..2u32 {
                    for r in 0..12u32 {
                        let reg = sync::fence_address(Group::Tpc, cp + 2 * r);
                        let at = job.program + u64::from(cp * 192 + r * 16);
                        if read_u32s(d, at, 4)? != sync::message(reg, 1) {
                            return Err(format!(
                                "dispatch {idx}: bad TpcRelay credit cp={cp} rank={}",
                                cp + 2 * r
                            ));
                        }
                    }
                }
                if relayed.replace(done[0].clone()).is_some() {
                    return Err(format!("dispatch {idx}: unconsumed prior TpcRelay"));
                }
                continue;
            }
            DispatchInfo::Work { .. } => {}
            other => {
                return Err(format!("dispatch {idx}: unsupported dispatch {other:?}"));
            }
        }

        let DispatchInfo::Work {
            tile: first_tile, ..
        } = info
        else {
            unreachable!();
        };
        let ids = d
            .dispatch_nodes(idx)
            .ok_or_else(|| format!("dispatch {idx}: missing dispatch_nodes"))?;
        let jobs: Vec<(Job, u32, u32)> = match d.dispatches[idx] {
            Dispatch::Single(j, dc, sc) => vec![(j, dc, sc)],
            Dispatch::Pipeline([m, t]) => vec![m, t],
            Dispatch::Fused([m, t]) => vec![m, t],
            _ => return Err(format!("dispatch {idx}: unexpected Dispatch variant")),
        };

        // Decode entry static gates and per-WD dynamic contexts directly from image.
        let mut sequence: [Vec<Vec<u32>>; 2] = [Vec::new(), Vec::new()];
        for (job, dc, sc) in jobs {
            let group = match job.group {
                Group::Mme => 0usize,
                Group::Tpc => 1usize,
                Group::Edma => return Err(format!("dispatch {idx}: unexpected eDMA job")),
            };
            let ecb_base = (d.storage.address() & !0xffff_ffff) | u64::from(job.ecb);
            let dyn_words = read_u32s(d, ecb_base, dc as usize * 64)?;
            let ctx_base = job
                .context
                .ok_or_else(|| format!("dispatch {idx}: work job missing context"))?;

            if group == 0 {
                // Static ECB WD 0 on BOTH MME CPs must carry identical leading gates.
                let mut cp_gates: [Vec<(u32, u32)>; 2] = [Vec::new(), Vec::new()];
                for cp in 0..2u32 {
                    let st_addr = ecb_base + u64::from(dc + sc * cp) * 256;
                    let st_words = read_u32s(d, st_addr, sc as usize * 64)?;
                    let mut p = 1usize;
                    while st_words[p] & 0xf == 1 {
                        p += 1 + (st_words[p] >> 9) as usize;
                    }
                    if st_words[p] & 0xf != 5 {
                        return Err(format!("dispatch {idx} cp {cp}: missing STATIC_DESC_V2"));
                    }
                    let prog_bytes = ((st_words[p] >> 16) & 0x1fff) as usize;
                    let prog_off = u64::from(st_words[p + 1]);
                    let prog = read_u32s(d, job.program + prog_off, prog_bytes / 4)?;
                    if prog.len() < 184 {
                        return Err(format!("dispatch {idx} cp {cp}: truncated MME WD 0"));
                    }
                    let prefix = &prog[..prog.len() - 184];
                    if !prefix.len().is_multiple_of(6) {
                        return Err(format!("dispatch {idx} cp {cp}: misaligned MME gate prefix"));
                    }
                    for chunk in prefix.chunks_exact(6) {
                        if chunk[4..6] != qman_fence3() {
                            return Err(format!(
                                "dispatch {idx} cp {cp}: MME monitor arm missing qman_fence3"
                            ));
                        }
                        let target = chunk[0] >> 17;
                        let mut matched = None;
                        for sob in [0u32, 1u32] {
                            if let Ok(plan) = pool.monitor_plan(sob, 0, target, Group::Mme, None) {
                                if chunk[0..4] == pool.arm_message(&plan, cp as usize) {
                                    matched = Some((sob, target));
                                    break;
                                }
                            }
                        }
                        let Some(gate) = matched else {
                            return Err(format!(
                                "dispatch {idx} cp {cp}: unrecognized MME MON_ARM {:#x}",
                                chunk[0]
                            ));
                        };
                        cp_gates[cp as usize].push(gate);
                    }
                }
                if cp_gates[0] != cp_gates[1] {
                    return Err(format!("dispatch {idx}: MME CP0/CP1 gates differ"));
                }
                for (sob, target) in &cp_gates[0] {
                    if *sob == 1 {
                        if *target == 0 || !target.is_multiple_of(24) {
                            return Err(format!("dispatch {idx}: invalid TPC SOB target {target}"));
                        }
                        let sig_idx = (*target / 24 - 1) as usize;
                        let snap = tpc_signals.get(sig_idx).ok_or_else(|| {
                            format!("dispatch {idx}: MME waits for unsignalled TPC SOB {target}")
                        })?;
                        or_into(&mut done[0], snap);
                    } else {
                        if *target == 0 || !target.is_multiple_of(2) {
                            return Err(format!("dispatch {idx}: invalid MME SOB target {target}"));
                        }
                        let sig_idx = (*target / 2 - 1) as usize;
                        let snap = mme_signals.get(sig_idx).ok_or_else(|| {
                            format!("dispatch {idx}: MME waits for unsignalled MME SOB {target}")
                        })?;
                        or_into(&mut done[0], snap);
                    }
                }

                // Decode dynamic MME contexts using the existing audited replayer.
                let replay = replay_mme_contexts(&dyn_words)
                    .map_err(|e| format!("dispatch {idx}: replay_mme_contexts: {e}"))?;
                for src in replay.sources {
                    sequence[0].push(read_u32s(d, ctx_base + u64::from(src), 9)?);
                }
            } else {
                // Static ECB WD 0 on TPC: check broadcast `CPU_INDEX_ALL` and leading qman_fence3.
                let st_addr = ecb_base + u64::from(dc) * 256;
                let st_words = read_u32s(d, st_addr, sc as usize * 64)?;
                let mut p = 1usize;
                while st_words[p] & 0xf == 1 {
                    p += 1 + (st_words[p] >> 9) as usize;
                }
                if st_words[p] & 0xf != 5 {
                    return Err(format!("dispatch {idx}: TPC missing STATIC_DESC_V2"));
                }
                let cpu_idx = (st_words[p] >> 8) & 0xff;
                if cpu_idx != 0xfe {
                    return Err(format!(
                        "dispatch {idx}: TPC WD 0 static desc not broadcast ALL ({cpu_idx:#x})"
                    ));
                }
                let prog_off = u64::from(st_words[p + 1]);
                let lead = read_u32s(d, job.program + prog_off, 2)?;
                if lead == qman_fence3() {
                    let snap = relayed.take().ok_or_else(|| {
                        format!("dispatch {idx}: TPC qman_fence3 without prior TpcRelay")
                    })?;
                    or_into(&mut done[1], &snap);
                }

                // Independent FIFO replay of TPC dynamic ECB context loads.
                let mut slots: [Option<Vec<u32>>; 8] = Default::default();
                let mut pending = std::collections::VecDeque::new();
                let mut pos = 2usize;
                while pos < dyn_words.len() {
                    let cmd = dyn_words[pos];
                    match cmd & 0xf {
                        1 => {
                            pos += 1 + (cmd >> 9) as usize;
                        }
                        3 => {
                            let bytes = (cmd >> 8) & 0x3ff;
                            let dst = (cmd >> 18) & 0x3fff;
                            if bytes != 88 || dst % 88 != 0 {
                                return Err(format!("dispatch {idx}: bad TPC SCHED_DMA"));
                            }
                            let slot = (dst / 88) as usize;
                            let src = dyn_words[pos + 1];
                            if slots[slot]
                                .replace(read_u32s(d, ctx_base + u64::from(src), 22)?)
                                .is_some()
                            {
                                return Err(format!("dispatch {idx}: TPC slot {slot} overwritten"));
                            }
                            pending.push_back(slot);
                            pos += 2;
                        }
                        2 => {
                            if (cmd >> 5) & 7 != 1 {
                                return Err(format!("dispatch {idx}: TPC WD dma_completion != 1"));
                            }
                            let slot = ((cmd >> 11) & 7) as usize;
                            if pending.pop_front() != Some(slot) {
                                return Err(format!("dispatch {idx}: TPC FIFO mismatch"));
                            }
                            let wd = slots[slot]
                                .take()
                                .ok_or_else(|| format!("dispatch {idx}: empty TPC slot {slot}"))?;
                            sequence[1].push(wd);
                            pos += 1;
                        }
                        other => return Err(format!("dispatch {idx}: bad TPC ECB opcode {other}")),
                    }
                }
                if !pending.is_empty() {
                    return Err(format!("dispatch {idx}: unretired TPC SCHED_DMA"));
                }
            }
        }

        // Virtual SOB replay across MME and TPC lanes in this dispatch.
        let mut waited = done.clone();
        let mut target = [[0u32; 2]; 2];
        let mut complete: [Vec<Vec<bool>>; 2] = [Vec::new(), Vec::new()];
        let mut wd_cursor = [0usize; 2];
        let mut tpc_emit = 0u32;
        let mut phys_tpc_sob = [0u32; 32];
        let mut phys_tpc_last: [Option<usize>; 32] = [None; 32];

        for (local_i, &id) in ids.iter().enumerate() {
            let g = usize::from(matches!(nodes[id].op, Operation::Tpc(_)));
            let (phys_wds, sig_wds, finishes_node) = match &nodes[id].op {
                Operation::Tpc(_) => (1usize, 1usize, true),
                Operation::Reduction(_) => (2, 1, true),
                Operation::CompactMme(t) => (t.slots() as usize, t.slots() as usize, true),
                Operation::Gemm(gm) => {
                    let total = gm.tile_count() as usize;
                    let start = if local_i == 0 { first_tile as usize } else { 0 };
                    let count = (total - start).min(64);
                    (count, count, start + count == total)
                }
                Operation::Fp32(gm) => {
                    let total = gm.tile_count() as usize;
                    let start = if local_i == 0 { first_tile as usize } else { 0 };
                    let count = (total - start).min(64);
                    (count, count, start + count == total)
                }
                Operation::DenseF32(gm) => {
                    let total = gm.tile_count() as usize;
                    let start = if local_i == 0 { first_tile as usize } else { 0 };
                    let count = (total - start).min(64);
                    (count, count, start + count == total)
                }
                Operation::Edma(_) => return Err("unexpected eDMA op".into()),
                Operation::ExternalSignal(_) | Operation::ExternalWait(_) => {
                    return Err("unexpected external exchange op".into());
                }
            };
            if wd_cursor[g] + phys_wds > sequence[g].len() {
                return Err(format!(
                    "dispatch {idx}: node {id} needs {phys_wds} WDs, only {} left",
                    sequence[g].len() - wd_cursor[g]
                ));
            }
            let wds = &sequence[g][wd_cursor[g]..wd_cursor[g] + phys_wds];
            wd_cursor[g] += phys_wds;

            // Apply virtual waits from WD 0 (and verify later WDs carry no wait).
            for (part, wd) in wds.iter().enumerate() {
                let (mask, delta) = if g == 0 {
                    let sig_inc = (wd[1] >> 8) & 0xffff;
                    let want_sig = if matches!(nodes[id].op, Operation::Reduction(_)) && part == 0 {
                        0
                    } else {
                        1
                    };
                    if sig_inc != want_sig {
                        return Err(format!(
                            "dispatch {idx} node {id} part {part}: unexpected MME sig_inc {sig_inc}"
                        ));
                    }
                    (wd[1] >> 24, wd[2])
                } else {
                    let emit_inc = wd[16] >> 16;
                    let want_inc = if complete[1].is_empty() { 32 } else { 1 };
                    if wd[16] & 0xffff != 0 || emit_inc != want_inc {
                        return Err(format!(
                            "dispatch {idx} node {id}: bad TPC emit_inc {emit_inc}"
                        ));
                    }
                    tpc_emit += emit_inc;
                    if tpc_emit & 0x8000 != 0 || tpc_emit & 0x7fe0 == 0 {
                        return Err(format!("dispatch {idx} node {id}: invalid TPC virt SOB"));
                    }
                    (wd[15] >> 16, wd[17])
                };
                if mask > 3 {
                    return Err(format!("dispatch {idx} node {id}: invalid wait mask {mask}"));
                }
                if part > 0 && (mask != 0 || delta != 0) {
                    return Err(format!(
                        "dispatch {idx} node {id} part {part}: unexpected wait on tail WD"
                    ));
                }
                for bit in 0..2 {
                    let p = 1 - bit; // bit 0 = TPC (p=1), bit 1 = MME (p=0)
                    let inc = (delta >> (bit * 16)) & 0xffff;
                    if (inc > 0) != ((mask & (1 << bit)) != 0) {
                        return Err(format!(
                            "dispatch {idx} node {id}: wait mask {mask} disagrees with delta {delta:#x}"
                        ));
                    }
                    if inc != 0 {
                        target[g][p] += inc;
                        let raw = target[g][p];
                        let sig_index = if p == 1 {
                            if raw & 0x8000 != 0 {
                                return Err(format!("dispatch {idx} node {id}: TPC cycle bit set"));
                            }
                            let sob_off = (raw & 0x1f) as usize;
                            let thr_units = ((raw & 0x7fe0) >> 5) as usize;
                            if thr_units == 0 {
                                return Err(format!("dispatch {idx} node {id}: TPC thr_units == 0"));
                            }
                            (thr_units - 1) * 32 + sob_off
                        } else {
                            if !(1..=0x1fff).contains(&raw) {
                                return Err(format!("dispatch {idx} node {id}: bad MME target {raw}"));
                            }
                            raw as usize - 1
                        };
                        let snap = complete[p].get(sig_index).ok_or_else(|| {
                            format!(
                                "dispatch {idx} node {id}: waits on future virtual signal p={p} idx={sig_index} (have {})",
                                complete[p].len()
                            )
                        })?;
                        or_into(&mut waited[g], snap);
                    }
                }
            }

            // Check TPC physical 32-SOB wraparound safety.
            if g == 1 {
                let sob_off = (tpc_emit & 0x1f) as usize;
                let expected_thr = ((tpc_emit & 0x7fe0) >> 5) * 32;
                if let Some(prev) = phys_tpc_last[sob_off] {
                    if !waited[1][prev] {
                        return Err(format!(
                            "dispatch {idx} node {id}: TPC reused physical SOB {sob_off} before {prev}"
                        ));
                    }
                }
                phys_tpc_sob[sob_off] += 32;
                if phys_tpc_sob[sob_off] != expected_thr {
                    return Err(format!("dispatch {idx} node {id}: TPC SOB threshold drift"));
                }
                phys_tpc_last[sob_off] = Some(id);
            }

            // Check all declared dependencies on the first tile of the node.
            if local_i > 0 || first_tile == 0 {
                for &parent in &nodes[id].after {
                    if !waited[g][parent] {
                        return Err(format!(
                            "dispatch {idx}: missing wait for edge {parent} -> {id}"
                        ));
                    }
                }

                // Direct rewrite-safety proof on every write overlapping a reuse span:
                // EVERY earlier reader (including Compact trains) and earlier writer of
                // those bytes must ALREADY be proven complete in `waited[g]`!
                for acc in &node_accesses[id] {
                    if acc.write && reuse.iter().any(|r| r.overlaps(acc.span)) {
                        for &(prev_id, prev_span, prev_write) in &live_reused {
                            if prev_span.overlaps(acc.span) && !waited[g][prev_id] {
                                let kind = if prev_write { "writer" } else { "reader" };
                                return Err(format!(
                                    "dispatch {idx}: rewrite node {id} starts before prior {kind} {prev_id} has signalled"
                                ));
                            }
                        }
                    }
                }
            }

            // Advance virtual signal ordinals. Only the FINAL physical signal of
            // a multi-slot Compact train or multi-tile product marks `id` complete!
            or_into(&mut done[g], &waited[g]);
            for s in 0..sig_wds {
                let is_last = s + 1 == sig_wds && finishes_node;
                if is_last {
                    if all_finished[id] {
                        return Err(format!("node {id} finished twice"));
                    }
                    all_finished[id] = true;
                    done[g][id] = true;
                }
                complete[g].push(done[g].clone());
            }

            // Update live views in reused spans once this node completes.
            if finishes_node {
                for acc in &node_accesses[id] {
                    if acc.write && reuse.iter().any(|r| r.overlaps(acc.span)) {
                        live_reused.retain(|&(_, old_span, _)| !old_span.overlaps(acc.span));
                    }
                }
                for acc in &node_accesses[id] {
                    if reuse.iter().any(|r| r.overlaps(acc.span)) {
                        live_reused.push((id, acc.span, acc.write));
                    }
                }
            }
        }
        if wd_cursor[0] != sequence[0].len() || wd_cursor[1] != sequence[1].len() {
            return Err(format!(
                "dispatch {idx}: leftover WDs mme={}/{} tpc={}/{}",
                wd_cursor[0],
                sequence[0].len(),
                wd_cursor[1],
                sequence[1].len()
            ));
        }
    }

    if !all_finished.iter().all(|&v| v) {
        return Err("not all nodes completed".into());
    }
    if relayed.is_some() {
        return Err("unconsumed trailing TpcRelay".into());
    }
    Ok(())
}

/// Fixture holding disjoint HBM, route/table, code, and two alternating SRAM banks.
struct ReuseFixture {
    table_pool: Span,
    routes: Span,
    code: Span,
    bank: [Span; 2],
    src_a: Span,
    src_b_hbm: Span,
    src_tpc: Span,
    k_add: Authenticated<'static>,
    next_out: u64,
    out_arena: Span,
}

impl ReuseFixture {
    fn new(bank_bytes: u64, out_bytes: u64, route_words: u64) -> Self {
        let mut hbm = Arena::hbm(BASE + (16 << 20), 256 << 20).unwrap();
        let table_pool = hbm.persistent(512 << 10, 4096).unwrap();
        let route_bytes = (route_words * COMPACT_SLOT_BYTES as u64).next_multiple_of(4096);
        let routes = hbm.persistent(route_bytes, 4096).unwrap();
        let code = hbm.persistent(65536, 65536).unwrap();
        let src_a = hbm.persistent(4 << 20, 4096).unwrap();
        let src_b_hbm = hbm.persistent(4 << 20, 4096).unwrap();
        let src_tpc = hbm.persistent(bank_bytes.next_multiple_of(4096), 4096).unwrap();
        let out_arena = hbm.persistent(out_bytes.next_multiple_of(4096), 4096).unwrap();

        let mut sram = Arena::sram(SRAM_BYTES).unwrap();
        let bank0 = sram.persistent(bank_bytes, 4096).unwrap();
        let bank1 = sram.persistent(bank_bytes, 4096).unwrap();

        Self {
            table_pool,
            routes,
            code,
            bank: [bank0, bank1],
            src_a,
            src_b_hbm,
            src_tpc,
            k_add: kernel(&[0; 32]),
            next_out: 0,
            out_arena,
        }
    }

    fn buffers(&self) -> Vec<Span> {
        vec![
            self.routes,
            self.src_a,
            self.src_b_hbm,
            self.src_tpc,
            self.out_arena,
            self.bank[0],
            self.bank[1],
        ]
    }

    fn alloc_out(&mut self, bytes: u64) -> Span {
        let aligned = self.next_out.next_multiple_of(128);
        let span = self.out_arena.subspan(aligned, bytes).unwrap();
        self.next_out = aligned + bytes;
        span
    }

    fn owner(&self, depth: u32, caps: u32) -> CompactOwner {
        CompactOwner {
            table: self.table_pool,
            depth,
            caps,
        }
    }

    fn tpc_write(&self, src: Span, dst: Span, cache: Cache) -> Operation {
        assert_eq!(src.bytes(), dst.bytes());
        assert_eq!(src.bytes() % 256, 0);
        let rows = (src.bytes() / 256) as u32;
        let mut owned = self.buffers();
        owned.push(self.code);
        Operation::Tpc(
            self.k_add
                .launch(
                    &owned,
                    self.code,
                    &[
                        Tensor::dense(src, &[128, rows]).unwrap(),
                        Tensor::dense(dst, &[128, rows]).unwrap(),
                    ],
                    &[0x4000],
                    IndexSpace {
                        base: [0; 5],
                        grid: [1, rows, 1, 1, 1],
                        box_size: [1, rows.div_ceil(24), 1, 1, 1],
                        first_tpc: 0,
                    },
                    cache,
                )
                .unwrap(),
        )
    }

    /// Compact train reading B from `bank` (SRAM or HBM), writing C in HBM.
    fn compact_sram_b(
        &mut self,
        slots: u32,
        rows: u32,
        [k, n]: [u32; 2],
        count: u32,
        bank: Span,
        route_word_offset: u64,
    ) -> Operation {
        let a_bytes = u64::from(slots) * u64::from(rows) * u64::from(k) * 2;
        let c_bytes = u64::from(slots) * u64::from(rows) * u64::from(n) * 2;
        let stride = k * n * 2;
        let a = self.src_a.subspan(0, a_bytes).unwrap();
        let c = self.alloc_out(c_bytes);
        let routes = self
            .routes
            .subspan(
                route_word_offset * COMPACT_SLOT_BYTES as u64,
                u64::from(slots) * COMPACT_SLOT_BYTES as u64,
            )
            .unwrap();
        let train = CompactTrain::with_layout(
            k,
            n,
            rows,
            slots,
            &[(slots, Input::Bf16)],
            a,
            bank,
            count,
            stride,
            c,
            routes,
            BLayout::Kn,
            [k, n, n],
        )
        .unwrap();
        Operation::CompactMme(train)
    }

    /// Compact train reading A from `bank` (SRAM) and B from HBM (`CAP_ALL` image).
    fn compact_sram_a(
        &mut self,
        slots: u32,
        rows: u32,
        k: u32,
        n: u32,
        bank: Span,
        route_word_offset: u64,
    ) -> Operation {
        let a_bytes = u64::from(slots) * u64::from(rows) * u64::from(k) * 2;
        let b_bytes = u64::from(k) * u64::from(n) * 2;
        let c_bytes = u64::from(slots) * u64::from(rows) * u64::from(n) * 2;
        let a = bank.subspan(0, a_bytes).unwrap();
        let b = self.src_b_hbm.subspan(0, b_bytes).unwrap();
        let c = self.alloc_out(c_bytes);
        let routes = self
            .routes
            .subspan(
                route_word_offset * COMPACT_SLOT_BYTES as u64,
                u64::from(slots) * COMPACT_SLOT_BYTES as u64,
            )
            .unwrap();
        let train = CompactTrain::packed(
            k,
            n,
            rows,
            slots,
            &[(slots, Input::Bf16)],
            a,
            b,
            1,
            c,
            routes,
        )
        .unwrap();
        Operation::CompactMme(train)
    }

    /// Stock BF16 GEMM reading B from `bank` (SRAM) and writing C in HBM.
    fn stock_gemm_b(&mut self, m: u32, k: u32, n: u32, bank: Span) -> Operation {
        let a_bytes = u64::from(m) * u64::from(k) * 2;
        let b_bytes = u64::from(k) * u64::from(n) * 2;
        let c_bytes = u64::from(m) * u64::from(n) * 2;
        let a = self.src_a.subspan(0, a_bytes).unwrap();
        let b = bank.subspan(0, b_bytes).unwrap();
        let c = self.alloc_out(c_bytes);
        Operation::Gemm(
            Gemm::bf16(
                m,
                k,
                n,
                Bf16Matrix::new(a.address(), a_bytes, k),
                Bf16Matrix::new(b.address(), b_bytes, n),
                Bf16Matrix::new(c.address(), c_bytes, n),
            )
            .unwrap(),
        )
    }

    /// Stock FP32 GEMM reading B from `bank` (SRAM) and writing FP32 C in HBM.
    fn stock_fp32_b(&mut self, m: u32, k: u32, n: u32, bank: Span) -> Operation {
        let a_bytes = u64::from(m) * u64::from(k) * 2;
        let b_bytes = u64::from(k) * u64::from(n) * 2;
        let c_bytes = u64::from(m) * u64::from(n) * 4;
        let a = self.src_a.subspan(0, a_bytes).unwrap();
        let b = bank.subspan(0, b_bytes).unwrap();
        let c = self.alloc_out(c_bytes);
        Operation::Fp32(
            Fp32Gemm::new(
                m,
                k,
                n,
                BLayout::Kn,
                Bf16Matrix::new(a.address(), a_bytes, k),
                Bf16Matrix::new(b.address(), b_bytes, n),
                Fp32Matrix::new(c.address(), c_bytes, n),
            )
            .unwrap(),
        )
    }

    /// Build `rounds` alternating bank rounds:
    /// TPC writes `bank[r % 2]`, then `trains_per_round` Compact trains (plus
    /// optional stock GEMM/FP32 product on selected rounds) read `bank[r % 2]`.
    /// Each rewrite explicitly lists all readers from round `r - 2` in `after`.
    fn alternating_rounds(
        &mut self,
        rounds: usize,
        trains_per_round: usize,
        slots: u32,
        include_stock: bool,
        sram_a_mode: bool,
    ) -> Vec<Node> {
        let (k, n, rows, count) = if sram_a_mode {
            (64, 64, 4, 1)
        } else {
            (64, 64, 4, 2)
        };
        let mut nodes = Vec::new();
        let mut bank_readers: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        let mut wd_cursor = 0u64;
        let mut first_tpc = true;

        for r in 0..rounds {
            let b = r % 2;
            let cache = if first_tpc {
                first_tpc = false;
                Cache::Prefetch
            } else {
                Cache::Resident
            };
            // Explicit WAR edges from every reader of bank `b` in round `r - 2`.
            let after_war = std::mem::take(&mut bank_readers[b]);
            let src = self.src_tpc.subspan(0, self.bank[b].bytes()).unwrap();
            let tpc_id = nodes.len();
            nodes.push(Node {
                op: self.tpc_write(src, self.bank[b], cache),
                after: after_war,
            });
            let _ = tpc_id;

            for _ in 0..trains_per_round {
                let op = if sram_a_mode {
                    self.compact_sram_a(slots, rows, k, n, self.bank[b], wd_cursor)
                } else {
                    self.compact_sram_b(slots, rows, [k, n], count, self.bank[b], wd_cursor)
                };
                let id = nodes.len();
                nodes.push(Node { op, after: vec![] });
                bank_readers[b].push(id);
                wd_cursor += u64::from(slots);
            }

            if include_stock && r % 3 == 1 {
                let op = if sram_a_mode {
                    let a_bytes = 16 * 64 * 2;
                    let b_bytes = 64 * 64 * 2;
                    let c_bytes = 16 * 64 * 2;
                    let a = self.bank[b].subspan(0, a_bytes).unwrap();
                    let bm = self.src_b_hbm.subspan(0, b_bytes).unwrap();
                    let c = self.alloc_out(c_bytes);
                    Operation::Gemm(
                        Gemm::bf16(
                            16,
                            64,
                            64,
                            Bf16Matrix::new(a.address(), a_bytes, 64),
                            Bf16Matrix::new(bm.address(), b_bytes, 64),
                            Bf16Matrix::new(c.address(), c_bytes, 64),
                        )
                        .unwrap(),
                    )
                } else if r % 2 == 0 {
                    self.stock_gemm_b(64, 64, 64, self.bank[b])
                } else {
                    self.stock_fp32_b(64, 64, 64, self.bank[b])
                };
                let tiles = match &op {
                    Operation::Gemm(g) => u64::from(g.tile_count()),
                    Operation::Fp32(g) => u64::from(g.tile_count()),
                    _ => 0,
                };
                let id = nodes.len();
                nodes.push(Node { op, after: vec![] });
                bank_readers[b].push(id);
                wd_cursor += tiles;
            }
        }
        nodes
    }

    fn compile_tiled_routed(&self, nodes: &[Node], reuse: &[Span], depth: u32, caps: u32) -> Result<Dag> {
        let buffers = self.buffers();
        let kernels = [(self.code, &self.k_add)];
        Dag::new_tiled_mixed_routed_reusing(
            nodes,
            &buffers,
            reuse,
            commands(),
            &kernels,
            &pool(),
            self.owner(depth, caps),
        )
    }
}

#[test]
fn two_sram_banks_alternate_across_many_rounds_with_compact_and_stock() {
    // 1. 10 and 14 rounds, single train and multiple trains per round, with
    //    and without interleaved stock MME products (Gemm + Fp32Gemm), reading
    //    B from two alternating SRAM banks (`sram-b` image caps).
    for (rounds, trains_per_round, slots, include_stock) in [
        (10, 1, 4, false),
        (12, 1, 8, false),
        (10, 2, 4, false),
        (10, 3, 2, false),
        (12, 2, 4, true),
        (16, 1, 5, true),
    ] {
        let bank_bytes = 2 * 64 * 64 * 2; // 16 KiB per bank
        let mut fx = ReuseFixture::new(bank_bytes, 16 << 20, 1024);
        let raw = fx.alternating_rounds(rounds, trains_per_round, slots, include_stock, false);
        let buffers = fx.buffers();
        let reuse = fx.bank;
        let nodes = Dag::with_tiled_reuse(raw, &buffers, &reuse).unwrap();

        // Refused without reuse declaration!
        assert_eq!(
            fx.compile_tiled_routed(&nodes, &[], 128, SRAM_B_CAPS).err(),
            Some(PacketError::Address)
        );

        let d = fx
            .compile_tiled_routed(&nodes, &reuse, 128, SRAM_B_CAPS)
            .unwrap();
        assert!(d.uses_compact_mme());
        check_registers(&d, &nodes, &[]);
        replay_waits_and_rewrites(&d, &nodes, &buffers, &reuse, &pool())
            .unwrap_or_else(|e| panic!("rounds={rounds} trains={trains_per_round}: {e}"));

        // Also check MixedThroughput (`prepare_mixed_pipeline_reusing` policy).
        let bindings = [KernelBinding::from_authenticated(fx.code, &fx.k_add)];
        let d_mixed = Dag::compile(
            &GraphNodes::plain(&nodes).reusing(&reuse),
            &buffers,
            commands(),
            &bindings,
            &pool(),
            None,
            Signaling::Fused {
                table: Some(fx.table_pool),
                depth: 128,
                policy: Fusion::MixedThroughput,
            },
        )
        .unwrap();
        check_registers(&d_mixed, &nodes, &[]);
        replay_waits_and_rewrites(&d_mixed, &nodes, &buffers, &reuse, &pool()).unwrap();
    }

    // 2. 12 rounds reading A from two alternating SRAM banks with HBM B
    //    (compatible with `dca3b856` / `CAP_ALL` without `CAP_COMPACT_SRAM_B`).
    let bank_bytes = 4 * 4 * 64 * 2; // 4 slots * 4 rows * 64 K * 2 B = 2048 B
    let mut fx = ReuseFixture::new(bank_bytes, 8 << 20, 512);
    let raw = fx.alternating_rounds(12, 2, 4, true, true);
    let buffers = fx.buffers();
    let reuse = fx.bank;
    let nodes = Dag::with_tiled_reuse(raw, &buffers, &reuse).unwrap();
    let d = fx.compile_tiled_routed(&nodes, &reuse, 128, CAP_ALL).unwrap();
    check_registers(&d, &nodes, &[]);
    replay_waits_and_rewrites(&d, &nodes, &buffers, &reuse, &pool()).unwrap();

    // 3. Multi-tile stock MME product (tile_count > 1) reading a reused SRAM bank
    //    interleaved with Compact trains across 10 alternating rounds.
    let wide_bank = 64 * 8192 * 2; // 1 MiB per bank (holds 2-tile 64x64x8192 B or count=2 Compact B)
    let mut fx_w = ReuseFixture::new(wide_bank, 32 << 20, 512);
    let mut wide_nodes = Vec::new();
    let mut readers: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
    let mut cursor = 0u64;
    for r in 0..10usize {
        let b = r % 2;
        let cache = if r == 0 {
            Cache::Prefetch
        } else {
            Cache::Resident
        };
        let src = fx_w.src_tpc.subspan(0, wide_bank).unwrap();
        wide_nodes.push(Node {
            op: fx_w.tpc_write(src, fx_w.bank[b], cache),
            after: std::mem::take(&mut readers[b]),
        });
        let tr = fx_w.compact_sram_b(4, 4, [64, 64], 2, fx_w.bank[b], cursor);
        let tr_id = wide_nodes.len();
        wide_nodes.push(Node {
            op: tr,
            after: vec![],
        });
        readers[b].push(tr_id);
        cursor += 4;
        if r % 2 == 0 {
            let g_op = fx_w.stock_gemm_b(4, 64, 8192, fx_w.bank[b]);
            let Operation::Gemm(g) = &g_op else {
                unreachable!();
            };
            assert!(g.tile_count() >= 2, "expected multi-tile stock GEMM");
            let tiles = u64::from(g.tile_count());
            let g_id = wide_nodes.len();
            wide_nodes.push(Node {
                op: g_op,
                after: vec![],
            });
            readers[b].push(g_id);
            cursor += tiles;
        }
    }
    let buf_w = fx_w.buffers();
    let reuse_w = fx_w.bank;
    let wide_nodes = Dag::with_tiled_reuse(wide_nodes, &buf_w, &reuse_w).unwrap();
    let d_w = fx_w
        .compile_tiled_routed(&wide_nodes, &reuse_w, 128, SRAM_B_CAPS)
        .unwrap();
    check_registers(&d_w, &wide_nodes, &[]);
    replay_waits_and_rewrites(&d_w, &wide_nodes, &buf_w, &reuse_w, &pool()).unwrap();
}

#[test]
fn refuses_missing_edge_partial_rewrite_foreign_span_non_ancestor_self_read_and_routed_in_span() {
    let bank_bytes = 2 * 64 * 64 * 2; // 16 KiB
    let mut fx = ReuseFixture::new(bank_bytes, 8 << 20, 256);
    let buffers = fx.buffers();
    let reuse = fx.bank;

    // 1. Missing WAR edge before rewrite.
    let mut missing = fx.alternating_rounds(4, 1, 4, false, false);
    // Round 2 (node 4) rewrites bank 0 and had `after = [1]`; remove it.
    missing[4].after.clear();
    assert_eq!(
        Dag::with_tiled_reuse(missing.clone(), &buffers, &reuse).err(),
        Some(PacketError::Address)
    );
    // Even if we add data edges manually and only omit the WAR edge:
    missing[1].after = vec![0];
    missing[3].after = vec![2];
    missing[5].after = vec![4];
    missing[7].after = vec![6];
    assert_eq!(
        fx.compile_tiled_routed(&missing, &reuse, 128, SRAM_B_CAPS)
            .err(),
        Some(PacketError::Address)
    );

    // 2. Partial rewrite: rewrite covers only half of bank 0 read by train 1.
    let mut fx_p = ReuseFixture::new(bank_bytes, 8 << 20, 256);
    let mut partial = fx_p.alternating_rounds(4, 1, 4, false, false);
    let half_src = fx_p.src_tpc.subspan(0, bank_bytes / 2).unwrap();
    let half_dst = fx_p.bank[0].subspan(0, bank_bytes / 2).unwrap();
    partial[4].op = fx_p.tpc_write(half_src, half_dst, Cache::Resident);
    assert_eq!(
        Dag::with_tiled_reuse(partial.clone(), &fx_p.buffers(), &fx_p.bank).err(),
        Some(PacketError::Address)
    );
    let mut partial_manual = partial;
    partial_manual[1].after = vec![0];
    partial_manual[3].after = vec![2];
    partial_manual[5].after = vec![4];
    partial_manual[7].after = vec![6];
    assert_eq!(
        fx_p.compile_tiled_routed(&partial_manual, &fx_p.bank, 128, SRAM_B_CAPS)
            .err(),
        Some(PacketError::Address)
    );

    // 3. Foreign reuse span (outside owned buffers).
    let foreign = span(512 << 20, 16384);
    let valid_raw = fx.alternating_rounds(4, 1, 4, false, false);
    assert_eq!(
        Dag::with_tiled_reuse(valid_raw.clone(), &buffers, &[foreign]).err(),
        Some(PacketError::Address)
    );
    let valid_nodes = Dag::with_tiled_reuse(valid_raw, &buffers, &reuse).unwrap();
    assert_eq!(
        fx.compile_tiled_routed(&valid_nodes, &[fx.bank[0], fx.bank[1], foreign], 128, SRAM_B_CAPS)
            .err(),
        Some(PacketError::Address)
    );

    // 4. Reader that is not an ancestor (two trains read bank 0; rewrite waits only for first).
    let mut fx_na = ReuseFixture::new(bank_bytes, 8 << 20, 256);
    let mut non_anc = fx_na.alternating_rounds(3, 2, 4, false, false);
    // Round 0: TPC 0 writes bank 0; trains 1 and 2 read bank 0.
    // Round 1: TPC 3 writes bank 1; trains 4 and 5 read bank 1.
    // Round 2: TPC 6 rewrites bank 0 with `after = [1, 2]`; drop `2`!
    assert_eq!(non_anc[6].after, vec![1, 2]);
    non_anc[6].after = vec![1];
    assert_eq!(
        Dag::with_tiled_reuse(non_anc.clone(), &fx_na.buffers(), &fx_na.bank).err(),
        Some(PacketError::Address)
    );
    non_anc[1].after = vec![0];
    non_anc[2].after = vec![0];
    non_anc[4].after = vec![3];
    non_anc[5].after = vec![3];
    non_anc[7].after = vec![6];
    non_anc[8].after = vec![6];
    assert_eq!(
        fx_na
            .compile_tiled_routed(&non_anc, &fx_na.bank, 128, SRAM_B_CAPS)
            .err(),
        Some(PacketError::Address)
    );

    // 5. Rewrite that reads its own bytes (rejected at builder level AND directly in check_reuse).
    let rows = (bank_bytes / 256) as u32;
    let mut owned = buffers.clone();
    owned.push(fx.code);
    assert!(
        fx.k_add
            .launch(
                &owned,
                fx.code,
                &[
                    Tensor::dense(fx.bank[0], &[128, rows]).unwrap(),
                    Tensor::dense(fx.bank[0], &[128, rows]).unwrap(),
                ],
                &[0x4000],
                IndexSpace {
                    base: [0; 5],
                    grid: [1, rows, 1, 1, 1],
                    box_size: [1, rows.div_ceil(24), 1, 1, 1],
                    first_tpc: 0,
                },
                Cache::Prefetch,
            )
            .is_err()
    );
    assert!(
        Gemm::bf16(
            64,
            64,
            64,
            Bf16Matrix::new(fx.bank[0].address(), 8192, 64),
            Bf16Matrix::new(fx.src_b_hbm.address(), 8192, 64),
            Bf16Matrix::new(fx.bank[0].address(), 8192, 64),
        )
        .is_err()
    );
    // Direct defense-in-depth unit check on `validate::check_reuse`.
    let read_self = Access {
        span: fx.bank[0],
        write: false,
        kind: Element::Bf16,
        dense: true,
        axes: vec![(8192, 1)],
        raw_bytes: false,
    };
    let write_self = Access {
        write: true,
        ..read_self.clone()
    };
    assert_eq!(
        validate::check_reuse_of(
            &write_self,
            &[read_self.clone(), write_self.clone()],
            &[true],
            &[(0, read_self)],
            &[fx.bank[0]],
        ),
        Err(PacketError::Address)
    );

    // 6. Routed product in a reused span — every variant must fail with PacketError::RoutedReuse!
    // 6a. CompactTrain::from_fp32 reading A, reading B, or writing C in a reused span.
    let mut fx_r = ReuseFixture::new(64 * 128 * 4, 8 << 20, 256); // 32 KiB per bank
    let fp32_a_sram = fx_r.bank[0].subspan(0, 64 * 64 * 2).unwrap();
    let fp32_b_sram = fx_r.bank[0].subspan(0, 128 * 64 * 2).unwrap();
    let fp32_c_sram = fx_r.bank[0].subspan(0, 64 * 128 * 4).unwrap();
    let fp32_a_hbm = fx_r.src_a.subspan(0, 64 * 64 * 2).unwrap();
    let fp32_b_hbm = fx_r.src_b_hbm.subspan(0, 128 * 64 * 2).unwrap();
    let fp32_c_hbm = fx_r.alloc_out(64 * 128 * 4);
    for (a_s, b_s, c_s, label) in [
        (fp32_a_sram, fp32_b_hbm, fp32_c_hbm, "from_fp32 A in reuse"),
        (fp32_a_hbm, fp32_b_sram, fp32_c_hbm, "from_fp32 B in reuse"),
        (fp32_a_hbm, fp32_b_hbm, fp32_c_sram, "from_fp32 C in reuse"),
    ] {
        let g = Fp32Gemm::new(
            64,
            64,
            128,
            BLayout::Nk,
            Bf16Matrix::new(a_s.address(), a_s.bytes(), 64),
            Bf16Matrix::new(b_s.address(), b_s.bytes(), 64),
            Fp32Matrix::new(c_s.address(), c_s.bytes(), 128),
        )
        .unwrap();
        let r_span = fx_r
            .routes
            .subspan(0, u64::from(g.tile_count()) * COMPACT_SLOT_BYTES as u64)
            .unwrap();
        let tr = CompactTrain::from_fp32(g, r_span).unwrap();
        let nodes = vec![Node {
            op: Operation::CompactMme(tr),
            after: vec![],
        }];
        let e1 = Dag::with_tiled_reuse(nodes.clone(), &fx_r.buffers(), &[fx_r.bank[0]])
            .err()
            .unwrap();
        assert_eq!(e1, PacketError::RoutedReuse, "{label}");
        assert!(e1.to_string().contains("reused span"), "{e1}");
        let e2 = fx_r
            .compile_tiled_routed(&nodes, &[fx_r.bank[0]], 128, SRAM_B_CAPS)
            .err()
            .unwrap();
        assert_eq!(e2, PacketError::RoutedReuse, "{label}");
    }

    // 6b. CompactTrain::with_layout writing C into a reused span.
    let c_in_reuse = CompactTrain::with_layout(
        64,
        64,
        4,
        4,
        &[(4, Input::Bf16)],
        fx_r.src_a.subspan(0, 4 * 4 * 64 * 2).unwrap(),
        fx_r.src_b_hbm.subspan(0, 64 * 64 * 2).unwrap(),
        1,
        64 * 64 * 2,
        fx_r.bank[0].subspan(0, 4 * 4 * 64 * 2).unwrap(),
        fx_r.routes.subspan(0, 16).unwrap(),
        BLayout::Kn,
        [64, 64, 64],
    )
    .unwrap();
    let c_nodes = vec![Node {
        op: Operation::CompactMme(c_in_reuse),
        after: vec![],
    }];
    assert_eq!(
        Dag::with_tiled_reuse(c_nodes.clone(), &fx_r.buffers(), &[fx_r.bank[0]]).err(),
        Some(PacketError::RoutedReuse)
    );
    assert_eq!(
        fx_r.compile_tiled_routed(&c_nodes, &[fx_r.bank[0]], 128, SRAM_B_CAPS)
            .err(),
        Some(PacketError::RoutedReuse)
    );

    // 6c. CompactTrain whose `routes` overlaps a reused span.
    let r_in_reuse = CompactTrain::with_layout(
        64,
        64,
        4,
        4,
        &[(4, Input::Bf16)],
        fx_r.src_a.subspan(0, 4 * 4 * 64 * 2).unwrap(),
        fx_r.src_b_hbm.subspan(0, 64 * 64 * 2).unwrap(),
        1,
        64 * 64 * 2,
        fx_r.alloc_out(4 * 4 * 64 * 2),
        fx_r.routes.subspan(0, 16).unwrap(),
        BLayout::Kn,
        [64, 64, 64],
    )
    .unwrap();
    let r_nodes = vec![Node {
        op: Operation::CompactMme(r_in_reuse),
        after: vec![],
    }];
    assert_eq!(
        Dag::with_tiled_reuse(r_nodes.clone(), &fx_r.buffers(), &[fx_r.routes]).err(),
        Some(PacketError::RoutedReuse)
    );
    assert_eq!(
        fx_r.compile_tiled_routed(&r_nodes, &[fx_r.routes], 128, SRAM_B_CAPS)
            .err(),
        Some(PacketError::RoutedReuse)
    );

    // 6d. Interleaved passthrough zero word in `route_span` overlapping a reused span
    //     (even though neither Compact train's own `routes` overlaps that word!).
    let t0 = fx_r.compact_sram_b(4, 4, [64, 64], 1, fx_r.src_b_hbm, 0);
    let mid_stock = fx_r.stock_gemm_b(64, 64, 64, fx_r.src_b_hbm);
    let t1 = fx_r.compact_sram_b(4, 4, [64, 64], 1, fx_r.src_b_hbm, 5);
    let pass_word = fx_r.routes.subspan(16, 4).unwrap();
    let pass_nodes = vec![
        Node { op: t0, after: vec![] },
        Node { op: mid_stock, after: vec![0] },
        Node { op: t1, after: vec![1] },
    ];
    assert_eq!(
        fx_r.compile_tiled_routed(&pass_nodes, &[pass_word], 128, SRAM_B_CAPS)
            .err(),
        Some(PacketError::RoutedReuse)
    );
}

#[test]
fn packet_replay_checker_fails_when_wait_or_edge_is_removed() {
    let bank_bytes = 2 * 64 * 64 * 2;

    // Part A: Intra-batch mutations (single Pipeline dispatch holding 4 rounds x 4-slot trains).
    let mut fx = ReuseFixture::new(bank_bytes, 8 << 20, 256);
    let raw = fx.alternating_rounds(4, 1, 4, false, false);
    let buffers = fx.buffers();
    let reuse = fx.bank;
    let nodes = Dag::with_tiled_reuse(raw, &buffers, &reuse).unwrap();
    let dag = fx
        .compile_tiled_routed(&nodes, &reuse, 128, SRAM_B_CAPS)
        .unwrap();
    // Baseline passes.
    replay_waits_and_rewrites(&dag, &nodes, &buffers, &reuse, &pool()).unwrap();

    // Locate the TPC job of the single Pipeline dispatch (4 TPC nodes: 0, 2, 4, 6;
    // TPC #2 = node 4 rewrites bank 0 after Compact train node 1 [slots 0..4]).
    let Dispatch::Pipeline([_, (tpc_job, _, _)]) = dag.dispatches[0] else {
        panic!("expected single Pipeline dispatch for 4x4-slot rounds");
    };
    let tpc_ctx_base = tpc_job.context.unwrap();
    // TPC #2 (index 2) is at offset 2 * 88 bytes in the context array.
    let wd2_addr = tpc_ctx_base + 2 * 88;
    let wd2_w15 = read_u32s(&dag, wd2_addr + 15 * 4, 1).unwrap()[0];
    let wd2_w17 = read_u32s(&dag, wd2_addr + 17 * 4, 1).unwrap()[0];
    assert_ne!(wd2_w15 & (1 << 17), 0, "TPC #2 must wait on MME virtual SOB");
    assert_eq!(wd2_w17 >> 16, 4, "TPC #2 must wait for all 4 slots of train 1");

    // Mutation 1: Remove the MME virtual wait bit & delta on TPC #2!
    let mut no_wait = fx
        .compile_tiled_routed(&nodes, &reuse, 128, SRAM_B_CAPS)
        .unwrap();
    patch_u32(&mut no_wait, wd2_addr + 15 * 4, wd2_w15 & !(1 << 17));
    patch_u32(&mut no_wait, wd2_addr + 17 * 4, wd2_w17 & 0xffff);
    let err = replay_waits_and_rewrites(&no_wait, &nodes, &buffers, &reuse, &pool())
        .expect_err("checker must fail when intra-batch MME wait is removed");
    assert!(err.contains("missing wait") || err.contains("before prior"), "{err}");

    // Mutation 2: Shorten the MME wait delta from 4 slots to 3 slots (misses slot 3)!
    let mut short_wait = fx
        .compile_tiled_routed(&nodes, &reuse, 128, SRAM_B_CAPS)
        .unwrap();
    patch_u32(
        &mut short_wait,
        wd2_addr + 17 * 4,
        (wd2_w17 & 0xffff) | (3 << 16),
    );
    let err = replay_waits_and_rewrites(&short_wait, &nodes, &buffers, &reuse, &pool())
        .expect_err("checker must fail when wait stops before last slot of Compact train");
    assert!(err.contains("missing wait") || err.contains("before prior"), "{err}");

    // Mutation 3: Remove the WAR edge from `nodes` and also remove the wait from
    // `no_wait` so even without `nodes[4].after` checking, the *reuse span* check
    // itself catches the unprotected rewrite of bank 0!
    let mut nodes_no_war = nodes.clone();
    nodes_no_war[4].after.clear();
    let err = replay_waits_and_rewrites(&no_wait, &nodes_no_war, &buffers, &reuse, &pool())
        .expect_err("checker must catch unprotected rewrite even without graph edge");
    assert!(
        err.contains("rewrite node 4 starts before prior reader 1"),
        "{err}"
    );

    // Part B: Cross-batch mutation (20 rounds x 4-slot trains = 80 MME WDs -> crosses
    // 64-WD list boundary and emits a cross-batch TpcRelay + leading qman_fence3).
    let mut fx_long = ReuseFixture::new(bank_bytes, 16 << 20, 512);
    let raw_long = fx_long.alternating_rounds(20, 1, 4, false, false);
    let buf_long = fx_long.buffers();
    let reuse_long = fx_long.bank;
    let nodes_long = Dag::with_tiled_reuse(raw_long, &buf_long, &reuse_long).unwrap();
    let dag_long = fx_long
        .compile_tiled_routed(&nodes_long, &reuse_long, 128, SRAM_B_CAPS)
        .unwrap();
    replay_waits_and_rewrites(&dag_long, &nodes_long, &buf_long, &reuse_long, &pool()).unwrap();

    // Find the first TPC work job whose WD 0 begins with `qman_fence3()` (cross-list relay wait).
    let mut fence_addr = None;
    for dispatch in &dag_long.dispatches {
        let tpc = match *dispatch {
            Dispatch::Pipeline([_, (t, _, _)]) => Some(t),
            Dispatch::Single(t, _, _) if t.group == Group::Tpc && t.context.is_some() => Some(t),
            _ => None,
        };
        if let Some(job) = tpc {
            if read_u32s(&dag_long, job.program, 2).unwrap() == qman_fence3() {
                fence_addr = Some(job.program);
                break;
            }
        }
    }
    let fence_addr = fence_addr.expect("20-round >64-WD graph must emit a cross-batch TPC fence");
    let mut dropped_fence = fx_long
        .compile_tiled_routed(&nodes_long, &reuse_long, 128, SRAM_B_CAPS)
        .unwrap();
    let nop = qman_nop();
    patch_u32(&mut dropped_fence, fence_addr, nop[0]);
    patch_u32(&mut dropped_fence, fence_addr + 4, nop[1]);
    let err = replay_waits_and_rewrites(
        &dropped_fence,
        &nodes_long,
        &buf_long,
        &reuse_long,
        &pool(),
    )
    .expect_err("checker must fail when cross-batch TPC qman_fence3 is dropped");
    assert!(
        err.contains("missing wait") || err.contains("before prior") || err.contains("TpcRelay"),
        "{err}"
    );
}

#[test]
fn existing_programs_encode_byte_for_byte_identically() {
    let bank_bytes = 2 * 64 * 64 * 2;
    let mut fx = ReuseFixture::new(bank_bytes, 16 << 20, 512);
    let buffers = fx.buffers();

    // 1. Existing write-once Compact + stock + TPC graph (no reuse).
    let mut write_once = Vec::new();
    let mut cursor = 0u64;
    for r in 0..8usize {
        let dst = fx.alloc_out(8192);
        let src = fx.src_tpc.subspan(0, 8192).unwrap();
        let cache = if r == 0 {
            Cache::Prefetch
        } else {
            Cache::Resident
        };
        write_once.push(Node {
            op: fx.tpc_write(src, dst, cache),
            after: vec![],
        });
        let tr = fx.compact_sram_b(4, 4, [64, 64], 1, dst, cursor);
        write_once.push(Node {
            op: tr,
            after: vec![],
        });
        cursor += 4;
        if r % 2 == 1 {
            let gemm = fx.stock_gemm_b(64, 64, 64, dst);
            write_once.push(Node {
                op: gemm,
                after: vec![],
            });
            cursor += 1;
        }
    }
    let kernels = [(fx.code, &fx.k_add)];
    let dep_old = Dag::with_tiled_dependencies(write_once.clone(), &buffers).unwrap();
    let dep_new = Dag::with_tiled_reuse(write_once.clone(), &buffers, &[]).unwrap();
    let dep_unused = Dag::with_tiled_reuse(write_once, &buffers, &[fx.bank[0]]).unwrap();
    for (a, b) in dep_old.iter().zip(&dep_new) {
        assert_eq!(a.after, b.after);
    }
    for (a, b) in dep_old.iter().zip(&dep_unused) {
        assert_eq!(a.after, b.after);
    }

    for depth in [8, 128] {
        let owner = fx.owner(depth, SRAM_B_CAPS);
        let old = Dag::new_tiled_mixed_routed(
            &dep_old, &buffers, commands(), &kernels, &pool(), owner,
        )
        .unwrap();
        let new_empty = Dag::new_tiled_mixed_routed_reusing(
            &dep_new, &buffers, &[], commands(), &kernels, &pool(), owner,
        )
        .unwrap();
        let new_unused = Dag::new_tiled_mixed_routed_reusing(
            &dep_unused,
            &buffers,
            &[fx.bank[0]],
            commands(),
            &kernels,
            &pool(),
            owner,
        )
        .unwrap();
        for other in [&new_empty, &new_unused] {
            assert_eq!(old.image(), other.image());
            assert_eq!(old.windows, other.windows);
            assert_eq!(old.window_increments(), other.window_increments());
            assert_eq!(old.counters(), other.counters());
            assert_eq!(old.configuration(), other.configuration());
            assert_eq!(old.compact_records(), other.compact_records());
            assert_eq!(
                old.compact_plan().unwrap().table_bytes,
                other.compact_plan().unwrap().table_bytes
            );
        }
    }

    // 2. Existing stock-only tiled mixed & mixed pipeline constructors.
    let stock_only: Vec<Node> = (0..6usize)
        .map(|i| {
            let c = fx.alloc_out(8192);
            let a = fx.src_a.subspan(0, 8192).unwrap();
            let b = fx.src_b_hbm.subspan(0, 8192).unwrap();
            Node {
                op: Operation::Gemm(
                    Gemm::bf16(
                        64,
                        64,
                        64,
                        Bf16Matrix::new(a.address(), 8192, 64),
                        Bf16Matrix::new(b.address(), 8192, 64),
                        Bf16Matrix::new(c.address(), 8192, 64),
                    )
                    .unwrap(),
                ),
                after: i.checked_sub(1).into_iter().collect(),
            }
        })
        .collect();
    let old_tm =
        Dag::new_tiled_mixed_pipeline(&stock_only, &buffers, commands(), &[], &pool()).unwrap();
    let new_tm = Dag::new_tiled_mixed_pipeline_reusing(
        &stock_only,
        &buffers,
        &[],
        commands(),
        &[],
        &pool(),
    )
    .unwrap();
    assert_eq!(old_tm.image(), new_tm.image());
    assert_eq!(old_tm.counters(), new_tm.counters());

    let old_mp =
        Dag::new_mixed_pipeline(&stock_only, &buffers, commands(), &[], &pool()).unwrap();
    let new_mp =
        Dag::new_mixed_pipeline_reusing(&stock_only, &buffers, &[], commands(), &[], &pool())
            .unwrap();
    assert_eq!(old_mp.image(), new_mp.image());
    assert_eq!(old_mp.counters(), new_mp.counters());
}

#[test]
fn limits_credits_list_boundaries_max_nodes_and_max_compact_runs() {
    let bank_bytes = 2 * 64 * 64 * 2;

    // 1. Exact 64-WD MME list boundaries (63, 64, 65 MME WDs) and 32/64-WD TPC
    //    boundaries (31, 32, 33, 64, 65 TPC WDs) with alternating bank rewrites!
    for (rounds, slots) in [
        (63, 1), // 63 MME WDs, 63 TPC WDs (crosses 32-SOB TPC wrap!)
        (64, 1), // exact 64 MME WDs, 64 TPC WDs
        (65, 1), // 65 MME WDs, 65 TPC WDs (forces list cut!)
        (31, 2), // 62 MME WDs, 31 TPC WDs
        (32, 2), // 64 MME WDs, 32 TPC WDs
        (33, 2), // 66 MME WDs, 33 TPC WDs (both MME and TPC cross boundary!)
        (20, 4), // 80 MME WDs across 64-WD boundary
    ] {
        let mut fx = ReuseFixture::new(bank_bytes, 32 << 20, 512);
        let raw = fx.alternating_rounds(rounds, 1, slots, false, false);
        let buffers = fx.buffers();
        let reuse = fx.bank;
        let nodes = Dag::with_tiled_reuse(raw, &buffers, &reuse).unwrap();
        let d = fx
            .compile_tiled_routed(&nodes, &reuse, 128, SRAM_B_CAPS)
            .unwrap();
        check_registers(&d, &nodes, &[]);
        replay_waits_and_rewrites(&d, &nodes, &buffers, &reuse, &pool())
            .unwrap_or_else(|e| panic!("boundary rounds={rounds} slots={slots}: {e}"));
    }

    // 2. Completion credits & multi-window splits (`depth = 5, 8, 16, 128` + invalid `0, 1`).
    {
        let mut fx = ReuseFixture::new(bank_bytes, 32 << 20, 512);
        // 48 rounds * 4 slots = 192 MME WDs -> multiple 64-WD lists & relays.
        let raw = fx.alternating_rounds(48, 1, 4, false, false);
        let buffers = fx.buffers();
        let reuse = fx.bank;
        let nodes = Dag::with_tiled_reuse(raw, &buffers, &reuse).unwrap();
        for bad_depth in [0, 1] {
            assert!(
                fx.compile_tiled_routed(&nodes, &reuse, bad_depth, SRAM_B_CAPS)
                    .is_err()
            );
        }
        let mut saw_split = false;
        for depth in [5, 8, 16, 128] {
            let d = fx
                .compile_tiled_routed(&nodes, &reuse, depth, SRAM_B_CAPS)
                .unwrap();
            let wins = d.window_increments();
            assert!(wins.iter().all(|&w| w > 0 && w < depth), "depth={depth} wins={wins:?}");
            assert_eq!(wins.iter().sum::<u32>(), d.increments());
            if wins.len() > 1 {
                saw_split = true;
                let ccbs = d
                    .window_ccbs(Ccb::new(0, 256, 4).unwrap(), 1, CG, [4, 24], depth)
                    .unwrap();
                assert_eq!(ccbs.len(), wins.len());
            }
            check_registers(&d, &nodes, &[]);
            replay_waits_and_rewrites(&d, &nodes, &buffers, &reuse, &pool()).unwrap();
        }
        assert!(saw_split, "expected multi-window split at small depths");
    }

    // 3. Max Compact run records: COMPACT_MAX_RUNS (512) accepted, 513 refused!
    {
        let mut fx = ReuseFixture::new(bank_bytes, 64 << 20, 1024);
        let raw_512 = fx.alternating_rounds(COMPACT_MAX_RUNS as usize, 1, 1, false, false);
        let buffers = fx.buffers();
        let reuse = fx.bank;
        let nodes_512 = Dag::with_tiled_reuse(raw_512, &buffers, &reuse).unwrap();
        let d_512 = fx
            .compile_tiled_routed(&nodes_512, &reuse, 128, SRAM_B_CAPS)
            .unwrap();
        assert_eq!(d_512.compact_records(), Some(COMPACT_MAX_RUNS));
        replay_waits_and_rewrites(&d_512, &nodes_512, &buffers, &reuse, &pool()).unwrap();

        let mut fx_over = ReuseFixture::new(bank_bytes, 64 << 20, 1024);
        let raw_513 = fx_over.alternating_rounds(COMPACT_MAX_RUNS as usize + 1, 1, 1, false, false);
        let buf_over = fx_over.buffers();
        let reuse_over = fx_over.bank;
        let nodes_513 = Dag::with_tiled_reuse(raw_513, &buf_over, &reuse_over).unwrap();
        assert_eq!(
            fx_over
                .compile_tiled_routed(&nodes_513, &reuse_over, 128, SRAM_B_CAPS)
                .err(),
            Some(PacketError::Length)
        );
    }

    // 4. Max logical nodes: MAX_WINDOWED_NODES (4096) accepted, 4097 refused!
    //    Use 2048 alternating rounds (4096 nodes): round 0 uses a Compact train
    //    (1 run record) and rounds 1..2048 use stock GEMMs reading the two reused
    //    SRAM banks (coalesced into 1 passthrough run record -> 2 records total).
    {
        let build_n_nodes = |total_nodes: usize| {
            let mut fx = ReuseFixture::new(8192, 64 << 20, 4096);
            let mut nodes = Vec::with_capacity(total_nodes);
            let mut bank_readers: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
            let mut wd_cursor = 0u64;
            let rounds = total_nodes / 2;
            for r in 0..rounds {
                let b = r % 2;
                let cache = if r == 0 {
                    Cache::Prefetch
                } else {
                    Cache::Resident
                };
                let after = std::mem::take(&mut bank_readers[b]);
                let src = fx.src_tpc.subspan(0, 8192).unwrap();
                nodes.push(Node {
                    op: fx.tpc_write(src, fx.bank[b], cache),
                    after,
                });
                let op = if r == 0 {
                    let tr = fx.compact_sram_b(1, 1, [64, 64], 1, fx.bank[b], wd_cursor);
                    wd_cursor += 1;
                    tr
                } else {
                    let g = fx.stock_gemm_b(64, 64, 64, fx.bank[b]);
                    wd_cursor += 1;
                    g
                };
                let id = nodes.len();
                nodes.push(Node { op, after: vec![] });
                bank_readers[b].push(id);
            }
            if total_nodes % 2 == 1 {
                let b = rounds % 2;
                let after = std::mem::take(&mut bank_readers[b]);
                let src = fx.src_tpc.subspan(0, 8192).unwrap();
                nodes.push(Node {
                    op: fx.tpc_write(src, fx.bank[b], Cache::Resident),
                    after,
                });
            }
            (fx, nodes)
        };

        let (fx_max, raw_max) = build_n_nodes(MAX_WINDOWED_NODES);
        let buf_max = fx_max.buffers();
        let reuse_max = fx_max.bank;
        let nodes_max = Dag::with_tiled_reuse(raw_max, &buf_max, &reuse_max).unwrap();
        assert_eq!(nodes_max.len(), MAX_WINDOWED_NODES);
        // Use a 16 MiB command arena (4096 pages, disjoint from `BASE + 16 MiB`).
        let big_cmds = Arena::hbm(BASE, 16 << 20).unwrap().backing();
        let kernels = [(fx_max.code, &fx_max.k_add)];
        let d_max = Dag::new_tiled_mixed_routed_reusing(
            &nodes_max,
            &buf_max,
            &reuse_max,
            big_cmds,
            &kernels,
            &pool(),
            fx_max.owner(128, SRAM_B_CAPS),
        )
        .unwrap();
        assert_eq!(d_max.compact_records(), Some(2));
        replay_waits_and_rewrites(&d_max, &nodes_max, &buf_max, &reuse_max, &pool()).unwrap();

        let (fx_over, raw_over) = build_n_nodes(MAX_WINDOWED_NODES + 1);
        let buf_over = fx_over.buffers();
        let reuse_over = fx_over.bank;
        assert_eq!(
            Dag::with_tiled_reuse(raw_over.clone(), &buf_over, &reuse_over).err(),
            Some(PacketError::Length)
        );
        let kernels_over = [(fx_over.code, &fx_over.k_add)];
        assert_eq!(
            Dag::new_tiled_mixed_routed_reusing(
                &raw_over,
                &buf_over,
                &reuse_over,
                big_cmds,
                &kernels_over,
                &pool(),
                fx_over.owner(128, SRAM_B_CAPS),
            )
            .err(),
            Some(PacketError::Length)
        );
    }
}
