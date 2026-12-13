// SPDX-License-Identifier: MIT OR Apache-2.0
//! Independent clean-room MME ARC dynamic-ECB + uDMA ch-2 simulator,
//! equivalence oracle against `MixedPipeline`, boundary/stress coverage, and
//! negative tests for `Dag::new_reused_contexts` / `Fusion::ReusedContexts`.
use super::long_runs::{
    assert_same_compact_table, check_marked_and_workers, compact_train, prepare_compact,
    route_writer,
};
use super::routed_pipeline::read;
use super::short_programs::replay_delta_words;
use super::*;
use crate::packets::dag::pipeline::{dynamic, dynamic_reused_mme};
use crate::packets::engine::{ALL, CHUNK_WORDS, NOP, SWITCH, YIELD};
use g2cf_mme_desc::{CMD_COMMIT, Gemm, PairedReduction};
use std::collections::VecDeque;

const MME_WORDS: usize = 9;
const MME_BYTES: usize = 36;
const POISON_WORD: u32 = 0xdead_beef;
const UDMA_CH2_RING: usize = 8;
const DMA2_SW_RING: usize = 16;

fn weights() -> Span {
    span(64 << 20, 16 << 20)
}

#[derive(Clone, Debug)]
struct PendingDma {
    hw_slot: usize,
    dst_start: usize,
    slots: Vec<[u32; MME_WORDS]>,
}

#[derive(Debug)]
struct SimulatedList {
    wds: Vec<[u32; MME_WORDS]>,
    sched_dmas: usize,
    reused_wds: usize,
    max_inflight: usize,
    chunks: usize,
}

/// Independently simulate `firmware/g2cf-arc-mme/main.c` + `udma.h` +
/// `direct_offset.h` on an MME dynamic ECB and its HBM context image.
///
/// Runs BOTH extreme uDMA channel-2 completion timings:
/// - `eager_write = true`: every `SCHED_DMA` writes its destination DCCM slot
///   immediately upon issue (catches any premature overwrite of an unread slot).
/// - `eager_write = false`: every `SCHED_DMA` writes its destination DCCM slot
///   only when `consume_sched_dma()` retires its FIFO head (catches any missing
///   or misordered `dma_completion = 1` wait before reading a slot).
///
/// Also verifies:
/// - 8-entry hardware uDMA channel-2 ring never wraps onto an unretired entry
/// - 16-entry `dma2_ring` never overflows or underflows and drains to 0 at end
/// - `LIST_SIZE`, leading `NOP | SWITCH`, chunk-aligned 2-word `SCHED_DMA`,
///   zero-filled padding `NOP`s, `direct_slot_admit` bitmask on every WD
/// - `run_ecb_lists()` yield alternation with `expected_static_descs` never
///   deadlocks under 8-entry ARC CQ and CQ4 FIFOs.
fn simulate_clean_room_mme_dynamic(
    ecb: &[u32],
    hbm_contexts: &[u32],
    expected_static_descs: usize,
    eager_write: bool,
) -> SimulatedList {
    assert!(!ecb.is_empty() && ecb.len().is_multiple_of(CHUNK_WORDS));
    let chunks = ecb.len() / CHUNK_WORDS;
    assert_eq!(
        ecb[0],
        ((ecb.len() as u32 * 4) << 8) | (1 << 5),
        "bad LIST_SIZE header"
    );
    assert_eq!(ecb[1], NOP | SWITCH, "missing leading NOP | SWITCH");

    let mut dccm_ctxts = [[POISON_WORD; MME_WORDS]; 8];
    let mut hw_busy = [false; UDMA_CH2_RING];
    let mut udma_cursor = 7usize;
    let mut dma2_ring: VecDeque<PendingDma> = VecDeque::new();
    let mut wds = Vec::new();
    let mut sched_dmas = 0usize;
    let mut reused_wds = 0usize;
    let mut max_inflight = 0usize;

    // Also pace dynamic vs static ECB streams matching main.c::run_ecb_lists
    // with 8-entry ARC CQ and CQ4 rings to prove liveness and no deadlock.
    let mut pos = 2usize;
    let mut static_submitted = 0usize;
    let mut run_static = false;
    let mut arc_cq_in = 0usize;
    let mut cq4_in = 0usize;
    let mut idle_iters = 0usize;

    while pos < ecb.len() || static_submitted < expected_static_descs {
        // Model QMAN retiring paired static+dynamic commits in lockstep.
        let paired = arc_cq_in.min(cq4_in);
        if paired > 0 {
            arc_cq_in -= paired;
            cq4_in -= paired;
        }
        if !run_static && pos < ecb.len() {
            let word = ecb[pos];
            let op = word & 0xf;
            let yield_bit = (word >> 4) & 1 != 0;
            match op {
                1 => {
                    // Padding NOP inside a chunk (never SWITCH after word 1).
                    assert_eq!(word & SWITCH, 0, "unexpected mid-list SWITCH");
                    assert_eq!(word & !(0x7fff_fe00 | YIELD), 1, "bad NOP bits");
                    let pad = (word >> 9) as usize;
                    let end = pos + 1 + pad;
                    assert!(end <= ecb.len());
                    assert_eq!(
                        pos / CHUNK_WORDS,
                        (end - 1) / CHUNK_WORDS,
                        "NOP pad crossed 256B chunk boundary"
                    );
                    assert!(ecb[pos + 1..end].iter().all(|&w| w == 0));
                    pos = end;
                    if yield_bit && static_submitted < expected_static_descs {
                        run_static = true;
                    }
                }
                3 => {
                    // SCHED_DMA (2 dwords): must never straddle chunk boundary.
                    assert_ne!(
                        pos % CHUNK_WORDS,
                        CHUNK_WORDS - 1,
                        "SCHED_DMA straddled 256B chunk boundary"
                    );
                    let addr_idx = (word >> 5) & 7;
                    let size = ((word >> 8) & 0x3ff) as usize;
                    let gc_off = ((word >> 18) & 0x3fff) as usize;
                    let src_off = ecb[pos + 1] as usize;
                    assert_eq!(addr_idx, 2, "SCHED_DMA must use recipe base 2");
                    assert!(
                        size >= MME_BYTES && size.is_multiple_of(MME_BYTES),
                        "expected multiple of 36-byte MME context DMA, got {size}"
                    );
                    assert_eq!(gc_off % MME_BYTES, 0);
                    let dst_start = gc_off / MME_BYTES;
                    let slot_count = size / MME_BYTES;
                    assert!(dst_start + slot_count <= 8, "context slots out of range");
                    assert_eq!(src_off % 4, 0);
                    let src_word = src_off / 4;
                    let mut slots = Vec::with_capacity(slot_count);
                    for k in 0..slot_count {
                        let start = src_word + k * MME_WORDS;
                        let payload: [u32; MME_WORDS] = hbm_contexts[start..start + MME_WORDS]
                            .try_into()
                            .expect("SCHED_DMA source out of bounds");
                        slots.push(payload);
                    }

                    udma_cursor = (udma_cursor + 1) & 7;
                    assert!(
                        !hw_busy[udma_cursor],
                        "uDMA ch-2 8-entry hardware ring overflow on slot {udma_cursor}"
                    );
                    assert!(
                        dma2_ring.len() < DMA2_SW_RING,
                        "dma2_ring 16-entry overflow"
                    );
                    // Also assert no two unretired DMAs target overlapping DCCM slots!
                    let dst_range = dst_start..dst_start + slot_count;
                    assert!(
                        !dma2_ring.iter().any(|p| {
                            p.dst_start < dst_range.end
                                && dst_range.start < p.dst_start + p.slots.len()
                        }),
                        "overlapping in-flight SCHED_DMA to DCCM slots {dst_range:?}"
                    );
                    hw_busy[udma_cursor] = true;
                    if eager_write {
                        for (k, &payload) in slots.iter().enumerate() {
                            dccm_ctxts[dst_start + k] = payload;
                        }
                    }
                    dma2_ring.push_back(PendingDma {
                        hw_slot: udma_cursor,
                        dst_start,
                        slots,
                    });
                    sched_dmas += 1;
                    max_inflight = max_inflight.max(dma2_ring.len());
                    pos += 2;
                    if yield_bit && static_submitted < expected_static_descs {
                        run_static = true;
                    }
                }
                2 => {
                    // WD_FENCE_AND_EXE: check direct_slot_admit simple_fields!
                    let simple_fields = (7u32 << 11) | (1u32 << 5) | (1u32 << 4);
                    assert_eq!(
                        word & !simple_fields,
                        2,
                        "WD_FENCE_AND_EXE bits outside direct_slot_admit simple_fields: {word:#x}"
                    );
                    if arc_cq_in == 8 {
                        // Matches handle_wd_fence_and_exe line 936: yield before consuming DMA!
                        run_static = true;
                        idle_iters += 1;
                        assert!(idle_iters < 10_000, "ARC CQ/CQ4 deadlock detected");
                        continue;
                    }
                    idle_iters = 0;
                    let dma_comp = (word >> 5) & 7;
                    let ctxt_id = ((word >> 11) & 7) as usize;
                    assert!(dma_comp <= 1);
                    if dma_comp == 1 {
                        let retired = dma2_ring
                            .pop_front()
                            .expect("dma_comp=1 with empty dma2_ring");
                        assert!(hw_busy[retired.hw_slot]);
                        hw_busy[retired.hw_slot] = false;
                        let covered = retired.dst_start..retired.dst_start + retired.slots.len();
                        assert!(
                            covered.contains(&ctxt_id),
                            "FIFO DMA retirement landed in slots {covered:?}, but WD read slot {ctxt_id}"
                        );
                        if !eager_write {
                            for (k, &payload) in retired.slots.iter().enumerate() {
                                dccm_ctxts[retired.dst_start + k] = payload;
                            }
                        }
                    } else {
                        reused_wds += 1;
                        assert!(
                            !dma2_ring
                                .iter()
                                .any(|p| (p.dst_start..p.dst_start + p.slots.len())
                                    .contains(&ctxt_id)),
                            "reuse WD read slot {ctxt_id} while an unretired DMA still targets it"
                        );
                    }
                    let ctx = dccm_ctxts[ctxt_id];
                    assert_ne!(
                        ctx, [POISON_WORD; MME_WORDS],
                        "WD read uninitialized/poisoned DCCM slot {ctxt_id}"
                    );
                    wds.push(ctx);
                    arc_cq_in += 1;
                    pos += 1;
                    if yield_bit && static_submitted < expected_static_descs {
                        run_static = true;
                    }
                }
                _ => panic!("unexpected dynamic ECB opcode {op} in word {word:#x}"),
            }
        } else if static_submitted < expected_static_descs {
            if cq4_in == 8 {
                run_static = false;
                idle_iters += 1;
                assert!(idle_iters < 10_000, "CQ4/ARC CQ deadlock detected");
                continue;
            }
            idle_iters = 0;
            cq4_in += 1;
            static_submitted += 1;
            if pos < ecb.len() {
                run_static = false;
            }
        } else {
            run_static = false;
        }
    }

    assert!(
        dma2_ring.is_empty(),
        "unconsumed SCHED_DMA descriptors left in dma2_ring: {}",
        dma2_ring.len()
    );
    assert!(hw_busy.iter().all(|&b| !b));
    assert_eq!(wds.len(), expected_static_descs);

    SimulatedList {
        wds,
        sched_dmas,
        reused_wds,
        max_inflight,
        chunks,
    }
}

fn count_static_descs(d: &Dag, job: Job, dc: u32, sc: u32) -> usize {
    let start = (BASE & !0xffff_ffff) + u64::from(job.ecb) + u64::from(dc) * 256;
    let list = read(d, start, CHUNK_WORDS * sc as usize);
    let mut pos = 1usize;
    let mut count = 0usize;
    while pos < list.len() {
        let w = list[pos];
        if w == NOP | SWITCH {
            break;
        } else if w & 0xf == 1 {
            pos += 1 + (w >> 9) as usize;
        } else {
            assert_eq!(w & 0xf, 5);
            assert_eq!((w >> 8) & 0xff, ALL);
            count += 1;
            pos += 2;
        }
    }
    count
}

fn read_mme_dynamic_and_contexts(d: &Dag, job: Job, dc: u32) -> (Vec<u32>, Vec<u32>) {
    let ecb_addr = (BASE & !0xffff_ffff) + u64::from(job.ecb);
    let ecb = read(d, ecb_addr, CHUNK_WORDS * dc as usize);
    let ctx_addr = job.context.expect("MME WD job missing context");
    assert!(ecb_addr >= ctx_addr);
    let ctx_words = ((ecb_addr - ctx_addr) / 4) as usize;
    let ctx = read(d, ctx_addr, ctx_words);
    (ecb, ctx)
}

/// Independently verify every dispatch of `reused` against `mixed`:
/// - Exact same schedule, dispatch count, windows, counters, dispatch_map,
///   dispatch_nodes, tpc_train_lengths, compact_plan, static MME bytes, and
///   replayed register state on both MME CPs.
/// - Every MME WD reconstructed by BOTH eager and lazy clean-room firmware
///   simulators equals `mixed`'s MME WD bit-for-bit.
/// - Every TPC dynamic ECB and TPC context matches `mixed` bit-for-bit.
/// - `mme_context_dma_stats()` matches the simulator totals exactly.
/// - CCB encoding, `marked()`, and `worker_layout(false/true)` all pass.
fn verify_equivalence_and_simulate(
    nodes: &[Node],
    mixed: &Dag,
    reused: &Dag,
    depth: u32,
) -> (MmeContextDmaStats, MmeContextDmaStats) {
    assert_eq!(reused.increments(), mixed.increments());
    assert_eq!(reused.counters(), mixed.counters());
    assert_eq!(reused.windows, mixed.windows);
    assert_eq!(reused.dispatch_map(), mixed.dispatch_map());
    assert_eq!(reused.tpc_train_lengths(), mixed.tpc_train_lengths());
    assert_eq!(reused.configuration(), mixed.configuration());
    assert_eq!(reused.needs_h6(), mixed.needs_h6());
    assert_eq!(reused.uses_compact_mme(), mixed.uses_compact_mme());
    assert_eq!(
        reused.mme_static_program_bytes().unwrap(),
        mixed.mme_static_program_bytes().unwrap()
    );
    assert!(reused.image().0.bytes() <= mixed.image().0.bytes());
    if mixed.uses_compact_mme() {
        assert_same_compact_table(mixed, reused);
    }
    for i in 0..mixed.increments() as usize {
        assert_eq!(reused.dispatch_nodes(i), mixed.dispatch_nodes(i));
    }
    assert_eq!(reused.dispatches.len(), mixed.dispatches.len());

    let mut total_sim_wds = 0u64;
    let mut total_sim_dmas = 0u64;
    let mut total_sim_reused = 0u64;
    let mut total_sim_chunks = 0u64;
    let mut total_workers = 0usize;

    for (idx, (&md, &rd)) in mixed.dispatches.iter().zip(&reused.dispatches).enumerate() {
        let mut check_pair = |m: (Job, u32, u32), r: (Job, u32, u32)| {
            assert_eq!(r.0.group, m.0.group);
            assert_eq!(r.0.context.is_some(), m.0.context.is_some());
            assert_eq!(r.0.per_engine, m.0.per_engine);
            assert_eq!(r.0.completions, m.0.completions);
            assert_eq!(r.2, m.2, "static chunk count changed at dispatch {idx}");
            if r.0.context.is_none() {
                assert_eq!(r.1, m.1);
                return;
            }
            total_workers += r.0.group.engines() as usize;
            if r.0.group == Group::Tpc {
                // TPC dynamic ECB and contexts must be untouched!
                assert_eq!(r.1, m.1);
                let (m_ecb, m_ctx) = read_mme_dynamic_and_contexts(mixed, m.0, m.1);
                let (r_ecb, r_ctx) = read_mme_dynamic_and_contexts(reused, r.0, r.1);
                assert_eq!(r_ecb, m_ecb, "TPC dynamic ECB changed at dispatch {idx}");
                assert_eq!(r_ctx, m_ctx, "TPC contexts changed at dispatch {idx}");
                return;
            }
            // MME WD job: simulate both mixed and reused under eager + lazy DMA timing!
            let wds_m = count_static_descs(mixed, m.0, m.1, m.2);
            let wds_r = count_static_descs(reused, r.0, r.1, r.2);
            assert_eq!(wds_r, wds_m);

            let (m_ecb, m_ctx) = read_mme_dynamic_and_contexts(mixed, m.0, m.1);
            let (r_ecb, r_ctx) = read_mme_dynamic_and_contexts(reused, r.0, r.1);
            let sim_m = simulate_clean_room_mme_dynamic(&m_ecb, &m_ctx, wds_m, false);
            let sim_r_lazy = simulate_clean_room_mme_dynamic(&r_ecb, &r_ctx, wds_r, false);
            let sim_r_eager = simulate_clean_room_mme_dynamic(&r_ecb, &r_ctx, wds_r, true);

            assert_eq!(
                sim_r_lazy.wds, sim_m.wds,
                "lazy-DMA MME contexts diverged at dispatch {idx}"
            );
            assert_eq!(
                sim_r_eager.wds, sim_m.wds,
                "eager-DMA MME contexts diverged at dispatch {idx}"
            );
            assert_eq!(sim_r_lazy.sched_dmas, sim_r_eager.sched_dmas);
            assert_eq!(sim_r_lazy.reused_wds, sim_r_eager.reused_wds);
            assert!(sim_r_lazy.max_inflight <= 8);
            assert!(sim_r_lazy.sched_dmas <= sim_m.sched_dmas);
            assert!(sim_r_lazy.chunks <= sim_m.chunks);

            // Also verify static MME programs on BOTH CPs produce byte-identical
            // register streams when replayed from poisoned banks.
            let m_st_base = (BASE & !0xffff_ffff) + u64::from(m.0.ecb) + u64::from(m.1) * 256;
            let r_st_base = (BASE & !0xffff_ffff) + u64::from(r.0.ecb) + u64::from(r.1) * 256;
            for cp in 0..2u64 {
                let m_list = read(
                    mixed,
                    m_st_base + cp * u64::from(m.2) * 256,
                    64 * m.2 as usize,
                );
                let r_list = read(
                    reused,
                    r_st_base + cp * u64::from(r.2) * 256,
                    64 * r.2 as usize,
                );
                assert_eq!(
                    r_list, m_list,
                    "MME static ECB diverged on cp {cp} dispatch {idx}"
                );
                let mut m_regs = [0xfeed_cafe; 182];
                let mut r_regs = [0xfeed_cafe; 182];
                let mut pos = 1usize;
                while pos < r_list.len() {
                    let w = r_list[pos];
                    if w == NOP | SWITCH {
                        break;
                    } else if w & 0xf == 1 {
                        pos += 1 + (w >> 9) as usize;
                    } else {
                        let bytes = ((w >> 16) & 0x1fff) as usize;
                        let off = u64::from(r_list[pos + 1]);
                        let mp = read(mixed, m.0.program + off, bytes / 4);
                        let rp = read(reused, r.0.program + off, bytes / 4);
                        assert_eq!(rp, mp, "MME static QMAN program diverged on cp {cp}");
                        // Skip leading monitor/fence gates on WD 0 if present before WREG.
                        if mp[1] >> 24 & 0x1f == 2
                            || mp[1] >> 24 & 0x1f == 1
                            || mp[1] >> 24 & 0x1f == 0xa
                        {
                            m_regs = replay_delta_words(&m_regs, &mp).0;
                            r_regs = replay_delta_words(&r_regs, &rp).0;
                            assert_eq!(r_regs, m_regs);
                        }
                        pos += 2;
                    }
                }
            }

            total_sim_wds += sim_r_lazy.wds.len() as u64;
            total_sim_dmas += sim_r_lazy.sched_dmas as u64;
            total_sim_reused += sim_r_lazy.reused_wds as u64;
            total_sim_chunks += sim_r_lazy.chunks as u64;
        };

        match (md, rd) {
            (Dispatch::Single(mj, mdy, mst), Dispatch::Single(rj, rdy, rst)) => {
                check_pair((mj, mdy, mst), (rj, rdy, rst));
            }
            (Dispatch::Pipeline(mp), Dispatch::Pipeline(rp))
            | (Dispatch::Fused(mp), Dispatch::Fused(rp))
            | (Dispatch::Independent(mp), Dispatch::Independent(rp))
            | (Dispatch::Prefixed(mp), Dispatch::Prefixed(rp))
            | (Dispatch::Forward(mp), Dispatch::Forward(rp)) => {
                for (m, r) in mp.into_iter().zip(rp) {
                    check_pair(m, r);
                }
            }
            _ => panic!("dispatch variant mismatch at {idx}: {md:?} vs {rd:?}"),
        }
    }

    let mixed_stats = mixed.mme_context_dma_stats().unwrap();
    let reused_stats = reused.mme_context_dma_stats().unwrap();
    assert_eq!(reused_stats.wds, total_sim_wds);
    assert_eq!(reused_stats.sched_dmas, total_sim_dmas);
    assert_eq!(reused_stats.reused_wds, total_sim_reused);
    assert_eq!(reused_stats.dynamic_chunks, total_sim_chunks);
    assert_eq!(reused_stats.wds, mixed_stats.wds);
    assert!(reused_stats.sched_dmas <= mixed_stats.sched_dmas);
    assert!(reused_stats.dma_bytes <= mixed_stats.dma_bytes);

    // Check CCB encoding / window CCBs + marked + worker layouts!
    if reused.windows.is_empty() {
        let ccb = Ccb::new(252, 256, 4).unwrap();
        reused
            .enqueue(ccb, 1, CG, [4, 24], depth)
            .unwrap()
            .finish()
            .unwrap();
    } else {
        let ccbs = reused
            .window_ccbs(Ccb::new(252, 256, 4).unwrap(), 1, CG, [4, 24], depth)
            .unwrap();
        assert_eq!(ccbs.len(), reused.windows.len());
        for ccb in ccbs {
            ccb.finish().unwrap();
        }
    }
    if !nodes.is_empty() {
        check_marked_and_workers(reused, total_workers);
    }
    (mixed_stats, reused_stats)
}

fn make_mixed_compact_graph(stages: usize, lead: usize, extra: usize, slots: u32) -> Vec<Node> {
    let k = kernel(&[0; 32]);
    let mut nodes = Vec::new();
    let mut cursor = 0;
    let tpc = |nodes: &mut Vec<Node>| {
        let i = nodes.len();
        nodes.push(Node {
            op: add_from(&k, 0, i + 110, Cache::Prefetch),
            after: i.checked_sub(1).into_iter().collect(),
        });
    };
    for stage in 0..stages {
        for _ in 0..lead {
            tpc(&mut nodes);
        }
        for _ in 0..extra {
            let i = nodes.len();
            nodes.push(product(
                0,
                1,
                i + 110,
                i.checked_sub(1).into_iter().collect(),
            ));
            cursor += 1;
        }
        let p = nodes.len();
        nodes.push(route_writer(
            2 * slots,
            cursor,
            p.checked_sub(1).into_iter().collect(),
        ));
        tpc(&mut nodes);
        for j in 0..2 {
            let dst = 10 + 2 * stage + j;
            nodes.push(compact_train(slots, cursor, dst, vec![nodes.len() - 1]));
            cursor += u64::from(slots);
            tpc(&mut nodes);
        }
        let i = nodes.len();
        let gemm = Gemm::bf16(
            1,
            4096,
            2048,
            Bf16Matrix::new(matrix(4).address(), 8192, 4096),
            Bf16Matrix::new(weights().address(), weights().bytes(), 2048),
            Bf16Matrix::new(matrix(110 + i).address(), 4096, 2048),
        )
        .unwrap();
        nodes.push(Node {
            op: Operation::Reduction(PairedReduction::bf16(gemm).unwrap()),
            after: vec![i - 1],
        });
        cursor += 2;
        tpc(&mut nodes);
        for _ in 0..2 {
            let i = nodes.len();
            nodes.push(product(0, 1, i + 110, vec![i - 1]));
            cursor += 1;
        }
    }
    nodes
}

fn custom_ctx(tag: u32) -> [u32; MME_WORDS] {
    let mut ctx = mme_context(CMD_COMMIT);
    // Distinct virtual-wait or partial-reduction words never equal to canonical.
    ctx[1] = 0x101 | (1 << 24);
    ctx[2] = tag + 32;
    ctx
}

fn partial_ctx(mask: u32, delta: u32) -> [u32; MME_WORDS] {
    let mut ctx = mme_context(CMD_COMMIT);
    ctx[1] = 1 | (mask << 24);
    ctx[2] = delta;
    ctx
}

#[test]
fn dynamic_reused_mme_exhaustive_edge_cases_and_timing_models() {
    let canon = mme_context(CMD_COMMIT);

    // 1. All-canonical lists for every length 1..=64.
    for n in 1..=64 {
        let mut flat = Vec::with_capacity(n * MME_WORDS);
        for _ in 0..n {
            flat.extend_from_slice(&canon);
        }
        let (ecb, chunks, packed) = dynamic_reused_mme(&flat, n, 64).unwrap();
        assert_eq!(ecb.len(), chunks as usize * CHUNK_WORDS);
        assert_eq!(packed.len(), MME_WORDS);
        for eager in [false, true] {
            let sim = simulate_clean_room_mme_dynamic(&ecb, &packed, n, eager);
            assert_eq!(sim.wds.len(), n);
            assert!(sim.wds.iter().all(|&w| w == canon));
            assert_eq!(sim.sched_dmas, 1);
            assert_eq!(sim.reused_wds, n - 1);
            assert_eq!(sim.max_inflight, 1);
        }
    }

    // 2. Zero canonical WDs (all custom): falls back to 8-slot standard ring.
    for n in [1, 2, 7, 8, 9, 15, 16, 20, 32, 63, 64] {
        let mut flat = Vec::with_capacity(n * MME_WORDS);
        let mut expected = Vec::with_capacity(n);
        for i in 0..n {
            let w = if i % 2 == 0 {
                custom_ctx(i as u32)
            } else {
                partial_ctx(0, 0)
            };
            expected.push(w);
            flat.extend_from_slice(&w);
        }
        let (ecb, chunks, packed) = dynamic_reused_mme(&flat, n, 64).unwrap();
        let (std_ecb, std_chunks) = dynamic(Group::Mme, n, 64).unwrap();
        assert_eq!(ecb, std_ecb);
        assert_eq!(chunks, std_chunks);
        assert_eq!(packed, flat);
        for eager in [false, true] {
            let sim = simulate_clean_room_mme_dynamic(&ecb, &packed, n, eager);
            assert_eq!(sim.wds, expected);
            assert_eq!(sim.sched_dmas, n);
            assert_eq!(sim.reused_wds, 0);
            assert_eq!(sim.max_inflight, n.min(8));
        }
    }

    // 3. Exactly 1 canonical WD at every position in a 16-WD list: falls back to 8-slot ring.
    for canon_pos in 0..16 {
        let mut flat = Vec::with_capacity(16 * MME_WORDS);
        let mut expected = Vec::with_capacity(16);
        for i in 0..16 {
            let w = if i == canon_pos {
                canon
            } else {
                custom_ctx(i as u32)
            };
            expected.push(w);
            flat.extend_from_slice(&w);
        }
        let (ecb, chunks, packed) = dynamic_reused_mme(&flat, 16, 64).unwrap();
        let (std_ecb, std_chunks) = dynamic(Group::Mme, 16, 64).unwrap();
        assert_eq!(ecb, std_ecb);
        assert_eq!(chunks, std_chunks);
        assert_eq!(packed, flat);
        for eager in [false, true] {
            let sim = simulate_clean_room_mme_dynamic(&ecb, &packed, 16, eager);
            assert_eq!(sim.wds, expected);
            assert_eq!(sim.reused_wds, 0);
        }
    }

    // 4. Exactly 2 canonical WDs placed across every boundary around the 7-slot
    //    custom ring wrap (positions 0, 1, 6, 7, 8, 9, 14, 15, 56, 62, 63) in a 64-WD list.
    for first in [0usize, 1, 6, 7, 8, 9, 14, 15, 31, 56, 62] {
        for second in [first + 1, (first + 7).min(63), (first + 8).min(63), 63] {
            if second == first {
                continue;
            }
            let mut flat = Vec::with_capacity(64 * MME_WORDS);
            let mut expected = Vec::with_capacity(64);
            for i in 0..64 {
                let w = if i == first || i == second {
                    canon
                } else {
                    custom_ctx(i as u32)
                };
                expected.push(w);
                flat.extend_from_slice(&w);
            }
            let (ecb, _, packed) = dynamic_reused_mme(&flat, 64, 64).unwrap();
            assert_eq!(packed.len(), 63 * MME_WORDS);
            for eager in [false, true] {
                let sim = simulate_clean_room_mme_dynamic(&ecb, &packed, 64, eager);
                assert_eq!(sim.wds, expected);
                assert_eq!(sim.sched_dmas, 63);
                assert_eq!(sim.reused_wds, 1);
                assert_eq!(sim.max_inflight, 7);
            }
        }
    }

    // 5. Interleaved canonical reuse while dma2_ring is non-empty + chunk boundary sweep.
    //    Vary total WDs 2..=64 with periodic canonicals and custom waits/partial reductions.
    for period in [2usize, 3, 5, 7, 8, 9, 11] {
        for n in 2..=64 {
            let mut flat = Vec::with_capacity(n * MME_WORDS);
            let mut expected = Vec::with_capacity(n);
            let mut canon_cnt = 0usize;
            for i in 0..n {
                let w = if i % period == 0 {
                    canon_cnt += 1;
                    canon
                } else if i % 3 == 1 {
                    partial_ctx(0, 0)
                } else {
                    custom_ctx(i as u32)
                };
                expected.push(w);
                flat.extend_from_slice(&w);
            }
            let (ecb, _, packed) = dynamic_reused_mme(&flat, n, 64).unwrap();
            let want_reused = canon_cnt.saturating_sub(1);
            let want_dmas = n - want_reused;
            assert_eq!(packed.len(), want_dmas * MME_WORDS);
            for eager in [false, true] {
                let sim = simulate_clean_room_mme_dynamic(&ecb, &packed, n, eager);
                assert_eq!(sim.wds, expected);
                assert_eq!(sim.sched_dmas, want_dmas);
                assert_eq!(sim.reused_wds, want_reused);
                assert!(sim.max_inflight <= if want_reused > 0 { 7 } else { 8 });
            }
        }
    }
}

#[test]
fn compact_mixed_graphs_preserve_semantics_and_reduce_context_dmas() {
    for (stages, lead, extra, slots) in [
        (1, 0, 0, 1),
        (1, 1, 3, 8),
        (1, 26, 2, 8),
        (1, 27, 2, 8),
        (1, 30, 2, 8),
        (1, 31, 2, 8),
        (1, 59, 44, 8),
        (2, 27, 12, 8),
        (3, 6, 1, 8),
        (4, 11, 2, 5),
    ] {
        let nodes = make_mixed_compact_graph(stages, lead, extra, slots);
        let mixed = prepare_compact(&nodes, Some(weights()), Fusion::MixedPipeline, 128).unwrap();
        let reused = prepare_compact(&nodes, Some(weights()), Fusion::ReusedContexts, 128).unwrap();
        let (m_stats, r_stats) = verify_equivalence_and_simulate(&nodes, &mixed, &reused, 128);
        if stages == 1 && slots == 1 {
            // Only 1 canonical WD in the list (final reduction WD): clean fallback to 8-slot ring.
            assert_eq!(r_stats, m_stats);
            assert_eq!(r_stats.reused_wds, 0);
        } else {
            assert!(
                r_stats.sched_dmas < m_stats.sched_dmas,
                "expected fewer context DMAs for ({stages},{lead},{extra},{slots}): {r_stats:?} vs {m_stats:?}"
            );
            assert!(r_stats.reused_wds > 0);
            assert!(r_stats.dma_bytes < m_stats.dma_bytes);
        }
    }
}

#[test]
fn multi_window_cuts_and_depth_limits_match_mixed_pipeline() {
    for (n, lead, extra, slots) in [
        (2, 29, 13, 8),
        (3, 60, 15, 8),
        (3, 1, 63, 8),
        (4, 2, 57, 4),
        (4, 31, 2, 16),
        (7, 28, 19, 8),
    ] {
        let nodes = make_mixed_compact_graph(n, lead, extra, slots);
        for depth in [5, 6, 9, 128] {
            let mixed =
                prepare_compact(&nodes, Some(weights()), Fusion::MixedPipeline, depth).unwrap();
            let reused =
                prepare_compact(&nodes, Some(weights()), Fusion::ReusedContexts, depth).unwrap();
            let (m_stats, r_stats) =
                verify_equivalence_and_simulate(&nodes, &mixed, &reused, depth);
            assert!(r_stats.sched_dmas < m_stats.sched_dmas);
            assert!(r_stats.dma_bytes < m_stats.dma_bytes);
        }
    }
}

#[test]
fn offline_stock_new_reused_contexts_handles_ordinary_reductions_and_tpc_chains() {
    let k = kernel(&[0; 32]);
    let w = weights();
    // 1. 64 independent wait-free BF16 products -> 1 SCHED_DMA, 63 reused WDs.
    let indep: Vec<Node> = (0..64).map(|i| product(0, 1, 10 + i, vec![])).collect();
    let mixed = Dag::new_mixed_pipeline(&indep, &[data()], commands(), &[], &pool()).unwrap();
    let reused = Dag::new_reused_contexts(&indep, &[data()], commands(), &[], &pool()).unwrap();
    let (m_stats, r_stats) = verify_equivalence_and_simulate(&indep, &mixed, &reused, 128);
    assert_eq!(m_stats.wds, 64);
    assert_eq!(m_stats.sched_dmas, 64);
    assert_eq!(r_stats.wds, 64);
    assert_eq!(r_stats.sched_dmas, 1);
    assert_eq!(r_stats.reused_wds, 63);
    assert_eq!(r_stats.dma_bytes, 36);
    assert_eq!(r_stats.dynamic_chunks, 2);
    assert_eq!(m_stats.dynamic_chunks, 4);

    // 2. 32 paired reductions (64 physical MME WDs): 32 partial WDs (custom) +
    //    32 final WDs (canonical -> 1 pinned + 31 reused = 33 DMAs total!).
    let reductions: Vec<Node> = (0..32)
        .map(|i| {
            let gemm = Gemm::bf16(
                1,
                4096,
                2048,
                Bf16Matrix::new(matrix(4).address(), 8192, 4096),
                Bf16Matrix::new(w.address(), w.bytes(), 2048),
                Bf16Matrix::new(matrix(10 + i).address(), 4096, 2048),
            )
            .unwrap();
            Node {
                op: Operation::Reduction(PairedReduction::bf16(gemm).unwrap()),
                after: i.checked_sub(1).into_iter().collect(),
            }
        })
        .collect();
    let mixed =
        Dag::new_mixed_pipeline(&reductions, &[data(), w], commands(), &[], &pool()).unwrap();
    let reused =
        Dag::new_reused_contexts(&reductions, &[data(), w], commands(), &[], &pool()).unwrap();
    let (m_stats, r_stats) = verify_equivalence_and_simulate(&reductions, &mixed, &reused, 128);
    assert_eq!(m_stats.sched_dmas, 64);
    assert_eq!(r_stats.sched_dmas, 33);
    assert_eq!(r_stats.reused_wds, 31);

    // 3. Alternating TPC -> MME chain (all MME WDs carry virtual TPC waits -> 0 canonical WDs).
    //    Must fall back to standard 8-slot ring cleanly with identical bytes!
    let mut alternating = Vec::new();
    for i in 0..20 {
        let t = alternating.len();
        alternating.push(Node {
            op: add_from(
                &k,
                0,
                10 + 2 * i,
                if i == 0 {
                    Cache::Prefetch
                } else {
                    Cache::Resident
                },
            ),
            after: t.checked_sub(1).into_iter().collect(),
        });
        alternating.push(product(0, 1, 11 + 2 * i, vec![t]));
    }
    let mixed = Dag::new_mixed_pipeline(
        &alternating,
        &[data()],
        commands(),
        &[(code(), &k)],
        &pool(),
    )
    .unwrap();
    let reused = Dag::new_reused_contexts(
        &alternating,
        &[data()],
        commands(),
        &[(code(), &k)],
        &pool(),
    )
    .unwrap();
    let (m_stats, r_stats) = verify_equivalence_and_simulate(&alternating, &mixed, &reused, 128);
    assert_eq!(r_stats, m_stats);
    assert_eq!(r_stats.reused_wds, 0);
}

#[test]
fn seeded_random_mixed_graphs_stress_slot_ring_and_waits() {
    let k = kernel(&[0; 32]);
    let w = weights();
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_u32 = || -> u32 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 32) as u32
    };

    for seed in 0..64u32 {
        let mut nodes = Vec::new();
        let count = 16 + (next_u32() % 56) as usize;
        let mut tpc_seen = false;
        for step in 0..count {
            let kind = next_u32() % 10;
            let mut after = Vec::new();
            if step > 0 {
                let deps = (next_u32() % 3) as usize;
                for _ in 0..deps {
                    let prev = (next_u32() as usize) % step;
                    if !after.contains(&prev) {
                        after.push(prev);
                    }
                }
            }
            let dst = 10 + step;
            let op = match kind {
                0..=3 => product(0, 1, dst, after.clone()).op,
                4 => {
                    let out = Fp32Matrix::new(matrix(dst).address(), 16384, 64);
                    Operation::Fp32(
                        Fp32Gemm::new(64, 64, 64, BLayout::Kn, bf(0), bf(1), out).unwrap(),
                    )
                }
                5..=6 => {
                    let gemm = Gemm::bf16(
                        1,
                        4096,
                        2048,
                        Bf16Matrix::new(matrix(4).address(), 8192, 4096),
                        Bf16Matrix::new(w.address(), w.bytes(), 2048),
                        Bf16Matrix::new(matrix(dst).address(), 4096, 2048),
                    )
                    .unwrap();
                    Operation::Reduction(PairedReduction::bf16(gemm).unwrap())
                }
                _ => {
                    let cache = if !tpc_seen {
                        tpc_seen = true;
                        Cache::Prefetch
                    } else {
                        Cache::Resident
                    };
                    add_from(&k, 0, dst, cache)
                }
            };
            nodes.push(Node { op, after });
        }
        let kernels: Vec<_> = if tpc_seen { vec![(code(), &k)] } else { vec![] };
        let mixed =
            Dag::new_mixed_pipeline(&nodes, &[data(), w], commands(), &kernels, &pool()).unwrap();
        let reused =
            Dag::new_reused_contexts(&nodes, &[data(), w], commands(), &kernels, &pool()).unwrap();
        let (m_stats, r_stats) = verify_equivalence_and_simulate(&nodes, &mixed, &reused, 128);
        assert!(
            r_stats.sched_dmas <= m_stats.sched_dmas,
            "seed {seed}: {r_stats:?} > {m_stats:?}"
        );
    }
}

#[test]
fn negative_bounds_and_corrupted_dynamic_ecb_are_rejected() {
    let canon = mme_context(CMD_COMMIT);
    // 1. dynamic_reused_mme rejects invalid counts and mismatched slice lengths.
    assert!(matches!(
        dynamic_reused_mme(&[], 0, 64),
        Err(PacketError::Length)
    ));
    assert!(matches!(
        dynamic_reused_mme(&canon.repeat(65), 65, 64),
        Err(PacketError::Length)
    ));
    assert!(matches!(
        dynamic_reused_mme(&canon[..8], 1, 64),
        Err(PacketError::Length)
    ));
    assert!(matches!(
        dynamic_reused_mme(&canon.repeat(3), 2, 64),
        Err(PacketError::Length)
    ));

    // 2. Missing publication ancestry is still rejected identically to MixedPipeline.
    let mut nodes = make_mixed_compact_graph(1, 3, 2, 8);
    let first = nodes
        .iter()
        .position(|n| matches!(n.op, Operation::CompactMme(_)))
        .unwrap();
    let saved = nodes[first - 1].after.clone();
    nodes[first - 1].after.clear();
    assert!(prepare_compact(&nodes, Some(weights()), Fusion::ReusedContexts, 128).is_err());
    nodes[first - 1].after = saved;
    nodes[first + 2].after.clear();
    assert!(prepare_compact(&nodes, Some(weights()), Fusion::ReusedContexts, 128).is_err());

    // 3. Offline Dag::new_reused_contexts rejects Compact trains (must use live Compact owner).
    let train_only = vec![compact_train(4, 0, 10, vec![])];
    assert!(Dag::new_reused_contexts(&train_only, &[data()], commands(), &[], &pool()).is_err());

    // 4. Independent dynamic-ECB walker rejects malformed/corrupted dynamic ECBs.
    let base_nodes: Vec<Node> = (0..4).map(|i| product(0, 1, 10 + i, vec![])).collect();
    let valid = Dag::new_reused_contexts(&base_nodes, &[data()], commands(), &[], &pool()).unwrap();
    assert_eq!(valid.mme_context_dma_stats().unwrap().sched_dmas, 1);

    let Dispatch::Single(job, d, _) = valid.dispatches[0] else {
        panic!("expected single MME pipeline dispatch");
    };
    let ecb_off = (job.ecb - valid.storage.address() as u32) as usize;
    assert_eq!(d, 1);

    let corrupt_and_check = |mutate: &dyn Fn(&mut [u32])| {
        let mut bad =
            Dag::new_reused_contexts(&base_nodes, &[data()], commands(), &[], &pool()).unwrap();
        let mut words: Vec<u32> = bad.image[ecb_off..ecb_off + 256]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        mutate(&mut words);
        for (dst, src) in bad.image[ecb_off..ecb_off + 256]
            .chunks_exact_mut(4)
            .zip(words)
        {
            dst.copy_from_slice(&src.to_le_bytes());
        }
        assert!(bad.mme_context_dma_stats().is_err());
    };

    // dma_comp = 2 (unsupported / outside {0, 1})
    corrupt_and_check(&|w| w[4] = 2 | YIELD | (2 << 5));
    // Underflow: second WD also has dma_comp = 1 when only 1 SCHED_DMA was issued
    corrupt_and_check(&|w| w[5] = 2 | YIELD | (1 << 5));
    // Leftover unconsumed DMA: WD 0 has dma_comp = 0 leaving 1 DMA unretired
    corrupt_and_check(&|w| w[4] = 2 | YIELD);
    // Out-of-bounds DCCM destination offset (slot 8 -> offset 288)
    corrupt_and_check(&|w| w[2] = 3 | YIELD | (2 << 5) | (36 << 8) | (288 << 18));
    // Bad recipe base index (addr_index = 1 instead of 2)
    corrupt_and_check(&|w| w[2] = 3 | YIELD | (1 << 5) | (36 << 8));
    // Nonzero padding word after trailing NOP
    corrupt_and_check(&|w| w[63] = 1);
    // Missing leading NOP | SWITCH
    corrupt_and_check(&|w| w[1] = NOP);
}

#[test]
fn replay_rejects_loads_into_the_wrong_slot() {
    use crate::packets::dag::markers::{check_mme_context_replay, replay_mme_contexts};

    let canon = mme_context(CMD_COMMIT);
    let logical: Vec<u32> = [canon, custom_ctx(1), canon, custom_ctx(2), canon].concat();
    let (ecb, chunks, packed) = dynamic_reused_mme(&logical, 5, 64).unwrap();
    assert_eq!(chunks, 1);
    // Words 2..8 hold three loads. Words 8..13 hold five WDs.
    let dma = |slot: u32| 3 | YIELD | (2 << 5) | (36 << 8) | ((slot * 36) << 18);
    assert_eq!([ecb[2], ecb[4], ecb[6]], [dma(0), dma(1), dma(2)]);
    assert_eq!([ecb[3], ecb[5], ecb[7]], [0, 36, 72]);
    assert_eq!(ecb[10] & !YIELD, 2);
    assert_eq!(ecb[12] & !YIELD, 2);

    let replay = replay_mme_contexts(&ecb).unwrap();
    assert_eq!(replay.sources, [0, 36, 0, 72, 0]);
    assert_eq!(
        (replay.sched_dmas, replay.dma_bytes, replay.reused_wds),
        (3, 108, 2)
    );
    check_mme_context_replay(&ecb, &packed, &logical).unwrap();

    let structural = |mutate: &dyn Fn(&mut [u32])| {
        let mut bad = ecb.clone();
        mutate(&mut bad);
        // Each case keeps the number of loads, retirements and WDs intact.
        assert!(matches!(replay_mme_contexts(&bad), Err(PacketError::Sync)));
        assert!(check_mme_context_replay(&bad, &packed, &logical).is_err());
    };
    // A custom context lands in slot 3 while its WD reads slot 1.
    structural(&|w| w[4] = dma(3));
    // The shared context lands in slot 7 while every reuse reads slot 0.
    structural(&|w| w[2] = dma(7));
    // A second load targets the pinned slot while its first load is queued.
    structural(&|w| w[6] = dma(0));
    // Two queued loads target one slot.
    structural(&|w| w[6] = dma(1));
    // A reuse reads a slot that was never loaded.
    structural(&|w| w[10] |= 5 << 11);
    // A retiring WD reads a slot that an earlier load filled.
    structural(&|w| w[11] = (w[11] & !(7 << 11)) | (1 << 11));

    // Loads reach the right slots with the wrong bytes.
    let mut swapped = ecb.clone();
    swapped.swap(5, 7);
    assert_eq!(
        replay_mme_contexts(&swapped).unwrap().sources,
        [0, 72, 0, 36, 0]
    );
    assert!(matches!(
        check_mme_context_replay(&swapped, &packed, &logical),
        Err(PacketError::Job)
    ));
    // A source outside the packed image, and one off a word boundary.
    let mut outside = ecb.clone();
    outside[7] = 108;
    assert!(matches!(
        check_mme_context_replay(&outside, &packed, &logical),
        Err(PacketError::Job)
    ));
    outside[7] = 74;
    assert!(matches!(
        replay_mme_contexts(&outside),
        Err(PacketError::Job)
    ));
    // A refill overwrites the pinned slot after its load retired. The slot
    // order stays legal, so only the bytes show that the last WD is wrong.
    let customs: Vec<[u32; MME_WORDS]> = (1..=8).map(custom_ctx).collect();
    let long: Vec<u32> = [vec![canon], customs, vec![canon]].concat().concat();
    let (long_ecb, _, long_packed) = dynamic_reused_mme(&long, 10, 64).unwrap();
    check_mme_context_replay(&long_ecb, &long_packed, &long).unwrap();
    let mut pos = 2;
    let (mut loads, mut reads) = (vec![], vec![]);
    while pos < long_ecb.len() {
        match long_ecb[pos] & 0xf {
            3 => {
                loads.push(pos);
                pos += 2;
            }
            2 => {
                reads.push(pos);
                pos += 1;
            }
            _ => pos += 1 + (long_ecb[pos] >> 9) as usize,
        }
    }
    assert_eq!((loads.len(), reads.len()), (9, 10));
    // The ninth load refills slot 1 for the eighth custom context.
    assert_eq!(long_ecb[loads[8]], dma(1));
    assert_eq!(long_ecb[reads[8]], 2 | YIELD | (1 << 5) | (1 << 11));
    let mut overwritten = long_ecb.clone();
    overwritten[loads[8]] = dma(0);
    overwritten[reads[8]] = 2 | YIELD | (1 << 5);
    let replay = replay_mme_contexts(&overwritten).unwrap();
    assert_eq!(replay.sources[9], replay.sources[8]);
    assert_eq!((replay.sched_dmas, replay.reused_wds), (9, 1));
    assert!(matches!(
        check_mme_context_replay(&overwritten, &long_packed, &long),
        Err(PacketError::Job)
    ));

    // The logical list is one context short.
    assert!(matches!(
        check_mme_context_replay(&ecb, &packed, &logical[9..]),
        Err(PacketError::Length)
    ));
}
