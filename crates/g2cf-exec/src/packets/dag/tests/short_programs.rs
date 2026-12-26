// SPDX-License-Identifier: MIT OR Apache-2.0
//! Independent register-state replay verification, deterministic property tests,
//! Compact per-list passthrough proof checks, and fail-closed negative tests for
//! opt-in shorter static MME programs (`Fusion::ShortPrograms`).

use super::*;
use crate::{
    kernel::Kernel,
    packets::{
        engine::{ALL, CHUNK_WORDS, NOP, SWITCH, YIELD},
        mme_program_after,
        train::Train,
    },
    tpc::{KernelSpec, Operand, U32Slice},
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Gemm, Input, PairedReduction};
use g2cf_proto::mme_indirect::{
    COMPACT_RUN_BYTES, CTRL_FLAG_COMPACT_BUCKETS, CTRL_FLAG_RESET_ON_ALLOC_BARRIER,
    CTRL_FLAG_RESET_ON_DISPATCH_ECB, G2cfMmeCompactRun, MODE_PASSTHROUGH,
};

const MME_DESC_BASE: u32 = 0xb008;
const MME_DESC_END: u32 = 0xb2e0;
const MME_SYNC_ADDR0_WORD: usize = 81;
const MME_SYNC_ADDR1_WORD: usize = 83;
// Tier B, Gaudi 2 MME_CTRL_LO_ARCH_NON_TENSOR_END.PERF_EVT_IN/OUT.
const PERF_IN: usize = ((0xb2a4 - MME_DESC_BASE) / 4) as usize;
const PERF_OUT: usize = ((0xb2a8 - MME_DESC_BASE) / 4) as usize;

fn read_words(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(bytes.len() % 4, 0, "unaligned word slice");
    bytes
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

fn big_arena() -> Span {
    Arena::hbm(BASE + (64 << 20), 64 << 20).unwrap().backing()
}

fn sram_arena() -> Span {
    Arena::sram(48 << 20).unwrap().backing()
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ReplayedWd {
    gates: Vec<u32>,
    context: [u32; 9],
    regs: [u32; 182],
    static_bytes: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ReplayedMmeList {
    dispatch_index: usize,
    dynamic_ecb: Vec<u32>,
    engines: [Vec<ReplayedWd>; 2],
    markers: [Vec<[u32; 4]>; 2],
}

#[derive(Clone, Debug)]
pub(super) struct ReplaySummary {
    mme_lists: Vec<ReplayedMmeList>,
    total_static_bytes: u64,
    non_mme_programs: Vec<(usize, Group, Vec<u8>)>,
}

/// Independently parse and replay every QMAN packet, static/dynamic ECB chunk,
/// and ARC `WD_FENCE_AND_EXE` implicit register write in `dag`.
///
/// When `dag` is a `marked()` or `worker_layout()` overlay, pass the original
/// DAG in `recipe_owner` so recipe bases resolve cleanly while ECBs and marker
/// packets resolve inside `dag`.
fn replay_dag(dag: &Dag, recipe_owner: Option<&Dag>) -> ReplaySummary {
    let base_dag = recipe_owner.unwrap_or(dag);
    let mut mme_lists = Vec::new();
    let mut non_mme_programs = Vec::new();
    let mut total_static_bytes = 0u64;

    let read_addr_slice = |addr: u64, len: usize| -> &[u8] {
        let (ov_span, ov_img) = dag.image();
        if addr >= ov_span.address()
            && addr
                .checked_add(len as u64)
                .is_some_and(|end| end <= ov_span.address() + ov_img.len() as u64)
        {
            let off = (addr - ov_span.address()) as usize;
            return &ov_img[off..off + len];
        }
        let (base_span, base_img) = base_dag.image();
        assert!(
            addr >= base_span.address()
                && addr
                    .checked_add(len as u64)
                    .is_some_and(|end| end <= base_span.address() + base_img.len() as u64),
            "address {addr:#x} (+{len}) outside both overlay and base DAG images"
        );
        let off = (addr - base_span.address()) as usize;
        &base_img[off..off + len]
    };

    let jobs_of = |d: &Dispatch| -> Vec<(Job, u32, u32)> {
        match *d {
            Dispatch::Three(_) => panic!("unexpected eDMA work in two-group fixture"),
            Dispatch::Single(j, dc, sc) => vec![(j, dc, sc)],
            Dispatch::ExternalSignal(j) | Dispatch::ExternalWait(j) => vec![(j, 1, 1)],
            Dispatch::Fused(pair)
            | Dispatch::Pipeline(pair)
            | Dispatch::Independent(pair)
            | Dispatch::Prefixed(pair)
            | Dispatch::Forward(pair) => pair.to_vec(),
        }
    };

    let mut list_ordinal = 0u32;
    for (dispatch_index, dispatch) in dag.dispatches.iter().enumerate() {
        for (job, dyn_chunks, st_chunks) in jobs_of(dispatch) {
            if job.group != Group::Mme || job.context.is_none() {
                let bytes = read_addr_slice(job.program, job.program_bytes as usize).to_vec();
                non_mme_programs.push((dispatch_index, job.group, bytes));
                continue;
            }
            assert!(job.per_engine, "MME WD job must be per_engine");
            let ecb_addr = (dag.storage.address() & !0xffff_ffff) | u64::from(job.ecb);
            let dyn_bytes = dyn_chunks as usize * 256;
            let st_bytes = st_chunks as usize * 256;
            let ecb_slice = read_addr_slice(ecb_addr, dyn_bytes + 2 * st_bytes);
            let dyn_words = read_words(&ecb_slice[..dyn_bytes]);

            // 1. Parse dynamic ECB independently.
            assert_eq!(
                dyn_words[0],
                ((dyn_bytes as u32) << 8) | (1 << 5),
                "dynamic LIST_SIZE/topology_start mismatch"
            );
            assert_eq!(dyn_words[1], NOP | SWITCH, "dynamic leading NOP|SWITCH");
            let mut ctx_slots: [Option<[u32; 9]>; 8] = [None; 8];
            let mut dyn_wds = Vec::new();
            let mut p = 2usize;
            while p < dyn_words.len() {
                let w = dyn_words[p];
                let op = w & 0x1f;
                if op == NOP {
                    let pad = (w >> 9) as usize;
                    assert!(p + 1 + pad <= dyn_words.len());
                    assert!(dyn_words[p + 1..p + 1 + pad].iter().all(|&z| z == 0));
                    p += 1 + pad;
                } else if op == (3 | YIELD) {
                    // SCHED_DMA
                    let base_idx = (w >> 5) & 7;
                    let dma_bytes = ((w >> 8) & 0x3ff) as usize;
                    let dst_off = ((w >> 18) & 0x3fff) as usize;
                    let src_off = dyn_words[p + 1] as usize;
                    assert_eq!(base_idx, 2, "MME SCHED_DMA must use base 2");
                    assert_eq!(dma_bytes % 36, 0);
                    assert_eq!(dst_off % 36, 0);
                    let raw = read_addr_slice(job.context.unwrap() + src_off as u64, dma_bytes);
                    let words = read_words(raw);
                    for (k, chunk) in words.chunks_exact(9).enumerate() {
                        let slot = dst_off / 36 + k;
                        ctx_slots[slot] = Some(chunk.try_into().unwrap());
                    }
                    p += 2;
                } else if op & !YIELD == 2 {
                    // WD_FENCE_AND_EXE
                    assert!(((w >> 5) & 7) <= 1);
                    let ctxt_id = ((w >> 11) & 7) as usize;
                    // Verify no patch_en/sig_arc/cond_act/dyn_skip bits set.
                    assert_eq!(
                        w & !((2 | YIELD) | (7 << 5) | (7 << 11)),
                        0,
                        "unexpected WD_FENCE_AND_EXE bits: {w:#010x}"
                    );
                    // Capture before a future DMA reuses this ring entry.
                    dyn_wds.push(ctx_slots[ctxt_id].expect("uninitialized MME context"));
                    p += 1;
                } else {
                    panic!("unexpected dynamic ECB word {w:#010x} at {p}");
                }
            }
            assert!(!dyn_wds.is_empty(), "MME dynamic list must execute >= 1 WD");

            // 2. Replay static ECB + QMAN packets + ARC writes for BOTH engines,
            //    starting from a completely POISONED (None) register bank so any
            //    cross-list carry fails immediately.
            let mut engines_out: [Vec<ReplayedWd>; 2] = [Vec::new(), Vec::new()];
            let mut markers_out: [Vec<[u32; 4]>; 2] = [Vec::new(), Vec::new()];

            for engine in 0..2usize {
                let mut regs: [Option<u32>; 182] = [None; 182];
                let st_start = dyn_bytes + engine * st_bytes;
                let st_words = read_words(&ecb_slice[st_start..st_start + st_bytes]);
                assert_eq!(
                    st_words[0],
                    ((st_bytes as u32) << 8) | (1 << 5),
                    "static LIST_SIZE/topology_start mismatch"
                );
                let mut sp = 1usize;
                let mut wd_idx = 0usize;
                let mut saw_end_switch = false;
                while sp < st_words.len() {
                    let w = st_words[sp];
                    if w == (NOP | SWITCH) {
                        saw_end_switch = true;
                        sp += 1;
                        if sp < st_words.len() {
                            let rem = st_words.len() - sp;
                            assert!(rem < CHUNK_WORDS);
                            assert_eq!(st_words[sp], NOP | (((rem - 1) as u32) << 9));
                            assert!(st_words[sp + 1..].iter().all(|&z| z == 0));
                        }
                        break;
                    }
                    let op = w & 0x1f;
                    if op == NOP {
                        let pad = (w >> 9) as usize;
                        assert!(sp + 1 + pad <= st_words.len());
                        assert!(st_words[sp + 1..sp + 1 + pad].iter().all(|&z| z == 0));
                        sp += 1 + pad;
                        continue;
                    }
                    // STATIC_DESC_V2
                    assert_eq!(
                        w & 0x0f,
                        5,
                        "expected STATIC_DESC_V2 in static ECB, got {w:#010x}"
                    );
                    assert_eq!((w >> 29) & 7, 1, "expected recipe base 1");
                    let has_yield = (w & YIELD) != 0;
                    let cpu_index = (w >> 8) & 0xff;
                    let size = (w >> 16) & 0x1fff;
                    assert!(
                        size >= 8 && size.is_multiple_of(8),
                        "invalid static program size {size}"
                    );
                    let prog_off = st_words[sp + 1];
                    sp += 2;

                    let prog_addr = job.program + u64::from(prog_off);
                    let prog_words = read_words(read_addr_slice(prog_addr, size as usize));

                    if !has_yield {
                        // Marker-only timestamp STATIC_DESC_V2 (injected by marked/worker_layout).
                        assert!(
                            cpu_index == 0 || cpu_index == engine as u32,
                            "unexpected marker cpu_index {cpu_index}"
                        );
                        assert_eq!(prog_words.len(), 4, "marker must be one 16-byte MSG_LONG");
                        assert!(
                            prog_words[1] == 0x8310_0000 || prog_words[1] == 0xa310_0000,
                            "unexpected marker ctl {:#010x}",
                            prog_words[1]
                        );
                        markers_out[engine].push(prog_words.try_into().unwrap());
                        continue;
                    }

                    assert_eq!(cpu_index, ALL, "WD static descriptor must broadcast ALL");
                    assert!(
                        wd_idx < dyn_wds.len(),
                        "more static WDs than dynamic WD_FENCE_AND_EXE entries"
                    );
                    total_static_bytes += u64::from(size);

                    // Parse every QMAN packet in this WD's static program.
                    let mut gates = Vec::new();
                    let mut saw_reg_or_nop = false;
                    let mut qp = 0usize;
                    while qp < prog_words.len() {
                        assert!(qp + 2 <= prog_words.len(), "truncated QMAN packet header");
                        let dw0 = prog_words[qp];
                        let ctl = prog_words[qp + 1];
                        let opcode = (ctl >> 24) & 0x1f;
                        let pred = ctl & 0x1f;
                        let mb = (ctl >> 31) & 1;
                        let swtc = (ctl >> 30) & 1;
                        let eb = (ctl >> 29) & 1;

                        assert_eq!(
                            pred, 0,
                            "static QMAN packet must use pred=0, ctl={ctl:#010x}"
                        );
                        if opcode != 8 {
                            assert_eq!(mb, 1, "static QMAN packet must set MB=1, ctl={ctl:#010x}");
                        }
                        if opcode != 3 {
                            assert_eq!(
                                eb, 0,
                                "non-MSG_LONG static QMAN packet must clear EB=0, ctl={ctl:#010x}"
                            );
                        }

                        let next_qp = match opcode {
                            // PACKET_WREG_32
                            1 => {
                                saw_reg_or_nop = true;
                                assert_eq!(
                                    ctl & 0x0000_00e0,
                                    0,
                                    "WREG_32 must clear reg/reserved bits: {ctl:#010x}"
                                );
                                let reg = (ctl >> 8) & 0xffff;
                                assert!(
                                    (MME_DESC_BASE..MME_DESC_END).contains(&reg)
                                        && (reg - MME_DESC_BASE).is_multiple_of(4),
                                    "WREG_32 register {reg:#06x} out of MME desc range or unaligned"
                                );
                                let idx = ((reg - MME_DESC_BASE) / 4) as usize;
                                regs[idx] = Some(dw0);
                                qp + 2
                            }
                            // PACKET_WREG_BULK
                            2 => {
                                saw_reg_or_nop = true;
                                assert_eq!(
                                    ctl & 0x0000_00e0,
                                    0,
                                    "WREG_BULK reserved bits nonzero: {ctl:#010x}"
                                );
                                let size64 = dw0 as usize;
                                assert!(
                                    (1..=91).contains(&size64),
                                    "WREG_BULK size64 {size64} out of range 1..=91"
                                );
                                let reg = (ctl >> 8) & 0xffff;
                                assert!(
                                    reg.is_multiple_of(8),
                                    "WREG_BULK reg {reg:#06x} must be 8-byte aligned"
                                );
                                assert!(
                                    reg >= MME_DESC_BASE && reg + 8 * size64 as u32 <= MME_DESC_END,
                                    "WREG_BULK [{reg:#06x}, +{size64}*8) out of MME desc range"
                                );
                                let end = qp + 2 + 2 * size64;
                                assert!(end <= prog_words.len(), "truncated WREG_BULK payload");
                                let start_idx = ((reg - MME_DESC_BASE) / 4) as usize;
                                for k in 0..2 * size64 {
                                    regs[start_idx + k] = Some(prog_words[qp + 2 + k]);
                                }
                                end
                            }
                            // PACKET_NOP
                            0x0a => {
                                saw_reg_or_nop = true;
                                assert_eq!(dw0, 0, "NOP dw0 must be 0");
                                assert_eq!(ctl & 0x00ff_ffff, 0, "NOP ctl reserved bits nonzero");
                                qp + 2
                            }
                            // PACKET_MSG_LONG (gates or packed worker start timestamp)
                            3 => {
                                assert!(qp + 4 <= prog_words.len(), "truncated MSG_LONG");
                                assert!(
                                    !saw_reg_or_nop,
                                    "MSG_LONG gate/marker must precede register writes"
                                );
                                if ctl == 0x8310_0000 {
                                    markers_out[engine]
                                        .push(prog_words[qp..qp + 4].try_into().unwrap());
                                } else {
                                    gates.extend_from_slice(&prog_words[qp..qp + 4]);
                                }
                                qp + 4
                            }
                            // PACKET_FENCE (qman_fence3 gate)
                            8 => {
                                assert!(!saw_reg_or_nop, "FENCE gate must precede register writes");
                                assert_eq!([dw0, ctl], qman_fence3(), "unexpected FENCE gate");
                                gates.extend_from_slice(&prog_words[qp..qp + 2]);
                                qp + 2
                            }
                            other => panic!("unexpected QMAN opcode {other:#x} at word {qp}"),
                        };

                        let is_last = next_qp == prog_words.len();
                        assert_eq!(
                            swtc == 1,
                            is_last,
                            "SWTC must be set strictly on the final QMAN packet (is_last={is_last}, ctl={ctl:#010x})"
                        );
                        qp = next_qp;
                    }

                    // Every list's WD 0 must populate all 182 architectural registers
                    // without any cross-list carry.
                    if wd_idx == 0 {
                        assert!(
                            regs.iter().all(Option::is_some),
                            "WD 0 on engine {engine} did not write all 182 architectural registers"
                        );
                    }

                    // Simulate ARC WD_FENCE_AND_EXE implicit register writes before CMD_COMMIT:
                    // 0xb14c (word 81) and 0xb154 (word 83) are unconditionally overwritten
                    // with this WD's dynamic SOB address.
                    let ctx = dyn_wds[wd_idx];
                    let sob_lbw = 0x1000_0000
                        | ((list_ordinal & 0xfff) << 16)
                        | ((wd_idx as u32 & 0xff) << 8)
                        | (engine as u32);
                    regs[MME_SYNC_ADDR0_WORD] = Some(sob_lbw);
                    regs[MME_SYNC_ADDR1_WORD] = Some(sob_lbw);

                    let committed: [u32; 182] = std::array::from_fn(|k| {
                        regs[k].unwrap_or_else(|| {
                            panic!(
                                "uninitialized register word {k} ({:#06x}) at list {list_ordinal} wd {wd_idx} engine {engine}",
                                MME_DESC_BASE + 4 * k as u32
                            )
                        })
                    });

                    engines_out[engine].push(ReplayedWd {
                        gates,
                        context: ctx,
                        regs: committed,
                        static_bytes: size,
                    });
                    wd_idx += 1;
                }
                assert!(saw_end_switch, "static ECB missing terminating NOP|SWITCH");
                assert_eq!(
                    wd_idx,
                    dyn_wds.len(),
                    "static WD count ({wd_idx}) != dynamic WD count ({})",
                    dyn_wds.len()
                );
            }

            mme_lists.push(ReplayedMmeList {
                dispatch_index,
                dynamic_ecb: dyn_words,
                engines: engines_out,
                markers: markers_out,
            });
            list_ordinal += 1;
        }
    }

    ReplaySummary {
        mme_lists,
        total_static_bytes,
        non_mme_programs,
    }
}

pub(super) fn assert_mme_descriptors_match(dag: &Dag, recipe_owner: Option<&Dag>, nodes: &[Node]) {
    let base = recipe_owner.unwrap_or(dag);
    let replay = replay_dag(dag, recipe_owner);
    let mut expected_lists = 0usize;
    for (dispatch_index, info) in base.dispatch_map().unwrap().iter().enumerate() {
        let DispatchInfo::Work { tile: 0, .. } = *info else {
            continue;
        };
        let ids = base.dispatch_nodes(dispatch_index).unwrap();
        let mme_ids: Vec<usize> = ids
            .iter()
            .copied()
            .filter(|&id| matches!(nodes[id].op, Operation::Gemm(_) | Operation::Fp32(_)))
            .collect();
        if mme_ids.is_empty() {
            continue;
        }
        let list = &replay.mme_lists[expected_lists];
        assert_eq!(list.dispatch_index, dispatch_index);
        for (engine, wds) in list.engines.iter().enumerate() {
            let mut idx = 0usize;
            for &id in &mme_ids {
                let tiles = match &nodes[id].op {
                    Operation::Gemm(g) => g.tile_count(),
                    Operation::Fp32(g) => g.tile_count(),
                    _ => unreachable!(),
                };
                for tile in 0..tiles {
                    let want = match &nodes[id].op {
                        Operation::Gemm(g) => {
                            *g.descriptor(tile, engine as u32, 0).unwrap().words()
                        }
                        Operation::Fp32(g) => {
                            *g.descriptor(tile, engine as u32, 0).unwrap().words()
                        }
                        _ => unreachable!(),
                    };
                    let got = &wds[idx];
                    for (k, &expected) in want.iter().enumerate() {
                        if k == MME_SYNC_ADDR0_WORD || k == MME_SYNC_ADDR1_WORD {
                            assert_eq!(expected, 0);
                            continue;
                        }
                        assert_eq!(
                            got.regs[k], expected,
                            "MME reg {k} mismatch at dispatch {dispatch_index} cp {engine} wd {idx}"
                        );
                    }
                    idx += 1;
                }
            }
            assert_eq!(idx, wds.len());
        }
        expected_lists += 1;
    }
    assert_eq!(expected_lists, replay.mme_lists.len());
    if recipe_owner.is_none() {
        let by_engine: [u64; 2] = std::array::from_fn(|cp| {
            replay
                .mme_lists
                .iter()
                .flat_map(|list| &list.engines[cp])
                .map(|wd| u64::from(wd.static_bytes))
                .sum()
        });
        assert_eq!(dag.mme_static_program_bytes().unwrap(), by_engine);
    }
}

pub(super) fn assert_full_vs_short_equivalent(
    full: &Dag,
    short: &Dag,
) -> (ReplaySummary, ReplaySummary) {
    assert_eq!(
        full.increments(),
        short.increments(),
        "barrier count mismatch"
    );
    assert_eq!(full.counters(), short.counters(), "SM counter mismatch");
    assert_eq!(
        full.stock_mme_wds(),
        short.stock_mme_wds(),
        "stock_mme_wds mismatch"
    );
    assert_eq!(
        full.configuration(),
        short.configuration(),
        "SM monitor configuration mismatch"
    );
    assert_eq!(full.needs_h6(), short.needs_h6());
    assert_eq!(full.uses_compact_mme(), short.uses_compact_mme());
    assert_eq!(full.tpc_train_lengths(), short.tpc_train_lengths());
    assert_eq!(full.windows, short.windows);
    assert_eq!(full.schedule_report(), short.schedule_report());
    assert_eq!(full.dispatch_map(), short.dispatch_map());
    assert_eq!(full.dispatches.len(), short.dispatches.len());
    if let (Some(pf), Some(ps)) = (full.compact_plan(), short.compact_plan()) {
        assert_eq!(pf.cfg, ps.cfg);
        assert_eq!(pf.table_bytes, ps.table_bytes);
        assert_eq!(pf.total_mme_wds, ps.total_mme_wds);
        assert_eq!(pf.compact_wds, ps.compact_wds);
        assert_eq!(pf.passthrough_wds, ps.passthrough_wds);
        assert_eq!(pf.resets_wd_seq, ps.resets_wd_seq);
        assert_eq!(pf.passthrough_zero_spans, ps.passthrough_zero_spans);
    }

    let rf = replay_dag(full, None);
    let rs = replay_dag(short, None);
    for (dag, replay) in [(full, &rf), (short, &rs)] {
        let by_engine: [u64; 2] = std::array::from_fn(|cp| {
            replay
                .mme_lists
                .iter()
                .flat_map(|list| &list.engines[cp])
                .map(|wd| u64::from(wd.static_bytes))
                .sum()
        });
        assert_eq!(dag.mme_static_program_bytes().unwrap(), by_engine);
        assert_eq!(by_engine.iter().sum::<u64>(), replay.total_static_bytes);
    }
    assert_eq!(rf.non_mme_programs, rs.non_mme_programs);
    assert_eq!(rf.mme_lists.len(), rs.mme_lists.len());
    for (lf, ls) in rf.mme_lists.iter().zip(&rs.mme_lists) {
        assert_eq!(lf.dispatch_index, ls.dispatch_index);
        assert_eq!(lf.dynamic_ecb, ls.dynamic_ecb, "dynamic ECB differs");
        for engine in 0..2 {
            assert_eq!(lf.engines[engine].len(), ls.engines[engine].len());
            for (wd_idx, (wf, ws)) in lf.engines[engine]
                .iter()
                .zip(&ls.engines[engine])
                .enumerate()
            {
                assert_eq!(wf.gates, ws.gates, "gate prefix mismatch at wd {wd_idx}");
                assert_eq!(wf.context, ws.context, "context mismatch at wd {wd_idx}");
                assert_eq!(
                    wf.regs, ws.regs,
                    "committed 182-dword register state mismatch at list {} engine {engine} wd {wd_idx}",
                    lf.dispatch_index
                );
                if wd_idx == 0 {
                    assert_eq!(
                        wf.static_bytes, ws.static_bytes,
                        "WD 0 must remain full 736B + gates"
                    );
                } else {
                    assert!(
                        ws.static_bytes <= wf.static_bytes,
                        "short WD {wd_idx} ({}) exceeded full ({})",
                        ws.static_bytes,
                        wf.static_bytes
                    );
                }
            }
        }
    }
    assert!(rs.total_static_bytes <= rf.total_static_bytes);

    // Also verify `marked()` and `worker_layout(false/true)` replay identically.
    let mark_off = 9 << 20;
    for (label, dag) in [("full", full), ("short", short)] {
        let m_span = span(mark_off, (dag.marker_pages() * PAGE) as u64);
        let marked = dag.marked(m_span).unwrap_or_else(|e| {
            panic!("{label} marked() failed: {e}");
        });
        let rm = replay_dag(&marked, Some(dag));
        let base_r = if label == "full" { &rf } else { &rs };
        assert_eq!(rm.mme_lists.len(), base_r.mme_lists.len());
        for (a, b) in rm.mme_lists.iter().zip(&base_r.mme_lists) {
            assert_eq!(
                a.engines, b.engines,
                "{label} marked replay changed MME state"
            );
        }
        for packed in [false, true] {
            let w_pages = dag.worker_layout_pages(packed);
            let w_span = span(mark_off, (w_pages * PAGE) as u64);
            let (wdag, _slots) = dag.worker_layout(w_span, packed).unwrap_or_else(|e| {
                panic!("{label} worker_layout(packed={packed}) failed: {e}");
            });
            let rw = replay_dag(&wdag, Some(dag));
            assert_eq!(rw.mme_lists.len(), base_r.mme_lists.len());
            for (a, b) in rw.mme_lists.iter().zip(&base_r.mme_lists) {
                for engine in 0..2 {
                    assert_eq!(a.engines[engine].len(), b.engines[engine].len());
                    for (wf, ws) in a.engines[engine].iter().zip(&b.engines[engine]) {
                        assert_eq!(wf.gates, ws.gates);
                        assert_eq!(wf.context, ws.context);
                        assert_eq!(
                            wf.regs, ws.regs,
                            "{label} worker_layout(packed={packed}) changed MME register state"
                        );
                    }
                    assert!(
                        !a.markers[engine].is_empty(),
                        "{label} worker_layout(packed={packed}) missing timestamp markers on engine {engine}"
                    );
                }
            }
        }
    }

    (rf, rs)
}

struct SplitMix64(u64);
impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn range(&mut self, upper: usize) -> usize {
        (self.next() as usize) % upper
    }
}

pub(super) fn replay_delta_words(prev: &[u32; 182], program: &[u32]) -> ([u32; 182], usize) {
    let mut regs = *prev;
    // Poison ARC-overwritten words to prove the delta never relies on them staying zero.
    regs[MME_SYNC_ADDR0_WORD] = 0xdead_beef;
    regs[MME_SYNC_ADDR1_WORD] = 0xdead_c0de;
    let mut qp = 0usize;
    let mut packets = 0usize;
    while qp < program.len() {
        let dw0 = program[qp];
        let ctl = program[qp + 1];
        let opcode = (ctl >> 24) & 0x1f;
        assert_eq!(ctl & 0x1f, 0);
        assert_eq!((ctl >> 31) & 1, 1);
        assert_eq!((ctl >> 29) & 1, 0);
        let next = match opcode {
            1 => {
                assert_eq!(ctl & 0xe0, 0);
                let reg = (ctl >> 8) & 0xffff;
                assert!(
                    (MME_DESC_BASE..MME_DESC_END).contains(&reg)
                        && (reg - MME_DESC_BASE).is_multiple_of(4)
                );
                regs[((reg - MME_DESC_BASE) / 4) as usize] = dw0;
                qp + 2
            }
            2 => {
                assert_eq!(ctl & 0xe0, 0);
                let size64 = dw0 as usize;
                let reg = (ctl >> 8) & 0xffff;
                assert!((1..=91).contains(&size64) && reg.is_multiple_of(8));
                assert!(reg >= MME_DESC_BASE && reg + 8 * size64 as u32 <= MME_DESC_END);
                let start = ((reg - MME_DESC_BASE) / 4) as usize;
                for k in 0..2 * size64 {
                    regs[start + k] = program[qp + 2 + k];
                }
                qp + 2 + 2 * size64
            }
            0x0a => {
                assert_eq!(dw0, 0);
                assert_eq!(ctl & 0x00ff_ffff, 0);
                qp + 2
            }
            other => panic!("unexpected opcode {other:#x}"),
        };
        assert_eq!(((ctl >> 30) & 1) == 1, next == program.len());
        packets += 1;
        qp = next;
    }
    // Simulate ARC unconditional write before commit.
    regs[MME_SYNC_ADDR0_WORD] = 0;
    regs[MME_SYNC_ADDR1_WORD] = 0;
    (regs, packets)
}

/// Independent O(N^2) reference DP over 0..=182 to cross-check optimality of
/// `mme_program_after` on arbitrary dirty patterns.
fn reference_min_words(dirty: &[bool; 182]) -> u32 {
    let mut dp = [u32::MAX / 2; 183];
    dp[0] = 0;
    for i in 0..182 {
        if !dirty[i] {
            dp[i + 1] = dp[i + 1].min(dp[i]);
        }
        // WREG_32 covering [i, i + 1)
        dp[i + 1] = dp[i + 1].min(dp[i] + 2);
        // WREG_BULK covering [i, j) when i and j are even and j >= i + 2
        if i % 2 == 0 {
            for j in (i + 2..=182).step_by(2) {
                dp[j] = dp[j].min(dp[i] + 2 + (j - i) as u32);
            }
        }
    }
    if dp[182] == 0 { 2 } else { dp[182].min(184) }
}

fn valid_base_desc() -> [u32; 182] {
    *Gemm::bf16(64, 64, 64, bf(0), bf(1), bf(2))
        .unwrap()
        .descriptor(0, 0, 0)
        .unwrap()
        .words()
}

#[test]
fn mme_event_words_after_null_commands_require_a_fresh_list() {
    let prev = valid_base_desc();
    let mut next = prev;
    next[2] += 8192; // Only COut0 changes within this list.
    let delta = mme_program_after(&prev, &next).unwrap();
    let full = crate::packets::mme_program(&next).unwrap();
    assert_eq!(replay_delta_words(&prev, &delta).0, next);

    // Both a Queue 0 barrier and an ECB signal issue NULL_DESC. Model
    // just their two event writes, independently of their other effects.
    for payload in [0xe000, 0xffff] {
        let mut stale = prev;
        stale[PERF_IN] = 0x87f5_0000 | payload;
        stale[PERF_OUT] = 0x8ff9_0000 | payload;
        let (carried, _) = replay_delta_words(&stale, &delta);
        assert_eq!(carried[PERF_IN..=PERF_OUT], stale[PERF_IN..=PERF_OUT]);
        assert_ne!(carried, next);
        assert_eq!(replay_delta_words(&stale, &full).0, next);
    }
}

#[test]
fn mme_program_after_unit_and_optimality_checks() {
    let base = valid_base_desc();

    // 1. Identical descriptor -> single 8-byte NOP | MB | SWTC.
    let nop = mme_program_after(&base, &base).unwrap();
    assert_eq!(nop, vec![0, 0xca00_0000]);
    let (replayed, pkts) = replay_delta_words(&base, &nop);
    assert_eq!(replayed, base);
    assert_eq!(pkts, 1);

    // 2. Single low-address change (COUT0 lo, word 2) -> single WREG_32 (8 bytes).
    let mut one_addr = base;
    one_addr[2] += 8192;
    let p = mme_program_after(&base, &one_addr).unwrap();
    assert_eq!(p.len(), 2);
    assert_eq!(p[1], (1 << 31) | (1 << 30) | (1 << 24) | (0xb010 << 8));
    assert_eq!(replay_delta_words(&base, &p).0, one_addr);

    // 3. 64-bit address crossing a 4 GiB boundary (words 4 and 5 both change) -> 1-qword WREG_BULK (16 bytes).
    let mut hi_cross = base;
    let new_a: u64 = 0x1001_6001_0000_0000;
    hi_cross[4] = new_a as u32;
    hi_cross[5] = (new_a >> 32) as u32;
    let p = mme_program_after(&base, &hi_cross).unwrap();
    assert_eq!(p.len(), 4);
    assert_eq!(p[0], 1);
    assert_eq!(p[1], (1 << 31) | (1 << 30) | (2 << 24) | (0xb018 << 8));
    assert_eq!(replay_delta_words(&base, &p).0, hi_cross);

    // 4. Bridging [80, 82] across ARC-overwritten word 81 -> 1 WREG_BULK (2 qwords, 24 bytes, 1 pkt)
    //    vs 2 WREG_32 (16 bytes, 2 pkts) -> 2 WREG_32 wins on bytes!
    let mut sync_pair = base;
    sync_pair[80] ^= 1;
    sync_pair[82] ^= 1;
    let p = mme_program_after(&base, &sync_pair).unwrap();
    assert_eq!(p.len(), 4);
    assert_eq!(replay_delta_words(&base, &p), (sync_pair, 2));

    // 5. Bridging [78, 79, 80, 82] -> WREG_BULK(78..84) = 8 words (1 pkt) vs WREG_BULK(78..80)+2*WREG_32 = 8 words (3 pkts).
    let mut sync_bridge = base;
    sync_bridge[78] ^= 1;
    sync_bridge[79] ^= 1;
    sync_bridge[80] ^= 1;
    sync_bridge[82] ^= 1;
    let p = mme_program_after(&base, &sync_bridge).unwrap();
    assert_eq!(p.len(), 8);
    assert_eq!(replay_delta_words(&base, &p), (sync_bridge, 1));

    // 6. All non-COut1, non-sync words changed -> 90-qword WREG_BULK at 0xb010 (182 words = 728 bytes,
    //    skipping unchanged [0, 0] COut1), still strictly shorter than 736B full mme_program.
    let mut all_diff = base;
    for (i, slot) in all_diff.iter_mut().enumerate().skip(8) {
        if i != MME_SYNC_ADDR0_WORD && i != MME_SYNC_ADDR1_WORD {
            *slot = slot.wrapping_add(1);
        }
    }
    all_diff[2] += 4096;
    all_diff[4] += 4096;
    all_diff[6] += 4096;
    let p = mme_program_after(&base, &all_diff).unwrap();
    assert_eq!(p.len(), 182);
    assert_eq!(p[0], 90);
    assert_eq!(p[1], (1 << 31) | (1 << 30) | (2 << 24) | (0xb010 << 8));
    assert_eq!(replay_delta_words(&base, &p), (all_diff, 1));

    // 7. Cross-check optimality and replay exactness against independent O(N^2) DP
    //    on 200 seeded pseudo-random dirty masks across varying densities.
    let mut rng = SplitMix64(0x51a7_cafe_0081_2026);
    for trial in 0..200 {
        let mut curr = base;
        let density_pct = match trial % 5 {
            0 => 2,
            1 => 10,
            2 => 30,
            3 => 65,
            _ => 95,
        };
        let mut dirty = [false; 182];
        for i in 2..182 {
            if i == MME_SYNC_ADDR0_WORD || i == MME_SYNC_ADDR1_WORD {
                continue;
            }
            if rng.range(100) < density_pct {
                // Keep addresses inside valid HBM aperture (0x1001_5000..0x1001_7000).
                if i < 8 {
                    if i % 2 == 0 {
                        curr[i] = curr[i].wrapping_add(4096 * (1 + rng.range(1024) as u32));
                    } else {
                        curr[i] = 0x1001_6000 + (rng.range(2) as u32);
                    }
                } else {
                    curr[i] = curr[i].wrapping_add(1 + rng.range(1000) as u32);
                }
                dirty[i] = curr[i] != base[i];
            }
        }
        let prog = mme_program_after(&base, &curr).unwrap();
        assert_eq!(
            prog.len() as u32,
            reference_min_words(&dirty),
            "suboptimal word count on trial {trial}"
        );
        let (replayed, _) = replay_delta_words(&base, &prog);
        assert_eq!(replayed, curr, "replay mismatch on trial {trial}");
    }
}

#[test]
fn mme_program_after_and_stock_short_negative_fail_closed() {
    let base = valid_base_desc();

    // Non-zero COut1 fails closed on prev and curr.
    for word in [0, 1] {
        let mut bad = base;
        bad[word] = 1;
        assert_eq!(mme_program_after(&base, &bad), Err(PacketError::Address));
        assert_eq!(mme_program_after(&bad, &base), Err(PacketError::Address));
    }

    // Invalid HBM/SRAM address on COut0/A/B fails closed on prev and curr.
    for pair in [2, 4, 6] {
        let mut bad = base;
        bad[pair] = 0;
        bad[pair + 1] = 0;
        assert_eq!(mme_program_after(&base, &bad), Err(PacketError::Address));
        assert_eq!(mme_program_after(&bad, &base), Err(PacketError::Address));
    }

    // Non-zero ARC-overwritten sync object address words (81 or 83) fail closed.
    for word in [MME_SYNC_ADDR0_WORD, MME_SYNC_ADDR1_WORD] {
        let mut bad = base;
        bad[word] = 0x0400_0000;
        assert_eq!(mme_program_after(&base, &bad), Err(PacketError::Job));
        assert_eq!(mme_program_after(&bad, &base), Err(PacketError::Job));
    }

    // Train::stock_short negative bounds and descriptor rejection.
    let cmd = commands();
    let empty_gates = [vec![], vec![]];
    for bad_wds in [0, 1, 65] {
        assert!(Train::stock_short(cmd, bad_wds, &empty_gates, |_, _| Ok(base)).is_err());
    }
    assert!(Train::stock_short(cmd, 2, &[vec![0; 6], vec![]], |_, _| Ok(base)).is_err());
    assert!(Train::stock_short(cmd, 2, &[vec![0; 386], vec![0; 386]], |_, _| Ok(base)).is_err());
    assert!(Train::stock_short(span(0, PAGE as u64), 2, &empty_gates, |_, _| Ok(base)).is_ok());
    // Tiny span that cannot hold even 1 page fails closed.
    let tiny = Arena::hbm(BASE, 2048).unwrap().backing();
    assert!(Train::stock_short(tiny, 2, &empty_gates, |_, _| Ok(base)).is_err());
    // Non-zero sync addr on WD 0 or WD 1 fails closed in Train::stock_short.
    let mut bad_sync = base;
    bad_sync[MME_SYNC_ADDR0_WORD] = 1;
    assert_eq!(
        Train::stock_short(cmd, 2, &empty_gates, |i, _| {
            Ok(if i == 0 { bad_sync } else { base })
        })
        .err(),
        Some(PacketError::Job)
    );
    assert_eq!(
        Train::stock_short(cmd, 2, &empty_gates, |i, _| {
            Ok(if i == 1 { bad_sync } else { base })
        })
        .err(),
        Some(PacketError::Job)
    );
}

#[test]
fn full_vs_short_replay_widths_2_to_64_mixed_dtypes_and_no_cross_list_carry() {
    let k = kernel(&[0; 32]);

    // 1. Dense BF16 single-tile runs across key widths 2..=64 (including chunk
    //    boundaries 30, 31, 32, 62, 63, 64), gated by an upstream TPC node.
    for n in [2usize, 3, 7, 8, 16, 30, 31, 32, 33, 48, 62, 63, 64] {
        let mut nodes = vec![Node {
            op: add(&k, 3, Cache::Prefetch),
            after: vec![],
        }];
        for i in 0..n {
            nodes.push(product(3, 1, 4 + i, vec![0]));
        }
        let full =
            Dag::new_long_runs(&nodes, &[data()], commands(), &[(code(), &k)], &pool()).unwrap();
        let short =
            Dag::new_short_programs(&nodes, &[data()], commands(), &[(code(), &k)], &pool())
                .unwrap();
        let (rf, rs) = assert_full_vs_short_equivalent(&full, &short);
        assert!(
            rs.total_static_bytes < rf.total_static_bytes,
            "expected byte reduction for width {n}: short={} full={}",
            rs.total_static_bytes,
            rf.total_static_bytes
        );
    }

    // 2. Mixed BF16 + FP8-143 (varying biases) + FP32 (Kn & Nk) in a single run,
    //    followed by a barrier and a second identical run (proving no cross-list carry!).
    let arena = big_arena();
    let mut nodes = Vec::new();
    let make_mixed = |nodes: &mut Vec<Node>, base_off: u64, after: Vec<usize>| {
        let a_addr = arena.address() + base_off;
        let b_addr = arena.address() + base_off + (1 << 20);
        let mut c_off = base_off + (2 << 20);
        // 0: BF16 64x64x64
        nodes.push(Node {
            op: Operation::Gemm(
                Gemm::contiguous(
                    64,
                    64,
                    64,
                    Input::Bf16,
                    a_addr,
                    b_addr,
                    arena.address() + c_off,
                )
                .unwrap(),
            ),
            after: after.clone(),
        });
        c_off += 16384;
        // 1: FP8-143 bias (7, 7) 16x512x1024
        nodes.push(Node {
            op: Operation::Gemm(
                Gemm::contiguous(
                    16,
                    512,
                    1024,
                    Input::Fp8_143 {
                        bias_a: 7,
                        bias_b: 7,
                    },
                    a_addr,
                    b_addr,
                    arena.address() + c_off,
                )
                .unwrap(),
            ),
            after: after.clone(),
        });
        c_off += 32768;
        // 2: FP8-143 bias (3, 15) 16x512x1024 (same shape, different FP8 bias + C addr)
        nodes.push(Node {
            op: Operation::Gemm(
                Gemm::contiguous(
                    16,
                    512,
                    1024,
                    Input::Fp8_143 {
                        bias_a: 3,
                        bias_b: 15,
                    },
                    a_addr,
                    b_addr,
                    arena.address() + c_off,
                )
                .unwrap(),
            ),
            after: after.clone(),
        });
        c_off += 32768;
        // 3: FP32 Kn 32x64x64
        nodes.push(Node {
            op: Operation::Fp32(
                Fp32Gemm::new(
                    32,
                    64,
                    64,
                    BLayout::Kn,
                    Bf16Matrix::new(a_addr, 4096, 64),
                    Bf16Matrix::new(b_addr, 8192, 64),
                    Fp32Matrix::new(arena.address() + c_off, 8192, 64),
                )
                .unwrap(),
            ),
            after: after.clone(),
        });
        c_off += 16384;
        // 4: FP32 Nk 32x64x64 (layout switch Kn -> Nk!)
        nodes.push(Node {
            op: Operation::Fp32(
                Fp32Gemm::new(
                    32,
                    64,
                    64,
                    BLayout::Nk,
                    Bf16Matrix::new(a_addr, 4096, 64),
                    Bf16Matrix::new(b_addr, 8192, 64),
                    Fp32Matrix::new(arena.address() + c_off, 8192, 64),
                )
                .unwrap(),
            ),
            after: after.clone(),
        });
        c_off += 16384;
        // 5: Identical shape/A/B FP32 Nk to a new C (only C address changes!)
        nodes.push(Node {
            op: Operation::Fp32(
                Fp32Gemm::new(
                    32,
                    64,
                    64,
                    BLayout::Nk,
                    Bf16Matrix::new(a_addr, 4096, 64),
                    Bf16Matrix::new(b_addr, 8192, 64),
                    Fp32Matrix::new(arena.address() + c_off, 8192, 64),
                )
                .unwrap(),
            ),
            after,
        });
    };
    // List 1 (nodes 0..6) -> control edge -> List 2 (nodes 6..12) -> control edge -> List 3 (nodes 12..18)
    make_mixed(&mut nodes, 0, vec![]);
    make_mixed(&mut nodes, 8 << 20, vec![0]);
    make_mixed(&mut nodes, 16 << 20, vec![6]);

    let full = Dag::new_long_runs(&nodes, &[arena], commands(), &[], &pool()).unwrap();
    let short = Dag::new_short_programs(&nodes, &[arena], commands(), &[], &pool()).unwrap();
    let (rf, rs) = assert_full_vs_short_equivalent(&full, &short);
    assert_eq!(rs.mme_lists.len(), 3);
    // Every list's WD 0 must be a full 736B descriptor (no cross-list carry!).
    for list in &rs.mme_lists {
        for wds in &list.engines {
            assert_eq!(wds[0].static_bytes, 736);
            // Replay starts with unknown registers on each engine in each
            // list. Equal event words cannot identify these distinct WDs.
            for wd in wds {
                assert_eq!(wd.regs[PERF_IN..=PERF_OUT], [0, 0]);
            }
        }
    }
    assert!(rs.total_static_bytes < rf.total_static_bytes);

    // 3. IndependentRun (MME multi-WD run paired with independent TPC) + Reduction + Chain.
    let mut combo = vec![
        Node {
            op: add(&k, 3, Cache::Prefetch),
            after: vec![],
        },
        product(0, 1, 4, vec![]),
        product(0, 1, 5, vec![]),
        product(0, 1, 6, vec![]),
    ];
    // Add a paired reduction after node 1 (must stay full 736B on both WDs).
    let red = PairedReduction::bf16(
        Gemm::bf16(
            1,
            4096,
            2048,
            Bf16Matrix::new(arena.address(), 8192, 4096),
            Bf16Matrix::new(arena.address() + (4 << 20), 16 << 20, 2048),
            Bf16Matrix::new(arena.address() + (24 << 20), 4096, 2048),
        )
        .unwrap(),
    )
    .unwrap();
    combo.push(Node {
        op: Operation::Reduction(red),
        after: vec![1],
    });
    let full_c = Dag::new_long_runs(
        &combo,
        &[data(), arena],
        commands(),
        &[(code(), &k)],
        &pool(),
    )
    .unwrap();
    let short_c = Dag::new_short_programs(
        &combo,
        &[data(), arena],
        commands(),
        &[(code(), &k)],
        &pool(),
    )
    .unwrap();
    assert_eq!(short_c.independent_pairs(), 1);
    let (rfc, rsc) = assert_full_vs_short_equivalent(&full_c, &short_c);
    assert!(rsc.total_static_bytes < rfc.total_static_bytes);
    // Reduction list (second MME list) must keep full 736B on both WDs.
    for wds in &rsc.mme_lists[1].engines {
        assert_eq!(wds[0].static_bytes, 736);
        assert_eq!(wds[1].static_bytes, 736);
    }
}

#[test]
fn proptest_seeded_addresses_tails_layouts_and_varying_descriptors() {
    let hbm = big_arena();
    let sram = sram_arena();
    let k = kernel(&[0; 32]);
    let mut rng = SplitMix64(0x2026_0081_dead_beef);

    let row_choices = [1u32, 7, 13, 32, 63, 64, 65, 97, 128, 129, 193, 256, 257];
    let col_choices = [17u32, 64, 128, 192, 256, 257, 384, 512, 513, 768, 1024];
    let biases = [3u8, 7, 11, 15];

    for case in 0..64 {
        let with_gate = rng.range(2) == 1;
        let mut nodes = Vec::new();
        let after = if with_gate {
            nodes.push(Node {
                op: add(&k, 3, Cache::Prefetch),
                after: vec![],
            });
            vec![0]
        } else {
            vec![]
        };

        // Keep reads in the first half of HBM/SRAM and writes strictly disjoint in the second half.
        let mut c_cursor_hbm = 32u64 << 20;
        let mut c_cursor_sram = 4u64 << 20;
        let target_wds = 2 + rng.range(36); // covers 2..=37 WDs (including multi-chunk > 31)
        let mut wds = 0usize;
        let mut prev_geom: Option<(u32, u32, u32, bool)> = None;

        while wds < target_wds {
            let rem = target_wds - wds;
            // Choose between reusing previous geometry (testing address-only / bias-only / identical deltas)
            // vs random new geometry/dtype/layout/stride/SRAM.
            let mode = rng.range(10);
            if mode == 0 && rem >= 2 {
                // Multi-tile strided BF16 or FP32 product (2..=rem.min(16) tiles).
                let want_tiles = 2 + rng.range(rem.min(16) - 1);
                let fp32 = rng.range(2) == 1;
                let a_stride = if rng.range(2) == 1 { 64 } else { 128 };
                let m = (want_tiles as u32) * 64 - rng.range(17) as u32; // odd row tail!
                let a_bytes = u64::from(m) * u64::from(a_stride) * 2;
                let a_addr = hbm.address() + (rng.range(64) as u64) * 4096;
                let b_addr = hbm.address() + (16 << 20) + (rng.range(64) as u64) * 8192;
                let c_elem = if fp32 { 4 } else { 2 };
                let c_stride = if rng.range(2) == 1 { 64 } else { 96 };
                let c_bytes = u64::from(m) * u64::from(c_stride) * c_elem;
                let c_addr = hbm.address() + c_cursor_hbm;
                c_cursor_hbm += c_bytes.next_multiple_of(4096);
                let op = if fp32 {
                    let layout = if rng.range(2) == 1 {
                        BLayout::Kn
                    } else {
                        BLayout::Nk
                    };
                    let g = Fp32Gemm::new(
                        m,
                        64,
                        64,
                        layout,
                        Bf16Matrix::new(a_addr, a_bytes, a_stride),
                        Bf16Matrix::new(b_addr, 8192, 64),
                        Fp32Matrix::new(c_addr, c_bytes, c_stride),
                    )
                    .unwrap();
                    let t = g.tile_count() as usize;
                    if t > rem {
                        continue;
                    }
                    wds += t;
                    Operation::Fp32(g)
                } else {
                    let g = Gemm::bf16(
                        m,
                        64,
                        64,
                        Bf16Matrix::new(a_addr, a_bytes, a_stride),
                        Bf16Matrix::new(b_addr, 8192, 64),
                        Bf16Matrix::new(c_addr, c_bytes, c_stride),
                    )
                    .unwrap();
                    let t = g.tile_count() as usize;
                    if t > rem {
                        continue;
                    }
                    wds += t;
                    Operation::Gemm(g)
                };
                nodes.push(Node {
                    op,
                    after: after.clone(),
                });
                prev_geom = None;
                continue;
            }

            let (rows, k_dim, cols, is_fp32) = match prev_geom {
                Some(prev) if mode < 4 => prev,
                _ => {
                    let r = row_choices[rng.range(row_choices.len())];
                    let c = col_choices[rng.range(col_choices.len())];
                    let k_d = if rng.range(2) == 1 { 64 } else { 128 };
                    let fp32 = rng.range(3) == 0;
                    (r, k_d, c, fp32)
                }
            };

            // Pick HBM or SRAM for A/B/C (validating high-word transitions HBM <-> SRAM!).
            let use_sram_c =
                rng.range(6) == 0 && (u64::from(rows) * u64::from(cols) * 4) < (256 << 10);
            let use_sram_a = rng.range(6) == 0;
            let a_base = if use_sram_a {
                sram.address() + (rng.range(16) as u64) * 4096
            } else {
                hbm.address() + (rng.range(128) as u64) * 4096
            };
            let b_base = hbm.address() + (16 << 20) + (rng.range(128) as u64) * 4096;

            if is_fp32 {
                let layout = if rng.range(2) == 1 {
                    BLayout::Kn
                } else {
                    BLayout::Nk
                };
                let lda = k_dim + if rng.range(3) == 0 { 64 } else { 0 };
                let ldb = if layout == BLayout::Kn { cols } else { k_dim };
                let ldc = cols + if rng.range(3) == 0 { 32 } else { 0 };
                let a_bytes = u64::from(rows) * u64::from(lda) * 2;
                let b_bytes = u64::from(if layout == BLayout::Kn { k_dim } else { cols })
                    * u64::from(ldb)
                    * 2;
                let c_bytes = u64::from(rows) * u64::from(ldc) * 4;
                let c_addr = if use_sram_c {
                    let a = sram.address() + c_cursor_sram;
                    c_cursor_sram += c_bytes.next_multiple_of(4096);
                    a
                } else {
                    let a = hbm.address() + c_cursor_hbm;
                    c_cursor_hbm += c_bytes.next_multiple_of(4096);
                    a
                };
                let Ok(g) = Fp32Gemm::new(
                    rows,
                    k_dim,
                    cols,
                    layout,
                    Bf16Matrix::new(a_base, a_bytes, lda),
                    Bf16Matrix::new(b_base, b_bytes, ldb),
                    Fp32Matrix::new(c_addr, c_bytes, ldc),
                ) else {
                    continue;
                };
                let t = g.tile_count() as usize;
                if t > rem {
                    continue;
                }
                wds += t;
                prev_geom = Some((rows, k_dim, cols, true));
                nodes.push(Node {
                    op: Operation::Fp32(g),
                    after: after.clone(),
                });
            } else {
                let (input, fk, fn_cols) = if rng.range(3) == 0 && k_dim % 128 == 0 && cols == 1024
                {
                    (
                        Input::Fp8_143 {
                            bias_a: biases[rng.range(biases.len())],
                            bias_b: biases[rng.range(biases.len())],
                        },
                        k_dim,
                        1024,
                    )
                } else {
                    (Input::Bf16, k_dim, cols)
                };
                let c_bytes = u64::from(rows) * u64::from(fn_cols) * 2;
                let c_addr = if use_sram_c {
                    let a = sram.address() + c_cursor_sram;
                    c_cursor_sram += c_bytes.next_multiple_of(4096);
                    a
                } else {
                    let a = hbm.address() + c_cursor_hbm;
                    c_cursor_hbm += c_bytes.next_multiple_of(4096);
                    a
                };
                let Ok(g) = Gemm::contiguous(rows, fk, fn_cols, input, a_base, b_base, c_addr)
                else {
                    continue;
                };
                let t = g.tile_count() as usize;
                if t > rem {
                    continue;
                }
                wds += t;
                prev_geom = Some((rows, k_dim, cols, false));
                nodes.push(Node {
                    op: Operation::Gemm(g),
                    after: after.clone(),
                });
            }
        }

        let buffers = [data(), hbm, sram];
        let kernels: Vec<_> = if with_gate {
            vec![(code(), &k)]
        } else {
            vec![]
        };
        let full = Dag::new_long_runs(&nodes, &buffers, commands(), &kernels, &pool())
            .unwrap_or_else(|e| panic!("proptest case {case} full build failed: {e}"));
        let short = Dag::new_short_programs(&nodes, &buffers, commands(), &kernels, &pool())
            .unwrap_or_else(|e| panic!("proptest case {case} short build failed: {e}"));
        assert_full_vs_short_equivalent(&full, &short);
    }
}

fn pub_code() -> Span {
    span(13 << 20, 65536)
}

fn route_writer(words: u32, offset: u64, after: Vec<usize>) -> Node {
    let slice = U32Slice {
        output: 0,
        offset_scalar: 0,
        words,
    };
    let auth = KernelSpec {
        text_sha384: sha384(&[0; 64]),
        operands: &[Operand::Output(Element::U32)],
        scalar_words: 1,
        validate: |_, _, _| Ok(()),
    }
    .authenticate_u32_slice(Kernel::binary(&[0; 64]).unwrap(), slice)
    .unwrap();
    let (dst, off) = slice
        .descriptor(
            matrix(32),
            matrix(32)
                .subspan(4 * offset, 4 * u64::from(words))
                .unwrap(),
        )
        .unwrap();
    Node {
        op: Operation::Tpc(
            auth.launch(
                &[data(), pub_code()],
                pub_code(),
                &[dst],
                &[off],
                IndexSpace {
                    base: [0; 5],
                    grid: [1; 5],
                    box_size: [1; 5],
                    first_tpc: 0,
                },
                Cache::Prefetch,
            )
            .unwrap(),
        ),
        after,
    }
}

fn compact_train(slots: u32, offset: u64, dst: usize, after: Vec<usize>) -> Node {
    let len = u64::from(slots) * 128;
    Node {
        op: Operation::CompactMme(
            CompactTrain::packed(
                64,
                64,
                1,
                slots,
                &[(slots, Input::Bf16)],
                matrix(7).subspan(0, len).unwrap(),
                matrix(8),
                1,
                matrix(dst).subspan(0, len).unwrap(),
                matrix(32)
                    .subspan(4 * offset, 4 * u64::from(slots))
                    .unwrap(),
            )
            .unwrap(),
        ),
        after,
    }
}

fn prepare_compact(
    nodes: &[Node],
    extra_buf: Option<Span>,
    policy: Fusion,
    depth: u32,
) -> Result<Dag> {
    let pages = Dag::page_count(nodes)?;
    let mut buffers = vec![data()];
    if let Some(b) = extra_buf {
        buffers.push(b);
    }
    Dag::new_with_capabilities(
        nodes,
        &buffers,
        span(0, (pages * PAGE) as u64),
        &[
            KernelBinding::from_authenticated(code(), &kernel(&[0; 32])),
            KernelBinding::from_authenticated(pub_code(), &kernel(&[0; 64])),
        ],
        &pool(),
        None,
        Signaling::Fused {
            table: Some(span(10 << 20, PAGE as u64)),
            depth,
            policy,
        },
    )
}

/// Extract raw per-WD static program bytes for an MME list so we can prove
/// Compact routed trains are byte-for-byte unchanged between LongRuns and ShortPrograms.
fn raw_mme_list_programs(dag: &Dag, list_idx: usize) -> Vec<Vec<u8>> {
    let mut seen = 0usize;
    let (_, img) = dag.image();
    for d in &dag.dispatches {
        let jobs: Vec<(Job, u32, u32)> = match *d {
            Dispatch::Three(_) => panic!("unexpected eDMA work in two-group fixture"),
            Dispatch::Single(j, dc, sc) => vec![(j, dc, sc)],
            Dispatch::ExternalSignal(j) | Dispatch::ExternalWait(j) => vec![(j, 1, 1)],
            Dispatch::Fused(p)
            | Dispatch::Pipeline(p)
            | Dispatch::Independent(p)
            | Dispatch::Prefixed(p)
            | Dispatch::Forward(p) => p.to_vec(),
        };
        for (job, dc, sc) in jobs {
            if job.group != Group::Mme || job.context.is_none() {
                continue;
            }
            if seen == list_idx {
                let ecb_off = (job.ecb - dag.storage.address() as u32) as usize;
                let dyn_bytes = dc as usize * 256;
                let st_bytes = sc as usize * 256;
                let prog_base = (job.program - dag.storage.address()) as usize;
                let mut out = Vec::new();
                for engine in 0..2 {
                    let st = read_words(
                        &img[ecb_off + dyn_bytes + engine * st_bytes
                            ..ecb_off + dyn_bytes + (engine + 1) * st_bytes],
                    );
                    let mut sp = 1;
                    while sp < st.len() {
                        let w = st[sp];
                        if w == (NOP | SWITCH) {
                            break;
                        }
                        if w & 0x1f == NOP {
                            sp += 1 + (w >> 9) as usize;
                            continue;
                        }
                        let size = ((w >> 16) & 0x1fff) as usize;
                        let off = st[sp + 1] as usize;
                        out.push(img[prog_base + off..prog_base + off + size].to_vec());
                        sp += 2;
                    }
                }
                return out;
            }
            seen += 1;
        }
    }
    panic!("MME list {list_idx} not found");
}

#[test]
fn compact_graphs_proved_passthrough_short_and_routed_path_unchanged() {
    // 1. Stock MatrixRun BEFORE AND AFTER a CompactMme train (two distinct
    //    COMPACT_PASSTHROUGH runs, with both blocked and lead-reservation cases).
    for blocked in [true, false] {
        let mut nodes = (0..16)
            .map(|i| product(0, 1, 40 + i, vec![]))
            .collect::<Vec<_>>();
        let after = if blocked {
            (0..16).collect()
        } else {
            (0..15).collect()
        };
        nodes.push(route_writer(8, 16, after)); // node 16
        nodes.push(compact_train(8, 16, 9, vec![16])); // node 17 (ordinals 16..24)
        // Second stock MatrixRun AFTER the routed train (ordinals 24..36).
        for i in 0..12 {
            nodes.push(product(0, 1, 60 + i, vec![17]));
        }

        let full = prepare_compact(&nodes, None, Fusion::LongRuns, 128).unwrap();
        let short = prepare_compact(&nodes, None, Fusion::ShortPrograms, 128).unwrap();
        let (rf, rs) = assert_full_vs_short_equivalent(&full, &short);

        // Both stock MatrixRuns (list 0 and list 2) must shrink; the Compact routed
        // train (list 1, including optional PublicationWithProduct lead) MUST be
        // byte-for-byte identical to LongRuns!
        assert_eq!(rs.mme_lists.len(), 3);
        assert_eq!(
            raw_mme_list_programs(&full, 1),
            raw_mme_list_programs(&short, 1),
            "Compact routed train bytes must never change (blocked={blocked})"
        );
        for list_idx in [0, 2] {
            let full_bytes: u32 = rf.mme_lists[list_idx].engines[0]
                .iter()
                .map(|w| w.static_bytes)
                .sum();
            let short_bytes: u32 = rs.mme_lists[list_idx].engines[0]
                .iter()
                .map(|w| w.static_bytes)
                .sum();
            assert!(
                short_bytes < full_bytes,
                "expected proved passthrough list {list_idx} to shrink: {short_bytes} vs {full_bytes}"
            );
            // WD 0 after the Compact train must ALWAYS be full 736B + gates (no carry!).
            assert_eq!(
                rs.mme_lists[list_idx].engines[0][0].static_bytes,
                rf.mme_lists[list_idx].engines[0][0].static_bytes
            );
        }

        // Verify tight Compact windowing (`depth = 4`) + window_ccbs parity too.
        let full_w = prepare_compact(&nodes, None, Fusion::LongRuns, 4).unwrap();
        let short_w = prepare_compact(&nodes, None, Fusion::ShortPrograms, 4).unwrap();
        assert_full_vs_short_equivalent(&full_w, &short_w);
        assert_eq!(
            raw_mme_list_programs(&full_w, 1),
            raw_mme_list_programs(&short_w, 1)
        );
        let ccbs_f = full_w
            .window_ccbs(Ccb::new(u32::MAX - 3, 256, 4).unwrap(), 1, CG, [4, 24], 4)
            .unwrap();
        let ccbs_s = short_w
            .window_ccbs(Ccb::new(u32::MAX - 3, 256, 4).unwrap(), 1, CG, [4, 24], 4)
            .unwrap();
        assert_eq!(ccbs_f.len(), ccbs_s.len());
    }
}

#[test]
fn compact_passthrough_proof_fails_closed_to_full_programs() {
    // Build a valid Compact plan with [0..8) passthrough, [8..16) routed, [16..24) passthrough.
    let mut nodes = (0..8)
        .map(|i| product(0, 1, 40 + i, vec![]))
        .collect::<Vec<_>>();
    nodes.push(route_writer(8, 8, (0..8).collect()));
    nodes.push(compact_train(8, 8, 9, vec![8]));
    for i in 0..8 {
        nodes.push(product(0, 1, 60 + i, vec![9]));
    }
    let valid_dag = prepare_compact(&nodes, None, Fusion::ShortPrograms, 128).unwrap();
    let base_plan = valid_dag.compact_plan().unwrap().clone();

    // Valid passthrough intervals prove cleanly.
    assert!(base_plan.proves_passthrough(0, 8));
    assert!(base_plan.proves_passthrough(2, 4));
    assert!(base_plan.proves_passthrough(16, 8));

    // Routed intervals and boundary-straddling intervals fail closed.
    assert!(!base_plan.proves_passthrough(0, 0));
    assert!(!base_plan.proves_passthrough(8, 8));
    assert!(!base_plan.proves_passthrough(7, 2));
    assert!(!base_plan.proves_passthrough(15, 2));
    assert!(!base_plan.proves_passthrough(16, 9));
    assert!(!base_plan.proves_passthrough(u32::MAX, 1));

    // Mutating any safety precondition in DagCompactPlan fails closed.
    let mut bad = base_plan.clone();
    bad.resets_wd_seq = true;
    assert!(!bad.proves_passthrough(0, 8));

    let mut bad = base_plan.clone();
    bad.cfg.flags |= CTRL_FLAG_RESET_ON_DISPATCH_ECB;
    assert!(!bad.proves_passthrough(0, 8));

    let mut bad = base_plan.clone();
    bad.cfg.flags |= CTRL_FLAG_RESET_ON_ALLOC_BARRIER;
    assert!(!bad.proves_passthrough(0, 8));

    let mut bad = base_plan.clone();
    bad.cfg.flags &= !CTRL_FLAG_COMPACT_BUCKETS;
    assert!(!bad.proves_passthrough(0, 8));

    let mut bad = base_plan.clone();
    bad.cfg.mode = MODE_PASSTHROUGH;
    assert!(!bad.proves_passthrough(0, 8));

    let mut bad = base_plan.clone();
    bad.table_bytes.truncate(COMPACT_RUN_BYTES);
    assert!(!bad.proves_passthrough(0, 8));

    let mut bad = base_plan.clone();
    let mut run0 = G2cfMmeCompactRun::from_le_bytes(&bad.table_bytes[..COMPACT_RUN_BYTES]).unwrap();
    run0.fp8_bias = 0x77;
    bad.table_bytes[..COMPACT_RUN_BYTES].copy_from_slice(&run0.to_le_bytes());
    assert!(!bad.proves_passthrough(0, 8));

    let mut bad = base_plan.clone();
    bad.passthrough_zero_spans.clear();
    assert!(!bad.proves_passthrough(0, 8));

    // Directly test stage_stock_run fail-closed fallback: when `short_mme_programs = true`
    // and `issued_mme_wds` points to an unproved (routed) ordinal, stage_stock_run MUST
    // fall back to full 736-byte Train::stock rather than emitting delta programs!
    let mut dag_unproved = Dag::empty(commands(), false, Some(base_plan.clone()), 8);
    dag_unproved.short_mme_programs = true;
    dag_unproved.issued_mme_wds = 8; // points at routed run [8..16), NOT passthrough!
    let stock_nodes: Vec<Node> = (0..4).map(|i| product(0, 1, 40 + i, vec![])).collect();
    let (job, d, s) = dag_unproved
        .stage_stock_run(&stock_nodes, &[0, 1, 2, 3], &[vec![], vec![]])
        .unwrap();
    dag_unproved.dispatches.push(Dispatch::Single(job, d, s));
    let r = replay_dag(&dag_unproved, None);
    for wds in &r.mme_lists[0].engines {
        assert!(
            wds.iter().all(|w| w.static_bytes == 736),
            "unproved Compact ordinal must fail closed to full 736-byte programs"
        );
    }

    // Contrast: same nodes at proved passthrough ordinal 0 DO use short programs.
    let mut dag_proved = Dag::empty(commands(), false, Some(base_plan), 8);
    dag_proved.short_mme_programs = true;
    dag_proved.issued_mme_wds = 0;
    let (job, d, s) = dag_proved
        .stage_stock_run(&stock_nodes, &[0, 1, 2, 3], &[vec![], vec![]])
        .unwrap();
    dag_proved.dispatches.push(Dispatch::Single(job, d, s));
    let rp = replay_dag(&dag_proved, None);
    assert_eq!(rp.mme_lists[0].engines[0][0].static_bytes, 736);
    assert!(rp.mme_lists[0].engines[0][1].static_bytes < 736);
}

#[test]
fn boundary_4gib_crossing_nop_switch_and_65_tile_fallback() {
    // 1. 4 GiB HBM boundary crossing (high 32-bit address word changes mid-run).
    let cross = Arena::hbm(0x1001_6000_ff80_0000, 16 << 20)
        .unwrap()
        .backing();
    let a_lo = cross.address(); // hi = 0x1001_6000
    let a_hi = cross.address() + (8 << 20); // hi = 0x1001_6001
    let b_lo = cross.address() + 65536;
    let b_hi = a_hi + 65536;
    let nodes = [
        Node {
            op: Operation::Gemm(
                Gemm::contiguous(64, 64, 64, Input::Bf16, a_lo, b_lo, a_lo + (1 << 20)).unwrap(),
            ),
            after: vec![],
        },
        Node {
            op: Operation::Gemm(
                Gemm::contiguous(64, 64, 64, Input::Bf16, a_hi, b_hi, a_hi + (1 << 20)).unwrap(),
            ),
            after: vec![],
        },
        Node {
            op: Operation::Gemm(
                Gemm::contiguous(64, 64, 64, Input::Bf16, a_hi, b_hi, a_lo + (2 << 20)).unwrap(),
            ),
            after: vec![],
        },
        Node {
            op: Operation::Gemm(
                Gemm::contiguous(64, 64, 64, Input::Bf16, a_lo, b_lo, a_hi + (2 << 20)).unwrap(),
            ),
            after: vec![],
        },
    ];
    let full = Dag::new_long_runs(&nodes, &[cross], commands(), &[], &pool()).unwrap();
    let short = Dag::new_short_programs(&nodes, &[cross], commands(), &[], &pool()).unwrap();
    let (rf, rs) = assert_full_vs_short_equivalent(&full, &short);
    assert!(rs.total_static_bytes < rf.total_static_bytes);

    // 2. Identical consecutive descriptors inside Train::stock_short emit an 8-byte
    //    NOP | MB | SWTC on WD 1.. and replay identically to Train::stock.
    let base = valid_base_desc();
    let mut dag_full = Dag::empty(commands(), false, None, 4);
    let mut dag_short = Dag::empty(commands(), false, None, 4);
    let full_train = Train::stock(
        span(0, (Train::stock_pages(4, 0).unwrap() * PAGE) as u64),
        4,
        &[vec![], vec![]],
        |_, _| Ok(base),
    )
    .unwrap();
    let short_train =
        Train::stock_short(commands(), 4, &[vec![], vec![]], |_, _| Ok(base)).unwrap();
    dag_full
        .image
        .resize(full_train.image.len().next_multiple_of(PAGE), 0);
    dag_full.image[..full_train.image.len()].copy_from_slice(&full_train.image);
    let (jf, df, sf) = full_train.dispatch();
    dag_full.dispatches.push(Dispatch::Single(jf, df, sf));

    dag_short
        .image
        .resize(short_train.image.len().next_multiple_of(PAGE), 0);
    dag_short.image[..short_train.image.len()].copy_from_slice(&short_train.image);
    let (js, ds, ss) = short_train.dispatch();
    dag_short.dispatches.push(Dispatch::Single(js, ds, ss));

    let rf_nop = replay_dag(&dag_full, None);
    let rs_nop = replay_dag(&dag_short, None);
    for engine in 0..2 {
        assert_eq!(rs_nop.mme_lists[0].engines[engine][0].static_bytes, 736);
        for wd in 1..4 {
            assert_eq!(rs_nop.mme_lists[0].engines[engine][wd].static_bytes, 8);
            assert_eq!(
                rs_nop.mme_lists[0].engines[engine][wd].regs,
                rf_nop.mme_lists[0].engines[engine][wd].regs
            );
        }
    }

    // 3. 65-tile product (> MAX_WDS) falls back to 65 single-WD lists (full 736B each).
    let arena = big_arena();
    let g65 = Gemm::bf16(
        1,
        64,
        66560,
        Bf16Matrix::new(arena.address(), 256, 128),
        Bf16Matrix::new(arena.address() + 4096, 64 * 66560 * 2, 66560),
        Bf16Matrix::new(arena.address() + (16 << 20), 66560 * 2, 66560),
    )
    .unwrap();
    assert_eq!(g65.tile_count(), 65);
    let n65 = [Node {
        op: Operation::Gemm(g65),
        after: vec![],
    }];
    let full65 = Dag::new_long_runs(&n65, &[arena], commands(), &[], &pool()).unwrap();
    let short65 = Dag::new_short_programs(&n65, &[arena], commands(), &[], &pool()).unwrap();
    let (rf65, rs65) = assert_full_vs_short_equivalent(&full65, &short65);
    assert_eq!(rf65.total_static_bytes, rs65.total_static_bytes);
    assert_eq!(short65.increments(), 65);
}
