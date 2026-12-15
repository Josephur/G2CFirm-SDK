// SPDX-License-Identifier: MIT OR Apache-2.0
//! Generic data-bearing synthetic qualification driver for mixed Compact MME,
//! paired Reduction, and ordinary MME/TPC virtual-wait pipelines up to 64
//! physical WDs per engine.
//!
//! Compares `DagSession::prepare_routed_pipeline` (control) against
//! `DagSession::prepare_mixed_pipeline` over linked
//! `P -> T0 -> C1 -> T1 -> C2 -> T2` chains, independent guarded stock/passthrough
//! spans, BF16 paired reductions with full post-reduction reloads, route
//! changes, zero-row skips, 8-context wraps, and 64-WD physical splits.
//! Four cut controls compare greedy lists with either the credit policy
//! or the default repeated-relay policy.

use super::*;
use crate::{
    packets::dag::{DispatchInfo, Operation},
    runtime::dag::attribution::Boundary,
    tpc::{BF16_ADD, Cache, IndexSpace, Launch, Tensor},
    trace::{self, Engine},
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Gemm, Input, PairedReduction};
use g2cf_proto::mme_indirect::G2cfMmeCompactSlot;

const DIM: usize = 512;
const TRAIN_SLOTS: usize = 8;
const ELEMS_4096: usize = TRAIN_SLOTS * DIM;
const ELEMS_2048: usize = 2048;
const SLOT_BODY: usize = ELEMS_4096 * 2;
const SLOT_PITCH: usize = SLOT_BODY + 2 * GUARD;
const NUM_SLOTS: usize = 216;
const EXPERTS: usize = 16;
const BANK_MAT_BYTES: usize = DIM * DIM * 2;
const BANK_STRIDE: usize = BANK_MAT_BYTES + GUARD;
const RED_K: u32 = 4096;
const RED_N: u32 = 2048;
const RED_B_BYTES: usize = (RED_K * RED_N * 2) as usize;
const ROUTE_ORIGIN: usize = GUARD + 14 * 4;
const ROUTES_BYTES: usize = 4 * GUARD;
const SEED_SLOT: usize = 0;
const INDEP_SLOT: usize = 1;
const WARM_STEPS: u32 = 4;
const TIMED_STEPS: u32 = 32;

const SPACE_4096: IndexSpace = IndexSpace {
    base: [0; 5],
    grid: [1, 32, 1, 1, 1],
    box_size: [1, 2, 1, 1, 1],
    first_tpc: 0,
};

const SPACE_2048: IndexSpace = IndexSpace {
    base: [0; 5],
    grid: [1, 16, 1, 1, 1],
    box_size: [1, 1, 1, 1, 1],
    first_tpc: 0,
};

fn prepare_candidate(
    s: &mut DagSession,
    bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
) -> Result<PreparedDag> {
    let plan = s.prepare_mixed_pipeline(bind)?;
    if !plan.uses_compact_mme() || plan.dispatch_map().is_none() {
        return Err("mixed-links candidate missing Compact metadata or dispatch map".into());
    }
    Ok(plan)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Case {
    /// Two linked `P -> T0 -> C1 -> T1 -> C2 -> T2` groups, independent guarded
    /// stock BF16/FP32 spans, and a BF16 paired reduction with full reload
    /// (41 MME WDs, 9 TPC WDs; wraps the 8-slot context ring on both engines).
    SmokeLinks,
    /// Three linked groups, two BF16 paired reductions, and chained BF16_ADD
    /// steps hitting the exact 64 physical MME WD ceiling and 34 TPC WDs
    /// (crossing the 32-SOB TPC shared-set wrap).
    Exact64TpcWrap,
    /// Five linked groups and two BF16 paired reductions (127 MME WDs, 22 TPC
    /// WDs) straddling the 64-WD physical MME boundary both between `C1` and
    /// `C2` of one publisher (`60 + 8`) and on a 2-WD paired reduction (`63 + 2`).
    Split64,
    /// Five independent 18-WD groups. Filling 64 WDs splits a group
    /// between two trains. A cut at a group boundary can avoid a relay.
    IndependentGroups,
    /// Fifteen chains with no dependencies between successive publishers.
    LongGroups,
    /// A full TPC list would separate a train from its first TPC reader.
    ReaderCut,
    /// Three successive cuts after C1 when the TPC lane fills.
    RepeatedReaders,
}

impl Case {
    fn compares_cuts(self) -> bool {
        matches!(
            self,
            Self::IndependentGroups | Self::LongGroups | Self::ReaderCut | Self::RepeatedReaders
        )
    }

    fn list(smoke: bool) -> &'static [Self] {
        if smoke {
            &[Self::SmokeLinks, Self::Split64, Self::IndependentGroups]
        } else {
            &[
                Self::SmokeLinks,
                Self::Exact64TpcWrap,
                Self::Split64,
                Self::IndependentGroups,
                Self::LongGroups,
                Self::ReaderCut,
                Self::RepeatedReaders,
            ]
        }
    }

    fn steps(self) -> Vec<Step> {
        let mut b = GraphBuilder::new();
        match self {
            Self::ReaderCut | Self::RepeatedReaders => {
                let groups = if self == Self::ReaderCut { 3 } else { 7 };
                for i in 0..groups {
                    let (last, out) = b.linked_group(i, SEED_SLOT, vec![]);
                    // 31 + 31 + (32 + 32) * k leaves two TPC slots
                    // for the publisher and T0 of the following group.
                    let tail = if i < 2 {
                        27
                    } else if i + 1 == groups {
                        0
                    } else {
                        28
                    };
                    let (last, out) = b.tpc_chain4096(out, last, tail);
                    b.reduction_bf16(out, vec![last]);
                }
            }
            Self::IndependentGroups | Self::LongGroups => {
                let groups = if self == Self::LongGroups { 15 } else { 5 };
                for i in 0..groups {
                    let (last, output) = b.linked_group(i, SEED_SLOT, vec![]);
                    b.reduction_bf16(output, vec![last]);
                }
            }
            Self::SmokeLinks => {
                // Independent guarded stock/passthrough prefix (3 MME WDs).
                let s0 = b.stock_bf16(INDEP_SLOT, vec![]);
                let s1 = b.stock_bf16(INDEP_SLOT, vec![]);
                let f0 = b.stock_fp32(INDEP_SLOT, vec![]);
                // Group 0: P0 -> T0 -> C1(8) -> T1 -> C2(8) -> T2 (cum MME=19).
                let (g0_t2, g0_slot) = b.linked_group(0, SEED_SLOT, vec![s0.0, s1.0, f0.0]);
                // Paired BF16 reduction (2 WDs) + dependent TPC + full BF16 reload + independent FP32.
                let (red, red_slot) = b.reduction_bf16(g0_slot, vec![g0_t2]);
                let (t_red, _) = b.tpc_add2048(red_slot, -2, Cache::Resident, vec![red]);
                let (reload, reload_slot) = b.stock_bf16(g0_slot, vec![red]);
                let (f1, _) = b.stock_fp32(INDEP_SLOT, vec![reload]);
                // Group 1 reads the post-reduction BF16 reload output (cum MME=39, TPC=9).
                let (g1_t2, g1_slot) = b.linked_group(1, reload_slot, vec![t_red, reload, f1]);
                // Trailing dependent stock readout (BF16 + FP32, cum MME=41).
                let (tail_bf, tail_slot) = b.stock_bf16(g1_slot, vec![g1_t2]);
                let _ = b.stock_fp32(tail_slot, vec![tail_bf]);
            }
            Self::Exact64TpcWrap => {
                // Independent guarded stock prefix (4 MME WDs).
                let s0 = b.stock_bf16(INDEP_SLOT, vec![]);
                let s1 = b.stock_bf16(INDEP_SLOT, vec![]);
                let s2 = b.stock_bf16(INDEP_SLOT, vec![]);
                let f0 = b.stock_fp32(INDEP_SLOT, vec![]);
                // Group 0 (cum MME=20, TPC=4) + chained BF16_ADD steps to cross 32 TPC SOBs.
                let (g0_t2, g0_slot) = b.linked_group(0, SEED_SLOT, vec![s0.0, s1.0, s2.0, f0.0]);
                let (c0_node, c0_slot) = b.tpc_chain4096(g0_slot, g0_t2, 10);
                // Paired BF16 reduction 0 (2 WDs) + TPC2048 + full BF16 reload + FP32 (cum MME=24, TPC=15).
                let (r0, r0_slot) = b.reduction_bf16(c0_slot, vec![c0_node]);
                let (tr0, _) = b.tpc_add2048(r0_slot, -2, Cache::Resident, vec![r0]);
                let (rel0, rel0_slot) = b.stock_bf16(c0_slot, vec![r0]);
                let (f1, _) = b.stock_fp32(INDEP_SLOT, vec![rel0]);
                // Group 1 (cum MME=40, TPC=19) + 10 chained BF16_ADD steps (cum TPC=29).
                let (g1_t2, g1_slot) = b.linked_group(1, rel0_slot, vec![tr0, rel0, f1]);
                let (c1_node, c1_slot) = b.tpc_chain4096(g1_slot, g1_t2, 10);
                // Paired BF16 reduction 1 (2 WDs) + TPC2048 + full BF16 reload + 3 stock (cum MME=46, TPC=30).
                let (r1, r1_slot) = b.reduction_bf16(c1_slot, vec![c1_node]);
                let (tr1, _) = b.tpc_add2048(r1_slot, -3, Cache::Resident, vec![r1]);
                let (rel1, rel1_slot) = b.stock_bf16(c1_slot, vec![r1]);
                let (s3, _) = b.stock_bf16(INDEP_SLOT, vec![rel1]);
                let (f2, _) = b.stock_fp32(INDEP_SLOT, vec![s3]);
                let (s4, _) = b.stock_bf16(rel1_slot, vec![f2]);
                // Group 2 (cum MME=62, TPC=34 > 32-SOB wrap!).
                let (g2_t2, g2_slot) = b.linked_group(2, rel1_slot, vec![tr1, s4]);
                // Two trailing stock WDs hit exact 64 MME WDs.
                let (tail_bf, tail_slot) = b.stock_bf16(g2_slot, vec![g2_t2]);
                let _ = b.stock_fp32(tail_slot, vec![tail_bf]);
            }
            Self::Split64 => {
                // Section A: 4 prefix + G0(16) + Red0(2)+Reload(1)+Fp32(1) + G1(16) + 12 stock = 52 WDs.
                // Then G2.C1 lands at WDs 52..60 and G2.C2 lands at WDs 60..68 (64-WD Compact split!).
                let mut pre = Vec::new();
                for _ in 0..3 {
                    pre.push(b.stock_bf16(INDEP_SLOT, vec![]).0);
                }
                pre.push(b.stock_fp32(INDEP_SLOT, vec![]).0);
                let (g0_t2, g0_slot) = b.linked_group(0, SEED_SLOT, pre);
                let (r0, r0_slot) = b.reduction_bf16(g0_slot, vec![g0_t2]);
                let (tr0, _) = b.tpc_add2048(r0_slot, -2, Cache::Resident, vec![r0]);
                let (rel0, rel0_slot) = b.stock_bf16(g0_slot, vec![r0]);
                let (f0, _) = b.stock_fp32(INDEP_SLOT, vec![rel0]);
                let (g1_t2, g1_slot) = b.linked_group(1, rel0_slot, vec![tr0, rel0, f0]);
                // 12 stock WDs (10 BF16 + 2 FP32, including independent guarded spans) -> cum 52.
                let (mut cur_node, mut cur_slot) = b.stock_bf16(g1_slot, vec![g1_t2]);
                let mut joins = vec![cur_node];
                for j in 0..11usize {
                    let (n, s) = if j % 5 == 4 {
                        b.stock_fp32(INDEP_SLOT, vec![])
                    } else if j % 3 == 0 {
                        b.stock_bf16(cur_slot, vec![cur_node])
                    } else {
                        b.stock_bf16(INDEP_SLOT, vec![])
                    };
                    if j % 3 == 0 && j % 5 != 4 {
                        cur_node = n;
                        cur_slot = s;
                    }
                    joins.push(n);
                }
                // Group 2: C1 at 52..60, C2 at 60..68 (straddles 64-WD cap between C1 and C2!).
                let (g2_t2, g2_slot) = b.linked_group(2, cur_slot, joins);
                // Section B (starting at WD 60 if split before C2):
                // C2(8) + 3 stock + G3(16) + 18 stock + G4(16) + 2 stock = 63 WDs -> Red1(2) at 63+2=65!
                let (m0, m0_slot) = b.stock_bf16(g2_slot, vec![g2_t2]);
                let (m1, _) = b.stock_bf16(INDEP_SLOT, vec![m0]);
                let (m2, _) = b.stock_fp32(m0_slot, vec![m1]);
                let (g3_t2, g3_slot) = b.linked_group(3, m0_slot, vec![m2]);
                let (mut b_node, mut b_slot) = b.stock_bf16(g3_slot, vec![g3_t2]);
                let mut b_joins = vec![b_node];
                for j in 0..17usize {
                    let (n, s) = if j % 6 == 5 {
                        b.stock_fp32(INDEP_SLOT, vec![])
                    } else if j == 8 {
                        b.stock_bf16(b_slot, vec![b_node])
                    } else {
                        b.stock_bf16(INDEP_SLOT, vec![])
                    };
                    if j == 8 {
                        b_node = n;
                        b_slot = s;
                    }
                    b_joins.push(n);
                }
                let (g4_t2, g4_slot) = b.linked_group(4, b_slot, b_joins);
                let (pre_r1_a, pre_r1_slot) = b.stock_bf16(g4_slot, vec![g4_t2]);
                let (pre_r1_b, _) = b.stock_fp32(INDEP_SLOT, vec![pre_r1_a]);
                // Reduction 1 (2 WDs) straddles 63 + 2 = 65 > 64 after batch-2 split!
                let (r1, r1_slot) = b.reduction_bf16(pre_r1_slot, vec![pre_r1_b]);
                let _ = b.tpc_add2048(r1_slot, -1, Cache::Resident, vec![r1]);
                let (rel1, rel1_slot) = b.stock_bf16(pre_r1_slot, vec![r1]);
                let _ = b.stock_fp32(rel1_slot, vec![rel1]);
            }
        }
        b.steps
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StepOp {
    StockBf16 {
        src: usize,
        dst: usize,
    },
    StockFp32 {
        src: usize,
        dst: usize,
    },
    ReductionBf16 {
        src: usize,
        dst: usize,
    },
    Publish {
        wd_offset: usize,
        delta: u32,
    },
    Compact {
        bank: u8,
        wd_offset: usize,
        src: usize,
        dst: usize,
    },
    TpcAdd4096 {
        src: usize,
        dst: usize,
        bias: i32,
        cache: Cache,
    },
    TpcAdd2048 {
        src: usize,
        dst: usize,
        bias: i32,
        cache: Cache,
    },
}

impl StepOp {
    fn mme_wds(self) -> usize {
        match self {
            Self::StockBf16 { .. } | Self::StockFp32 { .. } => 1,
            Self::ReductionBf16 { .. } => 2,
            Self::Compact { .. } => TRAIN_SLOTS,
            Self::Publish { .. } | Self::TpcAdd4096 { .. } | Self::TpcAdd2048 { .. } => 0,
        }
    }

    fn tpc_wds(self) -> usize {
        usize::from(matches!(
            self,
            Self::Publish { .. } | Self::TpcAdd4096 { .. } | Self::TpcAdd2048 { .. }
        ))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Step {
    op: StepOp,
    after: Vec<usize>,
}

struct GraphBuilder {
    steps: Vec<Step>,
    next_slot: usize,
    mme_wds: usize,
}

impl GraphBuilder {
    fn new() -> Self {
        Self {
            steps: Vec::new(),
            next_slot: 2,
            mme_wds: 0,
        }
    }

    fn alloc(&mut self) -> usize {
        let s = self.next_slot;
        self.next_slot += 1;
        assert!(s < NUM_SLOTS, "mixed-links scratch slot overflow");
        s
    }

    fn push(&mut self, op: StepOp, after: Vec<usize>) -> usize {
        let idx = self.steps.len();
        self.mme_wds += op.mme_wds();
        self.steps.push(Step { op, after });
        idx
    }

    fn stock_bf16(&mut self, src: usize, after: Vec<usize>) -> (usize, usize) {
        let dst = self.alloc();
        (self.push(StepOp::StockBf16 { src, dst }, after), dst)
    }

    fn stock_fp32(&mut self, src: usize, after: Vec<usize>) -> (usize, usize) {
        let dst = self.alloc();
        (self.push(StepOp::StockFp32 { src, dst }, after), dst)
    }

    fn reduction_bf16(&mut self, src: usize, after: Vec<usize>) -> (usize, usize) {
        let dst = self.alloc();
        (self.push(StepOp::ReductionBf16 { src, dst }, after), dst)
    }

    fn tpc_add4096(
        &mut self,
        src: usize,
        bias: i32,
        cache: Cache,
        after: Vec<usize>,
    ) -> (usize, usize) {
        let dst = self.alloc();
        (
            self.push(
                StepOp::TpcAdd4096 {
                    src,
                    dst,
                    bias,
                    cache,
                },
                after,
            ),
            dst,
        )
    }

    fn tpc_add2048(
        &mut self,
        src: usize,
        bias: i32,
        cache: Cache,
        after: Vec<usize>,
    ) -> (usize, usize) {
        let dst = self.alloc();
        (
            self.push(
                StepOp::TpcAdd2048 {
                    src,
                    dst,
                    bias,
                    cache,
                },
                after,
            ),
            dst,
        )
    }

    /// Emit `P -> T0 -> C1 -> T1 -> C2 -> T2` with strictly one direct
    /// predecessor on every link inside the group.
    fn linked_group(&mut self, group: usize, t0_src: usize, p_after: Vec<usize>) -> (usize, usize) {
        let wd_offset = self.mme_wds;
        let delta = ((group as u32) * 3 + 1) & 15;
        let p = self.push(StepOp::Publish { wd_offset, delta }, p_after);
        // T0 follows P (different kernel digest -> Prefetch), produces complete C1 A.
        let (t0, c1_a) = self.tpc_add4096(t0_src, -1, Cache::Prefetch, vec![p]);
        let c1_out = self.alloc();
        let c1 = self.push(
            StepOp::Compact {
                bank: 0,
                wd_offset,
                src: c1_a,
                dst: c1_out,
            },
            vec![t0],
        );
        // T1 reads full C1 result and produces complete C2 A.
        let (t1, c2_a) = self.tpc_add4096(c1_out, -2, Cache::Resident, vec![c1]);
        let c2_out = self.alloc();
        let c2 = self.push(
            StepOp::Compact {
                bank: 1,
                wd_offset: wd_offset + TRAIN_SLOTS,
                src: c2_a,
                dst: c2_out,
            },
            vec![t1],
        );
        // T2 consumes full C2 result.
        let (t2, t2_out) = self.tpc_add4096(c2_out, -3, Cache::Resident, vec![c2]);
        (t2, t2_out)
    }

    fn tpc_chain4096(&mut self, mut slot: usize, mut prev: usize, count: usize) -> (usize, usize) {
        for i in 0..count {
            let bias = if i % 2 == 0 { 1 } else { -1 };
            (prev, slot) = self.tpc_add4096(slot, bias, Cache::Resident, vec![prev]);
        }
        (prev, slot)
    }
}

fn shift1(id: usize) -> usize {
    (id * 17) % DIM
}

fn shift2(id: usize) -> usize {
    (id * 29 + 3) % DIM
}

fn bank_matrix(bank: u8, id: usize) -> Vec<u8> {
    let shift = if bank == 0 { shift1(id) } else { shift2(id) };
    let one = bf16_exact_i32(1);
    let mut mat = vec![0u8; BANK_MAT_BYTES];
    for c in 0..DIM {
        let k = (c + shift) % DIM;
        let off = 2 * (k * DIM + c);
        mat[off..off + 2].copy_from_slice(&one);
    }
    mat
}

fn build_b_shift512() -> Vec<u8> {
    let one = bf16_exact_i32(1);
    let mut mat = vec![0u8; BANK_MAT_BYTES];
    for c in 0..DIM {
        let k = (c + 5) % DIM;
        let off = 2 * (k * DIM + c);
        mat[off..off + 2].copy_from_slice(&one);
    }
    mat
}

fn build_b_id64() -> Vec<u8> {
    let one = bf16_exact_i32(1);
    let mut mat = vec![0u8; 64 * 64 * 2];
    for k in 0..64 {
        let off = 2 * (k * 64 + k);
        mat[off..off + 2].copy_from_slice(&one);
    }
    mat
}

fn build_b_red() -> Vec<u8> {
    let pos = bf16_exact_i32(1);
    let neg = bf16_exact_i32(-1);
    let mut mat = vec![0u8; RED_B_BYTES];
    for n in 0..RED_N as usize {
        let k0 = n;
        let off0 = 2 * (k0 * RED_N as usize + n);
        mat[off0..off0 + 2].copy_from_slice(&pos);
        let k1 = 2048 + (n + 37) % 2048;
        let off1 = 2 * (k1 * RED_N as usize + n);
        mat[off1..off1 + 2].copy_from_slice(if n % 2 == 0 { &neg } else { &pos });
    }
    mat
}

fn guarded_buf(body: &[u8]) -> Vec<u8> {
    let mut out = vec![POISON; body.len() + 2 * GUARD];
    out[GUARD..GUARD + body.len()].copy_from_slice(body);
    out
}

fn route_source(step: u32) -> Vec<G2cfMmeCompactSlot> {
    let mut words: Vec<G2cfMmeCompactSlot> = (0..64u32)
        .map(|i| G2cfMmeCompactSlot {
            expert_id: ((i * 3 + step * 5 + 1) % EXPERTS as u32) as u16,
            m_rows: 1,
        })
        .collect();
    // Vary active-only, interior skips, boundary skips (first/last WD of C1 & C2),
    // asymmetric skips, either whole train skipped, and both skipped.
    match step % 7 {
        0 => {}
        1 => {
            words[2] = G2cfMmeCompactSlot::default();
            words[11] = G2cfMmeCompactSlot::default();
        }
        2 => {
            for idx in [0, 7, 8, 15] {
                words[idx] = G2cfMmeCompactSlot::default();
            }
        }
        4 => words[..8].fill(G2cfMmeCompactSlot::default()),
        5 => words[8..].fill(G2cfMmeCompactSlot::default()),
        6 => words.fill(G2cfMmeCompactSlot::default()),
        _ => {
            for idx in [1, 5, 13] {
                words[idx] = G2cfMmeCompactSlot::default();
            }
        }
    }
    words
}

fn seed_values(seed: u32, salt: usize) -> Vec<i32> {
    (0..ELEMS_4096)
        .map(|i| {
            let slot = i / DIM;
            let col = i % DIM;
            48 + ((seed as usize * 7 + salt * 13 + slot * 5 + col * 3 + (col / 64) * 11) % 32)
                as i32
        })
        .collect()
}

struct GraphStats {
    total_mme_wds: u32,
    compact_wds: u32,
    passthrough_wds: u32,
    compact_records: u32,
}

fn graph_stats(steps: &[Step]) -> GraphStats {
    let mut compact_wds = 0u32;
    let mut passthrough_wds = 0u32;
    let mut records = 0u32;
    let mut in_passthrough = false;
    for step in steps {
        match step.op {
            StepOp::Compact { .. } => {
                compact_wds += TRAIN_SLOTS as u32;
                records += 1;
                in_passthrough = false;
            }
            StepOp::StockBf16 { .. } | StepOp::StockFp32 { .. } => {
                passthrough_wds += 1;
                if !in_passthrough {
                    records += 1;
                    in_passthrough = true;
                }
            }
            StepOp::ReductionBf16 { .. } => {
                passthrough_wds += 2;
                if !in_passthrough {
                    records += 1;
                    in_passthrough = true;
                }
            }
            StepOp::Publish { .. } | StepOp::TpcAdd4096 { .. } | StepOp::TpcAdd2048 { .. } => {}
        }
    }
    GraphStats {
        total_mme_wds: compact_wds + passthrough_wds,
        compact_wds,
        passthrough_wds,
        compact_records: records,
    }
}

struct ExpectedRun {
    routes_init: Vec<u8>,
    routes_exp: Vec<u8>,
    scratch_in: Vec<u8>,
    scratch_exp: Vec<u8>,
    source_bytes: Vec<u8>,
    mme_counts: (u32, u32, u32), // (patched, skipped, passthrough)
}

/// Independent exact-integer CPU reference for every route word, intermediate,
/// skipped slot (`0xa5` poison), output buffer, and 4 KiB guard.
// The previous case can leave poison or a route in the new bypass region.
// Prepare checks these bytes before either arm has executed its first step.
fn initial_routes(stats: &GraphStats) -> Vec<u8> {
    let mut routes_init = vec![POISON; ROUTES_BYTES];
    let route_end = ROUTE_ORIGIN + stats.total_mme_wds as usize * 4;
    routes_init[ROUTE_ORIGIN..route_end].fill(0);
    routes_init
}

fn eval_reference(steps: &[Step], step_seed: u32) -> Result<ExpectedRun> {
    let stats = graph_stats(steps);
    let src = route_source(step_seed);
    let source_bytes = encode_slots(&src);

    let routes_init = initial_routes(&stats);
    let mut routes_exp = routes_init.clone();

    let seed_a = seed_values(step_seed, 1);
    let indep_a = seed_values(step_seed, 2);

    let mut scratch_in = vec![POISON; NUM_SLOTS * SLOT_PITCH];
    let write_bf16_slot = |buf: &mut [u8], slot: usize, vals: &[Option<i32>]| {
        let base = slot * SLOT_PITCH + GUARD;
        for (i, v) in vals.iter().enumerate() {
            if let Some(int_v) = v {
                buf[base + 2 * i..base + 2 * i + 2].copy_from_slice(&bf16_exact_i32(*int_v));
            }
        }
    };
    let seed_opt: Vec<Option<i32>> = seed_a.iter().copied().map(Some).collect();
    let indep_opt: Vec<Option<i32>> = indep_a.iter().copied().map(Some).collect();
    write_bf16_slot(&mut scratch_in, SEED_SLOT, &seed_opt);
    write_bf16_slot(&mut scratch_in, INDEP_SLOT, &indep_opt);

    let mut scratch_exp = scratch_in.clone();
    // `None` element represents untouched `0xa5` poison (e.g., skipped Compact slot).
    let mut slots: Vec<Option<Vec<Option<i32>>>> = vec![None; NUM_SLOTS];
    slots[SEED_SLOT] = Some(seed_opt);
    slots[INDEP_SLOT] = Some(indep_opt);

    let mut published: Vec<(usize, Vec<G2cfMmeCompactSlot>)> = Vec::new();
    let mut patched = 0u32;
    let mut skipped = 0u32;

    for step in steps {
        match step.op {
            StepOp::StockBf16 { src, dst } => {
                let input = slots[src].as_ref().ok_or("missing StockBf16 input")?;
                let mut out = Vec::with_capacity(ELEMS_4096);
                for row in 0..TRAIN_SLOTS {
                    for col in 0..DIM {
                        let v = input[row * DIM + (col + 5) % DIM]
                            .ok_or("StockBf16 read poisoned element")?;
                        out.push(Some(v));
                    }
                }
                write_bf16_slot(&mut scratch_exp, dst, &out);
                slots[dst] = Some(out);
            }
            StepOp::StockFp32 { src, dst } => {
                let input = slots[src].as_ref().ok_or("missing StockFp32 input")?;
                let base = dst * SLOT_PITCH + GUARD;
                for col in 0..64 {
                    let v = input[col].ok_or("StockFp32 read poisoned element")?;
                    scratch_exp[base + 4 * col..base + 4 * col + 4]
                        .copy_from_slice(&(v as f32).to_le_bytes());
                }
                slots[dst] = Some(Vec::new());
            }
            StepOp::ReductionBf16 { src, dst } => {
                let input = slots[src].as_ref().ok_or("missing ReductionBf16 input")?;
                let mut out = Vec::with_capacity(ELEMS_2048);
                for col in 0..ELEMS_2048 {
                    let x0 = input[col].ok_or("ReductionBf16 read poisoned K0")?;
                    let x1 =
                        input[2048 + (col + 37) % 2048].ok_or("ReductionBf16 read poisoned K1")?;
                    let v = if col % 2 == 0 { x0 - x1 } else { x0 + x1 };
                    out.push(Some(v));
                }
                write_bf16_slot(&mut scratch_exp, dst, &out);
                slots[dst] = Some(out);
            }
            StepOp::Publish { wd_offset, delta } => {
                let words = transform_routes(&src[..16], delta, 15);
                let byte_off = ROUTE_ORIGIN + wd_offset * 4;
                routes_exp[byte_off..byte_off + 64].copy_from_slice(&encode_slots(&words));
                published.push((wd_offset, words));
            }
            StepOp::Compact {
                bank,
                wd_offset,
                src,
                dst,
            } => {
                let input = slots[src].as_ref().ok_or("missing Compact input")?;
                let half = published
                    .iter()
                    .find_map(|(base, words)| {
                        if wd_offset == *base {
                            Some(&words[..8])
                        } else if wd_offset == *base + 8 {
                            Some(&words[8..16])
                        } else {
                            None
                        }
                    })
                    .ok_or("missing published routes for Compact train")?;
                let mut out = Vec::with_capacity(ELEMS_4096);
                for (s_idx, &word) in half.iter().enumerate() {
                    if word.m_rows == 0 {
                        skipped += 1;
                        out.extend(std::iter::repeat_n(None, DIM));
                    } else {
                        patched += 1;
                        let shift = if bank == 0 {
                            shift1(word.expert_id as usize)
                        } else {
                            shift2(word.expert_id as usize)
                        };
                        for col in 0..DIM {
                            let v = input[s_idx * DIM + (col + shift) % DIM]
                                .ok_or("Compact read poisoned element")?;
                            out.push(Some(v));
                        }
                    }
                }
                write_bf16_slot(&mut scratch_exp, dst, &out);
                slots[dst] = Some(out);
            }
            StepOp::TpcAdd4096 { src, dst, bias, .. } => {
                let input = slots[src].as_ref().ok_or("missing TpcAdd4096 input")?;
                // For untouched `0xa5a5` poison (`-1.289 * 2^-52`) plus any negative
                // exact integer bias (`-1, -2, -3`), IEEE-754 RNE (and RTZ/RU) yields
                // exact `bias`.
                if bias >= 0 && input.iter().any(Option::is_none) {
                    return Err("non-negative BF16_ADD bias on skipped/poisoned slot".into());
                }
                let out: Vec<Option<i32>> = input
                    .iter()
                    .map(|opt| Some(opt.map_or(bias, |v| v + bias)))
                    .collect();
                write_bf16_slot(&mut scratch_exp, dst, &out);
                slots[dst] = Some(out);
            }
            StepOp::TpcAdd2048 { src, dst, bias, .. } => {
                let input = slots[src].as_ref().ok_or("missing TpcAdd2048 input")?;
                let mut out = Vec::with_capacity(ELEMS_2048);
                for &opt in &input[..ELEMS_2048] {
                    let v = opt.ok_or("TpcAdd2048 read poisoned element")?;
                    out.push(Some(v + bias));
                }
                write_bf16_slot(&mut scratch_exp, dst, &out);
                slots[dst] = Some(out);
            }
        }
    }

    if patched + skipped != stats.compact_wds {
        return Err("Compact patched+skipped accounting mismatch".into());
    }

    Ok(ExpectedRun {
        routes_init,
        routes_exp,
        scratch_in,
        scratch_exp,
        source_bytes,
        mme_counts: (patched, skipped, stats.passthrough_wds),
    })
}

struct BindBuffers {
    routes: Span,
    scratch: Span,
    bank1: Span,
    bank2: Span,
    b_shift512: Span,
    b_id64: Span,
    b_red: Span,
}

fn bind_steps(
    steps: &[Step],
    bufs: &BindBuffers,
    mut make_publish: impl FnMut(Span, u32) -> Result<Operation>,
    mut make_add: impl FnMut(&[Tensor], &[u32], IndexSpace, Cache) -> Result<Launch>,
    mut make_compact: impl FnMut(Span, Span, Span, Span) -> Result<crate::packets::dag::CompactTrain>,
) -> Result<Vec<Node>> {
    let slot_span = |slot: usize, bytes: u64| -> Result<Span> {
        Ok(bufs
            .scratch
            .subspan((slot * SLOT_PITCH + GUARD) as u64, bytes)?)
    };
    let mut nodes = Vec::with_capacity(steps.len());
    for step in steps {
        let op = match step.op {
            StepOp::StockBf16 { src, dst } => {
                let a = slot_span(src, SLOT_BODY as u64)?;
                let c = slot_span(dst, SLOT_BODY as u64)?;
                Operation::Gemm(Gemm::contiguous(
                    TRAIN_SLOTS as u32,
                    DIM as u32,
                    DIM as u32,
                    Input::Bf16,
                    a.address(),
                    bufs.b_shift512.address(),
                    c.address(),
                )?)
            }
            StepOp::StockFp32 { src, dst } => {
                let a = slot_span(src, 128)?;
                let c = slot_span(dst, 256)?;
                Operation::Fp32(Fp32Gemm::new(
                    1,
                    64,
                    64,
                    BLayout::Kn,
                    Bf16Matrix::new(a.address(), 128, 64),
                    Bf16Matrix::new(bufs.b_id64.address(), 8192, 64),
                    Fp32Matrix::new(c.address(), 256, 64),
                )?)
            }
            StepOp::ReductionBf16 { src, dst } => {
                let a = slot_span(src, SLOT_BODY as u64)?;
                let c = slot_span(dst, (ELEMS_2048 * 2) as u64)?;
                let g = Gemm::bf16(
                    1,
                    RED_K,
                    RED_N,
                    Bf16Matrix::new(a.address(), SLOT_BODY as u64, RED_K),
                    Bf16Matrix::new(bufs.b_red.address(), RED_B_BYTES as u64, RED_N),
                    Bf16Matrix::new(c.address(), (ELEMS_2048 * 2) as u64, RED_N),
                )?;
                Operation::Reduction(PairedReduction::bf16(g).ok_or("BF16 PairedReduction")?)
            }
            StepOp::Publish { wd_offset, delta } => {
                let target = bufs
                    .routes
                    .subspan((ROUTE_ORIGIN + wd_offset * 4) as u64, 64)?;
                make_publish(target, delta)?
            }
            StepOp::Compact {
                bank,
                wd_offset,
                src,
                dst,
            } => {
                let a = slot_span(src, SLOT_BODY as u64)?;
                let c = slot_span(dst, SLOT_BODY as u64)?;
                let routes = bufs
                    .routes
                    .subspan((ROUTE_ORIGIN + wd_offset * 4) as u64, 32)?;
                let bank_span = if bank == 0 { bufs.bank1 } else { bufs.bank2 };
                Operation::CompactMme(make_compact(a, bank_span, c, routes)?)
            }
            StepOp::TpcAdd4096 {
                src,
                dst,
                bias,
                cache,
            } => {
                let a = slot_span(src, SLOT_BODY as u64)?;
                let c = slot_span(dst, SLOT_BODY as u64)?;
                let scalar = u32::from(u16::from_le_bytes(bf16_exact_i32(bias)));
                Operation::Tpc(make_add(
                    &[Tensor::dense(a, &[128, 32])?, Tensor::dense(c, &[128, 32])?],
                    &[scalar],
                    SPACE_4096,
                    cache,
                )?)
            }
            StepOp::TpcAdd2048 {
                src,
                dst,
                bias,
                cache,
            } => {
                let a = slot_span(src, (ELEMS_2048 * 2) as u64)?;
                let c = slot_span(dst, (ELEMS_2048 * 2) as u64)?;
                let scalar = u32::from(u16::from_le_bytes(bf16_exact_i32(bias)));
                Operation::Tpc(make_add(
                    &[Tensor::dense(a, &[128, 16])?, Tensor::dense(c, &[128, 16])?],
                    &[scalar],
                    SPACE_2048,
                    cache,
                )?)
            }
        };
        nodes.push(Node {
            op,
            after: step.after.clone(),
        });
    }
    Ok(nodes)
}

struct PlanAudit {
    lists: [usize; 2],
    ranks: Vec<usize>,
    total_mme_wds: u32,
}

fn audit_dispatch_plan(
    steps: &[Step],
    map: &[DispatchInfo],
    dispatch_nodes: impl Fn(usize) -> Option<Vec<usize>>,
    tpc_train_lengths: &[u8],
    increments: u32,
    windows: &[u32],
    compact_records: Option<u32>,
) -> Result<PlanAudit> {
    let stats = graph_stats(steps);
    if compact_records != Some(stats.compact_records) {
        return Err(format!(
            "compact_records {compact_records:?} != expected {}",
            stats.compact_records
        )
        .into());
    }
    if windows.is_empty()
        || windows.iter().any(|&w| !(1..128).contains(&w))
        || windows.iter().sum::<u32>() != increments
    {
        return Err(format!("invalid windows {windows:?} for increments {increments}").into());
    }
    if map.len() != increments as usize {
        return Err(format!("dispatch_map len {} != increments {increments}", map.len()).into());
    }
    let mut seen = vec![false; steps.len()];
    let mut ranks = Vec::new();
    let mut lists = [0usize; 2];
    let mut expected_tpc_trains = Vec::new();
    let mut next_group = 0usize;

    for (i, entry) in map.iter().enumerate() {
        match *entry {
            DispatchInfo::Work { group, tile } => {
                if tile != 0 || group != next_group {
                    return Err(format!(
                        "unexpected work group {group} tile {tile} at dispatch {i}"
                    )
                    .into());
                }
                next_group += 1;
                let ids = dispatch_nodes(i).ok_or("missing dispatch_nodes for work")?;
                if ids.is_empty() {
                    return Err(format!("empty work dispatch {i}").into());
                }
                let mut mme_wds = 0usize;
                let mut tpc_wds = 0usize;
                for &id in &ids {
                    let step = steps.get(id).ok_or("dispatch node out of range")?;
                    if seen[id] {
                        return Err(format!("duplicate node {id} in dispatch {i}").into());
                    }
                    if step.after.iter().any(|&dep| !seen[dep]) {
                        return Err(format!("topological violation on node {id}").into());
                    }
                    seen[id] = true;
                    mme_wds += step.op.mme_wds();
                    tpc_wds += step.op.tpc_wds();
                }
                if mme_wds > 64 || tpc_wds > 64 || (mme_wds == 0 && tpc_wds == 0) {
                    return Err(format!(
                        "dispatch {i} WD bounds invalid: mme={mme_wds} tpc={tpc_wds}"
                    )
                    .into());
                }
                lists[0] += usize::from(mme_wds > 0);
                lists[1] += usize::from(tpc_wds > 0);
                ranks.push(2 * usize::from(mme_wds > 0) + 24 * usize::from(tpc_wds > 0));
                if tpc_wds > 1 {
                    expected_tpc_trains.push(tpc_wds as u8);
                }
            }
            DispatchInfo::Signal(_) | DispatchInfo::TpcRelay | DispatchInfo::SignalAndRelay => {
                if dispatch_nodes(i).is_some() {
                    return Err(format!("non-work dispatch {i} returned node IDs").into());
                }
            }
        }
    }
    if seen.iter().any(|&v| !v) {
        return Err("dispatch_map did not cover all DAG nodes".into());
    }
    if tpc_train_lengths != expected_tpc_trains.as_slice() {
        return Err(format!(
            "tpc_train_lengths {tpc_train_lengths:?} != expected {expected_tpc_trains:?}"
        )
        .into());
    }
    Ok(PlanAudit {
        lists,
        ranks,
        total_mme_wds: stats.total_mme_wds,
    })
}

fn check_cross_arm_plans(ctrl: &PreparedDag, cand: &PreparedDag) -> Result<()> {
    if ctrl.compact_records() != cand.compact_records() {
        return Err(format!(
            "candidate changed compact_records {:?} != {:?}",
            cand.compact_records(),
            ctrl.compact_records()
        )
        .into());
    }
    if cand.increments() > ctrl.increments()
        || cand.counters()[0] > ctrl.counters()[0]
        || cand.counters()[1] > ctrl.counters()[1]
    {
        return Err(format!(
            "candidate regressed credits/SOBs: cand ({}, {:?}) > ctrl ({}, {:?})",
            cand.increments(),
            cand.counters(),
            ctrl.increments(),
            ctrl.counters()
        )
        .into());
    }
    let _ = ctrl.mme_static_program_bytes()?;
    let _ = cand.mme_static_program_bytes()?;
    Ok(())
}

fn check_bytes_eq(label: &str, got: &[u8], expected: &[u8]) -> Result<()> {
    if got.len() != expected.len() {
        return Err(format!("{label}: length {} != {}", got.len(), expected.len()).into());
    }
    if let Some(pos) = got.iter().zip(expected).position(|(a, b)| a != b) {
        return Err(format!(
            "{label}: byte {pos} got {:#04x} expected {:#04x}",
            got[pos], expected[pos]
        )
        .into());
    }
    Ok(())
}

struct RunExpect {
    increments: u32,
    counters: [u32; 2],
    mme_counts: (u32, u32, u32),
    reset: bool,
    rx: u64,
}

fn check_run_accounting(
    report: RunReport,
    expect: &RunExpect,
    cg_delta: [u64; 3],
    label: &str,
) -> Result<()> {
    let expected_inc = expect.increments + u32::from(expect.reset);
    if report.sobs[..2] != expect.counters
        || report.sobs[2..] != [0; 6]
        || (
            report.mme_patched,
            report.mme_skipped,
            report.mme_passthrough,
        ) != expect.mme_counts
        || report.compute_increments != expected_inc
        || cg_delta != [u64::from(expected_inc), 0, expect.rx]
    {
        return Err(format!(
            "{label}: accounting mismatch report={report:?} expected_counts={:?} expected_inc={expected_inc} cg_delta={cg_delta:?}",
            expect.mme_counts
        )
        .into());
    }
    Ok(())
}

fn check_arc_cursor(
    before_seq: u32,
    after: [g2cf_proto::mme_indirect::G2cfMmeCtrlV1; 2],
    total_mme_wds: u32,
    reset: bool,
    label: &str,
) -> Result<()> {
    let expected_seq = if reset {
        total_mme_wds
    } else {
        before_seq.wrapping_add(total_mme_wds)
    };
    if after
        .iter()
        .any(|c| c.fault_code != 0 || c.wd_seq != expected_seq)
    {
        return Err(format!(
            "{label}: ARC cursor/fault mismatch expected wd_seq={expected_seq}, got {after:?}"
        )
        .into());
    }
    Ok(())
}

struct Fixture<'a> {
    writer: Writer<'a>,
    add: (StagedKernel, &'a Authenticated<'a>),
    scratch: ResidentBuffer,
    bank1: ResidentBuffer,
    bank2: ResidentBuffer,
    b_shift512: ResidentBuffer,
    b_id64: ResidentBuffer,
    b_red: ResidentBuffer,
}

impl Fixture<'_> {
    fn interior(buf: ResidentBuffer) -> Result<Span> {
        Ok(buf.subspan(GUARD as u64, buf.bytes() - 2 * GUARD as u64)?)
    }

    fn bind(&self, b: &DagBinder<'_>, steps: &[Step]) -> Result<Vec<Node>> {
        let bufs = BindBuffers {
            routes: self.writer.routes.span(),
            scratch: self.scratch.span(),
            bank1: self.bank1.span(),
            bank2: self.bank2.span(),
            b_shift512: Self::interior(self.b_shift512)?,
            b_id64: Self::interior(self.b_id64)?,
            b_red: Self::interior(self.b_red)?,
        };
        bind_steps(
            steps,
            &bufs,
            |target, delta| self.writer.publish(b, target, delta),
            |tensors, scalars, space, cache| {
                b.tpc_launch(self.add.0, self.add.1, tensors, scalars, space, cache)
            },
            |a, bank, c, routes| {
                b.compact_train(
                    DIM as u32,
                    DIM as u32,
                    1,
                    TRAIN_SLOTS as u32,
                    &[(TRAIN_SLOTS as u32, Input::Bf16)],
                    a,
                    bank,
                    EXPERTS as u32,
                    BANK_STRIDE as u32,
                    c,
                    routes,
                )
            },
        )
    }

    fn stage(&self, s: &mut DagSession, exp: &ExpectedRun) -> Result<()> {
        s.upload(self.writer.routes, &exp.routes_init)?;
        s.upload(self.writer.source, &exp.source_bytes)?;
        s.upload(self.scratch, &exp.scratch_in)?;
        Ok(())
    }

    fn verify(&self, s: &mut DagSession, exp: &ExpectedRun, label: &str) -> Result<[Vec<u8>; 2]> {
        let routes = s.download(self.writer.routes)?;
        let source = s.download(self.writer.source)?;
        let scratch = s.download(self.scratch)?;
        check_bytes_eq(&format!("{label} routes"), &routes, &exp.routes_exp)?;
        check_bytes_eq(&format!("{label} source"), &source, &exp.source_bytes)?;
        check_bytes_eq(&format!("{label} scratch"), &scratch, &exp.scratch_exp)?;
        Ok([routes, scratch])
    }

    fn marked(
        &self,
        s: &mut DagSession,
        target: &MarkedArm<'_>,
        rounds: u32,
    ) -> Result<[Vec<u8>; 2]> {
        let MarkedArm {
            case,
            steps,
            plan: p,
            audit,
            arm,
        } = *target;
        let free = s.free_command_pages();
        let mut trace_plan = s.prepare_queue_trace(&[p])?;
        let mut ticks = [const { Vec::new() }; 5];
        let mut samples = Vec::new();
        let mut partitions = Vec::new();
        let mut last_out = None;

        for round in 0..rounds {
            let exp = eval_reference(steps, round + 211)?;
            self.stage(s, &exp)?;
            let cursor = s.mme_counters()?.ok_or("missing MME counters")?[0].wd_seq;
            let reset = !cursor.is_multiple_of(audit.total_mme_wds);
            let before = s.completions();
            let cap = s.run_attributed_queues(&mut trace_plan)?;
            let q = &cap.capture.queues;
            let mut bins = [0u64; 6];
            for d in &cap.dispatches {
                let idx = match d.workers.len() {
                    2 => 0,
                    24 => 1,
                    26 => 2,
                    _ => return Err("unexpected mixed-links marked rank count".into()),
                };
                bins[idx] += d.exclusive_ticks;
            }
            bins[3] = cap.shared_ticks;
            for g in &cap.gaps {
                let idx = match g.boundary {
                    Boundary::WithinWindow => 4,
                    Boundary::BetweenWindows => 5,
                    Boundary::BetweenPrograms => {
                        return Err("unexpected BetweenPrograms gap in single-program trace".into());
                    }
                };
                bins[idx] += g.ticks.end - g.ticks.start;
            }
            if bins.iter().sum::<u64>() != q.coverage.span_ticks
                || bins[4] + bins[5] != q.coverage.ticks[0]
            {
                return Err("mixed-links queue time partition mismatch".into());
            }
            partitions.push((q.coverage.span_ticks, bins));
            replay::audit::check_lists(q, std::iter::once(audit.lists))?;
            let map = p.dispatch_map().ok_or("missing dispatch map")?;
            let mut work = 0usize;
            let mut workers = q.workers.iter().peekable();
            for (i, entry) in map.iter().enumerate() {
                let mut n = 0usize;
                while workers.next_if(|w| w.dispatch == i).is_some() {
                    n += 1;
                }
                let expected = match *entry {
                    DispatchInfo::Work { group, tile: 0 } if group == work => {
                        work += 1;
                        *audit.ranks.get(group).ok_or("unexpected group index")?
                    }
                    DispatchInfo::Work { .. } => return Err("unexpected tile or group".into()),
                    DispatchInfo::Signal(_)
                    | DispatchInfo::TpcRelay
                    | DispatchInfo::SignalAndRelay => 0,
                };
                if n != expected {
                    return Err(format!("dispatch {i} has {n} ranks, expected {expected}").into());
                }
            }
            if workers.next().is_some() || work != audit.ranks.len() {
                return Err("incomplete mixed-links dispatch worker index".into());
            }
            check_run_accounting(
                q.profile.runs[0].report,
                &RunExpect {
                    increments: p.increments(),
                    counters: p.counters(),
                    mme_counts: exp.mme_counts,
                    reset,
                    rx: 1 + p.window_increments().len() as u64,
                },
                delta(s.completions(), before),
                &format!("{case:?} arm={arm} queue round={round}"),
            )?;
            check_arc_cursor(
                cursor,
                s.mme_counters()?.ok_or("missing MME counters")?,
                audit.total_mme_wds,
                reset,
                &format!("{case:?} arm={arm} queue round={round}"),
            )?;
            let c = &q.coverage;
            samples.push((q.profile.started, c.origin));
            for (bin, t) in ticks.iter_mut().zip([
                c.span_ticks,
                c.union_ticks(Engine::Mme),
                c.union_ticks(Engine::Tpc),
                c.ticks[3],
                c.ticks[0],
            ]) {
                bin.push(t);
            }
            last_out = Some(self.verify(s, &exp, &format!("{case:?} arm={arm} queue"))?);
        }

        if rounds > 1 {
            let (start, a) = samples[0];
            let (end, b) = samples[samples.len() - 1];
            let hz = trace::calibrate(a, b, end.duration_since(start))?;
            if !(49_500_000..=50_500_000).contains(&hz) {
                return Err(format!("mixed-links QMAN calibration out of range: {hz}").into());
            }
            let us = ticks.map(|mut v| {
                v.sort_unstable();
                v[v.len() / 2] as f64 * 1e6 / hz as f64
            });
            partitions.sort_by_key(|p| p.0);
            let bins = partitions[partitions.len() / 2]
                .1
                .map(|t| t as f64 * 1e6 / hz as f64);
            println!(
                "MIXED_LINKS {case:?} arm={arm} QMAN_Hz={hz} queue_us [span, MME, TPC, both, uncovered]={us:.3?} partition_us [mme, tpc, pair, shared, within, window]={bins:.3?}"
            );
        }
        s.release_queue_trace(trace_plan)?;
        if s.free_command_pages() != free {
            return Err("mixed-links queue trace leaked command pages".into());
        }
        last_out.ok_or_else(|| "no queue rounds executed".into())
    }

    fn compare(&self, s: &mut DagSession, case: Case, reverse: bool, smoke: bool) -> Result<()> {
        let steps = case.steps();
        let initial = initial_routes(&graph_stats(&steps));
        s.upload(self.writer.routes, &initial)?;
        check_bytes_eq(
            "initial route guards and zeros",
            &s.download(self.writer.routes)?,
            &initial,
        )?;
        let bind = |b: &DagBinder<'_>| self.bind(b, &steps);
        let order = [0usize, 1].map(|i| i ^ usize::from(reverse));
        let mut built = Vec::with_capacity(2);
        for arm in order {
            let p = match (case, arm) {
                (_, 0) if case.compares_cuts() => s.prepare_greedy_mixed_pipeline(bind)?,
                (_, 0) => s.prepare_routed_pipeline(bind)?,
                _ if case.compares_cuts() && case != Case::RepeatedReaders => {
                    s.prepare_mixed_for_credits(bind)?
                }
                _ => prepare_candidate(s, bind)?,
            };
            built.push(p);
        }
        if reverse {
            built.reverse();
        }
        let [ctrl, cand] = built.as_slice() else {
            return Err("missing comparison arms".into());
        };
        check_cross_arm_plans(ctrl, cand)?;
        if case.compares_cuts()
            && (cand.increments() >= ctrl.increments()
                || cand.command_pages() > ctrl.command_pages())
        {
            return Err("expected a smaller checked mixed schedule".into());
        }
        let audits = [ctrl, cand].map(|p| {
            audit_dispatch_plan(
                &steps,
                p.dispatch_map().ok_or("missing dispatch_map")?,
                |d| p.dispatch_nodes(d).map(|ids| ids.to_vec()),
                p.tpc_train_lengths(),
                p.increments(),
                &p.window_increments(),
                p.compact_records(),
            )
        });
        let audits = [
            audits[0].as_ref().map_err(|e| e.to_string())?,
            audits[1].as_ref().map_err(|e| e.to_string())?,
        ];
        for (arm, (p, a)) in [ctrl, cand].into_iter().zip(audits).enumerate() {
            println!(
                "MIXED_LINKS {case:?} arm={arm} nodes={} mme_wds={} lists={:?} records={:?} pages={} credits={} SOB={:?} windows={} bytes={:?}",
                steps.len(),
                a.total_mme_wds,
                a.lists,
                p.compact_records(),
                p.command_pages(),
                p.increments(),
                p.counters(),
                p.window_increments().len(),
                p.mme_static_program_bytes()?,
            );
        }

        s.configure_reports(true, true)?;
        let total_steps = if smoke {
            WARM_STEPS
        } else {
            WARM_STEPS + TIMED_STEPS
        };
        let mut comparisons: [ArmComparison; 2] = Default::default();
        for step in 0..total_steps {
            if !smoke && step == WARM_STEPS {
                s.set_mme_completion_reports(true)?;
            }
            // Exercise 3 consecutive replay steps on warmups (and all smoke steps)
            // and 2 paired replay steps (switch + immediate replay) during timing.
            // Keep `arm` outside `repeat` so repeat 0 switches tables and repeats 1..
            // exercise true same-program replays with zero MME apply/reset overhead.
            let replays = if step < WARM_STEPS { 3 } else { 2 };
            let exps: Vec<ExpectedRun> = (0..replays)
                .map(|repeat| eval_reference(&steps, step * 5 + repeat as u32))
                .collect::<Result<_>>()?;
            let mut captured: Vec<[Option<[Vec<u8>; 2]>; 2]> = vec![[None, None]; replays];
            for arm in order {
                let p = &built[arm];
                let a = audits[arm];
                for (repeat, exp) in exps.iter().enumerate() {
                    let label = format!("{case:?} arm={arm} step={step} rep={repeat}");
                    let start = Instant::now();
                    self.stage(s, exp)?;
                    let cursor = s.mme_counters()?.ok_or("missing MME counters")?[0].wd_seq;
                    let reset = !cursor.is_multiple_of(a.total_mme_wds);
                    let windows = p.window_increments().len() as u64;
                    let before = s.completions();
                    let profiled = step % 2 == 1;
                    let measure = !smoke && step >= WARM_STEPS && repeat < 2;
                    let report = if profiled {
                        let prof = s.run_sequence_profiled(&[p])?;
                        let r = prof.runs[0];
                        if repeat > 0
                            && (!r.host.mme_apply.is_zero() || !r.host.mme_reset.is_zero())
                        {
                            return Err(format!(
                                "{label}: replay unexpectedly applied or reset MME {:?}",
                                r.host
                            )
                            .into());
                        }
                        if measure {
                            comparisons[repeat].profiled[arm].push([
                                prof.wall,
                                r.host.mme_setup,
                                r.host.mme_apply,
                                r.host.mme_reset,
                                r.report.submit_to_drain,
                                r.host.reset_submit_to_drain,
                                r.host.mme_check,
                            ]);
                        }
                        r.report
                    } else {
                        let t = Instant::now();
                        let reps = s.run_sequence(&[p])?;
                        if measure {
                            comparisons[repeat].plain[arm].push(t.elapsed());
                        }
                        reps[0]
                    };
                    check_run_accounting(
                        report,
                        &RunExpect {
                            increments: p.increments(),
                            counters: p.counters(),
                            mme_counts: exp.mme_counts,
                            reset,
                            rx: windows,
                        },
                        delta(s.completions(), before),
                        &label,
                    )?;
                    check_arc_cursor(
                        cursor,
                        s.mme_counters()?.ok_or("missing MME counters")?,
                        a.total_mme_wds,
                        reset,
                        &label,
                    )?;
                    let out = self.verify(s, exp, &label)?;
                    if measure && !profiled {
                        comparisons[repeat].full[arm].push(start.elapsed());
                    }
                    captured[repeat][arm] = Some(out);
                }
            }
            for (repeat, pair) in captured.into_iter().enumerate() {
                let [Some(c0), Some(c1)] = pair else {
                    return Err("missing arm output".into());
                };
                check_bytes_eq(
                    &format!("{case:?} rep={repeat} ctrl-vs-cand routes"),
                    &c1[0],
                    &c0[0],
                )?;
                check_bytes_eq(
                    &format!("{case:?} rep={repeat} ctrl-vs-cand scratch"),
                    &c1[1],
                    &c0[1],
                )?;
            }
        }
        if !smoke {
            for (repeat, cmp) in comparisons.iter_mut().enumerate() {
                cmp.report(case, repeat)?;
            }
        }

        // Queue timing and attribution on both arms in balanced order.
        let rounds = if smoke { 1 } else { 9 };
        let mut q_out: [Option<[Vec<u8>; 2]>; 2] = [None, None];
        for arm in order {
            let target = MarkedArm {
                case,
                steps: &steps,
                plan: &built[arm],
                audit: audits[arm],
                arm,
            };
            q_out[arm] = Some(self.marked(s, &target, rounds)?);
        }
        let [Some(q0), Some(q1)] = q_out else {
            return Err("missing queue arm output".into());
        };
        check_bytes_eq(
            &format!("{case:?} queue ctrl-vs-cand routes"),
            &q1[0],
            &q0[0],
        )?;
        check_bytes_eq(
            &format!("{case:?} queue ctrl-vs-cand scratch"),
            &q1[1],
            &q0[1],
        )?;

        for p in built {
            s.verify_program(&p)?;
            s.release(p)?;
        }
        Ok(())
    }
}

struct MarkedArm<'a> {
    case: Case,
    steps: &'a [Step],
    plan: &'a PreparedDag,
    audit: &'a PlanAudit,
    arm: usize,
}

#[derive(Default)]
struct ArmComparison {
    plain: [Vec<Duration>; 2],
    full: [Vec<Duration>; 2],
    profiled: [Vec<[Duration; 7]>; 2],
}

impl ArmComparison {
    fn report(&mut self, case: Case, repeat: usize) -> Result<()> {
        let expected = (TIMED_STEPS / 2) as usize;
        let wins = |a: &[Duration], b: &[Duration]| a.iter().zip(b).filter(|(x, y)| y < x).count();
        let drain = self
            .profiled
            .each_ref()
            .map(|rows| rows.iter().map(|r| r[4]).collect::<Vec<_>>());
        println!(
            "MIXED_LINKS {case:?} replay={repeat} wins [plain,drain,full]=[{}, {}, {}]/{expected}",
            wins(&self.plain[0], &self.plain[1]),
            wins(&drain[0], &drain[1]),
            wins(&self.full[0], &self.full[1]),
        );
        for arm in 0..2 {
            if self.plain[arm].len() != expected
                || self.full[arm].len() != expected
                || self.profiled[arm].len() != expected
                || self.profiled[arm]
                    .iter()
                    .any(|r| r[2].is_zero() != (repeat == 1) || !r[3].is_zero())
            {
                return Err("incomplete or mismatched mixed-links switch/replay timings".into());
            }
            if case.compares_cuts() {
                // Preserve pair order before percentiles sorts the samples.
                // Each plain trial is followed by a separate profiled trial.
                for i in 0..expected {
                    let [wall, setup, apply, reset, active, reset_drain, check] =
                        self.profiled[arm][i].map(|t| t.as_nanos());
                    println!(
                        "CUTS {case:?} replay={repeat} arm={arm} pair={i} plain_ns={} full_ns={} prof_ns={wall} setup_ns={setup} apply_ns={apply} reset_ns={reset} drain_ns={active} reset_drain_ns={reset_drain} check_ns={check}",
                        self.plain[arm][i].as_nanos(),
                        self.full[arm][i].as_nanos()
                    );
                }
            }
            let (plain_p50, plain_p95, _) = percentiles(&mut self.plain[arm]);
            let (full_p50, full_p95, _) = percentiles(&mut self.full[arm]);
            let medians: [f64; 7] = std::array::from_fn(|i| {
                percentiles(&mut self.profiled[arm].iter().map(|r| r[i]).collect::<Vec<_>>()).0
            });
            println!(
                "MIXED_LINKS {case:?} replay={repeat} arm={arm} us plain={plain_p50:.3} p95={plain_p95:.3} full={full_p50:.3} p95={full_p95:.3} [prof,setup,apply,reset,drain,rdrain,check]={medians:.3?}"
            );
        }
        Ok(())
    }
}

/// Qualified live driver comparing `prepare_routed_pipeline` (greedy mixed
/// for independent groups) against
/// `prepare_mixed_pipeline` on linked `P -> T0 -> C1 -> T1 -> C2 -> T2`
/// graphs with independent guarded stock/passthrough spans and paired reductions.
pub fn compact_mixed_links_sweep(
    slice_path: &Path,
    add_path: &Path,
    reverse: bool,
    smoke: bool,
) -> Result<()> {
    let slice_raw = fs::read(slice_path)?;
    let slice_kernel = SPEC.authenticate_u32_slice(Kernel::binary(&slice_raw)?, SLICE)?;
    let add_raw = fs::read(add_path)?;
    let add_kernel = BF16_ADD.authenticate(Kernel::binary(&add_raw)?)?;

    let config = DagConfig {
        hbm_bytes: 96 << 20,
        shared_bytes: 48 << 20,
    };
    let mut s = DagSession::open_compact_mme_reports(config)?;
    // This sweep times the table switch handshake, so it turns the default
    // setup options off. Shared tables would remove the switch it measures.
    s.set_compact_setup_policy(CompactSetupPolicy::NONE)?;
    s.configure_reports(true, true)?;
    if s.set_parallel_mme_readback(true).is_ok() {
        return Err("concurrent MME readback modes accepted".into());
    }

    let slice_code = s.stage_kernel(&slice_kernel)?;
    let add_code = s.stage_kernel(&add_kernel)?;
    let source_buf = s.alloc_hbm(256)?;
    let mut writer = Writer {
        kernel: &slice_kernel,
        code: slice_code,
        source: source_buf,
        routes: s.alloc_compact_routes(BYTES as u64)?,
    };
    let free = s.free_command_pages();
    check_offsets(&mut s, &writer)?;
    writer.routes = s.alloc_compact_routes(ROUTES_BYTES as u64)?;

    let upload_bank = |s: &mut DagSession, bank: u8| -> Result<(ResidentBuffer, Vec<u8>)> {
        let total = EXPERTS * BANK_STRIDE;
        let buf = s.alloc_hbm_aligned(total as u64, GUARD as u64)?;
        for id in 0..EXPERTS {
            s.upload_range(buf, (id * BANK_STRIDE) as u64, &bank_matrix(bank, id))?;
            s.upload_range(
                buf,
                (id * BANK_STRIDE + BANK_MAT_BYTES) as u64,
                &[POISON; GUARD],
            )?;
        }
        let img = s.download(buf)?;
        Ok((buf, img))
    };
    let (bank1, bank1_img) = upload_bank(&mut s, 0)?;
    let (bank2, bank2_img) = upload_bank(&mut s, 1)?;

    let upload_guarded = |s: &mut DagSession, body: &[u8]| -> Result<(ResidentBuffer, Vec<u8>)> {
        let img = guarded_buf(body);
        let buf = s.alloc_hbm_aligned(img.len() as u64, GUARD as u64)?;
        s.upload(buf, &img)?;
        Ok((buf, img))
    };
    let (b_shift512, b_shift512_img) = upload_guarded(&mut s, &build_b_shift512())?;
    let (b_id64, b_id64_img) = upload_guarded(&mut s, &build_b_id64())?;
    let (b_red, b_red_img) = upload_guarded(&mut s, &build_b_red())?;

    let scratch = s.alloc_sram((NUM_SLOTS * SLOT_PITCH) as u64)?;
    let fixture = Fixture {
        writer,
        add: (add_code, &add_kernel),
        scratch,
        bank1,
        bank2,
        b_shift512,
        b_id64,
        b_red,
    };

    let pi = s.compute_pi();
    for &case in Case::list(smoke) {
        fixture.compare(&mut s, case, reverse, smoke)?;
        if s.free_command_pages() != free {
            return Err(format!("mixed-links {case:?} leaked command pages").into());
        }
    }

    for (label, buf, img) in [
        ("bank1", bank1, &bank1_img),
        ("bank2", bank2, &bank2_img),
        ("b_shift512", b_shift512, &b_shift512_img),
        ("b_id64", b_id64, &b_id64_img),
        ("b_red", b_red, &b_red_img),
    ] {
        check_bytes_eq(&format!("{label} post-check"), &s.download(buf)?, img)?;
    }
    s.check_kernel_image(slice_code, &slice_kernel.image())?;
    s.check_kernel_image(add_code, &add_kernel.image())?;
    s.set_mme_completion_reports(false)?;
    s.restore_mme_passthrough()?;
    let bytes = s.compute_pi().wrapping_sub(pi);
    if (!smoke && u64::from(bytes) < 2 * CCB)
        || s.free_command_pages() != free
        || s.mme_counters()?
            .ok_or("missing MME ARC pair")?
            .iter()
            .any(|c| c.mode != 0 || c.flags != 0 || c.fault_code != 0)
    {
        return Err(format!(
            "mixed-links cleanup or rollover failed (PI+{bytes}, free={}/{free})",
            s.free_command_pages()
        )
        .into());
    }
    s.close()?;
    println!(
        "PASS compact mixed links smoke={smoke} reverse={reverse} CCB bytes={bytes} mode zero"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        arena::Arena,
        packets::{
            Completion, SyncPool,
            dag::{CompactTrain, Dag, Fusion, KernelBinding, Signaling, WindowPolicy},
        },
        tpc::Authenticated,
    };
    use g2cf_proto::{
        crypto::sha384,
        mme_indirect::{
            COMPACT_PASSTHROUGH, COMPACT_RUN_BYTES, CTRL_FLAG_COMPACT_BUCKETS,
            CTRL_FLAG_WAIT_VIRT_TPC_SOB, G2cfMmeCompactRun, G2cfMmeCtrlV1, MODE_BUCKET_V2,
        },
    };

    const HBM_BASE: u64 = 0x1001_6000_5000_0000;
    const SM_BASE: u64 = 0x1000_007f_fc50_0000;

    fn test_pool() -> SyncPool {
        SyncPool::new(SM_BASE, 512, 8, 640, 24).unwrap()
    }

    fn test_slice_auth(text: &'static [u8]) -> Authenticated<'static> {
        let mut spec = SPEC;
        spec.text_sha384 = sha384(text);
        spec.authenticate_u32_slice(Kernel::binary(text).unwrap(), SLICE)
            .unwrap()
    }

    fn test_add_auth(text: &'static [u8]) -> Authenticated<'static> {
        let mut spec = BF16_ADD;
        spec.text_sha384 = sha384(text);
        spec.authenticate(Kernel::binary(text).unwrap()).unwrap()
    }

    struct OfflineEnv {
        commands: Span,
        table: Span,
        routes: Span,
        source: Span,
        scratch: Span,
        bank1: Span,
        bank2: Span,
        b_shift512: Span,
        b_id64: Span,
        b_red: Span,
        slice_code: Span,
        add_code: Span,
        slice_auth: Authenticated<'static>,
        add_auth: Authenticated<'static>,
    }

    impl OfflineEnv {
        fn new() -> Self {
            let mut hbm = Arena::hbm(HBM_BASE, 128 << 20).unwrap();
            let commands = hbm.persistent(16 << 20, 4096).unwrap();
            let slice_code = hbm.persistent(65536, 65536).unwrap();
            let add_code = hbm.persistent(65536, 65536).unwrap();
            let table = hbm.persistent(64 * 1024, 4096).unwrap();
            let routes = hbm.persistent(ROUTES_BYTES as u64, 4096).unwrap();
            let source = hbm.persistent(256, 128).unwrap();
            let bank1 = hbm
                .persistent((EXPERTS * BANK_STRIDE) as u64, 4096)
                .unwrap();
            let bank2 = hbm
                .persistent((EXPERTS * BANK_STRIDE) as u64, 4096)
                .unwrap();
            let b_shift512 = hbm
                .persistent((BANK_MAT_BYTES + 2 * GUARD) as u64, 4096)
                .unwrap();
            let b_id64 = hbm.persistent((8192 + 2 * GUARD) as u64, 4096).unwrap();
            let b_red = hbm
                .persistent((RED_B_BYTES + 2 * GUARD) as u64, 4096)
                .unwrap();
            let mut sram = Arena::sram(crate::arena::SRAM_BYTES).unwrap();
            let scratch = sram
                .persistent((NUM_SLOTS * SLOT_PITCH) as u64, 4096)
                .unwrap();
            Self {
                commands,
                table,
                routes,
                source,
                scratch,
                bank1,
                bank2,
                b_shift512,
                b_id64,
                b_red,
                slice_code,
                add_code,
                slice_auth: test_slice_auth(&[0; 64]),
                add_auth: test_add_auth(&[0; 32]),
            }
        }

        fn data_buffers(&self) -> Vec<Span> {
            vec![
                self.routes,
                self.source,
                self.scratch,
                self.bank1,
                self.bank2,
                self.b_shift512,
                self.b_id64,
                self.b_red,
            ]
        }

        fn owned_with_code(&self) -> Vec<Span> {
            let mut v = self.data_buffers();
            v.extend([self.slice_code, self.add_code]);
            v
        }

        fn kernels(&self) -> Vec<KernelBinding> {
            vec![
                KernelBinding::from_authenticated(self.slice_code, &self.slice_auth),
                KernelBinding::from_authenticated(self.add_code, &self.add_auth),
            ]
        }

        fn bind(&self, steps: &[Step]) -> Result<Vec<Node>> {
            let owned = self.owned_with_code();
            let bufs = BindBuffers {
                routes: self.routes,
                scratch: self.scratch,
                bank1: self.bank1,
                bank2: self.bank2,
                b_shift512: self
                    .b_shift512
                    .subspan(GUARD as u64, BANK_MAT_BYTES as u64)?,
                b_id64: self.b_id64.subspan(GUARD as u64, 8192)?,
                b_red: self.b_red.subspan(GUARD as u64, RED_B_BYTES as u64)?,
            };
            bind_steps(
                steps,
                &bufs,
                |target, delta| {
                    let (output, offset) = SLICE.descriptor(self.routes, target)?;
                    Ok(Operation::Tpc(self.slice_auth.launch(
                        &owned,
                        self.slice_code,
                        &[Tensor::dense(self.source, &[64])?, output],
                        &[offset, delta, 15],
                        POINT,
                        Cache::Prefetch,
                    )?))
                },
                |tensors, scalars, space, cache| {
                    Ok(self.add_auth.launch(
                        &owned,
                        self.add_code,
                        tensors,
                        scalars,
                        space,
                        cache,
                    )?)
                },
                |a, bank, c, routes| {
                    Ok(CompactTrain::new(
                        DIM as u32,
                        DIM as u32,
                        1,
                        TRAIN_SLOTS as u32,
                        &[(TRAIN_SLOTS as u32, Input::Bf16)],
                        a,
                        bank,
                        EXPERTS as u32,
                        BANK_STRIDE as u32,
                        c,
                        routes,
                    )?)
                },
            )
        }

        fn compile(
            &self,
            nodes: &[Node],
            signaling: Signaling,
        ) -> std::result::Result<Dag, crate::packets::PacketError> {
            Dag::new_with_capabilities(
                nodes,
                &self.data_buffers(),
                self.commands,
                &self.kernels(),
                &test_pool(),
                None,
                signaling,
            )
        }
    }

    fn dag_window_increments(d: &Dag) -> Vec<u32> {
        if d.windows.is_empty() {
            return vec![d.increments()];
        }
        let mut start = 0;
        d.windows
            .iter()
            .map(|w| {
                let n = w.end - start;
                start = w.end;
                n
            })
            .collect()
    }

    fn bf16_to_f32(lo: u8, hi: u8) -> f32 {
        f32::from_bits((u32::from(hi) << 24) | (u32::from(lo) << 16))
    }

    fn f32_to_bf16_rne(v: f32) -> [u8; 2] {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        let rounded = bits.wrapping_add(0x7fff + lsb);
        [(rounded >> 16) as u8, (rounded >> 24) as u8]
    }

    /// Independent brute-force byte-level simulator directly reading the
    /// uploaded BF16 weight matrix byte arrays and route byte array without
    /// sharing any formula from `eval_reference`.
    fn brute_force_simulate(steps: &[Step], exp: &ExpectedRun) -> (Vec<u8>, Vec<u8>) {
        let banks: [Vec<Vec<u8>>; 2] = [
            (0..EXPERTS).map(|id| bank_matrix(0, id)).collect(),
            (0..EXPERTS).map(|id| bank_matrix(1, id)).collect(),
        ];
        let b_shift512 = build_b_shift512();
        let b_id64 = build_b_id64();
        let b_red = build_b_red();

        let mut routes = exp.routes_init.clone();
        let mut scratch = exp.scratch_in.clone();

        let matmul_bf16 = |a: &[u8], b: &[u8], m: usize, k: usize, n: usize| -> Vec<u8> {
            let mut out = vec![0u8; m * n * 2];
            for kk in 0..k {
                let b_row = &b[2 * kk * n..2 * (kk + 1) * n];
                for c in 0..n {
                    let b0 = b_row[2 * c];
                    let b1 = b_row[2 * c + 1];
                    if b0 == 0 && b1 == 0 {
                        continue;
                    }
                    let bv = bf16_to_f32(b0, b1);
                    for r in 0..m {
                        let a_off = 2 * (r * k + kk);
                        let av = bf16_to_f32(a[a_off], a[a_off + 1]);
                        let o = 2 * (r * n + c);
                        let cur = bf16_to_f32(out[o], out[o + 1]);
                        out[o..o + 2].copy_from_slice(&f32_to_bf16_rne(cur + av * bv));
                    }
                }
            }
            out
        };

        for step in steps {
            match step.op {
                StepOp::StockBf16 { src, dst } => {
                    let a_off = src * SLOT_PITCH + GUARD;
                    let c_off = dst * SLOT_PITCH + GUARD;
                    let res = matmul_bf16(
                        &scratch[a_off..a_off + SLOT_BODY],
                        &b_shift512,
                        TRAIN_SLOTS,
                        DIM,
                        DIM,
                    );
                    scratch[c_off..c_off + SLOT_BODY].copy_from_slice(&res);
                }
                StepOp::StockFp32 { src, dst } => {
                    let a_off = src * SLOT_PITCH + GUARD;
                    let c_off = dst * SLOT_PITCH + GUARD;
                    for c in 0..64 {
                        let mut acc = 0.0f32;
                        for kk in 0..64 {
                            let av =
                                bf16_to_f32(scratch[a_off + 2 * kk], scratch[a_off + 2 * kk + 1]);
                            let b_off = 2 * (kk * 64 + c);
                            let bv = bf16_to_f32(b_id64[b_off], b_id64[b_off + 1]);
                            acc += av * bv;
                        }
                        scratch[c_off + 4 * c..c_off + 4 * c + 4]
                            .copy_from_slice(&acc.to_le_bytes());
                    }
                }
                StepOp::ReductionBf16 { src, dst } => {
                    let a_off = src * SLOT_PITCH + GUARD;
                    let c_off = dst * SLOT_PITCH + GUARD;
                    let res = matmul_bf16(
                        &scratch[a_off..a_off + SLOT_BODY],
                        &b_red,
                        1,
                        RED_K as usize,
                        RED_N as usize,
                    );
                    scratch[c_off..c_off + ELEMS_2048 * 2].copy_from_slice(&res);
                }
                StepOp::Publish { wd_offset, delta } => {
                    let byte_off = ROUTE_ORIGIN + wd_offset * 4;
                    for i in 0..16 {
                        let raw = u32::from_le_bytes(
                            exp.source_bytes[4 * i..4 * i + 4].try_into().unwrap(),
                        );
                        let m_rows = raw >> 16;
                        let out_word = if m_rows == 0 {
                            0u32
                        } else {
                            let id = ((raw & 0xffff) + delta) & 15;
                            id | (m_rows << 16)
                        };
                        routes[byte_off + 4 * i..byte_off + 4 * i + 4]
                            .copy_from_slice(&out_word.to_le_bytes());
                    }
                }
                StepOp::Compact {
                    bank,
                    wd_offset,
                    src,
                    dst,
                } => {
                    let a_off = src * SLOT_PITCH + GUARD;
                    let c_off = dst * SLOT_PITCH + GUARD;
                    for s_idx in 0..TRAIN_SLOTS {
                        let r_off = ROUTE_ORIGIN + (wd_offset + s_idx) * 4;
                        let word =
                            G2cfMmeCompactSlot::from_le_bytes(&routes[r_off..r_off + 4]).unwrap();
                        if word.m_rows == 0 {
                            continue;
                        }
                        let row_bytes = DIM * 2;
                        let res = matmul_bf16(
                            &scratch[a_off + s_idx * row_bytes..a_off + (s_idx + 1) * row_bytes],
                            &banks[bank as usize][word.expert_id as usize],
                            1,
                            DIM,
                            DIM,
                        );
                        scratch[c_off + s_idx * row_bytes..c_off + (s_idx + 1) * row_bytes]
                            .copy_from_slice(&res);
                    }
                }
                StepOp::TpcAdd4096 { src, dst, bias, .. } => {
                    let a_off = src * SLOT_PITCH + GUARD;
                    let c_off = dst * SLOT_PITCH + GUARD;
                    let bf_bias = bias as f32;
                    for i in 0..ELEMS_4096 {
                        let av = bf16_to_f32(scratch[a_off + 2 * i], scratch[a_off + 2 * i + 1]);
                        let enc = f32_to_bf16_rne(av + bf_bias);
                        scratch[c_off + 2 * i..c_off + 2 * i + 2].copy_from_slice(&enc);
                    }
                }
                StepOp::TpcAdd2048 { src, dst, bias, .. } => {
                    let a_off = src * SLOT_PITCH + GUARD;
                    let c_off = dst * SLOT_PITCH + GUARD;
                    let bf_bias = bias as f32;
                    for i in 0..ELEMS_2048 {
                        let av = bf16_to_f32(scratch[a_off + 2 * i], scratch[a_off + 2 * i + 1]);
                        let enc = f32_to_bf16_rne(av + bf_bias);
                        scratch[c_off + 2 * i..c_off + 2 * i + 2].copy_from_slice(&enc);
                    }
                }
            }
        }
        (routes, scratch)
    }

    #[test]
    fn linked_chains_enforce_single_predecessor_and_exact_geometry() {
        for &case in Case::list(false) {
            let steps = case.steps();
            let stats = graph_stats(&steps);
            let mut groups = 0usize;
            for (i, step) in steps.iter().enumerate() {
                if let StepOp::Publish { wd_offset, .. } = step.op {
                    groups += 1;
                    // Verify exact P -> T0 -> C1 -> T1 -> C2 -> T2 chain with 1 pred each.
                    assert!(matches!(steps[i + 1].op, StepOp::TpcAdd4096 { .. }));
                    assert_eq!(steps[i + 1].after, vec![i]);
                    assert!(matches!(
                        steps[i + 2].op,
                        StepOp::Compact {
                            bank: 0,
                            wd_offset: w,
                            ..
                        } if w == wd_offset
                    ));
                    assert_eq!(steps[i + 2].after, vec![i + 1]);
                    assert!(matches!(steps[i + 3].op, StepOp::TpcAdd4096 { .. }));
                    assert_eq!(steps[i + 3].after, vec![i + 2]);
                    assert!(matches!(
                        steps[i + 4].op,
                        StepOp::Compact {
                            bank: 1,
                            wd_offset: w,
                            ..
                        } if w == wd_offset + TRAIN_SLOTS
                    ));
                    assert_eq!(steps[i + 4].after, vec![i + 3]);
                    assert!(matches!(steps[i + 5].op, StepOp::TpcAdd4096 { .. }));
                    assert_eq!(steps[i + 5].after, vec![i + 4]);
                }
            }
            let total_tpc: usize = steps.iter().map(|s| s.op.tpc_wds()).sum();
            let reductions = steps
                .iter()
                .filter(|s| matches!(s.op, StepOp::ReductionBf16 { .. }))
                .count();
            assert!(groups >= 2);
            assert!(reductions >= 1);
            match case {
                Case::SmokeLinks => {
                    assert_eq!(stats.total_mme_wds, 41);
                    assert_eq!(total_tpc, 9);
                }
                Case::Exact64TpcWrap => {
                    assert_eq!(stats.total_mme_wds, 64);
                    assert_eq!(total_tpc, 34);
                }
                Case::Split64 => {
                    assert_eq!(stats.total_mme_wds, 127);
                    assert_eq!(total_tpc, 22);
                    assert_eq!(groups, 5);
                    assert_eq!(reductions, 2);
                }
                Case::IndependentGroups => {
                    assert_eq!(stats.total_mme_wds, 90);
                    assert_eq!(total_tpc, 20);
                    assert_eq!(groups, 5);
                    assert_eq!(reductions, 5);
                }
                Case::LongGroups => {
                    assert_eq!(stats.total_mme_wds, 270);
                    assert_eq!(total_tpc, 60);
                    assert_eq!(groups, 15);
                    assert_eq!(reductions, 15);
                }
                Case::ReaderCut => {
                    assert_eq!(stats.total_mme_wds, 54);
                    assert_eq!(total_tpc, 66);
                    assert_eq!(groups, 3);
                    assert_eq!(reductions, 3);
                }
                Case::RepeatedReaders => {
                    assert_eq!(stats.total_mme_wds, 126);
                    assert_eq!(total_tpc, 194);
                    assert_eq!(groups, 7);
                    assert_eq!(reductions, 7);
                }
            }
        }
    }

    #[test]
    fn offline_lowering_audits_all_cases_controls_and_compact_tables() {
        let env = OfflineEnv::new();
        let cg = Completion {
            index: 1,
            tdr: true,
            force_order_inc: 1,
        };
        for &case in Case::list(false) {
            let steps = case.steps();
            let stats = graph_stats(&steps);
            let nodes = env.bind(&steps).unwrap();
            let mixed = env
                .compile(
                    &nodes,
                    Signaling::Fused {
                        table: Some(env.table),
                        depth: 128,
                        policy: Fusion::MixedPipeline,
                    },
                )
                .unwrap();
            let routed = env
                .compile(
                    &nodes,
                    Signaling::Fused {
                        table: Some(env.table),
                        depth: 128,
                        policy: Fusion::RoutedPipeline,
                    },
                )
                .unwrap();
            if case.compares_cuts() {
                let balanced = env
                    .compile(
                        &nodes,
                        Signaling::Fused {
                            table: Some(env.table),
                            depth: 128,
                            policy: Fusion::BalancedMixed,
                        },
                    )
                    .unwrap();
                assert_eq!(
                    mixed.compact_plan().unwrap().table_bytes,
                    balanced.compact_plan().unwrap().table_bytes
                );
                assert!(
                    balanced.increments() < mixed.increments(),
                    "credits {} -> {}",
                    mixed.increments(),
                    balanced.increments()
                );
                assert!(balanced.image().1.len() <= mixed.image().1.len());
                let selected = env
                    .compile(
                        &nodes,
                        Signaling::Fused {
                            table: Some(env.table),
                            depth: 128,
                            policy: Fusion::MixedThroughput,
                        },
                    )
                    .unwrap();
                let relays = |dag: &Dag| {
                    dag.dispatch_map()
                        .unwrap()
                        .iter()
                        .filter(|row| {
                            matches!(row, DispatchInfo::TpcRelay | DispatchInfo::SignalAndRelay)
                        })
                        .count()
                };
                let removed = match case {
                    Case::RepeatedReaders => 3,
                    Case::ReaderCut => 1,
                    _ => 0,
                };
                assert_eq!(relays(&mixed), relays(&balanced) + removed);
                let expected = if removed >= 2 { &balanced } else { &mixed };
                assert_eq!(selected.dispatch_map(), expected.dispatch_map());
                assert_eq!(selected.image().1, expected.image().1);
            }
            let long = env
                .compile(
                    &nodes,
                    Signaling::Fused {
                        table: Some(env.table),
                        depth: 128,
                        policy: Fusion::LongPipeline,
                    },
                )
                .unwrap();
            let windowed = env
                .compile(
                    &nodes,
                    Signaling::CompactWindowed(
                        env.table,
                        WindowPolicy {
                            depth: 128,
                            pair_relays: true,
                        },
                    ),
                )
                .unwrap();

            // All four lowerings must build the exact same sealed Compact Mode 3 table.
            let p_routed = routed.compact_plan().unwrap();
            let p_long = long.compact_plan().unwrap();
            assert_eq!(
                mixed.compact_plan().unwrap().table_bytes,
                p_routed.table_bytes
            );
            assert!(mixed.increments() < routed.increments());
            let p_win = windowed.compact_plan().unwrap();
            assert_eq!(p_routed.table_bytes, p_long.table_bytes);
            assert_eq!(p_routed.table_bytes, p_win.table_bytes);
            assert_eq!(p_routed.total_mme_wds, stats.total_mme_wds);
            assert_eq!(p_routed.compact_wds, stats.compact_wds);
            assert_eq!(p_routed.passthrough_wds, stats.passthrough_wds);
            assert_eq!(p_routed.cfg.mode, MODE_BUCKET_V2);
            assert_eq!(
                p_routed.cfg.flags,
                CTRL_FLAG_COMPACT_BUCKETS | CTRL_FLAG_WAIT_VIRT_TPC_SOB
            );
            assert_eq!(p_routed.cfg.table_entries, stats.compact_records);
            assert_eq!(p_routed.cfg.router_entries, stats.total_mme_wds);
            assert_eq!(
                p_routed.table_bytes.len(),
                stats.compact_records as usize * COMPACT_RUN_BYTES
            );

            // Independently verify every run entry and every passthrough zero span.
            let mut cursor = 0u32;
            let init = initial_routes(&stats);
            assert!(init[..ROUTE_ORIGIN].iter().all(|&b| b == POISON));
            assert!(
                init[ROUTE_ORIGIN + 4 * stats.total_mme_wds as usize..]
                    .iter()
                    .all(|&b| b == POISON)
            );
            let mut zero_spans = p_routed.passthrough_zero_spans.iter();
            for raw in p_routed.table_bytes.chunks_exact(COMPACT_RUN_BYTES) {
                let run = G2cfMmeCompactRun::from_le_bytes(raw).unwrap();
                assert!(run.end > cursor);
                if run.flags == COMPACT_PASSTHROUGH {
                    let span = zero_spans.next().unwrap();
                    let start = (span.address() - env.routes.address()) as usize;
                    assert!(
                        init[start..start + span.bytes() as usize]
                            .iter()
                            .all(|&b| b == 0)
                    );
                    assert_eq!(
                        span.address(),
                        env.routes.address() + ROUTE_ORIGIN as u64 + u64::from(cursor) * 4
                    );
                    assert_eq!(span.bytes(), u64::from(run.end - cursor) * 4);
                } else {
                    assert_eq!(run.end - cursor, TRAIN_SLOTS as u32);
                    assert_eq!(run.k, DIM as u32);
                    assert_eq!(run.n, DIM as u32);
                    assert_eq!(run.max_rows, 1);
                    assert_eq!(run.count, EXPERTS as u32);
                    assert_eq!(run.stride_bytes, BANK_STRIDE as u32);
                    assert!(run.b == [env.bank1.address(); 2] || run.b == [env.bank2.address(); 2]);
                }
                cursor = run.end;
            }
            assert_eq!(cursor, stats.total_mme_wds);
            assert!(zero_spans.next().is_none());

            // RoutedPipeline must not regress against LongPipeline or CompactWindowed.
            assert!(routed.increments() <= long.increments());
            assert!(routed.increments() < windowed.increments());

            // Audit dispatch maps, worker rank totals, static MME bytes, and CCB encoding.
            for dag in [&mixed, &routed, &long, &windowed] {
                let audit = audit_dispatch_plan(
                    &steps,
                    dag.dispatch_map().unwrap(),
                    |d| dag.dispatch_nodes(d).map(|s| s.to_vec()),
                    dag.tpc_train_lengths(),
                    dag.increments(),
                    &dag_window_increments(dag),
                    Some(dag.compact_plan().unwrap().cfg.table_entries),
                )
                .unwrap();
                assert_eq!(audit.total_mme_wds, stats.total_mme_wds);
                let _ = dag.mme_static_program_bytes().unwrap();

                let ccb = crate::packets::Ccb::new(u32::MAX - 3, 256, 4).unwrap();
                if dag.windows.is_empty() {
                    let _ = dag.enqueue(ccb, 1, cg, [4, 24], 128).unwrap();
                } else {
                    let ccbs = dag.window_ccbs(ccb, 1, cg, [4, 24], 128).unwrap();
                    assert_eq!(ccbs.len(), dag.windows.len());
                }

                // Verify rank-zero and per-worker queue trace instrumentation offline.
                let mut trace_arena = Arena::hbm(HBM_BASE + (192 << 20), 4 << 20).unwrap();
                let mark_page = trace_arena
                    .persistent(dag.marker_pages() as u64 * 4096, 4096)
                    .unwrap();
                let _ = dag.marked(mark_page).unwrap();
                let worker_bytes = (dag.worker_pages() as u64) * 4096;
                let worker_span = trace_arena.persistent(worker_bytes, 4096).unwrap();
                let (_traced, slots) = dag.worker_markers(worker_span).unwrap();
                assert_eq!(slots.len(), audit.ranks.iter().sum::<usize>());
                let map = dag.dispatch_map().unwrap();
                let mut work = 0usize;
                let mut iter = slots.iter().peekable();
                for (i, entry) in map.iter().enumerate() {
                    let mut n = 0usize;
                    while iter.next_if(|s| s.dispatch == i).is_some() {
                        n += 1;
                    }
                    let expected = match *entry {
                        DispatchInfo::Work { group, tile: 0 } if group == work => {
                            work += 1;
                            audit.ranks[group]
                        }
                        DispatchInfo::Work { .. } => panic!("unexpected work tile/group"),
                        DispatchInfo::Signal(_)
                        | DispatchInfo::TpcRelay
                        | DispatchInfo::SignalAndRelay => 0,
                    };
                    assert_eq!(n, expected, "case={case:?} dispatch={i}");
                }
                assert!(iter.next().is_none());
                assert_eq!(work, audit.ranks.len());
            }
        }
    }

    #[test]
    fn independent_brute_force_simulator_matches_reference_across_all_skips() {
        for &case in Case::list(false) {
            let steps = case.steps();
            for step_seed in 0..7u32 {
                let exp = eval_reference(&steps, step_seed).unwrap();
                let (got_routes, got_scratch) = brute_force_simulate(&steps, &exp);
                check_bytes_eq("bf routes", &got_routes, &exp.routes_exp).unwrap();
                check_bytes_eq("bf scratch", &got_scratch, &exp.scratch_exp).unwrap();
                // Verify skip count behavior matches step_seed % 7 pattern.
                let groups = steps
                    .iter()
                    .filter(|s| matches!(s.op, StepOp::Publish { .. }))
                    .count() as u32;
                let expected_skips = match step_seed % 7 {
                    0 => 0,
                    1 => 2 * groups,
                    2 => 4 * groups,
                    4 | 5 => 8 * groups,
                    6 => 16 * groups,
                    _ => 3 * groups,
                };
                assert_eq!(exp.mme_counts.1, expected_skips);
            }
        }
        // Verify poison (0xa5a5) + negative bias matches under both RNE and RTZ.
        let poison_f32 = bf16_to_f32(POISON, POISON);
        for bias in [-1i32, -2, -3, -4] {
            let sum = poison_f32 + bias as f32;
            assert_eq!(f32_to_bf16_rne(sum), bf16_exact_i32(bias));
            // RTZ truncates low 16 bits of IEEE-754 f32 directly.
            let rtz = [(sum.to_bits() >> 16) as u8, (sum.to_bits() >> 24) as u8];
            assert_eq!(rtz, bf16_exact_i32(bias));
        }
    }

    #[test]
    fn fail_closed_validation_rejects_broken_edges_misaligned_routes_and_corrupt_outputs() {
        let env = OfflineEnv::new();
        let steps = Case::SmokeLinks.steps();

        // 1. Dropping any edge inside P -> T0 -> C1 -> T1 -> C2 -> T2 must fail Dag validation.
        let p_idx = steps
            .iter()
            .position(|s| matches!(s.op, StepOp::Publish { .. }))
            .unwrap();
        for offset in 1..=5 {
            let mut broken = steps.clone();
            broken[p_idx + offset].after.clear();
            let nodes = env.bind(&broken).unwrap();
            assert!(
                env.compile(
                    &nodes,
                    Signaling::Fused {
                        table: Some(env.table),
                        depth: 128,
                        policy: Fusion::RoutedPipeline,
                    },
                )
                .is_err(),
                "dropped edge at P+{offset} unexpectedly compiled"
            );
        }

        // 2. Shifting a Compact train's route offset by 4 bytes must fail Dag validation.
        let mut misaligned = steps.clone();
        if let StepOp::Compact { wd_offset, .. } = &mut misaligned[p_idx + 2].op {
            *wd_offset += 1;
        }
        let nodes = env.bind(&misaligned).unwrap();
        assert!(
            env.compile(
                &nodes,
                Signaling::Fused {
                    table: Some(env.table),
                    depth: 128,
                    policy: Fusion::RoutedPipeline,
                },
            )
            .is_err()
        );

        // 3. Guard corruption, skipped-slot mutation, and ARC/accounting mismatch fail closed.
        let exp = eval_reference(&steps, 1).unwrap();
        let mut corrupt_guard = exp.scratch_exp.clone();
        corrupt_guard[0] ^= 1;
        assert!(check_bytes_eq("guard", &corrupt_guard, &exp.scratch_exp).is_err());

        let mut bad_ctr = [G2cfMmeCtrlV1::default(); 2];
        bad_ctr[0].wd_seq = 41;
        bad_ctr[1].wd_seq = 41;
        check_arc_cursor(0, bad_ctr, 41, false, "ok").unwrap();
        bad_ctr[1].wd_seq = 40;
        assert!(check_arc_cursor(0, bad_ctr, 41, false, "skew").is_err());
        bad_ctr[1].wd_seq = 41;
        bad_ctr[0].fault_code = 1;
        assert!(check_arc_cursor(0, bad_ctr, 41, false, "fault").is_err());

        // 4. Plan audit rejects bad compact_records, missing nodes, duplicate nodes,
        // topological inversions, and mismatched tpc_train_lengths.
        let nodes = env.bind(&steps).unwrap();
        let dag = env
            .compile(
                &nodes,
                Signaling::Fused {
                    table: Some(env.table),
                    depth: 128,
                    policy: Fusion::RoutedPipeline,
                },
            )
            .unwrap();
        let map = dag.dispatch_map().unwrap();
        let win = dag_window_increments(&dag);
        let recs = dag.compact_plan().unwrap().cfg.table_entries;
        assert!(
            audit_dispatch_plan(
                &steps,
                map,
                |d| dag.dispatch_nodes(d).map(|s| s.to_vec()),
                dag.tpc_train_lengths(),
                dag.increments(),
                &win,
                Some(recs + 1),
            )
            .is_err()
        );
        assert!(
            audit_dispatch_plan(
                &steps,
                map,
                |d| dag.dispatch_nodes(d).map(|s| s.to_vec()),
                &[],
                dag.increments(),
                &win,
                Some(recs),
            )
            .is_err()
        );
        // Reverse nodes inside a work dispatch to trigger a topological violation.
        let first_work = map
            .iter()
            .position(|e| matches!(e, DispatchInfo::Work { .. }))
            .unwrap();
        assert!(
            audit_dispatch_plan(
                &steps,
                map,
                |d| {
                    let mut ids = dag.dispatch_nodes(d)?.to_vec();
                    if d == first_work && ids.len() >= 2 {
                        ids.reverse();
                    }
                    Some(ids)
                },
                dag.tpc_train_lengths(),
                dag.increments(),
                &win,
                Some(recs),
            )
            .is_err()
        );

        // 5. Run accounting rejects wrong SOBs, patched/skipped/passthrough counts,
        // compute increments, and CG deltas.
        let expect = RunExpect {
            increments: 12,
            counters: [4, 24],
            mme_counts: (28, 4, 9),
            reset: true,
            rx: 2,
        };
        let good = RunReport {
            sobs: [4, 24, 0, 0, 0, 0, 0, 0],
            compute_increments: 13,
            doorbell: Duration::ZERO,
            submit_to_drain: Duration::ZERO,
            mme_patched: 28,
            mme_skipped: 4,
            mme_passthrough: 9,
        };
        check_run_accounting(good, &expect, [13, 0, 2], "good").unwrap();
        let mut bad_sob = good;
        bad_sob.sobs[2] = 1;
        assert!(check_run_accounting(bad_sob, &expect, [13, 0, 2], "sob").is_err());
        let mut bad_skip = good;
        bad_skip.mme_skipped = 3;
        assert!(check_run_accounting(bad_skip, &expect, [13, 0, 2], "skip").is_err());
        assert!(check_run_accounting(good, &expect, [12, 0, 2], "cg").is_err());
        assert!(check_run_accounting(good, &expect, [13, 1, 2], "tx").is_err());
        assert!(check_run_accounting(good, &expect, [13, 0, 1], "rx").is_err());
    }
}
