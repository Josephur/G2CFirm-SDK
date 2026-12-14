// SPDX-License-Identifier: MIT OR Apache-2.0
//! Generic matched synthetic qualification fixture for `DagSession::prepare_pipelined`.
//!
//! Compares the best applicable stock baseline (`prepare_fast_sync` in unchanged
//! caller order, or `prepare_long_runs` where it yields a tighter stock schedule)
//! against the pipelined scheduler on identical 64×64 identity BF16 MME copies
//! and 16-active-box `BF16_ADD` (`first_tpc = 0` only, no rotation) launches with
//! exact BF16 arithmetic, full intermediate and 4 KiB guard checks, credit/SOB/MME
//! counter accounting, rank-zero markers, per-worker attributed queue checks, and
//! compute CCB rollover verification.
use super::comparison::Comparison;
use super::*;
use crate::packets::{
    Group,
    dag::{DispatchInfo, Operation},
};
use crate::runtime::dag::attribution::{AttributedQueues, Boundary};
use crate::trace::Engine;
use g2cf_mme_desc::{Gemm, Input};

const MAX_BATCH: usize = 20;
const MAX_LONG_BATCH: usize = 64;
const SMOKE_MAX_PER_ENGINE: usize = 8;
const POISON: u8 = 0xa5;
const IDENTITY_BYTES: u64 = 64 * 64 * 2;
const MAX_ROWS: usize = 64;
const LONG_MAX_ROWS: usize = 144;

/// Convert an integer in `0..=256` to exact BF16 bits, failing closed if the
/// value cannot be represented without rounding.
fn checked_exact_bf16(v: usize) -> Result<u16> {
    let raw = (v as f32).to_bits();
    if v > 256 || raw & 0xffff != 0 {
        return Err(format!("unrepresentable BF16 integer reference {v}").into());
    }
    Ok((raw >> 16) as u16)
}

fn exact_bf16_bytes(v: usize) -> Result<[u8; 2]> {
    Ok(checked_exact_bf16(v)?.to_le_bytes())
}

fn build_identity_matrix() -> Result<Vec<u8>> {
    let mut buf = vec![0u8; IDENTITY_BYTES as usize];
    let one = exact_bf16_bytes(1)?;
    for k in 0..64 {
        let off = 2 * (k * 64 + k);
        buf[off..off + 2].copy_from_slice(&one);
    }
    Ok(buf)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Pipeline,
    LongPipeline,
}

impl Mode {
    fn batch_limit(self) -> usize {
        match self {
            Self::Pipeline => MAX_BATCH,
            Self::LongPipeline => MAX_LONG_BATCH,
        }
    }

    fn max_rows(self) -> usize {
        match self {
            Self::Pipeline => MAX_ROWS,
            Self::LongPipeline => LONG_MAX_ROWS,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Pipeline => "pipelined",
            Self::LongPipeline => "long-pipeline",
        }
    }

    fn tag(self) -> &'static str {
        match self {
            Self::Pipeline => "PIPELINE",
            Self::LongPipeline => "LONG_PIPELINE",
        }
    }

    fn control(self, case: Case) -> Control {
        match self {
            Self::Pipeline => case.control(),
            Self::LongPipeline => Control::PipelinedShort,
        }
    }

    fn prepare_candidate(
        self,
        s: &mut DagSession,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        match self {
            Self::Pipeline => s.prepare_pipelined(bind),
            Self::LongPipeline => s.prepare_long_pipeline(bind),
        }
    }

    fn cases(self, smoke: bool) -> Vec<Case> {
        match (self, smoke) {
            (Self::Pipeline, true) => smoke_cases(),
            (Self::Pipeline, false) => full_cases(),
            (Self::LongPipeline, true) => long_smoke_cases(),
            (Self::LongPipeline, false) => long_full_cases(),
        }
    }

    fn timed_in_full(self, case: Case) -> bool {
        match self {
            Self::Pipeline => case.timed_in_full(),
            Self::LongPipeline => case.timed_in_long_full(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Control {
    FastSync,
    LongRuns,
    PipelinedShort,
}

impl Control {
    fn label(self) -> &'static str {
        match self {
            Self::FastSync => "fast-sync",
            Self::LongRuns => "long-runs",
            Self::PipelinedShort => "pipelined-short",
        }
    }

    fn prepare(
        self,
        s: &mut DagSession,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        match self {
            Self::FastSync => s.prepare_fast_sync(bind),
            Self::LongRuns => s.prepare_long_runs(bind),
            Self::PipelinedShort => s.prepare_pipelined_short(bind),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StepOp {
    /// Ordinary single-tile 64×64×64 BF16 identity GEMM copying `src -> dst`.
    MmeCopy { src: usize, dst: usize },
    /// 16-active-box `BF16_ADD` (`first_tpc = 0` only, no rotation) adding `bias`.
    TpcAdd { src: usize, dst: usize, bias: usize },
}

impl StepOp {
    fn is_tpc(self) -> bool {
        matches!(self, Self::TpcAdd { .. })
    }

    fn dst(self) -> usize {
        match self {
            Self::MmeCopy { dst, .. } | Self::TpcAdd { dst, .. } => dst,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Step {
    op: StepOp,
    after: Vec<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Case {
    /// Pure TPC dependent chain of `n` launches.
    PureTpc(usize),
    /// Pure same-engine MME dependent identity chain of `n` launches.
    MmeChain(usize),
    /// Alternating `M -> T -> M -> T ...` chain with `pairs` MME+TPC pairs.
    MmeToTpcAlt(usize),
    /// Alternating `T -> M -> T -> M ...` chain with `pairs` TPC+MME pairs.
    TpcToMmeAlt(usize),
    /// `M -> T -> M` chains with a parallel MME fork off the leading MME per stage.
    MmeTpcMmeForks(usize),
    /// Multireader joins `M T [M M] T` repeated for `stages` stages.
    MultiReaderJoin(usize),
    /// Mixed self, transitive-self, non-adjacent cross, and multi-way joins per block.
    VariedWaits(usize),
    /// Pure TPC diamond fan-out / join blocks testing virtual self/transitive waits.
    TpcDiamond(usize),
}

impl Case {
    fn control(self) -> Control {
        match self {
            Self::PureTpc(_) | Self::MmeChain(_) | Self::TpcDiamond(_) => Control::FastSync,
            Self::MmeToTpcAlt(_)
            | Self::TpcToMmeAlt(_)
            | Self::MmeTpcMmeForks(_)
            | Self::MultiReaderJoin(_)
            | Self::VariedWaits(_) => Control::LongRuns,
        }
    }

    fn timed_in_full(self) -> bool {
        matches!(
            self,
            Self::PureTpc(20)
                | Self::MmeChain(20)
                | Self::MmeToTpcAlt(20 | 21)
                | Self::TpcToMmeAlt(20 | 21)
                | Self::MmeTpcMmeForks(6)
                | Self::MultiReaderJoin(6 | 7)
                | Self::VariedWaits(5)
        )
    }

    fn timed_in_long_full(self) -> bool {
        matches!(
            self,
            Self::PureTpc(64)
                | Self::MmeChain(64)
                | Self::MmeToTpcAlt(32 | 42 | 64 | 65)
                | Self::TpcToMmeAlt(32 | 64 | 65)
                | Self::MmeTpcMmeForks(21)
                | Self::MultiReaderJoin(21 | 22)
                | Self::VariedWaits(16)
        )
    }

    fn steps(self) -> Vec<Step> {
        struct Builder {
            steps: Vec<Step>,
            next_row: usize,
        }
        impl Builder {
            fn mme(&mut self, src: usize, after: Vec<usize>) -> (usize, usize) {
                let dst = self.next_row;
                self.next_row += 1;
                let id = self.steps.len();
                self.steps.push(Step {
                    op: StepOp::MmeCopy { src, dst },
                    after,
                });
                (id, dst)
            }
            fn tpc(&mut self, src: usize, bias: usize, after: Vec<usize>) -> (usize, usize) {
                let dst = self.next_row;
                self.next_row += 1;
                let id = self.steps.len();
                self.steps.push(Step {
                    op: StepOp::TpcAdd { src, dst, bias },
                    after,
                });
                (id, dst)
            }
        }
        let mut g = Builder {
            steps: Vec::new(),
            next_row: 1,
        };
        match self {
            Self::PureTpc(n) => {
                let mut row = 0;
                for i in 0..n {
                    (_, row) = g.tpc(row, 1 + i % 2, i.checked_sub(1).into_iter().collect());
                }
            }
            Self::MmeChain(n) => {
                let mut row = 0;
                for i in 0..n {
                    (_, row) = g.mme(row, i.checked_sub(1).into_iter().collect());
                }
            }
            Self::MmeToTpcAlt(pairs) => {
                let mut row = 0;
                let mut prev = Vec::new();
                for p in 0..pairs {
                    let (m, mr) = g.mme(row, prev);
                    let (t, tr) = g.tpc(mr, 1 + p % 2, vec![m]);
                    row = tr;
                    prev = vec![t];
                }
            }
            Self::TpcToMmeAlt(pairs) => {
                let mut row = 0;
                let mut prev = Vec::new();
                for p in 0..pairs {
                    let (t, tr) = g.tpc(row, 1 + p % 2, prev);
                    let (m, mr) = g.mme(tr, vec![t]);
                    row = mr;
                    prev = vec![m];
                }
            }
            Self::MmeTpcMmeForks(stages) => {
                let mut row = 0;
                let mut prev = Vec::new();
                for s in 0..stages {
                    let (m0, r0) = g.mme(row, prev);
                    let (t0, r1) = g.tpc(r0, 1 + s % 2, vec![m0]);
                    let (m1, r2) = g.mme(r1, vec![t0]);
                    // Parallel MME fork from m0 independent of t0 and m1.
                    let (m2, _) = g.mme(r0, vec![m0]);
                    row = r2;
                    prev = vec![m1, m2];
                }
            }
            Self::MultiReaderJoin(stages) => {
                let mut row = 0;
                let mut prev = Vec::new();
                for s in 0..stages {
                    // M -> T -> [M, M] -> T
                    let (m0, r0) = g.mme(row, prev);
                    let (t0, r1) = g.tpc(r0, 1, vec![m0]);
                    let (m1, r2) = g.mme(r1, vec![t0]);
                    let (m2, _) = g.mme(r1, vec![t0]);
                    let (t1, r4) = g.tpc(r2, 1 + s % 2, vec![m1, m2]);
                    row = r4;
                    prev = vec![t1];
                }
            }
            Self::VariedWaits(blocks) => {
                let mut row = 0;
                let mut prev = Vec::new();
                for _ in 0..blocks {
                    let (t0, r0) = g.tpc(row, 1, prev);
                    // Direct TPC self wait.
                    let (t1, r1) = g.tpc(r0, 2, vec![t0]);
                    // Cross wait on earlier TPC t0 while t1 runs in parallel.
                    let (m0, r2) = g.mme(r0, vec![t0]);
                    // Explicit transitive self wait (t0) plus cross wait (m0).
                    let (t2, r3) = g.tpc(r2, 1, vec![t0, m0]);
                    // MME self wait (m0) plus non-adjacent cross wait (t1).
                    let (m1, r4) = g.mme(r1, vec![m0, t1]);
                    // Multi-self TPC join (t1, t2) independent of m1 so the
                    // next block's [m1, t3] boundary has a mandatory M->T handoff.
                    let (t3, _) = g.tpc(r3, 2, vec![t1, t2]);
                    row = r4;
                    prev = vec![m1, t3];
                }
            }
            Self::TpcDiamond(blocks) => {
                let mut row = 0;
                let mut prev = Vec::new();
                for b in 0..blocks {
                    let (t0, r0) = g.tpc(row, 1, prev);
                    let (t1, r1) = g.tpc(r0, 1, vec![t0]);
                    // Parallel sibling depending on t0 (not t1).
                    let (t2, r2) = g.tpc(r0, 2, vec![t0]);
                    let (t3, r3) = g.tpc(if b % 2 == 0 { r1 } else { r2 }, 1, vec![t1, t2]);
                    row = r3;
                    prev = vec![t3];
                }
            }
        }
        g.steps
    }
}

/// Ordered smoke suite: starts with single-group sizes `<= 2` per engine and
/// escalates up to `8` per engine without ever wrapping the 8-slot context ring.
fn smoke_cases() -> Vec<Case> {
    vec![
        // Phase 1: <= 2 jobs per engine, single batch, zero wrapping.
        Case::PureTpc(1),
        Case::PureTpc(2),
        Case::MmeChain(1),
        Case::MmeChain(2),
        Case::MmeToTpcAlt(1),
        Case::MmeToTpcAlt(2),
        Case::TpcToMmeAlt(1),
        Case::TpcToMmeAlt(2),
        // Phase 2: up to 8 jobs per engine, single batch, zero wrapping.
        Case::PureTpc(4),
        Case::PureTpc(8),
        Case::MmeChain(4),
        Case::MmeChain(8),
        Case::MmeToTpcAlt(4),
        Case::MmeToTpcAlt(8),
        Case::TpcToMmeAlt(4),
        Case::TpcToMmeAlt(8),
        Case::MmeTpcMmeForks(1),
        Case::MmeTpcMmeForks(2),
        Case::MultiReaderJoin(1),
        Case::MultiReaderJoin(2),
        Case::VariedWaits(1),
        Case::VariedWaits(2),
        Case::TpcDiamond(1),
        Case::TpcDiamond(2),
    ]
}

/// Focused full qualification suite covering lengths `1..=8, 9, 16, 17, 20` and
/// `> 20` crossings across all required topologies without long tuning rungs.
fn full_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    // Start with the <=2 single-group rung before escalating through wraps and crossings.
    for n in [1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 20, 21, 25] {
        cases.push(Case::PureTpc(n));
    }
    for n in [1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 20, 21, 25] {
        cases.push(Case::MmeChain(n));
    }
    for pairs in [1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 20, 21, 24] {
        cases.push(Case::MmeToTpcAlt(pairs));
    }
    for pairs in [1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 20, 21, 24] {
        cases.push(Case::TpcToMmeAlt(pairs));
    }
    for stages in [1, 2, 3, 6, 7, 8] {
        cases.push(Case::MmeTpcMmeForks(stages));
    }
    for stages in [1, 2, 3, 6, 7, 8] {
        cases.push(Case::MultiReaderJoin(stages));
    }
    for blocks in [1, 2, 3, 5, 6] {
        cases.push(Case::VariedWaits(blocks));
    }
    for blocks in [1, 2, 3, 5, 6] {
        cases.push(Case::TpcDiamond(blocks));
    }
    cases
}

/// Escalating smoke suite for `prepare_long_pipeline` vs `prepare_pipelined_short`:
/// parity at `<= 20`, multi-chunk dynamic (`20/21`, `40/41/42`), static & TPC
/// virtual-SOB threshold discontinuity (`31/32/33`), full 64-WD lists (`63/64`),
/// and cuts beyond `64` (`65`, `22` stages, `17` blocks) across all topologies.
fn long_smoke_cases() -> Vec<Case> {
    vec![
        // Parity rung (`<= 20` per engine): identical schedules on both arms.
        Case::PureTpc(8),
        Case::MmeChain(8),
        Case::MmeToTpcAlt(8),
        Case::MmeToTpcAlt(20),
        Case::TpcToMmeAlt(20),
        // 20/21 dynamic multi-chunk crossing.
        Case::PureTpc(21),
        Case::MmeChain(21),
        Case::MmeToTpcAlt(21),
        Case::TpcToMmeAlt(21),
        // 31/32/33 static multi-chunk & TPC shared-SOB wrap (threshold 32 -> 64).
        Case::PureTpc(31),
        Case::PureTpc(32),
        Case::PureTpc(33),
        Case::MmeToTpcAlt(31),
        Case::MmeToTpcAlt(32),
        Case::MmeToTpcAlt(33),
        Case::TpcToMmeAlt(32),
        Case::TpcToMmeAlt(33),
        // 40/41/42 dynamic 3-chunk & boundary NOP before SCHED_DMA.
        Case::MmeToTpcAlt(41),
        Case::MmeToTpcAlt(42),
        Case::TpcToMmeAlt(42),
        // 63/64 full multi-chunk lists.
        Case::PureTpc(64),
        Case::MmeChain(64),
        Case::MmeToTpcAlt(63),
        Case::MmeToTpcAlt(64),
        Case::TpcToMmeAlt(64),
        // Cuts beyond 64 (external TPC signal, MME->TPC relay, dual crossing).
        Case::PureTpc(65),
        Case::MmeChain(65),
        Case::MmeToTpcAlt(65),
        Case::TpcToMmeAlt(65),
        Case::MmeTpcMmeForks(22),
        Case::MultiReaderJoin(22),
        Case::VariedWaits(17),
        Case::TpcDiamond(17),
    ]
}

/// Complete long-pipeline qualification suite covering `20/21`, `31/32/33`,
/// `40/41/42`, `61/62/63/64` and cuts beyond across all topologies.
fn long_full_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    const RUNGS: [usize; 13] = [20, 21, 31, 32, 33, 40, 41, 42, 61, 62, 63, 64, 65];
    for n in RUNGS {
        cases.push(Case::PureTpc(n));
    }
    for n in RUNGS {
        cases.push(Case::MmeChain(n));
    }
    for pairs in RUNGS {
        cases.push(Case::MmeToTpcAlt(pairs));
    }
    for pairs in RUNGS {
        cases.push(Case::TpcToMmeAlt(pairs));
    }
    for stages in [7, 11, 14, 21, 22] {
        cases.push(Case::MmeTpcMmeForks(stages));
    }
    for stages in [7, 11, 14, 21, 22] {
        cases.push(Case::MultiReaderJoin(stages));
    }
    for blocks in [6, 8, 9, 11, 16, 17] {
        cases.push(Case::VariedWaits(blocks));
    }
    for blocks in [6, 8, 9, 16, 17] {
        cases.push(Case::TpcDiamond(blocks));
    }
    cases
}

fn reference_trial(steps: &[Step], total_rows: usize, seed: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    let used_rows = steps.iter().map(|s| s.op.dst()).max().unwrap_or(0) + 1;
    if used_rows > total_rows {
        return Err("pipeline reference exceeds allocated guarded rows".into());
    }
    let mut logical = vec![None::<Vec<usize>>; used_rows];
    let row0: Vec<usize> = (0..WORDS)
        .map(|j| 1 + (seed * 7 + j * 13 + (j / 64) * 5) % 64)
        .collect();
    logical[0] = Some(row0);
    for (idx, step) in steps.iter().enumerate() {
        let out = match step.op {
            StepOp::MmeCopy { src, .. } => logical[src]
                .as_ref()
                .ok_or_else(|| format!("step {idx} reads uninitialized row {src}"))?
                .clone(),
            StepOp::TpcAdd { src, bias, .. } => {
                let input = logical[src]
                    .as_ref()
                    .ok_or_else(|| format!("step {idx} reads uninitialized row {src}"))?;
                let mut res = Vec::with_capacity(WORDS);
                for &v in input {
                    let sum = v + bias;
                    checked_exact_bf16(sum)?;
                    res.push(sum);
                }
                res
            }
        };
        let dst = step.op.dst();
        if logical[dst].is_some() {
            return Err(format!("step {idx} overwrites row {dst}").into());
        }
        logical[dst] = Some(out);
    }
    let mut expected = vec![POISON; total_rows * PITCH];
    for (r, row) in logical.iter().enumerate() {
        if let Some(vals) = row {
            let base = r * PITCH + GUARD;
            for (j, &v) in vals.iter().enumerate() {
                let bytes = exact_bf16_bytes(v)?;
                expected[base + 2 * j..base + 2 * j + 2].copy_from_slice(&bytes);
            }
        }
    }
    let mut input = expected.clone();
    input[PITCH..].fill(POISON);
    Ok((input, expected))
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ExpectedBatch {
    nodes: Vec<usize>,
    mme: usize,
    tpc: usize,
}

impl ExpectedBatch {
    fn ranks(&self) -> [u32; 2] {
        [
            if self.mme > 0 { 2 } else { 0 },
            if self.tpc > 0 { 24 } else { 0 },
        ]
    }

    fn workers(&self) -> usize {
        let [m, t] = self.ranks();
        (m + t) as usize
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ExpectedCandidate {
    batches: Vec<ExpectedBatch>,
    /// For each batch `b`, whether an external TPC signal is required after `b`.
    tpc_signal_after: Vec<bool>,
    /// For each batch `b`, whether an external MME->TPC relay is required before `b`.
    tpc_relay_before: Vec<bool>,
    tpc_trains: Vec<u8>,
    mme_wds: u32,
}

impl ExpectedCandidate {
    #[cfg(test)]
    fn from_steps(steps: &[Step]) -> Self {
        Self::from_steps_limit(steps, MAX_BATCH)
    }

    fn from_steps_limit(steps: &[Step], limit: usize) -> Self {
        let mut batches: Vec<ExpectedBatch> = Vec::new();
        let mut node_batch = vec![0usize; steps.len()];
        let mut mme_wds = 0u32;
        for (id, step) in steps.iter().enumerate() {
            let is_tpc = step.op.is_tpc();
            if !is_tpc {
                mme_wds += 1;
            }
            let need_new = match batches.last() {
                None => true,
                Some(b) => (is_tpc && b.tpc == limit) || (!is_tpc && b.mme == limit),
            };
            if need_new {
                batches.push(ExpectedBatch {
                    nodes: Vec::new(),
                    mme: 0,
                    tpc: 0,
                });
            }
            let b_idx = batches.len() - 1;
            let b = &mut batches[b_idx];
            b.nodes.push(id);
            if is_tpc {
                b.tpc += 1;
            } else {
                b.mme += 1;
            }
            node_batch[id] = b_idx;
        }
        let n_batches = batches.len();
        // A batch `b` needs an external TPC signal iff it produces the latest
        // TPC dependency of some MME node in a strictly later batch `b2 > b`.
        let mut tpc_signal_after = vec![false; n_batches];
        for (id, step) in steps.iter().enumerate() {
            if step.op.is_tpc() {
                continue;
            }
            let consumer_batch = node_batch[id];
            if let Some(latest_tpc) = step
                .after
                .iter()
                .copied()
                .filter(|&dep| steps[dep].op.is_tpc())
                .max()
            {
                let producer_batch = node_batch[latest_tpc];
                if producer_batch < consumer_batch {
                    tpc_signal_after[producer_batch] = true;
                }
            }
        }
        // A batch `b` needs a standalone MME->TPC relay before it iff a TPC in
        // `b` depends on an MME in an earlier batch `b0 < b` that has not yet
        // been released to all TPC ranks by a prior relay.
        let mut tpc_relay_before = vec![false; n_batches];
        let mut released_mme_batch: Option<usize> = None;
        for (b_idx, batch) in batches.iter().enumerate() {
            let newest_ext_mme = batch
                .nodes
                .iter()
                .filter(|&&id| steps[id].op.is_tpc())
                .flat_map(|&id| steps[id].after.iter().copied())
                .filter(|&dep| !steps[dep].op.is_tpc() && node_batch[dep] < b_idx)
                .map(|dep| node_batch[dep])
                .max();
            if let Some(mme_b) = newest_ext_mme {
                if released_mme_batch.is_none_or(|rel| mme_b > rel) {
                    tpc_relay_before[b_idx] = true;
                    released_mme_batch = (0..b_idx).rev().find(|&k| batches[k].mme > 0);
                }
            }
        }
        let tpc_trains = batches
            .iter()
            .filter(|b| b.tpc >= 2)
            .map(|b| b.tpc as u8)
            .collect();
        Self {
            batches,
            tpc_signal_after,
            tpc_relay_before,
            tpc_trains,
            mme_wds,
        }
    }

    fn tpc_signal_count(&self) -> usize {
        self.tpc_signal_after.iter().filter(|&&v| v).count()
    }

    fn tpc_relay_count(&self) -> usize {
        self.tpc_relay_before.iter().filter(|&&v| v).count()
    }

    fn counters(&self) -> [u32; 2] {
        [0, 24 * self.tpc_signal_count() as u32]
    }

    fn total_workers(&self) -> usize {
        self.batches.iter().map(ExpectedBatch::workers).sum()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DispatchRanks {
    pub(super) dispatch: usize,
    pub(super) ranks: [u32; 2],
}

/// Pure metadata view of a prepared DAG for offline & live verification.
struct PlanMeta<'a> {
    has_schedule_report: bool,
    dispatch_map: Option<&'a [DispatchInfo]>,
    dispatch_nodes: Vec<Option<&'a [usize]>>,
    window_increments: Vec<u32>,
    increments: u32,
    counters: [u32; 2],
    tpc_train_lengths: &'a [u8],
}

impl<'a> PlanMeta<'a> {
    fn from_prepared(p: &'a PreparedDag) -> Self {
        let map = p.dispatch_map();
        let len = map.map_or(0, |m| m.len());
        let dispatch_nodes = (0..=len).map(|d| p.dispatch_nodes(d)).collect();
        Self {
            has_schedule_report: p.schedule_report().is_some(),
            dispatch_map: map,
            dispatch_nodes,
            window_increments: p.window_increments(),
            increments: p.increments(),
            counters: p.counters(),
            tpc_train_lengths: p.tpc_train_lengths(),
        }
    }

    fn nodes_for(&self, dispatch: usize) -> Option<&'a [usize]> {
        self.dispatch_nodes.get(dispatch).copied().flatten()
    }
}

/// Derive per-work-dispatch expected worker ranks `[mme_ranks, tpc_ranks]` from
/// `dispatch_map()` and `dispatch_nodes()`, verifying complete node coverage.
fn audit_plan_dispatch_map(
    meta: &PlanMeta<'_>,
    steps: &[Step],
    require_caller_order: bool,
) -> Result<(Vec<DispatchRanks>, usize)> {
    let map = meta.dispatch_map.ok_or("missing dispatch_map")?;
    if map.len() != meta.increments as usize {
        return Err(format!(
            "dispatch_map length {} != increments {}",
            map.len(),
            meta.increments
        )
        .into());
    }
    if meta.window_increments.is_empty()
        || meta
            .window_increments
            .iter()
            .any(|&w| !(1..128).contains(&w))
        || meta.window_increments.iter().sum::<u32>() != meta.increments
    {
        return Err(format!("invalid window_increments {:?}", meta.window_increments).into());
    }
    if meta.nodes_for(map.len()).is_some() {
        return Err("out-of-range dispatch_nodes returned Some".into());
    }
    let mut seen = vec![false; steps.len()];
    let mut order = Vec::with_capacity(steps.len());
    let mut work_ranks = Vec::new();
    let mut total_workers = 0usize;
    for (d, &info) in map.iter().enumerate() {
        match info {
            DispatchInfo::Signal(Group::Edma) => {
                return Err("unexpected eDMA signal in two-group pipeline".into());
            }
            DispatchInfo::Work { tile, .. } => {
                if tile != 0 {
                    return Err(format!("unexpected non-zero tile {tile} at dispatch {d}").into());
                }
                let nodes = meta
                    .nodes_for(d)
                    .ok_or_else(|| format!("missing dispatch_nodes for work dispatch {d}"))?;
                if nodes.is_empty() {
                    return Err(format!("empty work dispatch {d}").into());
                }
                let mut has_mme = false;
                let mut has_tpc = false;
                for &id in nodes {
                    if id >= steps.len() || seen[id] {
                        return Err(
                            format!("invalid or duplicate node {id} at dispatch {d}").into()
                        );
                    }
                    seen[id] = true;
                    order.push(id);
                    if steps[id].op.is_tpc() {
                        has_tpc = true;
                    } else {
                        has_mme = true;
                    }
                }
                let ranks = [if has_mme { 2 } else { 0 }, if has_tpc { 24 } else { 0 }];
                total_workers += (ranks[0] + ranks[1]) as usize;
                work_ranks.push(DispatchRanks { dispatch: d, ranks });
            }
            DispatchInfo::Signal(_) | DispatchInfo::TpcRelay | DispatchInfo::SignalAndRelay => {
                if meta.nodes_for(d).is_some() {
                    return Err(format!("static dispatch {d} unexpectedly has nodes").into());
                }
            }
        }
    }
    if order.len() != steps.len() {
        return Err(format!(
            "dispatch_nodes covered {} of {} nodes",
            order.len(),
            steps.len()
        )
        .into());
    }
    if require_caller_order && !order.iter().copied().eq(0..steps.len()) {
        return Err("fixed-order schedule reordered nodes".into());
    }
    Ok((work_ranks, total_workers))
}

/// Strictly validate candidate (`prepare_pipelined`) plan metadata against
/// [`ExpectedCandidate`].
fn check_candidate_metadata(
    meta: &PlanMeta<'_>,
    steps: &[Step],
    expected: &ExpectedCandidate,
    control_increments: Option<u32>,
) -> Result<Vec<DispatchRanks>> {
    if meta.has_schedule_report {
        return Err("pipelined candidate unexpectedly exposed schedule_report".into());
    }
    let (work_ranks, total_workers) = audit_plan_dispatch_map(meta, steps, true)?;
    if total_workers != expected.total_workers() {
        return Err(format!(
            "candidate workers {total_workers} != expected {}",
            expected.total_workers()
        )
        .into());
    }
    if meta.counters != expected.counters() {
        return Err(format!(
            "candidate counters {:?} != expected {:?}",
            meta.counters,
            expected.counters()
        )
        .into());
    }
    if meta.tpc_train_lengths != expected.tpc_trains.as_slice() {
        return Err(format!(
            "candidate tpc_train_lengths {:?} != expected {:?}",
            meta.tpc_train_lengths, expected.tpc_trains
        )
        .into());
    }
    if let Some(ctrl_inc) = control_increments {
        if meta.increments > ctrl_inc {
            return Err(format!(
                "candidate credits {} exceeded control credits {ctrl_inc}",
                meta.increments
            )
            .into());
        }
    }
    let map = meta.dispatch_map.ok_or("missing dispatch_map")?;
    let mut batch_idx = 0usize;
    let mut seen_signals = 0usize;
    let mut seen_relays = 0usize;
    let mut boundary_signal = false;
    let mut boundary_relay = false;
    for (d, &info) in map.iter().enumerate() {
        match info {
            DispatchInfo::Signal(Group::Edma) => {
                return Err("unexpected eDMA signal in two-group pipeline".into());
            }
            DispatchInfo::Work { group, tile } => {
                if tile != 0 || group != batch_idx || batch_idx >= expected.batches.len() {
                    return Err(format!(
                        "unexpected work group {group} tile {tile} at dispatch {d} (batch {batch_idx})"
                    )
                    .into());
                }
                if batch_idx > 0 {
                    let want_sig = expected.tpc_signal_after[batch_idx - 1];
                    let want_rel = expected.tpc_relay_before[batch_idx];
                    if boundary_signal != want_sig || boundary_relay != want_rel {
                        return Err(format!(
                            "batch boundary {}->{}: got signal={boundary_signal} relay={boundary_relay}, \
                             expected signal={want_sig} relay={want_rel}",
                            batch_idx - 1,
                            batch_idx
                        )
                        .into());
                    }
                    boundary_signal = false;
                    boundary_relay = false;
                } else if boundary_signal || boundary_relay {
                    return Err("unexpected static dispatch before first batch".into());
                }
                let nodes = meta.nodes_for(d).ok_or("missing batch dispatch_nodes")?;
                if nodes != expected.batches[batch_idx].nodes.as_slice() {
                    return Err(format!(
                        "batch {batch_idx} nodes {nodes:?} != expected {:?}",
                        expected.batches[batch_idx].nodes
                    )
                    .into());
                }
                batch_idx += 1;
            }
            DispatchInfo::Signal(Group::Mme) => {
                return Err(format!("unexpected MME SOB signal at dispatch {d}").into());
            }
            DispatchInfo::Signal(Group::Tpc) => {
                if boundary_signal {
                    return Err(format!("duplicate TPC signal before batch {batch_idx}").into());
                }
                boundary_signal = true;
                seen_signals += 1;
            }
            DispatchInfo::TpcRelay => {
                if boundary_relay {
                    return Err(format!("duplicate TPC relay before batch {batch_idx}").into());
                }
                boundary_relay = true;
                seen_relays += 1;
            }
            DispatchInfo::SignalAndRelay => {
                if boundary_signal || boundary_relay {
                    return Err(format!("duplicate signal/relay before batch {batch_idx}").into());
                }
                boundary_signal = true;
                boundary_relay = true;
                seen_signals += 1;
                seen_relays += 1;
            }
        }
    }
    if batch_idx != expected.batches.len() || boundary_signal || boundary_relay {
        return Err("incomplete batches or trailing static dispatch after last batch".into());
    }
    if seen_signals != expected.tpc_signal_count() || seen_relays != expected.tpc_relay_count() {
        return Err(format!(
            "static dispatch totals signals={seen_signals} relays={seen_relays}, \
             expected signals={} relays={}",
            expected.tpc_signal_count(),
            expected.tpc_relay_count()
        )
        .into());
    }
    Ok(work_ranks)
}

/// Verify per-dispatch worker markers (`2` pure MME, `24` pure TPC, `26` mixed)
/// and rank continuity against `expected_work_ranks`.
fn check_worker_markers(
    workers: &[WorkerInterval],
    expected_work_ranks: &[DispatchRanks],
) -> Result<()> {
    let mut cursor = 0usize;
    for &DispatchRanks {
        dispatch,
        ranks: want_ranks,
    } in expected_work_ranks
    {
        let mut seen = [0u32; 2];
        while let Some(w) = workers.get(cursor) {
            if w.dispatch != dispatch {
                break;
            }
            let eng = match w.interval.engine {
                Engine::Mme => 0,
                Engine::Tpc => 1,
                _ => return Err("unexpected worker engine".into()),
            };
            if w.rank != seen[eng] {
                return Err(format!(
                    "discontinuous worker rank {} at dispatch {dispatch} engine {eng}",
                    w.rank
                )
                .into());
            }
            seen[eng] += 1;
            cursor += 1;
        }
        if seen != want_ranks {
            return Err(format!(
                "dispatch {dispatch} worker ranks {seen:?} != expected {want_ranks:?}"
            )
            .into());
        }
    }
    if cursor != workers.len() {
        return Err(format!(
            "unmapped trailing worker markers ({} of {})",
            cursor,
            workers.len()
        )
        .into());
    }
    Ok(())
}

/// Check only work entries against attributed dispatches. Completion totals
/// also include static relays and signals, which have no worker interval.
pub(super) fn check_prepared_capture(
    cap: &AttributedQueues<'_>,
    plan: &PreparedDag,
    expected_work_ranks: &[DispatchRanks],
    mme_wds: u32,
) -> Result<()> {
    check_attributed_capture(
        cap,
        &PlanMeta::from_prepared(plan),
        expected_work_ranks,
        mme_wds,
    )
}

fn check_attributed_capture(
    cap: &AttributedQueues<'_>,
    meta: &PlanMeta<'_>,
    expected_work_ranks: &[DispatchRanks],
    mme_wds: u32,
) -> Result<()> {
    let q = &cap.capture.queues;
    check_worker_markers(&q.workers, expected_work_ranks)?;
    if cap.dispatches.len() != expected_work_ranks.len() {
        return Err("attributed dispatch count mismatch".into());
    }
    let mut exclusive_sum = 0u64;
    for (
        dt,
        &DispatchRanks {
            dispatch,
            ranks: want_ranks,
        },
    ) in cap.dispatches.iter().zip(expected_work_ranks)
    {
        let want_len = (want_ranks[0] + want_ranks[1]) as usize;
        if dt.location.program != 0
            || dt.location.dispatch != dispatch
            || dt.workers.len() != want_len
            || Some(dt.location.nodes) != meta.nodes_for(dispatch)
        {
            return Err(format!("attributed dispatch mismatch at {dispatch}").into());
        }
        exclusive_sum += dt.exclusive_ticks;
    }
    let mut gap_sum = 0u64;
    for g in &cap.gaps {
        if g.boundary == Boundary::BetweenPrograms {
            return Err("unexpected BetweenPrograms gap in single-program capture".into());
        }
        gap_sum += g.ticks.end - g.ticks.start;
    }
    if exclusive_sum + cap.shared_ticks + gap_sum != q.coverage.span_ticks
        || gap_sum != q.coverage.ticks[0]
    {
        return Err("attributed queue coverage partition mismatch".into());
    }
    let r = q.profile.runs[0].report;
    if r.compute_increments != meta.increments
        || r.sobs[..2] != meta.counters
        || r.sobs[2..] != [0; 6]
        || (r.mme_passthrough, r.mme_patched, r.mme_skipped) != (mme_wds, 0, 0)
    {
        return Err(format!("attributed queue report accounting {r:?}").into());
    }
    Ok(())
}

fn verify_rows_bytes(label: &str, got: &[u8], expected: &[u8]) -> Result<()> {
    if got.len() != expected.len() {
        return Err(format!(
            "{label} length {} != expected {}",
            got.len(),
            expected.len()
        )
        .into());
    }
    if let Some(i) = got.iter().zip(expected).position(|(a, b)| a != b) {
        return Err(format!(
            "{label} row={} offset={} got={} expected={}",
            i / PITCH,
            i % PITCH,
            got[i],
            expected[i]
        )
        .into());
    }
    Ok(())
}

struct PipelineFixture<'a> {
    kernel: &'a Authenticated<'a>,
    code: StagedKernel,
    identity: ResidentBuffer,
    rows: ResidentBuffer,
    total_rows: usize,
}

struct AttributedArm<'a> {
    case: Case,
    label: &'a str,
    plan: &'a PreparedDag,
    expected_work_ranks: &'a [DispatchRanks],
    mme_wds: u32,
}

impl PipelineFixture<'_> {
    fn row(&self, i: usize) -> Result<crate::arena::Span> {
        Ok(self
            .rows
            .subspan((i * PITCH + GUARD) as u64, (2 * WORDS) as u64)?)
    }

    fn bind_steps(&self, b: &DagBinder<'_>, steps: &[Step]) -> Result<Vec<Node>> {
        let mut nodes = Vec::with_capacity(steps.len());
        let mut seen_tpc = false;
        for step in steps {
            let op = match step.op {
                StepOp::MmeCopy { src, dst } => Operation::Gemm(Gemm::contiguous(
                    64,
                    64,
                    64,
                    Input::Bf16,
                    self.row(src)?.address(),
                    self.identity.address(),
                    self.row(dst)?.address(),
                )?),
                StepOp::TpcAdd { src, dst, bias } => {
                    let cache = if seen_tpc {
                        Cache::Resident
                    } else {
                        seen_tpc = true;
                        Cache::Prefetch
                    };
                    Operation::Tpc(b.tpc_launch(
                        self.code,
                        self.kernel,
                        &[
                            Tensor::dense(self.row(src)?, &[128, 32])?,
                            Tensor::dense(self.row(dst)?, &[128, 32])?,
                        ],
                        &[u32::from(checked_exact_bf16(bias)?)],
                        IndexSpace {
                            base: [0; 5],
                            grid: [1, 32, 1, 1, 1],
                            box_size: [1, 2, 1, 1, 1],
                            first_tpc: 0,
                        },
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

    fn audit_attributed(
        &self,
        s: &mut DagSession,
        mode: Mode,
        arm: &AttributedArm<'_>,
        input: &[u8],
        expected: &[u8],
    ) -> Result<()> {
        let p = arm.plan;
        let meta = PlanMeta::from_prepared(p);
        let free = s.free_command_pages();
        let mut trace = s.prepare_queue_trace(&[p])?;
        s.upload(self.rows, input)?;
        let before = s.completions();
        let cap = s.run_attributed_queues(&mut trace)?;
        let delta_cg = delta(s.completions(), before);
        if delta_cg != [u64::from(p.increments()), 0, 1] {
            return Err(format!("attributed queue completions {delta_cg:?}").into());
        }
        check_attributed_capture(&cap, &meta, arm.expected_work_ranks, arm.mme_wds)?;
        let got = s.download(self.rows)?;
        verify_rows_bytes(arm.label, &got, expected)?;
        let c = &cap.capture.queues.coverage;
        println!(
            "{}_ATTR {:?} arm={} dispatches={} workers={} ticks span={} MME={} TPC={} both={} shared={} gaps={}",
            mode.tag(),
            arm.case,
            arm.label,
            cap.dispatches.len(),
            cap.capture.queues.workers.len(),
            c.span_ticks,
            c.union_ticks(Engine::Mme),
            c.union_ticks(Engine::Tpc),
            c.ticks[Engine::Mme.mask() | Engine::Tpc.mask()],
            cap.shared_ticks,
            c.ticks[0],
        );
        s.release_queue_trace(trace)?;
        if s.free_command_pages() != free {
            return Err("attributed queue trace leaked command pages".into());
        }
        Ok(())
    }

    fn compare(
        &self,
        s: &mut DagSession,
        mode: Mode,
        case: Case,
        reverse: bool,
        smoke: bool,
    ) -> Result<()> {
        let steps = case.steps();
        let expected_cand = ExpectedCandidate::from_steps_limit(&steps, mode.batch_limit());
        if mode == Mode::Pipeline
            && smoke
            && (expected_cand.batches.len() != 1
                || expected_cand.batches[0].mme > SMOKE_MAX_PER_ENGINE
                || expected_cand.batches[0].tpc > SMOKE_MAX_PER_ENGINE)
        {
            return Err(
                format!("smoke case {case:?} exceeded single-batch 8-per-engine bound").into(),
            );
        }
        let control = mode.control(case);
        let bind = |b: &DagBinder<'_>| self.bind_steps(b, &steps);

        let mut plans = if reverse {
            [mode.prepare_candidate(s, bind)?, control.prepare(s, bind)?]
        } else {
            [control.prepare(s, bind)?, mode.prepare_candidate(s, bind)?]
        };
        if reverse {
            plans.reverse();
        }
        let [ctrl_plan, cand_plan] = &plans;
        let ctrl_meta = PlanMeta::from_prepared(ctrl_plan);
        let cand_meta = PlanMeta::from_prepared(cand_plan);
        let (ctrl_work_ranks, ctrl_workers) = if control == Control::PipelinedShort {
            let expected_ctrl = ExpectedCandidate::from_steps_limit(&steps, MAX_BATCH);
            let ranks = check_candidate_metadata(&ctrl_meta, &steps, &expected_ctrl, None)?;
            (ranks, expected_ctrl.total_workers())
        } else {
            audit_plan_dispatch_map(&ctrl_meta, &steps, control == Control::FastSync)?
        };
        let cand_work_ranks = check_candidate_metadata(
            &cand_meta,
            &steps,
            &expected_cand,
            Some(ctrl_plan.increments()),
        )?;
        let ctrl_mme_bytes = ctrl_plan.mme_static_program_bytes()?;
        let cand_mme_bytes = cand_plan.mme_static_program_bytes()?;
        if mode == Mode::LongPipeline
            && (cand_mme_bytes[0] > ctrl_mme_bytes[0] || cand_mme_bytes[1] > ctrl_mme_bytes[1])
        {
            return Err(format!(
                "long-pipeline static MME bytes {cand_mme_bytes:?} exceeded pipelined-short {ctrl_mme_bytes:?}"
            )
            .into());
        }

        println!(
            "{} {case:?} control={} batches={} mme={} tpc={} workers=[{ctrl_workers}, {}] \
             credits={:?} sob={:?} pages={:?} mme_bytes=[{ctrl_mme_bytes:?}, {cand_mme_bytes:?}] trains={:?}",
            mode.tag(),
            control.label(),
            expected_cand.batches.len(),
            expected_cand.mme_wds,
            steps.len() - expected_cand.mme_wds as usize,
            expected_cand.total_workers(),
            plans.each_ref().map(PreparedDag::increments),
            plans.each_ref().map(PreparedDag::counters),
            plans.each_ref().map(PreparedDag::command_pages),
            cand_plan.tpc_train_lengths(),
        );

        let timed = !smoke && mode.timed_in_full(case);
        Comparison {
            labels: [control.label(), mode.label()],
            rows: self.rows,
            pitch: PITCH,
            workers: [ctrl_workers, expected_cand.total_workers()],
            mme_wds: expected_cand.mme_wds,
            timed,
            reverse,
        }
        .run(s, &plans, |step| {
            reference_trial(&steps, self.total_rows, step).expect("exact BF16 pipeline reference")
        })?;

        let (attr_in, attr_exp) = reference_trial(&steps, self.total_rows, 991)?;
        let arm_order = [0usize, 1].map(|a| a ^ usize::from(reverse));
        for arm in arm_order {
            let (label, ranks) = if arm == 0 {
                (control.label(), ctrl_work_ranks.as_slice())
            } else {
                (mode.label(), cand_work_ranks.as_slice())
            };
            self.audit_attributed(
                s,
                mode,
                &AttributedArm {
                    case,
                    label,
                    plan: &plans[arm],
                    expected_work_ranks: ranks,
                    mme_wds: expected_cand.mme_wds,
                },
                &attr_in,
                &attr_exp,
            )?;
        }

        for p in plans {
            s.verify_program(&p)?;
            s.release(p)?;
        }
        Ok(())
    }
}

fn run_sweep(mode: Mode, path: &Path, reverse: bool, smoke: bool) -> Result<()> {
    let text = fs::read(path)?;
    let kernel = BF16_ADD.authenticate(Kernel::binary(&text)?)?;
    let config = DagConfig {
        shared_bytes: 16 << 20,
        ..DagConfig::default()
    };
    let mut s = DagSession::open(config)?;
    let code = s.stage_kernel(&kernel)?;
    let identity_bytes = build_identity_matrix()?;
    let identity = s.alloc_hbm(IDENTITY_BYTES)?;
    s.upload(identity, &identity_bytes)?;
    if s.download(identity)? != identity_bytes {
        return Err("pipeline identity matrix upload mismatch".into());
    }
    let total_rows = mode.max_rows();
    let rows = s.alloc_sram((total_rows * PITCH) as u64)?;
    let fixture = PipelineFixture {
        kernel: &kernel,
        code,
        identity,
        rows,
        total_rows,
    };
    let free = s.free_command_pages();
    let pi = s.compute_pi();
    let cases = mode.cases(smoke);
    for &case in &cases {
        fixture.compare(&mut s, mode, case, reverse, smoke)?;
    }
    let bytes = s.compute_pi().wrapping_sub(pi);
    if (!smoke && u64::from(bytes) <= CCB)
        || s.free_command_pages() != free
        || s.download(identity)? != identity_bytes
    {
        return Err("pipeline rollover, command-page reclamation or identity mismatch".into());
    }
    s.check_kernel_image(code, &kernel.image())?;
    println!(
        "PASS {} sweep smoke={smoke} reverse={reverse} cases={} PI+{bytes}, CG {:?}",
        mode.label(),
        cases.len(),
        s.completions()
    );
    s.close()
}

/// Matched hardware qualification driver for `DagSession::prepare_pipelined`.
pub fn pipeline_sweep(path: &Path, reverse: bool, smoke: bool) -> Result<()> {
    run_sweep(Mode::Pipeline, path, reverse, smoke)
}

/// Matched hardware qualification driver for `DagSession::prepare_long_pipeline`
/// against `DagSession::prepare_pipelined_short`.
pub fn long_pipeline_sweep(path: &Path, reverse: bool, smoke: bool) -> Result<()> {
    run_sweep(Mode::LongPipeline, path, reverse, smoke)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        arena::Arena,
        packets::{Ccb, Completion, SyncPool},
        trace::Interval,
    };
    use g2cf_proto::crypto::sha384;

    const BASE: u64 = 0x1001_6000_5000_0000;
    const SM: u64 = 0x1000_007f_fc50_0000;
    const CG: Completion = Completion {
        index: 1,
        tdr: true,
        force_order_inc: 1,
    };

    fn mock_add_kernel() -> Authenticated<'static> {
        static TEXT: [u8; 32] = [0; 32];
        let mut spec = BF16_ADD;
        spec.text_sha384 = sha384(&TEXT);
        spec.authenticate(Kernel::binary(&TEXT).unwrap()).unwrap()
    }

    fn bind_offline(
        steps: &[Step],
        kernel: &Authenticated<'_>,
        rows: Span,
        identity: Span,
        code: Span,
    ) -> Vec<Node> {
        let owned = [rows, identity, code];
        let mut nodes = Vec::with_capacity(steps.len());
        let mut seen_tpc = false;
        for step in steps {
            let row = |i: usize| {
                rows.subspan((i * PITCH + GUARD) as u64, (2 * WORDS) as u64)
                    .unwrap()
            };
            let op = match step.op {
                StepOp::MmeCopy { src, dst } => {
                    let g = Gemm::contiguous(
                        64,
                        64,
                        64,
                        Input::Bf16,
                        row(src).address(),
                        identity.address(),
                        row(dst).address(),
                    )
                    .unwrap();
                    assert_eq!(g.tile_count(), 1);
                    Operation::Gemm(g)
                }
                StepOp::TpcAdd { src, dst, bias } => {
                    let cache = if seen_tpc {
                        Cache::Resident
                    } else {
                        seen_tpc = true;
                        Cache::Prefetch
                    };
                    let space = IndexSpace {
                        base: [0; 5],
                        grid: [1, 32, 1, 1, 1],
                        box_size: [1, 2, 1, 1, 1],
                        first_tpc: 0,
                    };
                    // 16 active boxes (32 / 2), first_tpc=0 ONLY, no rotation.
                    assert_eq!(space.grid[1] / space.box_size[1], 16);
                    assert_eq!(space.first_tpc, 0);
                    let launch = kernel
                        .launch(
                            &owned,
                            code,
                            &[
                                Tensor::dense(row(src), &[128, 32]).unwrap(),
                                Tensor::dense(row(dst), &[128, 32]).unwrap(),
                            ],
                            &[u32::from(checked_exact_bf16(bias).unwrap())],
                            space,
                            cache,
                        )
                        .unwrap();
                    Operation::Tpc(launch)
                }
            };
            nodes.push(Node {
                op,
                after: step.after.clone(),
            });
        }
        nodes
    }

    fn meta_from_dag(dag: &Dag) -> PlanMeta<'_> {
        let map = dag.dispatch_map();
        let len = map.map_or(0, |m| m.len());
        let windows = if dag.windows.is_empty() {
            vec![dag.increments()]
        } else {
            let mut start = 0;
            dag.windows
                .iter()
                .map(|w| {
                    let n = w.end - start;
                    start = w.end;
                    n
                })
                .collect()
        };
        PlanMeta {
            has_schedule_report: dag.schedule_report().is_some(),
            dispatch_map: map,
            dispatch_nodes: (0..=len).map(|d| dag.dispatch_nodes(d)).collect(),
            window_increments: windows,
            increments: dag.increments(),
            counters: dag.counters(),
            tpc_train_lengths: dag.tpc_train_lengths(),
        }
    }

    /// Synthesize a mock candidate `PlanMeta` directly from `ExpectedCandidate`,
    /// optionally pairing dual-crossing boundaries into `SignalAndRelay`.
    fn mock_candidate_plan(
        expected: &ExpectedCandidate,
        pair_signal_and_relay: bool,
    ) -> (Vec<DispatchInfo>, Vec<Option<Vec<usize>>>, Vec<u8>) {
        let mut map = Vec::new();
        let mut nodes = Vec::new();
        for (b_idx, batch) in expected.batches.iter().enumerate() {
            if b_idx > 0 {
                let sig = expected.tpc_signal_after[b_idx - 1];
                let rel = expected.tpc_relay_before[b_idx];
                match (sig, rel, pair_signal_and_relay) {
                    (true, true, true) => {
                        map.push(DispatchInfo::SignalAndRelay);
                        nodes.push(None);
                    }
                    (true, true, false) => {
                        map.push(DispatchInfo::Signal(Group::Tpc));
                        nodes.push(None);
                        map.push(DispatchInfo::TpcRelay);
                        nodes.push(None);
                    }
                    (true, false, _) => {
                        map.push(DispatchInfo::Signal(Group::Tpc));
                        nodes.push(None);
                    }
                    (false, true, _) => {
                        map.push(DispatchInfo::TpcRelay);
                        nodes.push(None);
                    }
                    (false, false, _) => {}
                }
            }
            map.push(DispatchInfo::Work {
                group: b_idx,
                tile: 0,
            });
            nodes.push(Some(batch.nodes.clone()));
        }
        nodes.push(None); // out-of-range sentinel
        (map, nodes, expected.tpc_trains.clone())
    }

    fn as_plan_meta<'a>(
        map: &'a [DispatchInfo],
        nodes: &'a [Option<Vec<usize>>],
        trains: &'a [u8],
        counters: [u32; 2],
    ) -> PlanMeta<'a> {
        PlanMeta {
            has_schedule_report: false,
            dispatch_map: Some(map),
            dispatch_nodes: nodes.iter().map(|n| n.as_deref()).collect(),
            window_increments: vec![map.len() as u32],
            increments: map.len() as u32,
            counters,
            tpc_train_lengths: trains,
        }
    }

    fn mock_workers(work_ranks: &[DispatchRanks]) -> Vec<WorkerInterval> {
        let mut out = Vec::new();
        let mut tick = 100u64;
        for &DispatchRanks {
            dispatch,
            ranks: [mme, tpc],
        } in work_ranks
        {
            for rank in 0..mme {
                out.push(WorkerInterval {
                    program: 0,
                    dispatch,
                    rank,
                    interval: Interval {
                        engine: Engine::Mme,
                        start: tick,
                        end: tick + 10,
                    },
                });
            }
            for rank in 0..tpc {
                out.push(WorkerInterval {
                    program: 0,
                    dispatch,
                    rank,
                    interval: Interval {
                        engine: Engine::Tpc,
                        start: tick + 2,
                        end: tick + 12,
                    },
                });
            }
            tick += 20;
        }
        out
    }

    #[test]
    fn smoke_progression_stays_single_batch_without_wrapping() {
        let cases = smoke_cases();
        assert!(!cases.is_empty());
        // First phase starts strictly at <= 2 per engine.
        for &c in &cases[..8] {
            let steps = c.steps();
            let exp = ExpectedCandidate::from_steps(&steps);
            assert_eq!(exp.batches.len(), 1);
            assert!(exp.batches[0].mme <= 2 && exp.batches[0].tpc <= 2);
            assert_eq!(exp.counters(), [0, 0]);
            assert_eq!(exp.tpc_relay_count(), 0);
        }
        // Entire smoke suite stays <= 8 per engine (zero context-ring wrapping).
        for c in cases {
            let steps = c.steps();
            let exp = ExpectedCandidate::from_steps(&steps);
            assert_eq!(exp.batches.len(), 1, "smoke case {c:?} wrapped batch");
            assert!(
                exp.batches[0].mme <= SMOKE_MAX_PER_ENGINE
                    && exp.batches[0].tpc <= SMOKE_MAX_PER_ENGINE,
                "smoke case {c:?} exceeded 8 per engine"
            );
            assert_eq!(exp.counters(), [0, 0]);
            assert_eq!(exp.tpc_relay_count(), 0);
        }
    }

    #[test]
    fn offline_validate_all_cases_controls_references_and_expected_schedules() {
        let pool = SyncPool::new(SM, 512, 8, 640, 24).unwrap();
        let cmd = Arena::hbm(BASE, 16 << 20).unwrap().backing();
        let code = Arena::hbm(BASE + (16 << 20), KERNEL_BYTES)
            .unwrap()
            .backing();
        let identity = Arena::hbm(BASE + (20 << 20), IDENTITY_BYTES)
            .unwrap()
            .backing();
        let rows = Arena::hbm(BASE + (24 << 20), (MAX_ROWS * PITCH) as u64)
            .unwrap()
            .backing();
        let kernel = mock_add_kernel();
        let identity_bytes = build_identity_matrix().unwrap();
        assert_eq!(identity_bytes.len(), IDENTITY_BYTES as usize);
        let one = exact_bf16_bytes(1).unwrap();
        for r in 0..64 {
            for c in 0..64 {
                let off = 2 * (r * 64 + c);
                let want = if r == c { one } else { [0, 0] };
                assert_eq!(&identity_bytes[off..off + 2], &want);
            }
        }

        let mut all = smoke_cases();
        all.extend(full_cases());
        for case in all {
            let steps = case.steps();
            let nodes = bind_offline(&steps, &kernel, rows, identity, code);
            let bindings = if steps.iter().any(|s| s.op.is_tpc()) {
                vec![(code, &kernel)]
            } else {
                vec![]
            };
            let fast =
                Dag::new_fast_sync(&nodes, &[rows, identity], cmd, &bindings, &pool).unwrap();
            let long =
                Dag::new_long_runs(&nodes, &[rows, identity], cmd, &bindings, &pool).unwrap();
            let actual =
                Dag::new_pipelined(&nodes, &[rows, identity], cmd, &bindings, &pool).unwrap();
            // Both controls and the candidate fit in a single 128-credit stock CCB publication.
            for dag in [&fast, &long, &actual] {
                assert!(dag.increments() < 128, "case {case:?} exceeded window");
                dag.enqueue(Ccb::new(0, 256, 4).unwrap(), 1, CG, [4, 24], 128)
                    .unwrap();
            }
            let chosen = match case.control() {
                Control::FastSync => &fast,
                Control::LongRuns => &long,
                Control::PipelinedShort => unreachable!(),
            };
            let other = match case.control() {
                Control::FastSync => &long,
                Control::LongRuns => &fast,
                Control::PipelinedShort => unreachable!(),
            };
            assert!(
                chosen.increments() <= other.increments(),
                "case {case:?} control {:?} ({}) worse than other ({})",
                case.control(),
                chosen.increments(),
                other.increments()
            );
            let ctrl_meta = meta_from_dag(chosen);
            let (ctrl_ranks, ctrl_workers) =
                audit_plan_dispatch_map(&ctrl_meta, &steps, case.control() == Control::FastSync)
                    .unwrap();
            assert!(ctrl_workers > 0);
            check_worker_markers(&mock_workers(&ctrl_ranks), &ctrl_ranks).unwrap();

            // Validate expected candidate model & mock plans (both separate and paired).
            let exp = ExpectedCandidate::from_steps(&steps);
            let real = meta_from_dag(&actual);
            let checked = check_candidate_metadata(&real, &steps, &exp, Some(chosen.increments()))
                .unwrap_or_else(|e| panic!("{case:?}: {e}"));
            check_worker_markers(&mock_workers(&checked), &checked).unwrap();
            for pair_dual in [false, true] {
                let (map, dnodes, trains) = mock_candidate_plan(&exp, pair_dual);
                let meta = as_plan_meta(&map, &dnodes, &trains, exp.counters());
                let ranks =
                    check_candidate_metadata(&meta, &steps, &exp, Some(chosen.increments()))
                        .unwrap();
                check_worker_markers(&mock_workers(&ranks), &ranks).unwrap();
            }

            // Validate exact BF16 reference and 4 KiB guards.
            let (inp, ref_out) = reference_trial(&steps, MAX_ROWS, 3).unwrap();
            assert_eq!(inp.len(), MAX_ROWS * PITCH);
            assert_eq!(ref_out.len(), MAX_ROWS * PITCH);
            for r in 0..MAX_ROWS {
                let start = r * PITCH;
                assert!(inp[start..start + GUARD].iter().all(|&b| b == POISON));
                assert!(ref_out[start..start + GUARD].iter().all(|&b| b == POISON));
                assert!(
                    ref_out[start + PITCH - GUARD..start + PITCH]
                        .iter()
                        .all(|&b| b == POISON)
                );
            }
            assert!(inp[PITCH..].iter().all(|&b| b == POISON));
            for step in &steps {
                let r = step.op.dst();
                let s = r * PITCH + GUARD;
                assert_ne!(&inp[s..s + 2 * WORDS], &ref_out[s..s + 2 * WORDS]);
            }
        }
    }

    #[test]
    fn crossing_semantics_match_expected_signals_relays_and_workers() {
        // Pure TPC > 20: 2 pure-TPC batches (24 + 24 workers), zero signals, zero relays.
        let tpc21 = ExpectedCandidate::from_steps(&Case::PureTpc(21).steps());
        assert_eq!(tpc21.batches.len(), 2);
        assert_eq!(tpc21.batches[0].workers(), 24);
        assert_eq!(tpc21.batches[1].workers(), 24);
        assert_eq!(tpc21.tpc_trains, vec![20]);
        assert_eq!(tpc21.counters(), [0, 0]);
        assert_eq!(tpc21.tpc_relay_count(), 0);

        let tpc25 = ExpectedCandidate::from_steps(&Case::PureTpc(25).steps());
        assert_eq!(tpc25.tpc_trains, vec![20, 5]);
        assert_eq!(tpc25.counters(), [0, 0]);
        assert_eq!(tpc25.tpc_relay_count(), 0);

        // Pure MME chain > 20: 2 pure-MME batches (2 + 2 workers), zero signals, zero relays.
        let mme21 = ExpectedCandidate::from_steps(&Case::MmeChain(21).steps());
        assert_eq!(mme21.batches.len(), 2);
        assert_eq!(mme21.batches[0].workers(), 2);
        assert_eq!(mme21.batches[1].workers(), 2);
        assert!(mme21.tpc_trains.is_empty());
        assert_eq!(mme21.counters(), [0, 0]);
        assert_eq!(mme21.tpc_relay_count(), 0);

        // M->T alternating > 20: T->M crossing ONLY -> external TPC signal, zero relays.
        let mt21 = ExpectedCandidate::from_steps(&Case::MmeToTpcAlt(21).steps());
        assert_eq!(mt21.batches.len(), 2);
        assert_eq!(mt21.batches[0].workers(), 26);
        assert_eq!(mt21.batches[1].workers(), 26);
        assert_eq!(mt21.counters(), [0, 24]);
        assert_eq!(mt21.tpc_relay_count(), 0);

        // T->M alternating > 20: M->T crossing ONLY -> standalone relay, zero TPC signals.
        let tm21 = ExpectedCandidate::from_steps(&Case::TpcToMmeAlt(21).steps());
        assert_eq!(tm21.batches.len(), 2);
        assert_eq!(tm21.batches[0].workers(), 26);
        assert_eq!(tm21.batches[1].workers(), 26);
        assert_eq!(tm21.counters(), [0, 0]);
        assert_eq!(tm21.tpc_relay_count(), 1);

        // M T [M M] T at stages=7: crosses at M1->M2 -> BOTH T->M signal AND M->T relay.
        let mr7 = ExpectedCandidate::from_steps(&Case::MultiReaderJoin(7).steps());
        assert_eq!(mr7.batches.len(), 2);
        assert_eq!(mr7.batches[0].mme, 20);
        assert_eq!(mr7.batches[0].tpc, 13);
        assert_eq!(mr7.batches[1].mme, 1);
        assert_eq!(mr7.batches[1].tpc, 1);
        assert_eq!(mr7.counters(), [0, 24]);
        assert_eq!(mr7.tpc_relay_count(), 1);

        // VariedWaits(6): crosses 20 TPC with mandatory M->T handoff -> relay, zero signals.
        let vw6 = ExpectedCandidate::from_steps(&Case::VariedWaits(6).steps());
        assert_eq!(vw6.batches.len(), 2);
        assert_eq!(vw6.batches[0].tpc, 20);
        assert_eq!(vw6.counters(), [0, 0]);
        assert_eq!(vw6.tpc_relay_count(), 1);
    }

    #[test]
    fn negative_candidate_metadata_and_worker_audits_fail_closed() {
        // 1. Unrepresentable BF16 integer fails closed.
        assert!(checked_exact_bf16(256).is_ok());
        assert!(checked_exact_bf16(257).is_err());

        // 2. Real fast_sync plan is rejected as a pipelined candidate on multi-WD graphs.
        let pool = SyncPool::new(SM, 512, 8, 640, 24).unwrap();
        let cmd = Arena::hbm(BASE, 16 << 20).unwrap().backing();
        let code = Arena::hbm(BASE + (16 << 20), KERNEL_BYTES)
            .unwrap()
            .backing();
        let identity = Arena::hbm(BASE + (20 << 20), IDENTITY_BYTES)
            .unwrap()
            .backing();
        let rows = Arena::hbm(BASE + (24 << 20), (MAX_ROWS * PITCH) as u64)
            .unwrap()
            .backing();
        let kernel = mock_add_kernel();
        let steps_mt = Case::MmeToTpcAlt(4).steps();
        let nodes_mt = bind_offline(&steps_mt, &kernel, rows, identity, code);
        let fast = Dag::new_fast_sync(&nodes_mt, &[rows, identity], cmd, &[(code, &kernel)], &pool)
            .unwrap();
        let exp_mt = ExpectedCandidate::from_steps(&steps_mt);
        assert!(check_candidate_metadata(&meta_from_dag(&fast), &steps_mt, &exp_mt, None).is_err());

        // 3. Mock mutations on a dual-crossing graph (MultiReaderJoin(7)) all fail closed.
        let steps = Case::MultiReaderJoin(7).steps();
        let exp = ExpectedCandidate::from_steps(&steps);
        let (map, dnodes, trains) = mock_candidate_plan(&exp, false);

        // Unexpected schedule_report present.
        let mut bad = as_plan_meta(&map, &dnodes, &trains, exp.counters());
        bad.has_schedule_report = true;
        assert!(check_candidate_metadata(&bad, &steps, &exp, None).is_err());

        // Missing dispatch_map.
        let mut bad = as_plan_meta(&map, &dnodes, &trains, exp.counters());
        bad.dispatch_map = None;
        assert!(check_candidate_metadata(&bad, &steps, &exp, None).is_err());

        // Reordered nodes inside batch 0.
        let mut reordered = dnodes.clone();
        reordered[0].as_mut().unwrap().swap(0, 1);
        let bad = as_plan_meta(&map, &reordered, &trains, exp.counters());
        assert!(check_candidate_metadata(&bad, &steps, &exp, None).is_err());

        // Non-zero MME SOB counter or MME signal.
        let bad = as_plan_meta(&map, &dnodes, &trains, [2, 24]);
        assert!(check_candidate_metadata(&bad, &steps, &exp, None).is_err());
        let mut mme_sig = map.clone();
        mme_sig[1] = DispatchInfo::Signal(Group::Mme);
        let bad = as_plan_meta(&mme_sig, &dnodes, &trains, exp.counters());
        assert!(check_candidate_metadata(&bad, &steps, &exp, None).is_err());

        // Wrong tpc_train_lengths (e.g. pushing length 1 for batch 1).
        let bad = as_plan_meta(&map, &dnodes, &[13, 1], exp.counters());
        assert!(check_candidate_metadata(&bad, &steps, &exp, None).is_err());

        // Missing required relay on M->T crossing (TpcToMmeAlt(21)).
        let steps_tm21 = Case::TpcToMmeAlt(21).steps();
        let exp_tm21 = ExpectedCandidate::from_steps(&steps_tm21);
        let map_no_relay = vec![
            DispatchInfo::Work { group: 0, tile: 0 },
            DispatchInfo::Work { group: 1, tile: 0 },
        ];
        let nodes_no_relay = vec![
            Some(exp_tm21.batches[0].nodes.clone()),
            Some(exp_tm21.batches[1].nodes.clone()),
            None,
        ];
        let bad = as_plan_meta(&map_no_relay, &nodes_no_relay, &exp_tm21.tpc_trains, [0, 0]);
        assert!(check_candidate_metadata(&bad, &steps_tm21, &exp_tm21, None).is_err());

        // Spurious TPC signal on M->T-only crossing (TpcToMmeAlt(21)).
        let map_bad_sig = vec![
            DispatchInfo::Work { group: 0, tile: 0 },
            DispatchInfo::Signal(Group::Tpc),
            DispatchInfo::Work { group: 1, tile: 0 },
        ];
        let nodes_bad_sig = vec![
            Some(exp_tm21.batches[0].nodes.clone()),
            None,
            Some(exp_tm21.batches[1].nodes.clone()),
            None,
        ];
        let bad = as_plan_meta(&map_bad_sig, &nodes_bad_sig, &exp_tm21.tpc_trains, [0, 24]);
        assert!(check_candidate_metadata(&bad, &steps_tm21, &exp_tm21, None).is_err());

        // Static dispatch returning Some(nodes) fails closed.
        let mut static_nodes = dnodes.clone();
        static_nodes[1] = Some(vec![0]);
        let bad = as_plan_meta(&map, &static_nodes, &trains, exp.counters());
        assert!(check_candidate_metadata(&bad, &steps, &exp, None).is_err());

        // Non-zero tile fails closed.
        let mut bad_tile = map.clone();
        bad_tile[0] = DispatchInfo::Work { group: 0, tile: 1 };
        let bad = as_plan_meta(&bad_tile, &dnodes, &trains, exp.counters());
        assert!(check_candidate_metadata(&bad, &steps, &exp, None).is_err());

        // Window increments mismatch or >= 128 fails closed.
        let mut bad_win = as_plan_meta(&map, &dnodes, &trains, exp.counters());
        bad_win.window_increments = vec![128];
        assert!(check_candidate_metadata(&bad_win, &steps, &exp, None).is_err());

        // 4. Worker marker audits fail closed on wrong counts, missing ranks, or stray static markers.
        let valid_ranks = vec![
            DispatchRanks {
                dispatch: 0,
                ranks: [2, 24],
            },
            DispatchRanks {
                dispatch: 3,
                ranks: [2, 24],
            },
        ];
        let workers = mock_workers(&valid_ranks);
        check_worker_markers(&workers, &valid_ranks).unwrap();

        // Pure MME (2) and pure TPC (24) worker count checks fail closed on mismatch.
        let pure_mme_ranks = [DispatchRanks {
            dispatch: 0,
            ranks: [2, 0],
        }];
        let pure_mme_workers = mock_workers(&pure_mme_ranks);
        check_worker_markers(&pure_mme_workers, &pure_mme_ranks).unwrap();
        assert!(check_worker_markers(&pure_mme_workers[..1], &pure_mme_ranks).is_err());

        let pure_tpc_ranks = [DispatchRanks {
            dispatch: 0,
            ranks: [0, 24],
        }];
        let pure_tpc_workers = mock_workers(&pure_tpc_ranks);
        check_worker_markers(&pure_tpc_workers, &pure_tpc_ranks).unwrap();
        assert!(check_worker_markers(&pure_tpc_workers[..16], &pure_tpc_ranks).is_err());

        // Missing one TPC worker (25 instead of 26 on mixed barrier).
        let mut missing_tpc = workers.clone();
        missing_tpc.remove(25);
        assert!(check_worker_markers(&missing_tpc, &valid_ranks).is_err());

        // Discontinuous rank.
        let mut bad_rank = workers.clone();
        bad_rank[1].rank = 2;
        assert!(check_worker_markers(&bad_rank, &valid_ranks).is_err());

        // Unexpected marker on static dispatch 1.
        let mut stray = workers.clone();
        stray.push(WorkerInterval {
            program: 0,
            dispatch: 1,
            rank: 0,
            interval: Interval {
                engine: Engine::Mme,
                start: 999,
                end: 1009,
            },
        });
        assert!(check_worker_markers(&stray, &valid_ranks).is_err());

        // 5. Attributed capture audit (positive + negative: bad SOBs, bad passthrough, bad gap).
        use crate::runtime::dag::attribution::{DispatchTime, Location, QueueGap};
        use crate::trace;
        use std::time::{Duration, Instant};

        let meta_mr7 = as_plan_meta(&map, &dnodes, &trains, exp.counters());
        let intervals: Vec<_> = workers.iter().map(|w| w.interval).collect();
        let make_cap = |sobs: [u32; 8], passthrough: u32, boundary: Boundary| AttributedQueues {
            capture: QueueCapture {
                queues: QueueProfile {
                    profile: SequenceProfile {
                        started: Instant::now(),
                        wall: Duration::from_micros(5),
                        validation: Duration::ZERO,
                        runs: vec![ProfiledRun {
                            report: RunReport {
                                sobs,
                                compute_increments: meta_mr7.increments,
                                doorbell: Duration::ZERO,
                                submit_to_drain: Duration::from_micros(4),
                                mme_patched: 0,
                                mme_skipped: 0,
                                mme_passthrough: passthrough,
                            },
                            host: RunProfile::default(),
                            device: None,
                        }],
                    },
                    workers: workers.clone(),
                    coverage: trace::analyze(&intervals).unwrap(),
                },
                device_ticks: [90, 150],
                host_ns: [1000, 2200],
            },
            dispatches: vec![
                DispatchTime {
                    location: Location {
                        program: 0,
                        window: 0,
                        dispatch: 0,
                        group: 0,
                        tile: 0,
                        nodes: dnodes[0].as_deref().unwrap(),
                    },
                    workers: 0..26,
                    span: 0..12,
                    covered_ticks: 12,
                    exclusive_ticks: 12,
                    paired_ticks: 8,
                },
                DispatchTime {
                    location: Location {
                        program: 0,
                        window: 0,
                        dispatch: 3,
                        group: 1,
                        tile: 0,
                        nodes: dnodes[3].as_deref().unwrap(),
                    },
                    workers: 26..52,
                    span: 20..32,
                    covered_ticks: 12,
                    exclusive_ticks: 12,
                    paired_ticks: 8,
                },
            ],
            shared_ticks: 0,
            gaps: vec![QueueGap {
                boundary,
                ticks: 12..20,
                before: vec![0],
                after: vec![1],
            }],
        };
        let good_sobs = [0, 24, 0, 0, 0, 0, 0, 0];
        let good_cap = make_cap(good_sobs, exp.mme_wds, Boundary::WithinWindow);
        check_attributed_capture(&good_cap, &meta_mr7, &valid_ranks, exp.mme_wds).unwrap();

        // Non-zero trailing SOB fails closed.
        let bad_sob = make_cap(
            [0, 24, 1, 0, 0, 0, 0, 0],
            exp.mme_wds,
            Boundary::WithinWindow,
        );
        assert!(check_attributed_capture(&bad_sob, &meta_mr7, &valid_ranks, exp.mme_wds).is_err());

        // Wrong MME passthrough count fails closed.
        let bad_mme = make_cap(good_sobs, exp.mme_wds - 1, Boundary::WithinWindow);
        assert!(check_attributed_capture(&bad_mme, &meta_mr7, &valid_ranks, exp.mme_wds).is_err());

        // Unexpected BetweenPrograms gap fails closed.
        let bad_gap = make_cap(good_sobs, exp.mme_wds, Boundary::BetweenPrograms);
        assert!(check_attributed_capture(&bad_gap, &meta_mr7, &valid_ranks, exp.mme_wds).is_err());

        // 6. Row & guard verification fails closed with exact row/offset diagnostics.
        let (_, expected) = reference_trial(&steps_mt, MAX_ROWS, 1).unwrap();
        verify_rows_bytes("ok", &expected, &expected).unwrap();
        let mut bad_guard = expected.clone();
        bad_guard[2 * PITCH + 7] ^= 0xff;
        let err = verify_rows_bytes("pipelined", &bad_guard, &expected)
            .unwrap_err()
            .to_string();
        assert!(err.contains("row=2 offset=7"), "unexpected error: {err}");
    }

    #[test]
    fn offline_validate_long_pipeline_cases_against_pipelined_short() {
        let pool = SyncPool::new(SM, 512, 8, 640, 24).unwrap();
        let cmd = Arena::hbm(BASE, 16 << 20).unwrap().backing();
        let code = Arena::hbm(BASE + (16 << 20), KERNEL_BYTES)
            .unwrap()
            .backing();
        let identity = Arena::hbm(BASE + (20 << 20), IDENTITY_BYTES)
            .unwrap()
            .backing();
        let rows = Arena::hbm(BASE + (24 << 20), (LONG_MAX_ROWS * PITCH) as u64)
            .unwrap()
            .backing();
        let kernel = mock_add_kernel();

        let mut all = long_smoke_cases();
        all.extend(long_full_cases());
        for case in all {
            let steps = case.steps();
            let nodes = bind_offline(&steps, &kernel, rows, identity, code);
            let bindings = if steps.iter().any(|s| s.op.is_tpc()) {
                vec![(code, &kernel)]
            } else {
                vec![]
            };
            let ctrl =
                Dag::new_pipelined_short(&nodes, &[rows, identity], cmd, &bindings, &pool).unwrap();
            let cand =
                Dag::new_long_pipeline(&nodes, &[rows, identity], cmd, &bindings, &pool).unwrap();

            for dag in [&ctrl, &cand] {
                assert!(dag.increments() < 128, "case {case:?} exceeded window");
                dag.enqueue(Ccb::new(0, 256, 4).unwrap(), 1, CG, [4, 24], 128)
                    .unwrap();
            }

            let exp_ctrl = ExpectedCandidate::from_steps_limit(&steps, MAX_BATCH);
            let exp_cand = ExpectedCandidate::from_steps_limit(&steps, MAX_LONG_BATCH);
            let ctrl_ranks =
                check_candidate_metadata(&meta_from_dag(&ctrl), &steps, &exp_ctrl, None)
                    .unwrap_or_else(|e| panic!("ctrl {case:?}: {e}"));
            let cand_ranks = check_candidate_metadata(
                &meta_from_dag(&cand),
                &steps,
                &exp_cand,
                Some(ctrl.increments()),
            )
            .unwrap_or_else(|e| panic!("cand {case:?}: {e}"));
            check_worker_markers(&mock_workers(&ctrl_ranks), &ctrl_ranks).unwrap();
            check_worker_markers(&mock_workers(&cand_ranks), &cand_ranks).unwrap();

            let ctrl_bytes = ctrl.mme_static_program_bytes().unwrap();
            let cand_bytes = cand.mme_static_program_bytes().unwrap();
            assert!(
                cand_bytes[0] <= ctrl_bytes[0] && cand_bytes[1] <= ctrl_bytes[1],
                "{case:?}: cand_bytes {cand_bytes:?} > ctrl_bytes {ctrl_bytes:?}"
            );
            if exp_cand.batches.len() < exp_ctrl.batches.len() && exp_cand.mme_wds > 20 {
                assert!(
                    cand_bytes[0] < ctrl_bytes[0] && cand_bytes[1] < ctrl_bytes[1],
                    "{case:?}: expected fewer static MME reloads ({cand_bytes:?} vs {ctrl_bytes:?})"
                );
            }
            if exp_ctrl.batches.len() == 1 {
                assert_eq!(cand.increments(), ctrl.increments());
                assert_eq!(cand.counters(), ctrl.counters());
                assert_eq!(cand_bytes, ctrl_bytes);
            }

            let (inp, ref_out) = reference_trial(&steps, LONG_MAX_ROWS, 5).unwrap();
            assert_eq!(inp.len(), LONG_MAX_ROWS * PITCH);
            assert_eq!(ref_out.len(), LONG_MAX_ROWS * PITCH);
            for r in 0..LONG_MAX_ROWS {
                let start = r * PITCH;
                assert!(inp[start..start + GUARD].iter().all(|&b| b == POISON));
                assert!(ref_out[start..start + GUARD].iter().all(|&b| b == POISON));
                assert!(
                    ref_out[start + PITCH - GUARD..start + PITCH]
                        .iter()
                        .all(|&b| b == POISON)
                );
            }
        }

        // Verify 64/65 crossing semantics: pure, M->T signal, T->M relay, dual crossing.
        let mt64 = ExpectedCandidate::from_steps_limit(&Case::MmeToTpcAlt(64).steps(), 64);
        assert_eq!(mt64.batches.len(), 1);
        assert_eq!(mt64.counters(), [0, 0]);
        assert_eq!(mt64.tpc_relay_count(), 0);
        let mt65 = ExpectedCandidate::from_steps_limit(&Case::MmeToTpcAlt(65).steps(), 64);
        assert_eq!(mt65.batches.len(), 2);
        assert_eq!(mt65.counters(), [0, 24]);
        assert_eq!(mt65.tpc_relay_count(), 0);

        let tm65 = ExpectedCandidate::from_steps_limit(&Case::TpcToMmeAlt(65).steps(), 64);
        assert_eq!(tm65.batches.len(), 2);
        assert_eq!(tm65.counters(), [0, 0]);
        assert_eq!(tm65.tpc_relay_count(), 1);

        let mr22 = ExpectedCandidate::from_steps_limit(&Case::MultiReaderJoin(22).steps(), 64);
        assert_eq!(mr22.batches.len(), 2);
        assert_eq!(mr22.batches[0].mme, 64);
        assert_eq!(mr22.batches[0].tpc, 43);
        assert_eq!(mr22.batches[1].mme, 2);
        assert_eq!(mr22.batches[1].tpc, 1);
        assert_eq!(mr22.counters(), [0, 24]);
        assert_eq!(mr22.tpc_relay_count(), 0);

        let vw17 = ExpectedCandidate::from_steps_limit(&Case::VariedWaits(17).steps(), 64);
        assert_eq!(vw17.batches.len(), 2);
        assert_eq!(vw17.batches[0].tpc, 64);
        assert_eq!(vw17.counters(), [0, 0]);
        assert_eq!(vw17.tpc_relay_count(), 1);
    }
}
