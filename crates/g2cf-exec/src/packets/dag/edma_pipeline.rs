// SPDX-License-Identifier: MIT OR Apache-2.0
//! Single-barrier two-bank compute eDMA pipeline fast path.
//!
//! Packs up to two compute eDMA transfers (each using its own dedicated private
//! SM2 short SOB at pool offsets 2 and 3), an ordered MME work-descriptor list
//! with per-WD SM2 eDMA wait gates, and an optional TPC work-descriptor list
//! under **one** outer scheduler barrier (`ALLOC_BARRIER_V2` +
//! `DISPATCH_COMPUTE_ECB_LIST_V3` + `DISPATCH_BARRIER`).
//!
//! Ordering invariants (verified fail-closed before emitting any bytes):
//! 1. **Per-bank completion isolation:** Each of the 5 compute eDMA ranks
//!    executes `LIN_DMA` packet(s) for bank `b`, then a single `EB=1` `MSG_LONG`
//!    incrementing `SOB[2 + b]`. Because bank 0 signals SOB 2 and bank 1
//!    signals SOB 3, a fast rank finishing bank 1 can never advance bank 0's
//!    counter. `SOB[2 + b] >= 5` holds iff all 5 ranks retired bank `b`'s `EB=1`
//!    barrier.
//! 2. **Per-WD MME gates:** Before the first physical descriptor of any MME node
//!    that consumes bank `b` (and has not already waited on bank `b` in an
//!    earlier WD of the same list), each MME CP arms a private monitor and
//!    consumes its credit via `qman_fence3()` before rearming it. In host-clear
//!    mode both wait for 5. With device retirement, CP1 waits for 5 and adds
//!    256. CP0 waits for 261 and subtracts 261. A surplus survives for the
//!    terminal host check. Both protocols rely on one signal per rank.
//! 3. **Intra-barrier MME/TPC virtual SOBs:** All `TPC -> MME`, `MME -> TPC`,
//!    `MME -> MME`, and `TPC -> TPC` edges inside the barrier use the existing
//!    firmware-managed virtual SO set (`Batch::add_with_deps` / `try_train_with_deps`).
//! 4. **Unsupported edges fail closed:** Any graph with 0 or >2 eDMA transfers,
//!    any `MME/TPC -> eDMA` edge, any direct `eDMA -> TPC` edge, any multi-tile
//!    stock product, any TPC fresh-list split, or a `SyncPool` lacking 4 SOBs
//!    with matching `MSB_SID` is rejected without silent fallback.

use super::*;
use edma::{FIRST_MON, LIST_BYTES, RANKS, SOB, SOB_SECONDARY};
use pipeline::{Batch, LONG_LIMIT, M, T};
use validate::ScheduleStep;

// Distinguish the first MME consumer's acknowledgment from all five rank
// increments, even under large rank skew. Total 261 fits a short counter.
const ACK: i16 = 1 << 8;

const MAX_BANKS: usize = 2;
const EDMA_SOBS: [u32; MAX_BANKS] = [SOB, SOB_SECONDARY];

struct EdmaBank {
    id: usize,
    transfer: EdmaTransfer,
    intra_deps: Vec<usize>,
}

impl Dag {
    /// Opt-in offline single-barrier two-bank compute eDMA pipeline constructor.
    ///
    /// Admits validated graphs containing 1 or 2 compute eDMA transfers
    /// (`Operation::Edma`) plus optional MME (`Gemm`/`Fp32` single-tile or
    /// `Reduction`) and TPC (`Operation::Tpc`) nodes that satisfy the
    /// single-barrier ordering contract above. Rejects unsupported schedules
    /// instead of silently falling back to multi-barrier lowering.
    pub fn new_edma_pipeline(
        nodes: &[Node],
        buffers: &[Span],
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
    ) -> Result<Self> {
        Self::stock(
            nodes,
            buffers,
            commands,
            kernels,
            pool,
            Signaling::Fused {
                table: None,
                depth: 0,
                policy: Fusion::EdmaPipeline,
            },
        )
    }

    /// Permit the MME pair to consume the five physical receipts per
    /// independent bank. The device path requires both CPs to wait and
    /// exclusive access to each bank SOB through terminal CG drain.
    pub fn new_edma_retiring(
        nodes: &[Node],
        buffers: &[Span],
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
    ) -> Result<Self> {
        Self::stock(
            nodes,
            buffers,
            commands,
            kernels,
            pool,
            Signaling::Fused {
                table: None,
                depth: 0,
                policy: Fusion::EdmaRetire,
            },
        )
    }

    pub(super) fn edma_pipeline(
        &mut self,
        nodes: &[Node],
        schedule: &[ScheduleStep],
        pool: &SyncPool,
        signals: &mut Signals,
        partition: &mut Partition,
        retire: bool,
    ) -> Result<()> {
        if schedule.is_empty() {
            return Err(PacketError::Empty);
        }
        let mut edmas: Vec<EdmaBank> = Vec::with_capacity(MAX_BANKS);
        let mut batch = Batch::default();
        let mut mme_edma_deps: Vec<Vec<usize>> = Vec::new();

        for &step in schedule {
            match step {
                ScheduleStep::Single(id) => match &nodes[id].op {
                    Operation::Edma(transfer) => {
                        if edmas.len() >= MAX_BANKS {
                            return Err(PacketError::Job);
                        }
                        let mut intra_deps = Vec::new();
                        for &dep in &nodes[id].after {
                            let bank = edmas
                                .iter()
                                .position(|e| e.id == dep)
                                .ok_or(PacketError::Sync)?;
                            if !intra_deps.contains(&bank) {
                                intra_deps.push(bank);
                            }
                        }
                        intra_deps.sort_unstable();
                        edmas.push(EdmaBank {
                            id,
                            transfer: *transfer,
                            intra_deps,
                        });
                    }
                    Operation::Tpc(_) => {
                        if nodes[id]
                            .after
                            .iter()
                            .any(|&dep| edmas.iter().any(|e| e.id == dep))
                        {
                            return Err(PacketError::Sync);
                        }
                        if !batch.try_ordinary_with_deps(
                            nodes,
                            id,
                            &nodes[id].after,
                            LONG_LIMIT,
                            true,
                        )? {
                            return Err(PacketError::Job);
                        }
                        if !batch.lanes[T].incoming.is_empty() {
                            return Err(PacketError::Sync);
                        }
                    }
                    Operation::ExternalSignal(_) | Operation::ExternalWait(_) => {
                        return Err(PacketError::UnsupportedExchangePath);
                    }
                    Operation::DenseF32(_) => return Err(PacketError::Sync),
                    Operation::Gemm(_) | Operation::Fp32(_) | Operation::Reduction(_) => {
                        let (edma_deps, non_edma_deps) =
                            partition_edma_deps(&nodes[id].after, &edmas);
                        if !batch.try_ordinary_with_deps(
                            nodes,
                            id,
                            &non_edma_deps,
                            LONG_LIMIT,
                            true,
                        )? {
                            return Err(PacketError::Job);
                        }
                        if !batch.lanes[M].incoming.is_empty() {
                            return Err(PacketError::Sync);
                        }
                        mme_edma_deps.push(edma_deps);
                    }
                    Operation::CompactMme(_) => {
                        let (edma_deps, non_edma_deps) =
                            partition_edma_deps(&nodes[id].after, &edmas);
                        if batch
                            .try_train_with_deps(self, nodes, Some(step), Some(&non_edma_deps))?
                            .is_none()
                        {
                            return Err(PacketError::Job);
                        }
                        if !batch.lanes[M].incoming.is_empty() {
                            return Err(PacketError::Sync);
                        }
                        mme_edma_deps.push(edma_deps);
                    }
                },
                ScheduleStep::FusedTpcCompact { tpc, compact } => {
                    if nodes[tpc]
                        .after
                        .iter()
                        .any(|&dep| edmas.iter().any(|e| e.id == dep))
                    {
                        return Err(PacketError::Sync);
                    }
                    let (edma_deps, non_edma_deps) =
                        partition_edma_deps(&nodes[compact].after, &edmas);
                    if batch
                        .try_train_with_deps(self, nodes, Some(step), Some(&non_edma_deps))?
                        .is_none()
                    {
                        return Err(PacketError::Job);
                    }
                    if !batch.lanes[M].incoming.is_empty() || !batch.lanes[T].incoming.is_empty() {
                        return Err(PacketError::Sync);
                    }
                    mme_edma_deps.push(edma_deps);
                }
            }
        }

        if edmas.is_empty() {
            return Err(PacketError::Job);
        }
        if edmas.len() > 1 {
            self.verify_edma_secondary_sob(pool)?;
        }

        let last = match *schedule.last().ok_or(PacketError::Empty)? {
            ScheduleStep::Single(id) => id,
            ScheduleStep::FusedTpcCompact { compact, .. } => compact,
        };
        let trailing_signals = batch
            .lanes
            .iter()
            .filter(|lane| lane.ids.iter().any(|&id| signals.publish_after(id, last)))
            .count() as u32;
        if self.compact.is_some() && trailing_signals == 0 {
            return Err(PacketError::Sync);
        }
        if !partition.fits_group(1 + trailing_signals) {
            return Err(PacketError::Completion);
        }

        // Both CPs pass a bank exactly once, and later MME WDs are
        // ordered behind their own CP. A late eDMA reader would lose the
        // proof if a bank were recycled underneath it. Keep the original
        // counter contract on Compact, inter-copy edges and unused banks.
        self.edma_retired = retire
            && self.compact.is_none()
            && trailing_signals == 0
            && edmas.iter().enumerate().all(|(bank, e)| {
                e.intra_deps.is_empty() && mme_edma_deps.iter().any(|d| d.contains(&bank))
            });

        let mut targets = [0u32; MAX_BANKS];
        targets[0] = advance(self.edma_counter, Group::Edma)?;
        if edmas.len() == 2 {
            targets[1] = advance(self.edma_bank_counter, Group::Edma)?;
        }

        let edma_job = self.stage_edma_banks(&edmas, &targets[..edmas.len()], pool)?;

        let [mme, tpc] = batch.lanes;
        let routed = mme.routed;

        let mut waited_edma = [false; MAX_BANKS];
        let mut wd_gates: Vec<Option<[Vec<u32>; 2]>> = Vec::with_capacity(mme_edma_deps.len());
        for (logical_idx, deps) in mme_edma_deps.iter().enumerate() {
            let mut needed = Vec::new();
            for &b in deps {
                if !waited_edma[b] && !needed.contains(&b) {
                    needed.push(b);
                }
            }
            needed.sort_unstable();
            if needed.is_empty() {
                wd_gates.push(None);
                continue;
            }
            let mut pair = [Vec::new(), Vec::new()];
            for b in needed {
                waited_edma[b] = true;
                for (cp, gate) in pair.iter_mut().enumerate() {
                    let target = if self.edma_retired && cp == 0 {
                        targets[b] + ACK as u32
                    } else {
                        targets[b]
                    };
                    let plan = pool.monitor_plan(EDMA_SOBS[b], 0, target, Group::Mme, None)?;
                    if logical_idx == 0 {
                        gate.extend(pool.arm_message(&plan, cp));
                    } else {
                        gate.extend(pool.arm_message_nowait(&plan, cp));
                    }
                    gate.extend(qman_fence3());
                    if self.edma_retired {
                        // CP1 observes the five EB receipts first. CP0
                        // cannot pass until CP1 has consumed its fence.
                        // Subtract exactly the expected count: any excess
                        // survives to the raw eight-word terminal check.
                        let delta = if cp == 1 {
                            ACK
                        } else {
                            -i16::try_from(target).map_err(|_| PacketError::Sync)?
                        };
                        gate.extend(pool.adjust_after_wait(EDMA_SOBS[b], delta)?);
                    }
                }
            }
            wd_gates.push(Some(pair));
        }

        let mme_job = (!mme.ids.is_empty())
            .then(|| {
                self.pipeline_job_with_wd_gates(
                    nodes,
                    &mme,
                    Group::Mme,
                    [vec![], vec![]],
                    &wd_gates,
                    LONG_LIMIT,
                    false,
                )
            })
            .transpose()?;
        let tpc_job = (!tpc.ids.is_empty())
            .then(|| {
                self.pipeline_job(nodes, &tpc, Group::Tpc, [vec![], vec![]], LONG_LIMIT, false)
            })
            .transpose()?;
        if tpc.ids.len() > 1 {
            self.tpc_train_lengths.push(tpc.ids.len() as u8);
        }

        self.linear.push(planning::ids(schedule));
        // Dispatch eDMA first so bank 0 starts immediately on the critical path,
        // followed by concurrent TPC and MME (whose WD 0 waits on bank 0's SOB).
        self.dispatches.push(match (tpc_job, mme_job) {
            (Some(t), Some(m)) => Dispatch::Three([(edma_job, 1, 1), t, m]),
            (None, Some(m)) => Dispatch::Independent([(edma_job, 1, 1), m]),
            (Some(t), None) => Dispatch::Independent([(edma_job, 1, 1), t]),
            (None, None) => Dispatch::Single(edma_job, 1, 1),
        });

        self.edma_counter = targets[0];
        signals.targets[edmas[0].id] = (EDMA_SOBS[0], targets[0]);
        if edmas.len() == 2 {
            self.edma_bank_counter = targets[1];
            signals.targets[edmas[1].id] = (EDMA_SOBS[1], targets[1]);
        }

        for id in planning::ids(schedule) {
            partition.stock(&nodes[id].op);
        }
        for (lane, group) in [(tpc, Group::Tpc), (mme, Group::Mme)] {
            let mut outgoing = lane.ids;
            outgoing.retain(|&id| signals.publish_after(id, last));
            self.flush_group(pool, group, &mut outgoing, signals)?;
        }
        partition.boundary(self, routed)
    }

    fn stage_edma_banks(
        &mut self,
        banks: &[EdmaBank],
        targets: &[u32],
        pool: &SyncPool,
    ) -> Result<Job> {
        if banks.is_empty() || banks.len() > MAX_BANKS || banks.len() != targets.len() {
            return Err(PacketError::Job);
        }
        let any_dynamic = match self.compile_bases.as_ref() {
            Some(bases) => {
                let mut hit = false;
                for bank in banks {
                    if bank.transfer.touches_dynamic(bases)? {
                        hit = true;
                    }
                }
                hit
            }
            None => false,
        };
        let mut programs: [Vec<u32>; RANKS] = std::array::from_fn(|_| Vec::new());
        if any_dynamic {
            let bases = self.compile_bases.as_ref().ok_or(PacketError::Job)?;
            for program in programs.iter_mut() {
                edma::push_edma_core_ctx_init(program)?;
            }
            for (bank_idx, bank) in banks.iter().enumerate() {
                for &dep_bank in &bank.intra_deps {
                    let monitor = pool.monitor_plan(
                        EDMA_SOBS[dep_bank],
                        FIRST_MON,
                        targets[dep_bank],
                        Group::Edma,
                        None,
                    )?;
                    for (rank, program) in programs.iter_mut().enumerate() {
                        program.extend(pool.arm_message(&monitor, rank));
                        program.extend(qman_fence3());
                    }
                }
                for (rank, program) in programs.iter_mut().enumerate() {
                    for i in 0..bank.transfer.packets() {
                        if let Some((src, dst, bytes)) = bank.transfer.slice(rank, i) {
                            edma::push_edma_core_ctx_copy(program, src, dst, bytes, bases)?;
                        }
                    }
                    program.extend(pool.signal(EDMA_SOBS[bank_idx])?);
                }
            }
            edma::equalize_rank_programs(&mut programs)?;
            let n = u32::try_from(programs[0].len().checked_mul(4).ok_or(PacketError::Length)?)
                .map_err(|_| PacketError::Length)?;
            engine::check_program_length(n)?;
            self.dynamic_active_groups |= dynamic_bases::GROUP_BIT_EDMA;
            return self.stage_edma_programs(n, &programs);
        }

        let mut total_words = 0usize;
        for bank in banks {
            let words = bank
                .intra_deps
                .len()
                .checked_add(bank.transfer.packets())
                .and_then(|k| k.checked_mul(6))
                .and_then(|w| w.checked_add(4))
                .ok_or(PacketError::Length)?;
            total_words = total_words.checked_add(words).ok_or(PacketError::Length)?;
        }
        let n = u32::try_from(total_words.checked_mul(4).ok_or(PacketError::Length)?)
            .map_err(|_| PacketError::Length)?;
        engine::check_program_length(n)?;

        let ecb = (n as usize * RANKS).next_multiple_of(256);
        let size = (ecb + LIST_BYTES).next_multiple_of(PAGE);
        let off = self.image.len();
        let span = self
            .storage
            .subspan(off as u64, size as u64)
            .map_err(|_| PacketError::CommandSpace)?;
        let job = Job {
            group: Group::Edma,
            program: span.address(),
            program_bytes: n,
            context: None,
            ecb: (span.address() + ecb as u64) as u32,
            per_engine: true,
            completions: Group::Edma.expected_completions(),
        };
        job.validate()?;

        for program in programs.iter_mut() {
            program.reserve(total_words);
        }
        for (bank_idx, bank) in banks.iter().enumerate() {
            for &dep_bank in &bank.intra_deps {
                let monitor = pool.monitor_plan(
                    EDMA_SOBS[dep_bank],
                    FIRST_MON,
                    targets[dep_bank],
                    Group::Edma,
                    None,
                )?;
                for (rank, program) in programs.iter_mut().enumerate() {
                    program.extend(pool.arm_message(&monitor, rank));
                    program.extend(qman_fence3());
                }
            }
            for (rank, program) in programs.iter_mut().enumerate() {
                for i in 0..bank.transfer.packets() {
                    if let Some((src, dst, bytes)) = bank.transfer.slice(rank, i) {
                        program.extend([
                            bytes,
                            0x8900_0000,
                            src as u32,
                            (src >> 32) as u32,
                            dst as u32,
                            (dst >> 32) as u32,
                        ]);
                    } else {
                        for _ in 0..3 {
                            program.extend(qman_nop());
                        }
                    }
                }
                program.extend(pool.signal(EDMA_SOBS[bank_idx])?);
            }
        }

        self.image.resize(off + size, 0);
        for (rank, program) in programs.iter().enumerate() {
            if program.len() * 4 != n as usize {
                return Err(PacketError::Length);
            }
            let start = off + rank * n as usize;
            chain::write_words(&mut self.image[start..start + n as usize], program)?;
        }
        let lists = engine::ranked_lists(n, None, RANKS)?;
        chain::write_words(&mut self.image[off + ecb..off + size], &lists)?;
        Ok(job)
    }
}

fn partition_edma_deps(after: &[usize], edmas: &[EdmaBank]) -> (Vec<usize>, Vec<usize>) {
    let mut edma_deps = Vec::new();
    let mut non_edma_deps = Vec::new();
    for &dep in after {
        if let Some(bank) = edmas.iter().position(|e| e.id == dep) {
            if !edma_deps.contains(&bank) {
                edma_deps.push(bank);
            }
        } else {
            non_edma_deps.push(dep);
        }
    }
    (edma_deps, non_edma_deps)
}
