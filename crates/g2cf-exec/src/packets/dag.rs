// SPDX-License-Identifier: MIT OR Apache-2.0
//! Checked Direct-SCAL compute DAGs. Node numbers are indices in the input slice.
//! A single CCB holds multiple fenced lists. No host wait occurs between them.

use super::*;
use crate::{
    arena::{Arena, Span},
    packets::train::Train,
    tpc::{Authenticated, Cache, Element, Launch},
};
use g2cf_mme_desc::{BLayout, CMD_COMMIT, Fp32Gemm, Gemm, Input, PairedReduction};

mod chains;
mod compact;
mod independent;
#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
mod markers;
#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
mod workers;
#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
pub(crate) use workers::WorkerSlot;
#[cfg(test)]
mod tests;
mod tpc_train;
mod validate;
mod windows;
use windows::{Partition, Window};

pub(crate) use compact::DagCompactPlan;
pub use compact::{CompactTrain, MAX_COMPACT_ROWS};

const PAGE: usize = 4096;
const CONTEXT: usize = 3072;
const ECB: usize = 3328;
const RING: usize = 65536;

/// Work is always encoded from checked descriptors. No raw QMAN input.
pub enum Operation {
    Gemm(Gemm),
    Fp32(Fp32Gemm),
    /// Two ordered MME activations with a single final store and completion.
    Reduction(PairedReduction),
    Tpc(Launch),
    CompactMme(CompactTrain),
}

pub struct Node {
    pub op: Operation,
    /// Distinct direct predecessors, in any order. Control edges are allowed.
    pub after: Vec<usize>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct KernelBinding {
    pub(crate) window: Span,
    pub(crate) digest: [u8; 48],
    pub(crate) needs_h6: bool,
}

impl KernelBinding {
    pub(crate) fn from_authenticated(window: Span, kernel: &Authenticated<'_>) -> Self {
        Self {
            window,
            digest: kernel.digest(),
            needs_h6: kernel.needs_h6(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Dispatch {
    Single(Job, u32, u32),
    Fused([(Job, u32, u32); 2]),
    Independent([(Job, u32, u32); 2]),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Fusion {
    Chains,
    Trains,
    Independent,
}

// Compact graphs keep all train boundaries, including the static MME
// dispatch that resets the firmware cursor in a single-train graph.
#[derive(Clone, Copy)]
pub(crate) enum Signaling {
    PerNode,
    Grouped,
    Fused {
        table: Option<Span>,
        depth: u32,
        policy: Fusion,
    },
    Chains,
    Compact(Span),
    CompactGrouped(Span),
    Windowed(WindowPolicy),
    CompactWindowed(Span, WindowPolicy),
}

#[derive(Clone, Copy)]
pub(crate) struct WindowPolicy {
    pub depth: u32,
    pub pair_relays: bool,
}

/// Resident pages and immutable monitor configuration for a checked schedule.
/// Keep the data, code, command allocation and private SM pools exclusive
/// through the last CG increment.
pub struct Dag {
    storage: Span,
    image: Vec<u8>,
    dispatches: Vec<Dispatch>,
    pub(crate) windows: Vec<Window>,
    configuration: Vec<(usize, u32)>,
    counters: [u32; 2],
    needs_h6: bool,
    compact: Option<DagCompactPlan>,
    stock_mme_wds: u32,
    tpc_train_lengths: Vec<u8>,
}

impl Dag {
    /// Data, command capacity and authenticated code windows must be separate
    /// live suballocations. Upload and verify all images before submission.
    ///
    /// Table-free, stock-MME offline constructor: rejects any H6-requiring TPC
    /// kernel and any Compact MME train. Mixed H6 and Compact MME DAGs must be
    /// prepared through an owning live runtime session with verified capabilities.
    pub fn new(
        nodes: &[Node],
        buffers: &[Span],
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
    ) -> Result<Self> {
        Self::stock(nodes, buffers, commands, kernels, pool, Signaling::PerNode)
    }

    /// Same validation and work order as [`Self::new`]. Consecutive independent
    /// producers on one group share a signal. Sinks drain through the CG.
    pub fn new_grouped(
        nodes: &[Node],
        buffers: &[Span],
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
    ) -> Result<Self> {
        Self::stock(nodes, buffers, commands, kernels, pool, Signaling::Grouped)
    }

    fn stock(
        nodes: &[Node],
        buffers: &[Span],
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
        signaling: Signaling,
    ) -> Result<Self> {
        let bindings: Vec<_> = kernels
            .iter()
            .map(|&(w, k)| KernelBinding::from_authenticated(w, k))
            .collect();
        Self::build(nodes, buffers, commands, &bindings, pool, None, signaling)
    }

    #[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
    #[allow(dead_code)]
    pub(crate) fn new_with_h6(
        nodes: &[Node],
        buffers: &[Span],
        commands: Span,
        kernels: &[KernelBinding],
        pool: &SyncPool,
        h6: Option<(&h6::VerifiedH6, Span)>,
    ) -> Result<Self> {
        Self::new_with_capabilities(
            nodes,
            buffers,
            commands,
            kernels,
            pool,
            h6,
            Signaling::PerNode,
        )
    }

    #[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
    pub(crate) fn new_with_capabilities(
        nodes: &[Node],
        buffers: &[Span],
        commands: Span,
        kernels: &[KernelBinding],
        pool: &SyncPool,
        h6: Option<(&h6::VerifiedH6, Span)>,
        signaling: Signaling,
    ) -> Result<Self> {
        let verified_table = match h6 {
            Some((proof, table)) => {
                if !proof.matches(table) {
                    return Err(PacketError::Sync);
                }
                Some(table)
            }
            None => None,
        };
        Self::build(
            nodes,
            buffers,
            commands,
            kernels,
            pool,
            verified_table,
            signaling,
        )
    }

    /// Upper bound on 4 KiB command pages needed to compile `nodes`.
    #[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
    pub(crate) fn page_count(nodes: &[Node]) -> Result<usize> {
        if nodes.is_empty() {
            return Err(PacketError::Empty);
        }
        let mut pages = 0usize;
        for node in nodes {
            let add = match &node.op {
                Operation::Gemm(g) => {
                    g.tile_count().checked_add(1).ok_or(PacketError::Length)? as usize
                }
                Operation::Fp32(g) => {
                    g.tile_count().checked_add(1).ok_or(PacketError::Length)? as usize
                }
                // Four full programs, two contexts and three ECB chunks,
                // plus up to 64 monitor gates per engine and one signal page.
                Operation::Reduction(_) => {
                    let gates = node.after.len().checked_mul(6).ok_or(PacketError::Length)?;
                    reduction_pages(gates)? + 1
                }
                Operation::Tpc(_) => usize::from(!node.after.is_empty()) + 2,
                Operation::CompactMme(t) => {
                    let gate_words = node.after.len().checked_mul(6).ok_or(PacketError::Length)?;
                    Train::pages(t.slots() as usize, gate_words, true)?
                        .checked_add(1)
                        .ok_or(PacketError::Length)?
                }
            };
            pages = pages.checked_add(add).ok_or(PacketError::Length)?;
        }
        Ok(pages)
    }

    fn build(
        nodes: &[Node],
        buffers: &[Span],
        commands: Span,
        kernels: &[KernelBinding],
        pool: &SyncPool,
        verified_h6_table: Option<Span>,
        signaling: Signaling,
    ) -> Result<Self> {
        let compact_table = match signaling {
            Signaling::Compact(table) | Signaling::CompactGrouped(table) => Some(table),
            Signaling::Fused {
                table: Some(table),
                depth,
                ..
            } if depth > 1 => Some(table),
            Signaling::Fused { table: Some(_), .. } => return Err(PacketError::Sync),
            Signaling::CompactWindowed(table, policy) if policy.depth > 1 => Some(table),
            Signaling::Windowed(_) | Signaling::CompactWindowed(..) => {
                return Err(PacketError::Sync);
            }
            _ => None,
        };
        let mut partition = Partition::new(signaling);
        let validated = validate::order(
            nodes,
            buffers,
            commands,
            kernels,
            verified_h6_table,
            compact_table,
        )?;
        let mut dag = Self::empty(
            commands,
            validated.needs_h6,
            validated.compact,
            validated.stock_mme_wds,
        );
        let mut signals = vec![(0u32, 0u32); nodes.len()];
        // The two fixed rows can watch either counter without changing
        // MSB_SID. Configure while idle. Only the owning CP writes MON_ARM.
        let config = pool.monitor_plan(0, 0, 1, Group::Mme, None)?;
        if pool
            .monitor_plan(1, 0, 1, Group::Mme, None)?
            .configuration()
            != config.configuration()
        {
            return Err(PacketError::Sync);
        }
        dag.configuration.extend_from_slice(config.configuration());
        if matches!(signaling, Signaling::Chains) {
            dag.independent_chains(nodes, buffers)?;
            return Ok(dag);
        }
        let mut schedule = validated.schedule.as_slice();
        let grouped = matches!(
            signaling,
            Signaling::Grouped
                | Signaling::CompactGrouped(_)
                | Signaling::CompactWindowed(..)
                | Signaling::Fused { .. }
        )
        .then(|| {
            let mut consumers = vec![0usize; nodes.len()];
            // Edges crossing a train boundary also require a real signal.
            for node in nodes {
                for &dep in &node.after {
                    consumers[dep] += 1;
                }
            }
            if dag.compact.is_some() {
                // Preserve the trailing static list, including a stock tail.
                if let Some(&validate::ScheduleStep::Single(last)) = schedule.last() {
                    consumers[last] += 1;
                }
            }
            chains::Grouped {
                nodes,
                consumers,
                fusion: match signaling {
                    Signaling::Fused { policy, .. } => Some((policy, buffers)),
                    _ => None,
                },
            }
        });
        while let Some((&step, rest)) = schedule.split_first() {
            if let Some(plan) = &grouped {
                // Never group across a train or its fused TPC writer. Both
                // retain the per-node encoder below and all original signals.
                let len = schedule
                    .iter()
                    .take_while(|step| match step {
                        validate::ScheduleStep::Single(i) => {
                            !matches!(nodes[*i].op, Operation::CompactMme(_))
                        }
                        validate::ScheduleStep::FusedTpcCompact { .. } => false,
                    })
                    .count();
                if len != 0 {
                    dag.grouped(plan, &schedule[..len], pool, &mut signals, &mut partition)?;
                    schedule = &schedule[len..];
                    continue;
                }
            }
            schedule = rest;
            match step {
                validate::ScheduleStep::Single(id) => {
                    let node = &nodes[id];
                    let gates = build_gates(pool, &node.after, &signals, None)?;
                    let group = dag.work(&node.op, gates)?;
                    dag.emit_signal(pool, group, id, &mut signals)?;
                    if let Operation::CompactMme(train) = &node.op {
                        partition.boundary(&mut dag, train.slots())?;
                    }
                }
                validate::ScheduleStep::FusedTpcCompact { tpc, compact } => {
                    let Operation::Tpc(tpc_launch) = &nodes[tpc].op else {
                        return Err(PacketError::Job);
                    };
                    let Operation::CompactMme(train) = &nodes[compact].op else {
                        return Err(PacketError::Job);
                    };
                    partition.before_tpc(&dag, &nodes[tpc].after, &signals);
                    // Emit any incoming SM2 relay for the TPC producer first.
                    let tpc_gates = build_gates(pool, &nodes[tpc].after, &signals, None)?;
                    let mut tpc_program = dag.tpc_prefix(tpc_gates)?;
                    tpc_program.extend(tpc_launch.program());
                    let tpc_job = dag.stage_page(
                        Group::Tpc,
                        &tpc_program,
                        false,
                        Some(tpc_launch.context()),
                    )?;
                    // Compact MME waits on the fused TPC via VIRTUAL_SOB_INDEX_TPC,
                    // and on any other predecessors via SM2 monitors + CP_FENCE3.
                    let mme_gates = build_gates(pool, &nodes[compact].after, &signals, Some(tpc))?;
                    let mme_dispatch = dag.stage_train(train, &mme_gates, true)?;
                    dag.dispatches
                        .push(Dispatch::Fused([(tpc_job, 1, 1), mme_dispatch]));
                    // Signal both groups on their private SM2 SOBs after the fused barrier.
                    dag.emit_signal(pool, Group::Tpc, tpc, &mut signals)?;
                    dag.emit_signal(pool, Group::Mme, compact, &mut signals)?;
                    partition.boundary(&mut dag, train.slots())?;
                }
            }
        }
        partition.finish(&mut dag)?;
        Ok(dag)
    }

    fn grouped(
        &mut self,
        plan: &chains::Grouped<'_>,
        mut schedule: &[validate::ScheduleStep],
        pool: &SyncPool,
        signals: &mut [(u32, u32)],
        partition: &mut Partition,
    ) -> Result<()> {
        // A new chain or train ends an ordinary signal group. Otherwise
        // an edge inside the current run (including a control edge) must
        // end it before the consumer. The validated order is topological.
        let mut pending = Vec::new();
        let mut group = None;
        while let Some((&step, rest)) = schedule.split_first() {
            let chain = plan.candidate(schedule, self.storage);
            let pair = plan.independent(schedule, self.storage, partition);
            let train = if pair.is_none() {
                plan.tpc_run(schedule)
            } else {
                None
            };
            if chain.is_some() || train.is_some() || pair.is_some() {
                if let Some(prev) = group.take() {
                    self.flush_group(pool, prev, &mut pending, signals)?;
                    partition.boundary(self, 0)?;
                }
            }
            if let Some(pair) = pair {
                let used = pair.len();
                self.stage_independent(plan, pair, pool, signals, partition)?;
                schedule = &schedule[used..];
                continue;
            }
            if let Some(mut run) = train {
                let gates = build_gates(pool, &run.incoming, signals, None)?;
                let prefix = self.tpc_prefix(gates)?;
                let job = self.stage_tpc_run(&run.work, prefix)?;
                self.dispatches.push(Dispatch::Single(job, 1, 1));
                self.flush_group(pool, Group::Tpc, &mut run.outgoing, signals)?;
                partition.boundary(self, 0)?;
                schedule = &schedule[run.work.len()..];
                continue;
            }
            if let Some(chain) = chain {
                let gates = build_gates(pool, &plan.nodes[chain.first].after, signals, None)?;
                self.stage_chain(chain.a, chain.tpc, chain.b, &gates)?;
                partition.stock(&plan.nodes[chain.first].op);
                partition.stock(&plan.nodes[chain.last].op);
                if plan.consumers[chain.last] != 0 {
                    self.emit_signal(pool, Group::Mme, chain.last, signals)?;
                }
                partition.boundary(self, 0)?;
                schedule = &schedule[3..];
                continue;
            }
            schedule = rest;
            let validate::ScheduleStep::Single(id) = step else {
                return Err(PacketError::Job);
            };
            let node = &plan.nodes[id];
            let next = match node.op {
                Operation::Tpc(_) => Group::Tpc,
                Operation::Gemm(_) | Operation::Fp32(_) | Operation::Reduction(_) => Group::Mme,
                Operation::CompactMme(_) => return Err(PacketError::Job),
            };
            if let Some(prev) = group {
                if prev != next || node.after.iter().any(|&dep| signals[dep].1 == 0) {
                    // Every preceding list on this group has a physical
                    // B2B fence. A single signal after its last tile covers
                    // the entire run. Sinks never need a monitor target.
                    self.flush_group(pool, prev, &mut pending, signals)?;
                    partition.boundary(self, 0)?;
                }
            }
            if next == Group::Tpc {
                partition.before_tpc(self, &node.after, signals);
            }
            let gates = build_gates(pool, &node.after, signals, None)?;
            self.work(&node.op, gates)?;
            partition.stock(&node.op);
            if plan.consumers[id] != 0 {
                pending.push(id);
            }
            group = Some(next);
        }
        if let Some(last) = group {
            self.flush_group(pool, last, &mut pending, signals)?;
            partition.boundary(self, 0)?;
        }
        Ok(())
    }

    fn flush_group(
        &mut self,
        pool: &SyncPool,
        group: Group,
        pending: &mut Vec<usize>,
        signals: &mut [(u32, u32)],
    ) -> Result<()> {
        if let Some(&first) = pending.first() {
            self.emit_signal(pool, group, first, signals)?;
            for producer in pending.drain(..) {
                signals[producer] = signals[first];
            }
        }
        Ok(())
    }

    fn emit_signal(
        &mut self,
        pool: &SyncPool,
        group: Group,
        id: usize,
        signals: &mut [(u32, u32)],
    ) -> Result<()> {
        // A WD's static descriptor precedes the dynamic commit. Signal
        // from a subsequent B2B-fenced list on the SAME producer group.
        let sob = group as u32;
        let total = &mut self.counters[sob as usize];
        *total = advance(*total, group)?;
        signals[id] = (sob, *total);
        self.page(group, &pool.signal(sob)?, false, None)
    }

    fn empty(
        storage: Span,
        needs_h6: bool,
        compact: Option<DagCompactPlan>,
        stock_mme_wds: u32,
    ) -> Self {
        Self {
            storage,
            image: Vec::new(),
            dispatches: Vec::new(),
            windows: Vec::new(),
            configuration: vec![],
            counters: [0; 2],
            needs_h6,
            compact,
            stock_mme_wds,
            tpc_train_lengths: vec![],
        }
    }

    /// True if any TPC node in this DAG uses an H6-requiring lookup kernel.
    pub fn needs_h6(&self) -> bool {
        self.needs_h6
    }

    /// True if any node in this DAG uses Compact MME Mode 3.
    pub fn uses_compact_mme(&self) -> bool {
        self.compact.is_some()
    }

    #[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
    pub(crate) fn compact_plan(&self) -> Option<&DagCompactPlan> {
        self.compact.as_ref()
    }

    #[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
    pub(crate) fn stock_mme_wds(&self) -> u32 {
        self.stock_mme_wds
    }

    /// Read back all of these SM word offsets after configuration. The
    /// static programs perform the arms and consume every credit.
    pub fn configuration(&self) -> &[(usize, u32)] {
        &self.configuration
    }

    /// Final short SOB values at pool offsets [MME, TPC], starting at zero.
    pub fn counters(&self) -> [u32; 2] {
        self.counters
    }

    pub fn increments(&self) -> u32 {
        self.dispatches.len() as u32
    }

    pub fn image(&self) -> (Span, &[u8]) {
        (
            self.storage
                .subspan(0, self.image.len() as u64)
                .expect("checked pages"),
            &self.image,
        )
    }

    /// Pass a fresh builder at the current byte PI, live completion counts
    /// [MME, TPC] and CG depth. Reserve one fetch and one CG slot.
    pub fn enqueue(
        &self,
        ccb: Ccb,
        stream: u32,
        cg: Completion,
        counts: [u32; 2],
        depth: u32,
    ) -> Result<Ccb> {
        Self::encode(&self.dispatches, ccb, stream, cg, counts, depth)
    }

    fn encode(
        lists: &[Dispatch],
        mut ccb: Ccb,
        stream: u32,
        cg: Completion,
        counts: [u32; 2],
        depth: u32,
    ) -> Result<Ccb> {
        if !ccb.words.is_empty() || ccb.requires_drain {
            return Err(PacketError::Sync);
        }
        if cg.force_order_inc != 1
            || counts != [4, 24]
            || lists.is_empty()
            || lists.len() >= depth as usize
        {
            return Err(PacketError::Completion);
        }
        for dispatch in lists {
            match dispatch {
                Dispatch::Single(job, dyn_c, st_c) => {
                    ccb.compute_lists_dispatch(stream, cg, &[(*job, *dyn_c, *st_c)])?;
                }
                Dispatch::Fused(pair) | Dispatch::Independent(pair) => {
                    ccb.compute_lists_dispatch(stream, cg, pair)?;
                }
            }
        }
        if (ccb.words.len() * 4).next_multiple_of(ccb.quantum as usize) > RING - 256 {
            return Err(PacketError::Length);
        }
        ccb.requires_drain = true;
        Ok(ccb)
    }

    fn tpc_prefix(&mut self, mut gates: [Vec<u32>; 2]) -> Result<Vec<u32>> {
        let prefix = Self::tpc_relay(&mut gates);
        if !prefix.is_empty() {
            self.page(Group::Mme, &gates.concat(), true, None)?;
        }
        Ok(prefix)
    }

    fn tpc_relay(gates: &mut [Vec<u32>; 2]) -> Vec<u32> {
        if gates[0].is_empty() {
            return vec![];
        }
        // Both CPs consume every predecessor credit before each releases
        // its half of the 24 TPC ranks. All ranks consume one fence.
        for (engine, gate) in gates.iter_mut().enumerate() {
            for i in (engine as u32..Group::Tpc.engines()).step_by(2) {
                gate.extend(sync::message(sync::fence_address(Group::Tpc, i), 1));
            }
        }
        qman_fence3().to_vec()
    }

    fn work(&mut self, op: &Operation, gates: [Vec<u32>; 2]) -> Result<Group> {
        let tiles = match op {
            Operation::Gemm(g) => g.tile_count(),
            Operation::Fp32(g) => g.tile_count(),
            Operation::Reduction(plan) => {
                let offset = self.image.len();
                let bytes = reduction_pages(gates[0].len())? * PAGE;
                let space = self
                    .storage
                    .subspan(offset as u64, bytes as u64)
                    .map_err(|_| PacketError::Length)?;
                let encoded = Train::reduction(space, *plan, &gates)?;
                let (job, d, s) = encoded.dispatch();
                self.image.resize(offset + bytes, 0);
                self.image[offset..offset + encoded.image.len()].copy_from_slice(&encoded.image);
                self.dispatches.push(Dispatch::Single(job, d, s));
                return Ok(Group::Mme);
            }
            Operation::CompactMme(t) => {
                let (job, dyn_c, st_c) = self.stage_train(t, &gates, false)?;
                self.dispatches.push(Dispatch::Single(job, dyn_c, st_c));
                return Ok(Group::Mme);
            }
            Operation::Tpc(t) => {
                let prefix = self.tpc_prefix(gates)?;
                let job = self.stage_tpc_run(&[t], prefix)?;
                self.dispatches.push(Dispatch::Single(job, 1, 1));
                return Ok(Group::Tpc);
            }
        };
        for tile in 0..tiles {
            let job = self.stage_tile(op, tile, &gates)?;
            self.dispatches.push(Dispatch::Single(job, 1, 1));
        }
        Ok(Group::Mme)
    }

    fn stage_tile(&mut self, op: &Operation, tile: u32, gates: &[Vec<u32>; 2]) -> Result<Job> {
        let mut programs = Vec::new();
        for (engine, gate) in gates.iter().enumerate() {
            if tile == 0 {
                programs.extend_from_slice(gate);
            }
            let desc = match op {
                Operation::Gemm(g) => g.descriptor(tile, engine as u32, 0),
                Operation::Fp32(g) => g.descriptor(tile, engine as u32, 0),
                Operation::Tpc(_) | Operation::CompactMme(_) | Operation::Reduction(_) => {
                    unreachable!()
                }
            }
            .map_err(|_| PacketError::Job)?;
            programs.extend(mme_program(desc.words())?);
        }
        self.stage_page(Group::Mme, &programs, true, Some(&mme_context(CMD_COMMIT)))
    }

    fn stage_train(
        &mut self,
        train: &CompactTrain,
        gates: &[Vec<u32>; 2],
        wait_virt_tpc_sob: bool,
    ) -> Result<(Job, u32, u32)> {
        let offset = self.image.len();
        let pages = Train::pages(train.slots() as usize, gates[0].len(), wait_virt_tpc_sob)?;
        let span = self
            .storage
            .subspan(offset as u64, (pages * PAGE) as u64)
            .map_err(|_| PacketError::Length)?;
        let encoded = Train::new_fenced(span, train.plans(), None, gates, wait_virt_tpc_sob)?;
        self.image.resize(offset + pages * PAGE, 0);
        self.image[offset..offset + encoded.image.len()].copy_from_slice(&encoded.image);
        Ok(encoded.dispatch())
    }

    fn stage_page(
        &mut self,
        group: Group,
        words: &[u32],
        paired: bool,
        context: Option<&[u32]>,
    ) -> Result<Job> {
        let offset = self.image.len();
        let span = self
            .storage
            .subspan(offset as u64, PAGE as u64)
            .map_err(|_| PacketError::Length)?;
        if std::mem::size_of_val(words) > CONTEXT {
            return Err(PacketError::Length);
        }
        let base = span.address();
        let bytes = std::mem::size_of_val(words) as u32 / if paired { 2 } else { 1 };
        let job = Job {
            group,
            program: base,
            program_bytes: bytes,
            per_engine: paired,
            context: context.map(|_| base + CONTEXT as u64),
            ecb: (base + ECB as u64) as u32,
            completions: group.expected_completions(),
        };
        job.validate()?;
        let lists = engine::lists(bytes, context.map(|_| group), paired)?;
        self.image.resize(offset + PAGE, 0);
        let page = &mut self.image[offset..];
        chain::write_words(&mut page[..CONTEXT], words)?;
        chain::write_words(&mut page[CONTEXT..ECB], context.unwrap_or_default())?;
        chain::write_words(&mut page[ECB..], &lists)?;
        Ok(job)
    }

    fn page(
        &mut self,
        group: Group,
        words: &[u32],
        paired: bool,
        context: Option<&[u32]>,
    ) -> Result<()> {
        let job = self.stage_page(group, words, paired, context)?;
        self.dispatches.push(Dispatch::Single(job, 1, 1));
        Ok(())
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn serial(
        nodes: &[Node],
        buffers: &[Span],
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
    ) -> Result<(Span, Vec<u8>, Vec<Job>)> {
        let bindings: Vec<_> = kernels
            .iter()
            .map(|&(w, k)| KernelBinding::from_authenticated(w, k))
            .collect();
        let validated = validate::order(nodes, buffers, commands, &bindings, None, None)?;
        let mut plan = Self::empty(commands, validated.needs_h6, None, validated.stock_mme_wds);
        for step in validated.schedule {
            let validate::ScheduleStep::Single(id) = step else {
                return Err(PacketError::Job);
            };
            plan.work(&nodes[id].op, [vec![], vec![]])?;
        }
        let span = plan.image().0;
        let jobs = plan
            .dispatches
            .into_iter()
            .map(|d| match d {
                Dispatch::Single(job, 1, 1) => Ok(job),
                _ => Err(PacketError::Job),
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((span, plan.image, jobs))
    }
}

// Two 736-byte programs per engine plus both 36-byte contexts, rounded
// up to a 256-byte boundary before the dynamic and two static ECB chunks.
fn reduction_pages(gate_words: usize) -> Result<usize> {
    if gate_words > CONTEXT / 8 {
        return Err(PacketError::Length);
    }
    Ok(((4 * 736 + 72 + 8 * gate_words).next_multiple_of(256) + 3 * 256).div_ceil(PAGE))
}

fn build_gates(
    pool: &SyncPool,
    after: &[usize],
    signals: &[(u32, u32)],
    skip: Option<usize>,
) -> Result<[Vec<u32>; 2]> {
    let mut gates = [Vec::new(), Vec::new()];
    let mut armed = Vec::new();
    for &dep in after {
        if skip == Some(dep) {
            continue;
        }
        let (sob, target) = signals[dep];
        // Only identical thresholds within this consumer share a wait.
        // Each fan-out consumer re-arms its own pair of rows.
        if armed.contains(&(sob, target)) {
            continue;
        }
        armed.push((sob, target));
        let plan = pool.monitor_plan(sob, 0, target, Group::Mme, None)?;
        for (engine, gate) in gates.iter_mut().enumerate() {
            gate.extend(pool.arm_message(&plan, engine));
            gate.extend(qman_fence3());
        }
    }
    Ok(gates)
}

fn advance(total: u32, group: Group) -> Result<u32> {
    total
        .checked_add(group.engines())
        .filter(|&n| n <= 0x7fff)
        .ok_or(PacketError::Sync)
}
