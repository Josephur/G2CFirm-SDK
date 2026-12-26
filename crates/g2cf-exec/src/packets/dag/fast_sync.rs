// SPDX-License-Identifier: MIT OR Apache-2.0
//! Lower edges only after validation and matching. Every list uses the stock
//! SM back-to-back fence for all-engine idleness (Tier B, HCL Gaudi 2
//! sched_arc_cmd_alloc_barrier_v2_t). Never assume order between groups.
use super::*;
use validate::ScheduleStep;

impl Dag {
    /// Like [`Self::new_independent`], using the physical list fence for
    /// same-group dependencies and coalescing explicit inter-group waits.
    /// Requires the same verified stock pools, exclusive queues and drain.
    pub fn new_fast_sync(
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
                policy: Fusion::FastSync,
            },
        )
    }
}

/// One per graph, including all Compact windows. Only a fully lowered group
/// can precede another group. Neither cursor survives a new publication plan.
pub(super) struct Signals {
    pub targets: Vec<(u32, u32)>,
    fast: Option<FastSync>,
    packed_contexts: bool,
    routed_sync: bool,
}

struct FastSync {
    // One-based order in each group. A fused step has a member in
    // each group. Node numbers themselves have no ordering significance.
    positions: Vec<(Group, usize)>,
    // Schedule position of the last MME that needs a TPC proof, zero for
    // no use, or MAX for mandatory terminal and join publications.
    last_waiter: Vec<usize>,
    released_mme: usize,
    waited_tpc: u32,
    // Join inputs and TPC results covered by an MME consumer's signal
    // always keep an explicit wait, independent of waited_tpc.
    mandatory_mme: Vec<bool>,
}

impl Signals {
    pub(super) fn new(nodes: &[Node], schedule: &[ScheduleStep], policy: Signaling) -> Self {
        let fast = if let Signaling::Fused {
            table,
            policy:
                Fusion::FastSync
                | Fusion::PlannedFastSync
                | Fusion::WidePairs
                | Fusion::RoutedSync
                | Fusion::LongRuns
                | Fusion::Pipelined
                | Fusion::PipelinedShort
                | Fusion::ReductionPipeline
                | Fusion::LongPipeline
                | Fusion::RoutedPipeline
                | Fusion::MixedPipeline
                | Fusion::ReusedContexts
                | Fusion::ShortPrograms
                | Fusion::EdmaPipeline
                | Fusion::EdmaRetire,
            ..
        } = policy
        {
            Some(FastSync::new(nodes, schedule, table.is_some()))
        } else {
            None
        };
        Self {
            targets: vec![(0, 0); nodes.len()],
            fast,
            routed_sync: matches!(
                policy,
                Signaling::Fused {
                    table: Some(_),
                    policy: Fusion::RoutedSync
                        | Fusion::LongRuns
                        | Fusion::Pipelined
                        | Fusion::PipelinedShort
                        | Fusion::ReductionPipeline
                        | Fusion::LongPipeline
                        | Fusion::RoutedPipeline
                        | Fusion::MixedPipeline
                        | Fusion::ReusedContexts
                        | Fusion::ShortPrograms
                        | Fusion::EdmaPipeline
                        | Fusion::EdmaRetire,
                    ..
                }
            ),
            packed_contexts: matches!(
                policy,
                Signaling::Fused {
                    policy: Fusion::PlannedFastSync
                        | Fusion::WidePairs
                        | Fusion::RoutedSync
                        | Fusion::LongRuns
                        | Fusion::ShortPrograms,
                    ..
                }
            ),
        }
    }

    pub(super) fn combined(&self) -> bool {
        self.fast.is_some() && self.packed_contexts
    }

    pub(super) fn protect_joins(
        &mut self,
        g: &chains::Grouped<'_>,
        schedule: &[ScheduleStep],
        commands: Span,
    ) -> Result<()> {
        let fast = self.fast.as_mut().ok_or(PacketError::Sync)?;
        for i in 0..schedule.len() {
            let Some(extra) = g
                .candidate(&schedule[i..], commands)
                .and_then(|c| c.branch)
                .and_then(|b| b.other_input)
            else {
                continue;
            };
            if fast.positions[extra].0 != Group::Mme || fast.positions[extra].1 > i {
                return Err(PacketError::Sync);
            }
            fast.last_waiter[extra] = usize::MAX;
            fast.mandatory_mme[extra] = true;
        }
        Ok(())
    }

    pub(super) fn share_fork(&mut self, tpc: usize, product: usize) -> Result<()> {
        let proof = self.targets[product];
        if proof.0 != Group::Mme as u32
            || !(1..=0x7fff).contains(&proof.1)
            || self.targets[tpc].1 != 0
        {
            return Err(PacketError::Sync);
        }
        if let Some(fast) = &mut self.fast {
            let (group, pos) = fast.positions[tpc];
            if group != Group::Tpc || fast.positions[product] != (Group::Mme, pos + 1) {
                return Err(PacketError::Sync);
            }
            fast.mandatory_mme[tpc] = true;
        }
        self.targets[tpc] = proof;
        Ok(())
    }

    pub(super) fn publish(&self, id: usize) -> bool {
        self.fast.as_ref().is_none_or(|f| f.last_waiter[id] != 0)
    }

    // A virtual wait inside a pipeline batch does not read a static SOB.
    // A subsequent TPC reader is already behind the TPC list fence.
    pub(super) fn publish_after(&self, id: usize, last: usize) -> bool {
        self.fast
            .as_ref()
            .is_none_or(|f| f.last_waiter[id] > f.positions[last].1)
    }

    // Preview the relay without consuming it. A rejected prefix must not
    // advance released_mme or waited_tpc.
    pub(super) fn needs_tpc_relay(&self, after: &[usize]) -> bool {
        self.fast
            .as_ref()
            .is_none_or(|f| f.next_release(after).is_some())
    }

    // Returns both CP programs. For TPC work a nonempty pair always
    // contains all 24 releases, including when embedded in a paired WD.
    pub(super) fn gates(
        &mut self,
        pool: &SyncPool,
        consumer: Group,
        after: &[usize],
        skip: Option<usize>,
    ) -> Result<[Vec<u32>; 2]> {
        let mut gates = if let Some(fast) = &mut self.fast {
            if consumer == Group::Mme {
                return fast.mme_gates(pool, after, &self.targets, skip);
            }
            // TPC-to-TPC edges use virtual waits inside a train and
            // the physical fence between lists. An earlier release to
            // *every* rank covers that MME position in later TPC lists.
            // An eDMA may complete later than any MME/TPC list fence.
            // Wait for the newest copy on both relay CPs before the
            // existing all-rank TPC release. Never borrow an MME proof.
            let release = fast.next_release(after);
            let copy = fast.latest(after, Group::Edma, None);
            if release.is_none() && copy.is_none() {
                return Ok([vec![], vec![]]);
            }
            if let Some(newest) = release {
                fast.released_mme = newest;
            }
            build_gates(pool, copy.as_slice(), &self.targets, None)?
        } else {
            let gates = build_gates(pool, after, &self.targets, skip)?;
            if consumer == Group::Mme || gates[0].is_empty() {
                return Ok(gates);
            }
            gates
        };
        for (engine, gate) in gates.iter_mut().enumerate() {
            for i in (engine as u32..Group::Tpc.engines()).step_by(2) {
                gate.extend(sync::message(sync::fence_address(Group::Tpc, i), 1));
            }
        }
        Ok(gates)
    }
}

impl FastSync {
    fn new(nodes: &[Node], schedule: &[ScheduleStep], compact: bool) -> Self {
        let mut plan = Self {
            positions: vec![(Group::Tpc, 0); nodes.len()],
            last_waiter: vec![0; nodes.len()],
            released_mme: 0,
            waited_tpc: 0,
            mandatory_mme: vec![false; nodes.len()],
        };
        let mut last_mme = None;
        for (pos, &step) in schedule.iter().enumerate() {
            let (id, skip) = match step {
                ScheduleStep::Single(i) if matches!(nodes[i].op, Operation::Tpc(_)) => {
                    plan.positions[i] = (Group::Tpc, pos + 1);
                    continue;
                }
                ScheduleStep::Single(i) if matches!(nodes[i].op, Operation::Edma(_)) => {
                    plan.positions[i] = (Group::Edma, pos + 1);
                    // A copy arms its five monitors against actual signals.
                    for &dep in &nodes[i].after {
                        plan.last_waiter[dep] = usize::MAX;
                    }
                    continue;
                }
                ScheduleStep::Single(i) => (i, None),
                ScheduleStep::FusedTpcCompact { tpc, compact } => {
                    plan.positions[tpc] = (Group::Tpc, pos + 1);
                    (compact, Some(tpc))
                }
            };
            plan.positions[id] = (Group::Mme, pos + 1);
            last_mme = Some(id);
            if matches!(nodes[id].op, Operation::ExternalSignal(_) | Operation::ExternalWait(_)) {
                // Static exchange pages re-arm both CPs on every direct
                // predecessor. They can share one page, so neither the next
                // list fence nor a virtual WD wait can stand in for a target.
                for &dep in &nodes[id].after {
                    plan.last_waiter[dep] = usize::MAX;
                }
            }
            // A signal after the last required TPC list covers the earlier
            // ones too. Keep a producer if *any* consumer needs it.
            if let Some(dep) = plan.latest(&nodes[id].after, Group::Tpc, skip) {
                plan.last_waiter[dep] = plan.last_waiter[dep].max(pos + 1);
            }
        }
        // A trailing copy publishes its own five receipts. It cannot
        // provide the terminal Compact fence for a compute list.
        if compact {
            if let Some(&step) = schedule.last() {
                let last = match step {
                    ScheduleStep::Single(id) if plan.positions[id].0 == Group::Edma => {
                        last_mme.unwrap_or(id)
                    }
                    ScheduleStep::Single(id) => id,
                    ScheduleStep::FusedTpcCompact { compact, .. } => compact,
                };
                plan.last_waiter[last] = usize::MAX;
            }
        }
        plan
    }

    fn latest(&self, after: &[usize], producer: Group, skip: Option<usize>) -> Option<usize> {
        after
            .iter()
            .copied()
            .filter(|&id| skip != Some(id) && self.positions[id].0 == producer)
            .max_by_key(|&id| self.positions[id].1)
    }

    fn next_release(&self, after: &[usize]) -> Option<usize> {
        self.latest(after, Group::Mme, None)
            .map(|i| self.positions[i].1)
            .filter(|&pos| pos > self.released_mme)
    }

    fn mme_gates(
        &mut self,
        pool: &SyncPool,
        after: &[usize],
        targets: &[(u32, u32)],
        skip: Option<usize>,
    ) -> Result<[Vec<u32>; 2]> {
        // MME-to-MME edges stay behind the physical list fence. The
        // fused route writer retains its virtual wait on both ARCs.
        // All other cross-group edges require a real TPC signal. Each
        // successive signal follows the entire preceding TPC group,
        // hence waiting for the greatest target covers every smaller one.
        let mut armed = Vec::new();
        // One short SOB counts all five completions. As for TPC, a later
        // copy is behind the group's physical list fence.
        if let Some(copy) = self.latest(after, Group::Edma, skip) {
            armed.push(copy);
        }
        let mut latest = None;
        for &id in after {
            if Some(id) == skip {
                continue;
            }
            let (group, pos) = self.positions[id];
            if self.mandatory_mme[id] {
                let (sob, target) = targets[id];
                if sob != Group::Mme as u32 || !(1..=0x7fff).contains(&target) {
                    return Err(PacketError::Sync);
                }
                armed.push(id);
            } else if group == Group::Tpc && latest.is_none_or(|(_, previous)| pos > previous) {
                latest = Some((id, pos));
            }
        }
        if let Some((dep, _)) = latest {
            let (sob, target) = targets[dep];
            if sob != Group::Tpc as u32 || !(1..=0x7fff).contains(&target) {
                return Err(PacketError::Sync);
            }
            // Prior waits execute on both CPs. This threshold belongs
            // exclusively to the TPC SOB. Never coalesce an MME proof.
            if target > self.waited_tpc {
                armed.push(dep);
                self.waited_tpc = target;
            }
        }
        build_gates(pool, &armed, targets, None)
    }
}

impl Dag {
    // The routed list and its publisher are already joined by a virtual
    // wait. A separate TPC target is needed only by readers outside that
    // barrier. Ordinary MME successors run behind the physical list fence,
    // and a TPC consumer still gets 24 releases from the MME group. Retain
    // the full legacy sequence for reset-on-ECB graphs and every other
    // policy. Never equate targets from different groups.
    pub(super) fn route_signals(
        &mut self,
        pool: &SyncPool,
        signals: &mut Signals,
        compact: usize,
        writer: Option<usize>,
        lead: Option<usize>,
    ) -> Result<()> {
        let reset = self
            .compact
            .as_ref()
            .ok_or(PacketError::Sync)?
            .resets_wd_seq;
        let all = !signals.routed_sync || reset;
        if let Some(id) = writer.filter(|&i| all || signals.publish(i)) {
            self.emit_signal(pool, Group::Tpc, id, &mut signals.targets)?;
        }
        if all || signals.publish(compact) || lead.is_some_and(|i| signals.publish(i)) {
            self.emit_signal(pool, Group::Mme, compact, &mut signals.targets)?;
            if let Some(id) = lead {
                signals.targets[id] = signals.targets[compact];
            }
        }
        Ok(())
    }
}
