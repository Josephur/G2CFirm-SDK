// SPDX-License-Identifier: MIT OR Apache-2.0
//! Opt-in scheduling of already validated work. A report refers to the
//! caller's node indices throughout, even for a non-topological input.
use super::*;
use validate::ScheduleStep::{self, FusedTpcCompact, Single};

mod reorder;

/// Why a three-node MME → TPC → MME chain was not selected.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChainBlock {
    /// The TPC is already committed to a route publication fence.
    Publication,
    /// The TPC needs exactly one incoming edge.
    Inputs(usize),
    /// This producer has a different number of consumers than one.
    Consumers { node: usize, count: usize },
    /// The final product has an additional predecessor.
    Join(usize),
    /// Both products must be single-tile Gemm operations.
    Product(usize),
    /// The first product's monitor prefix would not fit.
    Gates(usize),
    /// The views do not form two complete compatible matrix edges.
    Views,
    /// A Compact boundary separates the operations.
    Boundary,
    /// A product belongs to another selected chain.
    Overlap(usize),
}

/// Why the planner could not pair a TPC list with nearby matrix work.
/// A witness names one specific obstruction, not a global optimality proof.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PairBlock {
    /// No available product in the local search interval.
    NoProduct,
    /// The product cannot participate in this policy.
    Product(usize),
    /// The whole product must fit in a single work list.
    Tiles { product: usize, count: u32 },
    /// A control or data edge must be respected.
    Edge { from: usize, to: usize },
    /// Compact pairing requires disjoint views even for two readers.
    Overlap { left: usize, right: usize },
    /// A neighboring node is already in a different checked dispatch.
    Occupied(usize),
    /// The combined relay and monitor programs would exceed the page.
    Gates(usize),
    /// The complete pair and its signals cannot fit a single window.
    Credits(u32),
}

/// Work that shares a dispatch. Signals and relay commands are not nodes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WorkKind {
    /// One ordinary product, reduction or Compact train.
    Matrix,
    /// Consecutive stock products behind a single checked pair of CP waits.
    MatrixRun,
    /// One TPC launch or a train, without a paired product.
    Tpc(PairBlock),
    /// An ordered matrix, TPC and matrix triple.
    Chain,
    /// One product and a dependent TPC. A fenced signal and the first
    /// reader's two CP waits order the remaining reads in this group.
    MatrixToTpc { first_reader: usize },
    /// An independent product and one or more TPC launches.
    Independent { product: usize },
    /// A two-part reduction and a separate TPC list. Neither part
    /// signals a consumer until the reduction has stored its result.
    IndependentReduction { product: usize },
    /// Matrix work in one multi-WD list alongside a separate TPC list.
    /// Includes a multi-tile product or multiple independent products.
    IndependentRun {
        first_product: usize,
        products: usize,
        descriptors: u32,
    },
    /// A full Compact train with a separate, disjoint TPC list.
    IndependentCompact { compact: usize },
    /// A TPC publisher followed by its fenced Compact train.
    Publication,
    /// A pass-through matrix WD alongside a TPC publisher. The first
    /// routed WD still waits for the publisher within this dispatch.
    PublicationWithProduct { product: usize },
}

/// One or more original nodes scheduled as a unit. A multi-tile matrix
/// can itself require multiple hardware submissions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WorkGroup {
    pub kind: WorkKind,
    pub nodes: Vec<usize>,
}

/// Preparation-only diagnostics. No device addresses or profiling packets.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ScheduleReport {
    /// Original topological order after contracting route publications.
    pub validated_order: Vec<usize>,
    /// Work groups in issue order. Members of independent pairs may overlap.
    pub groups: Vec<WorkGroup>,
    /// Every TPC that did not form a chain, by input index and reason.
    pub blocked_chains: Vec<(usize, ChainBlock)>,
    /// Extended chains whose additional dependencies use real signals.
    pub branches: Vec<Branch>,
    /// Local obstructions to a Compact overlap, by train index. Both
    /// sides of a train can have a reason. Only used by wide pairing.
    pub blocked_compact_pairs: Vec<(usize, PairBlock)>,
}

impl ScheduleReport {
    /// The selected order, in terms of the original node indices.
    pub fn order(&self) -> impl Iterator<Item = usize> + '_ {
        self.groups.iter().flat_map(|g| g.nodes.iter().copied())
    }

    pub(super) fn unpaired_compact(&mut self, compact: usize) {
        if self
            .blocked_compact_pairs
            .last()
            .is_none_or(|&(i, _)| i != compact)
        {
            let reason = self
                .groups
                .last()
                .filter(|g| g.nodes.len() > 1)
                .and_then(|g| g.nodes.last())
                .map_or(PairBlock::NoProduct, |&i| PairBlock::Occupied(i));
            self.blocked_compact_pairs.push((compact, reason));
        }
    }

    pub(super) fn record_overlap(
        &mut self,
        steps: &[ScheduleStep],
        compact: usize,
        kind: WorkKind,
    ) {
        // A blocked left neighbor does not matter if the right side fits.
        while self
            .blocked_compact_pairs
            .last()
            .is_some_and(|&(i, _)| i == compact)
        {
            self.blocked_compact_pairs.pop();
        }
        self.record(steps, kind);
    }

    pub(super) fn record(&mut self, steps: &[ScheduleStep], kind: WorkKind) {
        self.groups.push(WorkGroup {
            kind,
            nodes: ids(steps).collect(),
        });
    }
}

pub(super) fn ids(steps: &[ScheduleStep]) -> impl Iterator<Item = usize> + '_ {
    steps.iter().flat_map(|step| {
        match *step {
            Single(id) => [Some(id), None],
            FusedTpcCompact { tpc, compact } => [Some(tpc), Some(compact)],
        }
        .into_iter()
        .flatten()
    })
}

impl Dag {
    /// Opt in to reordering independent stock operations before encoding.
    /// Uses the same checked inputs as [Self::new_independent]. Inspect
    /// [Self::schedule_report] to see the chosen groups and blocked matches.
    pub fn new_planned(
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
                policy: Fusion::Planned,
            },
        )
    }

    /// Add the checked same-engine fence and cross-engine signal
    /// optimizations of [Self::new_fast_sync] after [Self::new_planned]
    /// selects the final order. Uses the same external stock pools.
    pub fn new_planned_fast_sync(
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
                policy: Fusion::PlannedFastSync,
            },
        )
    }

    /// Extend [Self::new_planned_fast_sync] with independent TPC pairing
    /// for two-part reductions and lists of up to eight matrix activations.
    /// Needs the same verified stock pools and exclusive ownership.
    pub fn new_wide_pairs(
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
                policy: Fusion::WidePairs,
            },
        )
    }

    /// Present only for the opt-in planner.
    pub fn schedule_report(&self) -> Option<&ScheduleReport> {
        self.report.as_deref()
    }
}

pub(super) fn plan(
    grouped: &chains::Grouped<'_>,
    schedule: &mut [ScheduleStep],
    commands: Span,
    partition: &Partition,
) -> Result<Box<ScheduleReport>> {
    let mut report = Box::new(ScheduleReport {
        validated_order: ids(schedule).collect(),
        ..Default::default()
    });
    let before = schedule.to_vec();
    reorder::schedule(grouped, schedule, commands, partition, &mut report)?;
    verify(grouped.nodes, &before, schedule)?;
    Ok(report)
}

// Independent of the reorder algorithm. Every unit stays in its stock
// interval, every route pair remains atomic, TPC code/cache order is
// unchanged, and every original edge still goes forward.
fn verify(nodes: &[Node], before: &[ScheduleStep], after: &[ScheduleStep]) -> Result<()> {
    let tpc = |i: &usize| matches!(nodes[*i].op, Operation::Tpc(_));
    if before.len() != after.len()
        || ids(before).chain(ids(after)).any(|i| i >= nodes.len())
        || !ids(before).filter(tpc).eq(ids(after).filter(tpc))
    {
        return Err(PacketError::Job);
    }
    let mut regions = vec![0; nodes.len()];
    let mut region = 0;
    for (i, &step) in before.iter().enumerate() {
        match step {
            Single(id) if !matches!(nodes[id].op, Operation::CompactMme(_)) => regions[id] = region,
            _ if after[i] == step => region += 1,
            _ => return Err(PacketError::Sync),
        }
    }
    if region != 0 && before.last() != after.last() {
        return Err(PacketError::Sync);
    }
    region = 0;
    let mut seen = vec![false; nodes.len()];
    for &step in after {
        match step {
            Single(id) if !matches!(nodes[id].op, Operation::CompactMme(_)) => {
                if regions[id] != region {
                    return Err(PacketError::Sync);
                }
            }
            _ => region += 1,
        }
        for id in ids(std::slice::from_ref(&step)) {
            if seen[id] || nodes[id].after.iter().any(|&dep| !seen[dep]) {
                return Err(PacketError::Job);
            }
            seen[id] = true;
        }
    }
    if !seen.iter().all(|&done| done) {
        return Err(PacketError::Job);
    }
    Ok(())
}

impl ScheduleReport {
    // Only report the adjacent products still available to this list. A
    // protected chain (or a product already paired) isn't a free neighbor.
    pub(super) fn record_tpc(
        &mut self,
        grouped: &chains::Grouped<'_>,
        steps: &[ScheduleStep],
        commands: Span,
        partition: &Partition,
    ) -> Result<()> {
        let run = grouped.tpc_list(steps).ok_or(PacketError::Job)?;
        let (here, rest) = steps.split_at(run.work.len());
        let left = self.groups.last().and_then(|g| match g.nodes.as_slice() {
            [id] if g.kind == WorkKind::Matrix
                && !matches!(grouped.nodes[*id].op, Operation::CompactMme(_)) =>
            {
                Some(*id)
            }
            _ => None,
        });
        let right = match rest.first() {
            Some(Single(id))
                if !matches!(grouped.nodes[*id].op, Operation::Tpc(_))
                    && grouped.candidate(rest, commands).is_none() =>
            {
                Some(*id)
            }
            _ => None,
        };
        let mut reason = PairBlock::NoProduct;
        for product in left.into_iter().chain(right) {
            reason = grouped
                .check_pair(product, &run, here, partition)
                .err()
                .ok_or(PacketError::Job)?;
            if matches!(reason, PairBlock::Edge { .. }) {
                break;
            }
        }
        self.record(here, WorkKind::Tpc(reason));
        Ok(())
    }

    pub(super) fn verify(&self, schedule: &[ScheduleStep], nodes: &[Node]) -> Result<()> {
        if !self.order().eq(ids(schedule)) {
            return Err(PacketError::Job);
        }
        let mut accounted = vec![false; nodes.len()];
        for tpc in self.blocked_chains.iter().map(|&(id, _)| id).chain(
            self.groups
                .iter()
                .filter(|g| matches!(g.kind, WorkKind::Chain | WorkKind::MatrixToTpc { .. }))
                .map(|g| g.nodes[1]),
        ) {
            if std::mem::replace(&mut accounted[tpc], true) {
                return Err(PacketError::Job);
            }
        }
        if !accounted
            .into_iter()
            .eq(nodes.iter().map(|n| matches!(n.op, Operation::Tpc(_))))
        {
            return Err(PacketError::Job);
        }
        Ok(())
    }
}
