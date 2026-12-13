// SPDX-License-Identifier: MIT OR Apache-2.0
//! Adjacent stock MME / TPC work with no path between the two lists.
use super::*;
use tpc_train::Run;
use validate::ScheduleStep::{self, Single};

pub(super) struct Pair<'a> {
    mme: usize,
    tpc: Run<'a>,
}

impl Pair<'_> {
    pub(super) fn len(&self) -> usize {
        self.tpc.work.len() + 1
    }
}

impl<'a> chains::Grouped<'a> {
    pub(super) fn independent(
        &self,
        schedule: &[ScheduleStep],
        commands: Span,
        partition: &Partition,
    ) -> Option<Pair<'a>> {
        let (Fusion::Independent, _) = self.fusion? else {
            return None;
        };
        let &[Single(first), Single(_), ..] = schedule else {
            return None;
        };
        let mme_first = !matches!(self.nodes[first].op, Operation::Tpc(_));
        let tail = &schedule[usize::from(mme_first)..];
        let &Single(id) = tail.first()? else {
            return None;
        };
        let Operation::Tpc(launch) = &self.nodes[id].op else {
            return None;
        };
        let tpc = self.tpc_run(tail).unwrap_or_else(|| Run {
            work: vec![launch],
            incoming: self.nodes[id].after.clone(),
            outgoing: if self.consumers[id] == 0 {
                vec![]
            } else {
                vec![id]
            },
        });
        let mme = if mme_first {
            first
        } else {
            let rest = &tail[tpc.work.len()..];
            let &Single(mme) = rest.first()? else {
                return None;
            };
            // Never consume the first product of an eligible chain.
            if self.candidate(rest, commands).is_some() {
                return None;
            }
            mme
        };
        let product = &self.nodes[mme];
        let tiles = match &product.op {
            Operation::Gemm(g) => g.tile_count(),
            Operation::Fp32(g) => g.tile_count(),
            _ => return None,
        };
        // These are consecutive steps of a validated topological order.
        // Any path between the lists must cross a direct edge inside this
        // slice. Include every WD and control edge, even at the far end of
        // a train. The validator has already rejected unordered memory use.
        if tiles != 1
            || tpc.incoming.contains(&mme)
            || product
                .after
                .iter()
                .any(|&d| tail[..tpc.work.len()].contains(&Single(d)))
        {
            return None;
        }
        // Two equal programs share the first 3072 bytes. Each CP needs
        // 736 bytes for the descriptor, 24 per gate, and (when gated)
        // twelve 16-byte TPC releases. Count before any deduplication.
        let releases = if tpc.incoming.is_empty() { 0 } else { 12 * 16 };
        if 736 + releases + 24 * (tpc.incoming.len() + product.after.len()) > CONTEXT / 2 {
            return None;
        }
        let credits = 1 + u32::from(!tpc.outgoing.is_empty()) + u32::from(self.consumers[mme] != 0);
        partition.fits_group(credits).then_some(Pair { mme, tpc })
    }
}

impl Dag {
    /// Like [`Self::new_tpc_trains`], also pairing adjacent independent
    /// stock products and TPC lists. Supply the same verified stock pools.
    pub fn new_independent(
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
                policy: Fusion::Independent,
            },
        )
    }

    /// Number of independent MME and TPC work lists sharing a barrier.
    /// Excludes dependent chains, route publications and static relays.
    pub fn independent_pairs(&self) -> usize {
        self.dispatches
            .iter()
            .filter(|d| matches!(d, Dispatch::Independent(_)))
            .count()
    }

    pub(super) fn stage_independent(
        &mut self,
        plan: &chains::Grouped<'_>,
        Pair { mme, mut tpc }: Pair<'_>,
        pool: &SyncPool,
        signals: &mut [(u32, u32)],
        partition: &mut Partition,
    ) -> Result<()> {
        let product = &plan.nodes[mme];
        // Prefix each MME command processor's program with its original
        // relay, followed by its own product gates. Both sets of monitor
        // arms retain their matching fences. Each TPC worker still waits
        // for a release from its assigned CP, even if its work starts first.
        let mut gates = build_gates(pool, &tpc.incoming, signals, None)?;
        let prefix = Self::tpc_relay(&mut gates);
        for (cp, own) in gates
            .iter_mut()
            .zip(build_gates(pool, &product.after, signals, None)?)
        {
            cp.extend(own);
        }
        let m = self.stage_tile(&product.op, 0, &gates)?;
        let t = self.stage_tpc_run(&tpc.work, prefix)?;
        // Neither WD list waits on its peer. Signals still follow their
        // own producer's B2B fence.
        self.dispatches
            .push(Dispatch::Independent([(m, 1, 1), (t, 1, 1)]));
        partition.stock(&product.op);
        if plan.consumers[mme] != 0 {
            self.emit_signal(pool, Group::Mme, mme, signals)?;
        }
        self.flush_group(pool, Group::Tpc, &mut tpc.outgoing, signals)?;
        partition.boundary(self, 0)
    }
}
