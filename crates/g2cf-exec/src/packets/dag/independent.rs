// SPDX-License-Identifier: MIT OR Apache-2.0
//! Adjacent stock MME / TPC work with no path between the two lists.
use super::*;
use tpc_train::Run;
use validate::ScheduleStep::{self, Single};

pub(super) struct Pair<'a> {
    products: Vec<usize>,
    wds: u32,
    tpc: Run<'a>,
}

impl Pair<'_> {
    pub(super) fn len(&self) -> usize {
        self.tpc.work.len() + self.products.len()
    }

    pub(super) fn kind(&self, g: &chains::Grouped<'_>) -> WorkKind {
        let product = self.products[0];
        if matches!(g.nodes[product].op, Operation::Reduction(_)) {
            WorkKind::IndependentReduction { product }
        } else if self.wds > 1 {
            WorkKind::IndependentRun {
                first_product: product,
                products: self.products.len(),
                descriptors: self.wds,
            }
        } else {
            WorkKind::Independent { product }
        }
    }
}

impl<'a> chains::Grouped<'a> {
    pub(super) fn wide(&self) -> bool {
        matches!(
            self.fusion,
            Some((
                Fusion::WidePairs | Fusion::LongRuns | Fusion::ShortPrograms,
                _
            ))
        )
    }

    pub(super) fn long_runs(&self) -> bool {
        matches!(
            self.fusion,
            Some((Fusion::LongRuns | Fusion::ShortPrograms, _))
        )
    }

    pub(super) fn independent(
        &self,
        schedule: &[ScheduleStep],
        commands: Span,
        partition: &Partition,
    ) -> Option<Pair<'a>> {
        let (
            Fusion::Independent
            | Fusion::FastSync
            | Fusion::WidePairs
            | Fusion::LongRuns
            | Fusion::ShortPrograms,
            _,
        ) = self.fusion?
        else {
            return None;
        };
        let &[Single(first), Single(_), ..] = schedule else {
            return None;
        };
        if matches!(
            self.nodes[first].op,
            Operation::ExternalSignal(_) | Operation::ExternalWait(_)
        ) {
            return None;
        }
        let mme_first = !matches!(self.nodes[first].op, Operation::Tpc(_));
        let limit = if self.wide() { Train::STOCK_LIMIT } else { 1 };
        let start = if mme_first {
            // A matrix prefix is eligible only as a whole. Never skip a
            // product in order to reach a TPC further down the schedule.
            schedule.iter().take(limit + 1).position(
                |s| matches!(*s, Single(i) if matches!(self.nodes[i].op, Operation::Tpc(_))),
            )?
        } else {
            0
        };
        let tail = &schedule[start..];
        let tpc = self.tpc_list(tail)?;
        let steps = &tail[..tpc.work.len()];
        let matrices = if mme_first {
            &schedule[..start]
        } else {
            &tail[tpc.work.len()..]
        };
        let &Single(mme) = matrices.first()? else {
            return None;
        };
        let mut products = Vec::new();
        let mut wds = 0;
        for (i, &step) in matrices.iter().take(limit).enumerate() {
            let Single(id) = step else {
                break;
            };
            // Identical predecessor sets make all entries independent
            // by acyclicity. Check in caller order to keep one exact
            // two-CP prefix. Never absorb a selected chain's producer.
            if self.nodes[id].after != self.nodes[mme].after
                || (!mme_first && self.candidate(&matrices[i..], commands).is_some())
                || self.check_pair(id, &tpc, steps, partition).is_err()
            {
                break;
            }
            let op = &self.nodes[id].op;
            let reduction = matches!(op, Operation::Reduction(_));
            let count = validate::stock_counts(op).0;
            if (reduction && i != 0) || wds + count > Train::STOCK_LIMIT as u32 {
                break;
            }
            products.push(id);
            wds += count;
            if reduction {
                break;
            }
        }
        if products.is_empty() || (mme_first && products.len() != start) {
            return None;
        }
        Some(Pair { products, wds, tpc })
    }

    pub(super) fn tpc_list(&self, tail: &[ScheduleStep]) -> Option<Run<'a>> {
        let &Single(id) = tail.first()? else {
            return None;
        };
        let Operation::Tpc(launch) = &self.nodes[id].op else {
            return None;
        };
        Some(self.tpc_run(tail).unwrap_or_else(|| Run {
            work: vec![launch],
            incoming: self.nodes[id].after.clone(),
            outgoing: if self.consumers[id] == 0 {
                vec![]
            } else {
                vec![id]
            },
        }))
    }

    pub(super) fn check_pair(
        &self,
        mme: usize,
        tpc: &Run<'_>,
        steps: &[ScheduleStep],
        partition: &Partition,
    ) -> std::result::Result<(), PairBlock> {
        let product = &self.nodes[mme];
        let tiles = match &product.op {
            Operation::Gemm(g) => g.tile_count(),
            Operation::Fp32(g) => g.tile_count(),
            Operation::Reduction(_) if self.wide() => 2,
            _ => return Err(PairBlock::Product(mme)),
        };
        if tiles > Train::STOCK_LIMIT as u32 && self.wide() {
            return Err(PairBlock::Tiles {
                product: mme,
                count: tiles,
            });
        }
        if tiles != 1 && !self.wide() {
            return Err(PairBlock::Product(mme));
        }
        // In a consecutive topological slice, any path between lists
        // must cross a direct edge. Include the far end of a train.
        if tpc.incoming.contains(&mme) {
            for &step in steps {
                let Single(to) = step else {
                    continue;
                };
                if self.nodes[to].after.contains(&mme) {
                    return Err(PairBlock::Edge { from: mme, to });
                }
            }
            return Err(PairBlock::NoProduct);
        }
        if let Some(&from) = product.after.iter().find(|&&d| steps.contains(&Single(d))) {
            return Err(PairBlock::Edge { from, to: mme });
        }
        // Two equal programs share the first 3072 bytes. Each CP needs
        // 736 bytes for the descriptor, 24 per gate, and (when gated)
        // twelve 16-byte TPC releases. Count before any deduplication.
        let releases = if tpc.incoming.is_empty() { 0 } else { 12 * 16 };
        // Wide pairs always use FastSync. Their TPC prefix releases
        // the ranks from a fenced MME list and never arms a monitor.
        // Count every matrix input, including mandatory MME proofs.
        let arms = product.after.len() + if self.wide() { 0 } else { tpc.incoming.len() };
        if 736 + releases + 24 * arms > CONTEXT / 2 {
            return Err(PairBlock::Gates(arms));
        }
        let credits = 1 + u32::from(!tpc.outgoing.is_empty()) + u32::from(self.consumers[mme] != 0);
        if !partition.fits_group(credits) {
            return Err(PairBlock::Credits(credits));
        }
        Ok(())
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
        Pair {
            mut products,
            wds,
            mut tpc,
        }: Pair<'_>,
        pool: &SyncPool,
        signals: &mut Signals,
        partition: &mut Partition,
    ) -> Result<()> {
        let product = &plan.nodes[products[0]];
        // Release the TPC ranks before the product's own waits. Only the
        // release part of this prefix creates a matching TPC fence.
        let mut gates = signals.gates(pool, Group::Tpc, &tpc.incoming, None)?;
        let prefix = Self::tpc_fence(&gates);
        let product_gates = signals.gates(pool, Group::Mme, &product.after, None)?;
        for (cp, own) in gates.iter_mut().zip(product_gates) {
            cp.extend(own);
        }
        let m = match product.op {
            Operation::Reduction(reduce) => self.stage_reduction(reduce, &gates)?,
            _ if wds == 1 => (self.stage_tile(&product.op, 0, &gates)?, 1, 1),
            _ => self.stage_stock_run(plan.nodes, &products, &gates)?,
        };
        let t = self.stage_tpc_run(&tpc.work, prefix)?;
        // Neither WD list waits on its peer. Signals still follow their
        // own producer's B2B fence.
        self.dispatches.push(Dispatch::Independent([m, (t, 1, 1)]));
        for &id in &products {
            partition.stock(&plan.nodes[id].op);
        }
        products.retain(|&id| plan.consumers[id] != 0);
        self.flush_group(pool, Group::Mme, &mut products, signals)?;
        self.flush_group(pool, Group::Tpc, &mut tpc.outgoing, signals)?;
        partition.boundary(self, 0)
    }
}
