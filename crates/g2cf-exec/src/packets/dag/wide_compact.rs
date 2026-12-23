// SPDX-License-Identifier: MIT OR Apache-2.0
//! Overlap at a Compact boundary without moving a single cursor position.
use super::*;
use crate::packets::train::{Lead, MAX_WDS};
use tpc_train::Run;
use validate::ScheduleStep::{self, FusedTpcCompact, Single};

pub(super) enum Overlap<'a> {
    Train {
        compact: usize,
        tpc: Run<'a>,
    },
    Publication {
        product: usize,
        writer: usize,
        compact: usize,
    },
}

impl Overlap<'_> {
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Train { tpc, .. } => 1 + tpc.work.len(),
            Self::Publication { .. } => 2,
        }
    }
}

impl<'a> chains::Grouped<'a> {
    // Check an adjacent topological slice only. Any path between the
    // two sides would contain a direct crossing edge. The extra ordering
    // imposed by route validation is between Compact trains, never across
    // a pair here. Refuse read/read aliases too, including strided banks.
    fn obstruction(&self, a: usize, b: usize) -> Result<Option<PairBlock>> {
        let (_, buffers) = self.fusion.ok_or(PacketError::Job)?;
        if self.nodes[a].after.contains(&b) {
            return Ok(Some(PairBlock::Edge { from: b, to: a }));
        }
        if self.nodes[b].after.contains(&a) {
            return Ok(Some(PairBlock::Edge { from: a, to: b }));
        }
        if !validate::disjoint(&self.nodes[a].op, &self.nodes[b].op, buffers)? {
            return Ok(Some(PairBlock::Overlap { left: a, right: b }));
        }
        Ok(None)
    }

    fn train_pair(
        &self,
        compact: usize,
        steps: &[ScheduleStep],
        tpc: Run<'a>,
        partition: &Partition,
        report: &mut ScheduleReport,
    ) -> Result<Option<Overlap<'a>>> {
        let credits = 2 + u32::from(!tpc.outgoing.is_empty());
        let mut reason = (!partition.fits_group(credits)).then_some(PairBlock::Credits(credits));
        for &step in steps {
            let Single(i) = step else {
                return Err(PacketError::Job);
            };
            if let Some(block) = self.obstruction(compact, i)? {
                reason = Some(block);
                break;
            }
        }
        if let Some(block) = reason {
            report.blocked_compact_pairs.push((compact, block));
            return Ok(None);
        }
        Ok(Some(Overlap::Train { compact, tpc }))
    }

    // Only an unclaimed suffix of an ordinary interval is available.
    // Never split a selected chain, independent pair or TPC train.
    pub(super) fn before_compact(
        &self,
        steps: &[ScheduleStep],
        next: ScheduleStep,
        partition: &Partition,
        report: &mut ScheduleReport,
    ) -> Result<Option<Overlap<'a>>> {
        match next {
            FusedTpcCompact {
                tpc: writer,
                compact,
            } => {
                let [Single(product)] = *steps else {
                    return Ok(None);
                };
                let Operation::CompactMme(train) = &self.nodes[compact].op else {
                    return Err(PacketError::Job);
                };
                let node = &self.nodes[product];
                let slots = train.slots() + 1;
                let arms = node.after.len();
                let releases = if self.nodes[writer].after.is_empty() {
                    0
                } else {
                    12 * 16
                };
                let reason = if validate::stock_counts(&node.op).0 != 1 {
                    Some(PairBlock::Product(product))
                } else if let Some(block) = self.obstruction(product, writer)? {
                    Some(block)
                } else if let Some(block) = self.obstruction(product, compact)? {
                    Some(block)
                } else if slots > MAX_WDS as u32 {
                    Some(PairBlock::Tiles {
                        product,
                        count: slots,
                    })
                } else if 736 + releases + 24 * arms > CONTEXT / 2 {
                    Some(PairBlock::Gates(arms))
                } else if !partition.fits_group(3) {
                    Some(PairBlock::Credits(3))
                } else {
                    None
                };
                if let Some(block) = reason {
                    report.blocked_compact_pairs.push((compact, block));
                    return Ok(None);
                }
                Ok(Some(Overlap::Publication {
                    product,
                    writer,
                    compact,
                }))
            }
            Single(compact) => {
                let Some(tpc) = self.tpc_list(steps) else {
                    return Ok(None);
                };
                if tpc.work.len() != steps.len() {
                    return Ok(None);
                }
                self.train_pair(compact, steps, tpc, partition, report)
            }
        }
    }

    pub(super) fn after_compact(
        &self,
        compact: usize,
        steps: &[ScheduleStep],
        commands: Span,
        partition: &Partition,
        report: &mut ScheduleReport,
    ) -> Result<Option<Overlap<'a>>> {
        let Some(tpc) = self.tpc_list(steps) else {
            return Ok(None);
        };
        if self.independent(steps, commands, partition).is_some() {
            let Single(id) = steps[0] else {
                return Err(PacketError::Job);
            };
            report
                .blocked_compact_pairs
                .push((compact, PairBlock::Occupied(id)));
            return Ok(None);
        }
        self.train_pair(compact, &steps[..tpc.work.len()], tpc, partition, report)
    }
}

impl Dag {
    pub(super) fn stage_overlap(
        &mut self,
        g: &chains::Grouped<'_>,
        pair: Overlap<'_>,
        pool: &SyncPool,
        signals: &mut Signals,
        partition: &mut Partition,
    ) -> Result<(usize, WorkKind)> {
        if !g.wide() || !signals.combined() || self.compact.is_none() {
            return Err(PacketError::Sync);
        }
        match pair {
            Overlap::Train { compact, mut tpc } => {
                let node = &g.nodes[compact];
                let Operation::CompactMme(train) = &node.op else {
                    return Err(PacketError::Job);
                };
                // The stock relay runs ahead of the first matrix descriptor
                // on both CPs. Only its releases require matching TPC fences.
                let mut gates = signals.gates(pool, Group::Tpc, &tpc.incoming, None)?;
                let prefix = Self::tpc_fence(&gates);
                let own = signals.gates(pool, Group::Mme, &node.after, None)?;
                for (cp, wait) in gates.iter_mut().zip(own) {
                    cp.extend(wait);
                }
                let matrix = self.stage_train(train, &gates, false)?;
                let t = self.stage_tpc_run(&tpc.work, prefix)?;
                self.dispatches
                    .push(Dispatch::Independent([matrix, (t, 1, 1)]));
                self.route_signals(pool, signals, compact, None, None)?;
                self.flush_group(pool, Group::Tpc, &mut tpc.outgoing, signals)?;
                partition.boundary(self, train.slots())?;
                Ok((compact, WorkKind::IndependentCompact { compact }))
            }
            Overlap::Publication {
                product,
                writer,
                compact,
            } => {
                let lead = &g.nodes[product];
                let publish = &g.nodes[writer];
                let node = &g.nodes[compact];
                let (Operation::Tpc(launch), Operation::CompactMme(train)) =
                    (&publish.op, &node.op)
                else {
                    return Err(PacketError::Job);
                };
                let mut gates = signals.gates(pool, Group::Tpc, &publish.after, None)?;
                let t = self.stage_tpc_run(&[launch], Self::tpc_fence(&gates))?;
                let own = signals.gates(pool, Group::Mme, &lead.after, None)?;
                for (cp, wait) in gates.iter_mut().zip(own) {
                    cp.extend(wait);
                }
                let routed = signals.gates(pool, Group::Mme, &node.after, Some(writer))?;
                let descriptor = |engine| {
                    match &lead.op {
                        Operation::Gemm(g) => g.descriptor(0, engine, 0),
                        Operation::Fp32(g) => g.descriptor(0, engine, 0),
                        _ => return Err(PacketError::Job),
                    }
                    .map(|d| *d.words())
                    .map_err(|_| PacketError::Job)
                };
                let prefix = Lead {
                    gates: &gates,
                    descriptors: [descriptor(0)?, descriptor(1)?],
                };
                let offset = self.image.len();
                let remaining = self
                    .storage
                    .bytes()
                    .checked_sub(offset as u64)
                    .ok_or(PacketError::CommandSpace)?;
                let span = self
                    .storage
                    .subspan(offset as u64, remaining)
                    .map_err(|_| PacketError::CommandSpace)?;
                let list = Train::prefixed(span, train.plans(), &routed, &prefix)?;
                let bytes = list.image.len().next_multiple_of(PAGE);
                if bytes as u64 > remaining {
                    return Err(PacketError::CommandSpace);
                }
                self.image.extend_from_slice(&list.image);
                self.image.resize(offset + bytes, 0);
                self.issued_mme_wds = self
                    .issued_mme_wds
                    .checked_add(1 + train.slots())
                    .ok_or(PacketError::Length)?;
                self.dispatches
                    .push(Dispatch::Prefixed([(t, 1, 1), list.dispatch()]));
                self.route_signals(pool, signals, compact, Some(writer), Some(product))?;
                partition.stock(&lead.op);
                partition.boundary(self, train.slots())?;
                Ok((compact, WorkKind::PublicationWithProduct { product }))
            }
        }
    }
}
