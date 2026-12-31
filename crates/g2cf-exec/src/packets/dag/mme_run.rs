// SPDX-License-Identifier: MIT OR Apache-2.0
//! Group adjacent, independent matrix consumers of the same completion.
use super::*;
use crate::packets::train::MAX_WDS;
use validate::ScheduleStep::{self, Single};

fn ordinary_tiles(op: &Operation) -> Option<usize> {
    match op {
        Operation::Gemm(g) => Some(g.tile_count() as usize),
        Operation::Fp32(g) => Some(g.tile_count() as usize),
        Operation::DenseF32(_)
        | Operation::Edma(_)
        | Operation::Reduction(_)
        | Operation::Tpc(_)
        | Operation::CompactMme(_)
        | Operation::ExternalSignal(_)
        | Operation::ExternalWait(_) => None,
    }
}

// validate::order already rejects duplicate edges in node.after. Under
// LongRuns, equal lengths plus membership check exact set equality.
fn same_predecessors(permuted: bool, a: &[usize], b: &[usize]) -> bool {
    if permuted {
        a.len() == b.len() && a.iter().all(|id| b.contains(id))
    } else {
        a == b
    }
}

impl chains::Grouped<'_> {
    // A common predecessor set and acyclicity exclude paths between
    // these products. validate::order already proves all reads and writes.
    // Keep products whole and never steal one from a chain or a pair.
    pub(super) fn matrix_run(
        &self,
        steps: &[ScheduleStep],
        commands: Span,
        partition: &Partition,
    ) -> Vec<usize> {
        let mut members = Vec::new();
        let Some(&Single(first)) = steps.first() else {
            return members;
        };
        if !self.wide() || !partition.fits_group(2) {
            return members;
        }
        let long = self.long_runs();
        let limit = if long { MAX_WDS } else { Train::RUN_LIMIT };
        let mut wds = 0usize;
        for (i, &step) in steps.iter().enumerate() {
            let Single(id) = step else { break };
            let node = &self.nodes[id];
            let Some(tiles) = ordinary_tiles(&node.op) else {
                break;
            };
            if (!long && tiles != 1)
                || tiles > limit - wds
                || !same_predecessors(long, &node.after, &self.nodes[first].after)
                || self.candidate(&steps[i..], commands).is_some()
                || self.independent(&steps[i..], commands, partition).is_some()
            {
                break;
            }
            members.push(id);
            wds += tiles;
            if wds == limit {
                break;
            }
        }
        if wds < 2 {
            members.clear();
        }
        members
    }

    pub(super) fn sibling_run(
        &self,
        steps: &[ScheduleStep],
        tpc: usize,
        commands: Span,
        partition: &Partition,
    ) -> Vec<usize> {
        let mut members = Vec::new();
        // An optional shared signal fits alongside the work list.
        if !partition.fits_group(2) {
            return members;
        }
        for (i, &step) in steps.iter().take(Train::STOCK_LIMIT).enumerate() {
            let Single(id) = step else { break };
            let node = &self.nodes[id];
            // All members are ordinary single-tile siblings. Every edge
            // entering this slice is from the same TPC, so no path can
            // join two members. Never consume a selected producer.
            if node.after != [tpc]
                || !matches!(&node.op, Operation::Gemm(g) if g.tile_count() == 1)
                || self.candidate(&steps[i..], commands).is_some()
                || self.independent(&steps[i..], commands, partition).is_some()
            {
                break;
            }
            members.push(id);
        }
        members
    }
}

impl Dag {
    /// Extend [`Self::new_wide_pairs`] with standalone ordinary BF16 and FP32
    /// matrix lists of up to 64 activations across multiple ECB chunks,
    /// including single multi-tile products (2..=64 tiles) and permuted
    /// identical predecessor sets. Uses the same verified stock pools and
    /// exclusive ownership.
    pub fn new_long_runs(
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
                policy: Fusion::LongRuns,
            },
        )
    }

    /// Extend [`Self::new_long_runs`] with opt-in checked shorter static QMAN
    /// programs (`WREG_32` / aligned `WREG_BULK` / `NOP`) on WDs `1..` of
    /// eligible ordinary stock multi-WD MME lists (`2..=64` WDs). Preserves
    /// exact list boundaries, full 736-byte WD 0 descriptors per engine (no
    /// cross-list carry), WD contexts, waits, switches, gates, completion
    /// checks, barrier counts, and Compact routed train encodings.
    pub fn new_short_programs(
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
                policy: Fusion::ShortPrograms,
            },
        )
    }

    pub(super) fn issue_matrix_run(
        &mut self,
        plan: &chains::Grouped<'_>,
        mut members: Vec<usize>,
        gates: &[Vec<u32>; 2],
        pool: &SyncPool,
        signals: &mut Signals,
        partition: &mut Partition,
    ) -> Result<()> {
        let (job, d, s) = self.stage_stock_run(plan.nodes, &members, gates)?;
        self.dispatches.push(Dispatch::Single(job, d, s));
        for &id in &members {
            partition.stock(&plan.nodes[id].op);
        }
        members.retain(|&id| plan.consumers[id] != 0);
        self.flush_group(pool, Group::Mme, &mut members, signals)?;
        partition.boundary(self, 0)
    }

    pub(super) fn shorten_stock_list(&self, wds: u32) -> bool {
        self.short_mme_programs
            && wds > 1
            && self
                .compact
                .as_ref()
                .is_none_or(|plan| plan.proves_passthrough(self.issued_mme_wds, wds))
    }

    pub(super) fn stage_stock_run(
        &mut self,
        nodes: &[Node],
        members: &[usize],
        gates: &[Vec<u32>; 2],
    ) -> Result<(Job, u32, u32)> {
        // Every tile remains in hardware order. No partial reductions
        // or routed activations may enter this ordinary full-WD encoder.
        let mut tiles = Vec::new();
        for &member in members {
            let op = &nodes[member].op;
            let count = match op {
                Operation::Gemm(g) => g.tile_count(),
                Operation::Fp32(g) => g.tile_count(),
                _ => return Err(PacketError::Job),
            };
            if count as usize > MAX_WDS - tiles.len() {
                return Err(PacketError::Length);
            }
            tiles.extend((0..count).map(|i| (op, i)));
        }
        let offset = self.image.len();
        let wds = u32::try_from(tiles.len()).map_err(|_| PacketError::Length)?;
        let use_short = self.shorten_stock_list(wds);
        let descriptor = |i: usize, engine: u32| -> Result<[u32; 182]> {
            let (op, tile) = tiles[i];
            let d = match op {
                Operation::Gemm(g) => g.descriptor(tile, engine, 0),
                Operation::Fp32(g) => g.descriptor(tile, engine, 0),
                _ => return Err(PacketError::Job),
            }
            .map_err(|_| PacketError::Job)?;
            Ok(*d.words())
        };
        let (train, pages) = if use_short || self.compile_bases.is_some() {
            let remaining = self
                .storage
                .bytes()
                .checked_sub(offset as u64)
                .ok_or(PacketError::CommandSpace)?;
            let span = self
                .storage
                .subspan(offset as u64, remaining)
                .map_err(|_| PacketError::CommandSpace)?;
            let (train, used) = Train::stock_with_bases(
                span,
                tiles.len(),
                gates,
                descriptor,
                use_short,
                self.compile_bases.as_ref(),
            )?;
            if used {
                self.dynamic_active_groups |= dynamic_bases::GROUP_BIT_MME;
            }
            let pages = train.image.len().div_ceil(PAGE);
            if (pages * PAGE) as u64 > remaining {
                return Err(PacketError::CommandSpace);
            }
            (train, pages)
        } else {
            let pages = Train::stock_pages(tiles.len(), gates[0].len())?;
            let span = self
                .storage
                .subspan(offset as u64, (pages * PAGE) as u64)
                .map_err(|_| PacketError::CommandSpace)?;
            let train = Train::stock(span, tiles.len(), gates, descriptor)?;
            (train, pages)
        };
        self.image.resize(offset + pages * PAGE, 0);
        self.image[offset..offset + train.image.len()].copy_from_slice(&train.image);
        self.issued_mme_wds = self
            .issued_mme_wds
            .checked_add(wds)
            .ok_or(PacketError::Length)?;
        Ok(train.dispatch())
    }
}
