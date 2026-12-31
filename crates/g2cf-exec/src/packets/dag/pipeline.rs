// SPDX-License-Identifier: MIT OR Apache-2.0
//! One fresh SO set per bounded pair of ordinary work lists. External
//! dependences use the existing checked list fences and monitor proofs.
//! Inside each pair only virtual MME and TPC waits can order work.
use super::*;
use engine::{ALL, CHUNK_WORDS, NOP, SWITCH, YIELD, finish_chunk};
use validate::ScheduleStep;

mod balance;
pub(super) mod tail;

// One chunk contains two leading words, a two-word DMA and one WD
// per activation, and room for a closing NOP. No slot is overwritten
// until its WD has consumed the DMA (gaudi2_arc_eng_packets.h, Tier B).
const LIMIT: usize = (CHUNK_WORDS - 3) / 3;
// Multi-chunk opt-in (`Fusion::LongPipeline`) extends the same 8-slot
// context ring and checked virtual waits up to MAX_WDS (64) per engine.
pub(super) const LONG_LIMIT: usize = crate::packets::train::MAX_WDS;
const SLOTS: usize = tpc_train::SLOTS;
// Tier B gaudi2_arc_eng_packets.h (tpc_virt_sob_id_t) and
// synapse/src/platform/gaudi2/graph_compiler/sync/sync_scheme_manager_arc.cpp
// (OverlapSigToArcSigGaudi2::c_tpcSharedSobSetSize = 32): TPC virtual SOBs
// rotate across 32 SOB offsets (bits [4:0]) per threshold multiple of 32
// (bits [14:5], non-zero; bit 15 = 0).
const TPC_SHARED_SOB_SET_SIZE: u32 = 32;
pub(super) const M: usize = Group::Mme as usize;
pub(super) const T: usize = Group::Tpc as usize;

fn packed_nk(g: &g2cf_mme_desc::Gemm) -> bool {
    let [m, k, n] = g.dimensions();
    g.b_layout() == g2cf_mme_desc::BLayout::Nk
        && (m <= 256 || g.is_panel())
        && match g.input() {
            // Short products that Gemm::bf16_nk also builds keep their
            // existing list boundaries outside the stock windows.
            g2cf_mme_desc::Input::Bf16 => {
                g.is_panel() || k > 1024 || n > 4096 || !n.is_multiple_of(512)
            }
            g2cf_mme_desc::Input::Fp8_143 { .. } => true,
        }
        && (128..=32768).contains(&k)
        && k.is_multiple_of(128)
        && n.is_multiple_of(128)
        && g.row_strides() == [k, k, n]
        && g.matrix_spans()
            .iter()
            .enumerate()
            .all(|(i, &(address, _))| {
                // The constructor also checks the whole A span. The caller
                // grants only the usable SRAM range when the graph is bound.
                // Only 256-, 512- and 1024-row panels may read A from SRAM.
                address.is_multiple_of(128)
                    && (g2cf_proto::mme_indirect::is_valid_user_hbm_va(address)
                        || (i == 0 && g.is_panel() && matches!(m, 256 | 512 | 1024))
                        || (i == 1 && !g.is_panel() && g.input().takes_packed_b(address)
                            // Gemm::bf16_nk took these from SRAM before. They
                            // keep one completion per tile.
                            && (k > 1024 || !matches!(n, 128 | 256))))
            })
}

// Every tile of a checked FP32 product is one descriptor per engine, with
// a complete K walk, one store and one signal after its last loop. That is
// what a one-tile product of the same rows and columns encodes, so tiles
// join lists for any cut, pitch and input format that the plan accepts.
fn fp32_tiles(g: &g2cf_mme_desc::Fp32Gemm) -> Option<usize> {
    let count = g.tile_count() as usize;
    (2..=LONG_LIMIT).contains(&count).then_some(count)
}

// Products above one list that take consecutive lists of their own.
fn wide_tiles(op: &Operation) -> Option<usize> {
    let count = match op {
        Operation::Gemm(g) if packed_nk(g) || g.is_b_stationary() => g.tile_count(),
        Operation::Fp32(g) => g.tile_count(),
        _ => return None,
    } as usize;
    (count > LONG_LIMIT).then_some(count)
}

// Whether a row block was selected on this plan. Selecting the same
// height again returns an equal plan, and no other height does.
fn row_blocked(g: &g2cf_mme_desc::Gemm) -> bool {
    [128, 256, 512]
        .into_iter()
        .any(|rows| g.with_row_block(rows) == Some(*g))
}

// Eligibility is identical for both cutting passes. A wider transposed
// product is an indivisible sequence of complete lists, handled separately.
// Both formats encode one descriptor per column tile, and each descriptor
// signals once after its last loop, whichever way B is stored.
fn mixed_tiles(g: &g2cf_mme_desc::Gemm) -> Option<usize> {
    use g2cf_mme_desc::{BLayout, Input};
    let [m, k, n] = g.dimensions();
    let count = g.tile_count() as usize;
    if !(2..=LONG_LIMIT).contains(&count) {
        return None;
    }
    let dense = match (g.input(), g.b_layout()) {
        (Input::Bf16, BLayout::Kn) => Some([k, n, n]),
        (Input::Fp8_143 { .. }, BLayout::Nk) => Some([k, k, n]),
        _ => None,
    };
    (packed_nk(g) || (m <= 64 && dense == Some(g.row_strides()))).then_some(count)
}

impl Dag {
    /// Like [Self::new_fast_sync], with versioned, checked launch contexts
    /// packed into lists of up to 20 ordinary WDs per engine. Uses stock
    /// pools and a fresh firmware-managed SO set for every dispatch.
    pub fn new_pipelined(
        nodes: &[Node],
        buffers: &[Span],
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
    ) -> Result<Self> {
        Self::pipeline_policy(nodes, buffers, commands, kernels, pool, Fusion::Pipelined)
    }

    /// Same graph and virtual waits as [Self::new_pipelined], with complete
    /// descriptor reloads on list entry and checked updates within each MME list.
    pub fn new_pipelined_short(
        nodes: &[Node],
        buffers: &[Span],
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
    ) -> Result<Self> {
        Self::pipeline_policy(
            nodes,
            buffers,
            commands,
            kernels,
            pool,
            Fusion::PipelinedShort,
        )
    }

    /// Extend [Self::new_pipelined_short] to pack `Operation::Reduction` nodes
    /// into ordinary mixed MME/TPC pipeline batches (up to 20 physical WDs per
    /// engine). Each reduction emits two ordered physical descriptors per CP
    /// with complete 736-byte reloads, zero virtual signal on the partial WD,
    /// and one virtual signal increment on the final WD.
    pub fn new_reduction_pipeline(
        nodes: &[Node],
        buffers: &[Span],
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
    ) -> Result<Self> {
        Self::pipeline_policy(
            nodes,
            buffers,
            commands,
            kernels,
            pool,
            Fusion::ReductionPipeline,
        )
    }

    /// Extend [Self::new_pipelined_short] up to 64 ordinary WDs per engine
    /// across multiple 256-byte dynamic and static ECB chunks, reusing the
    /// same 8-slot context ring, checked virtual waits, and per-CP shorter
    /// MME register programs with full reloads at every list entry.
    pub fn new_long_pipeline(
        nodes: &[Node],
        buffers: &[Span],
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
    ) -> Result<Self> {
        Self::pipeline_policy(
            nodes,
            buffers,
            commands,
            kernels,
            pool,
            Fusion::LongPipeline,
        )
    }

    /// Build the stock subset of [Self::new_long_pipeline] with whole
    /// paired reductions in the same lists. Compact tables additionally
    /// require a live owner for preparation.
    pub fn new_mixed_pipeline(
        nodes: &[Node],
        buffers: &[Span],
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
    ) -> Result<Self> {
        Self::new_mixed_pipeline_reusing(nodes, buffers, &[], commands, kernels, pool)
    }

    /// Like [Self::new_mixed_pipeline], admitting ordered scratch rewrites
    /// inside `reuse` spans (see [Self::with_tiled_reuse]).
    pub fn new_mixed_pipeline_reusing(
        nodes: &[Node],
        buffers: &[Span],
        reuse: &[Span],
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
    ) -> Result<Self> {
        Self::pipeline_policy_reusing(
            nodes,
            buffers,
            reuse,
            commands,
            kernels,
            pool,
            Fusion::MixedPipeline,
        )
    }

    /// Like [Self::new_mixed_pipeline], but group dense products of up
    /// to 64 rows and 2–64 tiles, for BF16 with K×N weights and for
    /// FP8-143 with N×K weights. Packed N×K products in the long
    /// reduction geometry (BF16 or FP8-143, up to 256 rows) also group
    /// tiles, including equal products from [`g2cf_mme_desc::Gemm::fp8_143`].
    /// Every [`g2cf_mme_desc::Fp32Gemm`] groups its tiles, whether it is cut
    /// into row blocks, split rows or columns, at any pitch and in both input
    /// formats. A wider one of these uses consecutive 64-tile lists and one
    /// final list of up to 64, which an FP32 product shares with the nodes
    /// that follow it. Its complete sequence and any outgoing
    /// signal must fit one completion window. [PacketError::Tiles] names
    /// a product that does not. Build with [Self::new_mixed_pipeline] to
    /// keep one dispatch per tile.
    /// Each physical tile still occupies one MME slot.
    pub fn new_tiled_mixed_pipeline(
        nodes: &[Node],
        buffers: &[Span],
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
    ) -> Result<Self> {
        Self::new_tiled_mixed_pipeline_reusing(nodes, buffers, &[], commands, kernels, pool)
    }

    /// Like [Self::new_tiled_mixed_pipeline], admitting ordered scratch
    /// rewrites inside `reuse` spans (see [Self::with_tiled_reuse]). For
    /// Compact MME trains, use [Self::new_tiled_mixed_routed_reusing].
    pub fn new_tiled_mixed_pipeline_reusing(
        nodes: &[Node],
        buffers: &[Span],
        reuse: &[Span],
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
    ) -> Result<Self> {
        Self::pipeline_policy_reusing(
            nodes,
            buffers,
            reuse,
            commands,
            kernels,
            pool,
            Fusion::TiledMixed,
        )
    }

    /// Opt-in variant of [Self::new_mixed_pipeline] that reduces MME context
    /// `SCHED_DMA` overhead inside 64-WD mixed lists by pinning the canonical
    /// wait-free `mme_context(CMD_COMMIT)` in context slot 0 on its first use
    /// in each list and reusing it with `dma_completion = 0` on subsequent
    /// identical WDs, while cycling custom WDs (virtual waits and partial
    /// reductions) through slots `1..=7` with ordered FIFO channel-2 DMA
    /// retirement (`PREFETCH = 7`, `dma_completion = 1`).
    ///
    /// Proven against the clean-room MME ARC firmware
    /// (`upstream main.c`, `udma.h`, `direct_offset.h`); does not
    /// assume support in stock vendor MME images. Live execution is gated to
    /// Compact MME sessions via [`crate::runtime::dag::DagSession::prepare_reused_contexts`].
    pub fn new_reused_contexts(
        nodes: &[Node],
        buffers: &[Span],
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
    ) -> Result<Self> {
        Self::pipeline_policy(
            nodes,
            buffers,
            commands,
            kernels,
            pool,
            Fusion::ReusedContexts,
        )
    }

    fn pipeline_policy(
        nodes: &[Node],
        buffers: &[Span],
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
        policy: Fusion,
    ) -> Result<Self> {
        Self::pipeline_policy_reusing(nodes, buffers, &[], commands, kernels, pool, policy)
    }

    fn pipeline_policy_reusing(
        nodes: &[Node],
        buffers: &[Span],
        reuse: &[Span],
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
        policy: Fusion,
    ) -> Result<Self> {
        Self::stock_reusing(
            nodes,
            buffers,
            reuse,
            commands,
            kernels,
            pool,
            Signaling::Fused {
                table: None,
                depth: 0,
                policy,
            },
        )
    }

    pub(super) fn pipeline_section(
        &mut self,
        plan: &chains::Grouped<'_>,
        schedule: &[ScheduleStep],
        ordinary: usize,
        pool: &SyncPool,
        signals: &mut Signals,
        partition: &mut Partition,
    ) -> Result<bool> {
        let limit = batch_limit(plan);
        let mut schedule = schedule;
        let mut left = ordinary;
        while left != 0 {
            let steps = &schedule[..left];
            let (mut batch, mut n) = Batch::prefix(plan, steps, limit)?;
            // Work, at most one relay, and at most one signal per lane.
            // Only tiny depths need a second look. Try shorter prefixes
            // before touching the signal cursors or allocating any pages.
            if !partition.fits_group(4) {
                while n >= 2 {
                    let ScheduleStep::Single(last) = steps[n - 1] else {
                        return Err(PacketError::Job);
                    };
                    let credits = 1
                        + u32::from(signals.needs_tpc_relay(&batch.lanes[T].incoming))
                        + batch
                            .lanes
                            .iter()
                            .filter(|lane| {
                                lane.ids.iter().any(|&id| signals.publish_after(id, last))
                            })
                            .count() as u32;
                    if partition.fits_group(credits) {
                        break;
                    }
                    (batch, n) = Batch::prefix(plan, &steps[..n - 1], limit)?;
                }
            }
            // Admit at most one whole terminal train. Dropping the
            // boundary can never leave a wait on an optional routed WD.
            let tail = if n > 0
                && n == steps.len()
                && partition.fits_group(4)
                && matches!(plan.fusion, Some((Fusion::RoutedPipeline, _)))
            {
                batch.try_train(self, plan.nodes, schedule.get(left).copied())?
            } else {
                None
            };
            if n < 2 && tail.is_none() {
                // Preserve the original reduction pair, tile boundaries
                // and the standard single-activation lowering.
                self.grouped(plan, &steps[..1], None, pool, signals, partition)?;
                schedule = &schedule[1..];
                left -= 1;
                continue;
            }
            let used = n + usize::from(tail.is_some());
            self.emit_batch(plan, batch, &schedule[..used], pool, signals, partition)?;
            if tail.is_some() {
                return Ok(true);
            }
            schedule = &schedule[n..];
            left -= n;
        }
        Ok(false)
    }

    /// Build the longest contiguous prefix that fits both physical lists.
    /// No split may separate a publisher from a train or cut a reduction.
    pub(super) fn mixed_prefix(
        &mut self,
        plan: &chains::Grouped<'_>,
        steps: &[ScheduleStep],
        pool: &SyncPool,
        signals: &mut Signals,
        partition: &mut Partition,
        tiled: bool,
    ) -> Result<usize> {
        let mut batch = Batch::default();
        let mut used = 0;
        if tiled {
            if let Some(&ScheduleStep::Single(id)) = steps.first() {
                let op = &plan.nodes[id].op;
                if let Some(count) = wide_tiles(op) {
                    // The last tiles of an FP32 product share their list
                    // with its readers. A batch adds up to four credits.
                    let full = (count - 1) / LONG_LIMIT;
                    let share =
                        matches!(op, Operation::Fp32(_)) && partition.fits_group(full as u32 + 4);
                    self.wide_product(plan, id, count, share, pool, signals, partition)?;
                    if !share {
                        return Ok(1);
                    }
                    batch.add(id, &plan.nodes[id], M)?;
                    let lane = &mut batch.lanes[M];
                    lane.extend_signals(count - full * LONG_LIMIT)?;
                    lane.first_tile = Some(full * LONG_LIMIT);
                    // The first list has waited for the inputs already.
                    lane.incoming.clear();
                    used = 1;
                }
            }
        }
        for &step in &steps[used..] {
            let added = match step {
                ScheduleStep::Single(id)
                    if !matches!(
                        plan.nodes[id].op,
                        Operation::CompactMme(_)
                            | Operation::ExternalSignal(_)
                            | Operation::ExternalWait(_)
                    ) =>
                {
                    let count = match &plan.nodes[id].op {
                        Operation::DenseF32(_) if tiled && partition.is_stock_only() => Some(1),
                        Operation::Fp32(g) if tiled => fp32_tiles(g),
                        // A short dense transposed BF16 product fits
                        // one complete N walk per row tile on this path.
                        // So does an FP8 product cut into row blocks. Its
                        // 64-row tiles keep their earlier lists. Diagonal
                        // halves reduce over K / 2 with one signal a tile.
                        Operation::Gemm(g)
                            if tiled
                                && partition.is_stock_only()
                                && (g.is_b_stationary()
                                    || g.b_layout() == g2cf_mme_desc::BLayout::Nk
                                        && (g.is_diagonal_halves()
                                            || (g.input() == g2cf_mme_desc::Input::Bf16
                                                || row_blocked(g))
                                                && g.dimensions()[1] <= 1024))
                                && (2..=LONG_LIMIT).contains(&(g.tile_count() as usize)) =>
                        {
                            Some(g.tile_count() as usize)
                        }
                        Operation::Gemm(g) if tiled => mixed_tiles(g),
                        _ => None,
                    };
                    if let Some(count) = count {
                        if count > LONG_LIMIT - batch.lanes[M].wds {
                            break;
                        }
                        // The head carries all logical waits. Each later
                        // tile is a disjoint write. A logical successor
                        // needs the ordinal of the final physical signal.
                        batch.add(id, &plan.nodes[id], M)?;
                        batch.lanes[M].extend_signals(count)?;
                        true
                    } else {
                        batch.try_ordinary(plan.nodes, id, LONG_LIMIT, true)?
                    }
                }
                // Neither lane may cross a trigger or an arrival wait. An
                // independent list between the two remains eligible to run.
                ScheduleStep::Single(id) if matches!(plan.nodes[id].op,
                    Operation::ExternalSignal(_) | Operation::ExternalWait(_)) => break,
                _ => batch.try_train(self, plan.nodes, Some(step))?.is_some(),
            };
            if !added {
                break;
            }
            used += 1;
        }
        let packed_single = batch.lanes[M].first_tile.is_some()
            || matches!(steps.first(), Some(ScheduleStep::Single(id))
            if used == 1 && batch.lanes[M].wds > 1
                && matches!(&plan.nodes[*id].op, Operation::Gemm(_) | Operation::Fp32(_)));
        if packed_single {
            self.linear.mark_packed_product();
        } else if batch.lanes[M].ids.len() + batch.lanes[T].ids.len() < 2 {
            // Whether the first stock operation fits by itself or cannot
            // join a list at all, fall back for just that operation. The
            // next product may require tiled lowering to fit the CG.
            if tiled
                && matches!(steps.first(), Some(ScheduleStep::Single(id))
                    if !matches!(
                        plan.nodes[*id].op,
                        Operation::CompactMme(_)
                            | Operation::ExternalSignal(_)
                            | Operation::ExternalWait(_)
                    ))
            {
                self.grouped(plan, &steps[..1], None, pool, signals, partition)?;
                return Ok(1);
            }
            return Ok(0);
        }
        self.emit_batch(plan, batch, &steps[..used], pool, signals, partition)?;
        Ok(used)
    }

    // Issue exactly one logical product. Every list begins with full
    // registers and its own context ring. The MME list fence serializes
    // consecutive lists on both CPs. Wait once and publish only at the end.
    // With `share`, leave the last list and all accounting to the caller.
    #[allow(clippy::too_many_arguments)]
    fn wide_product(
        &mut self,
        plan: &chains::Grouped<'_>,
        id: usize,
        count: usize,
        share: bool,
        pool: &SyncPool,
        signals: &mut Signals,
        partition: &mut Partition,
    ) -> Result<()> {
        let node = &plan.nodes[id];
        let lists = count.div_ceil(LONG_LIMIT) as u32;
        let total = lists + u32::from(signals.publish_after(id, id));
        if !partition.fits_group(total) {
            let product = dispatch_map::WideProduct {
                node: id,
                tiles: count as u32,
                completions: lists,
            };
            return Err(product.exceeds(total, partition.depth()));
        }
        if !share {
            self.linear.mark_packed_product();
            self.linear.push(std::iter::once(id));
        }
        for start in (0..count)
            .step_by(LONG_LIMIT)
            .take(lists as usize - usize::from(share))
        {
            let mut batch = Batch::default();
            batch.add(id, node, M)?;
            let lane = &mut batch.lanes[M];
            lane.extend_signals((count - start).min(LONG_LIMIT))?;
            lane.first_tile = Some(start);
            let gates = if start == 0 {
                signals.gates(pool, Group::Mme, &lane.incoming, None)?
            } else {
                [vec![], vec![]]
            };
            let (job, engine, group) =
                self.pipeline_job(plan.nodes, lane, Group::Mme, gates, LONG_LIMIT, false)?;
            self.dispatches.push(Dispatch::Single(job, engine, group));
        }
        if share {
            return Ok(());
        }
        partition.stock(&node.op);
        if signals.publish_after(id, id) {
            self.flush_group(pool, Group::Mme, &mut vec![id], signals)?;
        }
        partition.boundary(self, 0)
    }

    fn emit_batch(
        &mut self,
        plan: &chains::Grouped<'_>,
        batch: Batch,
        work: &[ScheduleStep],
        pool: &SyncPool,
        signals: &mut Signals,
        partition: &mut Partition,
    ) -> Result<()> {
        let limit = batch_limit(plan);
        let last = match *work.last().ok_or(PacketError::Empty)? {
            ScheduleStep::Single(id) => id,
            ScheduleStep::FusedTpcCompact { compact, .. } => compact,
        };
        self.linear.push(planning::ids(work));
        let [mme, tpc] = batch.lanes;
        let routed = mme.routed;
        let mg = signals.gates(pool, Group::Mme, &mme.incoming, None)?;
        let tg = signals.gates(pool, Group::Tpc, &tpc.incoming, None)?;
        let prefix = self.tpc_prefix(tg)?;
        let reuse_mme_contexts = matches!(plan.fusion, Some((Fusion::ReusedContexts, _)));
        let m = (!mme.ids.is_empty())
            .then(|| self.pipeline_job(plan.nodes, &mme, Group::Mme, mg, limit, reuse_mme_contexts))
            .transpose()?;
        let t = (!tpc.ids.is_empty())
            .then(|| {
                self.pipeline_job(plan.nodes, &tpc, Group::Tpc, [prefix, vec![]], limit, false)
            })
            .transpose()?;
        if tpc.ids.len() > 1 {
            self.tpc_train_lengths
                .push(u8::try_from(tpc.ids.len()).map_err(|_| PacketError::Length)?);
        }
        self.dispatches.push(match (m, t) {
            (Some(m), Some(t)) => Dispatch::Pipeline([m, t]),
            (Some(j), None) | (None, Some(j)) => Dispatch::Single(j.0, j.1, j.2),
            _ => return Err(PacketError::Empty),
        });
        for id in planning::ids(work) {
            partition.stock(&plan.nodes[id].op);
        }
        for (lane, group) in [(tpc, Group::Tpc), (mme, Group::Mme)] {
            let mut outgoing = lane.ids;
            outgoing.retain(|&id| signals.publish_after(id, last));
            self.flush_group(pool, group, &mut outgoing, signals)?;
        }
        partition.boundary(self, routed)?;
        Ok(())
    }
}

fn batch_limit(plan: &chains::Grouped<'_>) -> usize {
    match plan.fusion {
        Some((
            Fusion::LongPipeline
            | Fusion::RoutedPipeline
            | Fusion::MixedPipeline
            | Fusion::ReusedContexts,
            _,
        )) => LONG_LIMIT,
        _ => LIMIT,
    }
}

#[derive(Default)]
pub(super) struct Lane {
    // Keep logical dependencies separate from physical descriptor counts.
    pub(super) ids: Vec<usize>,
    // Cumulative signal ordinal after each logical result. A reduction
    // signals once, a train once per slot even on a null descriptor.
    pub(super) ordinals: Vec<u32>,
    pub(super) wds: usize,
    // First tile of the first node, for one list of a wider product.
    first_tile: Option<usize>,
    // Physical WDs across all Compact trains, zero for ordinary lists.
    pub(super) routed: u32,
    pub(super) incoming: Vec<usize>,
    pub(super) contexts: Vec<u32>,
    // Logical prefixes, converted to signal ordinals when encoding.
    pub(super) waited: [u32; 2],
    // For each completed prefix, what prefix of the opposite list
    // is also known complete through an explicit virtual wait?
    pub(super) opposite: Vec<u32>,
}

#[derive(Default)]
pub(super) struct Batch {
    pub(super) lanes: [Lane; 2],
}

// Tier B gaudi2_arc_eng_packets.h (tpc_virt_sob_id_t, mme_virt_sob_id_t) and
// synapse/src/platform/gaudi2/graph_compiler/sync/sync_scheme_manager_arc.cpp
// (OverlapSigToArcSigGaudi2::safeIncrement):
// - TPC ordinals 1..=32 map to raw 32..=63 (sob_offset 0..=31, threshold 1 -> 32).
// - TPC ordinal 33 wraps sob_offset back to 0 and increments threshold to 2 -> 64
//   (raw 64); ordinals 33..=64 span raw 64..=95. Threshold bits [14:5] are never 0
//   and bit 15 (unsupported sub_soset) stays 0.
// - MME ordinals 1..=64 stay in pair 0 with raw 1..=64 (<= 0x1fff).
pub(super) fn virt_sob_value(producer: usize, ordinal: u32) -> Result<u32> {
    if ordinal == 0 {
        return Ok(0);
    }
    if producer == T {
        let raw = ordinal
            .checked_add(TPC_SHARED_SOB_SET_SIZE - 1)
            .ok_or(PacketError::Sync)?;
        if raw > 0x7fff || (raw & 0x7fe0) == 0 {
            return Err(PacketError::Sync);
        }
        Ok(raw)
    } else {
        if ordinal > 0x1fff {
            return Err(PacketError::Sync);
        }
        Ok(ordinal)
    }
}

impl Lane {
    // Each subsequent work descriptor adds one more MME signal.
    // The last ordinal covers every earlier slot of the same node.
    fn extend_signals(&mut self, count: usize) -> Result<()> {
        let extra = count.checked_sub(1).ok_or(PacketError::Job)?;
        if self.wds + extra > LONG_LIMIT {
            return Err(PacketError::Length);
        }
        let ordinal = self.ordinals.last_mut().ok_or(PacketError::Job)?;
        *ordinal = ordinal
            .checked_add(extra as u32)
            .ok_or(PacketError::Length)?;
        virt_sob_value(M, *ordinal)?;
        for _ in 0..extra {
            self.contexts.extend(mme_context(CMD_COMMIT));
        }
        self.wds += extra;
        Ok(())
    }
}

impl Batch {
    fn prefix(
        plan: &chains::Grouped<'_>,
        steps: &[ScheduleStep],
        limit: usize,
    ) -> Result<(Self, usize)> {
        let mut batch = Self::default();
        let allow_reduction = matches!(
            plan.fusion,
            Some((
                Fusion::ReductionPipeline | Fusion::MixedPipeline | Fusion::ReusedContexts,
                _
            ))
        );
        for &step in steps {
            let ScheduleStep::Single(id) = step else {
                return Err(PacketError::Job);
            };
            if !batch.try_ordinary(plan.nodes, id, limit, allow_reduction)? {
                break;
            }
        }
        let n = batch.lanes.iter().map(|l| l.ids.len()).sum::<usize>();
        Ok((batch, n))
    }

    fn try_ordinary(
        &mut self,
        nodes: &[Node],
        id: usize,
        limit: usize,
        reduction: bool,
    ) -> Result<bool> {
        self.try_ordinary_with_deps(nodes, id, &nodes[id].after, limit, reduction)
    }

    pub(super) fn try_ordinary_with_deps(
        &mut self,
        nodes: &[Node],
        id: usize,
        after: &[usize],
        limit: usize,
        reduction: bool,
    ) -> Result<bool> {
        let node = &nodes[id];
        let (lane, count) = match &node.op {
            Operation::Reduction(_) if reduction => (M, 2),
            Operation::Gemm(g) if g.tile_count() == 1 => (M, 1),
            Operation::Fp32(g) if g.tile_count() == 1 => (M, 1),
            Operation::Tpc(t) => {
                if let Some(&prior) = self.lanes[T].ids.last() {
                    let Operation::Tpc(previous) = &nodes[prior].op else {
                        return Err(PacketError::Job);
                    };
                    if t.requires_fresh_list(previous) {
                        return Ok(false);
                    }
                }
                (T, 1)
            }
            _ => return Ok(false),
        };
        if self.lanes[lane].wds + count > limit {
            return Ok(false);
        }
        self.add_with_deps(id, node, after, lane)?;
        Ok(true)
    }

    fn target(&self, producer: usize, prefix: u32) -> Result<u32> {
        let ordinal = if prefix == 0 {
            0
        } else {
            *self.lanes[producer]
                .ordinals
                .get(prefix as usize - 1)
                .ok_or(PacketError::Sync)?
        };
        virt_sob_value(producer, ordinal)
    }

    fn add(&mut self, id: usize, node: &Node, engine: usize) -> Result<()> {
        self.add_with_deps(id, node, &node.after, engine)
    }

    pub(super) fn add_with_deps(
        &mut self,
        id: usize,
        node: &Node,
        after: &[usize],
        engine: usize,
    ) -> Result<()> {
        let mut want = [0; 2];
        let mut external = Vec::new();
        for &dep in after {
            if let Some(i) = self.lanes[M].ids.iter().position(|&j| j == dep) {
                want[M] = want[M].max(i as u32 + 1);
            } else if let Some(i) = self.lanes[T].ids.iter().position(|&j| j == dep) {
                want[T] = want[T].max(i as u32 + 1);
            } else {
                external.push(dep);
            }
        }
        // A local TPC predecessor is necessarily newer than every external
        // TPC predecessor and is itself behind the physical list fence.
        // Earlier MMEs are behind the MME fence. In this case no outside
        // TPC signal has to be published just for this product.
        if engine != M || want[T] == 0 {
            self.lanes[engine].incoming.extend(external);
        }
        // Serialize TPC launches for code and register reuse. Keep exactly
        // the caller's MME edges, including self-waits and control edges.
        if engine == T {
            want[T] = self.lanes[T].ids.len() as u32;
        }
        let mut required = want;
        for p in [M, T] {
            let other = 1 - p;
            if want[other] != 0 && self.lanes[other].opposite[want[other] as usize - 1] >= want[p] {
                required[p] = 0;
            }
        }
        // Guard TPC shared-SOB reuse across the 32-SOB wrap (ordinal >= 33):
        // before reusing physical SOB (k - 1) % 32 at threshold 2 (64), this
        // TPC WD must wait directly or transitively on ordinal >= k - 32.
        if engine == T && self.lanes[T].ids.len() as u32 >= TPC_SHARED_SOB_SET_SIZE {
            let min_self = self.lanes[T].ids.len() as u32 + 1 - TPC_SHARED_SOB_SET_SIZE;
            let transitive =
                want[M] != 0 && self.lanes[M].opposite[want[M] as usize - 1] >= min_self;
            if required[T] < min_self && !transitive {
                return Err(PacketError::Sync);
            }
        }
        let mut waited = self.lanes[engine].waited;
        let mut mask = 0;
        let mut delta = 0;
        // Tier B virt_sob_ids_t: TPC is the low half at index 0 and
        // starts with threshold 32, MME the high half at index 1.
        // Each consumer accumulates its own two deltas independently.
        for p in [M, T] {
            if required[p] > waited[p] {
                let prev_raw = self.target(p, waited[p])?;
                let next_raw = self.target(p, required[p])?;
                let increment = next_raw.checked_sub(prev_raw).ok_or(PacketError::Sync)?;
                if increment == 0 || increment > 0xffff {
                    return Err(PacketError::Sync);
                }
                waited[p] = required[p];
                let bit = if p == T { 0 } else { 1 };
                mask |= 1 << bit;
                delta |= increment << (16 * bit);
            }
        }
        // Only explicit opposite-engine waits are used to prune later
        // edges. A cumulative MME threshold covers all earlier products.
        // Every successive TPC is ordered after its predecessor above.
        let lane = &mut self.lanes[engine];
        lane.waited = waited;
        lane.opposite.push(waited[1 - engine]);
        let next_ordinal = lane
            .ordinals
            .last()
            .copied()
            .unwrap_or(0u32)
            .checked_add(1)
            .ok_or(PacketError::Length)?;
        lane.ordinals.push(next_ordinal);
        let prev_emit = virt_sob_value(engine, next_ordinal - 1)?;
        let next_emit = virt_sob_value(engine, next_ordinal)?;
        let emit_inc = next_emit.checked_sub(prev_emit).ok_or(PacketError::Sync)?;
        if let Operation::Tpc(t) = &node.op {
            let mut wd = *t.context();
            if lane.ids.is_empty() {
                if wd[16] != (emit_inc << 16) {
                    return Err(PacketError::Sync);
                }
            } else {
                wd[16] = emit_inc << 16;
            }
            wd[15] |= mask << 16;
            wd[17] = delta;
            lane.contexts.extend(wd);
        } else {
            if emit_inc != 1 {
                return Err(PacketError::Sync);
            }
            let mut wd = mme_context(CMD_COMMIT);
            wd[1] |= mask << 24;
            wd[2] = delta;
            if matches!(node.op, Operation::Reduction(_)) {
                // All incoming waits on the partial, no signal until
                // the final descriptor commits the complete reduction.
                wd[1] = 1 | (mask << 24);
                lane.contexts.extend(wd);
                lane.contexts.extend(mme_context(CMD_COMMIT));
                lane.wds += 1;
            } else {
                lane.contexts.extend(wd);
            }
        }
        lane.wds += 1;
        lane.ids.push(id);
        Ok(())
    }
}

fn seal(list: &mut Vec<u32>) -> Result<u32> {
    if !list.len().is_multiple_of(CHUNK_WORDS) {
        finish_chunk(list);
    }
    let bytes = u32::try_from(list.len().checked_mul(4).ok_or(PacketError::Length)?)
        .map_err(|_| PacketError::Length)?;
    if bytes > 0x00ff_ffff {
        return Err(PacketError::Length);
    }
    list[0] = (bytes << 8) | (1 << 5);
    u32::try_from(list.len() / CHUNK_WORDS).map_err(|_| PacketError::Length)
}

// Tier B gaudi2_arc_eng_packets.h and synapse/src/graph_compiler/recipe_ecb.cpp.
// Queue up to eight context loads. Refill a slot only after a WD fence
// consumed that slot. The full-ring fence does not yield; the following
// SCHED_DMA does. Once seven remain, every fence yields to static.
// Pad with a single NOP before any two-word SCHED_DMA that would otherwise
// straddle a 256-byte chunk boundary; never alter yield bits.
pub(super) fn dynamic(group: Group, n: usize, limit: usize) -> Result<(Vec<u32>, u32)> {
    if !(1..=limit).contains(&n) {
        return Err(PacketError::Length);
    }
    let bytes = group.context_bytes();
    let push_dma = |words: &mut Vec<u32>, i: usize| -> Result<()> {
        if words.len() % CHUNK_WORDS == CHUNK_WORDS - 1 {
            finish_chunk(words);
        }
        let dst = (i % SLOTS) as u32 * bytes;
        let src = u32::try_from(i)
            .ok()
            .and_then(|idx| idx.checked_mul(bytes))
            .ok_or(PacketError::Length)?;
        words.extend([3 | YIELD | (2 << 5) | (bytes << 8) | (dst << 18), src]);
        Ok(())
    };
    let mut words = vec![0, NOP | SWITCH];
    for i in 0..n.min(SLOTS) {
        push_dma(&mut words, i)?;
    }
    for i in 0..n {
        let handoff = if n - i >= SLOTS { 0 } else { YIELD };
        words.push(2 | handoff | (1 << 5) | ((i % SLOTS) as u32) << 11);
        if i + SLOTS < n {
            push_dma(&mut words, i + SLOTS)?;
        }
    }
    let chunks = seal(&mut words)?;
    Ok((words, chunks))
}

// Clean-room MME ARC firmware (upstream main.c, udma.h,
// direct_offset.h) retires channel-2 SCHED_DMA descriptors strictly in FIFO
// order on WD_FENCE_AND_EXE with dma_completion = 1, skips channel-2 pop on
// dma_completion = 0, admits ctxt_id in 0..=7 with dma_completion in {0, 1}
// on both direct-compact and full paths, and never mutates mme_ctxt[].
//
// When the canonical wait-free context appears at least twice in a list, pin
// it in slot 0 on its first occurrence (dma_completion = 1) and reuse slot 0
// with dma_completion = 0 on every subsequent identical WD. Custom contexts
// (virtual waits, partial reductions) cycle through the remaining 7 slots
// (1..=7) with prefetch depth 7 (<= 8-entry uDMA ch-2 hardware ring), so no
// custom slot is ever overwritten before its prior consumer finishes and
// every dma_completion = 1 WD retires the exact FIFO head that loaded its
// own slot. Falls back to the standard 8-slot ring when <= 1 canonical WD
// appears (zero DMAs would be saved).
pub(super) fn dynamic_reused_mme(
    contexts: &[u32],
    n: usize,
    limit: usize,
) -> Result<(Vec<u32>, u32, Vec<u32>)> {
    const MME_WORDS: usize = 9;
    const MME_BYTES: u32 = 36;
    const PINNED_SLOT: u32 = 0;
    const CUSTOM_SLOTS: usize = SLOTS - 1;
    const PREFETCH: usize = CUSTOM_SLOTS;

    if !(1..=limit).contains(&n) || contexts.len() != n * MME_WORDS {
        return Err(PacketError::Length);
    }
    let canonical = mme_context(CMD_COMMIT);
    let canonical_count = contexts
        .chunks_exact(MME_WORDS)
        .filter(|&wd| wd == canonical)
        .count();
    if canonical_count <= 1 {
        let (ecb, chunks) = dynamic(Group::Mme, n, limit)?;
        return Ok((ecb, chunks, contexts.to_vec()));
    }

    let mut loads = Vec::with_capacity(n - (canonical_count - 1));
    let mut packed = Vec::with_capacity(loads.capacity() * MME_WORDS);
    let mut wd_plan = Vec::with_capacity(n);
    let mut pinned_loaded = false;
    let mut custom_count = 0usize;

    for wd in contexts.chunks_exact(MME_WORDS) {
        if wd == canonical {
            if !pinned_loaded {
                pinned_loaded = true;
                loads.push(PINNED_SLOT);
                packed.extend_from_slice(wd);
                wd_plan.push((PINNED_SLOT, true));
            } else {
                wd_plan.push((PINNED_SLOT, false));
            }
        } else {
            let slot = 1 + (custom_count % CUSTOM_SLOTS) as u32;
            custom_count += 1;
            loads.push(slot);
            packed.extend_from_slice(wd);
            wd_plan.push((slot, true));
        }
    }

    let m = loads.len();
    if m == 0 || m >= n || packed.len() != m * MME_WORDS {
        return Err(PacketError::Job);
    }

    let push_dma = |words: &mut Vec<u32>, load_idx: usize| -> Result<()> {
        if words.len() % CHUNK_WORDS == CHUNK_WORDS - 1 {
            finish_chunk(words);
        }
        let slot = *loads.get(load_idx).ok_or(PacketError::Job)?;
        let dst = slot.checked_mul(MME_BYTES).ok_or(PacketError::Length)?;
        let src = u32::try_from(load_idx)
            .ok()
            .and_then(|idx| idx.checked_mul(MME_BYTES))
            .ok_or(PacketError::Length)?;
        words.extend([3 | YIELD | (2 << 5) | (MME_BYTES << 8) | (dst << 18), src]);
        Ok(())
    };

    let mut words = vec![0, NOP | SWITCH];
    for load_idx in 0..m.min(PREFETCH) {
        push_dma(&mut words, load_idx)?;
    }
    let mut consumed = 0usize;
    for (slot, needs_dma) in wd_plan {
        if needs_dma {
            if loads.get(consumed) != Some(&slot) {
                return Err(PacketError::Job);
            }
            let next_load = consumed + PREFETCH;
            let refill = next_load < m;
            let handoff = if refill { 0 } else { YIELD };
            words.push(2 | handoff | (1 << 5) | (slot << 11));
            if refill {
                push_dma(&mut words, next_load)?;
            }
            consumed += 1;
        } else {
            if slot != PINNED_SLOT {
                return Err(PacketError::Job);
            }
            words.push(2 | YIELD | (PINNED_SLOT << 11));
        }
    }
    if consumed != m {
        return Err(PacketError::Job);
    }
    let chunks = seal(&mut words)?;
    Ok((words, chunks, packed))
}

impl Dag {
    // Reconcile every ordinary interval with the sealed table before
    // using register deltas. A gap, a reset, or a missing zero proof
    // forces full ordinary programs throughout this list.
    fn short_intervals(&self, nodes: &[Node], lane: &Lane) -> Result<bool> {
        let stock = lane
            .wds
            .checked_sub(lane.routed as usize)
            .ok_or(PacketError::Length)?;
        if lane.routed == 0 {
            return Ok(self.shorten_stock_list(stock as u32));
        }
        let table = self.compact.as_ref().ok_or(PacketError::Job)?;
        let mut start = self.issued_mme_wds;
        let mut pos = start;
        let mut routed = 0;
        let mut short = self.short_mme_programs && stock > 1;
        for (i, &id) in lane.ids.iter().enumerate() {
            if let Operation::CompactMme(train) = &nodes[id].op {
                if start < pos {
                    short &= table.proves_passthrough(start, pos - start);
                }
                routed += train.slots();
                pos = pos.checked_add(train.slots()).ok_or(PacketError::Length)?;
                start = pos;
            } else {
                let issued = lane.first_tile.filter(|_| i == 0).unwrap_or(0) as u32;
                let wds = validate::stock_counts(&nodes[id].op).0;
                pos = pos.checked_add(wds - issued).ok_or(PacketError::Length)?;
            }
        }
        if pos - self.issued_mme_wds != lane.wds as u32 || lane.routed != routed {
            return Err(PacketError::Job);
        }
        Ok(short && (start == pos || table.proves_passthrough(start, pos - start)))
    }

    pub(super) fn pipeline_job(
        &mut self,
        nodes: &[Node],
        lane: &Lane,
        group: Group,
        gates: [Vec<u32>; 2],
        limit: usize,
        reuse_mme_contexts: bool,
    ) -> Result<(Job, u32, u32)> {
        self.pipeline_job_with_wd_gates(nodes, lane, group, gates, &[], limit, reuse_mme_contexts)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn pipeline_job_with_wd_gates(
        &mut self,
        nodes: &[Node],
        lane: &Lane,
        group: Group,
        gates: [Vec<u32>; 2],
        wd_gates: &[Option<[Vec<u32>; 2]>],
        limit: usize,
        reuse_mme_contexts: bool,
    ) -> Result<(Job, u32, u32)> {
        if lane.contexts.len() != lane.wds * (group.context_bytes() as usize / 4) {
            return Err(PacketError::Job);
        }
        if let Some(start) = lane.first_tile {
            let ([id, rest @ ..], [ordinal, ..]) = (&lane.ids[..], &lane.ordinals[..]) else {
                return Err(PacketError::Job);
            };
            let total = wide_tiles(&nodes[*id].op).ok_or(PacketError::Job)?;
            if group != Group::Mme
                || !wd_gates.is_empty()
                || start >= total
                || !start.is_multiple_of(LONG_LIMIT)
                || *ordinal as usize != (total - start).min(LONG_LIMIT)
                || (!rest.is_empty() && total - start > LONG_LIMIT)
            {
                return Err(PacketError::Job);
            }
        }
        let short = group == Group::Mme && self.short_intervals(nodes, lane)?;
        if group == Group::Mme {
            self.issued_mme_wds = self
                .issued_mme_wds
                .checked_add(lane.wds as u32)
                .ok_or(PacketError::Length)?;
        }
        let (mut ecb, dynamic_chunks, packed_contexts) =
            if group == Group::Mme && reuse_mme_contexts {
                let (ecb, chunks, packed) = dynamic_reused_mme(&lane.contexts, lane.wds, limit)?;
                // Replay the slots from the emitted words alone. Every WD must
                // read its own context whenever each queued copy completes.
                super::mme_replay::check_mme_context_replay(&ecb, &packed, &lane.contexts)?;
                (ecb, chunks, Some(packed))
            } else {
                let (ecb, chunks) = dynamic(group, lane.wds, limit)?;
                (ecb, chunks, None)
            };
        let mut static_chunks = 0;
        let mut programs = vec![];
        let mut first = 0;
        let per_engine = group == Group::Mme;
        let lists = if per_engine { 2 } else { 1 };
        for (cp, gate) in gates.into_iter().take(lists).enumerate() {
            let mut list = vec![0];
            let mut tpc = crate::tpc::LaunchSequence::default();
            // Each CP starts with an unknown architectural bank. Never
            // reuse a routed descriptor or the last WD of an earlier list.
            let mut prior_mme: Option<[u32; 182]> = None;
            let mut offset = programs.len();
            programs.extend(gate);
            let physical = lane.ids.iter().enumerate().flat_map(|(logical_idx, &id)| {
                let count = match &nodes[id].op {
                    Operation::Reduction(_) => 2,
                    Operation::CompactMme(train) => train.slots() as usize,
                    Operation::Fp32(g) => g.tile_count() as usize,
                    Operation::DenseF32(g) => g.tile_count() as usize,
                    Operation::Gemm(g) => g.tile_count() as usize,
                    _ => 1,
                };
                let parts = match lane.first_tile {
                    Some(start) if logical_idx == 0 => start..count.min(start + LONG_LIMIT),
                    _ => 0..count,
                };
                parts.map(move |part| (logical_idx, id, part))
            });
            let mut consumed = 0;
            for (i, (logical_idx, id, part)) in physical.enumerate() {
                consumed += 1;
                if let Some(node_gates) = wd_gates
                    .get(logical_idx)
                    .filter(|_| part == 0)
                    .and_then(Option::as_ref)
                {
                    programs.extend_from_slice(&node_gates[cp]);
                }
                match &nodes[id].op {
                    Operation::Tpc(t) if !per_engine => {
                        let used = tpc.append_with_bases(
                            t,
                            &mut programs,
                            self.compile_bases.as_ref(),
                        )?;
                        if used {
                            self.dynamic_active_groups |= dynamic_bases::GROUP_BIT_TPC;
                        }
                    }
                    Operation::Reduction(r) if per_engine => {
                        // Neither descriptor is a delta, and the following
                        // independent product must reload all registers too.
                        prior_mme = None;
                        let pair = r.descriptors(cp as u32).map_err(|_| PacketError::Job)?;
                        let desc = pair[part].words();
                        engine::validate_stock_mme_descriptor(desc)?;
                        let (encoded, used) =
                            engine::mme_program_with_bases(desc, self.compile_bases.as_ref())?;
                        if used {
                            self.dynamic_active_groups |= dynamic_bases::GROUP_BIT_MME;
                        }
                        programs.extend(encoded);
                    }
                    Operation::CompactMme(train) if per_engine => {
                        // The first routed WD gets a complete reload on
                        // both CPs. No stock descriptor survives the cut.
                        let desc = train
                            .plans()
                            .get(part)
                            .ok_or(PacketError::Length)?
                            .descriptor(0, cp as u32, 0)
                            .map_err(|_| PacketError::Job)?;
                        if part == 0 {
                            programs.extend(mme_program(desc.words())?);
                            prior_mme = Some(*desc.words());
                        } else if Train::routed_update(
                            &mut programs,
                            prior_mme.as_ref().ok_or(PacketError::Job)?,
                            desc.words(),
                        )? {
                            prior_mme = Some(*desc.words());
                        }
                        if part + 1 == train.slots() as usize {
                            prior_mme = None;
                        }
                    }
                    op if per_engine => {
                        let desc = match op {
                            Operation::Gemm(g) => self.parallel.descriptor(g, part as u32, cp)?,
                            // Validated selections. Stock tiled windows only.
                            Operation::DenseF32(g) => g
                                .selected_descriptor(part as u32, cp as u32, 0)
                                .map_err(|_| PacketError::Job)?,
                            Operation::Fp32(g) => g
                                .descriptor(part as u32, cp as u32, 0)
                                .map_err(|_| PacketError::Job)?,
                            _ => return Err(PacketError::Job),
                        };
                        let (encoded, used) = if let Some(prev) = &prior_mme {
                            engine::mme_program_after_with_bases(
                                prev,
                                desc.words(),
                                self.compile_bases.as_ref(),
                            )?
                        } else {
                            if short {
                                engine::validate_stock_mme_descriptor(desc.words())?;
                            }
                            engine::mme_program_with_bases(
                                desc.words(),
                                self.compile_bases.as_ref(),
                            )?
                        };
                        if used {
                            self.dynamic_active_groups |= dynamic_bases::GROUP_BIT_MME;
                        }
                        programs.extend(encoded);
                        if short {
                            prior_mme = Some(*desc.words());
                        }
                    }
                    _ => return Err(PacketError::Job),
                }
                let len = u32::try_from(
                    (programs.len() - offset)
                        .checked_mul(4)
                        .ok_or(PacketError::Length)?,
                )
                .map_err(|_| PacketError::Length)?;
                engine::check_program_length(len)?;
                if i == 0 {
                    if cp != 0 && first != len {
                        return Err(PacketError::Length);
                    }
                    first = len;
                }
                let prog_offset = u32::try_from(offset.checked_mul(4).ok_or(PacketError::Length)?)
                    .map_err(|_| PacketError::Length)?;
                if list.len() % CHUNK_WORDS == CHUNK_WORDS - 1 {
                    finish_chunk(&mut list);
                }
                list.extend([
                    5 | YIELD | (ALL << 8) | (len << 16) | (1 << 29),
                    prog_offset,
                ]);
                offset = programs.len();
            }
            if consumed != lane.wds {
                return Err(PacketError::Length);
            }
            list.push(NOP | SWITCH);
            let chunks = seal(&mut list)?;
            if cp != 0 && chunks != static_chunks {
                return Err(PacketError::Length);
            }
            static_chunks = chunks;
            ecb.extend(list);
        }
        let context_offset = programs.len().checked_mul(4).ok_or(PacketError::Length)?;
        let context_words = packed_contexts.as_deref().unwrap_or(&lane.contexts);
        programs.extend_from_slice(context_words);
        programs.resize(programs.len().next_multiple_of(CHUNK_WORDS), 0);
        let ecb_offset = programs.len().checked_mul(4).ok_or(PacketError::Length)?;
        programs.extend(ecb);
        let bytes = programs
            .len()
            .checked_mul(4)
            .ok_or(PacketError::Length)?
            .next_multiple_of(PAGE);
        let bytes_u32 = u32::try_from(bytes).map_err(|_| PacketError::Length)?;
        let offset = self.image.len();
        let base = self
            .storage
            .subspan(offset as u64, bytes as u64)
            .map_err(|_| PacketError::CommandSpace)?
            .address();
        if !base.is_multiple_of(PAGE as u64)
            || !core_span(base as u32, bytes_u32)
            || !device_span(base, bytes_u32)
            || (base as u32).checked_add(bytes_u32 - 1).is_none()
        {
            return Err(PacketError::Address);
        }
        let job = Job {
            group,
            program: base,
            program_bytes: first,
            context: Some(base + context_offset as u64),
            ecb: (base + ecb_offset as u64) as u32,
            per_engine,
            completions: group.expected_completions(),
        };
        job.validate()?;
        self.image.resize(offset + bytes, 0);
        chain::write_words(&mut self.image[offset..], &programs)?;
        Ok((job, dynamic_chunks, static_chunks))
    }

    #[cfg(test)]
    pub(super) fn pipeline_job_for_test(
        &mut self,
        nodes: &[Node],
        lane: &Lane,
        group: Group,
        gates: [Vec<u32>; 2],
        limit: usize,
    ) -> Result<(Job, u32, u32)> {
        self.pipeline_job(nodes, lane, group, gates, limit, false)
    }
}

#[cfg(test)]
pub(super) fn test_full_mme_lane(nodes: &[Node]) -> Lane {
    let mut batch = Batch::default();
    for (id, node) in nodes.iter().enumerate() {
        batch.add(id, node, M).unwrap();
    }
    let [mme, _] = batch.lanes;
    mme
}
