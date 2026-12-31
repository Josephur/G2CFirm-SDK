// SPDX-License-Identifier: MIT OR Apache-2.0
//! Split only between complete signal groups. Every boundary describes
//! cumulative progress from the same activation, before the final clear.
use super::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Window {
    pub(crate) end: u32,
    pub(crate) counters: [u32; 2],
    pub(crate) edma: u32,
    pub(crate) edma_bank: u32,
    pub(crate) stock: u32,
    pub(crate) routed: u32,
}

#[derive(Default)]
pub(super) struct Partition {
    depth: u32,
    first_window_reserve: u32,
    stock_only: bool,
    pair_relays: bool,
    candidate: bool,
    progress: Window,
    windows: Vec<Window>,
}

impl Partition {
    pub(super) fn is_stock_only(&self) -> bool {
        self.stock_only
    }

    pub(super) fn stock_only(depth: u32) -> Self {
        Self {
            depth,
            stock_only: true,
            ..Self::default()
        }
    }

    pub(super) fn with_first_window_reserve(mut self, reserve: u32) -> Self {
        self.first_window_reserve = reserve;
        self
    }

    pub(super) fn new(signaling: Signaling) -> Self {
        match signaling {
            Signaling::Fused {
                table: Some(_),
                depth,
                ..
            } => Self {
                depth,
                ..Self::default()
            },
            Signaling::CompactWindowed(_, policy) => Self {
                depth: policy.depth,
                pair_relays: policy.pair_relays,
                ..Self::default()
            },
            _ => Self::default(),
        }
    }

    // Only the first node of a new run is adjacent to the previous
    // signal. Require its own monitor list to wait for that exact value.
    pub(super) fn before_tpc(&mut self, dag: &Dag, after: &[usize], signals: &[(u32, u32)]) {
        if self.pair_relays && dag.increments() == self.progress.end {
            let sob = Group::Tpc as u32;
            let target = dag.counters[sob as usize];
            self.candidate = target != 0 && after.iter().any(|&id| signals[id] == (sob, target));
        }
    }

    pub(super) fn depth(&self) -> u32 {
        self.depth
    }

    pub(super) fn fits_group(&self, credits: u32) -> bool {
        let limit = self.depth.saturating_sub(if self.windows.is_empty() {
            self.first_window_reserve
        } else {
            0
        });
        self.depth == 0 || credits < limit
    }

    // Each unpaired TPC list costs one barrier, plus its own MME relay
    // if the actual gates release workers. A matrix costs one per tile,
    // or one for the two parts of a paired reduction. Reserve a single
    // trailing signal only if a member of this group needs one.
    pub(super) fn fits_work(&self, dag: &Dag, op: &Operation, gated: bool, signal: bool) -> bool {
        let work = match op {
            Operation::Tpc(_) => 1 + u32::from(gated),
            Operation::ExternalSignal(_) | Operation::ExternalWait(_) => 1,
            _ => validate::stock_counts(op).1,
        };
        self.depth == 0
            || dag
                .increments()
                .checked_sub(self.progress.end)
                .and_then(|used| used.checked_add(work))
                .and_then(|used| used.checked_add(u32::from(signal)))
                .is_some_and(|total| self.fits_group(total))
    }

    // Each tile takes one dispatch here. Name a product that can never fit
    // instead of failing at its boundary.
    pub(super) fn check_product(
        &self,
        dag: &Dag,
        node: usize,
        op: &Operation,
        signal: bool,
    ) -> Result<()> {
        let tiles = validate::stock_counts(op).1;
        if tiles < 2 || self.fits_work(dag, op, false, signal) {
            return Ok(());
        }
        let product = dispatch_map::WideProduct {
            node,
            tiles,
            completions: tiles,
        };
        Err(product.exceeds(tiles + u32::from(signal), self.depth))
    }

    pub(super) fn stock(&mut self, op: &Operation) {
        // Validation has bounded the sum over every stock operation.
        if self.depth != 0 {
            self.progress.stock += validate::stock_counts(op).0;
        }
    }

    pub(super) fn boundary(&mut self, dag: &mut Dag, routed: u32) -> Result<()> {
        if self.depth == 0 {
            return Ok(());
        }
        let mut end = dag.increments();
        let cur_limit = self.depth.saturating_sub(if self.windows.is_empty() {
            self.first_window_reserve
        } else {
            0
        });
        if end <= self.progress.end || end - self.progress.end >= cur_limit {
            return Err(PacketError::Completion);
        }
        // Greedily extend the last window while retaining one free CG slot.
        let start = if self.windows.len() < 2 {
            0
        } else {
            self.windows[self.windows.len() - 2].end
        };
        let win_limit = self.depth.saturating_sub(if start == 0 {
            self.first_window_reserve
        } else {
            0
        });
        // The TPC signal remains behind the producer's B2B fence. The
        // relay can arm before or after that signal because its monitor
        // waits for >= target. Both lists must finish before the consumer.
        // Never join groups across a drain or change the command image.
        if std::mem::take(&mut self.candidate)
            && end - start <= win_limit
            && pair_static_lists(dag, self.progress.end as usize)
        {
            end -= 1;
        }
        self.progress.end = end;
        self.progress.counters = dag.counters();
        self.progress.edma = dag.edma_counter();
        self.progress.edma_bank = dag.edma_counters()[1];
        self.progress.routed += routed;
        if end - start < win_limit && !self.windows.is_empty() {
            self.windows.pop();
        }
        self.windows.push(self.progress);
        Ok(())
    }

    pub(super) fn finish(self, dag: &mut Dag) -> Result<()> {
        if self.depth == 0 {
            return Ok(());
        }
        let (stock, routed, reset) = match (&dag.compact, self.stock_only) {
            (Some(plan), false) => (plan.passthrough_wds, plan.compact_wds, plan.resets_wd_seq),
            (None, true) if dag.edma_workers() == 0 => (dag.stock_mme_wds, 0, false),
            _ => return Err(PacketError::Sync),
        };
        if self.progress
            != (Window {
                end: dag.increments(),
                counters: dag.counters(),
                edma: dag.edma_counter(),
                edma_bank: dag.edma_counters()[1],
                stock,
                routed,
            })
        {
            return Err(PacketError::Sync);
        }
        if self.windows.len() > 1 {
            if reset {
                if self.progress.edma == 0 {
                    return Err(PacketError::Sync);
                }
                // A copy-only prefix or suffix can split even a one-train
                // graph into multiple windows. Static MME relays must not
                // reset the cumulative cursor at those boundaries.
                use g2cf_proto::mme_indirect::{
                    CTRL_FLAG_RESET_ON_DISPATCH_ECB, validate_ctrl_config,
                };
                let plan = dag.compact.as_mut().ok_or(PacketError::Sync)?;
                plan.cfg.flags &= !CTRL_FLAG_RESET_ON_DISPATCH_ECB;
                plan.resets_wd_seq = false;
                validate_ctrl_config(&plan.cfg).map_err(|_| PacketError::Sync)?;
            }
            dag.windows = self.windows;
        }
        Ok(())
    }
}

// The checked encoder only emits a static TPC broadcast for a signal,
// and only emits paired static MME programs for a 24-worker relay.
// Reuse the original jobs, recipes, monitor arms and per-engine contexts.
fn pair_static_lists(dag: &mut Dag, i: usize) -> bool {
    let [
        Dispatch::Single(signal, 1, 1),
        Dispatch::Single(relay, 1, 1),
    ] = dag.dispatches[i - 1..=i]
    else {
        return false;
    };
    if signal.group != Group::Tpc
        || signal.context.is_some()
        || signal.per_engine
        || signal.program_bytes != 16
        || relay.group != Group::Mme
        || relay.context.is_some()
        || !relay.per_engine
    {
        return false;
    }
    dag.dispatches[i - 1] = Dispatch::Fused([(signal, 1, 1), (relay, 1, 1)]);
    dag.dispatches.remove(i);
    true
}

impl Dag {
    // A dispatch includes its ALLOC/DISPATCH_BARRIER pair and all jobs.
    // No device command or dependency is changed by a doorbell boundary.
    // At most one third of the CG per doorbell leaves two earlier portions
    // eligible to execute while the oldest credits are reclaimed.
    /// Completions in each compute publication of this joined exchange
    /// graph. Use depth 128 for the standard compute group. The session
    /// checks the actual binding and encodes at the live ring position.
    /// Returns an error for a graph without an external exchange.
    pub fn exchange_window_increments(&self, depth: u32) -> Result<Vec<u32>> {
        let cg = Completion {index:1,tdr:true,force_order_inc:1};
        let batches = self.exchange_batches(Ccb::new(0,256,64)?,1,cg,[4,24],depth)?;
        Ok(batches.into_iter().map(|(_,n)| n).collect())
    }

    // A joined exchange has a single final audit, including for routed
    // graphs with diagnostic windows. Preserve the small-program bytes.
    pub(crate) fn exchange_batches(&self, first: Ccb, stream: u32, cg: Completion,
        counts: [u32;2], depth: u32) -> Result<Vec<(Vec<u32>,u32)>> {
        if self.external_exchanges()==0 { return Err(PacketError::Job); }
        if self.increments() < depth {
            let words = self.enqueue(first,stream,cg,counts,depth)?.finish()?;
            Ok(vec![(words,self.increments())])
        } else {
            self.stream_batches(first,stream,cg,counts,depth)
        }
    }

    pub(crate) fn stream_batches(
        &self,
        first: Ccb,
        stream: u32,
        cg: Completion,
        counts: [u32; 2],
        depth: u32,
    ) -> Result<Vec<(Vec<u32>, u32)>> {
        if !first.words.is_empty()
            || first.requires_drain
            || self.dispatches.is_empty()
            || depth < 2
        {
            return Err(PacketError::Sync);
        }
        let mut pi = first.start;
        let mut batches = Vec::new();
        let step = ((depth - 1) / 3).clamp(1, 127) as usize;
        let prefix = self.dynamic_prefix_dispatch()?;
        for (i, lists) in self.dispatches.chunks(step).enumerate() {
            let mut combined;
            let slice = if i == 0 {
                if let Some(p) = prefix {
                    combined = Vec::with_capacity(lists.len() + 1);
                    combined.push(p);
                    combined.extend_from_slice(lists);
                    combined.as_slice()
                } else {
                    lists
                }
            } else {
                lists
            };
            let words = Self::encode(
                slice,
                Ccb::new(pi, 256, first.quantum)?,
                stream,
                cg,
                counts,
                depth,
            )?
            .finish()?;
            pi = pi.wrapping_add((words.len() * 4) as u32);
            batches.push((words, slice.len() as u32));
        }
        Ok(batches)
    }

    /// Pre-encode all windows at the exact fetch offsets they will use.
    /// A fresh builder is required after every synchronous drain.
    pub(crate) fn window_ccbs(
        &self,
        first: Ccb,
        stream: u32,
        cg: Completion,
        counts: [u32; 2],
        depth: u32,
    ) -> Result<Vec<Ccb>> {
        if !first.words.is_empty() || first.requires_drain || self.windows.len() < 2 {
            return Err(PacketError::Sync);
        }
        let mut pi = first.start;
        let mut start = 0;
        let mut out = Vec::with_capacity(self.windows.len());
        let prefix = self.dynamic_prefix_dispatch()?;
        for (i, w) in self.windows.iter().enumerate() {
            let lists = self
                .dispatches
                .get(start..w.end as usize)
                .ok_or(PacketError::Length)?;
            let mut combined;
            let slice = if i == 0 {
                if let Some(p) = prefix {
                    combined = Vec::with_capacity(lists.len() + 1);
                    combined.push(p);
                    combined.extend_from_slice(lists);
                    combined.as_slice()
                } else {
                    lists
                }
            } else {
                lists
            };
            let ccb = Self::encode(
                slice,
                Ccb::new(pi, 256, first.quantum)?,
                stream,
                cg,
                counts,
                depth,
            )?;
            let bytes = (ccb.words.len() * 4).next_multiple_of(ccb.quantum as usize);
            pi = pi.wrapping_add(bytes as u32);
            out.push(ccb);
            start = w.end as usize;
        }
        if start != self.dispatches.len() {
            return Err(PacketError::Length);
        }
        Ok(out)
    }
}
