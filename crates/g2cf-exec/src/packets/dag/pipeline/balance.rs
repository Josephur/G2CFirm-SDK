// SPDX-License-Identifier: MIT OR Apache-2.0
//! Move list boundaries without moving work. A full list can separate a
//! producer from its consumer, forcing an extra signal or a TPC relay.
//! Consider earlier cuts, then compare the two actual encodings.

use super::*;

#[derive(Default)]
struct Step<'a> {
    mme: usize,
    tpc: Option<&'a Launch>,
}

struct Layout<'a> {
    steps: Vec<Step<'a>>,
    crossing: Vec<usize>,
}

impl<'a> Layout<'a> {
    fn new(nodes: &'a [Node], order: &[ScheduleStep], tiled: bool) -> Option<Self> {
        let mut position = vec![usize::MAX; nodes.len()];
        let mut steps = Vec::with_capacity(order.len());
        // An edge from step p to q crosses the cuts p+1 through q.
        // Track the furthest consumer separately in each direction.
        let mut reach = vec![[0; 2]; order.len() + 1];
        for (i, step) in order.iter().enumerate() {
            let mut size = Step::default();
            for id in planning::ids(std::slice::from_ref(step)) {
                position[id] = i;
                let lane = match &nodes[id].op {
                    Operation::Gemm(g) if g.tile_count() == 1 => 1,
                    Operation::Gemm(g) if tiled => mixed_tiles(g)?,
                    Operation::Fp32(g) if g.tile_count() == 1 => 1,
                    Operation::Fp32(g) if tiled => fp32_tiles(g)?,
                    Operation::Reduction(_) => 2,
                    Operation::CompactMme(c) => c.slots() as usize,
                    Operation::Tpc(t) => {
                        size.tpc = Some(t);
                        0
                    }
                    _ => return None,
                };
                size.mme += lane;
                let tpc = lane == 0;
                for &parent in &nodes[id].after {
                    if tpc != matches!(nodes[parent].op, Operation::Tpc(_)) {
                        let start = position[parent].checked_add(1)?;
                        let end = &mut reach[start][usize::from(tpc)];
                        *end = (*end).max(i);
                    }
                }
            }
            steps.push(size);
        }
        let mut crossing = vec![0; reach.len()];
        let mut last = [0; 2];
        for (i, ends) in reach.into_iter().enumerate().skip(1) {
            for dir in [0, 1] {
                last[dir] = last[dir].max(ends[dir]);
                crossing[i] += usize::from(last[dir] >= i);
            }
        }
        Some(Self { steps, crossing })
    }

    // Cost is a hint. Cumulative waits may already cover a crossing.
    // Score one unit per work dispatch and one per direction crossing
    // its end. On ties prefer fewer lists, then the longest first list.
    // A prefix has at most 2 * LONG_LIMIT steps. Use O(n) scratch.
    fn widths(&self) -> Option<Vec<usize>> {
        let n = self.steps.len();
        let mut best = vec![(usize::MAX, usize::MAX); n + 1];
        let mut widths = vec![0; n];
        best[n] = (0, 0);
        for start in (0..n).rev() {
            let (mut mme, mut tpc, mut previous) = (0, 0, None);
            for (j, step) in self.steps.iter().enumerate().skip(start) {
                mme += step.mme;
                if let Some(t) = step.tpc {
                    if previous.is_some_and(|p| t.requires_fresh_list(p)) {
                        break;
                    }
                    previous = Some(t);
                    tpc += 1;
                }
                if mme > LONG_LIMIT || tpc > LONG_LIMIT {
                    break;
                }
                // mixed_prefix needs two nodes. A fused publication
                // and its reader already provide both in one step.
                if start == j && (mme == 0 || tpc == 0) {
                    continue;
                }
                let end = j + 1;
                let (score, lists) = best[end];
                if score != usize::MAX {
                    let key = (1 + self.crossing[end] + score, 1 + lists);
                    if key <= best[start] {
                        best[start] = key;
                        widths[start] = end - start;
                    }
                }
            }
        }
        (best[0].1 > 1 && best[0].1 < usize::MAX).then_some(widths)
    }
}

impl Dag {
    pub(in super::super) fn balance_mixed(
        self,
        plan: &chains::Grouped<'_>,
        order: &[ScheduleStep],
        pool: &SyncPool,
        signaling: Signaling,
        policy: Fusion,
        parallel: &parallel::Plan,
    ) -> Self {
        let Some(compact) = self.compact.as_ref() else {
            return self;
        };
        // A credit can be just a final signal. Moving that signal alone
        // regressed some chains. Only the repeated MME-to-TPC releases
        // improved both execution orders. The credit policy is explicit.
        let relays = |d: &Dag| {
            d.dispatch_map
                .iter()
                .filter(|op| matches!(op, DispatchInfo::TpcRelay | DispatchInfo::SignalAndRelay))
                .count()
        };
        let tiled = policy == Fusion::TiledMixed;
        let throughput = policy == Fusion::MixedThroughput || tiled;
        if (throughput && relays(&self) < 2)
            || compact.resets_wd_seq
            || !Partition::new(signaling).fits_group(4)
            || (compact.total_mme_wds as usize <= LONG_LIMIT && order.len() <= LONG_LIMIT)
        {
            return self;
        }
        let Some(widths) = Layout::new(plan.nodes, order, tiled).and_then(|s| s.widths()) else {
            return self;
        };
        // The original graph has already passed all checks. Nothing has
        // been uploaded. Build with independent cursors, bounds and waits.
        let mut alt = Dag::empty(
            self.storage,
            self.needs_h6,
            self.compact.clone(),
            self.stock_mme_wds,
        );
        alt.configuration.clone_from(&self.configuration);
        alt.short_mme_programs = self.short_mme_programs;
        alt.parallel = parallel.clone();
        alt.compile_bases = self.compile_bases.clone();
        alt.sram_footprint = self.sram_footprint;
        let mut signals = Signals::new(plan.nodes, order, signaling);
        let mut partition = Partition::new(signaling);
        let mut start = 0;
        while start < order.len() {
            let count = widths[start];
            let end = start + count;
            if count == 0
                || alt.mixed_prefix(
                    plan,
                    &order[start..end],
                    pool,
                    &mut signals,
                    &mut partition,
                    tiled,
                ) != Ok(count)
            {
                return self;
            }
            start = end;
        }
        if alt.increments() < self.increments()
            && alt.image.len() <= self.image.len()
            && alt.issued_mme_wds == compact.total_mme_wds
            && alt.parallel.finish().is_ok()
            && partition.finish(&mut alt).is_ok()
            && alt.windows.len() <= self.windows.len()
            && alt.index_linear(plan.nodes).is_ok()
            && (!throughput || relays(&self) >= relays(&alt) + 2)
        {
            alt
        } else {
            self
        }
    }
}
