// SPDX-License-Identifier: MIT OR Apache-2.0
//! Equal-input comparisons of the two Compact overlaps, separately and
//! together, and of separate stock product lists between trains.
//! All edges are fixed by this fixture before either lowering.
use super::*;
use crate::runtime::dag::attribution::Boundary;
use crate::{
    packets::dag::{DispatchInfo, WorkKind},
    trace::{self, Engine},
};

#[derive(Clone, Copy, Debug)]
enum Fork {
    Publisher,
    Train,
    Both,
    Products,
}

impl Fork {
    fn lead(self, i: usize) -> bool {
        // Stage zero shares the original A with the routed train.
        i != 0 && matches!(self, Self::Publisher | Self::Both)
    }

    fn post(self, i: usize) -> usize {
        if matches!(self, Self::Publisher | Self::Products) {
            0
        } else {
            1 + i % 8
        }
    }

    fn graph(
        self,
        d: &Data<'_>,
        b: &DagBinder<'_>,
        dst: ResidentBuffer,
        n: usize,
    ) -> Result<Vec<Node>> {
        // Reuse the operands and independent oracle of the capacity test.
        // A stage joins all preceding branches. Alternate an MME producer
        // (24 releases) and a TPC producer (two-CP waits) at the first fork.
        let mut nodes = Vec::new();
        let mut after = Vec::new();
        for i in 0..n {
            let mut ops = d
                .bind(b, i..i + 1)?
                .into_iter()
                .map(|v| v.op)
                .collect::<Vec<_>>();
            let trains = ops.split_off(ops.len() - 2);
            let writer = ops.pop().ok_or("missing publisher")?;
            let mut aux = ops.split_off(prefix(i));
            let post = aux.split_off(aux.len() - self.post(i));
            let lead = if self.lead(i) { ops.pop() } else { None };
            let gate = if lead.is_some() && i.is_multiple_of(2) {
                ops.pop()
            } else {
                None
            };
            if matches!(self, Self::Products) {
                // Each product reads the same prior train result. The
                // first auxiliary launch waits for every destination.
                let start = nodes.len();
                nodes.extend(ops.drain(..).map(|op| Node {
                    op,
                    after: after.clone(),
                }));
                after = (start..nodes.len()).collect();
            }
            for op in ops.into_iter().chain(aux).chain(gate) {
                nodes.push(Node { op, after });
                after = vec![nodes.len() - 1];
            }
            let parallel = lead.map(|op| {
                nodes.push(Node {
                    op,
                    after: after.clone(),
                });
                nodes.len() - 1
            });
            let w = nodes.len();
            nodes.push(Node { op: writer, after });
            for op in trains {
                nodes.push(Node {
                    op,
                    after: (w..nodes.len()).collect(),
                });
            }
            after = vec![w + 2];
            after.extend(parallel);
            // Each auxiliary TPC is disjoint from the second train. Its
            // first WD waits for the first train, including the publication.
            let mut prev = w + 1;
            for op in post {
                nodes.push(Node {
                    op,
                    after: vec![prev],
                });
                prev = nodes.len() - 1;
            }
            if prev != w + 1 {
                after.push(prev);
            }
        }
        nodes.push(d.tail(n, dst, after)?);
        Ok(nodes)
    }

    // Build the independent list counts from the fixture layout. The
    // trailing TPCs of a stage share an ordinary section with the next
    // prefix. With the larger limit all prefixes fit next to an
    // eight-slot train. Count DAG nodes, not physical descriptors.
    fn pipeline(self, n: usize, limit: usize, attach: bool) -> Vec<[usize; 2]> {
        let mut result = vec![];
        let mut post = 0;
        for i in 0..=n {
            let lead = usize::from(i < n && self.lead(i)) * (1 + usize::from(i.is_multiple_of(2)));
            let mut current = [0; 2];
            let mut append = |lane: usize, count| {
                for _ in 0..count {
                    if current[lane] == limit {
                        result.push(current);
                        current = [0; 2];
                    }
                    current[lane] += 1;
                }
            };
            append(1, post);
            if i == n {
                append(0, 1);
                result.push(current);
                break;
            }
            append(0, prefix(i) - lead);
            post = self.post(i);
            append(1, extra(i % STAGES) - post);
            append(0, lead);
            if attach {
                // One writer, one intact train. The remaining train
                // stays behind the physical fence of the first.
                result.push([current[0] + 1, current[1] + 1]);
            } else {
                result.extend([current, [1, 1]]);
            }
            result.push([1, 0]);
        }
        result
    }

    // Independent stream of physical reservations and logical node
    // counts. The writer and first eight-slot train are indivisible.
    fn mixed(self, n: usize) -> Vec<[usize; 2]> {
        let mut result = Vec::new();
        let mut logical = [0, 0];
        let mut slots = [0, 0];
        let mut append = |m: usize, t: usize| {
            if slots[0] + m > 64 || slots[1] + t > 64 {
                result.push(logical);
                logical = [0, 0];
                slots = [0, 0];
            }
            slots[0] += m;
            slots[1] += t;
            logical[0] += usize::from(m != 0);
            logical[1] += t;
        };
        for i in 0..n {
            let lead = usize::from(self.lead(i)) * (1 + usize::from(i.is_multiple_of(2)));
            for _ in 0..prefix(i) - lead {
                append(1, 0);
            }
            for _ in 0..extra(i % STAGES) - self.post(i) {
                append(0, 1);
            }
            for _ in 0..lead {
                append(1, 0);
            }
            append(8, 1);
            append(8, 0);
            for _ in 0..self.post(i) {
                append(0, 1);
            }
        }
        append(1, 0);
        result.push(logical);
        result
    }

    fn expected(self, n: usize, arm: usize) -> ([usize; 2], [usize; 2]) {
        let mut lists = [1, 0];
        let mut pairs = [0, 0];
        for i in 0..n {
            let lead = usize::from(arm == 1 && self.lead(i));
            let post = self.post(i);
            pairs[0] += lead;
            pairs[1] += usize::from(arm == 1 && post > 0);
            lists[0] += if arm == 1 && matches!(self, Self::Products) {
                3
            } else {
                prefix(i) + 2 - lead
            };
            lists[1] += 1 + (extra(i % STAGES) - post).div_ceil(8) + usize::from(post != 0);
        }
        (lists, pairs)
    }
}

struct Check<'a> {
    d: Data<'a>,
    dst: ResidentBuffer,
    n: usize,
    trial: PairTrial,
}

impl Check<'_> {
    fn stage(&self, s: &mut DagSession, step: u32) -> Result<Vec<G2cfMmeCompactSlot>> {
        let d = &self.d;
        let input = source(step);
        s.upload(d.writer.routes, &d.initial_routes())?;
        s.upload(d.writer.source, &encode_slots(&input))?;
        for buf in [d.stock, d.aux.routes, d.out, self.dst] {
            s.upload(buf, &vec![POISON; buf.bytes() as usize])?;
        }
        Ok(input)
    }

    fn verify(&self, s: &mut DagSession, input: &[G2cfMmeCompactSlot]) -> Result<()> {
        let d = &self.d;
        let row = d.check(s, input, self.n)?;
        let mut want = vec![POISON; self.dst.bytes() as usize];
        for (v, chunk) in row.chunks_exact(2).zip(want[GUARD..].chunks_exact_mut(4)) {
            chunk.copy_from_slice(&[0, 0, v[0], v[1]]);
        }
        if s.download(self.dst)? != want || s.download(d.a)? != d.ds.build_a(SHAPE, 8, 1) {
            return Err("parallel input, tail or guard mismatch".into());
        }
        Ok(())
    }

    fn marked(
        &self,
        s: &mut DagSession,
        p: &PreparedDag,
        lists: [usize; 2],
        ranks: &[usize],
        rounds: u32,
    ) -> Result<()> {
        let free = s.free_command_pages();
        let mut plan = s.prepare_queue_trace(&[p])?;
        let mut ticks = [const { Vec::new() }; 5];
        let mut samples = vec![];
        let mut partitions = vec![];
        let stock = 1 + (0..self.n).map(prefix).sum::<usize>() as u32;
        let routed = 16 * self.n as u32;
        for step in 0..rounds {
            let input = self.stage(s, step + 137)?;
            let cursor = s.mme_counters()?.ok_or("missing MME counters")?[0].wd_seq;
            let reset = !cursor.is_multiple_of(stock + routed);
            let before = s.completions();
            let cap = s.run_attributed_queues(&mut plan)?;
            let q = &cap.capture.queues;
            let mut bins = [0u64; 6];
            for t in &cap.dispatches {
                let i = match t.workers.len() {
                    2 => 0,
                    24 => 1,
                    26 => 2,
                    _ => return Err("unexpected marked rank count".into()),
                };
                bins[i] += t.exclusive_ticks;
            }
            bins[3] = cap.shared_ticks;
            for g in &cap.gaps {
                let i = match g.boundary {
                    Boundary::WithinWindow => 4,
                    Boundary::BetweenWindows => 5,
                    Boundary::BetweenPrograms => return Err("unexpected program change".into()),
                };
                bins[i] += g.ticks.end - g.ticks.start;
            }
            if bins.iter().sum::<u64>() != q.coverage.span_ticks
                || bins[4] + bins[5] != q.coverage.ticks[0]
            {
                return Err("incorrect queue time partition".into());
            }
            partitions.push((q.coverage.span_ticks, bins));
            replay::audit::check_lists(q, std::iter::once(lists))?;
            let map = p.dispatch_map().ok_or("no dispatch map")?;
            let mut work = 0;
            let mut workers = q.workers.iter().peekable();
            for (i, entry) in map.iter().enumerate() {
                let mut n = 0;
                while workers.next_if(|w| w.dispatch == i).is_some() {
                    n += 1;
                }
                let expected = match *entry {
                    DispatchInfo::Work { group, tile: 0 } if group == work => {
                        work += 1;
                        *ranks.get(group).ok_or("unexpected group index")?
                    }
                    DispatchInfo::Work { .. } => return Err("unexpected tile or group".into()),
                    DispatchInfo::Signal(_)
                    | DispatchInfo::TpcRelay
                    | DispatchInfo::SignalAndRelay => 0,
                };
                if n != expected {
                    return Err(format!("dispatch {i} has {n} ranks, expected {expected}").into());
                }
            }
            if workers.next().is_some() || work != ranks.len() {
                return Err("incomplete dispatch index".into());
            }
            let r = &q.profile.runs[0].report;
            let credits = p.increments() + u32::from(reset);
            if r.sobs[..2] != p.counters()
                || r.sobs[2..] != [0; 6]
                || (r.mme_patched, r.mme_skipped, r.mme_passthrough) != (routed, 0, stock)
                || r.compute_increments != credits
                || delta(s.completions(), before)
                    != [
                        u64::from(credits),
                        0,
                        1 + p.window_increments().len() as u64,
                    ]
            {
                return Err(format!("wide capture counters {r:?}").into());
            }
            let c = &q.coverage;
            samples.push((q.profile.started, c.origin));
            for (bin, t) in ticks.iter_mut().zip([
                c.span_ticks,
                c.union_ticks(Engine::Mme),
                c.union_ticks(Engine::Tpc),
                c.ticks[3],
                c.ticks[0],
            ]) {
                bin.push(t);
            }
            self.verify(s, &input)?;
        }
        if rounds > 1 {
            let (start, a) = samples[0];
            let (end, b) = samples[samples.len() - 1];
            let hz = trace::calibrate(a, b, end.duration_since(start))?;
            if !(49_500_000..=50_500_000).contains(&hz) {
                return Err("wide QMAN calibration".into());
            }
            let us = ticks.map(|mut v| {
                v.sort_unstable();
                v[v.len() / 2] as f64 * 1e6 / hz as f64
            });
            println!("OVERLAP QMAN_Hz={hz} queue_us [span, MME, TPC, both, uncovered]={us:.3?}");
            // All six bins come from the same median-span capture.
            partitions.sort_by_key(|p| p.0);
            let bins = partitions[partitions.len() / 2]
                .1
                .map(|t| t as f64 * 1e6 / hz as f64);
            println!(
                "OVERLAP partition_us [mme_list, tpc_list, pair, shared, within_gap, window_gap]={bins:.3?}"
            );
        }
        s.release_queue_trace(plan)?;
        if s.free_command_pages() != free {
            return Err("wide marker page leak".into());
        }
        Ok(())
    }

    fn bench(&self, s: &mut DagSession, fork: Fork, reverse: bool, smoke: bool) -> Result<()> {
        let n = self.n;
        let graph = |b: &DagBinder<'_>| fork.graph(&self.d, b, self.dst, n);
        let order = [0, 1].map(|i| i ^ usize::from(reverse));
        let mut programs = Vec::new();
        let mut list_counts = [[0; 2]; 2];
        let mut ranks = [Vec::new(), Vec::new()];
        for arm in order {
            let p = match (self.trial, arm) {
                (PairTrial::Wide, 0) => s.prepare_planned_fast_sync(graph)?,
                (PairTrial::Sync, 1) | (PairTrial::Pipeline, 0) => s.prepare_routed_sync(graph)?,
                (PairTrial::Pipeline, 1) | (PairTrial::PipelineBytes, 0) => {
                    s.prepare_pipelined(graph)?
                }
                (PairTrial::RoutedPipeline, 0) => s.prepare_long_pipeline(graph)?,
                (PairTrial::RoutedPipeline, 1) | (PairTrial::MixedPipeline, 0) => {
                    s.prepare_routed_pipeline(graph)?
                }
                (PairTrial::MixedPipeline, 1) | (PairTrial::ReusedContexts, 0) => {
                    // This control checks the fill-to-64 cuts independently.
                    // The reuse arm must change only context loads.
                    s.prepare_greedy_mixed_pipeline(graph)?
                }
                (PairTrial::ReusedContexts, 1) => s.prepare_reused_contexts(graph)?,
                (PairTrial::PipelineBytes, 1) => s.prepare_pipelined_short(graph)?,
                (PairTrial::StockBytes, 0) => s.prepare_long_runs(graph)?,
                (PairTrial::StockBytes, 1) => s.prepare_short_programs(graph)?,
                (PairTrial::Wide, 1) | (PairTrial::Sync, 0) => s.prepare_wide_pairs(graph)?,
                _ => return Err("unknown comparison arm".into()),
            };
            let windows = p.window_increments();
            if p.compact_records() != Some((3 * n + 1) as u32)
                || windows.iter().any(|&w| !(1..128).contains(&w))
                || windows.iter().sum::<u32>() != p.increments()
            {
                return Err("unexpected record or window count".into());
            }
            if (self.trial == PairTrial::Pipeline && arm == 1)
                || matches!(
                    self.trial,
                    PairTrial::PipelineBytes
                        | PairTrial::RoutedPipeline
                        | PairTrial::MixedPipeline
                        | PairTrial::ReusedContexts
                )
            {
                let expected = match self.trial {
                    PairTrial::ReusedContexts => fork.mixed(n),
                    PairTrial::MixedPipeline if arm == 1 => fork.mixed(n),
                    PairTrial::MixedPipeline => fork.pipeline(n, 64, true),
                    PairTrial::RoutedPipeline => fork.pipeline(n, 64, arm == 1),
                    _ => fork.pipeline(n, 20, false),
                };
                let map = p.dispatch_map().ok_or("missing pipeline map")?;
                let mut begin = 0;
                for (i, entry) in map.iter().enumerate() {
                    let DispatchInfo::Work { group, tile } = *entry else {
                        continue;
                    };
                    let [m, t] = *expected.get(group).ok_or("extra pipeline list")?;
                    if tile != 0
                        || group != ranks[arm].len()
                        || !p
                            .dispatch_nodes(i)
                            .is_some_and(|ids| ids.iter().copied().eq(begin..begin + m + t))
                    {
                        return Err(format!("unexpected pipeline group {group} at {i}").into());
                    }
                    begin += m + t;
                    list_counts[arm][0] += usize::from(m != 0);
                    list_counts[arm][1] += usize::from(t != 0);
                    ranks[arm].push(2 * usize::from(m != 0) + 24 * usize::from(t != 0));
                }
                if p.schedule_report().is_some()
                    || p.independent_pairs() != 0
                    || ranks[arm].len() != expected.len()
                    || !p
                        .tpc_train_lengths()
                        .iter()
                        .copied()
                        .eq(expected.iter().filter(|v| v[1] > 1).map(|v| v[1] as u8))
                {
                    return Err("unexpected ordinary work list or publication".into());
                }
                println!(
                    "OVERLAP {fork:?} arm={arm} stages={n} nodes={begin} lists={:?} pipeline pages={} credits={} SOB={:?} windows={}",
                    list_counts[arm],
                    p.command_pages(),
                    p.increments(),
                    p.counters(),
                    windows.len()
                );
                programs.push(p);
                continue;
            }
            let report = p.schedule_report().ok_or("missing overlap diagnostics")?;
            let mut pairs = [0; 2];
            let mut widths = Vec::new();
            for group in &report.groups {
                match group.kind {
                    WorkKind::PublicationWithProduct { .. } => pairs[0] += 1,
                    WorkKind::IndependentCompact { .. } => pairs[1] += 1,
                    WorkKind::MatrixRun => widths.push(group.nodes.len()),
                    _ => {}
                }
            }
            let (lists, expected) =
                fork.expected(n, arm | usize::from(self.trial != PairTrial::Wide));
            list_counts[arm] = lists;
            ranks[arm].extend(report.groups.iter().map(|g| match g.kind {
                WorkKind::Matrix | WorkKind::MatrixRun => 2,
                WorkKind::Tpc(_) => 24,
                _ => 26,
            }));
            println!(
                "OVERLAP {fork:?} arm={arm} stages={n} nodes={} lists={lists:?} pairs={pairs:?} pages={} credits={} SOB={:?} windows={}",
                report.order().count(),
                p.command_pages(),
                p.increments(),
                p.counters(),
                windows.len()
            );
            let runs =
                if (self.trial != PairTrial::Wide || arm == 1) && matches!(fork, Fork::Products) {
                    n
                } else {
                    0
                };
            if !widths.into_iter().eq((0..runs).map(prefix))
                || pairs != expected
                || p.independent_pairs() != pairs[1]
                || !report.order().eq(0..report.validated_order.len())
            {
                return Err(
                    format!("unexpected overlap plan {:?}", report.blocked_compact_pairs).into(),
                );
            }
            programs.push(p);
        }
        if reverse {
            programs.reverse();
        }
        if matches!(self.trial, PairTrial::PipelineBytes | PairTrial::StockBytes) {
            let [full, short] = programs.as_slice() else {
                return Err("missing static program arm".into());
            };
            let old = full.mme_static_program_bytes()?;
            let new = short.mme_static_program_bytes()?;
            println!("REGISTER_BYTES {fork:?} full={old:?} reduced={new:?}");
            if full.schedule_report() != short.schedule_report()
                || full.increments() != short.increments()
                || full.counters() != short.counters()
                || full.window_increments() != short.window_increments()
                || full.dispatch_map() != short.dispatch_map()
                || full.tpc_train_lengths() != short.tpc_train_lengths()
                || full.command_pages() < short.command_pages()
                || !old.into_iter().zip(new).all(|(a, b)| b < a)
                || (0..full.increments() as usize)
                    .any(|i| full.dispatch_nodes(i) != short.dispatch_nodes(i))
            {
                return Err(
                    "short programs changed schedule or failed to shrink both MME programs".into(),
                );
            }
        }
        if self.trial == PairTrial::ReusedContexts {
            let [old, new] = programs.as_slice() else {
                return Err("missing reused-contexts arm".into());
            };
            let old_static = old.mme_static_program_bytes()?;
            let new_static = new.mme_static_program_bytes()?;
            let old_ctx = old.mme_context_dma_stats()?;
            let new_ctx = new.mme_context_dma_stats()?;
            println!("CONTEXT_DMAS {fork:?} full={old_ctx:?} reused={new_ctx:?}");
            if old.schedule_report() != new.schedule_report()
                || old.increments() != new.increments()
                || old.counters() != new.counters()
                || old.window_increments() != new.window_increments()
                || old.dispatch_map() != new.dispatch_map()
                || old.tpc_train_lengths() != new.tpc_train_lengths()
                || list_counts[0] != list_counts[1]
                || ranks[0] != ranks[1]
                || old_static != new_static
                || new.command_pages() > old.command_pages()
                || new_ctx.wds != old_ctx.wds
                || new_ctx.sched_dmas >= old_ctx.sched_dmas
                || new_ctx.dma_bytes >= old_ctx.dma_bytes
                || new_ctx.reused_wds == 0
                || new_ctx.dynamic_chunks >= old_ctx.dynamic_chunks
                || (0..old.increments() as usize)
                    .any(|i| old.dispatch_nodes(i) != new.dispatch_nodes(i))
            {
                return Err(
                    "reused contexts changed schedule/static bytes or failed to reduce MME context DMAs"
                        .into(),
                );
            }
        }
        if self.trial == PairTrial::MixedPipeline {
            let [old, new] = programs.as_slice() else {
                return Err("missing mixed arm".into());
            };
            if new.increments() >= old.increments()
                || new.counters()[0] != 2
                || new.counters()[1] % 24 != 0
                || list_counts[1][0] >= list_counts[0][0]
                || list_counts[1][1] > list_counts[0][1]
            {
                return Err("unexpected mixed list or terminal proof count".into());
            }
        }
        if self.trial == PairTrial::RoutedPipeline {
            let [old, new] = programs.as_slice() else {
                return Err("missing routed arm".into());
            };
            // Every stage moves one publisher into its prefix. Keep
            // the second train and the trailing readback signal.
            if list_counts[0] != list_counts[1].map(|k| k + n)
                || old.increments() < new.increments() + n as u32
                || old.counters() != new.counters()
            {
                return Err("unexpected terminal pipeline accounting".into());
            }
        }
        if self.trial == PairTrial::Sync {
            let [old, new] = programs.as_slice() else {
                return Err("missing sync arm".into());
            };
            // All route writers have two MME readers. Only the two
            // nonterminal, non-reset MME broadcasts per stage may vanish.
            if old.schedule_report() != new.schedule_report()
                || old.increments() != new.increments() + 2 * n as u32
                || old.command_pages() != new.command_pages() + 2 * n
                || old.counters() != [new.counters()[0] + 4 * n as u32, new.counters()[1]]
                || old.window_increments().len() < new.window_increments().len()
            {
                return Err("routed signal comparison changed the work or a required proof".into());
            }
        }
        s.configure_reports(true, true)?;
        if !smoke {
            // Both arms get a real table switch followed by an immediate
            // replay. Alternate plain and profiled calls. Reverse the entire
            // lease order separately so adjacent pairs have equal setup.
            let mut comparisons: [Comparison; 2] = Default::default();
            for step in 0..68u32 {
                if step == 4 {
                    s.set_mme_completion_reports(true)?;
                }
                for arm in order {
                    for (repeat, c) in comparisons.iter_mut().enumerate() {
                        let start = Instant::now();
                        let input = self.stage(s, step + 7 * repeat as u32)?;
                        c.timing[arm].run(s, &[&programs[arm]], step)?;
                        self.verify(s, &input)?;
                        if step >= 4 && step.is_multiple_of(2) {
                            c.full[arm].push(start.elapsed());
                        }
                    }
                }
            }
            for (repeat, c) in comparisons.iter_mut().enumerate() {
                c.report(fork, repeat)?;
            }
        }
        for arm in order {
            println!("OVERLAP {fork:?} trace arm={arm}");
            self.marked(
                s,
                &programs[arm],
                list_counts[arm],
                &ranks[arm],
                if smoke { 1 } else { 9 },
            )?;
        }
        for p in programs {
            s.verify_program(&p)?;
            s.release(p)?;
        }
        Ok(())
    }
}

#[derive(Default)]
struct Comparison {
    timing: [Samples; 2],
    full: [Vec<Duration>; 2],
}

impl Comparison {
    fn report(&mut self, fork: Fork, repeat: usize) -> Result<()> {
        let wins = |a: &[Duration], b: &[Duration]| a.iter().zip(b).filter(|(x, y)| y < x).count();
        let drain = self
            .timing
            .each_ref()
            .map(|t| t.profiled.iter().map(|v| v[4]).collect::<Vec<_>>());
        println!(
            "OVERLAP {fork:?} replay={repeat} wins [plain,drain,full]=[{}, {}, {}]/32",
            wins(&self.timing[0].plain, &self.timing[1].plain),
            wins(&drain[0], &drain[1]),
            wins(&self.full[0], &self.full[1])
        );
        for (arm, t) in self.timing.iter_mut().enumerate() {
            if t.plain.len() != 32
                || self.full[arm].len() != 32
                || t.profiled.len() != 32
                || t.profiled
                    .iter()
                    .any(|r| r[2].is_zero() != (repeat == 1) || !r[3].is_zero())
            {
                return Err("incomplete or mismatched table switch timings".into());
            }
            t.print(arm);
            let (median, p95, _) = percentiles(&mut self.full[arm]);
            println!("OVERLAP arm={arm} full_us={median:.3} p95={p95:.3}");
        }
        Ok(())
    }
}

pub(in super::super) fn compare(
    mut s: DagSession,
    d: Data<'_>,
    free: usize,
    reverse: bool,
    smoke: bool,
    trial: PairTrial,
) -> Result<()> {
    // This sweep times the table switch handshake, so it turns the default
    // setup options off. Shared tables would remove the switch it measures.
    s.set_compact_setup_policy(CompactSetupPolicy::NONE)?;
    for i in 1..=16 {
        s.upload_range(
            d.bank,
            (i * SHAPE.stride() - GUARD) as u64,
            &[POISON; GUARD],
        )?;
    }
    let bank = s.download(d.bank)?;
    let identity = s.download(d.identity)?;
    let dst = s.alloc_sram((2 * GUARD + 256) as u64)?;
    let check = Check {
        d,
        dst,
        n: if smoke { 3 } else { FULL },
        trial,
    };
    let pi = s.compute_pi();
    for fork in [Fork::Publisher, Fork::Train, Fork::Both, Fork::Products] {
        // Only the Products fixture has ordinary matrix runs on this policy.
        if trial == PairTrial::StockBytes && !matches!(fork, Fork::Products) {
            continue;
        }
        check.bench(&mut s, fork, reverse, smoke)?;
        if s.free_command_pages() != free
            || s.download(check.d.bank)? != bank
            || s.download(check.d.identity)? != identity
        {
            return Err("overlap input or page mismatch".into());
        }
    }
    s.check_kernel_image(check.d.writer.code, &check.d.writer.kernel.image())?;
    s.restore_mme_passthrough()?;
    let bytes = s.compute_pi().wrapping_sub(pi);
    if (!smoke && u64::from(bytes) < 2 * CCB)
        || s.mme_counters()?
            .ok_or("missing MMEs")?
            .iter()
            .any(|c| c.mode != 0 || c.flags != 0 || c.fault_code != 0)
    {
        return Err("overlap ring or mode mismatch".into());
    }
    s.close()?;
    println!("PASS checked overlaps CCB bytes={bytes} reverse={reverse} mode zero");
    Ok(())
}
