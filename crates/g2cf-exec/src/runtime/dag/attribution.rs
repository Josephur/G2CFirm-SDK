// SPDX-License-Identifier: MIT OR Apache-2.0
//! Post-drain accounting for the exact programs in a sealed queue capture.
//! Times name command queue envelopes and include waits, descriptor setup
//! and inactive ranks. No cost is imputed to individual WDs within a list.
use super::{PreparedDag, QueueCapture, Result, WorkerInterval};
use crate::{
    packets::dag::DispatchInfo,
    trace::{Coverage, Engine},
};
use std::{collections::BTreeMap, io::Write, ops::Range};

/// Membership of the marked lists sharing one dispatch.
/// A program number refers to an occurrence, even for a repeated handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Location<'p> {
    pub program: usize,
    pub window: usize,
    pub dispatch: usize,
    pub group: usize,
    pub tile: u32,
    /// Original caller indices for the complete dispatch.
    pub nodes: &'p [usize],
}

#[derive(Clone, Debug)]
pub struct DispatchTime<'p> {
    pub location: Location<'p>,
    /// Contiguous slice in `capture.queues.workers` across all included groups.
    pub workers: Range<usize>,
    /// Earliest start through latest end relative to the coverage origin.
    /// There can be holes even inside this range.
    pub span: Range<u64>,
    /// Union across all contributing ranks. May overlap another dispatch.
    pub covered_ticks: u64,
    /// Subset of covered time with no other marked dispatch, across all engines.
    pub exclusive_ticks: u64,
    /// Subset with MME and TPC queues in this same dispatch, including
    /// overlap with compute eDMA in a three-group dispatch.
    pub paired_ticks: u64,
}

/// Classification of a gap by the windows containing its bounding markers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boundary {
    WithinWindow,
    BetweenWindows,
    BetweenPrograms,
}

#[derive(Debug, PartialEq, Eq)]
pub struct QueueGap {
    pub boundary: Boundary,
    /// Range relative to the first raw timestamp.
    pub ticks: Range<u64>,
    /// Indices into `dispatches`, retaining all ties in either direction.
    /// A list with disjoint rank intervals can appear on both sides.
    pub before: Vec<usize>,
    pub after: Vec<usize>,
}

/// One execution with a disjoint accounting of the first-to-last queue
/// marker span. Sum the exclusive ticks, shared ticks and gaps exactly once.
#[derive(Debug)]
pub struct AttributedQueues<'p> {
    pub capture: QueueCapture,
    /// Work dispatches in submission order. Static signals and relays do
    /// not have timestamps. They remain indexed by `PreparedDag::dispatch_map`.
    pub dispatches: Vec<DispatchTime<'p>>,
    /// Ticks covered by at least two different dispatches.
    pub shared_ticks: u64,
    /// No worker interval covers these ticks. This is not an idle counter.
    pub gaps: Vec<QueueGap>,
}

impl<'p> AttributedQueues<'p> {
    pub(super) fn locations(programs: &[&'p PreparedDag]) -> Result<Vec<Location<'p>>> {
        let mut locations = Vec::new();
        for (program, &p) in programs.iter().enumerate() {
            let map = p.dispatch_map().ok_or("missing original dispatch map")?;
            let windows = p.window_increments();
            let mut start = 0usize;
            for (window, count) in windows.into_iter().enumerate() {
                let end = start
                    .checked_add(count as usize)
                    .ok_or("window end overflow")?;
                for (i, entry) in map
                    .get(start..end)
                    .ok_or("window outside dispatch map")?
                    .iter()
                    .enumerate()
                {
                    if let DispatchInfo::Work { group, tile } = *entry {
                        let dispatch = start + i;
                        let nodes = p
                            .dispatch_nodes(dispatch)
                            .ok_or("missing original work group")?;
                        locations.push(Location {
                            program,
                            window,
                            dispatch,
                            group,
                            tile,
                            nodes,
                        });
                    }
                }
                start = end;
            }
            if start != map.len() {
                return Err("incomplete queue windows".into());
            }
        }
        Ok(locations)
    }

    pub(super) fn from_capture(
        programs: &[&'p PreparedDag],
        locations: Vec<Location<'p>>,
        capture: QueueCapture,
    ) -> Result<Self> {
        let q = &capture.queues;
        if programs.len() != q.profile.runs.len() {
            return Err("queue occurrence count".into());
        }
        let (dispatches, shared_ticks, gaps) = account(locations, &q.workers, &q.coverage)?;
        for d in &dispatches {
            let mut seen = [0; 3];
            for worker in &q.workers[d.workers.clone()] {
                // account() has already excluded PDMA and duplicate ranks.
                seen[worker.interval.engine as usize] += 1;
            }
            let l = d.location;
            if programs[l.program].worker_ranks(l.dispatch) != Some(seen) {
                return Err("worker groups differ from original dispatch".into());
            }
        }
        Ok(Self {
            capture,
            dispatches,
            shared_ticks,
            gaps,
        })
    }

    /// Write PSOC-bracketed 64-bit timestamps for every rank after the drain.
    /// A row is one sample, never an additive duration. Node IDs are comma
    /// separated. The output contains no device addresses, data or binaries.
    pub fn write_workers_tsv(&self, mut out: impl Write) -> std::io::Result<()> {
        writeln!(
            out,
            "program\twindow\tdispatch\tgroup\ttile\tnodes\tengine\trank\tstart_tick\tend_tick"
        )?;
        for d in &self.dispatches {
            let Location {
                program,
                window,
                dispatch,
                group,
                tile,
                nodes,
            } = d.location;
            let ids = nodes
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            for w in &self.capture.queues.workers[d.workers.clone()] {
                let t = w.interval;
                writeln!(
                    out,
                    "{program}\t{window}\t{dispatch}\t{group}\t{tile}\t{ids}\t{:?}\t{}\t{}\t{}",
                    t.engine, w.rank, t.start, t.end
                )?;
            }
        }
        Ok(())
    }
}

// Merge each dispatch's ranks per engine before the global sweep. Keeping
// holes makes the result exact when one worker finishes before another starts.
#[derive(Clone, Copy, PartialOrd, Ord, PartialEq, Eq)]
struct Event {
    time: u64,
    enter: bool,
    index: usize,
    mask: usize,
}

fn account<'p>(
    locations: Vec<Location<'p>>,
    workers: &[WorkerInterval],
    coverage: &Coverage,
) -> Result<(Vec<DispatchTime<'p>>, u64, Vec<QueueGap>)> {
    let mut events = Vec::with_capacity(locations.len() * 2);
    let mut dispatches = Vec::with_capacity(locations.len());
    let mut cursor = 0;
    let mut runs = Vec::<(usize, u64, u64)>::with_capacity(31);
    for (index, location) in locations.into_iter().enumerate() {
        let mut seen = [0u32; 3];
        let mut span = coverage.span_ticks..0;
        let first = cursor;
        runs.clear();
        for w in &workers[first..] {
            if (w.program, w.dispatch) != (location.program, location.dispatch) {
                break;
            }
            let t = w.interval;
            let start = t.start.wrapping_sub(coverage.origin);
            let end = t.end.wrapping_sub(coverage.origin);
            let ranks = match t.engine {
                Engine::Mme => 2,
                Engine::Tpc => 24,
                Engine::Edma => 5,
                Engine::Pdma => return Err("unexpected queue engine".into()),
            };
            let count = &mut seen[t.engine as usize];
            if start >= end || end > coverage.span_ticks || w.rank >= ranks || w.rank != *count {
                return Err("invalid queue rank or endpoint".into());
            }
            *count += 1;
            span.start = span.start.min(start);
            span.end = span.end.max(end);
            runs.push((t.engine.mask(), start, end));
            cursor += 1;
        }
        if seen == [0; 3] || !matches!(seen, [0 | 2, 0 | 24, 0 | 5]) {
            return Err("incomplete worker group".into());
        }
        runs.sort_unstable();
        let mut remaining = runs.as_slice();
        while let Some((&(mask, start, mut end), rest)) = remaining.split_first() {
            remaining = rest;
            while let Some((&(m, a, b), rest)) = remaining.split_first() {
                if m != mask || a > end {
                    break;
                }
                end = end.max(b);
                remaining = rest;
            }
            events.push(Event {
                time: start,
                enter: true,
                index,
                mask,
            });
            events.push(Event {
                time: end,
                enter: false,
                index,
                mask,
            });
        }
        dispatches.push(DispatchTime {
            location,
            workers: first..cursor,
            span,
            covered_ticks: 0,
            exclusive_ticks: 0,
            paired_ticks: 0,
        });
    }
    if cursor != workers.len() || events.is_empty() {
        return Err("unmapped queue interval".into());
    }
    events.sort_unstable();
    let (shared, gaps) = sweep(&events, &mut dispatches, coverage)?;
    Ok((dispatches, shared, gaps))
}

fn sweep(
    events: &[Event],
    records: &mut [DispatchTime<'_>],
    coverage: &Coverage,
) -> Result<(u64, Vec<QueueGap>)> {
    // Workers of a dispatch have already been unioned by engine. A mask
    // counts all queues in the same dispatch as one owner of a tick.
    let mut active = BTreeMap::<usize, usize>::new();
    let mut gaps = Vec::with_capacity(coverage.gaps.len());
    let mut shared = 0;
    let mut ticks = [0u64; 16];
    let mut prev = 0;
    let mut previous_window = None;
    let mut left = Vec::new();
    let mut remaining = events;
    while let Some(&Event { time, .. }) = remaining.first() {
        let delta = time - prev;
        if delta > 0 {
            if active.is_empty() {
                return Err("unbounded marker gap".into());
            }
            let mut mask = 0;
            for (&index, &m) in &active {
                let d = &mut records[index];
                mask |= m;
                d.covered_ticks += delta;
                let pair = Engine::Mme.mask() | Engine::Tpc.mask();
                if m & pair == pair {
                    d.paired_ticks += delta;
                }
                if active.len() == 1 {
                    d.exclusive_ticks += delta;
                }
            }
            if active.len() > 1 {
                shared += delta;
            }
            ticks[mask] += delta;
        }
        // End events sort before starts at a tie. No duration is charged
        // between them. Preserve every last and first dispatch at a gap.
        left.clear();
        while let Some((&e, rest)) = remaining.split_first() {
            if e.time != time {
                break;
            }
            if e.enter {
                let m = active.entry(e.index).or_default();
                if *m & e.mask != 0 {
                    return Err("duplicate queue start".into());
                }
                *m |= e.mask;
            } else {
                let m = active.get_mut(&e.index).ok_or("unmatched queue end")?;
                if *m & e.mask == 0 {
                    return Err("unmatched queue engine".into());
                }
                *m &= !e.mask;
                if *m == 0 {
                    active.remove(&e.index);
                    left.push(e.index);
                }
            }
            remaining = rest;
        }
        if active.is_empty() {
            // The next event group can contain only starts.
            if let Some(next) = remaining.first() {
                let mut right = Vec::new();
                for e in remaining.iter().take_while(|e| e.time == next.time) {
                    if !e.enter {
                        return Err("end during marker gap".into());
                    }
                    if right.last() != Some(&e.index) {
                        right.push(e.index);
                    }
                }
                let a = records[*left.first().ok_or("missing gap start")?].location;
                let b = records[right[0]].location;
                let boundary = if a.program != b.program {
                    Boundary::BetweenPrograms
                } else if a.window != b.window {
                    Boundary::BetweenWindows
                } else {
                    Boundary::WithinWindow
                };
                gaps.push(QueueGap {
                    boundary,
                    ticks: time..next.time,
                    before: left.clone(),
                    after: right,
                });
                ticks[0] += next.time - time;
                prev = next.time;
                continue;
            }
        } else {
            // Synchronous publication and drain prove all marked lists
            // in one window retire before the next window begins.
            let mut window = None;
            for &index in active.keys() {
                let loc = records[index].location;
                let pair = (loc.program, loc.window);
                if window.is_some_and(|w| w != pair) || previous_window.is_some_and(|w| w > pair) {
                    return Err("queue overlap across checked drains".into());
                }
                window = Some(pair);
            }
            previous_window = window;
        }
        prev = time;
    }
    if !active.is_empty()
        || prev != coverage.span_ticks
        || ticks != coverage.ticks
        || !gaps.iter().map(|g| &g.ticks).eq(&coverage.gaps)
        || records.iter().map(|d| d.exclusive_ticks).sum::<u64>() + shared + ticks[0] != prev
    {
        return Err("queue attribution disagrees with coverage".into());
    }
    Ok((shared, gaps))
}

#[cfg(test)]
mod tests;
