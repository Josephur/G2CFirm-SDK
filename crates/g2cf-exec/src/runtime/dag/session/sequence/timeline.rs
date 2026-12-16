// SPDX-License-Identifier: MIT OR Apache-2.0
//! Opt-in timing of the actual synchronous publications. A window covers
//! consecutive dispatch indices, including any static signals and relays.
use super::*;

/// One checked host submission, on the monotonic clock of the enclosing
/// [SequenceProfile]. A completion includes the V3 counter check. The
/// between-window handoff runs from one completion to the next submission.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowTiming {
    /// Occurrence in the caller's sequence, including repeated programs.
    pub program: usize,
    /// Local index into [PreparedDag::window_increments].
    pub window: usize,
    /// Half-open range in the original program's [PreparedDag::dispatch_map].
    pub dispatches: Range<usize>,
    /// Offset from [SequenceProfile::started] to the SCAL doorbell call.
    pub submitted: Duration,
    /// Offset from the same origin to observed completion.
    pub completed: Duration,
    /// Part of the above interval spent inside the doorbell call.
    pub doorbell: Duration,
}

/// A single execution with one host interval for every original graph window.
/// An optional cursor reset is setup outside the first graph window. Offsets
/// are host durations, never raw device timestamps. Keep the caller's request
/// and invocation ID with this object, especially when a program is reused.
#[derive(Debug)]
pub struct WindowTimeline<T> {
    /// Unmarked sequence profile or marked queue attribution from this execution.
    pub trace: T,
    /// Ordered, disjoint ranges. The difference between consecutive ranges in
    /// a program includes intermediate checks. It is not device idle time.
    pub windows: Vec<WindowTiming>,
}

impl DagSession {
    /// Execute the original sequence once and retain its synchronous window
    /// timings. Same commands, checks and clock reads as [Self::run_sequence_profiled].
    /// Opt in for diagnostics because the extra records take host memory and time.
    pub fn run_window_timeline(
        &mut self,
        programs: &[&PreparedDag],
    ) -> Result<WindowTimeline<SequenceProfile>> {
        let mut samples = samples_for(programs)?;
        let trace = self.profile_sequence_with::<false>(
            programs,
            None,
            |_, s, d| s.encode_graph(d),
            |t| samples.push(t),
        )?;
        let windows =
            windows(programs, &trace, samples).inspect_err(|_| self.taint_and_restore())?;
        Ok(WindowTimeline { trace, windows })
    }
}

pub(super) fn samples_for(programs: &[&PreparedDag]) -> Result<Vec<(u32, Timing)>> {
    let count = programs.iter().try_fold(0usize, |sum, p| {
        sum.checked_add(p.graph.windows.len().max(1))
            .ok_or("window timeline capacity")
    })?;
    let mut samples = Vec::new();
    samples.try_reserve_exact(count)?;
    Ok(samples)
}

pub(super) fn windows(
    programs: &[&PreparedDag],
    trace: &SequenceProfile,
    samples: Vec<(u32, Timing)>,
) -> Result<Vec<WindowTiming>> {
    collect(
        programs.iter().map(|p| p.window_increments()),
        trace,
        &samples,
    )
}

// Validate the observed sequence against the original cut points, the host
// clock bracket and the independently accumulated report before exposing it.
fn collect(
    counts: impl ExactSizeIterator<Item = Vec<u32>>,
    trace: &SequenceProfile,
    samples: &[(u32, Timing)],
) -> Result<Vec<WindowTiming>> {
    if counts.len() != trace.runs.len() || samples.is_empty() {
        return Err("window timeline program count".into());
    }
    let mut result = Vec::with_capacity(samples.len());
    let mut prior = Duration::ZERO;
    for (program, (cuts, run)) in counts.zip(&trace.runs).enumerate() {
        let mut dispatch = 0usize;
        let mut drain = Duration::ZERO;
        let mut handoff = Duration::ZERO;
        let mut doorbells = Duration::ZERO;
        if cuts.is_empty() {
            return Err("window timeline missing cuts".into());
        }
        for (window, count) in cuts.into_iter().enumerate() {
            let &(credit_end, timing) = samples.get(result.len()).ok_or("missing window timing")?;
            let offset = |t: Instant| {
                t.checked_duration_since(trace.started)
                    .filter(|&d| d <= trace.wall)
                    .ok_or("window outside host profile")
            };
            let submitted = offset(timing.submitted)?;
            let completed = offset(timing.completed)?;
            if count == 0
                || submitted < prior
                || completed.checked_sub(submitted) != Some(timing.drained)
                || timing.doorbell > timing.drained
            {
                return Err("invalid window timing".into());
            }
            if window != 0 {
                handoff += submitted - prior;
            }
            drain += timing.drained;
            doorbells += timing.doorbell;
            let end = dispatch
                .checked_add(count as usize)
                .ok_or("window range overflow")?;
            if end != credit_end as usize {
                return Err("window timeline dispatch range".into());
            }
            result.push(WindowTiming {
                program,
                window,
                dispatches: dispatch..end,
                submitted,
                completed,
                doorbell: timing.doorbell,
            });
            dispatch = end;
            prior = completed;
        }
        if (drain, doorbells, handoff)
            != (
                run.report.submit_to_drain,
                run.report.doorbell,
                run.host.inter_window_gap,
            )
        {
            return Err("window timeline accounting".into());
        }
    }
    if result.len() != samples.len() {
        return Err("unexpected window timing".into());
    }
    Ok(result)
}

#[cfg(test)]
mod tests;
