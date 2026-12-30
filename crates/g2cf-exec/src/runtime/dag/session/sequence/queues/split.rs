// SPDX-License-Identifier: MIT OR Apache-2.0
//! Mark the start and end of a worker queue and its leading CP4 fence.
//! The middle marker follows each processor's own retirement message.
//! In particular CP1 may emit its timestamp before CP0 clears the SOB.
//! The post-entry interval still includes command fetch, a possible local
//! TPC instruction prefetch, handoff, work and engine barrier drain.

use super::prepared::{Template, advance, checked_intervals};
use super::*;
use crate::{
    packets::dag::{SPLIT_CANARY, SplitWorkerSlot},
    trace::{Coverage, Engine, Interval},
};

/// One rank's PSOC-bracketed 50 MHz QMAN queue boundaries.
///
/// A queue interval cannot stand in for a `trace::activity::Work` record.
///
/// ```compile_fail
/// use g2cf_exec::runtime::dag::SplitWorkerInterval;
/// use g2cf_exec::trace::activity::Work;
/// fn relabel(w: SplitWorkerInterval) -> Work {
///     w.into()
/// }
/// ```
#[derive(Clone, Copy, Debug)]
pub struct SplitWorkerInterval {
    /// Index in the caller's sequence, including repeated handles.
    pub program: usize,
    /// Zero-based scheduler dispatch within the graph, counting static
    /// dispatches too.
    pub dispatch: usize,
    /// Virtual rank within the engine group (`0..2` MME, `0..24` TPC, `0..5` eDMA).
    pub rank: u32,
    /// Complete queue envelope `[t0, t2)` (pre-fence through `EB=1`).
    pub envelope: Interval,
    /// Interior post-entry-gate QMAN timestamp (`t1`), present iff this
    /// dispatch had a verified static CP4 entry gate. On device-retiring
    /// `eDMA -> MME`, each MME CP writes `t1` after its own acknowledge
    /// (`+256` on CP1, `-261` on CP0). CP1's `t1` does not establish the
    /// other CP's retirement.
    pub post_fence: Option<u64>,
    /// Post-entry queue interval `[t1, t2)` (or `[t0, t2)` when unfenced).
    pub post_fence_interval: Interval,
    /// Time in the entry prefix, including monitor and retirement messages.
    /// Measured in 50 MHz ticks. Zero when unfenced.
    pub wait_ticks: u64,
    /// Post-entry queue ticks `t2 - t1` (always positive).
    pub post_fence_ticks: u64,
}

#[derive(Debug)]
pub struct SplitQueueProfile {
    pub profile: SequenceProfile,
    pub workers: Vec<SplitWorkerInterval>,
    /// Coverage using full `[t0, t2)` queue envelopes (matches two-marker semantics).
    pub envelope_coverage: Coverage,
    /// Coverage after each queue passes its own leading fence. The uncovered
    /// time is a gap in queue intervals. Physical idle time remains unknown.
    pub post_fence_coverage: Coverage,
}

#[derive(Debug)]
pub struct SplitQueueCapture {
    pub queues: SplitQueueProfile,
    /// Raw PSOC device ticks immediately before and after the checked sequence.
    pub device_ticks: [u64; 2],
    /// Paired Linux raw monotonic host times in nanoseconds.
    pub host_ns: [u64; 2],
}

/// One resident sequence with entry marker pages per occurrence.
/// Release with [`DagSession::release_split_queue_trace`] or reset the command
/// pool. The borrow keeps the original programs and their recipes alive.
///
/// ```compile_fail
/// use g2cf_exec::runtime::dag::{DagSession, PreparedDag};
/// fn early_release(session: &mut DagSession, dag: PreparedDag) {
///     let plan = session.prepare_split_queue_trace(&[&dag]).unwrap();
///     session.release(dag).unwrap();
///     session.release_split_queue_trace(plan).unwrap();
/// }
/// ```
pub struct PreparedSplitQueueTrace<'p> {
    programs: Vec<&'p PreparedDag>,
    image: SplitQueueImage,
    templates: Vec<Template>,
    last_marker: Option<u64>,
    last_words: Vec<[Option<u32>; 3]>,
    first: usize,
    slot_id: u64,
}

impl PreparedDag {
    /// Contiguous trailing scratch pages per occurrence for an opt-in
    /// entry queue trace. Rejects unsupported graphs up front with
    /// [`crate::packets::PacketError::Sync`].
    pub fn split_queue_trace_pages(&self) -> Result<usize> {
        Ok(self.graph.split_queue_trace_pages()?)
    }
}

impl PreparedSplitQueueTrace<'_> {
    /// Number of command pages held in addition to the original programs.
    pub fn command_pages(&self) -> usize {
        (self.image.scratch.bytes() / PAGE) as usize
    }

    fn validate(&self, state: &ResidentState) -> Result<()> {
        state.validate_sequence(&self.programs)?;
        if self.templates.len() != self.programs.len()
            || self.image.commands.len() != self.programs.len()
            || !state
                .shared
                .is_slot_live(self.first, self.command_pages(), self.slot_id)
        {
            return Err("invalid split queue trace reservation".into());
        }
        Ok(())
    }
}

struct SplitQueueImage {
    scratch: Span,
    commands: Vec<Dag>,
    bytes: Vec<u8>,
    slots: Vec<(usize, SplitWorkerSlot)>,
}

fn split_page_count(programs: &[&PreparedDag]) -> Result<usize> {
    programs.iter().try_fold(0usize, |n, p| {
        let pages = p.graph.split_queue_trace_pages()?;
        n.checked_add(pages)
            .ok_or_else(|| "split queue trace size overflow".into())
    })
}

impl SplitQueueImage {
    fn build(
        programs: &[&PreparedDag],
        scratch: Span,
        mut preflight: impl FnMut(&Dag) -> Result<()>,
    ) -> Result<Self> {
        let mut bytes = Vec::with_capacity(scratch.bytes() as usize);
        let mut commands = Vec::with_capacity(programs.len());
        let mut slots = Vec::new();
        for (i, p) in programs.iter().enumerate() {
            let offset = bytes.len();
            let pages = p.graph.split_queue_trace_pages()?;
            let part = scratch.subspan(offset as u64, pages as u64 * PAGE)?;
            let (marked, layout) = p.graph.split_worker_markers(part)?;
            preflight(&marked)?;
            for mut slot in layout {
                slot.pre_offset = slot
                    .pre_offset
                    .checked_add(offset)
                    .ok_or("split queue slot overflow")?;
                if let Some(mid) = &mut slot.post_fence_offset {
                    *mid = mid.checked_add(offset).ok_or("split queue slot overflow")?;
                }
                slot.end_offset = slot
                    .end_offset
                    .checked_add(offset)
                    .ok_or("split queue slot overflow")?;
                slots.push((i, slot));
            }
            bytes.extend_from_slice(marked.image().1);
            commands.push(marked);
        }
        Ok(Self {
            scratch,
            commands,
            bytes,
            slots,
        })
    }

    fn stage(&self, session: &mut Session) -> Result<()> {
        session.upload(self.scratch, &self.bytes)?;
        session.consume_download(self.scratch, |raw| {
            if raw != self.bytes {
                return Err("split queue trace staging mismatch".into());
            }
            Ok(())
        })
    }

    fn read_workers(
        &self,
        session: &mut Session,
        clock: Bracket,
        last: &[[Option<u32>; 3]],
    ) -> Result<Vec<SplitWorkerInterval>> {
        session.consume_download(self.scratch, |raw| {
            parse_split_workers(clock, last, &self.slots, raw, &self.bytes)
        })
    }
}

fn checked_split_coverage(
    before: u64,
    after: u64,
    workers: &[SplitWorkerInterval],
    post_fence: bool,
) -> Result<Coverage> {
    checked_intervals(before, after, workers, |w| {
        (
            w.program,
            w.dispatch,
            w.rank,
            if post_fence {
                w.post_fence_interval
            } else {
                w.envelope
            },
        )
    })
}

impl DagSession {
    /// Prepare per-rank timestamps before work, after each leading CP4
    /// fence and after the engine barrier. Preparation leaves the original
    /// command and recipe bytes intact. Every occurrence gets its own slots.
    ///
    /// Use [`PreparedDag::split_queue_trace_pages`] to check eligibility.
    /// Unsupported graphs fail before changing owner state or issuing DMA.
    /// Call [`Self::release_split_queue_trace`] to return the scratch pages.
    pub fn prepare_split_queue_trace<'p>(
        &mut self,
        programs: &[&'p PreparedDag],
    ) -> Result<PreparedSplitQueueTrace<'p>> {
        self.validate_for_execution(programs)?;
        let pages = split_page_count(programs)?;
        let (first, scratch) = self.state.queue_space(pages)?;
        let id = self.state.next_slot_id;
        let next = id.checked_add(1).ok_or("slot id overflow")?;
        let mut templates = Vec::with_capacity(programs.len());
        let image = SplitQueueImage::build(programs, scratch, |g| {
            templates.push(Template::new(&self.session, g)?);
            Ok(())
        })?;
        self.state.clear_carried_idle();
        read_clock(&self.session)?;
        image
            .stage(&mut self.session)
            .inspect_err(|_| self.taint_and_restore())?;
        self.state.shared.commit_command_slot(first, pages, id)?;
        self.state.next_slot_id = next;
        Ok(PreparedSplitQueueTrace {
            programs: programs.to_vec(),
            image,
            templates,
            last_marker: None,
            last_words: Vec::new(),
            first,
            slot_id: id,
        })
    }

    /// Execute a prepared entry sequence once, checking all 32-bit
    /// endpoints against the independent PSOC bracket, per-line `0x2547a60b`
    /// canaries, replay freshness, and causal monotonicity.
    pub fn run_prepared_split_queues(
        &mut self,
        plan: &mut PreparedSplitQueueTrace<'_>,
    ) -> Result<SplitQueueCapture> {
        plan.validate(&self.state)?;
        self.validate_execution_capacity::<false>(&plan.programs)?;
        let image = &plan.image;
        let before = read_clock(&self.session)?;
        let result = (|| {
            let profile = self.profile_sequence_with::<false>(
                &plan.programs,
                Some(&image.commands),
                |i, s, g| plan.templates[i].replay(s, g),
                |_| {},
            )?;
            let after = read_clock(&self.session)?;
            let clock = Bracket::new(&before, &after)?;
            let workers = image.read_workers(&mut self.session, clock, &plan.last_words)?;
            let envelope_coverage =
                checked_split_coverage(before.device_time, after.device_time, &workers, false)?;
            let post_fence_coverage =
                checked_split_coverage(before.device_time, after.device_time, &workers, true)?;
            plan.last_marker = Some(advance(plan.last_marker, &envelope_coverage)?);
            plan.last_words.clear();
            plan.last_words.extend(workers.iter().map(|w| {
                [
                    Some(w.envelope.start as u32),
                    w.post_fence.map(|t| t as u32),
                    Some(w.envelope.end as u32),
                ]
            }));
            Ok(SplitQueueCapture {
                queues: SplitQueueProfile {
                    profile,
                    workers,
                    envelope_coverage,
                    post_fence_coverage,
                },
                device_ticks: [before.device_time, after.device_time],
                host_ns: [before.host_time, after.host_time],
            })
        })();
        if self.state.needs_trace_restore(&result) {
            self.taint_and_restore();
        }
        result
    }

    /// Return resident entry marker pages without releasing any DAG.
    pub fn release_split_queue_trace(&mut self, plan: PreparedSplitQueueTrace<'_>) -> Result<()> {
        plan.validate(&self.state)?;
        self.state.clear_carried_idle();
        self.state
            .shared
            .release_command_slot(plan.first, plan.command_pages(), plan.slot_id)
    }
}

fn parse_split_workers(
    clock: Bracket,
    last_words: &[[Option<u32>; 3]],
    slots: &[(usize, SplitWorkerSlot)],
    raw: &[u8],
    expected: &[u8],
) -> Result<Vec<SplitWorkerInterval>> {
    if slots.is_empty()
        || (!last_words.is_empty() && last_words.len() != slots.len())
        || raw.len() != expected.len()
    {
        return Err("wrong split queue trace size".into());
    }
    let canary_bytes = SPLIT_CANARY.to_le_bytes();
    let mut workers = Vec::with_capacity(slots.len());
    let mut guard = 0usize;
    let mut last = [[None; 24]; 3];
    let mut prior_end = None;
    let mut latest = None;
    let mut current = 0usize;

    for (index, &(program, slot)) in slots.iter().enumerate() {
        let valid_offsets = slot.pre_offset.is_multiple_of(128)
            && slot.end_offset.is_multiple_of(128)
            && slot
                .end_offset
                .checked_add(128)
                .is_some_and(|end| end <= raw.len())
            && match slot.post_fence_offset {
                Some(mid) => {
                    mid == slot.pre_offset + 128 && slot.end_offset == slot.pre_offset + 256
                }
                None => slot.end_offset == slot.pre_offset + 128,
            };
        if !slot.valid_rank() || !valid_offsets {
            return Err("invalid split worker rank or slot".into());
        }

        let mut read = |offset: usize, endpoint: usize| -> Result<u64> {
            let bytes = raw
                .get(offset..offset + 4)
                .ok_or("missing split worker slot")?;
            if expected.get(offset + 4..offset + 8) != Some(&canary_bytes) {
                return Err("missing expected split queue canary".into());
            }
            if offset < guard || raw[guard..offset] != expected[guard..offset] {
                return Err("split queue trace guard, canary, packet or ECB changed".into());
            }
            guard = offset + 4;
            let raw_tick = u32::from_le_bytes(bytes.try_into()?);
            if last_words
                .get(index)
                .is_some_and(|old| old[endpoint] == Some(raw_tick))
            {
                return Err(format!(
                    "unchanged split worker timestamp {program} {slot:?} endpoint {endpoint}"
                )
                .into());
            }
            clock.lift(raw_tick).map_err(|err| {
                format!("{err}, program {program} {slot:?} endpoint {endpoint}").into()
            })
        };

        let start = read(slot.pre_offset, 0)?;
        let post_fence = match slot.post_fence_offset {
            Some(mid) => Some(read(mid, 1)?),
            None => None,
        };
        let end = read(slot.end_offset, 2)?;

        if program != current {
            prior_end = latest;
            latest = None;
            current = program;
        }
        let prev = &mut last[slot.group as usize][slot.rank as usize];
        let backwards = |t| start.wrapping_sub(t) >= 1 << 63;

        let post_start = match post_fence {
            Some(t1) => {
                // Allow t1 == t0 when an upstream dependency was already ready
                // within one timestamp step. The measured HL-225 steps span
                // four 20 ns clock ticks. Reject t1 < t0.
                if t1.wrapping_sub(start) >= 1 << 63 {
                    return Err(format!(
                        "non-monotonic split pre/post fence {program} {slot:?} {start}..{t1}"
                    )
                    .into());
                }
                t1
            }
            None => start,
        };

        if post_start == end
            || end.wrapping_sub(post_start) >= 1 << 63
            || start == end
            || end.wrapping_sub(start) >= 1 << 63
            || prev.is_some_and(backwards)
            || prior_end.is_some_and(backwards)
        {
            return Err(format!(
                "non-monotonic split worker sample {program} {slot:?} {start}..{post_fence:?}..{end}"
            )
            .into());
        }
        if latest.is_none_or(|t| end.wrapping_sub(t) < 1 << 63) {
            latest = Some(end);
        }
        *prev = Some(end);

        let engine = match slot.group {
            Group::Mme => Engine::Mme,
            Group::Tpc => Engine::Tpc,
            Group::Edma => Engine::Edma,
        };
        let wait_ticks = post_start.wrapping_sub(start);
        let post_fence_ticks = end.wrapping_sub(post_start);
        workers.push(SplitWorkerInterval {
            program,
            dispatch: slot.dispatch,
            rank: slot.rank,
            envelope: Interval { engine, start, end },
            post_fence,
            post_fence_interval: Interval {
                engine,
                start: post_start,
                end,
            },
            wait_ticks,
            post_fence_ticks,
        });
    }

    if raw[guard..] != expected[guard..] {
        return Err("split queue trace guard, canary, packet or ECB changed".into());
    }
    Ok(workers)
}

#[cfg(test)]
mod tests;
