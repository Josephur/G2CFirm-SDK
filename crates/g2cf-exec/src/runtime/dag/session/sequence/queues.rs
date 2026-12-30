// SPDX-License-Identifier: MIT OR Apache-2.0
//! Per-worker QMAN envelopes for a checked resident sequence.
use super::*;
mod prepared;
mod split;
use crate::{
    packets::dag::WorkerSlot,
    trace::{self, Coverage, Engine, Interval},
};
pub use prepared::{PreparedQueueTrace, QueueCapture};
pub use split::{
    PreparedSplitQueueTrace, SplitQueueCapture, SplitQueueProfile, SplitWorkerInterval,
};

#[derive(Clone, Copy, Debug)]
pub struct WorkerInterval {
    /// Index in the caller's sequence, including repeated handles.
    pub program: usize,
    /// Zero-based scheduler dispatch within the graph, counting static
    /// dispatches too. A fused producer and train have the same index.
    /// With a planner, use [PreparedDag::dispatch_map] on the original
    /// program to locate this interval's entire work group.
    pub dispatch: usize,
    pub rank: u32,
    pub interval: Interval,
}

#[derive(Debug)]
pub struct QueueProfile {
    /// Host phases from this execution. The per-run rank-zero markers
    /// are absent since these jobs use their own per-worker markers.
    pub profile: SequenceProfile,
    pub workers: Vec<WorkerInterval>,
    /// Union of the observed command queue intervals, including waits.
    pub coverage: Coverage,
}

impl PreparedDag {
    pub(in crate::runtime::dag) fn worker_ranks(&self, dispatch: usize) -> Option<[u32; 3]> {
        self.graph.worker_ranks(dispatch)
    }

    /// Contiguous trailing scratch pages per occurrence in a queue trace.
    pub fn queue_trace_pages(&self) -> usize {
        self.graph.worker_pages()
    }

    /// Additional pages per occurrence in a reusable, tightly packed trace.
    pub fn resident_queue_trace_pages(&self) -> usize {
        self.graph.worker_layout_pages(true)
    }
}

impl DagSession {
    /// Execute once with opt-in timestamps around every work-bearing MME,
    /// TPC and compute eDMA list on each virtual rank. Standalone signals
    /// and relays remain unmarked. A train has one pair per rank for the
    /// entire train. An eDMA pair includes dependency waits and ends with
    /// an engine barrier immediately before the original completion signal.
    /// Includes waits and workers with no assigned data. Gaps in coverage
    /// do not establish hardware idle time. See DIRECT_SCAL_TRACE.md.
    pub fn run_sequence_queues(&mut self, programs: &[&PreparedDag]) -> Result<QueueProfile> {
        self.validate_for_execution(programs)?;
        let scratch = self.state.trace_scratch(page_count(programs, false)?)?;
        let image = QueueImage::build(programs, scratch, false, |g| {
            self.session.preflight_graph(g)
        })?;
        let result = (|| {
            image.stage(&mut self.session)?;
            let before = read_clock(&self.session)?;
            let profile = self.profile_sequence(programs, Some(&image.commands))?;
            let clock = Bracket::new(&before, &read_clock(&self.session)?)?;
            let workers = image.read_workers(&mut self.session, clock, &[])?;
            let coverage = trace::analyze(&workers.iter().map(|w| w.interval).collect::<Vec<_>>())?;
            Ok(QueueProfile {
                profile,
                workers,
                coverage,
            })
        })();
        if self.state.needs_trace_restore(&result) {
            self.taint_and_restore();
        }
        result
    }
}

fn page_count(programs: &[&PreparedDag], packed: bool) -> Result<usize> {
    programs
        .iter()
        .try_fold(0usize, |n, p| {
            n.checked_add(p.graph.worker_layout_pages(packed))
        })
        .ok_or_else(|| "queue trace size overflow".into())
}

// One-shot and reusable captures emit the same QMAN stream per worker.
struct QueueImage {
    scratch: Span,
    commands: Vec<Dag>,
    bytes: Vec<u8>,
    slots: Vec<(usize, WorkerSlot)>,
}

impl QueueImage {
    fn build(
        programs: &[&PreparedDag],
        scratch: Span,
        packed: bool,
        mut preflight: impl FnMut(&Dag) -> Result<()>,
    ) -> Result<Self> {
        let mut bytes = Vec::with_capacity(scratch.bytes() as usize);
        let mut commands = Vec::with_capacity(programs.len());
        let mut slots = Vec::new();
        for (i, p) in programs.iter().enumerate() {
            let offset = bytes.len();
            let part = scratch.subspan(
                offset as u64,
                p.graph.worker_layout_pages(packed) as u64 * PAGE,
            )?;
            let (marked, layout) = if packed {
                p.graph.worker_layout(part, true)?
            } else {
                p.graph.worker_markers(part)?
            };
            preflight(&marked)?;
            for mut slot in layout {
                slot.offset = slot
                    .offset
                    .checked_add(offset)
                    .ok_or("queue slot overflow")?;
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
                return Err("queue trace staging mismatch".into());
            }
            Ok(())
        })
    }

    fn read_workers(
        &self,
        session: &mut Session,
        clock: Bracket,
        last: &[[u32; 2]],
    ) -> Result<Vec<WorkerInterval>> {
        session.consume_download(self.scratch, |raw| {
            parse_workers(clock, last, &self.slots, raw, &self.bytes)
        })
    }
}

pub(in crate::runtime::dag::session) fn parse_workers(
    clock: Bracket,
    last_words: &[[u32; 2]],
    slots: &[(usize, WorkerSlot)],
    raw: &[u8],
    expected: &[u8],
) -> Result<Vec<WorkerInterval>> {
    if slots.is_empty()
        || (!last_words.is_empty() && last_words.len() != slots.len())
        || raw.len() != expected.len()
    {
        return Err("wrong queue trace size".into());
    }
    let mut workers = Vec::with_capacity(slots.len());
    let mut guard = 0;
    let mut last = [[None; 24]; 3];
    let mut prior_end = None;
    let mut latest = None;
    let mut current = 0;
    for (index, &(program, slot)) in slots.iter().enumerate() {
        if !slot.valid_rank()
            || !slot.offset.is_multiple_of(256)
            || slot
                .offset
                .checked_add(256)
                .is_none_or(|end| end > raw.len())
        {
            return Err("invalid worker rank or slot".into());
        }
        let mut read = |offset: usize, endpoint: usize| -> Result<u64> {
            let bytes = raw.get(offset..offset + 4).ok_or("missing worker slot")?;
            if offset < guard || raw[guard..offset] != expected[guard..offset] {
                return Err("queue trace guard, packet or ECB changed".into());
            }
            guard = offset + 4;
            let raw_tick = u32::from_le_bytes(bytes.try_into()?);
            // Even if a replay starts a whole timer period later, a missed
            // store leaves exactly the previous word at this physical slot.
            if last_words
                .get(index)
                .is_some_and(|old| old[endpoint] == raw_tick)
            {
                return Err(format!(
                    "unchanged worker timestamp {program} {slot:?} endpoint {endpoint}"
                )
                .into());
            }
            clock.lift(raw_tick).map_err(|err| {
                format!("{err}, program {program} {slot:?} endpoint {endpoint}").into()
            })
        };
        let start = read(slot.offset, 0)?;
        let end = read(slot.offset + 128, 1)?;
        if program != current {
            prior_end = latest;
            latest = None;
            current = program;
        }
        let prev = &mut last[slot.group as usize][slot.rank as usize];
        let backwards = |t| start.wrapping_sub(t) >= 1 << 63;
        if start == end
            || end.wrapping_sub(start) >= 1 << 63
            || prev.is_some_and(backwards)
            || prior_end.is_some_and(backwards)
        {
            return Err(
                format!("non-monotonic worker sample {program} {slot:?} {start}..{end}").into(),
            );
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
        workers.push(WorkerInterval {
            program,
            dispatch: slot.dispatch,
            rank: slot.rank,
            interval: Interval { engine, start, end },
        });
    }
    if raw[guard..] != expected[guard..] {
        return Err("queue trace guard, packet or ECB changed".into());
    }
    Ok(workers)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_copy_rank_five_is_out_of_bounds_and_each_rank_has_its_own_clock() {
        let expected = vec![0; 6 * 256];
        let mut raw = expected.clone();
        let mut slots = Vec::new();
        for i in 0..6 {
            slots.push((
                0,
                WorkerSlot {
                    dispatch: i / 5,
                    group: Group::Edma,
                    rank: (i % 5) as u32,
                    offset: i * 256,
                },
            ));
            raw[i * 256] = if i == 5 { 30 } else { 20 };
            raw[i * 256 + 128] = if i == 5 { 40 } else { 30 };
        }
        let read = |slots: &[_], raw: &[u8]| {
            parse_workers(Bracket::wrap_fixture(), &[], slots, raw, &expected)
        };
        let valid = read(&slots, &raw).unwrap();
        assert_eq!(valid.len(), 6);
        assert!(valid.iter().all(|w| w.interval.engine == Engine::Edma));
        for rank in [5, 24, u32::MAX] {
            let mut bad = slots.clone();
            bad[4].1.rank = rank;
            assert!(read(&bad, &raw).is_err());
        }
        for offset in [1, 256, usize::MAX - 255] {
            let mut bad = slots.clone();
            bad[4].1.offset = offset;
            assert!(read(&bad, &raw).is_err());
        }
        raw[5 * 256] = 29;
        assert!(read(&slots, &raw).is_err());
        raw[5 * 256] = 30;
        raw[4 * 256 + 132] = 1;
        assert!(read(&slots, &raw).is_err());
    }

    #[test]
    fn no_stale_word_survives_even_if_epoch_aliases() {
        use crate::scal::TimeSync;
        let t = |raw: u64| TimeSync {
            device_time: (4 << 32) + raw,
            host_time: raw * 20,
            ..Default::default()
        };
        let c = Bracket::new(&t(10), &t(100)).unwrap();
        let slots = [(
            0,
            WorkerSlot {
                dispatch: 0,
                group: Group::Mme,
                rank: 0,
                offset: 0,
            },
        )];
        let mut raw = [0u8; 256];
        raw[0] = 20;
        raw[128] = 80;
        let expected = [0; 256];
        let read = |last: &[[u32; 2]]| parse_workers(c, last, &slots, &raw, &expected);
        let fresh = read(&[[19, 79]]).unwrap();
        assert_eq!(fresh[0].interval.start, t(20).device_time);
        assert_eq!(fresh[0].interval.end, t(80).device_time);
        for stale in [[20, 79], [19, 80], [20, 80]] {
            assert!(
                read(&[stale])
                    .unwrap_err()
                    .to_string()
                    .contains("unchanged")
            );
        }
        assert!(read(&[[10, 11], [12, 13]]).is_err());
        let mut high = raw;
        high[4] = 4;
        assert!(parse_workers(c, &[], &slots, &high, &expected).is_err());
    }

    #[test]
    fn worker_guards_and_sequence_order() {
        let expected = vec![0; 4096];
        let mut raw = expected.clone();
        let slot = WorkerSlot {
            dispatch: 0,
            group: Group::Mme,
            rank: 0,
            offset: 0,
        };
        let slots = [
            (0, slot),
            (
                1,
                WorkerSlot {
                    rank: 1,
                    offset: 256,
                    ..slot
                },
            ),
        ];
        assert!(parse_workers(Bracket::wrap_fixture(), &[], &slots, &raw, &expected).is_err());
        for (i, v) in [u32::MAX - 3, 5, 6, 10].into_iter().enumerate() {
            raw[i * 128..i * 128 + 4].copy_from_slice(&v.to_le_bytes());
        }
        assert_eq!(
            parse_workers(Bracket::wrap_fixture(), &[], &slots, &raw, &expected)
                .unwrap()
                .len(),
            2
        );
        assert!(
            parse_workers(
                Bracket::wrap_fixture(),
                &[],
                &slots,
                &raw[..4095],
                &expected
            )
            .is_err()
        );
        assert!(
            parse_workers(
                Bracket::wrap_fixture(),
                &[],
                &slots,
                &raw[..300],
                &expected[..300]
            )
            .is_err()
        );
        assert!(
            parse_workers(
                Bracket::wrap_fixture(),
                &[],
                &[slots[0], slots[0]],
                &raw,
                &expected
            )
            .is_err()
        );
        for i in [0, 128, 256, 384] {
            let mut missing = raw.clone();
            missing[i..i + 8].fill(0);
            assert!(
                parse_workers(Bracket::wrap_fixture(), &[], &slots, &missing, &expected).is_err()
            );
        }
        for i in [4, 7, 132, 135, 8, 136, 511, 512, 4095] {
            raw[i] = 1;
            assert!(parse_workers(Bracket::wrap_fixture(), &[], &slots, &raw, &expected).is_err());
            raw[i] = 0;
        }
        raw[256] = 4;
        assert!(parse_workers(Bracket::wrap_fixture(), &[], &slots, &raw, &expected).is_err());
        assert!(
            parse_workers(
                Bracket::wrap_fixture(),
                &[],
                &[
                    (0, slot),
                    (
                        0,
                        WorkerSlot {
                            offset: 256,
                            ..slot
                        }
                    )
                ],
                &raw,
                &expected
            )
            .is_err()
        );
    }
}
