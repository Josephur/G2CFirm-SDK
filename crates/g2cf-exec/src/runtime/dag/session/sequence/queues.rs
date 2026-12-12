// SPDX-License-Identifier: MIT OR Apache-2.0
//! Per-worker QMAN envelopes for a checked resident sequence.
use super::*;
use crate::{
    packets::dag::WorkerSlot,
    trace::{self, Coverage, Engine, Interval},
};

#[derive(Clone, Copy, Debug)]
pub struct WorkerInterval {
    /// Index in the caller's sequence, including repeated handles.
    pub program: usize,
    /// Zero-based scheduler dispatch within the graph, counting static
    /// dispatches too. A fused producer and train have the same index.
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
    /// Contiguous trailing scratch pages per occurrence in a queue trace.
    pub fn queue_trace_pages(&self) -> usize {
        self.graph.worker_pages()
    }
}

impl DagSession {
    /// Execute once with opt-in timestamps around every work-bearing MME
    /// and TPC list on each virtual rank. Static signals and relays remain
    /// unmarked. A train has one pair per rank for the entire train.
    /// Includes waits and workers with no assigned data. Gaps in coverage
    /// do not establish hardware idle time. See DIRECT_SCAL_TRACE.md.
    pub fn run_sequence_queues(&mut self, programs: &[&PreparedDag]) -> Result<QueueProfile> {
        self.state.validate_sequence(programs)?;
        let count = programs
            .iter()
            .try_fold(0usize, |n, p| n.checked_add(p.queue_trace_pages()))
            .ok_or("queue trace size overflow")?;
        let scratch = self.state.trace_scratch(count)?;
        let mut bytes = Vec::with_capacity(scratch.bytes() as usize);
        let mut commands = Vec::with_capacity(programs.len());
        let mut slots = Vec::new();
        for (i, p) in programs.iter().enumerate() {
            let offset = bytes.len();
            let part = scratch.subspan(offset as u64, p.queue_trace_pages() as u64 * PAGE)?;
            let (marked, layout) = p.graph.worker_markers(part)?;
            self.session.preflight_graph(&marked)?;
            slots.extend(layout.into_iter().map(|mut slot| {
                slot.offset += offset;
                (i, slot)
            }));
            bytes.extend_from_slice(marked.image().1);
            commands.push(marked);
        }
        let result = (|| {
            self.session.upload(scratch, &bytes)?;
            if self.session.download(scratch)? != bytes {
                return Err("queue trace staging mismatch".into());
            }
            let profile = self.profile_sequence(programs, Some(&commands))?;
            let raw = self.session.download(scratch)?;
            let workers = parse_workers(&slots, raw, &bytes)?;
            let coverage = trace::analyze(&workers.iter().map(|w| w.interval).collect::<Vec<_>>())?;
            Ok(QueueProfile {
                profile,
                workers,
                coverage,
            })
        })();
        if result.is_err() && !self.state.tainted {
            self.taint_and_restore();
        }
        result
    }
}

fn parse_workers(
    slots: &[(usize, WorkerSlot)],
    mut raw: Vec<u8>,
    expected: &[u8],
) -> Result<Vec<WorkerInterval>> {
    let mut workers = Vec::with_capacity(slots.len());
    let mut last = [[None; 24]; 2];
    let mut prior_end = None;
    let mut latest = None;
    let mut current = 0;
    for &(program, slot) in slots {
        let mut read = |offset| -> Result<u64> {
            let bytes = raw
                .get_mut(offset..offset + 8)
                .ok_or("missing worker slot")?;
            let tick = u64::from_le_bytes((&*bytes).try_into()?);
            bytes.fill(0);
            if tick == 0 {
                return Err(format!("unwritten worker sample {program} {slot:?}").into());
            }
            Ok(tick)
        };
        let start = read(slot.offset)?;
        let end = read(slot.offset + 128)?;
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
        };
        workers.push(WorkerInterval {
            program,
            dispatch: slot.dispatch,
            rank: slot.rank,
            interval: Interval { engine, start, end },
        });
    }
    if raw != expected {
        return Err("queue trace guard, packet or ECB changed".into());
    }
    Ok(workers)
}

#[cfg(test)]
mod tests {
    use super::*;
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
        assert!(parse_workers(&slots, raw.clone(), &expected).is_err());
        for (i, v) in [u64::MAX - 3, 5, 6, 10].into_iter().enumerate() {
            raw[i * 128..i * 128 + 8].copy_from_slice(&v.to_le_bytes());
        }
        assert_eq!(
            parse_workers(&slots, raw.clone(), &expected).unwrap().len(),
            2
        );
        for i in [8, 136, 511, 512, 4095] {
            raw[i] = 1;
            assert!(parse_workers(&slots, raw.clone(), &expected).is_err());
            raw[i] = 0;
        }
        raw[256] = 4;
        assert!(parse_workers(&slots, raw.clone(), &expected).is_err());
        assert!(
            parse_workers(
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
                raw,
                &expected
            )
            .is_err()
        );
    }
}
