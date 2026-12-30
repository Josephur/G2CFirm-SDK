// SPDX-License-Identifier: MIT OR Apache-2.0
//! Host timings and optional QMAN publication boundaries on one device clock.
use super::*;
use crate::runtime::clock::{Bracket, read_clock};
mod coresight;
mod queues;
pub(super) use queues::parse_workers;
pub use coresight::CoreSightRun;
mod timeline;
pub use queues::{
    PreparedQueueTrace, PreparedSplitQueueTrace, QueueCapture, QueueProfile, SplitQueueCapture,
    SplitQueueProfile, SplitWorkerInterval, WorkerInterval,
};
pub use timeline::{WindowTimeline, WindowTiming};

/// Rank-zero QMAN boundaries in 50 MHz ticks on the PSOC time base. An independent pair
/// uses its earlier start or later end at a boundary. The end marker uses
/// an engine barrier. The exact V3 completion still drains every worker.
#[derive(Clone, Copy, Debug)]
pub struct DeviceMarkers {
    pub start: u64,
    pub end: u64,
    pub span_ticks: u64,
    /// From the preceding end marker to this start, including scheduling
    /// and host handoff. This is not an all-engine idle measurement.
    pub gap_ticks: Option<u64>,
}

/// One report in caller order. Markers are present only for a traced run.
#[derive(Clone, Copy, Debug)]
pub struct ProfiledRun {
    pub report: RunReport,
    pub host: RunProfile,
    pub device: Option<DeviceMarkers>,
}

#[derive(Debug)]
pub struct SequenceProfile {
    /// Monotonic host start for correlating separate measurements.
    pub started: Instant,
    /// Entire checked execution, including validation. Trace staging and
    /// post-drain marker readback are outside this interval.
    pub wall: Duration,
    pub validation: Duration,
    pub runs: Vec<ProfiledRun>,
}

impl ResidentState {
    // A later preparation may have reserved a route word since this
    // program was bound. Check every replay before checking MME capacity.
    #[inline]
    pub(super) fn check_replay_writes(&self, programs: &[&PreparedDag]) -> Result<()> {
        if let Some(c) = &self.compact {
            for p in programs {
                if !p.route_window_writes.is_empty()
                    && c.table_slots.iter().any(|slot| {
                        overlaps_reserved(&p.route_window_writes, &slot.passthrough_zero_spans)
                    })
                {
                    return Err("graph writes a reserved Compact passthrough slot".into());
                }
            }
        }
        Ok(())
    }

    // A nested run may have already restored passthrough on failure.
    #[inline]
    fn needs_trace_restore<T>(&self, result: &Result<T>) -> bool {
        result.is_err() && !self.tainted
    }

    // While the session is exclusively borrowed, the high free pages below
    // staged code cannot be allocated to another program. The marker's recipe
    // offset must be nonnegative even when command holes have been recycled.
    pub(super) fn trace_scratch(&self, count: usize) -> Result<Span> {
        let owners = &self.shared.page_owner;
        let first = owners
            .len()
            .checked_sub(count)
            .ok_or("trace exceeds command pool")?;
        if count == 0 || owners[first..].iter().any(|&owner| owner != 0) {
            return Err("insufficient trailing free command pages for trace".into());
        }
        Ok(self
            .shared
            .backing
            .subspan(first as u64 * PAGE, count as u64 * PAGE)?)
    }
}

impl DagSession {
    /// Measure host phases with the original command images. No trace
    /// transfers are needed. G2R1 retains its per-window report RX.
    pub fn run_sequence_profiled(&mut self, programs: &[&PreparedDag]) -> Result<SequenceProfile> {
        self.profile_sequence(programs, None)
    }

    /// Credit-pace each immutable program with an exact aggregate drain
    /// before switching programs. Check both ARC records and all SOBs at
    /// those boundaries, without an intermediate host window readback.
    pub fn run_sequence_streamed(&mut self, programs: &[&PreparedDag]) -> Result<SequenceProfile> {
        self.profile_sequence_with::<true>(programs, None, |_, s, d| s.encode_graph(d), |_| {})
    }

    /// Profile the same checked sequence with rank-zero device markers.
    /// Both lists of an independent pair are sampled at a sequence boundary.
    /// Reserves trailing shared pages for each occurrence for the duration
    /// of this call. Repeats use independent slots. Trace staging and readback
    /// occur outside the measured sequence. Original handles, tables,
    /// cursor logic, dependency waits and exact credit targets are unchanged.
    pub fn run_sequence_traced(&mut self, programs: &[&PreparedDag]) -> Result<SequenceProfile> {
        self.validate_for_execution(programs)?;
        let pages = programs
            .iter()
            .try_fold(0usize, |n, p| n.checked_add(p.graph.marker_pages()))
            .ok_or("sequence trace size overflow")?;
        let scratch = self.state.trace_scratch(pages)?;
        let mut commands = Vec::with_capacity(programs.len());
        let mut bytes = Vec::with_capacity(scratch.bytes() as usize);
        let mut spans = Vec::with_capacity(programs.len());
        let mut byte_off = 0usize;
        for p in programs {
            let len = p.graph.marker_pages() * PAGE as usize;
            let marked = p
                .graph
                .marked(scratch.subspan(byte_off as u64, len as u64)?)?;
            self.session.preflight_graph(&marked)?;
            bytes.extend_from_slice(marked.image().1);
            commands.push(marked);
            spans.push(byte_off..byte_off + len);
            byte_off += len;
        }
        let result = (|| {
            self.session.upload(scratch, &bytes)?;
            if self.session.download(scratch)? != bytes {
                return Err("sequence trace command readback mismatch".into());
            }
            let before = read_clock(&self.session)?;
            let mut profile = self.profile_sequence(programs, Some(&commands))?;
            let clock = Bracket::new(&before, &read_clock(&self.session)?)?;
            let raw = self.session.download(scratch)?;
            let mut prev = None;
            for (i, run) in profile.runs.iter_mut().enumerate() {
                let range = spans[i].clone();
                let markers = parse_page(
                    clock,
                    &raw[range.clone()],
                    &bytes[range],
                    prev,
                    programs[i].graph.independent_endpoints(),
                )?;
                prev = Some(markers.end);
                run.device = Some(markers);
            }
            Ok(profile)
        })();
        if self.state.needs_trace_restore(&result) {
            self.taint_and_restore();
        }
        result
    }

    fn profile_sequence(
        &mut self,
        programs: &[&PreparedDag],
        marked: Option<&[Dag]>,
    ) -> Result<SequenceProfile> {
        self.profile_sequence_with::<false>(programs, marked, |_, s, d| s.encode_graph(d), |_| {})
    }

    fn profile_sequence_with<const STREAM: bool>(
        &mut self,
        programs: &[&PreparedDag],
        marked: Option<&[Dag]>,
        mut encode: impl FnMut(usize, &Session, &Dag) -> Result<(Ccb, Vec<Ccb>)>,
        mut observe: impl FnMut((u32, Timing)),
    ) -> Result<SequenceProfile> {
        let start = Instant::now();
        self.state.validate_sequence(programs)?;
        self.validate_execution_capacity::<STREAM>(programs)?;
        let validation = start.elapsed();
        let mut runs = Vec::with_capacity(programs.len());
        let mut prior = self
            .state
            .take_carried_idle(self.compact_setup.carry_verified_idle_state);
        for (i, program) in programs.iter().enumerate() {
            let commands = marked.map_or(&program.graph, |m| &m[i]);
            let (report, drained, host) = self
                .publish_and_check::<true, STREAM>(
                    program,
                    commands,
                    prior,
                    i > 0,
                    |s, d| encode(i, s, d),
                    &mut observe,
                )
                .inspect_err(|_| self.taint_and_restore())
                .map_err(|e| RouteRefusal::at(e, i))?;
            runs.push(ProfiledRun {
                report,
                host,
                device: None,
            });
            prior = Some(drained);
        }
        if let Some(drained) = prior {
            self.state
                .store_carried_idle(self.compact_setup.carry_verified_idle_state, drained);
        }
        Ok(SequenceProfile {
            started: start,
            wall: start.elapsed(),
            validation,
            runs,
        })
    }
}

fn parse_page(
    clock: Bracket,
    page: &[u8],
    expected: &[u8],
    prev: Option<u64>,
    extra: [bool; 2],
) -> Result<DeviceMarkers> {
    if page.is_empty() || !page.len().is_multiple_of(PAGE as usize) || expected.len() != page.len()
    {
        return Err("sequence trace size mismatch".into());
    }
    let mut samples = [0; 4];
    let mut guard = 0;
    for (i, used) in [true, true, extra[0], extra[1]].into_iter().enumerate() {
        if !used {
            continue;
        }
        let offset = i * 128;
        if page[guard..offset] != expected[guard..offset] {
            return Err("sequence trace guard changed".into());
        }
        samples[i] = clock.lift(u32::from_le_bytes(page[offset..offset + 4].try_into()?))?;
        guard = offset + 4;
    }
    if page[guard..] != expected[guard..] {
        return Err("sequence trace guard or ECB changed".into());
    }
    let [mut start, mut end, other_start, other_end] = samples;
    let forward = |a: u64, b: u64| -> Result<u64> {
        let ticks = b.wrapping_sub(a);
        if a == 0 || b == 0 || ticks == 0 || ticks >= 1 << 63 {
            return Err("missing or non-monotonic sequence marker".into());
        }
        Ok(ticks)
    };
    forward(start, end)?;
    if extra == [true, true] {
        forward(other_start, other_end)?;
    }
    if extra[0] && start.wrapping_sub(other_start) < 1 << 63 {
        start = other_start;
    }
    if extra[1] && other_end.wrapping_sub(end) < 1 << 63 {
        end = other_end;
    }
    Ok(DeviceMarkers {
        start,
        end,
        span_ticks: forward(start, end)?,
        gap_ticks: prev.map(|t| forward(t, start)).transpose()?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independent_endpoints_require_each_sample_and_include_both_lists() {
        let expected = [0; PAGE as usize];
        let input = |samples: [u64; 4]| {
            let mut page = expected;
            for (slot, value) in page.chunks_exact_mut(128).zip(samples) {
                slot[..4].copy_from_slice(&(value as u32).to_le_bytes());
            }
            page
        };
        for (samples, used, pair) in [
            ([11, 19, 10, 20], [true, true], (10, 20)),
            ([10, 20, 11, 19], [true, true], (10, 20)),
            ([10, 20, 9, 0], [true, false], (9, 20)),
            ([10, 20, 0, 22], [false, true], (10, 22)),
            (
                [u64::MAX, 2, u64::MAX - 2, 3],
                [true, true],
                (u64::MAX - 2, 3),
            ),
        ] {
            let mut page = input(samples);
            let d = parse_page(Bracket::wrap_fixture(), &page, &expected, None, used).unwrap();
            assert_eq!((d.start, d.end), pair);
            for i in [4, 7, 132, 135, 8, 136, 264, 392, 4095] {
                page[i] = 1;
                assert!(parse_page(Bracket::wrap_fixture(), &page, &expected, None, used).is_err());
                page[i] = 0;
            }
        }
        for samples in [
            [11, 19, 0, 20],
            [11, 19, 10, 0],
            [11, 19, 18, 17],
            [0, 19, 10, 20],
        ] {
            assert!(
                parse_page(
                    Bracket::wrap_fixture(),
                    &input(samples),
                    &expected,
                    None,
                    [true, true]
                )
                .is_err()
            );
        }
        let page = input([11, 19, 9, 20]);
        assert!(
            parse_page(
                Bracket::wrap_fixture(),
                &page,
                &expected,
                Some(10),
                [true, true]
            )
            .is_err()
        );
        assert!(
            parse_page(
                Bracket::wrap_fixture(),
                &page,
                &expected,
                None,
                [false, true]
            )
            .is_err()
        );
    }
    #[test]
    fn enforce_marker_order_wrap_and_immutable_bytes() {
        let expected = [0; PAGE as usize];
        let mut page = expected;
        assert!(parse_page(Bracket::wrap_fixture(), &page, &expected, None, [false; 2]).is_err());
        page[..4].copy_from_slice(&(u32::MAX - 1).to_le_bytes());
        page[128..136].copy_from_slice(&5u64.to_le_bytes());
        let markers = parse_page(
            Bracket::wrap_fixture(),
            &page,
            &expected,
            Some(u64::MAX - 7),
            [false; 2],
        )
        .unwrap();
        assert_eq!((markers.span_ticks, markers.gap_ticks), (7, Some(6)));
        assert!(
            parse_page(
                Bracket::wrap_fixture(),
                &page,
                &expected,
                Some(1),
                [false; 2]
            )
            .is_err()
        );
        for i in [4, 7, 132, 135, 8, 127, 136, 512, 4095] {
            page[i] = 1;
            assert!(
                parse_page(Bracket::wrap_fixture(), &page, &expected, None, [false; 2]).is_err()
            );
            page[i] = 0;
        }
        // Two-page marker buffer (e.g., two large multi-chunk endpoints) guards every byte.
        let expected2 = vec![0u8; 2 * PAGE as usize];
        let mut page2 = expected2.clone();
        page2[..8].copy_from_slice(&100u64.to_le_bytes());
        page2[128..136].copy_from_slice(&150u64.to_le_bytes());
        let m2 = parse_page(
            Bracket::wrap_fixture(),
            &page2,
            &expected2,
            None,
            [false; 2],
        )
        .unwrap();
        assert_eq!(m2.span_ticks, 50);
        page2[2 * PAGE as usize - 1] = 1;
        assert!(
            parse_page(
                Bracket::wrap_fixture(),
                &page2,
                &expected2,
                None,
                [false; 2]
            )
            .is_err()
        );
        assert!(
            parse_page(
                Bracket::wrap_fixture(),
                &page2[..PAGE as usize + 1],
                &expected2[..PAGE as usize + 1],
                None,
                [false; 2]
            )
            .is_err()
        );
    }
}
