// SPDX-License-Identifier: MIT OR Apache-2.0
//! Host timings and optional QMAN publication boundaries on one device clock.
use super::*;
mod queues;
pub use queues::{QueueProfile, WorkerInterval};

/// Two rank-zero QMAN samples in raw 50 MHz ticks. The end marker uses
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
    /// Measure host phases with the original command images and no transfers.
    pub fn run_sequence_profiled(&mut self, programs: &[&PreparedDag]) -> Result<SequenceProfile> {
        self.profile_sequence(programs, None)
    }

    /// Profile the same checked sequence with two device markers per entry.
    /// Reserves one trailing free shared page per occurrence for the duration
    /// of this call. Repeats use independent slots. Staging and readback use
    /// TX/RX only outside the measured sequence. Original handles, tables,
    /// cursor logic, dependency waits and exact credit targets are unchanged.
    pub fn run_sequence_traced(&mut self, programs: &[&PreparedDag]) -> Result<SequenceProfile> {
        self.state.validate_sequence(programs)?;
        let scratch = self.state.trace_scratch(programs.len())?;
        let mut commands = Vec::with_capacity(programs.len());
        let mut bytes = Vec::with_capacity(scratch.bytes() as usize);
        for (i, p) in programs.iter().enumerate() {
            let marked = p.graph.marked(scratch.subspan(i as u64 * PAGE, PAGE)?)?;
            self.session.preflight_graph(&marked)?;
            bytes.extend_from_slice(marked.image().1);
            commands.push(marked);
        }
        let result = (|| {
            self.session.upload(scratch, &bytes)?;
            if self.session.download(scratch)? != bytes {
                return Err("sequence trace command readback mismatch".into());
            }
            let mut profile = self.profile_sequence(programs, Some(&commands))?;
            let raw = self.session.download(scratch)?;
            let mut prev = None;
            for (i, run) in profile.runs.iter_mut().enumerate() {
                let offset = i * PAGE as usize;
                let page = &raw[offset..offset + PAGE as usize];
                let markers = parse_page(page, &bytes[offset..offset + PAGE as usize], prev)?;
                prev = Some(markers.end);
                run.device = Some(markers);
            }
            Ok(profile)
        })();
        if result.is_err() && !self.state.tainted {
            self.taint_and_restore();
        }
        result
    }

    fn profile_sequence(
        &mut self,
        programs: &[&PreparedDag],
        marked: Option<&[Dag]>,
    ) -> Result<SequenceProfile> {
        let start = Instant::now();
        self.state.validate_sequence(programs)?;
        let validation = start.elapsed();
        let mut runs = Vec::with_capacity(programs.len());
        let mut prior = None;
        for (i, program) in programs.iter().enumerate() {
            let commands = marked.map_or(&program.graph, |m| &m[i]);
            let (report, drained, host) = self.run_validated::<true>(program, commands, prior)?;
            runs.push(ProfiledRun {
                report,
                host,
                device: None,
            });
            prior = Some(drained);
        }
        Ok(SequenceProfile {
            started: start,
            wall: start.elapsed(),
            validation,
            runs,
        })
    }
}

fn parse_page(page: &[u8], expected: &[u8], prev: Option<u64>) -> Result<DeviceMarkers> {
    if page.len() != PAGE as usize
        || expected.len() != page.len()
        || page[8..128] != expected[8..128]
        || page[136..] != expected[136..]
    {
        return Err("sequence trace guard or ECB changed".into());
    }
    let start = u64::from_le_bytes(page[..8].try_into()?);
    let end = u64::from_le_bytes(page[128..136].try_into()?);
    let forward = |a: u64, b: u64| -> Result<u64> {
        let ticks = b.wrapping_sub(a);
        if a == 0 || b == 0 || ticks == 0 || ticks >= 1 << 63 {
            return Err("missing or non-monotonic sequence marker".into());
        }
        Ok(ticks)
    };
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
    fn enforce_marker_order_wrap_and_immutable_bytes() {
        let expected = [0; PAGE as usize];
        let mut page = expected;
        assert!(parse_page(&page, &expected, None).is_err());
        page[..8].copy_from_slice(&(u64::MAX - 1).to_le_bytes());
        page[128..136].copy_from_slice(&5u64.to_le_bytes());
        let markers = parse_page(&page, &expected, Some(u64::MAX - 7)).unwrap();
        assert_eq!((markers.span_ticks, markers.gap_ticks), (7, Some(6)));
        assert!(parse_page(&page, &expected, Some(1)).is_err());
        for i in [8, 127, 136, 512, 4095] {
            page[i] = 1;
            assert!(parse_page(&page, &expected, None).is_err());
            page[i] = 0;
        }
    }
}
