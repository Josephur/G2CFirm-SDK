// SPDX-License-Identifier: MIT OR Apache-2.0
//! Opt-in validation of **already decoded physical engine events**.
//!
//! [coresight] separately decodes a narrow set of physical signal pairs
//! from external memory traces. It cannot infer ownership or work tokens.
//! No device access or capture provider lives here.
//! The provider must establish physical start and completion semantics,
//! source identity, ownership, loss accounting and an exact clock map.
//! Build the [Manifest] independently from the work actually issued,
//! excluding inactive ranks, skipped slots and padding. Never infer it from
//! the events received. The validator checks consistency of these inputs,
//! not the provider's evidence or the completeness of the manifest itself.
//!
//! A QMAN timestamp includes queue delay and may belong to an idle worker.
//! There is deliberately no conversion from a queue interval or [super::Interval].
//!
//! ```compile_fail
//! use g2cf_exec::trace::{Interval, activity::Event};
//! fn queue_as_engine(queue: Interval) -> Event {
//!     queue.into()
//! }
//! ```

pub mod coresight;

use super::{Coverage, Engine, Interval, analyze_bounded, calibrate};
use crate::packets::dag::EdmaIssue;
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
    time::Duration,
};

type Result<T> = std::result::Result<T, &'static str>;

/// Logical identity assigned by a qualified decoder. The fields do not
/// specify register numbers, packet encodings or silicon rank limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Source {
    Mme { rank: u16, component: u16 },
    Tpc { rank: u16 },
    Edma { rank: u16 },
    Pdma { channel: u16 },
}

impl Source {
    pub fn engine(self) -> Engine {
        match self {
            Self::Mme { .. } => Engine::Mme,
            Self::Tpc { .. } => Engine::Tpc,
            Self::Edma { .. } => Engine::Edma,
            Self::Pdma { .. } => Engine::Pdma,
        }
    }
}

/// Repeated programs have different occurrence indices. The ordinal
/// distinguishes work items in a single dispatch, including DMA transfers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Work {
    pub occurrence: u32,
    pub dispatch: u32,
    pub ordinal: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct Expected {
    pub source: Source,
    pub work: Work,
    /// A decoded correlation key, unique on this source for this capture.
    pub token: u64,
    /// Physical fragments on this source. Each requires its own pair.
    pub fragments: u32,
}

impl Expected {
    /// Bind a [`crate::packets::dag::Dag::edma_issues`] entry to a provider's
    /// independent correlation key and physical fragment count. The stock
    /// context ID is zero. A list ordinal alone cannot identify an event.
    pub fn edma(issue: &EdmaIssue, occurrence: u32, token: u64, fragments: u32) -> Self {
        Self {
            source: Source::Edma { rank: issue.rank },
            work: Work {
                occurrence,
                dispatch: issue.dispatch,
                ordinal: issue.ordinal,
            },
            token,
            fragments,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Manifest<'a> {
    /// Provider-assigned owner and capture identity, unique across replays.
    pub capture_id: u64,
    /// Every engine listed must have work and include all of its active
    /// sources. Omit groups with unknown coverage.
    pub groups: &'a [Engine],
    pub expected: &'a [Expected],
}

/// An independent, wrapping 64-bit reference clock bracket. The measured
/// rate must agree with the declared nominal rate within the supplied
/// parts-per-million tolerance, including host sampling uncertainty.
#[derive(Clone, Copy, Debug)]
pub struct ReferenceClock {
    pub before: u64,
    pub after: u64,
    pub hz: u64,
    pub elapsed: Duration,
    pub tolerance_ppm: u32,
}

/// Exact source counter values at the two reference anchors. A source may
/// have a different frequency, phase and width. Set [Stream::clock] to
/// `None` if either anchor or the phase relationship is uncertain.
#[derive(Clone, Copy, Debug)]
pub struct SourceClock {
    pub bits: u8,
    pub hz: u64,
    pub at_before: u64,
    pub at_after: u64,
}

/// Evidence from both the transport and each individual source is required.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Integrity {
    Complete,
    Unknown,
    Dropped,
    Overflow,
}

#[derive(Clone, Copy, Debug)]
pub struct Stream {
    pub source: Source,
    pub integrity: Integrity,
    pub clock: Option<SourceClock>,
    /// Independently observed serial bounds of the decoded event stream.
    /// Expand any hardware serial wrap before validation. Only
    /// [validate_edma_probe] accepts equal bounds on a proven padded rank.
    pub first_serial: u64,
    pub next_serial: u64,
}

/// Engine boundaries only. A queue issue, fence or host completion does
/// not identify either boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edge {
    Start,
    Complete,
}

#[derive(Clone, Copy, Debug)]
pub struct Event {
    pub capture_id: u64,
    pub source: Source,
    pub serial: u64,
    pub token: u64,
    /// Zero-based within this source and token.
    pub fragment: u32,
    pub edge: Edge,
    pub raw_tick: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct Capture<'a> {
    pub capture_id: u64,
    pub integrity: Integrity,
    pub reference: ReferenceClock,
    pub streams: &'a [Stream],
    /// Events from different sources may interleave. Preserve each source's
    /// arrival order. Sorting by timestamp would conceal regressions.
    pub events: &'a [Event],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    pub source: Source,
    pub work: Work,
    pub fragment: u32,
    /// Half-open interval in wrapping reference ticks.
    pub start: u64,
    pub end: u64,
}

#[derive(Debug)]
pub struct Report {
    pub measured_hz: u64,
    pub segments: Vec<Segment>,
    groups: usize,
    coverage: Coverage,
}

impl Report {
    /// Exact masks for observed groups only. For a partial capture, bin
    /// zero and gaps mean no observed group covered those ticks.
    pub fn coverage(&self) -> &Coverage {
        &self.coverage
    }

    /// Union for one group or simultaneous coverage of every named group,
    /// including any additional groups. Returns `None` for unknown coverage.
    pub fn inclusive_ticks(&self, groups: &[Engine]) -> Option<u64> {
        let mask = groups.iter().fold(0, |m, engine| m | engine.mask());
        (mask != 0 && mask & self.groups == mask).then(|| {
            self.coverage
                .ticks
                .iter()
                .enumerate()
                .filter(|(i, _)| i & mask == mask)
                .map(|(_, ticks)| ticks)
                .sum()
        })
    }

    /// Percentage of first-start to last-completion time.
    pub fn inclusive_percent(&self, groups: &[Engine]) -> Option<f64> {
        Some(100.0 * self.inclusive_ticks(groups)? as f64 / self.coverage.span_ticks as f64)
    }

    /// Offsets from the first start, restricted to captures with complete
    /// MME, TPC, eDMA and PDMA coverage. Excludes leading and trailing time.
    pub fn idle(&self) -> Option<&[Range<u64>]> {
        let all =
            Engine::Mme.mask() | Engine::Tpc.mask() | Engine::Edma.mask() | Engine::Pdma.mask();
        (self.groups == all).then_some(&self.coverage.gaps)
    }
}

impl ReferenceClock {
    fn check(self) -> Result<u64> {
        let measured = calibrate(self.before, self.after, self.elapsed)?;
        if self.hz == 0 || self.tolerance_ppm >= 1_000_000 {
            return Err("invalid reference rate or tolerance");
        }
        // Compare the unrounded rate. Whole-Hz rounding in the displayed
        // calibration must never hide an out-of-tolerance clock.
        let nominal = self
            .elapsed
            .as_nanos()
            .checked_mul(self.hz.into())
            .ok_or("unrepresentable reference interval")?;
        let observed = u128::from(self.after.wrapping_sub(self.before)) * 1_000_000_000;
        let allowed = nominal
            .checked_mul(self.tolerance_ppm.into())
            .ok_or("unrepresentable clock tolerance")?
            / 1_000_000;
        if observed.abs_diff(nominal) > allowed {
            return Err("reference clock outside calibration tolerance");
        }
        Ok(measured)
    }
}

fn scale(ticks: u64, from: u64, to: u64) -> Result<u64> {
    let value = u128::from(ticks) * u128::from(to);
    if from == 0 || to == 0 || !value.is_multiple_of(u128::from(from)) {
        return Err("inexact source clock conversion");
    }
    u64::try_from(value / u128::from(from)).map_err(|_| "clock conversion overflow")
}

struct Cursor {
    timing: ClockMap,
    next: u64,
    end: u64,
}

impl Cursor {
    fn new(stream: Stream, reference: ReferenceClock, inactive: bool) -> Result<Self> {
        if stream.integrity != Integrity::Complete
            || stream.first_serial > stream.next_serial
            || (stream.first_serial == stream.next_serial) != inactive
        {
            return Err("missing or incomplete source stream");
        }
        Ok(Self {
            timing: ClockMap::new(stream.clock, reference)?,
            next: stream.first_serial,
            end: stream.next_serial,
        })
    }

    fn read(&mut self, event: Event, reference: ReferenceClock) -> Result<u64> {
        if event.serial != self.next || self.next == self.end {
            return Err("missing, extra or malformed source event");
        }
        self.next += 1;
        self.timing.read(event.raw_tick, reference)
    }
}

/// Shared clock proof, independent of the transport's loss accounting.
struct ClockMap {
    clock: SourceClock,
    mask: u64,
    last: u64,
}

impl ClockMap {
    fn new(clock: Option<SourceClock>, reference: ReferenceClock) -> Result<Self> {
        let clock = clock.ok_or("missing exact source clock map")?;
        let mask = match clock.bits {
            1..=63 => (1u64 << clock.bits) - 1,
            64 => u64::MAX,
            _ => return Err("invalid source clock width"),
        };
        let span = reference.after.wrapping_sub(reference.before);
        let expected = scale(span, reference.hz, clock.hz)?;
        if clock.at_before > mask
            || clock.at_after > mask
            || expected > mask
            || clock.at_after.wrapping_sub(clock.at_before) & mask != expected
        {
            return Err("ambiguous wrap or inconsistent source anchors");
        }
        Ok(Self {
            clock,
            mask,
            last: 0,
        })
    }

    fn read(&mut self, tick: u64, reference: ReferenceClock) -> Result<u64> {
        if tick > self.mask {
            return Err("missing, extra or malformed source event");
        }
        let raw = tick.wrapping_sub(self.clock.at_before) & self.mask;
        let offset = scale(raw, self.clock.hz, reference.hz)?;
        if offset == 0
            || offset >= reference.after.wrapping_sub(reference.before)
            || offset < self.last
        {
            return Err("stale or out-of-order source timestamp");
        }
        self.last = offset;
        Ok(reference.before.wrapping_add(offset))
    }
}

/// Match each expected fragment to one physical start and one completion.
/// Check all inputs before reporting coverage. The result preserves manifest
/// order even when workers complete out of order. A failure yields no partial
/// measurements. This function neither acquires a device nor authenticates
/// a provider's claims about the nature of its events.
///
/// Synthetic example with one decoded transfer and a wrapping 8-bit source.
///
/// ```
/// use g2cf_exec::trace::{activity::*, Engine::Pdma};
/// use std::time::Duration;
/// let source = Source::Pdma { channel: 0 };
/// let job = Expected {
///     source, token: 9, fragments: 1,
///     work: Work { occurrence: 0, dispatch: 2, ordinal: 0 },
/// };
/// let stream = Stream {
///     source, integrity: Integrity::Complete, first_serial: 11, next_serial: 13,
///     clock: Some(SourceClock { bits: 8, hz: 1_000_000, at_before: 250, at_after: 4 }),
/// };
/// let start = Event {
///     capture_id: 7, source, serial: 11, token: 9, fragment: 0,
///     edge: Edge::Start, raw_tick: 252,
/// };
/// let end = Event { serial: 12, edge: Edge::Complete, raw_tick: 2, ..start };
/// let r = validate(
///     Manifest { capture_id: 7, groups: &[Pdma], expected: &[job] },
///     Capture {
///         capture_id: 7, integrity: Integrity::Complete, streams: &[stream],
///         events: &[start, end],
///         reference: ReferenceClock {
///             before: 200, after: 220, hz: 2_000_000,
///             elapsed: Duration::from_micros(10), tolerance_ppm: 0,
///         },
///     },
/// )?;
/// assert_eq!(r.inclusive_ticks(&[Pdma]), Some(12));
/// assert!(r.idle().is_none());
/// # Ok::<(), &'static str>(())
/// ```
pub fn validate(manifest: Manifest<'_>, capture: Capture<'_>) -> Result<Report> {
    validate_streams(manifest, capture, &[])
}

/// Check an isolated stock compute eDMA capture, including padded ranks.
///
/// Supply the complete [sealed issue list](crate::packets::dag::Dag::edma_issues)
/// for one occurrence. Build the manifest in list order with [Expected::edma]
/// using the provider's independently established tokens and fragment counts.
/// Every rank must have a calibrated stream with observed serial bounds.
/// A rank without a transfer must have equal bounds and no events, even
/// though its completion message still retires. A missing stream is an error.
///
/// This checks decoded inputs only. It cannot attest to the origin of the
/// supplied list or to physical event semantics. The report covers eDMA
/// alone, so [Report::idle] always returns `None`.
pub fn validate_edma_probe(
    issues: &[EdmaIssue],
    manifest: Manifest<'_>,
    capture: Capture<'_>,
) -> Result<Report> {
    if manifest.groups != [Engine::Edma]
        || issues.len() != manifest.expected.len()
        || capture.streams.len() != EdmaIssue::RANK_COUNT
    {
        return Err("expected one complete stock compute eDMA capture");
    }
    let first = manifest.expected.first().ok_or("missing eDMA work")?;
    let mut active = [false; EdmaIssue::RANK_COUNT];
    for (issue, job) in issues.iter().zip(manifest.expected) {
        if job.source != (Source::Edma { rank: issue.rank })
            || job.work.occurrence != first.work.occurrence
            || job.work.dispatch != issue.dispatch
            || job.work.ordinal != issue.ordinal
        {
            return Err("eDMA manifest differs from issued work");
        }
        *active
            .get_mut(usize::from(issue.rank))
            .ok_or("invalid compute eDMA rank")? = true;
    }
    let inactive: Vec<_> = active
        .iter()
        .enumerate()
        .filter(|(_, used)| !**used)
        .map(|(rank, _)| Source::Edma { rank: rank as u16 })
        .collect();
    validate_streams(manifest, capture, &inactive)
}

fn validate_streams(
    manifest: Manifest<'_>,
    capture: Capture<'_>,
    inactive: &[Source],
) -> Result<Report> {
    if capture.capture_id != manifest.capture_id || capture.integrity != Integrity::Complete {
        return Err("wrong capture or missing transport integrity");
    }
    let reference = capture.reference;
    let measured_hz = reference.check()?;
    let mut streams = BTreeMap::new();
    for &stream in capture.streams {
        let cursor = Cursor::new(stream, reference, inactive.contains(&stream.source))?;
        if streams.insert(stream.source, cursor).is_some() {
            return Err("duplicate source stream");
        }
    }
    if inactive.iter().any(|s| !streams.contains_key(s)) {
        return Err("missing inactive source stream");
    }
    let mut groups = 0;
    for engine in manifest.groups {
        if groups & engine.mask() != 0 {
            return Err("duplicate engine group");
        }
        groups |= engine.mask();
    }
    let mut tokens = BTreeMap::new();
    let mut work = BTreeSet::new();
    let mut expected_groups = 0;
    let mut count = 0usize;
    for &job in manifest.expected {
        expected_groups |= job.source.engine().mask();
        if job.fragments == 0
            || !streams.contains_key(&job.source)
            || !work.insert((job.source, job.work))
            || tokens
                .insert((job.source, job.token), (count, job.fragments))
                .is_some()
        {
            return Err("unknown source, missing fragments or ambiguous work identity");
        }
        count = count
            .checked_add(job.fragments as usize)
            .ok_or("fragment count overflow")?;
    }
    if groups == 0
        || groups != expected_groups
        || count.checked_mul(2) != Some(capture.events.len())
    {
        return Err("engine group or event count mismatch");
    }

    // Bound this allocation by the supplied record slice, never by an
    // unchecked fragment count in the manifest.
    let mut pairs = vec![(None, None); count];
    for &event in capture.events {
        if event.capture_id != manifest.capture_id {
            return Err("foreign event");
        }
        let &(base, n) = tokens
            .get(&(event.source, event.token))
            .ok_or("unowned event")?;
        if event.fragment >= n {
            return Err("unowned fragment");
        }
        let tick = streams
            .get_mut(&event.source)
            .ok_or("missing source")?
            .read(event, reference)?;
        let (start, end) = &mut pairs[base + event.fragment as usize];
        match event.edge {
            Edge::Start if start.is_none() => *start = Some(tick),
            Edge::Complete if start.is_some() && end.is_none() => *end = Some(tick),
            _ => return Err("duplicate or out-of-order fragment edge"),
        }
    }
    if streams.values().any(|s| s.next != s.end) {
        return Err("missing trailing source events");
    }

    let mut pairs = pairs.into_iter();
    let mut segments = Vec::with_capacity(count);
    for job in manifest.expected {
        for fragment in 0..job.fragments {
            let Some((Some(start), Some(end))) = pairs.next() else {
                return Err("incomplete fragment");
            };
            segments.push(Segment {
                source: job.source,
                work: job.work,
                fragment,
                start,
                end,
            });
        }
    }
    let coverage = analyze_bounded(
        reference.before,
        reference.after,
        segments.iter().map(|s| Interval {
            engine: s.source.engine(),
            start: s.start,
            end: s.end,
        }),
    )?;
    Ok(Report {
        measured_hz,
        segments,
        groups,
        coverage,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trace::duration;
    use Engine::{Edma, Mme, Pdma, Tpc};

    const ID: u64 = 47;
    const SERIAL: u64 = u64::MAX - 4;
    const HZ: u64 = 50_000_000;
    const GROUPS: [Engine; 4] = [Mme, Tpc, Edma, Pdma];

    #[derive(Clone)]
    struct Fixture {
        reference: ReferenceClock,
        streams: Vec<Stream>,
        expected: Vec<Expected>,
        events: Vec<Event>,
        groups: Vec<Engine>,
    }

    impl Fixture {
        fn new() -> Self {
            // Independent phases, widths and rates. The 64-bit reference and
            // each source wrap. The first TPC tick legitimately equals zero.
            let before = u64::MAX - 8;
            let reference = ReferenceClock {
                before,
                after: before.wrapping_add(20),
                hz: HZ,
                elapsed: Duration::from_nanos(400),
                tolerance_ppm: 0,
            };
            let descriptions = [
                (
                    Source::Mme {
                        rank: 0,
                        component: 1,
                    },
                    64,
                    HZ,
                    u64::MAX - 5,
                    14,
                ),
                (Source::Tpc { rank: 1 }, 8, HZ * 2, 250, 34),
                (Source::Edma { rank: 2 }, 16, HZ / 2, 65534, 8),
                (Source::Pdma { channel: 3 }, 32, HZ, 0xffff_fffc, 16),
            ];
            let mut streams = Vec::new();
            let mut expected = Vec::new();
            for (source, bits, hz, at_before, at_after) in descriptions {
                let fragments = if source.engine() == Pdma { 2 } else { 1 };
                streams.push(Stream {
                    source,
                    integrity: Integrity::Complete,
                    clock: Some(SourceClock {
                        bits,
                        hz,
                        at_before,
                        at_after,
                    }),
                    first_serial: SERIAL,
                    next_serial: SERIAL + 2 * u64::from(fragments),
                });
                expected.push(Expected {
                    source,
                    work: Work {
                        occurrence: 1,
                        dispatch: 2,
                        ordinal: 3,
                    },
                    token: 12,
                    fragments,
                });
            }
            // Capture order is deliberately unrelated to global timestamp order.
            let events = [
                (0, 0, u64::MAX - 3),
                (1, 0, 0),
                (0, 1, 4),
                (1, 1, 16),
                (2, 0, 0),
                (2, 1, 2),
                (3, 0, 1),
                (3, 1, 3),
                (3, 2, 9),
                (3, 3, 12),
            ]
            .into_iter()
            .map(|(i, serial, raw_tick)| Event {
                capture_id: ID,
                source: streams[i].source,
                serial: SERIAL + serial,
                token: 12,
                fragment: (serial / 2) as u32,
                edge: if serial % 2 == 0 {
                    Edge::Start
                } else {
                    Edge::Complete
                },
                raw_tick,
            })
            .collect();
            Self {
                reference,
                streams,
                expected,
                events,
                groups: GROUPS.to_vec(),
            }
        }

        fn manifest(&self) -> Manifest<'_> {
            Manifest {
                capture_id: ID,
                groups: &self.groups,
                expected: &self.expected,
            }
        }

        fn capture(&self) -> Capture<'_> {
            Capture {
                capture_id: ID,
                integrity: Integrity::Complete,
                reference: self.reference,
                streams: &self.streams,
                events: &self.events,
            }
        }

        fn validate(&self) -> Result<Report> {
            validate(self.manifest(), self.capture())
        }
    }

    #[test]
    fn four_clocks_fragments_exact_bins_and_inclusive_overlap() {
        let f = Fixture::new();
        let r = f.validate().unwrap();
        let c = r.coverage();
        assert_eq!(c.origin, f.reference.before.wrapping_add(2));
        assert_eq!(c.span_ticks, 14);
        assert_eq!(c.ticks, [2, 1, 1, 3, 0, 0, 0, 2, 3, 0, 0, 0, 0, 0, 0, 2]);
        assert_eq!(r.idle().unwrap(), std::slice::from_ref(&(9..11)));
        assert_eq!(r.measured_hz, HZ);
        assert_eq!(
            duration(c.span_ticks, r.measured_hz),
            Some(Duration::from_nanos(280))
        );
        assert_eq!(r.inclusive_ticks(&[Mme, Tpc, Edma]), Some(4));
        assert_eq!(r.inclusive_percent(&[Mme, Tpc]), Some(50.0));
        assert_eq!(r.inclusive_ticks(&[Pdma]), Some(5));
        assert_eq!(r.inclusive_ticks(&[]), None);
        let offsets: Vec<_> = r
            .segments
            .iter()
            .map(|p| {
                (
                    p.fragment,
                    p.start.wrapping_sub(f.reference.before),
                    p.end.wrapping_sub(f.reference.before),
                )
            })
            .collect();
        assert_eq!(
            offsets,
            [(0, 2, 10), (0, 3, 11), (0, 4, 8), (0, 5, 7), (1, 13, 16)]
        );
    }

    #[test]
    fn nested_fragments_and_tied_edges_count_each_source_tick_once() {
        let mut f = Fixture::new();
        // The second fragment starts at the first fragment's start tick
        // and completes first. Source order and work order differ.
        f.events[7].edge = Edge::Start;
        f.events[7].fragment = 1;
        f.events[7].raw_tick = 1;
        f.events[8].edge = Edge::Complete;
        f.events[8].raw_tick = 3;
        f.events[9].fragment = 0;
        let r = f.validate().unwrap();
        assert_eq!(r.inclusive_ticks(&[Pdma]), Some(11));
        assert_eq!(r.segments[3].fragment, 0);
        assert_eq!(r.segments[4].fragment, 1);
        assert!(r.idle().unwrap().is_empty());
        assert_eq!(
            r.coverage().ticks.iter().sum::<u64>(),
            r.coverage().span_ticks
        );
    }

    #[test]
    fn a_missing_group_is_unknown_even_when_the_other_groups_are_complete() {
        let mut f = Fixture::new();
        f.expected.pop();
        f.events.truncate(6);
        f.streams.pop();
        assert!(f.validate().is_err());
        f.groups.pop();
        let r = f.validate().unwrap();
        assert_eq!(r.idle(), None);
        assert_eq!(r.inclusive_ticks(&[Pdma]), None);
        assert_eq!(r.inclusive_percent(&[Tpc, Pdma]), None);
        assert_eq!(r.inclusive_ticks(&[Mme, Tpc, Edma]), Some(4));
        f.groups.push(Edma);
        assert!(f.validate().is_err());
    }

    #[test]
    fn require_transport_and_per_source_loss_proofs_and_fresh_identity() {
        let f = Fixture::new();
        let mut c = f.capture();
        c.capture_id += 1;
        assert!(validate(f.manifest(), c).is_err());
        for integrity in [Integrity::Dropped, Integrity::Overflow, Integrity::Unknown] {
            let mut c = f.capture();
            c.integrity = integrity;
            assert!(validate(f.manifest(), c).is_err());
            for i in 0..4 {
                let mut b = f.clone();
                b.streams[i].integrity = integrity;
                assert!(b.validate().is_err());
            }
        }
        for i in 0..f.events.len() {
            let mut b = f.clone();
            b.events[i].capture_id -= 1;
            assert!(b.validate().is_err());
            let mut b = f.clone();
            b.events[i].serial -= 1;
            assert!(b.validate().is_err());
            let mut b = f.clone();
            b.events.remove(i);
            assert!(b.validate().is_err());
        }
        let mut b = f.clone();
        b.streams[0].first_serial -= 1;
        assert!(b.validate().is_err());
        let mut b = f.clone();
        b.streams[0].next_serial += 1;
        assert!(b.validate().is_err());
        let mut b = f.clone();
        b.streams.push(f.streams[0]);
        assert!(b.validate().is_err());
        let mut b = f.clone();
        b.streams.remove(0);
        assert!(b.validate().is_err());
    }

    #[test]
    fn repeated_work_needs_distinct_ids_even_when_event_counts_match() {
        let mut f = Fixture::new();
        // Split the two PDMA fragments into two occurrences on the same source.
        f.expected[3].fragments = 1;
        let mut next = f.expected[3];
        next.work.occurrence += 1;
        f.expected.push(next);
        for e in &mut f.events[8..] {
            e.fragment = 0;
        }
        assert!(f.validate().is_err());
        f.expected[4].token = 19;
        assert!(f.validate().is_err());
        for e in &mut f.events[8..] {
            e.token = 19;
        }
        assert!(f.validate().is_ok());
        f.expected[4].work = f.expected[3].work;
        assert!(f.validate().is_err());
    }

    #[test]
    fn reject_missing_fragments_unknown_tokens_duplicates_and_wrong_edges() {
        let f = Fixture::new();
        for n in [0, 1, 3, u32::MAX] {
            let mut b = f.clone();
            b.expected[3].fragments = n;
            assert!(b.validate().is_err());
        }
        for i in 0..f.events.len() {
            let mut b = f.clone();
            b.events[i].token += 1;
            assert!(b.validate().is_err());
            let mut b = f.clone();
            b.events[i].fragment ^= 1;
            assert!(b.validate().is_err());
            let mut b = f.clone();
            b.events[i].edge = match b.events[i].edge {
                Edge::Start => Edge::Complete,
                Edge::Complete => Edge::Start,
            };
            assert!(b.validate().is_err());
        }
        let mut b = f.clone();
        b.events[0].source = Source::Tpc { rank: 77 };
        assert!(b.validate().is_err());
        let mut b = f.clone();
        b.events[8].fragment = 0;
        b.events[9].fragment = 0;
        assert!(b.validate().is_err());
    }

    #[test]
    fn reject_ambiguous_wrap_drift_uncertain_phase_and_inexact_scaling() {
        let f = Fixture::new();
        for (bits, hz, at_before, at_after) in [
            (0, HZ * 2, 250, 34),
            (65, HZ * 2, 250, 34),
            (8, 0, 250, 34),
            (8, HZ * 2, 250, 33),
            (8, HZ * 2, 506, 34),
            (8, HZ * 2, 250, 290),
            (8, 640_000_000, 250, 250), // exactly one whole cycle
            (8, HZ * 15, 250, 38),      // 300 ticks alias a shorter capture
            (8, 1, 250, 250),
        ] {
            let mut b = f.clone();
            b.streams[1].clock = Some(SourceClock {
                bits,
                hz,
                at_before,
                at_after,
            });
            assert!(b.validate().is_err());
        }
        let mut b = f.clone();
        b.streams[0].clock = None;
        assert!(b.validate().is_err());
        for raw_tick in [1, 256, 250, 34, 36, 16, 18] {
            // Fractional common tick, high bits, boundaries, stale, equal or reversed.
            let mut b = f.clone();
            b.events[1].raw_tick = raw_tick;
            assert!(b.validate().is_err());
        }
        let mut b = f.clone();
        b.events[8].raw_tick = 2; // valid pair, backwards on this source
        assert!(b.validate().is_err());
        for span in [0, 1 << 63, u64::MAX] {
            let mut b = f.clone();
            b.reference.after = b.reference.before.wrapping_add(span);
            assert!(b.validate().is_err());
        }
    }

    #[test]
    fn reference_tolerance_uses_the_unrounded_rate() {
        let mut f = Fixture::new();
        f.reference.elapsed = Duration::from_nanos(401);
        f.reference.tolerance_ppm = 2493;
        assert!(f.validate().is_err());
        f.reference.tolerance_ppm = 2494;
        assert!(f.validate().is_ok());
        f.reference.tolerance_ppm = 1_000_000;
        assert!(f.validate().is_err());
        let c = ReferenceClock {
            before: 0,
            after: 4,
            hz: 1,
            elapsed: Duration::from_secs(3),
            tolerance_ppm: 0,
        };
        assert_eq!(calibrate(c.before, c.after, c.elapsed), Ok(1));
        assert!(c.check().is_err());
    }
}
