// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline Gaudi 2 CoreSight memory frames and timestamped STPv2 events.
//!
//! This module does not enable debug mode, access the accelerator or rely on
//! a profiler library. It accepts a separately obtained, non-wrapping ETR
//! capture with independent source, ownership, integrity and clock evidence.
//! See `upstream DIRECT_SCAL_ACTIVITY.md` for the source tables and restrictions.
//!
//! A hardware event identifies a signal, not an owner's work ID. A stimulus
//! packet timestamps the port transaction. Neither is sufficient by itself
//! for a [super::Capture]. There is intentionally no automatic conversion to
//! a physical-work report or an idle-time claim.

mod formatter;
pub mod live;
mod stm;

use super::{ClockMap, Integrity, ReferenceClock, Result, SourceClock};
use crate::packets::dag::EdmaIssue;
use crate::trace::{Coverage, Engine, Interval, analyze_bounded};
use std::collections::BTreeMap;

/// Names correspond to Gaudi 2 asic_trace/*_core_{hw,sp}_ports.java.
/// All three pairs have different scopes. Last write request is not a
/// memory visibility fence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dma {
    Descriptor,
    Read,
    Write,
}

/// Only physical templates with verified event tables are assigned here.
/// TPC and MME refer to DCORE0. eDMA ranks use the stock five-list profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Signal {
    /// Context start to HALT on DCORE0 TPC0.
    TpcContext,
    /// First and last reads of one DCORE0 MME scratch buffer.
    MmeRead {
        sbte: u8,
    },
    /// First and last writes of one DCORE0 MME accumulator write buffer.
    MmeWrite {
        buffer: u8,
    },
    Edma {
        rank: u8,
        boundary: Dma,
    },
    Pdma {
        channel: u8,
        boundary: Dma,
    },
}

/// Stimulus master assignment must be established independently. Only
/// hardware events have the driver's known master assignment (0x80).
/// Every synchronization and `ASYNC` resynchronization requires an explicit
/// `M8` master packet before any channel selection or data packet, including
/// `M8 0x00` for `Input::Stimulus { master: 0 }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Input {
    Hardware,
    Stimulus { master: u8 },
}

impl Signal {
    /// Physical driver selector, distinct from the trace ID and STM master.
    /// Tier B gaudi2_coresight.h, enum gaudi2_debug_stm_regs_index.
    pub fn selector(self) -> Result<u16> {
        match self {
            Self::TpcContext => Ok(0),
            Self::MmeRead { sbte } if sbte < 5 => Ok(30 + u16::from(sbte)),
            Self::MmeWrite { buffer } if buffer < 2 => Ok(35),
            Self::Edma { rank, .. } if rank < 5 => Ok([37, 38, 53, 54, 69][rank as usize]),
            Self::Pdma { channel, .. } if channel < 2 => Ok(93 + u16::from(channel)),
            _ => Err("unsupported physical STM instance"),
        }
    }

    /// Ordered local port numbers, not packet opcodes or ATB trace IDs.
    pub fn ports(self, input: Input) -> Result<[u8; 2]> {
        self.selector()?;
        let hardware = match input {
            Input::Hardware => true,
            Input::Stimulus { master } if master < 0x80 => false,
            _ => return Err("unsupported stimulus master"),
        };
        let (he, sp) = match self {
            Self::TpcContext => (3, 1),
            Self::MmeRead { .. } => (1, 0),
            Self::MmeWrite { .. } if hardware => return Err("MME write is stimulus only"),
            Self::MmeWrite { buffer } => (0, 2 * buffer),
            Self::Edma { boundary, .. } | Self::Pdma { boundary, .. } => match boundary {
                Dma::Descriptor => (17, 6),
                Dma::Read => (23, 12),
                Dma::Write => (25, 14),
            },
        };
        let start = if hardware { he } else { sp };
        Ok([start, start + 1])
    }

    fn engine(self) -> Engine {
        match self {
            Self::MmeRead { .. } | Self::MmeWrite { .. } => Engine::Mme,
            Self::TpcContext => Engine::Tpc,
            Self::Edma { .. } => Engine::Edma,
            Self::Pdma { .. } => Engine::Pdma,
        }
    }
}

/// Independently expected, serialized, positive-duration signal pairs.
/// A zero count still requires an intact source and its clock.
#[derive(Clone, Copy, Debug)]
pub struct Expected {
    pub signal: Signal,
    pub input: Input,
    pub pairs: u32,
}

/// First-probe hypothesis for a single, isolated eDMA dispatch and slot.
/// Pass the entire [sealed list](crate::packets::dag::Dag::edma_issues).
/// Expect one hardware signal pair per LIN_DMA and none on padded ranks.
/// This tests whether the chosen boundary occurs once per transfer. In
/// particular, descriptor completion with WRCOMP clear is unconfirmed.
/// Run each boundary in a separate capture. Never infer work IDs from it.
pub fn edma_probe(
    issues: &[EdmaIssue],
    boundary: Dma,
) -> Result<[Expected; EdmaIssue::RANK_COUNT]> {
    if issues.is_empty()
        || issues.len() > EdmaIssue::RANK_COUNT
        || issues.iter().enumerate().any(|(rank, i)| {
            i.dispatch != 0
                || i.ordinal != 0
                || usize::from(i.rank) != rank
                || i.bytes == 0
                || (i.src | i.dst | u64::from(i.bytes)) & 127 != 0
                || i.src.abs_diff(i.dst) < u64::from(i.bytes)
        })
    {
        return Err("expected one sealed ranked eDMA slot");
    }
    Ok(std::array::from_fn(|rank| Expected {
        signal: Signal::Edma {
            rank: rank as u8,
            boundary,
        },
        input: Input::Hardware,
        pairs: u32::from(rank < issues.len()),
    }))
}

#[derive(Clone, Copy, Debug)]
pub struct Manifest<'a> {
    pub capture_id: u64,
    pub expected: &'a [Expected],
}

/// Actual, independently checked source configuration. One trace ID per
/// physical STM. Both masks describe the full configuration, not filters
/// applied later. Only the Gaudi 2 driver's STMHEMCR=7 profile is accepted.
#[derive(Clone, Copy, Debug)]
pub struct Stream {
    pub stm_index: u16,
    pub trace_id: u8,
    pub hardware_mask: u64,
    pub stimulus_mask: u32,
    pub event_control: u32,
    pub integrity: Integrity,
    pub clock: Option<SourceClock>,
}

/// A complete aligned memory capture from one exclusive observation.
/// `written_bytes` is an independently known total including padding. The
/// wrapped ETR write pointer alone does not establish it. Integrity covers
/// source isolation, error reporting, all upstream buffers and final drain.
#[derive(Clone, Copy, Debug)]
pub struct Capture<'a> {
    pub capture_id: u64,
    pub integrity: Integrity,
    pub reference: ReferenceClock,
    pub streams: &'a [Stream],
    pub capacity_bytes: u64,
    pub written_bytes: u64,
    pub frames: &'a [u8],
}

/// Raw stimulus payload. No interpretation as a work tag is implied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Payload {
    pub bits: u8,
    pub value: u64,
    pub marked: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stamp {
    pub raw_tick: u64,
    pub reference_tick: u64,
    pub stimulus: Option<Payload>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pair {
    pub signal: Signal,
    pub trace_id: u8,
    pub start: Stamp,
    pub end: Stamp,
}

#[derive(Debug)]
pub struct Observations {
    pub capture_id: u64,
    pub measured_hz: u64,
    /// In manifest then source arrival order. No work IDs or serials
    /// have been synthesized from packet order.
    pub pairs: Vec<Pair>,
    /// Simultaneous coverage of just the selected signal intervals. A gap
    /// means no selected signal interval, never device-wide idle.
    pub signal_coverage: Option<Coverage>,
}

fn profile(job: Expected, stream: Stream) -> Result<stm::Profile> {
    let clock = stream.clock.ok_or("missing STM calibration")?;
    if stream.integrity != Integrity::Complete || stream.event_control != 7 {
        return Err("unproven STM integrity or error detection");
    }
    let ports = job.signal.ports(job.input)?;
    let mask = 3u32 << ports[0];
    let (he, sp, master) = match job.input {
        Input::Hardware => (u64::from(mask), 0, None),
        Input::Stimulus { master } => (0, mask, Some(master)),
    };
    if (he, sp) != (stream.hardware_mask, stream.stimulus_mask) {
        return Err("unverified STM input selection");
    }
    Ok(stm::Profile {
        master,
        ports,
        hz: clock.hz,
        bits: clock.bits,
    })
}

/// Decode whole 16-byte formatter frames and require a complete STPv2
/// alignment, version and frequency on every declared source. The decoder
/// refuses approximate timestamps, loss reports, ambiguous associations
/// and errors in any stream. No partial coverage escapes a failure.
pub fn decode(manifest: Manifest<'_>, capture: Capture<'_>) -> Result<Observations> {
    if manifest.capture_id == 0
        || manifest.capture_id != capture.capture_id
        || capture.integrity != Integrity::Complete
        || capture.written_bytes != capture.frames.len() as u64
        || capture.written_bytes >= capture.capacity_bytes
        || !capture.capacity_bytes.is_multiple_of(16)
    {
        return Err("unverified, truncated or wrapped ETR capture");
    }
    if manifest.expected.is_empty()
        || manifest.expected.len() != capture.streams.len()
        || manifest.expected.len() > usize::from(formatter::MAX_ID)
    {
        return Err("missing or extra STM streams");
    }
    let reference = capture.reference;
    let measured_hz = reference.check()?;
    let mut sources = BTreeMap::new();
    let mut data = BTreeMap::new();
    for stream in capture.streams {
        if !(1..=formatter::MAX_ID).contains(&stream.trace_id)
            || sources.insert(stream.stm_index, stream).is_some()
            || data.insert(stream.trace_id, Vec::new()).is_some()
        {
            return Err("invalid or duplicate STM selector or trace ID");
        }
    }
    let mut bindings = Vec::with_capacity(manifest.expected.len());
    for &job in manifest.expected {
        let index = job.signal.selector()?;
        let stream = *sources
            .remove(&index)
            .ok_or("missing or repeated physical STM")?;
        bindings.push((
            job,
            stream.trace_id,
            profile(job, stream)?,
            ClockMap::new(stream.clock, reference)?,
        ));
    }
    formatter::split(capture.frames, |id, value| {
        let bytes = data.get_mut(&id).ok_or("foreign trace ID")?;
        if let Some(byte) = value {
            bytes.push(byte);
        }
        Ok(())
    })?;
    let mut pairs = Vec::new();
    for (job, trace_id, profile, mut timing) in bindings {
        let wire = &data[&trace_id];
        let mut start = None;
        let mut remaining = job.pairs;
        stm::decode(wire, profile, |opening, tick, stimulus| {
            let stamp = Stamp {
                raw_tick: tick,
                reference_tick: timing.read(tick, reference)?,
                stimulus,
            };
            if remaining == 0 {
                return Err("extra signal on active or padded source");
            }
            if opening {
                if start.replace(stamp).is_some() {
                    return Err("overlapping or repeated start without correlation");
                }
            } else {
                let begin = start.take().ok_or("completion without start")?;
                if begin.reference_tick == stamp.reference_tick {
                    return Err("zero-length signal pair");
                }
                pairs.push(Pair {
                    signal: job.signal,
                    trace_id,
                    start: begin,
                    end: stamp,
                });
                remaining -= 1;
            }
            Ok(())
        })?;
        if start.is_some() || remaining != 0 {
            return Err("missing expected signal pairs");
        }
    }
    let signal_coverage = if pairs.is_empty() {
        None
    } else {
        Some(analyze_bounded(
            reference.before,
            reference.after,
            pairs.iter().map(|p| Interval {
                engine: p.signal.engine(),
                start: p.start.reference_tick,
                end: p.end.reference_tick,
            }),
        )?)
    };
    Ok(Observations {
        capture_id: capture.capture_id,
        measured_hz,
        pairs,
        signal_coverage,
    })
}

#[cfg(test)]
mod tests;
