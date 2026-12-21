// SPDX-License-Identifier: MIT OR Apache-2.0
//! Common-clock hardware activity decoding for live Gaudi 2 CoreSight ETR captures.
//!
//! Decodes 16-byte CoreSight memory formatter frames (Arm IHI 0029D §D4.2) and
//! STPv2 hardware-event / stimulus packets (Arm DDI 0528B) emitted on the shared
//! 50 MHz PSOC timestamp counter, lifts per-source timestamps into a verified
//! PSOC clock bracket, and feeds the resulting engine intervals directly into
//! [`crate::trace::analyze_bounded`] / [`crate::trace::analyze`].

use super::{Dma, Input, Result, Signal, formatter};
use crate::trace::{Coverage, Engine, Interval, analyze_bounded, calibrate};
use std::{collections::BTreeMap, ops::Range, time::Duration};

/// Configured Gaudi 2 CoreSight STM + local ETF source for live hardware tracing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceSpec {
    pub engine: Engine,
    pub stm_index: u16,
    pub etf_index: u16,
    pub trace_id: u8,
    pub open_port: u8,
    pub close_port: u8,
    pub hardware: bool,
    pub master: u8,
}

impl SourceSpec {
    /// Build a live source descriptor from a verified [`Signal`] and [`Input`].
    pub fn from_signal(signal: Signal, input: Input, trace_id: u8) -> Result<Self> {
        if !(1..=formatter::MAX_ID).contains(&trace_id) {
            return Err("invalid CoreSight trace ID");
        }
        let selector = signal.selector()?;
        let ports = signal.ports(input)?;
        let (hardware, master) = match input {
            Input::Hardware => (true, 0x80),
            Input::Stimulus { master } => (false, master),
        };
        Ok(Self {
            engine: signal.engine(),
            stm_index: selector,
            etf_index: selector,
            trace_id,
            open_port: ports[0],
            close_port: ports[1],
            hardware,
            master,
        })
    }

    /// Context start (`HE 3`) to HALT (`HE 4`) on any physical Gaudi 2 TPC.
    ///
    /// DCORE0 has 7 TPC slots (`0..=6`, STM/ETF `0..=6`), and DCORE1–3 have 6
    /// TPC slots each (`0..=5`, STM/ETF bases 7, 13, 19).
    pub fn tpc(dcore: u8, tpc: u8, trace_id: u8) -> Result<Self> {
        if !(1..=formatter::MAX_ID).contains(&trace_id) {
            return Err("invalid CoreSight trace ID");
        }
        let selector = match dcore {
            0 if tpc < 7 => u16::from(tpc),
            1 if tpc < 6 => 7 + u16::from(tpc),
            2 if tpc < 6 => 13 + u16::from(tpc),
            3 if tpc < 6 => 19 + u16::from(tpc),
            _ => return Err("invalid Gaudi 2 TPC coordinates"),
        };
        Ok(Self {
            engine: Engine::Tpc,
            stm_index: selector,
            etf_index: selector,
            trace_id,
            open_port: 3,
            close_port: 4,
            hardware: true,
            master: 0x80,
        })
    }

    /// First read (`HE 1`) to last read (`HE 2`) on any DCORE MME scratch buffer.
    pub fn mme_sbte(dcore: u8, sbte: u8, trace_id: u8) -> Result<Self> {
        if !(1..=formatter::MAX_ID).contains(&trace_id) || dcore >= 4 || sbte >= 5 {
            return Err("invalid Gaudi 2 MME SBTE coordinates or trace ID");
        }
        let base = [30u16, 46, 62, 78][usize::from(dcore)];
        let selector = base + u16::from(sbte);
        Ok(Self {
            engine: Engine::Mme,
            stm_index: selector,
            etf_index: selector,
            trace_id,
            open_port: 1,
            close_port: 2,
            hardware: true,
            master: 0x80,
        })
    }

    /// Compute eDMA rank `0..=4` hardware event pair (`Descriptor`, `Read`, or `Write`).
    pub fn edma(rank: u8, boundary: Dma, trace_id: u8) -> Result<Self> {
        Self::from_signal(Signal::Edma { rank, boundary }, Input::Hardware, trace_id)
    }

    /// Hardware event enable mask (`STMHEER`) for this source's open/close pair.
    pub const fn he_mask(self) -> u64 {
        if self.hardware {
            (1u64 << self.open_port) | (1u64 << self.close_port)
        } else {
            0
        }
    }

    /// Stimulus port enable mask (`STMSPER`) for this source's open/close pair.
    pub const fn sp_mask(self) -> u64 {
        if self.hardware {
            0
        } else {
            (1u64 << self.open_port) | (1u64 << self.close_port)
        }
    }
}

/// One decoded hardware-event edge on the shared PSOC clock domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HardwareEvent {
    pub trace_id: u8,
    pub engine: Engine,
    pub port: u8,
    pub is_open: bool,
    pub raw_tick: u64,
    pub common_tick: u64,
}

/// Per-source decode statistics from one ETR capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceSummary {
    pub trace_id: u8,
    pub stm_index: u16,
    pub engine: Engine,
    pub wire_bytes: usize,
    pub events: usize,
    pub pairs: usize,
    pub freq_hz: Option<u64>,
}

/// Result of decoding a common-clock CoreSight capture into [`Coverage`].
#[derive(Debug)]
pub struct LiveActivityReport {
    pub measured_hz: u64,
    pub sources: Vec<SourceSummary>,
    pub events: Vec<HardwareEvent>,
    pub intervals: Vec<Interval>,
    pub coverage: Coverage,
}

impl LiveActivityReport {
    /// Total active ticks for one engine group (union across all ranks/units).
    pub fn union_ticks(&self, engine: Engine) -> u64 {
        self.coverage.union_ticks(engine)
    }

    /// Total ticks where **all** listed engine groups were simultaneously active
    /// (inclusive of any additional engines also active on those ticks).
    pub fn overlap_ticks(&self, engines: &[Engine]) -> u64 {
        let mask = engines.iter().fold(0usize, |m, e| m | e.mask());
        if mask == 0 {
            return 0;
        }
        self.coverage
            .ticks
            .iter()
            .enumerate()
            .filter(|(i, _)| i & mask == mask)
            .map(|(_, &t)| t)
            .sum()
    }

    /// Percentage of the active span (`coverage.span_ticks`) where all listed
    /// engine groups were simultaneously active.
    pub fn overlap_percent(&self, engines: &[Engine]) -> f64 {
        if self.coverage.span_ticks == 0 {
            return 0.0;
        }
        100.0 * self.overlap_ticks(engines) as f64 / self.coverage.span_ticks as f64
    }

    /// Total zero-engine idle ticks within the active span (`coverage.ticks[0]`).
    pub fn idle_ticks(&self) -> u64 {
        self.coverage.ticks[0]
    }

    /// Percentage of the active span with zero active engines.
    pub fn idle_percent(&self) -> f64 {
        if self.coverage.span_ticks == 0 {
            return 0.0;
        }
        100.0 * self.idle_ticks() as f64 / self.coverage.span_ticks as f64
    }

    /// Exact zero-engine idle / bubble intervals relative to `coverage.origin`.
    pub fn idle_gaps(&self) -> &[Range<u64>] {
        &self.coverage.gaps
    }
}

/// Verify the PSOC reference clock bracket and return the calibrated frequency in Hz.
pub fn check_reference_bracket(
    before: u64,
    after: u64,
    elapsed: Duration,
    expected_hz: u64,
    tolerance_ppm: u32,
) -> Result<u64> {
    let measured = calibrate(before, after, elapsed)?;
    if expected_hz == 0 || tolerance_ppm >= 1_000_000 {
        return Err("invalid reference rate or tolerance");
    }
    let nominal = elapsed
        .as_nanos()
        .checked_mul(u128::from(expected_hz))
        .ok_or("unrepresentable reference interval")?;
    let observed = u128::from(after.wrapping_sub(before)) * 1_000_000_000;
    let allowed = nominal
        .checked_mul(u128::from(tolerance_ppm))
        .ok_or("unrepresentable clock tolerance")?
        / 1_000_000;
    if observed.abs_diff(nominal) > allowed {
        return Err("PSOC reference clock outside calibration tolerance");
    }
    Ok(measured)
}

/// Lift a raw STM timestamp (which may have been truncated to `bits` width by
/// the trace stream, or be a full 64-bit PSOC tick) into `(before, after)`.
fn lift_common_tick(raw: u64, bits: u8, before: u64, after: u64) -> Result<u64> {
    let span = after.wrapping_sub(before);
    if span == 0 || span >= 1 << 63 {
        return Err("invalid PSOC clock bracket");
    }
    let mask = match bits {
        1..=63 => (1u64 << bits) - 1,
        64 => u64::MAX,
        _ => return Err("invalid timestamp width"),
    };
    if span > mask {
        return Err("clock bracket exceeds timestamp width");
    }
    let offset = raw.wrapping_sub(before & mask) & mask;
    if offset == 0 || offset >= span {
        return Err("STM timestamp outside PSOC clock bracket");
    }
    Ok(before.wrapping_add(offset))
}

struct LiveNibbles<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl LiveNibbles<'_> {
    fn remaining(&self) -> usize {
        self.bytes.len() * 2 - self.at
    }

    fn nibble(&mut self) -> Result<u8> {
        let v = self
            .bytes
            .get(self.at / 2)
            .ok_or("truncated STPv2 packet")?;
        let n = (v >> (4 * (self.at & 1))) & 15;
        self.at += 1;
        Ok(n)
    }

    fn value(&mut self, n: u8) -> Result<u64> {
        let mut value = 0u64;
        for _ in 0..n {
            value = (value << 4) | u64::from(self.nibble()?);
        }
        Ok(value)
    }

    fn timestamp(&mut self, previous: Option<(u64, u8)>) -> Result<(u64, u8)> {
        let n = match self.nibble()? {
            13 => 14,
            14 => 16,
            15 => return Err("invalid STPv2 timestamp length"),
            n => n,
        };
        let value = self.value(n)?;
        if n == 16 {
            return Ok((value, 64));
        }
        let bits = 4 * n;
        match previous {
            Some((prev, prev_bits)) => {
                let merged = (prev & (u64::MAX << bits)) | value;
                Ok((merged, prev_bits.max(bits)))
            }
            None => Ok((value, bits)),
        }
    }
}

/// Decode one source's STPv2 byte stream from an ETR capture.
///
/// Supports standard ARM STM-500 packets emitted by Gaudi 2 under `STMHEMCR=7`
/// (`ASYNC`, `VERSION`, `FREQ`, `M8`, `M16`, `C8`, `C16`, `D4`–`D64[M][TS]`,
/// `FLAG`/`TRIG`, `NULL`) while failing closed on `MERR`/`GERR`, truncated
/// packets, non-monotonic timestamps, or out-of-bracket ticks.
fn decode_source_stream(
    wire: &[u8],
    spec: SourceSpec,
    before: u64,
    after: u64,
    events_out: &mut Vec<HardwareEvent>,
    intervals_out: &mut Vec<Interval>,
) -> Result<(usize, usize, Option<u64>)> {
    if wire.is_empty() {
        return Ok((0, 0, None));
    }
    let mut nib = LiveNibbles { bytes: wire, at: 0 };
    let mut synced = false;
    let mut master: Option<u8> = None;
    let mut channel: u16 = 0;
    let mut previous_ts: Option<(u64, u8)> = None;
    let mut freq_hz: Option<u64> = None;
    let mut last_common: Option<u64> = None;
    let mut open_tick: Option<u64> = None;
    let mut event_count = 0usize;
    let mut pair_count = 0usize;

    while nib.remaining() > 0 {
        let first = nib.nibble()?;
        if first == 0 {
            continue; // NULL
        }
        if first == 15 {
            if nib.remaining() == 0 {
                break; // Trailing single-nibble pad at end of ATB frame.
            }
            let second = nib.nibble()?;
            match second {
                0 => {
                    // 0xF0: 3-nibble extended opcode (VERSION, FREQ, FLAG_TS, TRIG_TS, GERR, ...)
                    let third = nib.nibble()?;
                    match third {
                        0 => {
                            // VERSION: 0xF00 + 1 nibble (3 = natural binary STPv2)
                            let ver = nib.nibble()?;
                            if ver != 3 {
                                return Err("unsupported STPv2 version");
                            }
                            synced = true;
                            master = None;
                            channel = 0;
                            previous_ts = None;
                        }
                        1 => {
                            // 0xF01: M16
                            let m = nib.value(4)?;
                            master = u8::try_from(m).ok();
                            channel = 0;
                        }
                        2 => return Err("STPv2 global error (GERR)"),
                        6 => {
                            // 0xF06: FLAG_TS
                            let ts = nib.timestamp(previous_ts)?;
                            previous_ts = Some(ts);
                        }
                        7 => {
                            // 0xF07: TRIG_TS
                            let ts = nib.timestamp(previous_ts)?;
                            previous_ts = Some(ts);
                        }
                        8 => {
                            // 0xF08: FREQ (32-bit Hz)
                            freq_hz = Some(nib.value(8)?);
                        }
                        9 => {
                            // 0xF09: FREQ_TS (32-bit Hz + TS)
                            freq_hz = Some(nib.value(8)?);
                            let ts = nib.timestamp(previous_ts)?;
                            previous_ts = Some(ts);
                        }
                        0xA => {
                            // 0xF0A: XSYNC (32-bit)
                            let _ = nib.value(8)?;
                        }
                        _ => return Err("unsupported STPv2 0xF0x opcode"),
                    }
                    continue;
                }
                1 => {
                    // 0xF1: M16 (alternate encoding)
                    let m = nib.value(4)?;
                    master = u8::try_from(m).ok();
                    channel = 0;
                    continue;
                }
                2 => return Err("STPv2 global error (GERR)"),
                3 => {
                    // 0xF3: C16
                    channel = nib.value(4)? as u16;
                    continue;
                }
                4..=7 | 0xC => {
                    // 0xF4..=0xF7: D8/16/32/64TS, 0xFC: D4TS (unmarked timestamped data)
                    if !synced {
                        return Err("STPv2 data before alignment");
                    }
                    let width: u8 = if second == 0xC {
                        4
                    } else {
                        8 << (second - 4)
                    };
                    let val = nib.value(width / 4)?;
                    let (raw_ts, ts_bits) = nib.timestamp(previous_ts)?;
                    previous_ts = Some((raw_ts, ts_bits));
                    if master == Some(spec.master) {
                        record_payload(
                            spec,
                            channel,
                            false,
                            width,
                            val,
                            raw_ts,
                            ts_bits,
                            before,
                            after,
                            &mut last_common,
                            &mut open_tick,
                            &mut event_count,
                            &mut pair_count,
                            events_out,
                            intervals_out,
                        )?;
                    }
                    continue;
                }
                8..=11 | 0xD => {
                    // 0xF8..=0xFB: D8/16/32/64M, 0xFD: D4M (unstamped marked data)
                    let width: u8 = if second == 0xD {
                        4
                    } else {
                        8 << (second - 8)
                    };
                    let _ = nib.value(width / 4)?;
                    continue;
                }
                0xE => {
                    // 0xFE: FLAG / TRIG (unstamped)
                    continue;
                }
                15 => {
                    // 0xFF...: ASYNC sequence (21+ 0xF nibbles terminated by 0x0)
                    let mut ones = 2usize;
                    while nib.remaining() > 0 {
                        let next = nib.nibble()?;
                        if next == 15 {
                            ones += 1;
                        } else if next == 0 && ones >= 21 {
                            synced = true;
                            master = None;
                            channel = 0;
                            previous_ts = None;
                            break;
                        } else {
                            return Err("malformed STPv2 ASYNC sequence");
                        }
                    }
                    continue;
                }
                _ => return Err("unsupported STPv2 0xFx opcode"),
            }
        }

        // Single-nibble opcodes 1..=14
        match first {
            1 => {
                // M8
                master = Some(nib.value(2)? as u8);
                channel = 0;
            }
            2 => return Err("STPv2 master error (MERR)"),
            3 => {
                // C8
                channel = (channel & 0xff00) | (nib.value(2)? as u16);
            }
            4..=7 | 12 => {
                // D8/16/32/64 / D4 (unstamped)
                let width: u8 = if first == 12 { 4 } else { 8 << (first - 4) };
                let _ = nib.value(width / 4)?;
            }
            8..=11 | 13 => {
                // D8/16/32/64MTS / D4MTS (marked timestamped data)
                if !synced {
                    return Err("STPv2 data before alignment");
                }
                let width: u8 = if first == 13 { 4 } else { 8 << (first - 8) };
                let val = nib.value(width / 4)?;
                let (raw_ts, ts_bits) = nib.timestamp(previous_ts)?;
                previous_ts = Some((raw_ts, ts_bits));
                if master == Some(spec.master) {
                    record_payload(
                        spec,
                        channel,
                        true,
                        width,
                        val,
                        raw_ts,
                        ts_bits,
                        before,
                        after,
                        &mut last_common,
                        &mut open_tick,
                        &mut event_count,
                        &mut pair_count,
                        events_out,
                        intervals_out,
                    )?;
                }
            }
            14 => {
                // FLAG (unstamped)
            }
            _ => unreachable!(),
        }
    }

    Ok((event_count, pair_count, freq_hz))
}

#[allow(clippy::too_many_arguments)]
fn record_payload(
    spec: SourceSpec,
    channel: u16,
    marked: bool,
    width: u8,
    val: u64,
    raw_ts: u64,
    ts_bits: u8,
    before: u64,
    after: u64,
    last_common: &mut Option<u64>,
    open_tick: &mut Option<u64>,
    event_count: &mut usize,
    pair_count: &mut usize,
    events_out: &mut Vec<HardwareEvent>,
    intervals_out: &mut Vec<Interval>,
) -> Result<()> {
    let ports: Vec<u8> = if !spec.hardware {
        let p = u8::try_from(channel).map_err(|_| "stimulus channel out of range")?;
        vec![p]
    } else if marked {
        if width > 8 {
            return Err("invalid marked hardware event width");
        }
        vec![val as u8]
    } else {
        if channel >= 8 || val == 0 {
            return Err("invalid unmarked hardware event payload");
        }
        let mut asserted = Vec::new();
        let mut bits = val;
        while bits != 0 {
            let bit = bits.trailing_zeros() as u16;
            bits &= bits - 1;
            let ev = channel * 32 + bit;
            if let Ok(p) = u8::try_from(ev) {
                asserted.push(p);
            }
        }
        asserted
    };

    for port in ports {
        if port != spec.open_port && port != spec.close_port {
            continue;
        }
        let common = lift_common_tick(raw_ts, ts_bits, before, after)?;
        if let Some(prev) = *last_common {
            if common.wrapping_sub(before) < prev.wrapping_sub(before) {
                return Err("non-monotonic STM timestamp");
            }
        }
        *last_common = Some(common);
        let is_open = port == spec.open_port;
        events_out.push(HardwareEvent {
            trace_id: spec.trace_id,
            engine: spec.engine,
            port,
            is_open,
            raw_tick: raw_ts,
            common_tick: common,
        });
        *event_count += 1;
        if is_open {
            if open_tick.is_none() {
                *open_tick = Some(common);
            }
        } else if let Some(start) = open_tick.take() {
            if common.wrapping_sub(before) > start.wrapping_sub(before) {
                intervals_out.push(Interval {
                    engine: spec.engine,
                    start,
                    end: common,
                });
                *pair_count += 1;
            }
        }
    }
    Ok(())
}

/// Decode raw 16-byte CoreSight ETR frames from a calibrated common-clock PSOC
/// capture and compute exact per-engine activity unions, simultaneous overlap,
/// and zero-engine idle intervals via [`crate::trace::analyze_bounded`].
pub fn decode_common_clock(
    before: u64,
    after: u64,
    elapsed: Duration,
    expected_hz: u64,
    tolerance_ppm: u32,
    sources: &[SourceSpec],
    frames: &[u8],
) -> Result<LiveActivityReport> {
    if sources.is_empty() {
        return Err("no CoreSight sources configured");
    }
    let measured_hz = check_reference_bracket(before, after, elapsed, expected_hz, tolerance_ppm)?;
    let mut streams: BTreeMap<u8, Vec<u8>> = BTreeMap::new();
    for spec in sources {
        if !(1..=formatter::MAX_ID).contains(&spec.trace_id) {
            return Err("invalid CoreSight trace ID");
        }
        if streams.insert(spec.trace_id, Vec::new()).is_some() {
            return Err("duplicate CoreSight trace ID");
        }
    }

    if frames.is_empty() || !frames.len().is_multiple_of(16) {
        return Err("expected complete 16-byte CoreSight ETR frames");
    }
    formatter::split(frames, |id, byte| {
        let buf = streams.get_mut(&id).ok_or("foreign CoreSight trace ID")?;
        if let Some(b) = byte {
            buf.push(b);
        }
        Ok(())
    })?;

    let mut events = Vec::new();
    let mut intervals = Vec::new();
    let mut summaries = Vec::with_capacity(sources.len());
    for &spec in sources {
        let wire = &streams[&spec.trace_id];
        let (ev_count, pair_count, freq_hz) =
            decode_source_stream(wire, spec, before, after, &mut events, &mut intervals)?;
        summaries.push(SourceSummary {
            trace_id: spec.trace_id,
            stm_index: spec.stm_index,
            engine: spec.engine,
            wire_bytes: wire.len(),
            events: ev_count,
            pairs: pair_count,
            freq_hz,
        });
    }
    let coverage = analyze_bounded(before, after, intervals.iter().copied())?;
    Ok(LiveActivityReport {
        measured_hz,
        sources: summaries,
        events,
        intervals,
        coverage,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trace::duration;

    fn push_nibbles(out: &mut Vec<u8>, nibbles: &[u8]) {
        let mut pending: Option<u8> = None;
        for &n in nibbles {
            if let Some(lo) = pending.take() {
                out.push(lo | (n << 4));
            } else {
                pending = Some(n & 0xf);
            }
        }
        if let Some(lo) = pending {
            out.push(lo);
        }
    }

    fn append_val(out: &mut Vec<u8>, val: u64, count: u8) {
        for i in (0..count).rev() {
            out.push(((val >> (4 * i)) & 0xf) as u8);
        }
    }

    fn encode_stpv2_he_stream(hz: u64, events: &[(u8, u64)]) -> Vec<u8> {
        let mut nibs = Vec::new();
        // ASYNC (21 0xF + 0x0) + VERSION 3 (0xF003) + FREQ (0xF08 + 8 nibbles)
        nibs.extend(std::iter::repeat_n(0xf, 21));
        nibs.push(0x0);
        append_val(&mut nibs, 0xf003, 4);
        append_val(&mut nibs, 0xf08, 3);
        append_val(&mut nibs, hz, 8);
        // M8 0x80
        nibs.push(0x1);
        append_val(&mut nibs, 0x80, 2);
        // Emit D8MTS (opcode 8, 2 payload nibbles, 64-bit TS = len nibble 14 + 16 nibbles)
        for &(port, tick) in events {
            nibs.push(0x8);
            append_val(&mut nibs, u64::from(port), 2);
            nibs.push(14);
            append_val(&mut nibs, tick, 16);
        }
        let mut bytes = Vec::new();
        push_nibbles(&mut bytes, &nibs);
        bytes
    }

    /// Encode multiple `(trace_id, stream_bytes)` pairs into valid 16-byte
    /// Arm IHI 0029D §D4.2 CoreSight memory formatter frames.
    fn frame_streams(streams: &[(u8, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut frame = [0u8; 16];
        let mut aux = 0u8;
        let mut pos = 0usize;

        let flush = |out: &mut Vec<u8>, frame: &mut [u8; 16], aux: &mut u8, pos: &mut usize| {
            frame[15] = *aux;
            out.extend_from_slice(frame);
            *frame = [0u8; 16];
            *aux = 0;
            *pos = 0;
        };

        for &(id, data) in streams {
            if pos % 2 == 1 {
                // Emit one NULL STPv2 byte (0x00) in the odd slot to align to an even slot.
                frame[pos] = 0x00;
                pos += 1;
                if pos == 15 {
                    flush(&mut out, &mut frame, &mut aux, &mut pos);
                }
            }
            // Emit ID change on even slot.
            frame[pos] = (id << 1) | 1;
            pos += 1;
            if pos == 15 {
                flush(&mut out, &mut frame, &mut aux, &mut pos);
            }
            for &b in data {
                if pos.is_multiple_of(2) {
                    frame[pos] = b & !1;
                    if b & 1 != 0 {
                        aux |= 1 << (pos / 2);
                    }
                } else {
                    frame[pos] = b;
                }
                pos += 1;
                if pos == 15 {
                    flush(&mut out, &mut frame, &mut aux, &mut pos);
                }
            }
        }
        if pos > 0 {
            if pos % 2 == 1 {
                frame[pos] = 0x00;
                pos += 1;
            }
            while pos < 15 {
                frame[pos] = 1; // ID 0 (null)
                pos += 1;
                if pos < 15 {
                    frame[pos] = 0;
                    pos += 1;
                }
            }
            flush(&mut out, &mut frame, &mut aux, &mut pos);
        }
        out
    }

    #[test]
    fn common_clock_wraparound_overlap_and_idle_analysis() {
        let hz = 50_000_000u64;
        let before = u64::MAX - 100;
        let after = before.wrapping_add(1_000); // 20 µs at 50 MHz
        let elapsed = Duration::from_micros(20);

        let mme = SourceSpec::mme_sbte(0, 0, 1).unwrap();
        let tpc = SourceSpec::tpc(0, 0, 2).unwrap();
        let edma = SourceSpec::edma(0, Dma::Descriptor, 3).unwrap();

        // Activity across u64::MAX wraparound:
        // MME:  [before+50, before+250)  (200 ticks = 4 µs)
        // TPC:  [before+100, before+300) (200 ticks = 4 µs)
        // eDMA: [before+150, before+250) (100 ticks = 2 µs)
        // Idle gap: [before+300, before+400) (100 ticks = 2 µs)
        // MME2: [before+400, before+500) (100 ticks = 2 µs)
        let s_mme = encode_stpv2_he_stream(
            hz,
            &[
                (1, before.wrapping_add(50)),
                (2, before.wrapping_add(250)),
                (1, before.wrapping_add(400)),
                (2, before.wrapping_add(500)),
            ],
        );
        let s_tpc = encode_stpv2_he_stream(
            hz,
            &[(3, before.wrapping_add(100)), (4, before.wrapping_add(300))],
        );
        let s_edma = encode_stpv2_he_stream(
            hz,
            &[(17, before.wrapping_add(150)), (18, before.wrapping_add(250))],
        );

        let frames = frame_streams(&[(1, &s_mme), (2, &s_tpc), (3, &s_edma)]);
        let report = decode_common_clock(
            before,
            after,
            elapsed,
            hz,
            500,
            &[mme, tpc, edma],
            &frames,
        )
        .unwrap();

        assert_eq!(report.measured_hz, hz);
        assert_eq!(report.coverage.origin, before.wrapping_add(50));
        assert_eq!(report.coverage.span_ticks, 450);
        assert_eq!(report.union_ticks(Engine::Mme), 300);
        assert_eq!(report.union_ticks(Engine::Tpc), 200);
        assert_eq!(report.union_ticks(Engine::Edma), 100);
        assert_eq!(report.overlap_ticks(&[Engine::Mme, Engine::Tpc]), 150);
        assert_eq!(
            report.overlap_ticks(&[Engine::Mme, Engine::Tpc, Engine::Edma]),
            100
        );
        assert_eq!(report.idle_ticks(), 100);
        assert_eq!(report.idle_gaps(), std::slice::from_ref(&(250..350)));
        assert_eq!(
            duration(report.idle_ticks(), report.measured_hz),
            Some(Duration::from_micros(2))
        );
    }

    #[test]
    fn rejects_non_monotonic_timestamps_and_calibration_drift() {
        let hz = 50_000_000u64;
        let before = 10_000u64;
        let after = 11_000u64;
        let tpc = SourceSpec::tpc(0, 0, 2).unwrap();

        // Reversed timestamps on TPC
        let bad_order = encode_stpv2_he_stream(hz, &[(3, before + 300), (4, before + 200)]);
        let frames = frame_streams(&[(2, &bad_order)]);
        assert!(
            decode_common_clock(before, after, Duration::from_micros(20), hz, 500, &[tpc], &frames)
                .is_err()
        );

        // Calibration drift outside tolerance
        let good = encode_stpv2_he_stream(hz, &[(3, before + 100), (4, before + 200)]);
        let frames = frame_streams(&[(2, &good)]);
        assert!(
            decode_common_clock(before, after, Duration::from_micros(25), hz, 1_000, &[tpc], &frames)
                .is_err()
        );
        assert!(
            decode_common_clock(before, after, Duration::from_micros(20), hz, 1_000, &[tpc], &frames)
                .is_ok()
        );
    }

    #[test]
    fn source_spec_selectors_match_gaudi2_header() {
        assert_eq!(SourceSpec::tpc(0, 0, 1).unwrap().stm_index, 0);
        assert_eq!(SourceSpec::tpc(1, 0, 2).unwrap().stm_index, 7);
        assert_eq!(SourceSpec::tpc(2, 0, 3).unwrap().stm_index, 13);
        assert_eq!(SourceSpec::tpc(3, 0, 4).unwrap().stm_index, 19);
        assert_eq!(SourceSpec::mme_sbte(0, 0, 5).unwrap().stm_index, 30);
        assert_eq!(SourceSpec::mme_sbte(1, 0, 6).unwrap().stm_index, 46);
        assert_eq!(SourceSpec::mme_sbte(2, 0, 7).unwrap().stm_index, 62);
        assert_eq!(SourceSpec::mme_sbte(3, 0, 8).unwrap().stm_index, 78);
        assert_eq!(
            SourceSpec::edma(0, Dma::Descriptor, 9).unwrap().stm_index,
            37
        );
        assert_eq!(
            SourceSpec::edma(4, Dma::Descriptor, 10).unwrap().stm_index,
            69
        );
        assert_eq!(SourceSpec::tpc(0, 0, 1).unwrap().he_mask(), (1 << 3) | (1 << 4));
        assert_eq!(SourceSpec::mme_sbte(0, 0, 5).unwrap().he_mask(), (1 << 1) | (1 << 2));
        assert_eq!(
            SourceSpec::edma(0, Dma::Descriptor, 9).unwrap().he_mask(),
            (1 << 17) | (1 << 18)
        );
    }
}
