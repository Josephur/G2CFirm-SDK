// SPDX-License-Identifier: MIT OR Apache-2.0
//! Coverage of half-open intervals on one wrapping 64-bit hardware clock.
//! Coverage describes the input boundaries. In particular, QMAN envelopes
//! include waiting and descriptor processing even on inactive workers.
use std::{ops::Range, time::Duration};

pub mod activity;
mod bounded;
pub use bounded::{analyze_bounded, calibrate};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Engine {
    Mme,
    Tpc,
    Edma,
    Pdma,
}

impl Engine {
    pub const fn mask(self) -> usize {
        1 << self as usize
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Interval {
    pub engine: Engine,
    pub start: u64,
    pub end: u64,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Coverage {
    /// Earliest raw tick. Differences within the capture use wrapping subtraction.
    pub origin: u64,
    pub span_ticks: u64,
    /// Duration under each exact mask. Bit order is MME, TPC, eDMA, PDMA.
    pub ticks: [u64; 16],
    /// Maximal ranges relative to origin with no input interval covering them.
    pub gaps: Vec<Range<u64>>,
}

impl Coverage {
    pub fn union_ticks(&self, engine: Engine) -> u64 {
        self.ticks
            .iter()
            .enumerate()
            .filter(|(i, _)| i & engine.mask() != 0)
            .map(|(_, t)| t)
            .sum()
    }
}

/// Convert a measured tick count with an explicitly supplied clock frequency.
pub fn duration(ticks: u64, hz: u64) -> Option<Duration> {
    if hz == 0 {
        return None;
    }
    let ns = u128::from(ticks % hz) * 1_000_000_000 / u128::from(hz);
    Some(Duration::new(ticks / hz, ns as u32))
}

/// Sweep simultaneous endpoints together, counting nested workers of each
/// engine only once. Input order is immaterial. The full capture must fit
/// strictly inside a half-cycle and every duration must be positive.
pub fn analyze(intervals: &[Interval]) -> Result<Coverage, &'static str> {
    let anchor = intervals.first().ok_or("empty capture")?.start;
    let mut events = Vec::with_capacity(2 * intervals.len());
    for t in intervals {
        let start = t.start.wrapping_sub(anchor) as i64;
        let end = t.end.wrapping_sub(anchor) as i64;
        if start >= end {
            return Err("invalid timestamp order");
        }
        events.push((start, t.engine as usize, true));
        events.push((end, t.engine as usize, false));
    }
    events.sort_unstable();
    let first = events[0].0;
    let span_ticks = events
        .last()
        .unwrap()
        .0
        .checked_sub(first)
        .ok_or("ambiguous capture length")? as u64;
    let mut out = Coverage {
        origin: anchor.wrapping_add_signed(first),
        span_ticks,
        ticks: [0; 16],
        gaps: vec![],
    };
    let mut counts = [0usize; 4];
    let mut mask = 0;
    let mut prev = 0;
    for (time, idx, enter) in events {
        let now = (time - first) as u64;
        if now > prev {
            out.ticks[mask] += now - prev;
            if mask == 0 {
                out.gaps.push(prev..now);
            }
            prev = now;
        }
        if enter {
            counts[idx] += 1;
            mask |= 1 << idx;
        } else {
            counts[idx] -= 1;
            if counts[idx] == 0 {
                mask &= !(1 << idx);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wrap_ties_gaps_and_nested_workers() {
        use Engine::*;
        let t = |engine, start: u64, end: u64| Interval {
            engine,
            start: start.wrapping_sub(4),
            end: end.wrapping_sub(4),
        };
        let c = analyze(&[
            t(Tpc, 2, 7),
            t(Mme, 0, 6),
            t(Mme, 1, 3),
            t(Edma, 4, 6),
            t(Tpc, 7, 8),
            t(Pdma, 11, 12),
        ])
        .unwrap();
        assert_eq!(c.origin, 0u64.wrapping_sub(4));
        assert_eq!(c.span_ticks, 12);
        assert_eq!(c.gaps, vec![8..11]);
        assert_eq!(c.union_ticks(Mme), 6);
        assert_eq!(c.union_ticks(Tpc), 6);
        assert_eq!(c.ticks, [3, 2, 2, 2, 0, 0, 0, 2, 1, 0, 0, 0, 0, 0, 0, 0]);
        assert!(analyze(&[]).is_err());
        assert!(analyze(&[t(Mme, 3, 3)]).is_err());
        assert!(analyze(&[t(Mme, 3, 2)]).is_err());
        assert!(analyze(&[t(Mme, 0, 1 << 63)]).is_err());
        assert!(analyze(&[t(Mme, 1, 5), t(Mme, 0, 1), t(Tpc, 1 << 62, 1 << 63)]).is_err());
        assert_eq!(duration(50_000_001, 50_000_000), Some(Duration::new(1, 20)));
        assert_eq!(duration(1, 0), None);
    }
}
