// SPDX-License-Identifier: MIT OR Apache-2.0
//! Validate an independently bracketed capture and reduce overlapping
//! intervals before constructing the event list.
use super::{Coverage, Interval, analyze};
use std::time::Duration;

fn forward(start: u64, end: u64) -> Result<u64, &'static str> {
    let ticks = end.wrapping_sub(start);
    if ticks == 0 || ticks >= 1 << 63 {
        return Err("empty, reversed or ambiguous clock bracket");
    }
    Ok(ticks)
}

/// Estimate ticks per second (rounded to the nearest Hz) between two
/// observations of a wrapping device clock. Use a long enough host interval
/// to make sampling skew negligible and check the expected rate separately.
pub fn calibrate(start: u64, end: u64, elapsed: Duration) -> Result<u64, &'static str> {
    let ns = elapsed.as_nanos();
    if ns == 0 {
        return Err("zero calibration time");
    }
    let ticks = u128::from(forward(start, end)?);
    let hz = (ticks * 1_000_000_000 + ns / 2) / ns;
    u64::try_from(hz)
        .ok()
        .filter(|&v| v != 0)
        .ok_or("unrepresentable clock rate")
}

impl Interval {
    pub(crate) fn inside_bracket(&self, before: u64, span: u64) -> bool {
        let start = self.start.wrapping_sub(before);
        let end = self.end.wrapping_sub(before);
        start != 0 && start < end && end < span
    }
}

/// Require every endpoint to fall strictly between two independent samples
/// on the same device clock. The bracket must be shorter than half a cycle.
/// Returns the same coverage as [`analyze`] on the input, from first marker
/// to last marker. Time outside the markers never becomes a gap.
///
/// This path is useful for groups of concurrent workers. It coalesces
/// adjacent input records only when they are from the same group and their
/// intervals touch or intersect. Input order and overlap are unrestricted.
pub fn analyze_bounded(
    before: u64,
    after: u64,
    intervals: impl IntoIterator<Item = Interval>,
) -> Result<Coverage, &'static str> {
    let span = forward(before, after)?;
    let mut runs: Vec<Interval> = Vec::new();
    for t in intervals {
        if !t.inside_bracket(before, span) {
            return Err("missing, stale or out-of-order timestamp in clock bracket");
        }
        if let Some(prev) = runs.last_mut() {
            let start = t.start.wrapping_sub(before);
            let end = t.end.wrapping_sub(before);
            let a = prev.start.wrapping_sub(before);
            let b = prev.end.wrapping_sub(before);
            if prev.engine == t.engine && start <= b && a <= end {
                prev.start = before.wrapping_add(start.min(a));
                prev.end = before.wrapping_add(end.max(b));
                continue;
            }
        }
        runs.push(t);
    }
    analyze(&runs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trace::{Engine::*, duration};

    #[test]
    fn clock_rate_wrap_scaling_and_ambiguity() {
        let start = u64::MAX - 2_000_000;
        let end = start.wrapping_add(2_500_000);
        let hz = calibrate(start, end, Duration::from_millis(50)).unwrap();
        assert_eq!(hz, 50_000_000);
        assert_eq!(duration(11, hz), Some(Duration::from_nanos(220)));
        assert_eq!(calibrate(1, 3, Duration::from_secs(3)), Ok(1));
        assert!(calibrate(1, 2, Duration::ZERO).is_err());
        assert!(calibrate(1, 1, Duration::from_secs(1)).is_err());
        assert!(calibrate(2, 1, Duration::from_secs(1)).is_err());
        assert!(calibrate(0, 1 << 63, Duration::from_secs(1)).is_err());
        assert!(calibrate(0, 1 << 62, Duration::from_nanos(1)).is_err());
        assert!(calibrate(1, 2, Duration::MAX).is_err());
    }

    #[test]
    fn every_endpoint_must_be_inside_even_when_nested() {
        let t = |start, end| Interval {
            engine: Tpc,
            start,
            end,
        };
        let good = t(101, 199);
        for bad in [
            t(99, 150),
            t(100, 101),
            t(199, 200),
            t(151, 201),
            t(140, 140),
            t(150, 149),
            t(8, 12),
            t(1 << 63, 190),
        ] {
            assert!(analyze_bounded(100, 200, [good, bad]).is_err());
        }
        assert!(analyze_bounded(100, 200, []).is_err());
        assert!(analyze_bounded(100, 100, [good]).is_err());
        assert!(analyze_bounded(200, 100, [good]).is_err());
        assert!(analyze_bounded(0, 1 << 63, [good]).is_err());
    }

    #[test]
    fn each_exact_mask_with_simultaneous_boundaries_and_a_gap() {
        let origin = u64::MAX - 5;
        let mut events = vec![];
        for mask in 1..16 {
            let start = origin.wrapping_add(mask as u64 + u64::from(mask >= 8));
            for engine in [Mme, Tpc, Edma, Pdma] {
                if engine.mask() & mask != 0 {
                    events.push(Interval {
                        engine,
                        start,
                        end: start.wrapping_add(1),
                    });
                }
            }
        }
        events.reverse();
        let got = analyze_bounded(origin, origin.wrapping_add(18), events).unwrap();
        assert_eq!(got.ticks, [1; 16]);
        assert_eq!(got.gaps, vec![7..8]);
        assert_eq!(got.span_ticks, 16);
    }

    #[test]
    fn coalescing_matches_reference_and_independent_tick_oracle() {
        // Exercise all four groups in arbitrary order, with nested workers,
        // endpoints at zero, equal boundaries, reverse arrivals and holes.
        let mut seed = 913u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed as usize
        };
        for origin in [0, u64::MAX - 127, u64::MAX - 8] {
            for len in [1, 2, 8, 32, 64, 256, 1024] {
                let mut events = Vec::new();
                let mut masks = [0usize; 512];
                for i in 0..len {
                    let engine = [Mme, Tpc, Edma, Pdma][(i / 6) % 4];
                    let a = 1 + (next() >> 8) % 470;
                    let b = a + 1 + (next() >> 8) % 35;
                    events.push(Interval {
                        engine,
                        start: origin.wrapping_add(a as u64),
                        end: origin.wrapping_add(b as u64),
                    });
                    for mask in &mut masks[a..b] {
                        *mask |= engine.mask();
                    }
                }
                let expected = analyze(&events).unwrap();
                let got = analyze_bounded(origin, origin.wrapping_add(512), events).unwrap();
                let left = masks.iter().position(|&m| m != 0).unwrap();
                let right = masks.iter().rposition(|&m| m != 0).unwrap();
                let mut bins = [0; 16];
                for &m in &masks[left..=right] {
                    bins[m] += 1;
                }
                assert_eq!(got.origin, origin.wrapping_add(left as u64));
                assert_eq!(got.span_ticks, (right + 1 - left) as u64);
                assert_eq!(got.ticks, bins);
                assert_eq!(got.ticks, expected.ticks);
                assert_eq!(got.gaps, expected.gaps);
            }
        }
    }
}
