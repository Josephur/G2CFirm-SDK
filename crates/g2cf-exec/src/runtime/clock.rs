// SPDX-License-Identifier: MIT OR Apache-2.0
//! Lift the low word written by each QMAN into a single, independently
//! sampled PSOC interval. See DIRECT_SCAL_QUEUE_REPLAY.md for the width probe.
use super::{Result, Session};
use crate::scal::TimeSync;
use std::time::Duration;

pub(super) fn read_clock(session: &Session) -> Result<TimeSync> {
    Ok(session.dev.api.time_sync(session.dev.fd)?)
}

#[derive(Clone, Copy)]
pub(super) struct Bracket {
    before: u64,
    span: u32,
}

impl Bracket {
    pub(super) fn new(before: &TimeSync, after: &TimeSync) -> Result<Self> {
        let elapsed_ns = after
            .host_time
            .checked_sub(before.host_time)
            .filter(|&v| v != 0)
            .ok_or("invalid driver host clock")?;
        let wall = Duration::from_nanos(elapsed_ns);
        let ticks = after.device_time.wrapping_sub(before.device_time);
        // A low word can occur at most once strictly inside this bracket.
        // Reject a full cycle even if the host duration agrees. The driver
        // reads high and low separately, so also check for a torn sample.
        let span = u32::try_from(ticks).map_err(|_| "ambiguous QMAN clock bracket")?;
        if span == 0
            || crate::trace::duration(ticks, 50_000_000)
                .unwrap()
                .abs_diff(wall)
                > Duration::from_micros(250) + wall / 100
        {
            return Err("inconsistent PSOC and host clock bracket".into());
        }
        Ok(Self {
            before: before.device_time,
            span,
        })
    }

    pub(super) fn lift(self, raw: u32) -> Result<u64> {
        // The initial image reserves zero for unwritten slots. A genuine
        // tick on that exact boundary is indistinguishable and fails closed.
        let offset = raw.wrapping_sub(self.before as u32);
        if raw == 0 || offset == 0 || offset >= self.span {
            return Err(format!(
                "missing or out-of-bracket QMAN word {raw}, device ticks {}..{}",
                self.before,
                self.before.wrapping_add(self.span as u64)
            )
            .into());
        }
        Ok(self.before.wrapping_add(offset as u64))
    }

    #[cfg(test)]
    pub(super) fn wrap_fixture() -> Self {
        Self {
            before: u64::MAX - 1000,
            span: 2000,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample(device_time: u64, host_time: u64) -> TimeSync {
        TimeSync {
            device_time,
            host_time,
            ..Default::default()
        }
    }

    #[test]
    fn observed_low_words_have_one_strictly_interior_epoch() {
        for (a, b, s, e) in [
            (
                16_116_233_146u64,
                16_116_262_662u64,
                3_231_341_858u32,
                3_231_345_538u32,
            ),
            (4_811_672_169, 4_811_701_625, 516_715_716, 516_719_384),
            (338_649_795, 338_678_545, 338_660_385, 338_664_049),
        ] {
            let clock = Bracket::new(&sample(a, 1), &sample(b, 1 + (b - a) * 20)).unwrap();
            let start = clock.lift(s).unwrap();
            let end = clock.lift(e).unwrap();
            assert!(a < start && start < end && end < b);
            assert_eq!(end - start, (e - s) as u64);
            for raw in [0, a as u32 - 1, a as u32, b as u32, b as u32 + 1] {
                assert!(clock.lift(raw).is_err());
            }
        }
    }

    #[test]
    fn low_word_wrap_full_width_wrap_and_ambiguous_brackets() {
        for origin in [1u64 << 32, 7 << 32, 0] {
            let a = sample(origin.wrapping_sub(9), 1);
            let b = sample(origin + 16, 501);
            let clock = Bracket::new(&a, &b).unwrap();
            assert_eq!(clock.lift(u32::MAX).unwrap(), origin.wrapping_sub(1));
            assert_eq!(clock.lift(1).unwrap(), origin + 1);
            assert!(clock.lift(0).is_err());
        }
        for ticks in [1u64 << 32, (1 << 32) + 1, 1 << 35] {
            assert!(Bracket::new(&sample(1, 0), &sample(1 + ticks, ticks * 20)).is_err());
        }
        assert!(Bracket::new(&sample(0, 0), &sample(1, 1 << 36)).is_err());
    }
}
