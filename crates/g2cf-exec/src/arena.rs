// SPDX-License-Identifier: MIT OR Apache-2.0
//! Deterministic device memory plans. No device access occurs here.
//!
//! Tier B Gaudi 2 gaudi2.h defines SRAM_BASE_ADDR and SRAM_SIZE.
//! scal_init_gaudi2.cpp reserves the top 2 KiB for the barrier kernel when
//! tpc_barrier_in_sram is enabled. Only the amount SCAL reports is usable.

use g2cf_proto::mem_map::{SRAM_BASE_ADDR, SRAM_SIZE};
use g2cf_proto::mme_indirect::is_valid_user_hbm_va;
use std::fmt;

pub const SRAM_BYTES: u64 = SRAM_SIZE;
pub const SCAL_BARRIER_BYTES: u64 = 2048;
pub const CACHE_LINE: u64 = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Aperture,
    Alignment,
    Capacity,
    Empty,
    Sealed,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Aperture => "unrecognized SRAM size or invalid HBM allocation",
            Self::Alignment => "alignment must be a power of two of at least 128 bytes",
            Self::Capacity => "allocation exceeds the available span",
            Self::Empty => "empty device buffer",
            Self::Sealed => "persistent reservations must precede scratch allocation",
        })
    }
}

impl std::error::Error for Error {}

/// Half-open range within one backing allocation. Describes a plan only.
/// The device owner must check this against its live allocations before use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    start: u64,
    bytes: u64,
}

impl Span {
    pub fn address(self) -> u64 {
        self.start
    }
    pub fn bytes(self) -> u64 {
        self.bytes
    }

    // TODO(rusty-bends-overhaul): Every subspan stays within the parent without integer wrap.
    pub fn subspan(self, offset: u64, bytes: u64) -> Result<Self, Error> {
        if bytes == 0 {
            return Err(Error::Empty);
        }
        if offset > self.bytes || bytes > self.bytes - offset {
            return Err(Error::Capacity);
        }
        Ok(Self {
            start: self.start + offset,
            bytes,
        })
    }

    /// Half-open overlap. Arena construction already checked both ends.
    pub fn overlaps(self, other: Self) -> bool {
        self.start < other.start + other.bytes && other.start < self.start + self.bytes
    }

    /// Check that supplied live allocations describe disjoint VA ranges.
    pub(crate) fn disjoint(spans: &[Self]) -> bool {
        spans
            .iter()
            .enumerate()
            .all(|(i, &span)| spans[..i].iter().all(|&other| !span.overlaps(other)))
    }

    pub fn contains(self, other: Self) -> bool {
        other.start >= self.start && other.start + other.bytes <= self.start + self.bytes
    }
}

/// Grow persistent storage from the bottom and scratch from the top.
/// Reclaim scratch only after all streams using the old phase have drained.
/// Use separate plans for independent device contexts and HBM allocations.
#[derive(Debug)]
pub struct Arena {
    backing: Span,
    low: u64,
    high: u64,
    sealed: bool,
}

impl Arena {
    pub fn sram(usable: u64) -> Result<Self, Error> {
        if usable != SRAM_BYTES && usable != SRAM_BYTES - SCAL_BARRIER_BYTES {
            return Err(Error::Aperture);
        }
        Ok(Self::new(SRAM_BASE_ADDR, usable))
    }

    pub fn hbm(start: u64, bytes: u64) -> Result<Self, Error> {
        if bytes == 0
            || !is_valid_user_hbm_va(start)
            || !start
                .checked_add(bytes - 1)
                .is_some_and(is_valid_user_hbm_va)
        {
            return Err(Error::Aperture);
        }
        Ok(Self::new(start, bytes))
    }

    fn new(start: u64, bytes: u64) -> Self {
        Self {
            backing: Span { start, bytes },
            low: start,
            high: start + bytes,
            sealed: false,
        }
    }

    pub fn backing(&self) -> Span {
        self.backing
    }
    pub fn remaining(&self) -> u64 {
        self.high - self.low
    }

    // TODO(rusty-bends-overhaul): Both frontiers remain ordered, including alignment padding.
    fn reserve(&mut self, bytes: u64, alignment: u64, scratch: bool) -> Result<Span, Error> {
        if !scratch && self.sealed {
            return Err(Error::Sealed);
        }
        if alignment < CACHE_LINE || !alignment.is_power_of_two() {
            return Err(Error::Alignment);
        }
        if bytes == 0 {
            return Err(Error::Empty);
        }
        if bytes > self.remaining() {
            return Err(Error::Capacity);
        }
        let mask = alignment - 1;
        let start = if scratch {
            (self.high - bytes) & !mask
        } else {
            self.low.checked_add(mask).ok_or(Error::Capacity)? & !mask
        };
        if start < self.low || start > self.high - bytes {
            return Err(Error::Capacity);
        }
        if scratch {
            self.high = start;
            self.sealed = true;
        } else {
            self.low = start + bytes;
        }
        Ok(Span { start, bytes })
    }

    pub fn persistent(&mut self, bytes: u64, alignment: u64) -> Result<Span, Error> {
        self.reserve(bytes, alignment, false)
    }

    pub fn scratch(&mut self, bytes: u64, alignment: u64) -> Result<Span, Error> {
        self.reserve(bytes, alignment, true)
    }

    /// Atomically reserve two non-overlapping scratch buffers for alternating transfers.
    pub fn pair(&mut self, bytes: u64, alignment: u64) -> Result<[Span; 2], Error> {
        let saved = (self.high, self.sealed);
        let first = self.scratch(bytes, alignment)?;
        match self.scratch(bytes, alignment) {
            Ok(second) => Ok([first, second]),
            Err(e) => {
                (self.high, self.sealed) = saved;
                Err(e)
            }
        }
    }

    /// Forget scratch spans from the previous plan. The caller is responsible
    /// for synchronizing any uses of those spans before reusing their addresses.
    pub fn reset_scratch(&mut self) {
        self.high = self.backing.start + self.backing.bytes;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_arena_and_stock_reservation() {
        for usable in [SRAM_BYTES, SRAM_BYTES - SCAL_BARRIER_BYTES] {
            let mut a = Arena::sram(usable).unwrap();
            let hot = a.persistent(32 << 20, 4096).unwrap();
            let cold = a.scratch(usable - hot.bytes(), CACHE_LINE).unwrap();
            assert_eq!(hot.address(), SRAM_BASE_ADDR);
            assert_eq!(cold.address(), hot.address() + hot.bytes());
            assert_eq!(cold.address() + cold.bytes(), SRAM_BASE_ADDR + usable);
            assert_eq!(a.remaining(), 0);
            assert_eq!(a.scratch(1, CACHE_LINE), Err(Error::Capacity));
            assert_eq!(a.persistent(1, CACHE_LINE), Err(Error::Sealed));
            a.reset_scratch();
            assert_eq!(a.scratch(cold.bytes(), CACHE_LINE), Ok(cold));
        }
        for wrong in [0, 1, SRAM_BYTES - 1, SRAM_BYTES + 1, u64::MAX] {
            assert!(Arena::sram(wrong).is_err());
        }
    }

    #[test]
    fn pair_failure_rolls_back_including_alignment() {
        let mut a = Arena::sram(SRAM_BYTES).unwrap();
        assert_eq!(a.pair((24 << 20) + 1, 4096), Err(Error::Capacity));
        let p = a.persistent(1, CACHE_LINE).unwrap();
        let [x, y] = a.pair(1025, 4096).unwrap();
        assert_eq!(x.address() - y.address(), 4096);
        assert!(y.address() > p.address());
        assert_eq!(a.remaining(), SRAM_BYTES - 8193);
        assert_eq!(x.subspan(1025, 1), Err(Error::Capacity));
        assert_eq!(x.subspan(0, 0), Err(Error::Empty));
        assert_eq!(x.subspan(u64::MAX, u64::MAX), Err(Error::Capacity));
        assert!(x.contains(x.subspan(1, 1024).unwrap()));
        assert!(!x.contains(y));
    }

    #[test]
    fn hbm_cannot_cross_aperture() {
        let base = 0x1001_6000_0000_0000;
        let end = base + (1 << 40);
        assert!(Arena::hbm(base, 0).is_err());
        assert!(Arena::hbm(base - 1, 128).is_err());
        assert!(Arena::hbm(end - 128, 129).is_err());
        assert!(Arena::hbm(base, u64::MAX).is_err());
        let mut a = Arena::hbm(end - 255, 255).unwrap();
        for align in [0, 1, 64, 129] {
            assert_eq!(a.persistent(1, align), Err(Error::Alignment));
        }
        assert_eq!(a.persistent(1, 1 << 63), Err(Error::Capacity));
        assert_eq!(a.persistent(128, 128).unwrap().address(), end - 128);
        assert_eq!(a.remaining(), 0);
    }
}
