// SPDX-License-Identifier: MIT OR Apache-2.0
//! Authoritative host-side SRAM footprint computed from validated DAG accesses.
//!
//! Gaudi 2 SRAM is a flat 48 MiB scratchpad with no hardware occupancy counter
//! (`SRAM_BASE_ADDR`, `SRAM_SIZE`, Tier B `gaudi2.h`). Because every MME, TPC,
//! eDMA, Compact MME, and exchange operand access is already bounds-checked
//! during DAG validation, the merged union of all accessed SRAM byte intervals
//! `[start, end)` gives the exact planned SRAM footprint without double-counting
//! reused or aliased spans and without inflating for unaccessed pool padding.

use super::{PacketError, Result};
use crate::arena::{SCAL_BARRIER_BYTES, SRAM_BYTES, Span};
use g2cf_proto::mem_map::SRAM_BASE_ADDR;

/// Authoritative SRAM byte footprint of a validated [`Dag`](super::Dag) or
/// session peak across live prepared programs.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SramFootprint {
    capacity_bytes: u64,
    used_bytes: u64,
    high_water_bytes: u64,
}

impl SramFootprint {
    /// Empty footprint against a validated backing SRAM capacity.
    pub(crate) const fn empty(capacity_bytes: u64) -> Self {
        Self {
            capacity_bytes,
            used_bytes: 0,
            high_water_bytes: 0,
        }
    }

    /// Backing SRAM capacity (`SRAM_BYTES` under `full-sram.json`, or
    /// `SRAM_BYTES - SCAL_BARRIER_BYTES` under `stock-sram.json`).
    pub const fn capacity_bytes(self) -> u64 {
        self.capacity_bytes
    }

    /// Exact merged union of non-overlapping SRAM byte intervals `[start, end)`
    /// accessed by the program.
    ///
    /// Overlapping, aliased, and reused double-buffered SRAM spans are counted
    /// once, never double-counted, and never inflated by unaccessed pool padding.
    pub const fn used_bytes(self) -> u64 {
        self.used_bytes
    }

    /// Highest SRAM byte offset touched (`max_end - SRAM_BASE_ADDR`), or `0`
    /// when no SRAM is accessed.
    pub const fn high_water_bytes(self) -> u64 {
        self.high_water_bytes
    }

    /// Unused SRAM bytes relative to backing capacity
    /// (`capacity_bytes.saturating_sub(used_bytes)`).
    pub const fn free_bytes(self) -> u64 {
        self.capacity_bytes.saturating_sub(self.used_bytes)
    }

    /// True when no SRAM bytes are accessed (`used_bytes == 0`).
    pub const fn is_empty(self) -> bool {
        self.used_bytes == 0
    }

    /// Combine two footprints on the same backing SRAM capacity by taking the
    /// per-program peak (`max(used_bytes)`, `max(high_water_bytes)`).
    ///
    /// When either operand has `capacity_bytes == 0` (such as
    /// [`SramFootprint::default`]), the non-zero backing capacity is preserved
    /// (and if both are zero, returns [`SramFootprint::default`]). Fails closed
    /// with [`PacketError::Address`] if both have non-zero `capacity_bytes`
    /// that differ (for example mixing `full-sram.json` and `stock-sram.json`
    /// footprints).
    pub fn peak(self, other: Self) -> Result<Self> {
        let capacity_bytes = match (self.capacity_bytes, other.capacity_bytes) {
            (0, cap) | (cap, 0) => cap,
            (a, b) if a == b => a,
            _ => return Err(PacketError::Address),
        };
        Ok(Self {
            capacity_bytes,
            used_bytes: self.used_bytes.max(other.used_bytes),
            high_water_bytes: self.high_water_bytes.max(other.high_water_bytes),
        })
    }

    /// Compute the merged SRAM footprint of `spans` against `capacity_bytes`.
    ///
    /// Spans completely outside the architectural Gaudi 2 SRAM aperture (such
    /// as user HBM spans) are ignored. Any span intersecting SRAM that extends
    /// below `SRAM_BASE_ADDR` or past `SRAM_BASE_ADDR + capacity_bytes` fails
    /// closed with [`PacketError::Address`].
    pub(crate) fn from_spans(
        capacity_bytes: u64,
        spans: impl IntoIterator<Item = Span>,
    ) -> Result<Self> {
        if capacity_bytes != SRAM_BYTES && capacity_bytes != SRAM_BYTES - SCAL_BARRIER_BYTES {
            return Err(PacketError::Address);
        }
        let sram_base = SRAM_BASE_ADDR;
        let sram_arch_end = sram_base + SRAM_BYTES;
        let sram_cap_end = sram_base + capacity_bytes;

        let mut intervals: Vec<(u64, u64)> = Vec::new();
        for span in spans {
            let start = span.address();
            let end = start.checked_add(span.bytes()).ok_or(PacketError::Address)?;
            if end <= sram_base || start >= sram_arch_end {
                continue;
            }
            if start < sram_base || end > sram_cap_end {
                return Err(PacketError::Address);
            }
            if start < end {
                intervals.push((start, end));
            }
        }
        if intervals.is_empty() {
            return Ok(Self::empty(capacity_bytes));
        }

        intervals.sort_unstable();
        let mut used_bytes = 0u64;
        let mut cur_start = intervals[0].0;
        let mut cur_end = intervals[0].1;
        for &(start, end) in &intervals[1..] {
            if start <= cur_end {
                cur_end = cur_end.max(end);
            } else {
                used_bytes = used_bytes
                    .checked_add(cur_end - cur_start)
                    .ok_or(PacketError::Length)?;
                cur_start = start;
                cur_end = end;
            }
        }
        used_bytes = used_bytes
            .checked_add(cur_end - cur_start)
            .ok_or(PacketError::Length)?;
        let high_water_bytes = cur_end - sram_base;
        if used_bytes > high_water_bytes || high_water_bytes > capacity_bytes {
            return Err(PacketError::Address);
        }

        Ok(Self {
            capacity_bytes,
            used_bytes,
            high_water_bytes,
        })
    }
}

/// Infer backing SRAM capacity for offline [`Dag`](super::Dag) construction
/// when no owning session capacity was supplied.
///
/// Uses `SRAM_BYTES - SCAL_BARRIER_BYTES` when `buffers` contains the exact
/// `stock-sram.json` backing span, and `SRAM_BYTES` otherwise.
pub(super) fn infer_capacity(buffers: &[Span]) -> u64 {
    const STOCK_SRAM: u64 = SRAM_BYTES - SCAL_BARRIER_BYTES;
    if buffers
        .iter()
        .any(|b| b.address() == SRAM_BASE_ADDR && b.bytes() == STOCK_SRAM)
    {
        STOCK_SRAM
    } else {
        SRAM_BYTES
    }
}
