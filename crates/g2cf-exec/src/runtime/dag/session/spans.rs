// SPDX-License-Identifier: MIT OR Apache-2.0
//! Which bytes of the session pools are in use, and for how long.
//!
//! Pure bookkeeping over address spans, without a device. A kernel window
//! stays for the life of the session. A command slot belongs to one program
//! until that program is released or all slots are reset.

use super::Result;
use super::capacity::{MAX_HBM_BYTES, MIN_HBM_BYTES, MIN_SHARED_BYTES, PAGE};
use crate::{
    arena::{Arena, CACHE_LINE, Span},
    tpc::KERNEL_BYTES,
};

/// Two-ended allocator over the caller-sized portion of `hbm_shared`.
///
/// Private 64 KiB-aligned kernel code windows grow downward from the top,
/// while 4 KiB command-page slots are allocated first-fit from the bottom and
/// can be returned incrementally via [`Self::release_command_slot`] or bulk
/// reset via [`Self::reset_command_slots`] while the stream is idle.
pub(super) struct SharedPool {
    pub(super) backing: Span,
    pub(super) code_low: u64,
    pub(super) page_owner: Vec<u64>,
}

impl SharedPool {
    pub(super) fn new(backing: Span) -> Result<Self> {
        if !backing.address().is_multiple_of(PAGE)
            || !backing.bytes().is_multiple_of(PAGE)
            || backing.bytes() < MIN_SHARED_BYTES
        {
            return Err("invalid shared command/code pool".into());
        }
        let pages = usize::try_from(backing.bytes() / PAGE).map_err(|_| "shared pool too large")?;
        Ok(Self {
            backing,
            code_low: backing.address() + backing.bytes(),
            page_owner: vec![0; pages],
        })
    }

    pub(super) fn peek_code(&self) -> Result<(Span, usize)> {
        let low = self
            .code_low
            .checked_sub(KERNEL_BYTES)
            .ok_or("shared pool code underflow")?;
        let aligned = low & !(KERNEL_BYTES - 1);
        if aligned < self.backing.address() {
            return Err("insufficient shared HBM for kernel code window".into());
        }
        let new_limit = ((aligned - self.backing.address()) / PAGE) as usize;
        if self.page_owner[new_limit..].iter().any(|&owner| owner != 0) {
            return Err("shared HBM top pages occupied by active prepared DAGs".into());
        }
        let span = self
            .backing
            .subspan(aligned - self.backing.address(), KERNEL_BYTES)?;
        Ok((span, new_limit))
    }

    pub(super) fn commit_code(&mut self, span: Span, new_limit: usize) -> Result<()> {
        let (expected, expected_limit) = self.peek_code()?;
        if span != expected || new_limit != expected_limit {
            return Err("stale kernel code reservation".into());
        }
        self.page_owner.truncate(new_limit);
        self.code_low = span.address();
        Ok(())
    }

    // Prefer the first run covering the pessimistic bound. An optimizing
    // encoder may also try the largest remaining hole. Every staged page
    // is checked against this actual span before any allocation or DMA.
    pub(super) fn find_command_slot(&self, pages: usize, allow_smaller: bool) -> Option<(usize, Span)> {
        if pages == 0 || (!allow_smaller && pages > self.page_owner.len()) {
            return None;
        }
        let mut run = 0usize;
        let mut best = (0, 0);
        for (i, &owner) in self.page_owner.iter().enumerate() {
            if owner == 0 {
                run += 1;
                if run > best.1 {
                    best = (i + 1 - run, run);
                }
                if run == pages {
                    break;
                }
            } else {
                run = 0;
            }
        }
        let (first, count) = best;
        if count == 0 || (!allow_smaller && count < pages) {
            return None;
        }
        let span = self
            .backing
            .subspan(first as u64 * PAGE, count as u64 * PAGE)
            .ok()?;
        Some((first, span))
    }

    pub(super) fn commit_command_slot(&mut self, first: usize, pages: usize, slot_id: u64) -> Result<()> {
        if slot_id == 0
            || pages == 0
            || first
                .checked_add(pages)
                .is_none_or(|e| e > self.page_owner.len())
        {
            return Err("invalid command slot".into());
        }
        if self.page_owner[first..first + pages]
            .iter()
            .any(|&owner| owner != 0)
        {
            return Err("command slot already occupied".into());
        }
        self.page_owner[first..first + pages].fill(slot_id);
        Ok(())
    }

    pub(super) fn release_command_slot(&mut self, first: usize, pages: usize, slot_id: u64) -> Result<()> {
        if !self.is_slot_live(first, pages, slot_id) {
            return Err("command slot is not live".into());
        }
        self.page_owner[first..first + pages].fill(0);
        Ok(())
    }

    pub(super) fn is_slot_live(&self, first: usize, pages: usize, slot_id: u64) -> bool {
        slot_id != 0
            && pages != 0
            && first
                .checked_add(pages)
                .is_some_and(|end| end <= self.page_owner.len())
            && self.page_owner[first..first + pages]
                .iter()
                .all(|&owner| owner == slot_id)
    }

    pub(super) fn reset_command_slots(&mut self) {
        self.page_owner.fill(0);
    }

    pub(super) fn free_command_pages(&self) -> usize {
        self.page_owner.iter().filter(|&&o| o == 0).count()
    }

    pub(super) fn total_command_pages(&self) -> usize {
        self.page_owner.len()
    }
}

/// Checked single- or multi-segment caller HBM data pool.
///
/// Each segment is backed by a verified user-HBM [`Arena`] strictly disjoint
/// from all other segments, from the private H6 extent, from `hbm_shared`, and
/// from SRAM. Persistent allocations are satisfied first-fit across segments
/// using full 64-bit addresses and offsets.
pub(super) struct HbmPool {
    pub(super) segments: Vec<Arena>,
    capacity: u64,
}

impl HbmPool {
    pub(super) fn new(spans: &[Span]) -> Result<Self> {
        if spans.is_empty() {
            return Err("empty HBM segment list".into());
        }
        if !Span::disjoint(spans) {
            return Err("overlapping HBM data segments".into());
        }
        let mut segments = Vec::with_capacity(spans.len());
        let mut capacity = 0u64;
        for &span in spans {
            if !span.address().is_multiple_of(PAGE)
                || !span.bytes().is_multiple_of(PAGE)
                || span.bytes() < PAGE
            {
                return Err("unaligned or empty HBM data segment".into());
            }
            let arena = Arena::hbm(span.address(), span.bytes())?;
            capacity = capacity
                .checked_add(span.bytes())
                .ok_or("HBM segment capacity overflow")?;
            segments.push(arena);
        }
        if !(MIN_HBM_BYTES..=MAX_HBM_BYTES).contains(&capacity) {
            return Err(format!(
                "invalid total HBM capacity {capacity} (must be in {MIN_HBM_BYTES}..={MAX_HBM_BYTES})"
            )
            .into());
        }
        Ok(Self { segments, capacity })
    }

    pub(super) fn alloc(
        &mut self,
        bytes: u64,
        alignment: u64,
    ) -> std::result::Result<Span, crate::arena::Error> {
        if alignment < CACHE_LINE || !alignment.is_power_of_two() {
            return Err(crate::arena::Error::Alignment);
        }
        if bytes == 0 {
            return Err(crate::arena::Error::Empty);
        }
        for seg in &mut self.segments {
            match seg.persistent(bytes, alignment) {
                Ok(span) => return Ok(span),
                Err(crate::arena::Error::Capacity) => continue,
                Err(other) => return Err(other),
            }
        }
        Err(crate::arena::Error::Capacity)
    }

    pub(super) fn contains(&self, span: Span) -> bool {
        self.segments.iter().any(|s| s.backing().contains(span))
    }

    pub(super) fn remaining(&self) -> u64 {
        self.segments.iter().map(Arena::remaining).sum()
    }

    pub(super) fn capacity(&self) -> u64 {
        self.capacity
    }

    pub(super) fn max_alloc(&self) -> u64 {
        self.segments
            .iter()
            .map(Arena::remaining)
            .max()
            .unwrap_or(0)
    }

    pub(super) fn segment_spans(&self) -> Vec<Span> {
        self.segments.iter().map(Arena::backing).collect()
    }
}

// The lookup below searches by *end* address, so it needs disjoint spans.
// Validation admits a second write to the same bytes only for declared
// scratch and output updates. Keep each written byte in one span.
pub(super) fn disjoint_route_writes(mut writes: Vec<Span>) -> Result<Box<[Span]>> {
    writes.sort_unstable_by_key(|s| s.address());
    let mut end = 0;
    let mut disjoint = Vec::with_capacity(writes.len());
    for w in writes {
        let known = end.max(w.address()) - w.address();
        if known < w.bytes() {
            disjoint.push(w.subspan(known, w.bytes() - known)?);
            end = w.address() + w.bytes();
        }
    }
    Ok(disjoint.into_boxed_slice())
}

pub(super) fn overlaps_reserved(writes: &[Span], reserved: &[Span]) -> bool {
    if writes.is_empty() {
        return false;
    }
    reserved.iter().any(|span| {
        let i = writes.partition_point(|w| w.address() + w.bytes() <= span.address());
        writes.get(i).is_some_and(|w| w.overlaps(*span))
    })
}

pub(super) fn check_reserved_words(target: Span, data: &[u8], reserved: &[Span]) -> Result<()> {
    for &span in reserved {
        if target.overlaps(span) {
            let first = span.address().saturating_sub(target.address());
            let end = (span.address() + span.bytes() - target.address()).min(target.bytes());
            let bytes = data
                .get(first as usize..end as usize)
                .ok_or("truncated route upload")?;
            if bytes.iter().any(|&b| b != 0) {
                return Err("nonzero write to a prepared Compact passthrough slot".into());
            }
        }
    }
    Ok(())
}
