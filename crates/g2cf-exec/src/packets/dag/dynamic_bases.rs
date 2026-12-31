// SPDX-License-Identifier: MIT OR Apache-2.0
//! Per-launch dynamic base registers for [`Dag`](super::Dag) using Gaudi 2
//! QMAN `QMAN_WR64_BASE_ADDR0..15` and `PACKET_WREG_64_SHORT` / `PACKET_WREG_64_LONG`.
//!
//! All 16 `QMAN_WR64_BASE_ADDR0..15` slots (`0xa900 + slot * 8`, `[LSB, MSB]`)
//! are unsecured on TPC, MME, and eDMA QMANs (`gaudi2_security.c`, Tier B) and
//! untouched by SCAL and stock Stage-5 engine ARC firmware (see
//! [`g2cf_proto::qman`] for full Tier B / Tier C provenance).
//!
//! Every per-launch update writes `QMAN_WR64_BASE_ADDR0..K-1` via a broadcast
//! static QMAN prefix program followed by the mandatory Gaudi 2 **H6-3262**
//! `QmanDelay` barrier (`WREG_32(0xa2c8, 1, MB=1)` + `FENCE(ID_2, 1, 1)`)
//! before any `WREG_64_SHORT` / `WREG_64_LONG` executes.

use super::*;
use crate::arena::{Arena, CACHE_LINE, Span};
use g2cf_proto::mme_indirect::{
    G2CF_HBM_VA_PREFIX_VAL, is_valid_user_hbm_va,
};
use g2cf_proto::qman::{
    self, EDMA_COMMIT_LIN, EDMA_CORE_CTX_COMMIT, EDMA_CORE_CTX_CTRL, EDMA_CORE_CTX_DST_BASE_LO,
    EDMA_CORE_CTX_DST_TSIZE_0, EDMA_CORE_CTX_SRC_BASE_LO, EDMA_CORE_CTX_SRC_TSIZE_0,
    PACKET_FENCE, PACKET_LIN_DMA, PACKET_NOP, PACKET_WREG_32, PACKET_WREG_64_LONG,
    PACKET_WREG_64_SHORT, PACKET_WREG_BULK, PKT_CTL_EB, PKT_CTL_MB, PKT_CTL_OPCODE_MASK,
    PKT_CTL_OPCODE_SHIFT, PKT_CTL_SWTC, QMAN_CP_FENCE2_RDATA_4, QMAN_WR64_BASE_ADDR_COUNT,
    QMAN_WR64_BASE_ADDR0_LSB, WREG64_DW_HI, WREG64_DW_LO, decode_wreg64, encode_wr64_base_update,
    wr64_base_update_words,
};

/// Maximum number of per-launch dynamic base slots supported by Gaudi 2 QMAN
/// hardware (`QMAN_WR64_BASE_ADDR0..15`).
pub const MAX_DYNAMIC_BASE_SLOTS: usize = QMAN_WR64_BASE_ADDR_COUNT;

/// Bitmask flags tracking which compute engine groups reference dynamic bases.
pub(crate) const GROUP_BIT_MME: u8 = 1 << 0;
pub(crate) const GROUP_BIT_TPC: u8 = 1 << 1;
pub(crate) const GROUP_BIT_EDMA: u8 = 1 << 2;

/// Fixed layout within the dedicated 4 KiB per-launch base-load prefix page:
/// - `0x000..0x300` (768 B): per-launch QMAN `WREG_BULK 0xa900` + H6-3262 `QmanDelay`
///   program (1 copy <= 152 B for MME/TPC, or 5 contiguous copies <= 760 B for eDMA).
/// - `0x300..0x500` (512 B): immutable `static_ecb(program_bytes)` shared by MME and TPC.
/// - `0x500..0xb00` (1536 B): immutable `ranked_lists(program_bytes, None, 5)` for eDMA.
pub(crate) const PREFIX_STATIC_ECB_OFFSET: usize = 0x300;
pub(crate) const PREFIX_EDMA_ECB_OFFSET: usize = 0x500;
const PREFIX_STATIC_ECB_BYTES: usize = 2 * 256;
const PREFIX_EDMA_ECB_BYTES: usize = (edma::RANKS + 1) * 256;

const _: () = {
    let max_prog_bytes = wr64_base_update_words(MAX_DYNAMIC_BASE_SLOTS) * 4;
    assert!(max_prog_bytes == 152);
    assert!(max_prog_bytes * edma::RANKS <= PREFIX_STATIC_ECB_OFFSET);
    assert!(PREFIX_STATIC_ECB_OFFSET + PREFIX_STATIC_ECB_BYTES == PREFIX_EDMA_ECB_OFFSET);
    assert!(PREFIX_EDMA_ECB_OFFSET + PREFIX_EDMA_ECB_BYTES <= PAGE);
};

// User HBM aperture bounds (1 TiB: [0x1001_6000_0000_0000, 0x1001_6100_0000_0000)).
const USER_HBM_START: u64 = (G2CF_HBM_VA_PREFIX_VAL as u64) << 32;
const USER_HBM_BYTES: u64 = 1u64 << 40;
const USER_HBM_END: u64 = USER_HBM_START + USER_HBM_BYTES;
const TEMPLATE_GUARD_BYTES: u64 = PAGE as u64;

/// Declaration of one per-launch dynamic base register slot (`QMAN_WR64_BASE_ADDR{slot}`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DynamicBaseSlot {
    /// Minimum byte size required of the concrete HBM `Span` bound at launch time.
    pub bytes: u64,
    /// Minimum byte alignment required of the concrete HBM `Span` bound at launch
    /// time (must be a power of two of at least 128 bytes).
    pub align: u64,
}

impl DynamicBaseSlot {
    /// Declare a dynamic base slot with explicit byte size and alignment.
    pub fn new(bytes: u64, align: u64) -> Result<Self> {
        if bytes == 0 || bytes > USER_HBM_BYTES {
            return Err(PacketError::Length);
        }
        if align < CACHE_LINE || !align.is_power_of_two() || align > USER_HBM_BYTES {
            return Err(PacketError::Alignment);
        }
        Ok(Self { bytes, align })
    }

    /// Convenience constructor for a 128-byte-aligned HBM slot.
    pub fn hbm_128(bytes: u64) -> Result<Self> {
        Self::new(bytes, CACHE_LINE)
    }
}

/// Resolved `(base_slot, byte_offset)` reference inside a [`DynamicBaseLayout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DynamicBaseRef {
    pub slot: u8,
    pub offset: u64,
}

/// Prepare-time dynamic base slot table with disjoint synthetic user-HBM
/// template spans for building [`Node`] descriptors across MME, TPC, and eDMA.
///
/// Template spans are used solely during prepare-time geometry, alignment,
/// bounds, and dataflow validation; they are never emitted as literal addresses
/// into the compiled QMAN command stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DynamicBaseLayout {
    slots: Vec<DynamicBaseSlot>,
    templates: Vec<Span>,
}

impl DynamicBaseLayout {
    /// Allocate disjoint synthetic user-HBM template spans for `slots`,
    /// guaranteed non-overlapping with every span in `reserved`.
    pub fn new(slots: &[DynamicBaseSlot], reserved: &[Span]) -> Result<Self> {
        if slots.is_empty() || slots.len() > MAX_DYNAMIC_BASE_SLOTS {
            return Err(PacketError::Length);
        }
        let mut checked = Vec::with_capacity(slots.len());
        for &slot in slots {
            checked.push(DynamicBaseSlot::new(slot.bytes, slot.align)?);
        }

        // Collect all reserved intervals that intersect the user HBM aperture.
        let mut blocked: Vec<(u64, u64)> = reserved
            .iter()
            .filter_map(|s| {
                let start = s.address();
                let end = start.checked_add(s.bytes())?;
                if end <= USER_HBM_START || start >= USER_HBM_END {
                    None
                } else {
                    Some((start.max(USER_HBM_START), end.min(USER_HBM_END)))
                }
            })
            .collect();
        blocked.sort_unstable_by_key(|&(s, _)| s);
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(blocked.len());
        for (s, e) in blocked {
            if let Some(last) = merged.last_mut() {
                if s <= last.1 {
                    last.1 = last.1.max(e);
                    continue;
                }
            }
            merged.push((s, e));
        }

        // Place template spans descending from the top of the user HBM aperture
        // so normal low-VA allocations never collide with them, skipping any
        // reserved intervals and maintaining a guard gap between adjacent slots.
        let mut templates = Vec::with_capacity(checked.len());
        let mut cursor = USER_HBM_END;
        let mut block_idx = merged.len();
        for &slot in &checked {
            let mask = slot.align - 1;
            let placed = loop {
                let Some(raw_start) = cursor.checked_sub(slot.bytes) else {
                    return Err(PacketError::Address);
                };
                let start = raw_start & !mask;
                if start < USER_HBM_START {
                    return Err(PacketError::Address);
                }
                let end = start.checked_add(slot.bytes).ok_or(PacketError::Address)?;
                while block_idx > 0 && merged[block_idx - 1].0 >= end {
                    block_idx -= 1;
                }
                if block_idx > 0 && merged[block_idx - 1].1 > start {
                    cursor = merged[block_idx - 1].0;
                    block_idx -= 1;
                    continue;
                }
                break start;
            };
            let span = Arena::hbm(placed, slot.bytes)
                .map_err(|_| PacketError::Address)?
                .backing();
            templates.push(span);
            cursor = placed.saturating_sub(TEMPLATE_GUARD_BYTES);
        }

        // Final disjointness assertion across all template and reserved spans.
        let mut all = Vec::with_capacity(templates.len() + reserved.len());
        all.extend_from_slice(&templates);
        all.extend_from_slice(reserved);
        if !Span::disjoint(&all) {
            return Err(PacketError::Address);
        }

        Ok(Self {
            slots: checked,
            templates,
        })
    }

    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    pub fn slots(&self) -> &[DynamicBaseSlot] {
        &self.slots
    }

    pub fn template_spans(&self) -> &[Span] {
        &self.templates
    }

    /// Whole template `Span` for dynamic base slot `slot`.
    pub fn template_span(&self, slot: u8) -> Result<Span> {
        self.templates
            .get(usize::from(slot))
            .copied()
            .ok_or(PacketError::Address)
    }

    /// Return a checked subspan at `(slot, byte_offset, byte_len)` inside the
    /// declared slot bounds, validating non-wrapping 64-bit arithmetic.
    pub fn subspan(&self, slot: u8, byte_offset: u64, byte_len: u64) -> Result<Span> {
        let base = self.template_span(slot)?;
        base.subspan(byte_offset, byte_len)
            .map_err(|_| PacketError::Address)
    }

    /// Resolve a single 64-bit address against the template spans.
    pub fn resolve_addr(&self, addr: u64) -> Option<DynamicBaseRef> {
        for (i, &tpl) in self.templates.iter().enumerate() {
            let start = tpl.address();
            let end = start + tpl.bytes();
            if addr >= start && addr < end {
                return Some(DynamicBaseRef {
                    slot: i as u8,
                    offset: addr - start,
                });
            }
        }
        None
    }

    /// Resolve a [`Span`] against the template spans.
    ///
    /// Returns `Ok(None)` when the span is completely disjoint from all dynamic
    /// template spans (a static buffer), `Ok(Some(ref))` when completely
    /// contained inside one dynamic template span, and `Err(PacketError::Address)`
    /// if the span partially straddles a dynamic slot boundary.
    pub fn resolve_span(&self, span: Span) -> Result<Option<DynamicBaseRef>> {
        for (i, &tpl) in self.templates.iter().enumerate() {
            if tpl.contains(span) {
                return Ok(Some(DynamicBaseRef {
                    slot: i as u8,
                    offset: span.address() - tpl.address(),
                }));
            }
            if tpl.overlaps(span) {
                return Err(PacketError::Address);
            }
        }
        Ok(None)
    }

    /// True if `span` overlaps any dynamic template span.
    pub fn overlaps_any(&self, span: Span) -> bool {
        self.templates.iter().any(|&tpl| tpl.overlaps(span))
    }
}

/// Sealed dynamic-base metadata attached to a [`Dag`](super::Dag) compiled with
/// a [`DynamicBaseLayout`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DynamicBasePlan {
    slots: Box<[DynamicBaseSlot]>,
    templates: Box<[Span]>,
    slot_reads: u16,
    slot_writes: u16,
    static_accesses: Box<[(Span, bool)]>,
    active_groups: u8,
    prefix_page: Span,
    prefix_program_bytes: u32,
    prefix_ecb_image: Box<[u8]>,
}

impl DynamicBasePlan {
    pub(crate) fn build(
        layout: &DynamicBaseLayout,
        all_accesses: &[(Span, bool)],
        active_groups: u8,
        prefix_page: Span,
    ) -> Result<Self> {
        if prefix_page.bytes() != PAGE as u64
            || !prefix_page.address().is_multiple_of(PAGE as u64)
            || (prefix_page.address() as u32) >> 28 != 5
        {
            return Err(PacketError::Address);
        }
        let mut slot_reads = 0u16;
        let mut slot_writes = 0u16;
        let mut static_accesses = Vec::new();
        for &(span, write) in all_accesses {
            match layout.resolve_span(span)? {
                Some(DynamicBaseRef { slot, .. }) => {
                    let bit = 1u16 << slot;
                    if write {
                        slot_writes |= bit;
                    } else {
                        slot_reads |= bit;
                    }
                }
                None => static_accesses.push((span, write)),
            }
        }

        let program_bytes = (wr64_base_update_words(layout.slot_count()) * 4) as u32;
        engine::check_program_length(program_bytes)?;

        let mut ecb_page = vec![0u8; PAGE];
        let static_ecb = engine::static_ecb(program_bytes)?;
        chain::write_words(
            &mut ecb_page
                [PREFIX_STATIC_ECB_OFFSET..PREFIX_STATIC_ECB_OFFSET + PREFIX_STATIC_ECB_BYTES],
            &static_ecb,
        )?;
        let edma_ecb = engine::ranked_lists(program_bytes, None, edma::RANKS)?;
        chain::write_words(
            &mut ecb_page[PREFIX_EDMA_ECB_OFFSET..PREFIX_EDMA_ECB_OFFSET + PREFIX_EDMA_ECB_BYTES],
            &edma_ecb,
        )?;

        Ok(Self {
            slots: layout.slots.clone().into_boxed_slice(),
            templates: layout.templates.clone().into_boxed_slice(),
            slot_reads,
            slot_writes,
            static_accesses: static_accesses.into_boxed_slice(),
            active_groups,
            prefix_page,
            prefix_program_bytes: program_bytes,
            prefix_ecb_image: ecb_page.into_boxed_slice(),
        })
    }

    pub fn slots(&self) -> &[DynamicBaseSlot] {
        &self.slots
    }

    pub fn template_spans(&self) -> &[Span] {
        &self.templates
    }

    /// `[mme, tpc, edma]` booleans indicating which engine groups emitted at
    /// least one `WREG_64_SHORT` / `WREG_64_LONG` packet.
    pub fn active_groups(&self) -> [bool; 3] {
        [
            self.active_groups & GROUP_BIT_MME != 0,
            self.active_groups & GROUP_BIT_TPC != 0,
            self.active_groups & GROUP_BIT_EDMA != 0,
        ]
    }

    /// Bitmask of slots read by at least one node in the DAG.
    pub fn slot_reads(&self) -> u16 {
        self.slot_reads
    }

    /// Bitmask of slots written by at least one node in the DAG.
    pub fn slot_writes(&self) -> u16 {
        self.slot_writes
    }

    /// Number of extra compute completion increments consumed by the per-launch
    /// base-load prefix dispatch (`1` when any engine group uses dynamic bases,
    /// `0` otherwise).
    pub fn prefix_increments(&self) -> u32 {
        u32::from(self.active_groups != 0)
    }

    /// Dedicated 4 KiB shared-HBM page holding the per-launch base-load prefix
    /// program (`0x000..0x300`) and immutable ECB lists (`0x300..0xb00`).
    pub fn prefix_page(&self) -> Span {
        self.prefix_page
    }

    /// Initial 4 KiB image uploaded and readback-verified at prepare time.
    pub fn prefix_ecb_image(&self) -> &[u8] {
        &self.prefix_ecb_image
    }

    /// Length in bytes of one QMAN base-load program (`24 + 8 * K`).
    pub fn prefix_program_bytes(&self) -> u32 {
        self.prefix_program_bytes
    }

    /// Fail-closed launch-time validation of caller-supplied concrete HBM `Span`s.
    ///
    /// Checks:
    /// 1. Exact slot count match.
    /// 2. Each `Span` is valid non-wrapping user HBM, aligned to `slot.align`,
    ///    and at least `slot.bytes` long.
    /// 3. When `owned_data_buffers` is `Some`, each `Span` is contained within
    ///    an owned data buffer of the session.
    /// 4. No aliasing hazard between any written dynamic slot and any other
    ///    dynamic slot's effective declared range.
    /// 5. No aliasing hazard between any dynamic slot's effective range and any
    ///    static DAG buffer access where either side writes.
    pub fn validate_launch_bindings(
        &self,
        bindings: &[Span],
        owned_data_buffers: Option<&[Span]>,
    ) -> Result<Vec<u64>> {
        if bindings.len() != self.slots.len() {
            return Err(PacketError::Length);
        }
        let mut effective = Vec::with_capacity(bindings.len());
        let mut addrs = Vec::with_capacity(bindings.len());
        for (&span, &slot) in bindings.iter().zip(self.slots.iter()) {
            if span.bytes() < slot.bytes {
                return Err(PacketError::Length);
            }
            if !span.address().is_multiple_of(slot.align) {
                return Err(PacketError::Alignment);
            }
            // Enforce valid, non-wrapping Gaudi 2 user HBM aperture.
            if !is_valid_user_hbm_va(span.address())
                || Arena::hbm(span.address(), span.bytes()).is_err()
            {
                return Err(PacketError::Address);
            }
            if let Some(owned) = owned_data_buffers {
                if !owned.iter().any(|b| b.contains(span)) {
                    return Err(PacketError::Address);
                }
            }
            let eff = span
                .subspan(0, slot.bytes)
                .map_err(|_| PacketError::Address)?;
            effective.push(eff);
            addrs.push(span.address());
        }

        // Dynamic-vs-dynamic aliasing: refuse any overlap involving a written slot.
        for i in 0..effective.len() {
            let writes_i = (self.slot_writes >> i) & 1 != 0;
            for j in (i + 1)..effective.len() {
                let writes_j = (self.slot_writes >> j) & 1 != 0;
                if (writes_i || writes_j) && effective[i].overlaps(effective[j]) {
                    return Err(PacketError::Address);
                }
            }
        }

        // Dynamic-vs-static aliasing: refuse any overlap where either side writes.
        for (i, &eff) in effective.iter().enumerate() {
            let dyn_writes = (self.slot_writes >> i) & 1 != 0;
            let dyn_reads = (self.slot_reads >> i) & 1 != 0;
            if !dyn_writes && !dyn_reads {
                continue;
            }
            for &(st_span, st_writes) in self.static_accesses.iter() {
                if (dyn_writes || st_writes) && eff.overlaps(st_span) {
                    return Err(PacketError::Address);
                }
            }
        }

        Ok(addrs)
    }

    /// Encode the per-launch QMAN `QMAN_WR64_BASE_ADDR0..K-1` + H6-3262 `QmanDelay`
    /// program words for validated `base_addrs`.
    pub fn build_prefix_program_words(&self, base_addrs: &[u64]) -> Result<Vec<u32>> {
        if base_addrs.len() != self.slots.len() {
            return Err(PacketError::Length);
        }
        let words_per_copy = wr64_base_update_words(base_addrs.len());
        let mut words = vec![0u32; words_per_copy];
        encode_wr64_base_update(0, base_addrs, &mut words).map_err(|_| PacketError::Length)?;
        Ok(words)
    }

    /// Build the `(target_span, payload_bytes)` slice to upload into
    /// `self.prefix_page()` at offset 0 before submitting the compute CCB.
    ///
    /// When eDMA references dynamic bases, 5 contiguous copies are emitted so
    /// each compute eDMA rank reads its own copy via `ranked_lists`. Otherwise
    /// a single copy (`<= 152` bytes) is emitted and shared by MME and TPC.
    pub fn build_prefix_upload(&self, base_addrs: &[u64]) -> Result<(Span, Vec<u8>)> {
        let single = self.build_prefix_program_words(base_addrs)?;
        let copies = if self.active_groups & GROUP_BIT_EDMA != 0 {
            edma::RANKS
        } else {
            1
        };
        let total_bytes = single.len() * 4 * copies;
        if total_bytes > PREFIX_STATIC_ECB_OFFSET {
            return Err(PacketError::Length);
        }
        let mut bytes = Vec::with_capacity(total_bytes);
        for _ in 0..copies {
            for &w in &single {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
        }
        let dst = self
            .prefix_page
            .subspan(0, total_bytes as u64)
            .map_err(|_| PacketError::Address)?;
        Ok((dst, bytes))
    }

    /// Build the scheduler [`Dispatch`] that loads `QMAN_WR64_BASE_ADDR0..K-1`
    /// on all active dynamic engine groups before the DAG's own dispatches run.
    pub(super) fn prefix_dispatch(&self) -> Result<Option<Dispatch>> {
        if self.active_groups == 0 {
            return Ok(None);
        }
        let base = self.prefix_page.address();
        let static_ecb_addr = (base + PREFIX_STATIC_ECB_OFFSET as u64) as u32;
        let edma_ecb_addr = (base + PREFIX_EDMA_ECB_OFFSET as u64) as u32;
        let mut jobs: Vec<(Job, u32, u32)> = Vec::with_capacity(3);
        if self.active_groups & GROUP_BIT_MME != 0 {
            let j = Job {
                group: Group::Mme,
                program: base,
                program_bytes: self.prefix_program_bytes,
                context: None,
                ecb: static_ecb_addr,
                per_engine: false,
                completions: Group::Mme.expected_completions(),
            };
            j.validate()?;
            jobs.push((j, 1, 1));
        }
        if self.active_groups & GROUP_BIT_TPC != 0 {
            let j = Job {
                group: Group::Tpc,
                program: base,
                program_bytes: self.prefix_program_bytes,
                context: None,
                ecb: static_ecb_addr,
                per_engine: false,
                completions: Group::Tpc.expected_completions(),
            };
            j.validate()?;
            jobs.push((j, 1, 1));
        }
        if self.active_groups & GROUP_BIT_EDMA != 0 {
            let j = Job {
                group: Group::Edma,
                program: base,
                program_bytes: self.prefix_program_bytes,
                context: None,
                ecb: edma_ecb_addr,
                per_engine: true,
                completions: Group::Edma.expected_completions(),
            };
            j.validate()?;
            jobs.push((j, 1, 1));
        }
        let dispatch = match *jobs.as_slice() {
            [a] => Dispatch::Single(a.0, a.1, a.2),
            [a, b] => Dispatch::Independent([a, b]),
            [a, b, c] => Dispatch::Three([a, b, c]),
            _ => return Err(PacketError::Job),
        };
        Ok(Some(dispatch))
    }

    /// Defense-in-depth audit verifying that no synthetic template address
    /// leaked literally into the sealed DAG command image.
    pub(crate) fn audit_no_template_leaks(&self, image: &[u8]) -> Result<()> {
        if !image.len().is_multiple_of(4) {
            return Err(PacketError::Length);
        }
        let words: Vec<u32> = image
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for pair in words.windows(2) {
            let val = u64::from(pair[0]) | (u64::from(pair[1]) << 32);
            for &tpl in self.templates.iter() {
                if val >= tpl.address() && val < tpl.address() + tpl.bytes() {
                    return Err(PacketError::Address);
                }
            }
        }
        Ok(())
    }
}

/// Hardware-semantics QMAN register/base state for offline replay verification.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QmanReplayState {
    pub base_regs: [u64; QMAN_WR64_BASE_ADDR_COUNT],
    /// True after any `QMAN_WR64_BASE_ADDR*` write until an H6-3262 `QmanDelay`
    /// (`WREG_32(0xa2c8, 1, MB=1)` + `FENCE(ID_2, 1, 1)`) completes.
    pub pending_wr64_fence: bool,
    saw_fence2_rdata: bool,
    // Shadow eDMA CORE_CTX registers for comparing CORE_CTX vs PACKET_LIN_DMA.
    edma_src_tsize0: u32,
    edma_dst_tsize0: u32,
    edma_src_lo: u32,
    edma_src_hi: u32,
    edma_dst_lo: u32,
    edma_dst_hi: u32,
}

/// Observable hardware effect decoded by [`replay_qman_program`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplayOp {
    RegWrite { reg: u16, value: u32 },
    EdmaCopy { src: u64, dst: u64, bytes: u32 },
    MsgLong { addr: u64, value: u32, eb: bool },
    Fence { id: u8, dec: u8, target: u8 },
    Switch,
}

impl QmanReplayState {
    fn apply_reg_write(&mut self, reg: u16, value: u32, mb: bool, out: &mut Vec<ReplayOp>) {
        // Track QMAN_WR64_BASE_ADDR0..15 writes (`0xa900..=0xa97c`).
        if reg >= QMAN_WR64_BASE_ADDR0_LSB
            && reg < QMAN_WR64_BASE_ADDR0_LSB + (QMAN_WR64_BASE_ADDR_COUNT as u16) * 8
        {
            let delta = (reg - QMAN_WR64_BASE_ADDR0_LSB) as usize;
            let slot = delta / 8;
            if delta.is_multiple_of(8) {
                self.base_regs[slot] = (self.base_regs[slot] & 0xffff_ffff_0000_0000) | u64::from(value);
            } else {
                self.base_regs[slot] = (self.base_regs[slot] & 0x0000_0000_ffff_ffff) | (u64::from(value) << 32);
            }
            self.pending_wr64_fence = true;
            self.saw_fence2_rdata = false;
            out.push(ReplayOp::RegWrite { reg, value });
            return;
        }
        // Track H6-3262 QmanDelay first half (`WREG_32(CP_FENCE2_RDATA_4, 1, MB=1)`).
        if reg == QMAN_CP_FENCE2_RDATA_4 && value == 1 && mb {
            self.saw_fence2_rdata = true;
            out.push(ReplayOp::RegWrite { reg, value });
            return;
        }
        // Track eDMA CORE_CTX registers to emit normalized EdmaCopy on COMMIT.
        match reg {
            EDMA_CORE_CTX_SRC_TSIZE_0 => self.edma_src_tsize0 = value,
            EDMA_CORE_CTX_DST_TSIZE_0 => self.edma_dst_tsize0 = value,
            EDMA_CORE_CTX_SRC_BASE_LO => self.edma_src_lo = value,
            x if x == EDMA_CORE_CTX_SRC_BASE_LO + 4 => self.edma_src_hi = value,
            EDMA_CORE_CTX_DST_BASE_LO => self.edma_dst_lo = value,
            x if x == EDMA_CORE_CTX_DST_BASE_LO + 4 => self.edma_dst_hi = value,
            EDMA_CORE_CTX_COMMIT if value == EDMA_COMMIT_LIN => {
                let src = u64::from(self.edma_src_lo) | (u64::from(self.edma_src_hi) << 32);
                let dst = u64::from(self.edma_dst_lo) | (u64::from(self.edma_dst_hi) << 32);
                debug_assert_eq!(self.edma_src_tsize0, self.edma_dst_tsize0);
                out.push(ReplayOp::EdmaCopy {
                    src,
                    dst,
                    bytes: self.edma_src_tsize0,
                });
            }
            EDMA_CORE_CTX_CTRL => {}
            _ => {}
        }
        out.push(ReplayOp::RegWrite { reg, value });
    }
}

/// Replay a Gaudi 2 static QMAN program offline, evaluating `WREG_32`,
/// `WREG_BULK`, `WREG_64_SHORT` (with hardware bit-31 sign extension),
/// `WREG_64_LONG`, `PACKET_LIN_DMA`, `PACKET_MSG_LONG`, `PACKET_FENCE`, and
/// `PACKET_NOP`.
///
/// Enforces Gaudi 2 erratum **H6-3262**: fails with [`PacketError::Sync`] if
/// any base-relative `WREG_64` executes after a `QMAN_WR64_BASE_ADDR*` write
/// without an intervening `QmanDelay` (`WREG_32(0xa2c8, 1, MB=1)` +
/// `FENCE(ID_2, 1, 1)`).
pub fn replay_qman_program(words: &[u32], state: &mut QmanReplayState) -> Result<Vec<ReplayOp>> {
    let mut out = Vec::new();
    let mut at = 0usize;
    while at < words.len() {
        if at + 2 > words.len() {
            return Err(PacketError::Length);
        }
        let w0 = words[at];
        let ctl = words[at + 1];
        let opcode = (ctl & PKT_CTL_OPCODE_MASK) >> PKT_CTL_OPCODE_SHIFT;
        let eb = (ctl & PKT_CTL_EB) != 0;
        let swtc = (ctl & PKT_CTL_SWTC) != 0;
        let mb = (ctl & PKT_CTL_MB) != 0;
        match opcode {
            PACKET_WREG_32 => {
                let reg = ((ctl >> 8) & 0xffff) as u16;
                state.apply_reg_write(reg, w0, mb, &mut out);
                at += 2;
            }
            PACKET_WREG_BULK => {
                let reg = ((ctl >> 8) & 0xffff) as u16;
                let size64 = w0 as usize;
                let data_words = size64.checked_mul(2).ok_or(PacketError::Length)?;
                if size64 == 0 || at + 2 + data_words > words.len() {
                    return Err(PacketError::Length);
                }
                for i in 0..data_words {
                    let target = reg
                        .checked_add((i * 4) as u16)
                        .ok_or(PacketError::Address)?;
                    state.apply_reg_write(target, words[at + 2 + i], mb, &mut out);
                }
                at += 2 + data_words;
            }
            PACKET_WREG_64_SHORT | PACKET_WREG_64_LONG => {
                let dec = decode_wreg64(&words[at..]).map_err(|_| PacketError::Length)?;
                if dec.rel && state.pending_wr64_fence {
                    return Err(PacketError::Sync);
                }
                let base = if dec.rel {
                    state.base_regs[usize::from(dec.base_slot)]
                } else {
                    0
                };
                let val = base.wrapping_add(dec.offset);
                if dec.dw_enable & WREG64_DW_LO != 0 {
                    state.apply_reg_write(dec.reg_offset, val as u32, dec.mb, &mut out);
                }
                if dec.dw_enable & WREG64_DW_HI != 0 {
                    let hi_reg = dec.reg_offset.checked_add(4).ok_or(PacketError::Address)?;
                    state.apply_reg_write(hi_reg, (val >> 32) as u32, dec.mb, &mut out);
                }
                at += dec.words;
            }
            PACKET_LIN_DMA => {
                if at + 6 > words.len() {
                    return Err(PacketError::Length);
                }
                let src = u64::from(words[at + 2]) | (u64::from(words[at + 3]) << 32);
                let dst = u64::from(words[at + 4]) | (u64::from(words[at + 5]) << 32);
                out.push(ReplayOp::EdmaCopy {
                    src,
                    dst,
                    bytes: w0,
                });
                at += 6;
            }
            3 => {
                // PACKET_MSG_LONG
                if at + 4 > words.len() {
                    return Err(PacketError::Length);
                }
                let addr = u64::from(words[at + 2]) | (u64::from(words[at + 3]) << 32);
                out.push(ReplayOp::MsgLong {
                    addr,
                    value: w0,
                    eb,
                });
                at += 4;
            }
            PACKET_FENCE => {
                let id = (w0 >> 30) as u8;
                let target = ((w0 >> 16) & 0xff) as u8;
                let dec = (w0 & 0x0f) as u8;
                if id == 2 && dec == 1 && target == 1 && state.saw_fence2_rdata {
                    state.pending_wr64_fence = false;
                    state.saw_fence2_rdata = false;
                }
                out.push(ReplayOp::Fence { id, dec, target });
                at += 2;
            }
            PACKET_NOP => {
                at += 2;
            }
            _ => return Err(PacketError::Job),
        }
        if swtc {
            out.push(ReplayOp::Switch);
        }
    }
    Ok(out)
}

/// Extract the final architectural register map from a sequence of [`ReplayOp`]s
/// (last write wins for each register offset), useful for proving equivalence
/// between static and dynamic-base QMAN programs regardless of write order
/// (`hi`-then-`lo` vs `WREG64` `lo`-then-`hi`).
pub fn final_register_state(ops: &[ReplayOp]) -> std::collections::BTreeMap<u16, u32> {
    let mut map = std::collections::BTreeMap::new();
    for &op in ops {
        if let ReplayOp::RegWrite { reg, value } = op {
            map.insert(reg, value);
        }
    }
    map
}

/// Extract all eDMA linear transfers from a replayed QMAN program.
pub fn replayed_edma_copies(ops: &[ReplayOp]) -> Vec<(u64, u64, u32)> {
    ops.iter()
        .filter_map(|&op| match op {
            ReplayOp::EdmaCopy { src, dst, bytes } => Some((src, dst, bytes)),
            _ => None,
        })
        .collect()
}

/// Encode a single 64-bit register write (static `WREG_BULK` 1 qword or dynamic
/// `WREG_64_SHORT`/`WREG_64_LONG`) for an MME or eDMA tensor base register.
pub(crate) fn push_addr64(
    out: &mut Vec<u32>,
    reg: u16,
    addr: u64,
    bases: Option<&DynamicBaseLayout>,
    swtc: bool,
) -> Result<bool> {
    if let Some(layout) = bases {
        if let Some(DynamicBaseRef { slot, offset }) = layout.resolve_addr(addr) {
            let pkt = qman::encode_wreg64_auto(reg, slot, offset, false, swtc, true)
                .map_err(|_| PacketError::Address)?;
            out.extend_from_slice(pkt.as_slice());
            return Ok(true);
        }
    }
    let hdr = qman::encode_wreg_bulk_header(reg, 1, false, swtc, true)
        .map_err(|_| PacketError::Address)?;
    out.extend_from_slice(&hdr);
    out.extend([addr as u32, (addr >> 32) as u32]);
    Ok(false)
}
