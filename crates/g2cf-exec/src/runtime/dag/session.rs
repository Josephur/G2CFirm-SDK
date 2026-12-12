// SPDX-License-Identifier: MIT OR Apache-2.0
//! Persistent resident Direct-SCAL DAG session within a single exclusive stock
//! SCAL 1.24.2 owner.
//!
//! Supports caller-sized global HBM (>32 MiB) and shared HBM command/code
//! pools, private owner-scoped H6 coefficient installation and readback
//! verification, private 64 KiB-aligned kernel code staging, multiple prepared
//! DAGs referencing shared resident HBM/SRAM buffers, checked incremental
//! command-page reuse after synchronous drain, and selective readback.

use super::*;
use crate::{
    arena::{Arena, CACHE_LINE, Span},
    packets::{
        Group, SyncPool,
        dag::{Dag, KernelBinding, Node, Operation},
        h6::{READBACK_BYTES, VerifiedH6},
    },
    tpc::{Authenticated, Cache, Coefficients, H6_BYTES, IndexSpace, KERNEL_BYTES, Launch, Tensor},
};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

const PAGE: u64 = 4096;
const SETUP_PAGES: u64 = 2;

/// Architectural size of the Gaudi 2 user HBM VA aperture
/// (`0x1001_6000_0000_0000..0x1001_6100_0000_0000`, 1 TiB).
pub const HBM_APERTURE_BYTES: u64 = 1u64 << 40;
/// Minimum caller-selected global HBM data capacity (1 MiB).
pub const MIN_HBM_BYTES: u64 = 1 << 20;
/// Maximum caller-selected global HBM data capacity permitted offline
/// (the 1 TiB user HBM VA aperture minus the private H6 reservation).
/// Live [`DagSession::open`] additionally checks against the card's actual
/// free `global_hbm` pool capacity and fails closed on over-capacity requests.
pub const MAX_HBM_BYTES: u64 = HBM_APERTURE_BYTES - H6_BYTES;
/// Minimum caller-selected shared HBM command/code capacity (256 KiB).
pub const MIN_SHARED_BYTES: u64 = 256 << 10;
/// Maximum caller-selected shared HBM command/code capacity (64 MiB).
pub const MAX_SHARED_BYTES: u64 = 64 << 20;

static NEXT_OWNER_ID: AtomicU64 = AtomicU64::new(1);

fn next_owner_id() -> u64 {
    NEXT_OWNER_ID.fetch_add(1, Ordering::Relaxed)
}

/// Caller-selected pool capacities for a persistent [`DagSession`].
///
/// `hbm_bytes` sizes the caller-accessible global HBM data arena; the session
/// reserves private 4 KiB-aligned H6 coefficient storage separately so user
/// transfers can never access it. `shared_bytes` sizes the shared HBM pool for
/// staged TPC kernel code windows and prepared DAG command pages; private
/// setup and register-readback pages are reserved separately.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DagConfig {
    pub hbm_bytes: u64,
    pub shared_bytes: u64,
}

impl Default for DagConfig {
    fn default() -> Self {
        Self {
            hbm_bytes: 32 << 20,
            shared_bytes: 1 << 20,
        }
    }
}

impl DagConfig {
    /// Validate alignment and checked capacity bounds offline.
    pub fn validate(self) -> Result<Self> {
        if self.hbm_bytes < MIN_HBM_BYTES
            || self.hbm_bytes > MAX_HBM_BYTES
            || !self.hbm_bytes.is_multiple_of(PAGE)
        {
            return Err(format!(
                "invalid HBM data capacity {} (must be 4 KiB aligned in {}..={})",
                self.hbm_bytes, MIN_HBM_BYTES, MAX_HBM_BYTES
            )
            .into());
        }
        if self.shared_bytes < MIN_SHARED_BYTES
            || self.shared_bytes > MAX_SHARED_BYTES
            || !self.shared_bytes.is_multiple_of(PAGE)
        {
            return Err(format!(
                "invalid shared HBM capacity {} (must be 4 KiB aligned in {}..={})",
                self.shared_bytes, MIN_SHARED_BYTES, MAX_SHARED_BYTES
            )
            .into());
        }
        let total_hbm = self
            .hbm_bytes
            .checked_add(H6_BYTES)
            .ok_or("HBM capacity overflow")?;
        if total_hbm > HBM_APERTURE_BYTES {
            return Err("HBM capacity exceeds user HBM VA aperture".into());
        }
        self.shared_bytes
            .checked_add(SETUP_PAGES * PAGE)
            .ok_or("shared capacity overflow")?;
        Ok(self)
    }

    #[cfg(test)]
    fn total_hbm_bytes(self) -> Result<u64> {
        self.validate()?;
        Ok(self.hbm_bytes + H6_BYTES)
    }

    fn total_shared_bytes(self) -> Result<u64> {
        self.validate()?;
        Ok(self.shared_bytes + SETUP_PAGES * PAGE)
    }
}

/// Partition `total_bytes` into checked 4 KiB-aligned HBM segment sizes, each
/// at most `max_segment_bytes`.
fn plan_hbm_segments(total_bytes: u64, max_segment_bytes: u64) -> Result<Vec<u64>> {
    if !(MIN_HBM_BYTES..=MAX_HBM_BYTES).contains(&total_bytes) || !total_bytes.is_multiple_of(PAGE)
    {
        return Err(format!(
            "invalid HBM data capacity {total_bytes} (must be 4 KiB aligned in {MIN_HBM_BYTES}..={MAX_HBM_BYTES})"
        )
        .into());
    }
    if !(MIN_HBM_BYTES..=MAX_HBM_BYTES).contains(&max_segment_bytes)
        || !max_segment_bytes.is_multiple_of(PAGE)
    {
        return Err(format!(
            "invalid HBM segment size cap {max_segment_bytes} (must be 4 KiB aligned in {MIN_HBM_BYTES}..={MAX_HBM_BYTES})"
        )
        .into());
    }
    let count = total_bytes.div_ceil(max_segment_bytes);
    let mut segments = Vec::with_capacity(usize::try_from(count).map_err(|_| "too many segments")?);
    let mut remaining = total_bytes;
    while remaining > 0 {
        let seg = remaining.min(max_segment_bytes);
        segments.push(seg);
        remaining -= seg;
    }
    Ok(segments)
}

/// A persistent HBM or SRAM allocation owned by one [`DagSession`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidentBuffer {
    owner_id: u64,
    memory: Memory,
    span: Span,
}

impl ResidentBuffer {
    pub fn memory(self) -> Memory {
        self.memory
    }

    pub fn span(self) -> Span {
        self.span
    }

    pub fn address(self) -> u64 {
        self.span.address()
    }

    pub fn bytes(self) -> u64 {
        self.span.bytes()
    }

    pub fn subspan(self, offset: u64, bytes: u64) -> std::result::Result<Span, crate::arena::Error> {
        self.span.subspan(offset, bytes)
    }
}

/// An authenticated TPC kernel staged into a private 64 KiB-aligned code
/// window owned by one [`DagSession`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StagedKernel {
    owner_id: u64,
    span: Span,
    digest: [u8; 48],
    needs_h6: bool,
}

impl StagedKernel {
    pub fn span(self) -> Span {
        self.span
    }

    pub fn needs_h6(self) -> bool {
        self.needs_h6
    }

    fn binding(self) -> KernelBinding {
        KernelBinding {
            window: self.span,
            digest: self.digest,
            needs_h6: self.needs_h6,
        }
    }
}

/// Per-submission telemetry returned by [`DagSession::run`].
#[derive(Clone, Copy, Debug)]
pub struct RunReport {
    /// Observed private SM2 short SOB values before clearing back to zero.
    pub sobs: [u32; 8],
    /// Compute CG increments consumed by this submission (TX and RX are 0).
    pub compute_increments: u32,
    /// Host doorbell duration (`scal_stream_submit`).
    pub doorbell: Duration,
    /// Host submit-to-drain duration including the final V3 CG check.
    pub submit_to_drain: Duration,
}

/// A compiled, uploaded, readback-verified DAG resident in its owning
/// [`DagSession`]'s shared command pool.
///
/// Deliberately not `Clone` or `Copy`: releasing it via [`DagSession::release`]
/// consumes the handle by value so its command pages can only be reused after
/// synchronous drain and with no lingering reference.
///
/// ```compile_fail
/// use g2cf_exec::runtime::dag::{DagSession, PreparedDag};
/// fn use_after_release(session: &mut DagSession, prog: PreparedDag) {
///     session.release(prog).unwrap();
///     let _ = session.run(&prog);
/// }
/// ```
///
/// ```compile_fail
/// use g2cf_exec::runtime::dag::{DagSession, PreparedDag};
/// fn close_while_borrowed(mut session: DagSession, prog: &PreparedDag) {
///     let _ = session.prepare(|_binder| {
///         session.close().unwrap();
///         Ok(vec![])
///     });
///     let _ = prog;
/// }
/// ```
pub struct PreparedDag {
    owner_id: u64,
    generation: u64,
    slot_id: u64,
    first_page: usize,
    pages: usize,
    h6_table: Option<Span>,
    graph: Dag,
}

impl PreparedDag {
    pub fn increments(&self) -> u32 {
        self.graph.increments()
    }

    pub fn counters(&self) -> [u32; 2] {
        self.graph.counters()
    }

    pub fn command_span(&self) -> Span {
        self.graph.image().0
    }

    pub fn command_pages(&self) -> usize {
        self.pages
    }

    pub fn needs_h6(&self) -> bool {
        self.graph.needs_h6()
    }
}

/// Two-ended allocator over the caller-sized portion of `hbm_shared`.
///
/// Private 64 KiB-aligned kernel code windows grow downward from the top,
/// while 4 KiB command-page slots are allocated first-fit from the bottom and
/// can be returned incrementally via [`Self::release_command_slot`] or bulk
/// reset via [`Self::reset_command_slots`] while the stream is idle.
struct SharedPool {
    backing: Span,
    code_low: u64,
    page_owner: Vec<u64>,
}

impl SharedPool {
    fn new(backing: Span) -> Result<Self> {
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

    fn peek_code(&self) -> Result<(Span, usize)> {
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

    fn commit_code(&mut self, span: Span, new_limit: usize) -> Result<()> {
        let (expected, expected_limit) = self.peek_code()?;
        if span != expected || new_limit != expected_limit {
            return Err("stale kernel code reservation".into());
        }
        self.page_owner.truncate(new_limit);
        self.code_low = span.address();
        Ok(())
    }

    fn find_command_slot(&self, pages: usize) -> Option<(usize, Span)> {
        if pages == 0 || pages > self.page_owner.len() {
            return None;
        }
        let mut run = 0usize;
        for (i, &owner) in self.page_owner.iter().enumerate() {
            if owner == 0 {
                run += 1;
                if run == pages {
                    let first = i + 1 - pages;
                    let span = self
                        .backing
                        .subspan(first as u64 * PAGE, pages as u64 * PAGE)
                        .ok()?;
                    return Some((first, span));
                }
            } else {
                run = 0;
            }
        }
        None
    }

    fn commit_command_slot(&mut self, first: usize, pages: usize, slot_id: u64) -> Result<()> {
        if slot_id == 0 || pages == 0 || first.checked_add(pages).is_none_or(|e| e > self.page_owner.len()) {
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

    fn release_command_slot(&mut self, first: usize, pages: usize, slot_id: u64) -> Result<()> {
        if !self.is_slot_live(first, pages, slot_id) {
            return Err("command slot is not live".into());
        }
        self.page_owner[first..first + pages].fill(0);
        Ok(())
    }

    fn is_slot_live(&self, first: usize, pages: usize, slot_id: u64) -> bool {
        slot_id != 0
            && pages != 0
            && first
                .checked_add(pages)
                .is_some_and(|end| end <= self.page_owner.len())
            && self.page_owner[first..first + pages]
                .iter()
                .all(|&owner| owner == slot_id)
    }

    fn reset_command_slots(&mut self) {
        self.page_owner.fill(0);
    }

    fn free_command_pages(&self) -> usize {
        self.page_owner.iter().filter(|&&o| o == 0).count()
    }

    fn total_command_pages(&self) -> usize {
        self.page_owner.len()
    }
}

/// Checked single- or multi-segment caller HBM data pool.
///
/// Each segment is backed by a verified user-HBM [`Arena`] strictly disjoint
/// from all other segments, from the private H6 extent, from `hbm_shared`, and
/// from SRAM. Persistent allocations are satisfied first-fit across segments
/// using full 64-bit addresses and offsets.
struct HbmPool {
    segments: Vec<Arena>,
    capacity: u64,
}

impl HbmPool {
    fn new(spans: &[Span]) -> Result<Self> {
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

    fn alloc(&mut self, bytes: u64, alignment: u64) -> std::result::Result<Span, crate::arena::Error> {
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

    fn contains(&self, span: Span) -> bool {
        self.segments.iter().any(|s| s.backing().contains(span))
    }

    fn remaining(&self) -> u64 {
        self.segments.iter().map(Arena::remaining).sum()
    }

    fn capacity(&self) -> u64 {
        self.capacity
    }

    fn max_alloc(&self) -> u64 {
        self.segments.iter().map(Arena::remaining).max().unwrap_or(0)
    }

    fn segment_spans(&self) -> Vec<Span> {
        self.segments.iter().map(Arena::backing).collect()
    }
}

/// Pure, hardware-independent ownership and admission state for one
/// [`DagSession`]. Kept separate from SCAL FFI so every invariant can be
/// exhaustively unit-tested offline.
struct ResidentState {
    owner_id: u64,
    h6_reserved: Span,
    h6_verified: Option<VerifiedH6>,
    h6_readback: Span,
    hbm: HbmPool,
    sram_backing: Span,
    sram: Arena,
    data_buffers: Vec<Span>,
    shared: SharedPool,
    staged_kernels: Vec<StagedKernel>,
    generation: u64,
    next_slot_id: u64,
    tainted: bool,
    monitor_config: Vec<(usize, u32)>,
}

impl ResidentState {
    #[cfg(test)]
    fn new(
        global_hbm: Span,
        sram_bytes: u64,
        full_shared: Span,
        pool: &SyncPool,
    ) -> Result<Self> {
        if !global_hbm.address().is_multiple_of(PAGE) {
            return Err("unaligned live SCAL pools".into());
        }
        let h6_reserved = global_hbm.subspan(0, H6_BYTES)?;
        let user_hbm_bytes = global_hbm
            .bytes()
            .checked_sub(H6_BYTES)
            .filter(|&n| n >= MIN_HBM_BYTES)
            .ok_or("global HBM pool too small")?;
        let user_hbm = global_hbm.subspan(H6_BYTES, user_hbm_bytes)?;
        Self::new_segmented(h6_reserved, &[user_hbm], sram_bytes, full_shared, pool)
    }

    fn new_segmented(
        h6_reserved: Span,
        hbm_segments: &[Span],
        sram_bytes: u64,
        full_shared: Span,
        pool: &SyncPool,
    ) -> Result<Self> {
        if h6_reserved.bytes() != H6_BYTES
            || !h6_reserved.address().is_multiple_of(PAGE)
            || !full_shared.address().is_multiple_of(PAGE)
        {
            return Err("unaligned or invalid live SCAL pools".into());
        }
        Arena::hbm(h6_reserved.address(), H6_BYTES)?;
        let hbm = HbmPool::new(hbm_segments)?;
        if hbm
            .capacity()
            .checked_add(H6_BYTES)
            .is_none_or(|total| total > HBM_APERTURE_BYTES)
        {
            return Err("HBM segments plus private H6 exceed user HBM aperture".into());
        }
        let sram_arena = Arena::sram(sram_bytes)?;
        let sram_backing = sram_arena.backing();

        let mut all_regions = Vec::with_capacity(hbm_segments.len() + 3);
        all_regions.push(h6_reserved);
        all_regions.push(full_shared);
        all_regions.push(sram_backing);
        all_regions.extend_from_slice(hbm_segments);
        if !Span::disjoint(&all_regions) {
            return Err("overlapping HBM segments, private H6, shared HBM, or SRAM pools".into());
        }

        // Page 0 of hbm_shared is the private static TPC barrier page used by
        // drain_tpc_setup; page 1 holds the 768-byte H6 register readback.
        let h6_readback = full_shared.subspan(PAGE, READBACK_BYTES)?;
        let user_shared_bytes = full_shared
            .bytes()
            .checked_sub(SETUP_PAGES * PAGE)
            .filter(|&n| n >= MIN_SHARED_BYTES)
            .ok_or("shared HBM pool too small")?;
        let user_shared = full_shared.subspan(SETUP_PAGES * PAGE, user_shared_bytes)?;
        let shared = SharedPool::new(user_shared)?;

        let mon0 = pool.monitor_plan(0, 0, 1, Group::Mme, None)?;
        let mon1 = pool.monitor_plan(1, 0, 1, Group::Mme, None)?;
        if mon0.configuration() != mon1.configuration() {
            return Err("incompatible SM2 monitor configuration".into());
        }

        Ok(Self {
            owner_id: next_owner_id(),
            h6_reserved,
            h6_verified: None,
            h6_readback,
            hbm,
            sram_backing,
            sram: sram_arena,
            data_buffers: Vec::new(),
            shared,
            staged_kernels: Vec::new(),
            generation: 1,
            next_slot_id: 1,
            tainted: false,
            monitor_config: mon0.configuration().to_vec(),
        })
    }

    fn check_healthy(&self) -> Result<()> {
        if self.tainted {
            return Err("DAG session tainted by previous hardware or transfer error".into());
        }
        Ok(())
    }

    fn taint(&mut self) {
        self.tainted = true;
        self.h6_verified = None;
    }

    fn has_h6(&self) -> bool {
        !self.tainted
            && self
                .h6_verified
                .as_ref()
                .is_some_and(|v| v.matches(self.h6_reserved))
    }

    fn admit_h6(&self) -> Result<(&VerifiedH6, Span)> {
        self.check_healthy()?;
        match &self.h6_verified {
            Some(v) if v.matches(self.h6_reserved) => Ok((v, self.h6_reserved)),
            _ => Err("missing or stale H6 installation".into()),
        }
    }

    fn set_verified_h6(&mut self, proof: VerifiedH6) -> Result<()> {
        self.check_healthy()?;
        if self.h6_verified.is_some() {
            return Err("H6 already installed".into());
        }
        if !proof.matches(self.h6_reserved) {
            return Err("H6 verification proof does not match reserved extent".into());
        }
        self.h6_verified = Some(proof);
        Ok(())
    }

    fn alloc_data(&mut self, memory: Memory, bytes: u64, alignment: u64) -> Result<ResidentBuffer> {
        self.check_healthy()?;
        let span = match memory {
            Memory::Hbm => self.hbm.alloc(bytes, alignment)?,
            Memory::Sram => self.sram.persistent(bytes, alignment)?,
        };
        if span.overlaps(self.h6_reserved) {
            return Err("data allocation overlapped private H6 reservation".into());
        }
        self.data_buffers.push(span);
        Ok(ResidentBuffer {
            owner_id: self.owner_id,
            memory,
            span,
        })
    }

    fn check_data_transfer(&self, buf: ResidentBuffer, offset: u64, bytes: u64) -> Result<Span> {
        self.check_healthy()?;
        if buf.owner_id != self.owner_id {
            return Err("foreign resident buffer handle".into());
        }
        let target = buf.span.subspan(offset, bytes)?;
        let in_backing = match buf.memory {
            Memory::Hbm => self.hbm.contains(target),
            Memory::Sram => self.sram_backing.contains(target),
        };
        if !in_backing
            || target.overlaps(self.h6_reserved)
            || !self.data_buffers.contains(&buf.span)
        {
            return Err("transfer outside owned resident data buffer".into());
        }
        Ok(target)
    }

    fn commit_staged_kernel(
        &mut self,
        window: Span,
        new_limit: usize,
        kernel: &Authenticated<'_>,
    ) -> Result<StagedKernel> {
        self.check_healthy()?;
        self.shared.commit_code(window, new_limit)?;
        let staged = StagedKernel {
            owner_id: self.owner_id,
            span: window,
            digest: kernel.digest(),
            needs_h6: kernel.needs_h6(),
        };
        self.staged_kernels.push(staged);
        Ok(staged)
    }

    fn bind_tpc_launch(
        &self,
        staged: StagedKernel,
        kernel: &Authenticated<'_>,
        tensors: &[Tensor],
        scalars: &[u32],
        space: IndexSpace,
        cache: Cache,
    ) -> Result<Launch> {
        self.check_healthy()?;
        if staged.owner_id != self.owner_id || !self.staged_kernels.contains(&staged) {
            return Err("foreign or unstaged TPC kernel handle".into());
        }
        if kernel.digest() != staged.digest || kernel.needs_h6() != staged.needs_h6 {
            return Err("authenticated kernel does not match staged image".into());
        }
        if kernel.needs_h6() {
            self.admit_h6()?;
        }
        for t in tensors {
            if !self.data_buffers.iter().any(|b| b.contains(t.buffer))
                || t.buffer.overlaps(self.h6_reserved)
            {
                return Err("TPC tensor outside owned resident data buffers".into());
            }
        }
        let mut owned = self.data_buffers.clone();
        owned.push(staged.span);
        Ok(kernel.bind(&owned, staged.span, tensors, scalars, space, cache)?)
    }

    fn plan_dag(
        &self,
        nodes: &[Node],
        pool: &SyncPool,
    ) -> Result<(usize, usize, Dag)> {
        self.check_healthy()?;
        let pages = Dag::page_count(nodes)?;
        let (first_page, slot_span) = self
            .shared
            .find_command_slot(pages)
            .ok_or("insufficient free shared HBM command pages")?;

        // Pass only staged kernels actually referenced by TPC nodes in this
        // graph so table-free DAGs work even if an H6 kernel was staged before
        // install_h6, while still failing closed on any referenced H6 kernel.
        let mut used_kernels: Vec<KernelBinding> = Vec::new();
        for node in nodes {
            if let Operation::Tpc(t) = &node.op {
                if let Some(&staged) = self
                    .staged_kernels
                    .iter()
                    .find(|k| k.span == t.code && k.digest == t.digest)
                {
                    if !used_kernels.iter().any(|k| k.window == staged.span) {
                        used_kernels.push(staged.binding());
                    }
                }
            }
        }

        let h6 = self
            .h6_verified
            .as_ref()
            .filter(|v| v.matches(self.h6_reserved))
            .map(|v| (v, self.h6_reserved));

        let graph = Dag::new_with_h6(
            nodes,
            &self.data_buffers,
            slot_span,
            &used_kernels,
            pool,
            h6,
        )?;
        if graph.image().0 != slot_span {
            return Err("DAG command page count mismatch".into());
        }
        if graph.configuration() != self.monitor_config {
            return Err("DAG monitor configuration mismatch".into());
        }
        Ok((first_page, pages, graph))
    }

    fn commit_prepared(
        &mut self,
        first_page: usize,
        pages: usize,
        graph: Dag,
    ) -> Result<PreparedDag> {
        self.check_healthy()?;
        let slot_id = self.next_slot_id;
        self.next_slot_id = self
            .next_slot_id
            .checked_add(1)
            .ok_or("slot id overflow")?;
        self.shared.commit_command_slot(first_page, pages, slot_id)?;
        let h6_table = graph.needs_h6().then_some(self.h6_reserved);
        Ok(PreparedDag {
            owner_id: self.owner_id,
            generation: self.generation,
            slot_id,
            first_page,
            pages,
            h6_table,
            graph,
        })
    }

    fn validate_prepared(&self, program: &PreparedDag) -> Result<()> {
        self.check_healthy()?;
        if program.owner_id != self.owner_id {
            return Err("foreign PreparedDag handle".into());
        }
        if program.generation != self.generation {
            return Err("stale PreparedDag from prior command-pool generation".into());
        }
        if !self
            .shared
            .is_slot_live(program.first_page, program.pages, program.slot_id)
        {
            return Err("released or invalid PreparedDag command slot".into());
        }
        if program.graph.needs_h6() {
            let (_, table) = self.admit_h6()?;
            if program.h6_table != Some(table) {
                return Err("stale H6 table binding on PreparedDag".into());
            }
        }
        Ok(())
    }

    fn release_prepared(&mut self, program: PreparedDag) -> Result<()> {
        self.check_healthy()?;
        if program.owner_id != self.owner_id {
            return Err("foreign PreparedDag handle".into());
        }
        if program.generation != self.generation {
            return Err("stale PreparedDag from prior command-pool generation".into());
        }
        self.shared
            .release_command_slot(program.first_page, program.pages, program.slot_id)
    }

    fn reset_programs(&mut self) -> Result<()> {
        self.check_healthy()?;
        self.generation = self
            .generation
            .checked_add(1)
            .ok_or("program generation overflow")?;
        self.shared.reset_command_slots();
        Ok(())
    }
}

/// Checked helper passed into [`DagSession::prepare`] closures to bind staged
/// TPC kernels (including H6-requiring lookup kernels when verified H6 is
/// installed on the owning session).
pub struct DagBinder<'a> {
    state: &'a ResidentState,
}

impl DagBinder<'_> {
    /// True if the owning session currently holds a live verified H6
    /// installation.
    pub fn has_h6(&self) -> bool {
        self.state.has_h6()
    }

    /// Construct a checked TPC [`Launch`] bound to a kernel staged on this
    /// session and tensors within this session's resident data buffers.
    ///
    /// Fails closed if `kernel.needs_h6()` and the owning session does not
    /// hold a live verified H6 installation.
    pub fn tpc_launch(
        &self,
        staged: StagedKernel,
        kernel: &Authenticated<'_>,
        tensors: &[Tensor],
        scalars: &[u32],
        space: IndexSpace,
        cache: Cache,
    ) -> Result<Launch> {
        self.state
            .bind_tpc_launch(staged, kernel, tensors, scalars, space, cache)
    }
}

/// Exclusive, persistent stock-SCAL 1.24.2 owner for repeated mixed MME + TPC
/// DAG execution over caller-sized resident HBM (>32 MiB) and 48 MiB SRAM
/// allocations, with optional owner-scoped verified H6 table installation.
///
/// Every submission drains synchronously while holding `&mut self`, so no
/// concurrent mutation, command-page reuse, H6 reinstall, or session teardown
/// can occur while work is in flight on the device.
pub struct DagSession {
    session: Session,
    sync: Resources,
    state: ResidentState,
}

impl DagSession {
    /// Acquire an exclusive stock-SCAL 1.24.2 context (`full-sram.json`) with
    /// caller-selected HBM data and shared command/code capacities.
    ///
    /// Always starts cold without H6 installed, even if SCAL recycles virtual
    /// addresses from a previous session. Requests exceeding the card's actual
    /// free `global_hbm` pool fail closed cleanly before allocating.
    pub fn open(config: DagConfig) -> Result<Self> {
        Self::open_inner(config, None)
    }

    /// Acquire an exclusive stock-SCAL 1.24.2 context with `config.hbm_bytes`
    /// partitioned across checked 4 KiB-aligned SCAL segments, each at most
    /// `max_segment_bytes`.
    ///
    /// Private H6 storage and shared command/code pages remain strictly
    /// isolated from all caller segments.
    pub fn open_segmented(config: DagConfig, max_segment_bytes: u64) -> Result<Self> {
        config.validate()?;
        let plan = plan_hbm_segments(config.hbm_bytes, max_segment_bytes)?;
        Self::open_inner(config, Some(&plan))
    }

    fn open_inner(config: DagConfig, segment_plan: Option<&[u64]>) -> Result<Self> {
        config.validate()?;
        let total_shared = config.total_shared_bytes()?;
        let (session, h6_span, user_segments) =
            Session::acquire_dag(H6_BYTES, config.hbm_bytes, total_shared, segment_plan)?;
        let shared = session.shared_span()?;
        let sync = Resources::discover(&session.dev)?;
        if sync.all_counters() != [0; 8] {
            return Err("private DAG counters already in use".into());
        }
        let state = ResidentState::new_segmented(
            h6_span,
            &user_segments,
            session.sram.bytes(),
            shared,
            &sync.pool,
        )?;
        sync.configure(&session.dev.api, &state.monitor_config)?;
        Ok(Self {
            session,
            sync,
            state,
        })
    }

    /// Install verified Gaudi 2 H6 lookup coefficients once on this session.
    ///
    /// Uploads to the session's private 4 KiB-aligned HBM extent, verifies
    /// upload by readback, programs and reads back all 192 primary LUT base
    /// register words across all 24 compute TPCs behind a 24-engine barrier,
    /// and resets the private sync counters back to zero.
    pub fn install_h6(&mut self, data: &Coefficients<'_>) -> Result<()> {
        self.state.check_healthy()?;
        if self.state.h6_verified.is_some() {
            return Err("H6 already installed".into());
        }
        if self.sync.all_counters() != [0; 8] {
            return Err("private DAG counters not zero before H6 install".into());
        }
        let result = self.session.install_h6(
            self.state.h6_reserved,
            self.state.h6_readback,
            data,
            true,
        );
        match result {
            Ok(proof) => self.state.set_verified_h6(proof),
            Err(e) => {
                self.state.taint();
                Err(e)
            }
        }
    }

    /// True if this session holds a live verified H6 installation.
    pub fn has_h6(&self) -> bool {
        self.state.has_h6()
    }

    /// Allocate a persistent 128-byte aligned resident buffer in global HBM.
    pub fn alloc_hbm(&mut self, bytes: u64) -> Result<ResidentBuffer> {
        self.state.alloc_data(Memory::Hbm, bytes, CACHE_LINE)
    }

    /// Allocate a persistent resident buffer in global HBM with custom
    /// power-of-two alignment (>= 128 bytes).
    pub fn alloc_hbm_aligned(&mut self, bytes: u64, alignment: u64) -> Result<ResidentBuffer> {
        self.state.alloc_data(Memory::Hbm, bytes, alignment)
    }

    /// Allocate a persistent 128-byte aligned resident buffer in the 48 MiB SRAM arena.
    pub fn alloc_sram(&mut self, bytes: u64) -> Result<ResidentBuffer> {
        self.state.alloc_data(Memory::Sram, bytes, CACHE_LINE)
    }

    /// Allocate a persistent resident buffer in SRAM with custom power-of-two
    /// alignment (>= 128 bytes).
    pub fn alloc_sram_aligned(&mut self, bytes: u64, alignment: u64) -> Result<ResidentBuffer> {
        self.state.alloc_data(Memory::Sram, bytes, alignment)
    }

    /// Remaining unallocated bytes across all caller global HBM segments.
    pub fn hbm_remaining(&self) -> u64 {
        self.state.hbm.remaining()
    }

    /// Total caller-accessible global HBM capacity across all segments.
    pub fn hbm_capacity(&self) -> u64 {
        self.state.hbm.capacity()
    }

    /// Largest single contiguous HBM allocation currently satisfiable across
    /// all caller HBM segments.
    pub fn hbm_max_alloc(&self) -> u64 {
        self.state.hbm.max_alloc()
    }

    /// Backing spans of the live caller global HBM segments (strictly
    /// excluding private H6 and shared command/code reservations).
    pub fn hbm_segments(&self) -> Vec<Span> {
        self.state.hbm.segment_spans()
    }

    /// Remaining unallocated bytes in the 48 MiB SRAM arena.
    pub fn sram_remaining(&self) -> u64 {
        self.state.sram.remaining()
    }

    /// Free 4 KiB command pages currently available in the shared HBM pool.
    pub fn free_command_pages(&self) -> usize {
        self.state.shared.free_command_pages()
    }

    /// Total 4 KiB command pages currently available in the command region
    /// (excluding private setup pages and staged kernel code windows).
    pub fn total_command_pages(&self) -> usize {
        self.state.shared.total_command_pages()
    }

    /// Upload, readback-verify, and pin an authenticated TPC kernel into a
    /// private 64 KiB-aligned code window in shared HBM.
    pub fn stage_kernel(&mut self, kernel: &Authenticated<'_>) -> Result<StagedKernel> {
        self.state.check_healthy()?;
        let (window, new_limit) = self.state.shared.peek_code()?;
        let image = kernel.image();
        let transfer = (|| -> Result<()> {
            self.session.upload(window, &image)?;
            if self.session.download(window)? != image {
                return Err("TPC kernel code readback mismatch".into());
            }
            Ok(())
        })();
        if let Err(e) = transfer {
            self.state.taint();
            return Err(e);
        }
        self.state.commit_staged_kernel(window, new_limit, kernel)
    }

    /// Upload initial bytes into an entire owned resident data buffer.
    pub fn upload(&mut self, dst: ResidentBuffer, bytes: &[u8]) -> Result<()> {
        self.upload_range(dst, 0, bytes)
    }

    /// Upload bytes into a checked subrange of an owned resident data buffer.
    pub fn upload_range(&mut self, dst: ResidentBuffer, offset: u64, bytes: &[u8]) -> Result<()> {
        let target = self
            .state
            .check_data_transfer(dst, offset, bytes.len() as u64)?;
        let result = self.session.upload(target, bytes);
        if result.is_err() {
            self.state.taint();
        }
        result
    }

    /// Selectively download an entire owned resident data buffer after drain.
    pub fn download(&mut self, src: ResidentBuffer) -> Result<Vec<u8>> {
        self.download_range(src, 0, src.bytes())
    }

    /// Selectively download a checked subrange of an owned resident data
    /// buffer after drain.
    pub fn download_range(&mut self, src: ResidentBuffer, offset: u64, bytes: u64) -> Result<Vec<u8>> {
        let target = self.state.check_data_transfer(src, offset, bytes)?;
        let result = self.session.download(target);
        if result.is_err() {
            self.state.taint();
        }
        result
    }

    /// Validate, compile, upload, and readback-verify a DAG into a fresh
    /// non-overlapping command-page slot in shared HBM.
    ///
    /// Multiple prepared DAGs may coexist simultaneously and reference the
    /// same resident HBM and SRAM buffers.
    pub fn prepare(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.state.check_healthy()?;
        let nodes = {
            let binder = DagBinder { state: &self.state };
            bind(&binder)?
        };
        let (first_page, pages, graph) = self.state.plan_dag(&nodes, &self.sync.pool)?;
        // Verify CCB encoding and CG depth fit before any command-page DMA.
        self.session.dag_ccb(&graph)?;
        let (span, image) = graph.image();
        let stage = (|| -> Result<()> {
            self.session.upload(span, image)?;
            if self.session.download(span)? != image {
                return Err("DAG command page readback mismatch".into());
            }
            Ok(())
        })();
        if let Err(e) = stage {
            self.state.taint();
            return Err(e);
        }
        self.state.commit_prepared(first_page, pages, graph)
    }

    /// Re-read a prepared DAG's command pages from device memory and verify
    /// they remain byte-for-byte identical.
    pub fn verify_program(&mut self, program: &PreparedDag) -> Result<()> {
        self.state.validate_prepared(program)?;
        let (span, image) = program.graph.image();
        let data = match self.session.download(span) {
            Ok(d) => d,
            Err(e) => {
                self.state.taint();
                return Err(e);
            }
        };
        if data != image {
            self.state.taint();
            return Err("DAG command image changed after execution".into());
        }
        Ok(())
    }

    /// Execute a prepared DAG in a single compute publication with zero data
    /// uploads or downloads, wait synchronously for exact V3 CG drain, verify
    /// all eight private SM2 SOBs, and reset the two used SOBs to zero.
    pub fn run(&mut self, program: &PreparedDag) -> Result<RunReport> {
        self.state.validate_prepared(program)?;
        if self.sync.all_counters() != [0; 8] {
            return Err("private DAG counters not zero before submission".into());
        }
        let ccb = self.session.dag_ccb(&program.graph)?;
        let increments = program.graph.increments();
        let timing = match self.session.compute.submit(&self.session.dev, ccb, increments) {
            Ok(t) => t,
            Err(e) => {
                self.state.taint();
                return Err(e);
            }
        };
        let sobs = self.sync.all_counters();
        let mut expected = [0u32; 8];
        expected[..2].copy_from_slice(&program.graph.counters());
        if sobs != expected {
            self.state.taint();
            return Err(format!("DAG SOBs {sobs:?}, expected {expected:?}").into());
        }
        if let Err(e) = self.sync.clear_pair(&self.session.dev.api) {
            self.state.taint();
            return Err(e);
        }
        Ok(RunReport {
            sobs,
            compute_increments: increments,
            doorbell: timing.doorbell,
            submit_to_drain: timing.drained,
        })
    }

    /// Consume a [`PreparedDag`] while idle and return its command pages to
    /// the shared pool for checked reuse by future [`Self::prepare`] calls.
    pub fn release(&mut self, program: PreparedDag) -> Result<()> {
        self.state.release_prepared(program)
    }

    /// Advance the command-pool generation while idle and reclaim all command
    /// pages. Any previously prepared [`PreparedDag`] handles from earlier
    /// generations fail closed on subsequent use.
    pub fn reset_programs(&mut self) -> Result<()> {
        self.state.reset_programs()
    }

    /// Cumulative `[compute, tx, rx]` completion group counters for this owner.
    pub fn completions(&self) -> [u64; 3] {
        self.session.counts()
    }

    /// Current compute stream CCB byte producer index (wraps modulo `u32::MAX + 1`).
    pub fn compute_pi(&self) -> u32 {
        self.session.compute.info.current_pi
    }

    /// Close the exclusive SCAL context and release all device mappings.
    pub fn close(mut self) -> Result<()> {
        self.session.dev.close()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        kernel::Kernel,
        packets::{Ccb, Completion, dag::Operation},
        tpc::{BF16_ADD, Element, KernelSpec, Operand},
    };
    use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Gemm};
    use g2cf_proto::crypto::sha384;

    const HBM_BASE: u64 = 0x1001_6000_0000_0000;
    const SHARED_BASE: u64 = 0x1001_6000_5000_0000;
    const SM_BASE: u64 = 0x1000_007f_fc50_0000;
    const CG: Completion = Completion {
        index: 1,
        tdr: true,
        force_order_inc: 1,
    };

    fn sync_pool() -> SyncPool {
        SyncPool::new(SM_BASE, 512, 8, 640, 24).unwrap()
    }

    fn make_state(hbm_bytes: u64, shared_bytes: u64) -> ResidentState {
        let cfg = DagConfig {
            hbm_bytes,
            shared_bytes,
        };
        let global = Arena::hbm(HBM_BASE, cfg.total_hbm_bytes().unwrap())
            .unwrap()
            .backing();
        let shared = Arena::hbm(SHARED_BASE, cfg.total_shared_bytes().unwrap())
            .unwrap()
            .backing();
        ResidentState::new(global, SRAM_BYTES, shared, &sync_pool()).unwrap()
    }

    fn fake_verified_h6(table: Span) -> VerifiedH6 {
        use crate::packets::h6::H6Plan;
        let ids = std::array::from_fn(|i| i as u32 + 6);
        let plan = H6Plan::new(table, ids).unwrap();
        let one: Vec<u8> = [0xb8000u64, 0x9c000, 0x68000, 0]
            .into_iter()
            .flat_map(|off| (table.address() + off).to_le_bytes())
            .collect();
        plan.verify(&one.repeat(24)).unwrap()
    }

    fn table_free_kernel() -> Authenticated<'static> {
        static TEXT: [u8; 32] = [0; 32];
        let mut spec = BF16_ADD;
        spec.text_sha384 = sha384(&TEXT);
        spec.authenticate(Kernel::binary(&TEXT).unwrap()).unwrap()
    }

    fn lookup_kernel() -> Authenticated<'static> {
        // Contains GET_LUT_ENTRY_AND_INTERVAL_START in vector slot (0x2f << 45).
        static TEXT: [u8; 32] = {
            let lo = (0x2fu128 << 45).to_le_bytes();
            let mut out = [0u8; 32];
            let mut i = 0;
            while i < 16 {
                out[i] = lo[i];
                i += 1;
            }
            out
        };
        let spec = KernelSpec {
            text_sha384: sha384(&TEXT),
            operands: &[Operand::Input(Element::F32), Operand::Output(Element::F32)],
            scalar_words: 0,
            validate: |tensors, _, space| {
                if space.grid != [1, 24, 1, 1, 1] || space.box_size != [1; 5] {
                    return Err(crate::packets::PacketError::Job);
                }
                for t in tensors {
                    if *t != Tensor::dense(t.buffer, &[64, 24])? {
                        return Err(crate::packets::PacketError::Job);
                    }
                }
                Ok(())
            },
        };
        let k = spec.authenticate(Kernel::binary(&TEXT).unwrap()).unwrap();
        assert!(k.needs_h6());
        k
    }

    fn stage_offline(state: &mut ResidentState, k: &Authenticated<'_>) -> StagedKernel {
        let (window, limit) = state.shared.peek_code().unwrap();
        state.commit_staged_kernel(window, limit, k).unwrap()
    }

    fn prepare_offline(state: &mut ResidentState, nodes: &[Node]) -> Result<PreparedDag> {
        let (first, pages, graph) = state.plan_dag(nodes, &sync_pool())?;
        state.commit_prepared(first, pages, graph)
    }

    #[test]
    fn config_bounds_accept_large_hbm_and_reject_invalid() {
        assert!(DagConfig::default().validate().is_ok());
        assert!(
            DagConfig {
                hbm_bytes: 64 << 20,
                shared_bytes: 2 << 20,
            }
            .validate()
            .is_ok()
        );
        assert!(
            DagConfig {
                hbm_bytes: 70_340_165_632, // >70,340,165,120 B, 4 KiB aligned
                shared_bytes: 1 << 20,
            }
            .validate()
            .is_ok()
        );
        assert!(
            DagConfig {
                hbm_bytes: 72 << 30,
                shared_bytes: 1 << 20,
            }
            .validate()
            .is_ok()
        );
        assert!(
            DagConfig {
                hbm_bytes: MAX_HBM_BYTES,
                shared_bytes: MAX_SHARED_BYTES,
            }
            .validate()
            .is_ok()
        );
        for bad in [
            DagConfig {
                hbm_bytes: 0,
                shared_bytes: MIN_SHARED_BYTES,
            },
            DagConfig {
                hbm_bytes: MIN_HBM_BYTES - PAGE,
                shared_bytes: MIN_SHARED_BYTES,
            },
            DagConfig {
                hbm_bytes: MAX_HBM_BYTES + PAGE,
                shared_bytes: MIN_SHARED_BYTES,
            },
            DagConfig {
                hbm_bytes: u64::MAX,
                shared_bytes: MIN_SHARED_BYTES,
            },
            DagConfig {
                hbm_bytes: 70_340_165_120, // 128 B aligned, not 4 KiB aligned
                shared_bytes: MIN_SHARED_BYTES,
            },
            DagConfig {
                hbm_bytes: (64 << 20) + 128,
                shared_bytes: MIN_SHARED_BYTES,
            },
            DagConfig {
                hbm_bytes: 64 << 20,
                shared_bytes: MIN_SHARED_BYTES - PAGE,
            },
            DagConfig {
                hbm_bytes: 64 << 20,
                shared_bytes: MAX_SHARED_BYTES + PAGE,
            },
            DagConfig {
                hbm_bytes: 64 << 20,
                shared_bytes: (1 << 20) + 512,
            },
        ] {
            assert!(bad.validate().is_err(), "{bad:?}");
        }
    }

    #[test]
    fn large_resident_allocations_exceed_32_mib_and_protect_private_h6() {
        let mut state = make_state(64 << 20, 1 << 20);
        let hbm_base = state.hbm.segment_spans()[0].address();
        let big_a = state.alloc_data(Memory::Hbm, 24 << 20, CACHE_LINE).unwrap();
        let big_b = state.alloc_data(Memory::Hbm, 24 << 20, CACHE_LINE).unwrap();
        assert!(big_b.address() - hbm_base >= 24 << 20);
        assert!(big_b.address() + big_b.bytes() - hbm_base == 48 << 20);
        assert!(!big_a.span().overlaps(state.h6_reserved));
        assert!(!big_b.span().overlaps(state.h6_reserved));
        assert!(state.alloc_data(Memory::Hbm, 20 << 20, CACHE_LINE).is_err());

        // Transfer bounds checks & private H6 isolation.
        assert!(state.check_data_transfer(big_a, 0, big_a.bytes()).is_ok());
        assert!(state.check_data_transfer(big_a, 4096, 8192).is_ok());
        assert!(state.check_data_transfer(big_a, big_a.bytes(), 1).is_err());
        assert!(state.check_data_transfer(big_a, 0, 0).is_err());

        // Full 48 MiB SRAM arena works alongside >32 MiB HBM.
        let sram_buf = state.alloc_data(Memory::Sram, 32 << 20, 4096).unwrap();
        assert_eq!(sram_buf.memory(), Memory::Sram);
        assert_eq!(state.sram.remaining(), SRAM_BYTES - (32 << 20));
    }

    #[test]
    fn h6_admission_fails_closed_when_missing_stale_or_foreign_and_admits_mixed_dag_when_verified() {
        let mut state = make_state(4 << 20, 1 << 20);
        let add_k = table_free_kernel();
        let h6_k = lookup_kernel();
        let staged_add = stage_offline(&mut state, &add_k);
        let staged_h6 = stage_offline(&mut state, &h6_k);

        let a = state.alloc_data(Memory::Hbm, 8192, CACHE_LINE).unwrap();
        let b = state.alloc_data(Memory::Hbm, 8192, CACHE_LINE).unwrap();
        let x_bf16 = state.alloc_data(Memory::Sram, 8192, CACHE_LINE).unwrap();
        let y_bf16 = state.alloc_data(Memory::Sram, 8192, CACHE_LINE).unwrap();
        let x_f32 = state.alloc_data(Memory::Sram, 6144, CACHE_LINE).unwrap();
        let y_f32 = state.alloc_data(Memory::Sram, 6144, CACHE_LINE).unwrap();
        let a_24 = state.alloc_data(Memory::Hbm, 24 * 64 * 2, CACHE_LINE).unwrap();

        let add_space = IndexSpace {
            base: [0; 5],
            grid: [1, 32, 1, 1, 1],
            box_size: [1, 2, 1, 1, 1],
            first_tpc: 0,
        };
        let h6_space = IndexSpace {
            base: [0; 5],
            grid: [1, 24, 1, 1, 1],
            box_size: [1; 5],
            first_tpc: 0,
        };

        // 1. Table-free DAG succeeds WITHOUT H6 installed, even after staging an H6 kernel!
        assert!(!state.has_h6());
        let add_launch = state
            .bind_tpc_launch(
                staged_add,
                &add_k,
                &[
                    Tensor::dense(x_bf16.span(), &[128, 32]).unwrap(),
                    Tensor::dense(y_bf16.span(), &[128, 32]).unwrap(),
                ],
                &[0x4000],
                add_space,
                Cache::Prefetch,
            )
            .unwrap();
        assert!(!add_launch.needs_h6());
        assert!(!add_launch.small_vlm());
        let add_cfg = add_launch
            .program()
            .windows(2)
            .find(|w| w[1] == 0x81bb_1400)
            .unwrap()[0];
        assert_eq!(add_cfg, 0x0106_2006);
        let tf_nodes = vec![
            Node {
                op: Operation::Gemm(
                    Gemm::bf16(
                        64,
                        64,
                        64,
                        Bf16Matrix::new(a.address(), a.bytes(), 64),
                        Bf16Matrix::new(b.address(), b.bytes(), 64),
                        Bf16Matrix::new(x_bf16.address(), x_bf16.bytes(), 64),
                    )
                    .unwrap(),
                ),
                after: vec![],
            },
            Node {
                op: Operation::Tpc(add_launch),
                after: vec![0],
            },
        ];
        let prog_tf = prepare_offline(&mut state, &tf_nodes).unwrap();
        assert!(!prog_tf.needs_h6());
        state.validate_prepared(&prog_tf).unwrap();

        // 2. H6-requiring TPC bind fails closed before H6 installation.
        let h6_tensors = [
            Tensor::dense(x_f32.span(), &[64, 24]).unwrap(),
            Tensor::dense(y_f32.span(), &[64, 24]).unwrap(),
        ];
        assert!(
            state
                .bind_tpc_launch(staged_h6, &h6_k, &h6_tensors, &[], h6_space, Cache::Prefetch)
                .is_err()
        );

        // 3. Mismatched H6 proof (for wrong VA) is rejected.
        let wrong_span = state.hbm.segment_spans()[0].subspan(0, H6_BYTES).unwrap();
        assert!(state.set_verified_h6(fake_verified_h6(wrong_span)).is_err());
        assert!(!state.has_h6());

        // 4. Verified H6 proof for reserved span enables mixed MME -> H6-TPC DAG!
        state
            .set_verified_h6(fake_verified_h6(state.h6_reserved))
            .unwrap();
        assert!(state.has_h6());
        // Second install is rejected.
        assert!(
            state
                .set_verified_h6(fake_verified_h6(state.h6_reserved))
                .is_err()
        );

        let h6_launch = state
            .bind_tpc_launch(staged_h6, &h6_k, &h6_tensors, &[], h6_space, Cache::Prefetch)
            .unwrap();
        assert!(h6_launch.needs_h6());
        assert!(h6_launch.small_vlm());
        let h6_warm = state
            .bind_tpc_launch(staged_h6, &h6_k, &h6_tensors, &[], h6_space, Cache::Resident)
            .unwrap();
        for launch in [&h6_launch, &h6_warm] {
            assert!(launch.small_vlm());
            let cfg = launch
                .program()
                .windows(2)
                .find(|w| w[1] == 0x81bb_1400)
                .unwrap()[0];
            assert_eq!(cfg, 0x0106_2003);
        }
        let mixed_nodes = vec![
            Node {
                op: Operation::Fp32(
                    Fp32Gemm::new(
                        24,
                        64,
                        64,
                        BLayout::Kn,
                        Bf16Matrix::new(a_24.address(), a_24.bytes(), 64),
                        Bf16Matrix::new(b.address(), b.bytes(), 64),
                        Fp32Matrix::new(x_f32.address(), x_f32.bytes(), 64),
                    )
                    .unwrap(),
                ),
                after: vec![],
            },
            Node {
                op: Operation::Tpc(h6_launch),
                after: vec![0],
            },
        ];
        let prog_mixed = prepare_offline(&mut state, &mixed_nodes).unwrap();
        assert!(prog_mixed.needs_h6());
        // Both table-free and mixed programs coexist in disjoint command slots.
        assert!(!prog_tf.command_span().overlaps(prog_mixed.command_span()));
        state.validate_prepared(&prog_tf).unwrap();
        state.validate_prepared(&prog_mixed).unwrap();

        // 5. Fresh session on exact same recycled VAs starts without H6 and rejects foreign handles.
        let fresh = make_state(4 << 20, 1 << 20);
        assert!(!fresh.has_h6());
        assert!(fresh.validate_prepared(&prog_mixed).is_err());
        assert!(fresh.validate_prepared(&prog_tf).is_err());
        assert!(fresh.check_data_transfer(a, 0, a.bytes()).is_err());

        // 6. Tainting invalidates both H6 and all prepared programs.
        state.taint();
        assert!(!state.has_h6());
        assert!(state.validate_prepared(&prog_mixed).is_err());
        assert!(state.validate_prepared(&prog_tf).is_err());
    }

    #[test]
    fn command_page_reuse_release_reset_and_ccb_cg_rollover() {
        // Tight 256 KiB shared pool = 64 command pages total.
        let mut state = make_state(4 << 20, MIN_SHARED_BYTES);
        assert_eq!(state.shared.total_command_pages(), 64);

        let a = state.alloc_data(Memory::Hbm, 8192, CACHE_LINE).unwrap();
        let b = state.alloc_data(Memory::Hbm, 8192, CACHE_LINE).unwrap();
        let c1 = state.alloc_data(Memory::Sram, 8192, CACHE_LINE).unwrap();
        let c2 = state.alloc_data(Memory::Sram, 8192, CACHE_LINE).unwrap();

        let make_chain = |out: ResidentBuffer, depth: usize| -> Vec<Node> {
            let mut nodes = Vec::with_capacity(depth);
            for i in 0..depth {
                let dst = if i % 2 == 0 { out } else { c2 };
                // Use distinct outputs for single-assignment: just 1-node or 2-node MME chain.
                nodes.push(Node {
                    op: Operation::Gemm(
                        Gemm::bf16(
                            64,
                            64,
                            64,
                            Bf16Matrix::new(a.address(), a.bytes(), 64),
                            Bf16Matrix::new(b.address(), b.bytes(), 64),
                            Bf16Matrix::new(dst.address(), dst.bytes(), 64),
                        )
                        .unwrap(),
                    ),
                    after: if i == 0 { vec![] } else { vec![i - 1] },
                });
            }
            nodes
        };

        // Each 2-node MME chain consumes 4 command pages (2 * (1 tile + 1 signal)).
        let prog_a = prepare_offline(&mut state, &make_chain(c1, 2)).unwrap();
        let prog_b = prepare_offline(&mut state, &make_chain(c1, 1)).unwrap();
        assert_eq!(prog_a.command_pages(), 4);
        assert_eq!(prog_b.command_pages(), 2);
        assert!(!prog_a.command_span().overlaps(prog_b.command_span()));
        let slot_a_addr = prog_a.command_span().address();
        assert_eq!(state.shared.free_command_pages(), 58);

        // Release prog_a and prepare prog_c (4 pages) -> reuses prog_a's exact pages!
        state.release_prepared(prog_a).unwrap();
        assert_eq!(state.shared.free_command_pages(), 62);
        let prog_c = prepare_offline(&mut state, &make_chain(c1, 2)).unwrap();
        assert_eq!(prog_c.command_span().address(), slot_a_addr);
        assert!(!prog_c.command_span().overlaps(prog_b.command_span()));

        // Stage a kernel after preparing programs -> takes 64 KiB from top cleanly.
        let k = table_free_kernel();
        let staged = stage_offline(&mut state, &k);
        assert!(!staged.span().overlaps(prog_b.command_span()));
        assert!(!staged.span().overlaps(prog_c.command_span()));

        // Bulk reset_programs bumps generation and invalidates old handles.
        state.reset_programs().unwrap();
        assert!(state.validate_prepared(&prog_b).is_err());
        assert!(state.validate_prepared(&prog_c).is_err());
        assert!(state.release_prepared(prog_b).is_err());
        assert_eq!(
            state.shared.free_command_pages(),
            state.shared.total_command_pages()
        );

        // Simulate >128 CG increments AND >64 KiB CCB ring wraparound across alternating runs.
        let p1 = prepare_offline(&mut state, &make_chain(c1, 2)).unwrap(); // 4 increments
        let p2 = prepare_offline(&mut state, &make_chain(c1, 1)).unwrap(); // 2 increments
        let mut pi = 0u32;
        let mut cg_total = 0u64;
        let mut wrapped_ring = false;
        for step in 0..400 {
            let p = if step % 2 == 0 { &p1 } else { &p2 };
            state.validate_prepared(p).unwrap();
            let ccb = p
                .graph
                .enqueue(Ccb::new(pi, 256, 4).unwrap(), 1, CG, [4, 24], 128)
                .unwrap();
            let words = ccb.finish().unwrap();
            let bytes = (words.len() * 4) as u32;
            let next_pi = pi.wrapping_add(bytes);
            if next_pi / 65536 > pi / 65536 {
                wrapped_ring = true;
            }
            pi = next_pi;
            cg_total += u64::from(p.increments());
        }
        assert!(cg_total > 128 * 8, "expected >1024 CG increments, got {cg_total}");
        assert!(wrapped_ring, "expected 64 KiB CCB ring wraparound, pi={pi}");
    }

    #[test]
    fn shared_pool_exhaustion_and_code_vs_command_boundary() {
        // 256 KiB shared pool = 64 pages total.
        let mut state = make_state(4 << 20, MIN_SHARED_BYTES);
        let a = state.alloc_data(Memory::Hbm, 8192, CACHE_LINE).unwrap();
        let b = state.alloc_data(Memory::Hbm, 8192, CACHE_LINE).unwrap();
        let c = state.alloc_data(Memory::Sram, 8192, CACHE_LINE).unwrap();
        let one_node = vec![Node {
            op: Operation::Gemm(
                Gemm::bf16(
                    64,
                    64,
                    64,
                    Bf16Matrix::new(a.address(), a.bytes(), 64),
                    Bf16Matrix::new(b.address(), b.bytes(), 64),
                    Bf16Matrix::new(c.address(), c.bytes(), 64),
                )
                .unwrap(),
            ),
            after: vec![],
        }];

        // Fill all 64 command pages with 32 two-page prepared DAGs.
        let mut progs = Vec::new();
        for _ in 0..32 {
            progs.push(prepare_offline(&mut state, &one_node).unwrap());
        }
        assert_eq!(state.shared.free_command_pages(), 0);
        // 33rd prepare fails cleanly without tainting the session.
        assert!(prepare_offline(&mut state, &one_node).is_err());
        // Staging a kernel while top pages are occupied fails closed.
        assert!(state.shared.peek_code().is_err());

        // Releasing the top 9 programs frees enough top pages for a 64 KiB-aligned code window.
        for _ in 0..10 {
            state.release_prepared(progs.pop().unwrap()).unwrap();
        }
        let k = table_free_kernel();
        let staged = stage_offline(&mut state, &k);
        assert!(progs.iter().all(|p| !p.command_span().overlaps(staged.span())));
        // All remaining programs stay valid.
        for p in &progs {
            state.validate_prepared(p).unwrap();
        }
    }

    #[test]
    fn plan_hbm_segments_splits_and_rejects_invalid() {
        assert_eq!(
            plan_hbm_segments(72 << 30, 24 << 30).unwrap(),
            vec![24 << 30, 24 << 30, 24 << 30]
        );
        assert_eq!(
            plan_hbm_segments(72 << 30, 32 << 30).unwrap(),
            vec![32 << 30, 32 << 30, 8 << 30]
        );
        let exact = 70_340_165_632u64;
        let parts = plan_hbm_segments(exact, 32 << 30).unwrap();
        assert_eq!(parts.len(), 3);
        assert_eq!(parts.iter().sum::<u64>(), exact);
        assert!(parts.iter().all(|&p| p >= PAGE && p.is_multiple_of(PAGE)));
        assert_eq!(plan_hbm_segments(64 << 20, 32 << 30).unwrap(), vec![64 << 20]);

        for (total, cap) in [
            (0, 32 << 30),
            (MIN_HBM_BYTES - PAGE, 32 << 30),
            (MAX_HBM_BYTES + PAGE, 32 << 30),
            (72 << 30, 0),
            (72 << 30, MIN_HBM_BYTES - PAGE),
            (72 << 30, (16 << 30) + 128),
            (72 << 30, MAX_HBM_BYTES + PAGE),
            (70_340_165_120, 32 << 30),
        ] {
            assert!(plan_hbm_segments(total, cap).is_err(), "{total}, {cap}");
        }
    }

    #[test]
    fn segmented_pool_rejects_overlap_cross_aperture_and_over_capacity() {
        let pool = sync_pool();
        let shared = Arena::hbm(SHARED_BASE, (1 << 20) + SETUP_PAGES * PAGE)
            .unwrap()
            .backing();
        let h6 = Arena::hbm(0x1001_6000_6000_0000, H6_BYTES)
            .unwrap()
            .backing();
        let seg_a = Arena::hbm(0x1001_6000_7000_0000, 24 << 30)
            .unwrap()
            .backing();
        let seg_b = Arena::hbm(0x1001_6006_7000_0000, 24 << 30)
            .unwrap()
            .backing();

        // Empty segments rejected.
        assert!(ResidentState::new_segmented(h6, &[], SRAM_BYTES, shared, &pool).is_err());

        // Overlapping segments rejected.
        let seg_overlap = Arena::hbm(0x1001_6006_6fff_f000, 24 << 30)
            .unwrap()
            .backing();
        assert!(
            ResidentState::new_segmented(h6, &[seg_a, seg_overlap], SRAM_BYTES, shared, &pool)
                .is_err()
        );

        // Segment overlapping private H6 rejected.
        let seg_hits_h6 = Arena::hbm(0x1001_6000_6000_0000, 16 << 20)
            .unwrap()
            .backing();
        assert!(ResidentState::new_segmented(h6, &[seg_hits_h6], SRAM_BYTES, shared, &pool).is_err());

        // Segment overlapping shared HBM rejected.
        let seg_hits_shared = Arena::hbm(SHARED_BASE, 16 << 20).unwrap().backing();
        assert!(
            ResidentState::new_segmented(h6, &[seg_hits_shared], SRAM_BYTES, shared, &pool)
                .is_err()
        );

        // Segment crossing end of 1 TiB user HBM aperture cannot even construct Arena::hbm.
        let aperture_end = 0x1001_6000_0000_0000 + HBM_APERTURE_BYTES;
        assert!(Arena::hbm(aperture_end - (16 << 20), 32 << 20).is_err());

        // Total segment sum exceeding MAX_HBM_BYTES rejected by HbmPool.
        let huge_a = Arena::hbm(0x1001_6000_0000_0000, 512 << 30)
            .unwrap()
            .backing();
        let huge_b = Arena::hbm(0x1001_6080_0000_0000, 512 << 30)
            .unwrap()
            .backing();
        assert!(HbmPool::new(&[huge_a, huge_b]).is_err());

        // Valid disjoint 2x24 GiB passes.
        let ok = ResidentState::new_segmented(h6, &[seg_a, seg_b], SRAM_BYTES, shared, &pool)
            .unwrap();
        assert_eq!(ok.hbm.capacity(), 48 << 30);
        assert_eq!(ok.hbm.remaining(), 48 << 30);
    }

    #[test]
    fn large_and_segmented_pools_cross_4gib_32gib_and_70gib_without_truncation() {
        let pool = sync_pool();
        let shared = Arena::hbm(SHARED_BASE, (1 << 20) + SETUP_PAGES * PAGE)
            .unwrap()
            .backing();
        let h6 = Arena::hbm(0x1001_6000_6000_0000, H6_BYTES)
            .unwrap()
            .backing();

        // 1. Contiguous 72 GiB pool (> 70,340,165,120 B).
        let user_base = 0x1001_6000_6100_0000u64;
        let cap_72g = 72u64 << 30;
        let contig = Arena::hbm(user_base, cap_72g).unwrap().backing();
        let mut state =
            ResidentState::new_segmented(h6, &[contig], SRAM_BYTES, shared, &pool).unwrap();
        assert_eq!(state.hbm.capacity(), cap_72g);
        assert_eq!(state.hbm.max_alloc(), cap_72g);

        // Low buffer below 4 GiB offset.
        let low = state.alloc_data(Memory::Hbm, 16384, 4096).unwrap();
        assert_eq!(low.address(), user_base);

        // Spacer right up to 4 KiB before the 0x1001_6001_0000_0000 4 GiB low-word carry.
        let boundary_4g = (user_base & !0xffff_ffffu64) + (1u64 << 32);
        let cur = low.address() + low.bytes();
        let spacer_to_4g = (boundary_4g - 4096) - cur;
        let _sp1 = state.alloc_data(Memory::Hbm, spacer_to_4g, 4096).unwrap();
        let cross_4g = state.alloc_data(Memory::Hbm, 24576, 4096).unwrap();
        assert_eq!(cross_4g.address(), boundary_4g - 4096);
        assert!(cross_4g.address() + cross_4g.bytes() > boundary_4g);
        assert_eq!((cross_4g.address() >> 32) + 1, (cross_4g.address() + cross_4g.bytes()) >> 32);

        // Allocate a large buffer spanning across the 32 GiB offset so we also test
        // subspan/transfer offsets > u32::MAX (4 GiB) and > 32 GiB inside one buffer.
        let huge_span_buf = state.alloc_data(Memory::Hbm, 36u64 << 30, 4096).unwrap();
        assert!(huge_span_buf.address() - user_base < (32u64 << 30));
        assert!(huge_span_buf.address() + huge_span_buf.bytes() - user_base > (32u64 << 30));
        let off_over_4g = (5u64 << 30) + 4096;
        let off_over_32g = (33u64 << 30) + 4096;
        let t_4g = state
            .check_data_transfer(huge_span_buf, off_over_4g, 16384)
            .unwrap();
        assert_eq!(t_4g.address(), huge_span_buf.address() + off_over_4g);
        let t_32g = state
            .check_data_transfer(huge_span_buf, off_over_32g, 16384)
            .unwrap();
        assert_eq!(t_32g.address(), huge_span_buf.address() + off_over_32g);

        // Push to >70 GiB offset (and > 70,340,165,120 B) near the top of the 72 GiB pool.
        let target_hi = user_base + (71u64 << 30);
        let cur2 = huge_span_buf.address() + huge_span_buf.bytes();
        let _sp2 = state.alloc_data(Memory::Hbm, target_hi - cur2, 4096).unwrap();
        let hi_buf = state.alloc_data(Memory::Hbm, 65536, 4096).unwrap();
        assert_eq!(hi_buf.address(), target_hi);
        assert!(hi_buf.address() - user_base > 70_340_165_120);
        assert_eq!(
            state.check_data_transfer(hi_buf, 4096, 16384).unwrap().address(),
            target_hi + 4096
        );

        // Private H6 and shared pool remain strictly disjoint from all data buffers.
        for &b in &state.data_buffers {
            assert!(!b.overlaps(state.h6_reserved));
            assert!(!b.overlaps(shared));
        }

        // 2. Segmented 3 x 24 GiB = 72 GiB pool with non-contiguous gaps between segments.
        let seg0 = Arena::hbm(0x1001_6000_7000_0000, 24u64 << 30)
            .unwrap()
            .backing();
        let seg1 = Arena::hbm(0x1001_6008_0000_0000, 24u64 << 30)
            .unwrap()
            .backing();
        let seg2 = Arena::hbm(0x1001_6010_0000_0000, 24u64 << 30)
            .unwrap()
            .backing();
        let mut seg_state =
            ResidentState::new_segmented(h6, &[seg0, seg1, seg2], SRAM_BYTES, shared, &pool)
                .unwrap();
        assert_eq!(seg_state.hbm.capacity(), 72u64 << 30);
        assert_eq!(seg_state.hbm.max_alloc(), 24u64 << 30);

        // Single allocation exceeding per-segment capacity fails cleanly without tainting.
        assert!(seg_state.alloc_data(Memory::Hbm, (24u64 << 30) + 4096, 4096).is_err());
        assert!(!seg_state.tainted);

        // Fill across all three segments seamlessly.
        let s0_a = seg_state.alloc_data(Memory::Hbm, 20u64 << 30, 4096).unwrap();
        assert!(seg0.contains(s0_a.span()));
        // Next 20 GiB won't fit in seg0 (4 GiB left) -> seamlessly routes to seg1!
        let s1_a = seg_state.alloc_data(Memory::Hbm, 20u64 << 30, 4096).unwrap();
        assert!(seg1.contains(s1_a.span()));
        // Next 20 GiB routes to seg2!
        let s2_a = seg_state.alloc_data(Memory::Hbm, 20u64 << 30, 4096).unwrap();
        assert!(seg2.contains(s2_a.span()));
        // Smaller 3 GiB fits into seg0's leftover 4 GiB (first-fit)!
        let s0_b = seg_state.alloc_data(Memory::Hbm, 3u64 << 30, 4096).unwrap();
        assert!(seg0.contains(s0_b.span()));
        // Transfer check works across all 3 segments, and rejects out-of-bounds.
        assert!(seg_state.check_data_transfer(s2_a, (19u64 << 30) + 4096, 8192).is_ok());
        assert!(seg_state.check_data_transfer(s2_a, 20u64 << 30, 1).is_err());
        assert_eq!(seg_state.hbm.remaining(), 9u64 << 30);
        assert!(Span::disjoint(&seg_state.data_buffers));
    }

    #[test]
    fn dag_mme_fp32_tpc_and_pdma_handle_64bit_addresses_above_4gib_32gib_and_70gib() {
        use crate::packets::{Direction, Transfer};

        let pool = sync_pool();
        let shared = Arena::hbm(SHARED_BASE, (1 << 20) + SETUP_PAGES * PAGE)
            .unwrap()
            .backing();
        let h6 = Arena::hbm(0x1001_6000_6000_0000, H6_BYTES)
            .unwrap()
            .backing();
        let seg0 = Arena::hbm(0x1001_6000_7000_0000, 24u64 << 30)
            .unwrap()
            .backing();
        let seg1 = Arena::hbm(0x1001_6008_7000_0000, 24u64 << 30)
            .unwrap()
            .backing();
        let seg2 = Arena::hbm(0x1001_6012_0000_0000, 24u64 << 30)
            .unwrap()
            .backing();
        let mut state =
            ResidentState::new_segmented(h6, &[seg0, seg1, seg2], SRAM_BYTES, shared, &pool)
                .unwrap();

        // Segment 0: low (<4 GiB), >4 GiB, then fill remainder of seg0 so next goes to seg1.
        let a_lo = state.alloc_data(Memory::Hbm, 8192, 4096).unwrap();
        let _sp0a = state.alloc_data(Memory::Hbm, 5u64 << 30, 4096).unwrap();
        let b_4g = state.alloc_data(Memory::Hbm, 8192, 4096).unwrap();
        assert!(b_4g.address() - seg0.address() > (4u64 << 30));
        let seg0_left = seg0.address() + seg0.bytes() - (b_4g.address() + b_4g.bytes());
        let _sp0b = state.alloc_data(Memory::Hbm, seg0_left, 4096).unwrap();

        // Segment 1 (>32 GiB from seg0.address()): place out_32g and fill seg1.
        let _sp1a = state.alloc_data(Memory::Hbm, 10u64 << 30, 4096).unwrap();
        let out_32g = state.alloc_data(Memory::Hbm, 16384, 4096).unwrap();
        assert!(seg1.contains(out_32g.span()));
        assert!(out_32g.address() - seg0.address() > (32u64 << 30));
        let seg1_left = seg1.address() + seg1.bytes() - (out_32g.address() + out_32g.bytes());
        let _sp1b = state.alloc_data(Memory::Hbm, seg1_left, 4096).unwrap();

        // Segment 2 (>70 GiB from seg0.address()): place hi_mid and hi_tpc_out.
        let _sp2 = state.alloc_data(Memory::Hbm, 23u64 << 30, 4096).unwrap();
        let hi_mid = state.alloc_data(Memory::Hbm, 8192, 4096).unwrap();
        let hi_tpc_out = state.alloc_data(Memory::Hbm, 8192, 4096).unwrap();
        assert!(seg2.contains(hi_mid.span()));
        assert!(seg2.contains(hi_tpc_out.span()));
        assert!(hi_mid.address() - seg0.address() > (70u64 << 30));
        assert!(hi_tpc_out.address() - seg0.address() > (70u64 << 30));

        let add_k = table_free_kernel();
        let staged_add = stage_offline(&mut state, &add_k);

        let gemm = Gemm::bf16(
            64,
            64,
            64,
            Bf16Matrix::new(a_lo.address(), a_lo.bytes(), 64),
            Bf16Matrix::new(b_4g.address(), b_4g.bytes(), 64),
            Bf16Matrix::new(hi_mid.address(), hi_mid.bytes(), 64),
        )
        .unwrap();
        // Verify MME descriptor encodes exact 64-bit C, A, B bases with zero truncation.
        let desc = gemm.descriptor(0, 0, 0).unwrap();
        let w = desc.words();
        assert_eq!(
            (u64::from(w[2])) | (u64::from(w[3]) << 32),
            hi_mid.address()
        );
        assert_eq!(
            (u64::from(w[4])) | (u64::from(w[5]) << 32),
            a_lo.address()
        );
        assert_eq!(
            (u64::from(w[6])) | (u64::from(w[7]) << 32),
            b_4g.address()
        );

        let space = IndexSpace {
            base: [0; 5],
            grid: [1, 32, 1, 1, 1],
            box_size: [1, 2, 1, 1, 1],
            first_tpc: 0,
        };
        let tpc = state
            .bind_tpc_launch(
                staged_add,
                &add_k,
                &[
                    Tensor::dense(hi_mid.span(), &[128, 32]).unwrap(),
                    Tensor::dense(hi_tpc_out.span(), &[128, 32]).unwrap(),
                ],
                &[0x4000],
                space,
                Cache::Prefetch,
            )
            .unwrap();
        // Verify TPC QMAN program contains exact high-32 words of >70 GiB tensor pointers.
        let hi_word_in = (hi_mid.address() >> 32) as u32;
        let hi_word_out = (hi_tpc_out.address() >> 32) as u32;
        assert!(tpc.program().contains(&hi_word_in));
        assert!(tpc.program().contains(&hi_word_out));

        let fp32 = Fp32Gemm::new(
            64,
            64,
            64,
            BLayout::Kn,
            Bf16Matrix::new(hi_tpc_out.address(), hi_tpc_out.bytes(), 64),
            Bf16Matrix::new(b_4g.address(), b_4g.bytes(), 64),
            Fp32Matrix::new(out_32g.address(), out_32g.bytes(), 64),
        )
        .unwrap();
        let fdesc = fp32.descriptor(0, 1, 0).unwrap();
        let fw = fdesc.words();
        assert_eq!(
            (u64::from(fw[2])) | (u64::from(fw[3]) << 32),
            out_32g.address()
        );
        assert_eq!(
            (u64::from(fw[4])) | (u64::from(fw[5]) << 32),
            hi_tpc_out.address()
        );

        let nodes = vec![
            Node {
                op: Operation::Gemm(gemm),
                after: vec![],
            },
            Node {
                op: Operation::Tpc(tpc),
                after: vec![0],
            },
            Node {
                op: Operation::Fp32(fp32),
                after: vec![1],
            },
        ];
        let prog = prepare_offline(&mut state, &nodes).unwrap();
        state.validate_prepared(&prog).unwrap();
        let ccb = prog
            .graph
            .enqueue(Ccb::new(0, 256, 4).unwrap(), 1, CG, [4, 24], 128)
            .unwrap();
        assert!(!ccb.finish().unwrap().is_empty());

        // Verify PDMA H2D/D2H packet encoding at >4 GiB, >32 GiB, and >70 GiB addresses.
        let host_va = 0xfff0_0000_0010_0000u64;
        for target in [a_lo.address(), b_4g.address(), out_32g.address(), hi_tpc_out.address()] {
            let mut h2d = Ccb::new(0, 256, 4).unwrap();
            h2d.pdma(
                Direction::HostToDevice,
                CG,
                &[Transfer {
                    src: host_va,
                    dst: target,
                    bytes: 4096,
                }],
            )
            .unwrap();
            let words = h2d.finish().unwrap();
            assert_eq!(words[7], target as u32);
            assert_eq!(words[8], (target >> 32) as u32);

            let mut d2h = Ccb::new(0, 256, 4).unwrap();
            d2h.pdma(
                Direction::DeviceToHost,
                CG,
                &[Transfer {
                    src: target,
                    dst: host_va,
                    bytes: 4096,
                }],
            )
            .unwrap();
            let words = d2h.finish().unwrap();
            assert_eq!(words[5], target as u32);
            assert_eq!(words[6], (target >> 32) as u32);
        }
    }
}
