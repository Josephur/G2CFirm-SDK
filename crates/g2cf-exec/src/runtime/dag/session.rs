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
        self, Group, SyncPool,
        dag::{CompactTrain, Dag, Fusion, KernelBinding, Node, Operation, Signaling, WindowPolicy},
        h6::{READBACK_BYTES, VerifiedH6},
    },
    runtime::compute::mme::pair::{self, Pair},
    tpc::{Authenticated, Cache, Coefficients, H6_BYTES, IndexSpace, KERNEL_BYTES, Launch, Tensor},
};
use g2cf_mme_desc::Input;
use g2cf_proto::mme_indirect::{
    CTRL_FLAG_RESET_ON_DISPATCH_ECB, G2CF_HBM_WINDOW_MASK, G2CF_HBM_WINDOW_SIZE, G2cfMmeCtrlV1,
    MODE_PASSTHROUGH,
};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

mod sequence;
pub use sequence::{DeviceMarkers, ProfiledRun, QueueProfile, SequenceProfile, WorkerInterval};

const PAGE: u64 = 4096;
const SETUP_PAGES: u64 = 2;
const COMPACT_SETUP_PAGES: u64 = 3;

// The H6 register readback uses the first 768 B of private page 1. Keep
// the G2R1 pair and both guards on that page, outside the command pool.
fn report_area(shared: Span) -> Result<Span> {
    use pair::reports::{GUARD, GUARDED};
    const START: u64 = PAGE / 2 - GUARD as u64;
    const _: () = assert!(START >= READBACK_BYTES && START + GUARDED as u64 <= PAGE);
    Ok(shared.subspan(PAGE, PAGE)?.subspan(START, GUARDED as u64)?)
}

const RESET_ECB_OFFSET: usize = 2304;

// For a multi-dispatch table the firmware selects (wd_seq - start) % wds.
// Within one checked sequence we can change its origin at the ordinary
// config handshake. A full traversal leaves the same origin on replay.
// None requests the drained zero-WD reset, including before any u32 wrap.
fn cursor_start(seq: u32, wds: u32, continuing: bool) -> Option<u32> {
    seq.checked_add(wds)?;
    let start = seq % wds;
    (continuing || start == 0).then_some(start)
}

fn check_activation(
    before: [G2cfMmeCtrlV1; 2],
    after: [G2cfMmeCtrlV1; 2],
    reset: bool,
) -> Result<()> {
    for (a, b) in before.iter().zip(after) {
        let expected = if reset { 0 } else { a.wd_seq };
        if b.wd_seq != expected
            || b.patched_count != a.patched_count
            || b.skipped_count != a.skipped_count
            || b.passthrough_count != a.passthrough_count
        {
            return Err(
                format!("MME cursor or counters changed during activation {a:?} -> {b:?}").into(),
            );
        }
    }
    Ok(())
}

// Host-side capacity only. The ARCs see one immutable run table at a time.
const COMPACT_TABLE_SLOTS: usize = 128;
const COMPACT_TABLE_BYTES: u64 = COMPACT_TABLE_SLOTS as u64 * PAGE;
const COMPACT_ROUTE_BYTES: u64 = 1 << 20;
const COMPACT_WINDOW_NEED: u64 = COMPACT_TABLE_BYTES + COMPACT_ROUTE_BYTES;
/// Two full window needs guarantee a contiguous 256 MiB-boundary-free
/// `[table_pool, route_arena]` slice for any 4 KiB-aligned `global_hbm` base.
const COMPACT_RESERVE_BYTES: u64 = 2 * COMPACT_WINDOW_NEED;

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

    fn total_hbm_bytes_compact(self) -> Result<u64> {
        self.validate()?;
        self.hbm_bytes
            .checked_add(H6_BYTES + COMPACT_RESERVE_BYTES)
            .filter(|&total| total <= HBM_APERTURE_BYTES)
            .ok_or_else(|| "compact HBM capacity exceeds aperture".into())
    }

    fn total_shared_bytes(self) -> Result<u64> {
        self.validate()?;
        Ok(self.shared_bytes + SETUP_PAGES * PAGE)
    }

    fn total_shared_bytes_compact(self) -> Result<u64> {
        self.validate()?;
        self.shared_bytes
            .checked_add(COMPACT_SETUP_PAGES * PAGE)
            .ok_or_else(|| "compact shared capacity overflow".into())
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

    pub fn subspan(
        self,
        offset: u64,
        bytes: u64,
    ) -> std::result::Result<Span, crate::arena::Error> {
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
    /// Total compute CG increments, including any cursor reset (TX and RX are 0).
    pub compute_increments: u32,
    /// Sum of host doorbell durations (`scal_stream_submit`) across windows.
    pub doorbell: Duration,
    /// Sum of submit-to-drain durations including each V3 CG check.
    /// Excludes intermediate SOB and MME checks between windows.
    pub submit_to_drain: Duration,
    /// Per-MME-ARC patched Compact activations (`0` on stock sessions/DAGs).
    pub mme_patched: u32,
    /// Per-MME-ARC skipped Compact activations (`NULL_DESC`, `0` on stock).
    pub mme_skipped: u32,
    /// Per-MME-ARC unmodified passthrough MME activations.
    pub mme_passthrough: u32,
}

// Local to one uninterrupted call. Construct only after exact drain, all
// eight SOBs checked and confirmed zero, and (if present) both ARCs verified.
struct Drained {
    mme: Option<[G2cfMmeCtrlV1; 2]>,
}

fn check_sobs(actual: [u32; 8], used: [u32; 2]) -> Result<()> {
    let mut expected = [0; 8];
    expected[..2].copy_from_slice(&used);
    if actual != expected {
        return Err(format!("DAG SOBs {actual:?}, expected {expected:?}").into());
    }
    Ok(())
}

/// Host phase timings. The submission interval includes CCB finalization,
/// ring copy and the graph's submit-to-drain time. The two MME subphases
/// are included in `mme_setup`. Normal runs compile out extra clock reads.
#[derive(Clone, Copy, Debug, Default)]
pub struct RunProfile {
    /// Single-call validation. Sequences account for validation once at entry.
    pub validation: Duration,
    /// Read and check the initial private SOBs.
    pub preflight: Duration,
    /// ARC baseline, cursor check, reset and table activation or restore.
    pub mme_setup: Duration,
    /// Configuration handshake and readback, including mode-zero restores.
    pub mme_apply: Duration,
    /// Misaligned cursor reset, including its extra drained submission.
    pub mme_reset: Duration,
    /// Submit-to-drain portion of the optional reset, included in `mme_reset`.
    pub reset_submit_to_drain: Duration,
    pub encoding: Duration,
    pub submission: Duration,
    pub counters: Duration,
    pub clear_readback: Duration,
    /// Full per-window MME readback, configuration and progress checks.
    pub mme_check: Duration,
    /// Host time acquiring both raw control blocks, included in `mme_check`.
    /// With G2R1 the concurrent SOB check and clear are charged separately.
    pub mme_readback: Duration,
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
    compact_table_slot: Option<usize>,
    graph: Dag,
}

impl PreparedDag {
    /// Work descriptor counts of the multi-WD TPC lists in schedule order.
    pub fn tpc_train_lengths(&self) -> &[u8] {
        self.graph.tpc_train_lengths()
    }

    /// Number of complete stock MME → TPC → MME chains fused in this plan.
    pub fn fused_chains(&self) -> usize {
        self.graph.fused_chains()
    }

    /// Independent MME and TPC list pairs that share a scheduler barrier.
    pub fn independent_pairs(&self) -> usize {
        self.graph.independent_pairs()
    }

    pub fn increments(&self) -> u32 {
        self.graph.increments()
    }

    /// Exact graph credits per synchronous publication in order. An optional
    /// cursor reset before the graph is separate from these increments.
    pub fn window_increments(&self) -> Vec<u32> {
        if self.graph.windows.is_empty() {
            return vec![self.increments()];
        }
        let mut start = 0;
        self.graph
            .windows
            .iter()
            .map(|w| {
                let n = w.end - start;
                start = w.end;
                n
            })
            .collect()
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

    pub(super) fn compact_records(&self) -> Option<u32> {
        self.graph.compact_plan().map(|plan| plan.cfg.table_entries)
    }

    pub fn uses_compact_mme(&self) -> bool {
        self.graph.uses_compact_mme()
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

    // Prefer the first run covering the pessimistic bound. An optimizing
    // encoder may also try the largest remaining hole. Every staged page
    // is checked against this actual span before any allocation or DMA.
    fn find_command_slot(&self, pages: usize, allow_smaller: bool) -> Option<(usize, Span)> {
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

    fn commit_command_slot(&mut self, first: usize, pages: usize, slot_id: u64) -> Result<()> {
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

    fn alloc(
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
        self.segments
            .iter()
            .map(Arena::remaining)
            .max()
            .unwrap_or(0)
    }

    fn segment_spans(&self) -> Vec<Span> {
        self.segments.iter().map(Arena::backing).collect()
    }
}

/// Private Compact MME Mode 3 run-table pool and aligned caller route arena
/// guaranteed to occupy the same 256 MiB `ARC_REGION6_HBM2` window.
struct CompactState {
    table_pool: Span,
    table_owner: [u64; COMPACT_TABLE_SLOTS],
    route_backing: Span,
    route_arena: Arena,
    reset_nop_page: Span,
}

impl CompactState {
    fn new(reserve: Span, reset_nop_page: Span) -> Result<Self> {
        if reserve.bytes() < COMPACT_RESERVE_BYTES
            || !reserve.address().is_multiple_of(PAGE)
            || !reset_nop_page.address().is_multiple_of(PAGE)
            || reset_nop_page.bytes() != PAGE
        {
            return Err("invalid Compact MME reserve".into());
        }
        let start = reserve.address();
        let win_end = (start & !u64::from(G2CF_HBM_WINDOW_MASK)) + u64::from(G2CF_HBM_WINDOW_SIZE);
        let offset = if win_end - start >= COMPACT_WINDOW_NEED {
            0
        } else {
            win_end - start
        };
        let table_pool = reserve.subspan(offset, COMPACT_TABLE_BYTES)?;
        let route_backing = reserve.subspan(offset + COMPACT_TABLE_BYTES, COMPACT_ROUTE_BYTES)?;
        // Double-check both spans stay strictly inside ONE 256 MiB HBM2 window.
        let win_a = table_pool.address() >> 28;
        let win_b = (route_backing.address() + route_backing.bytes() - 1) >> 28;
        if win_a != win_b || table_pool.overlaps(route_backing) {
            return Err("Compact MME window straddled 256 MiB boundary".into());
        }
        let route_arena = Arena::hbm(route_backing.address(), route_backing.bytes())?;
        Ok(Self {
            table_pool,
            table_owner: [0; COMPACT_TABLE_SLOTS],
            route_backing,
            route_arena,
            reset_nop_page,
        })
    }

    fn find_table_slot(&self) -> Option<(usize, Span)> {
        let idx = self.table_owner.iter().position(|&o| o == 0)?;
        let span = self.table_pool.subspan(idx as u64 * PAGE, PAGE).ok()?;
        Some((idx, span))
    }

    fn commit_table_slot(&mut self, idx: usize, slot_id: u64) -> Result<()> {
        if slot_id == 0 || idx >= COMPACT_TABLE_SLOTS || self.table_owner[idx] != 0 {
            return Err("Compact MME table slot unavailable".into());
        }
        self.table_owner[idx] = slot_id;
        Ok(())
    }

    fn release_table_slot(&mut self, idx: usize, slot_id: u64) -> Result<()> {
        if slot_id == 0 || idx >= COMPACT_TABLE_SLOTS || self.table_owner[idx] != slot_id {
            return Err("Compact MME table slot is not live".into());
        }
        self.table_owner[idx] = 0;
        Ok(())
    }

    fn is_table_live(&self, idx: usize, slot_id: u64) -> bool {
        slot_id != 0 && idx < COMPACT_TABLE_SLOTS && self.table_owner[idx] == slot_id
    }

    fn reset_table_slots(&mut self) {
        self.table_owner.fill(0);
    }

    #[cfg(test)]
    fn free_table_slots(&self) -> usize {
        self.table_owner.iter().filter(|&&o| o == 0).count()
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
    compact: Option<CompactState>,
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
        compact_mme: bool,
    ) -> Result<Self> {
        if !global_hbm.address().is_multiple_of(PAGE) {
            return Err("unaligned live SCAL pools".into());
        }
        let private = H6_BYTES
            + if compact_mme {
                COMPACT_RESERVE_BYTES
            } else {
                0
            };
        let user_bytes = global_hbm
            .bytes()
            .checked_sub(private)
            .ok_or("global HBM pool too small")?;
        Self::from_pools(
            global_hbm.subspan(0, private)?,
            &[global_hbm.subspan(private, user_bytes)?],
            sram_bytes,
            full_shared,
            pool,
            compact_mme,
        )
    }

    #[cfg(test)]
    fn new_segmented(
        h6_reserved: Span,
        hbm_segments: &[Span],
        sram_bytes: u64,
        full_shared: Span,
        pool: &SyncPool,
    ) -> Result<Self> {
        Self::from_pools(
            h6_reserved,
            hbm_segments,
            sram_bytes,
            full_shared,
            pool,
            false,
        )
    }

    fn from_pools(
        private: Span,
        hbm_segments: &[Span],
        sram_bytes: u64,
        full_shared: Span,
        pool: &SyncPool,
        compact_mme: bool,
    ) -> Result<Self> {
        let reserved = H6_BYTES
            + if compact_mme {
                COMPACT_RESERVE_BYTES
            } else {
                0
            };
        if private.bytes() != reserved
            || !private.address().is_multiple_of(PAGE)
            || !full_shared.address().is_multiple_of(PAGE)
        {
            return Err("unaligned or invalid live SCAL pools".into());
        }
        Arena::hbm(private.address(), reserved)?;
        let hbm = HbmPool::new(hbm_segments)?;
        if hbm
            .capacity()
            .checked_add(reserved)
            .is_none_or(|total| total > HBM_APERTURE_BYTES)
        {
            return Err("HBM segments plus private HBM exceed user HBM aperture".into());
        }
        let sram_arena = Arena::sram(sram_bytes)?;
        let sram_backing = sram_arena.backing();

        let mut all_regions = Vec::with_capacity(hbm_segments.len() + 3);
        all_regions.push(private);
        all_regions.push(full_shared);
        all_regions.push(sram_backing);
        all_regions.extend_from_slice(hbm_segments);
        if !Span::disjoint(&all_regions) {
            return Err("overlapping HBM segments, private HBM, shared HBM, or SRAM pools".into());
        }

        let h6_reserved = private.subspan(0, H6_BYTES)?;
        // Shared pages 0 and 1 hold the TPC barrier and H6 readback. Compact
        // sessions also own a reset NOP page outside the command allocator.
        let h6_readback = full_shared.subspan(PAGE, READBACK_BYTES)?;
        let (compact, setup_pages) = if compact_mme {
            let reserve = private.subspan(H6_BYTES, COMPACT_RESERVE_BYTES)?;
            let reset = full_shared.subspan(2 * PAGE, PAGE)?;
            (
                Some(CompactState::new(reserve, reset)?),
                COMPACT_SETUP_PAGES,
            )
        } else {
            (None, SETUP_PAGES)
        };
        let user_shared_bytes = full_shared
            .bytes()
            .checked_sub(setup_pages * PAGE)
            .filter(|&n| n >= MIN_SHARED_BYTES)
            .ok_or("shared HBM pool too small")?;
        let user_shared = full_shared.subspan(setup_pages * PAGE, user_shared_bytes)?;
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
            compact,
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

    fn has_compact_mme(&self) -> bool {
        !self.tainted && self.compact.is_some()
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

    fn overlaps_private(&self, span: Span) -> bool {
        span.overlaps(self.h6_reserved)
            || self
                .compact
                .as_ref()
                .is_some_and(|c| span.overlaps(c.table_pool))
    }

    fn alloc_data(&mut self, memory: Memory, bytes: u64, alignment: u64) -> Result<ResidentBuffer> {
        self.check_healthy()?;
        let span = match memory {
            Memory::Hbm => self.hbm.alloc(bytes, alignment)?,
            Memory::Sram => self.sram.persistent(bytes, alignment)?,
        };
        if self.overlaps_private(span) {
            return Err("data allocation overlapped private session reservation".into());
        }
        self.data_buffers.push(span);
        Ok(ResidentBuffer {
            owner_id: self.owner_id,
            memory,
            span,
        })
    }

    fn alloc_compact_routes(&mut self, bytes: u64) -> Result<ResidentBuffer> {
        self.check_healthy()?;
        let compact = self
            .compact
            .as_mut()
            .ok_or("Compact MME routes require DagSession::open_compact_mme")?;
        let span = compact.route_arena.persistent(bytes, CACHE_LINE)?;
        if span.overlaps(self.h6_reserved) || span.overlaps(compact.table_pool) {
            return Err("route allocation overlapped private reservation".into());
        }
        self.data_buffers.push(span);
        Ok(ResidentBuffer {
            owner_id: self.owner_id,
            memory: Memory::Hbm,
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
            Memory::Hbm => {
                self.hbm.contains(target)
                    || self
                        .compact
                        .as_ref()
                        .is_some_and(|c| c.route_backing.contains(target))
            }
            Memory::Sram => self.sram_backing.contains(target),
        };
        if !in_backing || self.overlaps_private(target) || !self.data_buffers.contains(&buf.span) {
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
                || self.overlaps_private(t.buffer)
            {
                return Err("TPC tensor outside owned resident data buffers".into());
            }
        }
        let mut owned = self.data_buffers.clone();
        owned.push(staged.span);
        Ok(kernel.bind(&owned, staged.span, tensors, scalars, space, cache)?)
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_compact_train(
        &self,
        k: u32,
        n: u32,
        rows: u32,
        slots: u32,
        runs: &[(u32, Input)],
        a: Span,
        b: Span,
        count: u32,
        stride_bytes: u32,
        c: Span,
        routes: Span,
    ) -> Result<CompactTrain> {
        self.check_healthy()?;
        if self.compact.is_none() {
            return Err("Compact MME operations require DagSession::open_compact_mme".into());
        }
        for span in [a, b, c, routes] {
            if !self.data_buffers.iter().any(|buf| buf.contains(span))
                || self.overlaps_private(span)
            {
                return Err("Compact MME operand outside owned resident data buffers".into());
            }
        }
        Ok(CompactTrain::new(
            k,
            n,
            rows,
            slots,
            runs,
            a,
            b,
            count,
            stride_bytes,
            c,
            routes,
        )?)
    }

    fn plan_dag(
        &self,
        nodes: &[Node],
        pool: &SyncPool,
        signaling: Signaling,
    ) -> Result<(usize, usize, Option<usize>, Dag)> {
        self.check_healthy()?;
        let max_pages = if matches!(signaling, Signaling::Chains) {
            Dag::chain_pages(nodes)?
        } else {
            Dag::page_count(nodes)?
        };
        let (first_page, slot_span) = self
            .shared
            .find_command_slot(max_pages, matches!(signaling, Signaling::Fused { .. }))
            .ok_or("insufficient free shared HBM command pages")?;

        // Pass only staged kernels actually referenced by TPC nodes in this
        // graph so table-free DAGs work even if an H6 kernel was staged before
        // install_h6, while still failing closed on any referenced H6 kernel.
        let mut used_kernels: Vec<KernelBinding> = Vec::new();
        let mut needs_compact = false;
        for node in nodes {
            match &node.op {
                Operation::Tpc(t) => {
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
                Operation::CompactMme(_) => {
                    needs_compact = true;
                }
                Operation::Gemm(_) | Operation::Fp32(_) | Operation::Reduction(_) => {}
            }
        }

        let h6 = self
            .h6_verified
            .as_ref()
            .filter(|v| v.matches(self.h6_reserved))
            .map(|v| (v, self.h6_reserved));

        let (compact_slot_idx, compact_table) = if needs_compact {
            let c = self
                .compact
                .as_ref()
                .ok_or("Compact MME DAG requires DagSession::open_compact_mme")?;
            let (idx, span) = c
                .find_table_slot()
                .ok_or("insufficient free Compact MME run-table slots")?;
            (Some(idx), Some(span))
        } else {
            (None, None)
        };

        let graph = Dag::new_with_capabilities(
            nodes,
            &self.data_buffers,
            slot_span,
            &used_kernels,
            pool,
            h6,
            match (compact_table, signaling) {
                (Some(_), Signaling::Chains) => return Err("expected stock chains".into()),
                (Some(table), Signaling::Fused { depth, policy, .. }) => Signaling::Fused {
                    table: Some(table),
                    depth,
                    policy,
                },
                (Some(table), Signaling::Windowed(policy)) => {
                    Signaling::CompactWindowed(table, policy)
                }
                (Some(table), Signaling::Grouped) => Signaling::CompactGrouped(table),
                (Some(table), _) => Signaling::Compact(table),
                (None, _) => signaling,
            },
        )?;
        let actual_bytes = graph.image().0.bytes();
        if actual_bytes == 0
            || !actual_bytes.is_multiple_of(PAGE)
            || actual_bytes > slot_span.bytes()
        {
            return Err("DAG command page count mismatch".into());
        }
        let actual_pages = (actual_bytes / PAGE) as usize;
        if graph.configuration() != self.monitor_config {
            return Err("DAG monitor configuration mismatch".into());
        }
        Ok((first_page, actual_pages, compact_slot_idx, graph))
    }

    fn commit_prepared(
        &mut self,
        first_page: usize,
        pages: usize,
        compact_table_slot: Option<usize>,
        graph: Dag,
    ) -> Result<PreparedDag> {
        self.check_healthy()?;
        let slot_id = self.next_slot_id;
        self.next_slot_id = self.next_slot_id.checked_add(1).ok_or("slot id overflow")?;
        if let Some(idx) = compact_table_slot {
            let c = self
                .compact
                .as_mut()
                .ok_or("missing Compact MME state for table slot")?;
            c.commit_table_slot(idx, slot_id)?;
        }
        self.shared
            .commit_command_slot(first_page, pages, slot_id)?;
        let h6_table = graph.needs_h6().then_some(self.h6_reserved);
        Ok(PreparedDag {
            owner_id: self.owner_id,
            generation: self.generation,
            slot_id,
            first_page,
            pages,
            h6_table,
            compact_table_slot,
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
        if program.graph.uses_compact_mme() {
            let c = self
                .compact
                .as_ref()
                .ok_or("Compact MME PreparedDag on stock session")?;
            let idx = program
                .compact_table_slot
                .ok_or("missing Compact MME table slot on PreparedDag")?;
            if !c.is_table_live(idx, program.slot_id) {
                return Err("released or invalid Compact MME table slot".into());
            }
        }
        Ok(())
    }

    fn validate_sequence(&self, programs: &[&PreparedDag]) -> Result<()> {
        if programs.is_empty() {
            return Err("empty resident DAG sequence".into());
        }
        programs.iter().try_for_each(|p| self.validate_prepared(p))
    }

    fn release_prepared(&mut self, program: PreparedDag) -> Result<()> {
        self.check_healthy()?;
        if program.owner_id != self.owner_id {
            return Err("foreign PreparedDag handle".into());
        }
        if program.generation != self.generation {
            return Err("stale PreparedDag from prior command-pool generation".into());
        }
        if let Some(idx) = program.compact_table_slot {
            let c = self
                .compact
                .as_mut()
                .ok_or("missing Compact MME state on release")?;
            c.release_table_slot(idx, program.slot_id)?;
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
        if let Some(c) = &mut self.compact {
            c.reset_table_slots();
        }
        Ok(())
    }
}

/// Checked helper passed into [`DagSession::prepare`] closures to bind staged
/// TPC kernels (including H6-requiring lookup kernels when verified H6 is
/// installed on the owning session) and Compact MME trains (when opened with
/// [`DagSession::open_compact_mme`]).
pub struct DagBinder<'a> {
    state: &'a ResidentState,
}

impl DagBinder<'_> {
    /// True if the owning session currently holds a live verified H6
    /// installation.
    pub fn has_h6(&self) -> bool {
        self.state.has_h6()
    }

    /// True if the owning session was opened with verified Compact MME Mode 3
    /// (`caps 0x1ff`) firmware on both MME ARCs.
    pub fn has_compact_mme(&self) -> bool {
        self.state.has_compact_mme()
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

    /// Construct a checked Compact MME Mode 3 [`CompactTrain`] bound to owned
    /// resident data buffers on this session.
    ///
    /// Fails closed if the owning session was not opened via
    /// [`DagSession::open_compact_mme`].
    #[allow(clippy::too_many_arguments)]
    pub fn compact_train(
        &self,
        k: u32,
        n: u32,
        rows: u32,
        slots: u32,
        runs: &[(u32, Input)],
        a: Span,
        b: Span,
        count: u32,
        stride_bytes: u32,
        c: Span,
        routes: Span,
    ) -> Result<CompactTrain> {
        self.state.bind_compact_train(
            k,
            n,
            rows,
            slots,
            runs,
            a,
            b,
            count,
            stride_bytes,
            c,
            routes,
        )
    }
}

/// Exclusive, persistent SCAL 1.24.2 owner for repeated mixed MME + TPC
/// DAG execution over caller-sized resident HBM (>32 MiB) and 48 MiB SRAM
/// allocations, with optional owner-scoped verified H6 table installation and
/// opt-in Compact MME Mode 3 (`caps 0x1ff`) support.
///
/// Every submission drains synchronously while holding `&mut self`, so no
/// concurrent mutation, command-page reuse, H6 reinstall, or session teardown
/// can occur while work is in flight on the device.
pub struct DagSession {
    // Declared BEFORE `session` so MME DCCM mappings are restored to mode 0
    // and unmapped before SCAL teardown even on early drop.
    mme: Option<Pair>,
    // Tracks `(generation, slot_id)` of the exact live `PreparedDag` whose
    // Compact run table is currently snapshotted in MME ARC DCCM. Reusing a
    // freed table slot always mints a fresh `slot_id`, forcing a `cfg_seq`
    // re-snapshot even when `G2cfMmeCtrlV1` addresses and counts match.
    active_compact_program: Option<(u64, u64)>,
    session: Session,
    sync: Resources,
    state: ResidentState,
}

impl Drop for DagSession {
    fn drop(&mut self) {
        if let Some(mut pair) = self.mme.take() {
            let active = pair.active_config();
            if active.mode != MODE_PASSTHROUGH || active.flags != 0 {
                if let Err(e) = pair.restore_passthrough() {
                    eprintln!("MME passthrough restore on DagSession drop failed: {e}");
                }
            }
            drop(pair);
        }
    }
}

impl DagSession {
    /// Acquire an exclusive stock-SCAL 1.24.2 context (`full-sram.json`) with
    /// caller-selected HBM data and shared command/code capacities.
    ///
    /// Always starts cold without H6 installed, even if SCAL recycles virtual
    /// addresses from a previous session. Requests exceeding the card's actual
    /// free `global_hbm` pool fail closed cleanly before allocating.
    pub fn open(config: DagConfig) -> Result<Self> {
        Self::open_inner(config, None, Images::Stock)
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
        Self::open_inner(config, Some(&plan), Images::Stock)
    }

    /// Acquire an exclusive SCAL 1.24.2 context using the combined full-SRAM +
    /// pinned Compact MME override (`mme-sram.json`, `eng_g2cf_mme.bin` SHA-256
    /// `ea2502fe...`, `caps 0x1ff`), authenticating both MME ARCs (`ARC 31` and
    /// `ARC 32`), verifying advancing heartbeats and zero faults, and retaining
    /// full 48 MiB SRAM plus optional owner-scoped H6 installation.
    pub fn open_compact_mme(config: DagConfig) -> Result<Self> {
        Self::open_inner(config, None, Images::DagCompactMme)
    }

    /// Open either pinned G2R1 Compact MME image. The staged firmware selects
    /// serial or paired initial ECB reads. Both images use the same commands,
    /// boot port checks and private HBM1 window. Host readback stays serial
    /// until explicitly configured. The ordinary Compact and stock openers
    /// keep their original digest policy.
    pub fn open_compact_mme_reports(config: DagConfig) -> Result<Self> {
        Self::open_inner(config, None, Images::DagCompactReports)
    }

    /// Opt into a single guarded HBM transfer of both complete G2M1 records
    /// after each drained window, including stock work on the same owner.
    /// Requires [Self::open_compact_mme_reports] and no parallel MMIO reader.
    /// First enable uses one TX and two RX completions to initialize storage
    /// and cross-check a probe. Each subsequent window adds one RX credit.
    /// Disabling preserves the generation and returns to serial MMIO.
    pub fn set_mme_completion_reports(&mut self, enabled: bool) -> Result<()> {
        self.configure_reports(enabled, false)
    }

    pub(super) fn configure_reports(&mut self, enabled: bool, audit: bool) -> Result<()> {
        self.state.check_healthy()?;
        let pair = self
            .mme
            .as_mut()
            .ok_or("MME reports require a Compact MME session")?;
        if enabled {
            // Unsupported images and incompatible options are admission
            // errors. A failed hardware operation instead taints this owner.
            pair.can_enable_reports()?;
        }
        pair.configure_reports(&mut self.session, enabled, audit)
            .inspect_err(|_| self.taint_and_restore())
    }

    /// Opt into one sleeping helper thread for drained MME window checks.
    /// Each request reads all 32 words on each ARC before checking either
    /// result. Setup, resets, explicit snapshots and teardown stay serial.
    /// Enabling requires a Compact owner and two available CPUs. A failed
    /// enable leaves serial readback in place. Disable to join the helper.
    pub fn set_parallel_mme_readback(&mut self, enabled: bool) -> Result<()> {
        self.state.check_healthy()?;
        self.mme
            .as_mut()
            .ok_or("parallel readback requires a Compact MME session")?
            .set_parallel_readback(enabled)
    }

    fn open_inner(config: DagConfig, segment_plan: Option<&[u64]>, images: Images) -> Result<Self> {
        let compact = matches!(images, Images::DagCompactMme | Images::DagCompactReports);
        let (private_bytes, total_shared) = if compact {
            let total = config.total_hbm_bytes_compact()?;
            (
                total - config.hbm_bytes,
                config.total_shared_bytes_compact()?,
            )
        } else {
            (H6_BYTES, config.total_shared_bytes()?)
        };
        let (mut session, private, user_segments) = Session::acquire_dag(
            images,
            private_bytes,
            config.hbm_bytes,
            total_shared,
            segment_plan,
        )?;
        let shared = session.shared_span()?;
        let mme = if compact {
            let mut pair = Pair::open(&session.dev, MmeLayout::Compact)?;
            if matches!(images, Images::DagCompactReports) {
                pair.probe_reports(report_area(shared)?)?;
            }
            Some(pair)
        } else {
            None
        };
        let sync = Resources::discover(&session.dev)?;
        if sync.all_counters() != [0; 8] {
            return Err("private DAG counters already in use".into());
        }
        let state = ResidentState::from_pools(
            private,
            &user_segments,
            session.sram.bytes(),
            shared,
            &sync.pool,
            compact,
        )?;
        if let Some(c) = &state.compact {
            let nop_page = c.reset_nop_page;
            let program = packets::qman_nop();
            let program_bytes = std::mem::size_of_val(&program) as u32;
            let ecb = packets::static_ecb(program_bytes)?;
            let mut image = vec![0u8; PAGE as usize];
            for (start, src) in [
                (0usize, program.as_slice()),
                (RESET_ECB_OFFSET, ecb.as_slice()),
            ] {
                for (dst, w) in image[start..].chunks_exact_mut(4).zip(src) {
                    dst.copy_from_slice(&w.to_le_bytes());
                }
            }
            session.upload(nop_page, &image)?;
            if session.download(nop_page)? != image {
                return Err("MME wd_seq reset NOP page readback mismatch".into());
            }
        }
        sync.configure(&session.dev.api, &state.monitor_config)?;
        Ok(Self {
            mme,
            active_compact_program: None,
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
        let result =
            self.session
                .install_h6(self.state.h6_reserved, self.state.h6_readback, data, true);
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

    /// True if this session was opened with verified Compact MME Mode 3
    /// (`caps 0x1ff`) firmware on both MME ARCs.
    pub fn has_compact_mme(&self) -> bool {
        self.state.has_compact_mme()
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

    /// Allocate a persistent 128-byte aligned resident route-table buffer
    /// guaranteed to share the session's 256 MiB `ARC_REGION6_HBM2` window
    /// with the private Compact MME run tables.
    pub fn alloc_compact_routes(&mut self, bytes: u64) -> Result<ResidentBuffer> {
        self.state.alloc_compact_routes(bytes)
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

    /// Explicitly restore both MME ARCs to `MODE_PASSTHROUGH` (`mode == 0`)
    /// and original `ARC_REGION6_HBM2` windows while idle.
    pub fn restore_mme_passthrough(&mut self) -> Result<()> {
        self.state.check_healthy()?;
        self.active_compact_program = None;
        if let Some(pair) = &mut self.mme {
            if let Err(e) = pair.restore_passthrough() {
                self.state.taint();
                return Err(e);
            }
        }
        Ok(())
    }

    /// Read authenticated live control-block snapshots from both MME ARCs
    /// (`ARC 31` and `ARC 32`), or `None` on a stock `DagSession::open`.
    pub fn mme_counters(&self) -> Result<Option<[G2cfMmeCtrlV1; 2]>> {
        self.state.check_healthy()?;
        match &self.mme {
            Some(pair) => Ok(Some(pair.read()?)),
            None => Ok(None),
        }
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
    pub fn download_range(
        &mut self,
        src: ResidentBuffer,
        offset: u64,
        bytes: u64,
    ) -> Result<Vec<u8>> {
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
        self.prepare_with(Signaling::PerNode, bind)
    }

    /// Opt into shared producer signals for independent runs and CG-only
    /// sink drains. Compact trains and fused writers retain their signals.
    /// Independent stock work between trains can share a signal. The final
    /// static list of a Compact graph is always preserved.
    pub fn prepare_grouped(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_with(Signaling::Grouped, bind)
    }

    /// Automatically fuse eligible consecutive Gemm → Tpc → Gemm triples
    /// after normal DAG validation. Both intermediate matrix edges must
    /// be complete, with no other direct consumer or extra incoming edge.
    /// The first product may have up to two predecessors. All other work
    /// retains grouped scheduling. Compact plans use synchronous windows
    /// with the same table, cursor, route publication and post-drain checks
    /// as [`Self::prepare_windowed`]. Stock plans use one publication.
    pub fn prepare_fused(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_optimized(Fusion::Chains, bind)
    }

    /// Like [`Self::prepare_fused`], also combining adjacent TPC operations
    /// into lists of up to eight WDs. The entire list waits for its inputs,
    /// runs in order and signals once if any output has external consumers.
    /// Route publisher and Compact train pairs remain indivisible.
    pub fn prepare_tpc_trains(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_optimized(Fusion::Trains, bind)
    }

    /// Extend [`Self::prepare_tpc_trains`] with a shared scheduler barrier
    /// for adjacent independent single-tile MME products and TPC lists.
    /// Preserves incoming waits, both groups' outgoing signals and Compact
    /// route fences. This permits concurrent work without promising overlap.
    pub fn prepare_independent(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_optimized(Fusion::Independent, bind)
    }

    fn prepare_optimized(
        &mut self,
        policy: Fusion,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.state.check_healthy()?;
        self.session.dev.check_chain_pools()?;
        self.prepare_with(
            Signaling::Fused {
                table: None,
                depth: self.session.compute.state.sos_num,
                policy,
            },
            bind,
        )
    }

    /// Prepare 1 to 16 independent MME → TPC → MME triples for one stock
    /// publication. In each consecutive triple starting at node `i`, supply
    /// `Gemm`, `Tpc`, `Gemm` with `after` lists `[]`, `[i]`, `[i+1]`.
    /// Both products must fit one activation. The TPC must read the full
    /// first result and write a full input of the second product. Distinct
    /// triples may share read-only inputs. Prefetch the first kernel and
    /// each change. All other DAG storage and authentication rules apply.
    ///
    /// [`Self::run`] drains the entire group once, with one compute credit
    /// per triple. Each barrier allocates and releases its own virtual SO set.
    pub fn prepare_chains(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.state.check_healthy()?;
        if self.has_compact_mme() {
            return Err("independent chains require stock SCAL".into());
        }
        self.session.dev.check_chain_pools()?;
        self.prepare_with(Signaling::Chains, bind)
    }

    // Qualification only. Run the existing single-chain API against the
    // very same verified pages and inputs. Compare bytes outside timing.
    pub(super) fn ordered_control(
        &mut self,
        program: &PreparedDag,
        chains: &[packets::MmeTpcMme],
    ) -> Result<(Duration, Duration)> {
        self.state.validate_prepared(program)?;
        let (span, image) = program.graph.image();
        let stride = packets::MmeTpcMme::COMMAND_BYTES;
        if self.has_compact_mme()
            || program.increments() as usize != chains.len()
            || span.bytes() != stride * chains.len() as u64
        {
            return Err("invalid ordered control".into());
        }
        for (i, chain) in chains.iter().enumerate() {
            let offset = stride * i as u64;
            let bytes = &image[offset as usize..][..stride as usize];
            if chain.image() != (span.subspan(offset, stride)?, bytes) {
                return Err("ordered control differs from resident image".into());
            }
        }
        check_sobs(self.sync.all_counters(), [0; 2])?;
        let start = Instant::now();
        let mut sum = Duration::ZERO;
        for chain in chains {
            sum += self.session.ordered(chain)?.drained;
        }
        let wall = start.elapsed();
        check_sobs(self.sync.all_counters(), [0; 2])?;
        Ok((wall, sum))
    }

    pub(super) fn check_kernel_image(&mut self, code: StagedKernel, image: &[u8]) -> Result<()> {
        self.state.check_healthy()?;
        if !self.state.staged_kernels.contains(&code) || self.session.download(code.span)? != image
        {
            return Err("resident kernel image mismatch".into());
        }
        Ok(())
    }

    /// Group independent producers and partition one Compact schedule into
    /// complete synchronous windows below the live completion depth. One
    /// table, command allocation and set of SOB thresholds span all windows.
    /// Requires at least one Compact train. An indivisible group that needs
    /// the full depth or more is rejected before any command upload.
    pub fn prepare_windowed(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_with(
            Signaling::Windowed(WindowPolicy {
                depth: self.session.compute.state.sos_num,
                pair_relays: false,
            }),
            bind,
        )
    }

    /// Like [`Self::prepare_windowed`], optionally co-dispatching a static
    /// TPC signal with the next static MME relay that waits for it. The
    /// producer work, consumer work and all fence packets remain separate.
    /// Ineligible edges retain the original grouped dispatches.
    pub fn prepare_paired_relays(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_with(
            Signaling::Windowed(WindowPolicy {
                depth: self.session.compute.state.sos_num,
                pair_relays: true,
            }),
            bind,
        )
    }

    fn prepare_with(
        &mut self,
        signaling: Signaling,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.state.check_healthy()?;
        let nodes = {
            let binder = DagBinder { state: &self.state };
            bind(&binder)?
        };
        let (first_page, pages, compact_slot, graph) =
            self.state.plan_dag(&nodes, &self.sync.pool, signaling)?;
        // Verify CCB encoding and CG depth fit before any command-page DMA.
        self.session.preflight_graph(&graph)?;
        let (span, image) = graph.image();
        let stage = (|| -> Result<()> {
            self.session.upload(span, image)?;
            if self.session.download(span)? != image {
                return Err("DAG command page readback mismatch".into());
            }
            if let Some(plan) = graph.compact_plan() {
                self.session.upload(plan.table_span, &plan.table_bytes)?;
                if self.session.download(plan.table_span)? != plan.table_bytes {
                    return Err("Compact MME run-table readback mismatch".into());
                }
                for &z_span in &plan.passthrough_zero_spans {
                    if self.session.download(z_span)?.iter().any(|&b| b != 0) {
                        return Err(
                            "Compact MME passthrough slot bytes must be zero before prepare".into(),
                        );
                    }
                }
            }
            Ok(())
        })();
        if let Err(e) = stage {
            self.state.taint();
            return Err(e);
        }
        self.state
            .commit_prepared(first_page, pages, compact_slot, graph)
    }

    /// Re-read a prepared DAG's command pages (and Compact MME run table when
    /// applicable) from device memory and verify they remain byte-for-byte identical.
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
        if let Some(plan) = program.graph.compact_plan() {
            let tbl = match self.session.download(plan.table_span) {
                Ok(d) => d,
                Err(e) => {
                    self.state.taint();
                    return Err(e);
                }
            };
            if tbl != plan.table_bytes {
                self.state.taint();
                return Err("Compact MME run table changed after execution".into());
            }
        }
        Ok(())
    }

    // Reset MME ARC `wd_seq` back to 0 using a single 0-WD static MME NOP with
    // `CTRL_FLAG_RESET_ON_DISPATCH_ECB` in `MODE_PASSTHROUGH`. Used only when
    // switching into a multi-dispatch Compact DAG from a misaligned `wd_seq`.
    fn reset_mme_wd_seq(&mut self) -> Result<Duration> {
        let nop_page = self
            .state
            .compact
            .as_ref()
            .ok_or("missing Compact MME reset page")?
            .reset_nop_page;
        let program_bytes = std::mem::size_of_val(&packets::qman_nop()) as u32;
        let job = packets::Job {
            group: Group::Mme,
            program: nop_page.address(),
            program_bytes,
            context: None,
            ecb: (nop_page.address() + RESET_ECB_OFFSET as u64) as u32,
            per_engine: false,
            completions: self.session.mme.num_completions,
        };
        let reset_cfg = G2cfMmeCtrlV1 {
            mode: MODE_PASSTHROUGH,
            flags: CTRL_FLAG_RESET_ON_DISPATCH_ECB,
            ..Default::default()
        };
        let before = self
            .mme
            .as_mut()
            .ok_or("missing MME ARC pair")?
            .apply(reset_cfg)?;
        let mut ccb = self.session.compute.builder()?;
        ccb.compute(
            self.session.compute.info.index,
            self.session.compute.completion(),
            &[job],
        )?;
        let timing = self.session.compute.submit(&self.session.dev, ccb, 1)?;
        let after = self.mme.as_ref().ok_or("missing MME ARC pair")?.read()?;
        check_activation(before, after, true)?;
        Ok(timing.drained)
    }

    fn prepare_mme<const PROFILE: bool>(
        &mut self,
        program: &PreparedDag,
        prior: Option<[G2cfMmeCtrlV1; 2]>,
        profile: &mut RunProfile,
    ) -> Result<Option<[G2cfMmeCtrlV1; 2]>> {
        let Some(pair) = &mut self.mme else {
            return Ok(None);
        };
        let Some(plan) = program.graph.compact_plan() else {
            self.active_compact_program = None;
            let active = pair.active_config();
            return if active.mode != MODE_PASSTHROUGH || active.flags != 0 {
                let start = PROFILE.then(Instant::now);
                let snapshot = pair.restore_passthrough()?;
                if let Some(t) = start {
                    profile.mme_apply = t.elapsed();
                }
                Ok(Some(snapshot))
            } else {
                prior.map_or_else(|| pair.read(), Ok).map(Some)
            };
        };
        let key = (program.generation, program.slot_id);
        let cur = prior.map_or_else(|| pair.read(), Ok)?;
        if cur[0].wd_seq != cur[1].wd_seq {
            return Err("MME ARC 31/32 wd_seq diverged before submission".into());
        }
        let mut cfg = plan.cfg;
        let origin = if plan.resets_wd_seq {
            // Single-dispatch plans reset at every ECB, including the final signal.
            Some(0)
        } else {
            cursor_start(cur[0].wd_seq, plan.total_mme_wds, prior.is_some())
        };
        if let Some(start) = origin {
            cfg.wd_seq_start = start;
            if self.active_compact_program == Some(key) && pair.same_active_config(cfg) {
                return Ok(Some(cur));
            }
        } else {
            self.active_compact_program = None;
            let start = PROFILE.then(Instant::now);
            let drained = self.reset_mme_wd_seq()?;
            if let Some(t) = start {
                profile.reset_submit_to_drain = drained;
                profile.mme_reset = t.elapsed();
            }
        }
        let start = PROFILE.then(Instant::now);
        let applied = self
            .mme
            .as_mut()
            .ok_or("missing MME ARC pair")?
            .apply(cfg)?;
        check_activation(cur, applied, origin.is_none())?;
        if let Some(t) = start {
            profile.mme_apply = t.elapsed();
        }
        self.active_compact_program = Some(key);
        Ok(Some(applied))
    }

    fn taint_and_restore(&mut self) {
        self.state.taint();
        self.active_compact_program = None;
        if let Some(pair) = &mut self.mme {
            let _ = pair.restore_passthrough();
        }
    }

    fn validate_for_execution(&self, programs: &[&PreparedDag]) -> Result<()> {
        self.state.validate_sequence(programs)?;
        if let Some(pair) = &self.mme {
            pair.check_report_capacity(programs.iter().map(|p| p.graph.windows.len().max(1)))?;
        }
        Ok(())
    }

    /// Execute a prepared DAG with resident operands. Opt-in G2R1 uses one
    /// private RX per drained window. Wait synchronously for exact V3 CG drain, verify
    /// all eight private SM2 SOBs (and per-ARC MME counters when opened with
    /// Compact MME), and reset the two used SOBs to zero. A multi-dispatch
    /// graph may first need a drained zero-WD cursor reset. Its credit is
    /// counted in compute_increments. Timings cover the graph itself.
    pub fn run(&mut self, program: &PreparedDag) -> Result<RunReport> {
        self.validate_for_execution(&[program])?;
        self.run_validated::<false>(program, &program.graph, None)
            .map(|(r, _, _)| r)
    }

    /// Execute a nonempty ordered slice, including repeats, with a separate
    /// synchronous drain per window and report per graph. Validate every handle before
    /// publishing anything. Only within this call, the previous verified
    /// zero readback and ARC snapshots serve as the next idle preflight.
    /// A subsequent multi-dispatch Compact table can align its first slot
    /// during activation. The first graph and an impending cursor wrap may
    /// still require a reset credit, included in the affected report.
    ///
    /// Stops at the first error. Already executed graphs are not rolled back.
    /// Use separate [`Self::run`] calls for intervening host operations.
    pub fn run_sequence(&mut self, programs: &[&PreparedDag]) -> Result<Vec<RunReport>> {
        self.validate_for_execution(programs)?;
        let mut reports = Vec::with_capacity(programs.len());
        let mut prior = None;
        for program in programs {
            let (report, drained, _) =
                self.run_validated::<false>(program, &program.graph, prior)?;
            reports.push(report);
            prior = Some(drained);
        }
        Ok(reports)
    }

    pub(super) fn profile_run(&mut self, program: &PreparedDag) -> Result<(RunReport, RunProfile)> {
        let start = Instant::now();
        self.validate_for_execution(&[program])?;
        let validation = start.elapsed();
        let (report, _, mut profile) = self.run_validated::<true>(program, &program.graph, None)?;
        profile.validation = validation;
        Ok((report, profile))
    }

    fn run_validated<const PROFILE: bool>(
        &mut self,
        program: &PreparedDag,
        commands: &Dag,
        prior: Option<Drained>,
    ) -> Result<(RunReport, Drained, RunProfile)> {
        self.publish_and_check::<PROFILE>(program, commands, prior)
            .inspect_err(|_| self.taint_and_restore())
    }

    // Only after the exact CG drain. Preserve cumulative thresholds on
    // intermediate windows. Independent G2R1 writers can run while the host
    // reads the eight SOBs. Charge overlapping time to the SOB phases once.
    fn check_window<const PROFILE: bool>(
        &mut self,
        expected: [u32; 2],
        final_window: bool,
        profile: &mut RunProfile,
    ) -> Result<([u32; 8], Option<[G2cfMmeCtrlV1; 2]>, Duration)> {
        let mut sobs = [0; 8];
        let mut spent = Duration::ZERO;
        let mut check = |session: &Session| -> Result<Duration> {
            let start = PROFILE.then(Instant::now);
            sobs = self.sync.all_counters();
            check_sobs(sobs, expected)?;
            let counters = start.map_or(Duration::ZERO, |t| t.elapsed());
            profile.counters += counters;
            // A virtual-only chain has no pending SOB clear.
            if final_window && sobs != [0; 8] {
                self.sync.clear_pair(&session.dev.api)?;
                spent = start.map_or(Duration::ZERO, |t| t.elapsed());
                profile.clear_readback += spent - counters;
            } else {
                spent = counters;
            }
            Ok(spent)
        };
        let cores = if let Some(pair) = &mut self.mme {
            Some(pair.read_boundary::<PROFILE>(
                &mut self.session,
                &mut profile.mme_readback,
                check,
            )?)
        } else {
            check(&self.session)?;
            None
        };
        Ok((sobs, cores, spent))
    }

    fn publish_and_check<const PROFILE: bool>(
        &mut self,
        program: &PreparedDag,
        commands: &Dag,
        prior: Option<Drained>,
    ) -> Result<(RunReport, Drained, RunProfile)> {
        let mut last = PROFILE.then(Instant::now);
        let mut elapsed = || {
            last.as_mut().map_or(Duration::ZERO, |t| {
                let now = Instant::now();
                now.duration_since(std::mem::replace(t, now))
            })
        };
        let mut profile = RunProfile::default();
        if prior.is_none() {
            check_sobs(self.sync.all_counters(), [0; 2])?;
        }
        profile.preflight = elapsed();
        let before_compute = self.session.counts()[0];
        let mme_before =
            self.prepare_mme::<PROFILE>(program, prior.and_then(|d| d.mme), &mut profile)?;
        profile.mme_setup = elapsed();
        // Pre-encode the whole sequence before the first publication. Keep
        // the common single-CCB path allocation-free outside its builder.
        let (ccb, prefix) = if commands.windows.is_empty() {
            (self.session.dag_ccb(commands)?, Vec::new())
        } else {
            let mut ccbs = self.session.dag_windows(commands)?;
            let last = ccbs.pop().ok_or("missing final DAG window")?;
            (last, ccbs)
        };
        profile.encoding = elapsed();
        let mut start = 0;
        let mut doorbell = Duration::ZERO;
        let mut drained = Duration::ZERO;
        // The following CCBs were encoded using this exact CG configuration.
        let depth = self.session.compute.state.sos_num;
        let cg = self.session.compute.completion();
        for (part, w) in prefix.into_iter().zip(&commands.windows) {
            let timing = self
                .session
                .compute
                .submit(&self.session.dev, part, w.end - start)?;
            let current = self.session.compute.completion();
            if depth != self.session.compute.state.sos_num
                || cg.index != current.index
                || cg.tdr != current.tdr
                || cg.force_order_inc != current.force_order_inc
            {
                return Err("compute completion configuration changed between windows".into());
            }
            start = w.end;
            doorbell += timing.doorbell;
            drained += timing.drained;
            profile.submission += elapsed();
            let (_, cores, spent) =
                self.check_window::<PROFILE>(w.counters, false, &mut profile)?;
            pair::check_progress(
                mme_before.ok_or("missing activation baseline")?,
                cores.ok_or("missing Compact MME owner")?,
                Some((false, w.routed, w.stock)),
                0,
            )?;
            profile.mme_check += elapsed() - spent;
        }
        let timing = self.session.compute.submit(
            &self.session.dev,
            ccb,
            program.graph.increments() - start,
        )?;
        profile.submission += elapsed();
        let (sobs, mme_after, spent) =
            self.check_window::<PROFILE>(program.graph.counters(), true, &mut profile)?;
        let (mme_patched, mme_skipped, mme_passthrough) = match (mme_before, mme_after) {
            (Some(before), Some(after)) => pair::check_dag_counters(
                before,
                after,
                program.graph.compact_plan(),
                program.graph.stock_mme_wds(),
            )?,
            (None, None) => (0, 0, program.graph.stock_mme_wds()),
            _ => return Err("inconsistent MME ARC ownership".into()),
        };
        profile.mme_check += elapsed() - spent;
        let report = RunReport {
            sobs,
            compute_increments: u32::try_from(self.session.counts()[0] - before_compute)?,
            doorbell: doorbell + timing.doorbell,
            submit_to_drain: drained + timing.drained,
            mme_patched,
            mme_skipped,
            mme_passthrough,
        };
        Ok((report, Drained { mme: mme_after }, profile))
    }

    /// Consume a [`PreparedDag`] while idle and return its command pages (and
    /// Compact MME run-table slot, if any) for checked reuse by future
    /// [`Self::prepare`] calls.
    pub fn release(&mut self, program: PreparedDag) -> Result<()> {
        if self.active_compact_program == Some((program.generation, program.slot_id)) {
            self.active_compact_program = None;
        }
        self.state.release_prepared(program)
    }

    /// Advance the command-pool generation while idle and reclaim all command
    /// pages and Compact MME run-table slots. Any previously prepared
    /// [`PreparedDag`] handles from earlier generations fail closed on use.
    pub fn reset_programs(&mut self) -> Result<()> {
        self.active_compact_program = None;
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

    /// Restore MME ARCs to `mode == 0` (when opened with Compact MME), unmap
    /// DCCM mappings, and close the exclusive SCAL context.
    pub fn close(mut self) -> Result<()> {
        let mut restore_err = None;
        if let Some(mut pair) = self.mme.take() {
            if let Err(e) = pair.restore_passthrough() {
                restore_err = Some(e);
            }
            drop(pair);
        }
        let close_res = self.session.dev.close();
        if let Some(e) = restore_err {
            return Err(e);
        }
        close_res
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

    #[test]
    fn guarded_reports_fit_between_h6_readback_and_reset() {
        let pool = Arena::hbm(SHARED_BASE, 4 * PAGE).unwrap().backing();
        let area = report_area(pool).unwrap();
        assert_eq!(area.bytes(), 768);
        assert!(area.address().is_multiple_of(CACHE_LINE));
        assert!(Span::disjoint(&[
            pool.subspan(0, PAGE).unwrap(),
            pool.subspan(PAGE, READBACK_BYTES).unwrap(),
            area,
            pool.subspan(2 * PAGE, PAGE).unwrap(),
            pool.subspan(3 * PAGE, PAGE).unwrap(),
        ]));
        assert!(report_area(pool.subspan(0, 2 * PAGE - 1).unwrap()).is_err());
    }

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
        ResidentState::new(global, SRAM_BYTES, shared, &sync_pool(), false).unwrap()
    }

    fn make_compact_state(base: u64, hbm_bytes: u64, shared_bytes: u64) -> ResidentState {
        let cfg = DagConfig {
            hbm_bytes,
            shared_bytes,
        };
        let global = Arena::hbm(base, cfg.total_hbm_bytes_compact().unwrap())
            .unwrap()
            .backing();
        let shared = Arena::hbm(SHARED_BASE, cfg.total_shared_bytes_compact().unwrap())
            .unwrap()
            .backing();
        ResidentState::new(global, SRAM_BYTES, shared, &sync_pool(), true).unwrap()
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
        let (first, pages, compact_slot, graph) =
            state.plan_dag(nodes, &sync_pool(), Signaling::PerNode)?;
        state.commit_prepared(first, pages, compact_slot, graph)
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
    fn h6_admission_fails_closed_when_missing_stale_or_foreign_and_admits_mixed_dag_when_verified()
    {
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
        let a_24 = state
            .alloc_data(Memory::Hbm, 24 * 64 * 2, CACHE_LINE)
            .unwrap();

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
                .bind_tpc_launch(
                    staged_h6,
                    &h6_k,
                    &h6_tensors,
                    &[],
                    h6_space,
                    Cache::Prefetch
                )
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
            .bind_tpc_launch(
                staged_h6,
                &h6_k,
                &h6_tensors,
                &[],
                h6_space,
                Cache::Prefetch,
            )
            .unwrap();
        assert!(h6_launch.needs_h6());
        assert!(h6_launch.small_vlm());
        let h6_warm = state
            .bind_tpc_launch(
                staged_h6,
                &h6_k,
                &h6_tensors,
                &[],
                h6_space,
                Cache::Resident,
            )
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
        let programs = [&prog_tf, &prog_mixed, &prog_tf];
        state.validate_sequence(&programs).unwrap();
        let proof = state.h6_verified.take();
        assert!(state.validate_sequence(&programs).is_err());
        state.h6_verified = proof;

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
    fn reject_stale_or_unexpected_signals_in_every_private_sob() {
        for used in [[0, 0], [4, 48]] {
            let mut actual = [0; 8];
            actual[..2].copy_from_slice(&used);
            check_sobs(actual, used).unwrap();
            for i in 0..8 {
                let mut bad = actual;
                bad[i] ^= 1;
                assert!(check_sobs(bad, used).is_err());
            }
        }
    }

    #[test]
    fn chain_slots_accept_exact_capacity_and_require_live_ownership() {
        let mut state = make_state(4 << 20, MIN_SHARED_BYTES);
        let kernel = table_free_kernel();
        let staged = stage_offline(&mut state, &kernel);
        let mut row = || {
            state
                .alloc_data(Memory::Sram, 8192, CACHE_LINE)
                .unwrap()
                .span()
        };
        let [a, b, x, y, z] = std::array::from_fn(|_| row());
        let matrix = |v: Span| Bf16Matrix::new(v.address(), v.bytes(), 64);
        let product = |src, dst| {
            Operation::Gemm(Gemm::bf16(64, 64, 64, matrix(src), matrix(b), matrix(dst)).unwrap())
        };
        let t = DagBinder { state: &state }
            .tpc_launch(
                staged,
                &kernel,
                &[x, y].map(|v| Tensor::dense(v, &[128, 32]).unwrap()),
                &[0x4000],
                IndexSpace {
                    base: [0; 5],
                    grid: [1, 32, 1, 1, 1],
                    box_size: [1, 2, 1, 1, 1],
                    first_tpc: 0,
                },
                Cache::Prefetch,
            )
            .unwrap();
        let nodes = [
            Node {
                op: product(a, x),
                after: vec![],
            },
            Node {
                op: Operation::Tpc(t),
                after: vec![0],
            },
            Node {
                op: product(y, z),
                after: vec![1],
            },
        ];
        let plan = |s: &ResidentState| s.plan_dag(&nodes, &sync_pool(), Signaling::Chains);
        // Leave exactly two adjacent command pages, less than the generic DAG bound.
        let free = state.shared.free_command_pages();
        state
            .shared
            .commit_command_slot(2, free - 2, u64::MAX)
            .unwrap();
        state.staged_kernels.clear();
        assert!(plan(&state).is_err());
        assert_eq!(state.shared.free_command_pages(), 2);
        state.staged_kernels.push(staged);
        let automatic = |s: &ResidentState| {
            s.plan_dag(
                &nodes,
                &sync_pool(),
                Signaling::Fused {
                    table: None,
                    depth: 128,
                    policy: Fusion::Chains,
                },
            )
        };
        let (start, size, _, auto) = automatic(&state).unwrap();
        assert_eq!((start, size, auto.fused_chains()), (0, 2, 1));
        let (first, pages, table, graph) = plan(&state).unwrap();
        assert_eq!(auto.image(), graph.image());
        assert_eq!((first, pages, table), (0, 2, None));
        let p = state.commit_prepared(first, pages, table, graph).unwrap();
        assert!(plan(&state).is_err());
        assert!(automatic(&state).is_err());
        state.validate_prepared(&p).unwrap();
        assert!(
            make_state(4 << 20, MIN_SHARED_BYTES)
                .validate_prepared(&p)
                .is_err()
        );
        state.reset_programs().unwrap();
        assert!(state.validate_prepared(&p).is_err());
        assert!(plan(&state).is_ok());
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

        // Repeated handles get independent trace pages and keep their
        // original recipe images. Only the contiguous free tail is usable.
        assert!(state.trace_scratch(0).is_err());
        assert!(state.trace_scratch(59).is_err());
        let scratch = state.trace_scratch(2).unwrap();
        let mut traced = Vec::new();
        for i in 0..2 {
            let page = scratch.subspan(i * PAGE, PAGE).unwrap();
            let dag = prog_a.graph.marked(page).unwrap();
            assert_eq!(dag.increments(), prog_a.increments());
            assert_eq!(dag.counters(), prog_a.counters());
            assert_eq!(dag.image().0, page);
            assert!(!page.overlaps(prog_a.command_span()));
            assert!(!page.overlaps(prog_b.command_span()));
            traced.push(dag);
        }
        assert_ne!(traced[0].image().1, traced[1].image().1);
        assert!(
            prog_a
                .graph
                .marked(prog_a.command_span().subspan(0, PAGE).unwrap())
                .is_err()
        );
        assert_eq!(state.shared.free_command_pages(), 58);

        // Release prog_a and prepare prog_c (4 pages) -> reuses prog_a's exact pages!
        state.release_prepared(prog_a).unwrap();
        assert_eq!(state.shared.free_command_pages(), 62);
        assert!(state.trace_scratch(59).is_err());
        assert!(state.trace_scratch(58).is_ok());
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
        state.validate_sequence(&[&p1, &p1, &p2, &p1]).unwrap();
        assert!(state.validate_sequence(&[]).is_err());
        assert!(state.validate_sequence(&[&p1, &prog_c]).is_err());
        let mut other = prepare_offline(&mut state, &make_chain(c1, 1)).unwrap();
        other.owner_id = next_owner_id();
        assert!(state.validate_sequence(&[&p1, &other]).is_err());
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
        assert!(
            cg_total > 128 * 8,
            "expected >1024 CG increments, got {cg_total}"
        );
        assert!(wrapped_ring, "expected 64 KiB CCB ring wraparound, pi={pi}");
        state.taint();
        assert!(state.validate_sequence(&[&p1, &p2]).is_err());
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
        assert!(
            progs
                .iter()
                .all(|p| !p.command_span().overlaps(staged.span()))
        );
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
        assert_eq!(
            plan_hbm_segments(64 << 20, 32 << 30).unwrap(),
            vec![64 << 20]
        );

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
        assert!(
            ResidentState::new_segmented(h6, &[seg_hits_h6], SRAM_BYTES, shared, &pool).is_err()
        );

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
        let ok =
            ResidentState::new_segmented(h6, &[seg_a, seg_b], SRAM_BYTES, shared, &pool).unwrap();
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
        assert_eq!(
            (cross_4g.address() >> 32) + 1,
            (cross_4g.address() + cross_4g.bytes()) >> 32
        );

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
        let _sp2 = state
            .alloc_data(Memory::Hbm, target_hi - cur2, 4096)
            .unwrap();
        let hi_buf = state.alloc_data(Memory::Hbm, 65536, 4096).unwrap();
        assert_eq!(hi_buf.address(), target_hi);
        assert!(hi_buf.address() - user_base > 70_340_165_120);
        assert_eq!(
            state
                .check_data_transfer(hi_buf, 4096, 16384)
                .unwrap()
                .address(),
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
        assert!(
            seg_state
                .alloc_data(Memory::Hbm, (24u64 << 30) + 4096, 4096)
                .is_err()
        );
        assert!(!seg_state.tainted);

        // Fill across all three segments seamlessly.
        let s0_a = seg_state
            .alloc_data(Memory::Hbm, 20u64 << 30, 4096)
            .unwrap();
        assert!(seg0.contains(s0_a.span()));
        // Next 20 GiB won't fit in seg0 (4 GiB left) -> seamlessly routes to seg1!
        let s1_a = seg_state
            .alloc_data(Memory::Hbm, 20u64 << 30, 4096)
            .unwrap();
        assert!(seg1.contains(s1_a.span()));
        // Next 20 GiB routes to seg2!
        let s2_a = seg_state
            .alloc_data(Memory::Hbm, 20u64 << 30, 4096)
            .unwrap();
        assert!(seg2.contains(s2_a.span()));
        // Smaller 3 GiB fits into seg0's leftover 4 GiB (first-fit)!
        let s0_b = seg_state.alloc_data(Memory::Hbm, 3u64 << 30, 4096).unwrap();
        assert!(seg0.contains(s0_b.span()));
        // Transfer check works across all 3 segments, and rejects out-of-bounds.
        assert!(
            seg_state
                .check_data_transfer(s2_a, (19u64 << 30) + 4096, 8192)
                .is_ok()
        );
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
        assert_eq!((u64::from(w[4])) | (u64::from(w[5]) << 32), a_lo.address());
        assert_eq!((u64::from(w[6])) | (u64::from(w[7]) << 32), b_4g.address());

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
        for target in [
            a_lo.address(),
            b_4g.address(),
            out_32g.address(),
            hi_tpc_out.address(),
        ] {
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

    #[test]
    fn realign_before_sequence_wrap_or_a_partial_run() {
        assert_eq!(cursor_start(0, 129, false), Some(0));
        assert_eq!(cursor_start(258, 129, false), Some(0));
        assert_eq!(cursor_start(1, 129, false), None);
        assert_eq!(cursor_start(1, 129, true), Some(1));
        for width in [1, 2, 16, 17, 18, 64, 129, 4096] {
            for seq in [0, 1, width - 1, width, width + 1, u32::MAX - width] {
                let start = cursor_start(seq, width, true).unwrap();
                assert!(start < width && start <= seq);
                // Mirror firmware poll_indirect_cfg and claim_index. Include
                // the first WD and traversal back to slot zero on replay.
                for slot in 0..=width {
                    assert_eq!((seq + slot - start) % width, slot % width);
                }
                if seq + width <= u32::MAX - width {
                    assert_eq!(cursor_start(seq + width, width, true), Some(start));
                }
            }
            for prior in [false, true] {
                assert_eq!(cursor_start(u32::MAX - width + 1, width, prior), None);
            }
        }
    }

    #[test]
    fn activation_requires_stable_cursor_and_all_counters_on_both_cores() {
        let before = [G2cfMmeCtrlV1 {
            wd_seq: 7,
            ..Default::default()
        }; 2];
        check_activation(before, before, false).unwrap();
        assert!(check_activation(before, before, true).is_err());
        check_activation(before, [G2cfMmeCtrlV1::default(); 2], true).unwrap();
        for i in 0..2 {
            for field in 0..4 {
                let mut after = before;
                match field {
                    0 => after[i].wd_seq += 1,
                    1 => after[i].patched_count += 1,
                    2 => after[i].skipped_count += 1,
                    _ => after[i].passthrough_count += 1,
                }
                assert!(check_activation(before, after, false).is_err());
            }
        }
    }

    #[test]
    fn compact_reserve_is_separate_even_with_segmented_large_hbm() {
        let cfg = DagConfig {
            hbm_bytes: MAX_HBM_BYTES,
            ..Default::default()
        };
        assert!(cfg.total_hbm_bytes_compact().is_err());
        let private = Arena::hbm(HBM_BASE, H6_BYTES + COMPACT_RESERVE_BYTES)
            .unwrap()
            .backing();
        let shared = Arena::hbm(SHARED_BASE, cfg.total_shared_bytes_compact().unwrap())
            .unwrap()
            .backing();
        let segments = [2u64, 28, 54].map(|gb| {
            Arena::hbm(HBM_BASE + (gb << 30), 24 << 30)
                .unwrap()
                .backing()
        });
        let make = |ss: &[Span]| {
            ResidentState::from_pools(private, ss, SRAM_BYTES, shared, &sync_pool(), true)
        };
        let mut state = make(&segments).unwrap();
        assert_eq!(state.hbm.capacity(), 72 << 30);
        let route = state.alloc_compact_routes(256).unwrap();
        assert!(private.contains(route.span()));
        assert!(!state.hbm.contains(route.span()));
        assert!(state.check_data_transfer(route, 0, 256).is_ok());
        assert!(make(&[private.subspan(H6_BYTES, COMPACT_RESERVE_BYTES).unwrap()]).is_err());
    }

    #[test]
    fn compact_capacity_exhaustion_and_high_slot_reuse() {
        let mut state = make_compact_state(HBM_BASE, 16 << 20, 2 << 20);
        let routes = state.alloc_compact_routes(COMPACT_ROUTE_BYTES).unwrap();
        let a = state.alloc_data(Memory::Hbm, 4096, PAGE).unwrap();
        let b = state.alloc_data(Memory::Hbm, 4 << 20, PAGE).unwrap();
        let c = state.alloc_data(Memory::Hbm, 2048, PAGE).unwrap();
        let nodes = [Node {
            op: Operation::CompactMme(
                CompactTrain::packed(
                    2048,
                    1024,
                    1,
                    1,
                    &[(1, Input::Bf16)],
                    a.span(),
                    b.span(),
                    1,
                    c.span(),
                    routes.subspan(0, 4).unwrap(),
                )
                .unwrap(),
            ),
            after: vec![],
        }];
        // A grouped request must preserve Compact's terminal static ECB.
        let (_, _, _, grouped) = state
            .plan_dag(&nodes, &sync_pool(), Signaling::Grouped)
            .unwrap();
        let (_, _, _, control) = state
            .plan_dag(&nodes, &sync_pool(), Signaling::PerNode)
            .unwrap();
        assert_eq!(grouped.image(), control.image());
        assert_eq!(grouped.counters(), [2, 0]);
        assert_eq!(grouped.increments(), control.increments());
        let mut programs = Vec::new();
        for i in 0..128 {
            let p = prepare_offline(&mut state, &nodes).unwrap();
            let table = p.graph.compact_plan().unwrap().table_span;
            assert_eq!(p.compact_table_slot, Some(i));
            assert_eq!(table.address() + (128 - i as u64) * PAGE, routes.address());
            assert!(!table.overlaps(routes.span()));
            programs.push(p);
        }
        let free = state.shared.free_command_pages();
        assert!(free >= 2);
        assert!(
            state
                .plan_dag(&nodes, &sync_pool(), Signaling::PerNode)
                .is_err()
        );
        assert_eq!(state.shared.free_command_pages(), free);
        let last = programs.pop().unwrap();
        let old_id = last.slot_id;
        let compact = state.compact.as_mut().unwrap();
        assert!(compact.commit_table_slot(127, old_id + 1).is_err());
        assert!(compact.release_table_slot(127, old_id + 1).is_err());
        state.release_prepared(last).unwrap();
        let replacement = prepare_offline(&mut state, &nodes).unwrap();
        assert_eq!(replacement.compact_table_slot, Some(127));
        assert_ne!(replacement.slot_id, old_id);
        let compact = state.compact.as_mut().unwrap();
        assert!(compact.release_table_slot(127, old_id).is_err());
        state.validate_prepared(&replacement).unwrap();
        let sequence = [&programs[0], &replacement];
        state.validate_sequence(&sequence).unwrap();
        state
            .compact
            .as_mut()
            .unwrap()
            .release_table_slot(127, replacement.slot_id)
            .unwrap();
        assert!(state.validate_sequence(&sequence).is_err());
        state
            .compact
            .as_mut()
            .unwrap()
            .commit_table_slot(127, replacement.slot_id)
            .unwrap();
        for p in &programs {
            state.validate_prepared(p).unwrap();
        }
        state.reset_programs().unwrap();
        assert!(state.validate_prepared(&replacement).is_err());
        assert_eq!(state.compact.as_ref().unwrap().free_table_slots(), 128);
    }

    #[test]
    fn compact_mme_resident_state_gates_capability_handles_256mib_boundary_and_reuses_tables() {
        use crate::tpc::U32_ROUTE;
        use g2cf_proto::mme_indirect::G2CF_HBM_WINDOW_SIZE;

        // Stock state fails closed on compact route allocation and compact trains.
        let mut stock = make_state(16 << 20, 1 << 20);
        assert!(!stock.has_compact_mme());
        assert!(stock.alloc_compact_routes(256).is_err());

        // Compact state near a 256 MiB boundary still places table_pool + route_arena in ONE window!
        let near_boundary =
            0x1001_6000_8000_0000 + u64::from(G2CF_HBM_WINDOW_SIZE) - H6_BYTES - 65536;
        let mut state = make_compact_state(near_boundary, 2 << 30, 1 << 20);
        assert!(state.has_compact_mme());
        let c = state.compact.as_ref().unwrap();
        assert_eq!(
            c.table_pool.address() >> 28,
            c.route_backing.address() >> 28
        );
        assert_eq!(
            c.table_pool.address() >> 28,
            (c.route_backing.address() + c.route_backing.bytes() - 1) >> 28
        );
        assert_eq!(c.free_table_slots(), COMPACT_TABLE_SLOTS);

        // Allocate 256-matrix BF16 banks for BOTH 2048x1024 and 512x2048 in HBM,
        // plus resident routes in the Compact window and A/C buffers.
        let b_up = state
            .alloc_data(Memory::Hbm, 256 * 2048 * 1024 * 2, PAGE)
            .unwrap();
        let b_down = state
            .alloc_data(Memory::Hbm, 256 * 512 * 2048 * 2, PAGE)
            .unwrap();
        let route_src = state.alloc_data(Memory::Hbm, 512, CACHE_LINE).unwrap();
        let route_buf = state.alloc_compact_routes(512).unwrap();
        // Data transfers on route_buf work cleanly and stay isolated from private table_pool.
        assert!(state.check_data_transfer(route_buf, 0, 256).is_ok());
        assert!(state.check_data_transfer(route_buf, 256, 256).is_ok());
        assert!(state.check_data_transfer(route_buf, 512, 4).is_err());

        let a_up = state
            .alloc_data(Memory::Hbm, 64 * 8 * 2048 * 2, CACHE_LINE)
            .unwrap();
        let c_up = state
            .alloc_data(Memory::Hbm, 64 * 8 * 1024 * 2, CACHE_LINE)
            .unwrap();
        let a_down = state
            .alloc_data(Memory::Hbm, 64 * 8 * 512 * 2, CACHE_LINE)
            .unwrap();
        let c_down = state
            .alloc_data(Memory::Hbm, 64 * 8 * 2048 * 2, CACHE_LINE)
            .unwrap();

        static ROUTE_TEXT: [u8; 32] = [0; 32];
        let mut spec = U32_ROUTE;
        spec.text_sha384 = sha384(&ROUTE_TEXT);
        let route_auth = spec
            .authenticate(Kernel::binary(&ROUTE_TEXT).unwrap())
            .unwrap();
        let staged_route = stage_offline(&mut state, &route_auth);

        // Prepare prog_up (TPC route writer -> Compact 2048x1024) and prog_down
        // (reusing the exact same 256-byte route_buf -> Compact 512x2048).
        let routes_64 = route_buf.subspan(0, 256).unwrap();
        let tpc = state
            .bind_tpc_launch(
                staged_route,
                &route_auth,
                &[
                    Tensor::dense(route_src.subspan(0, 256).unwrap(), &[64, 1]).unwrap(),
                    Tensor::dense(routes_64, &[64, 1]).unwrap(),
                ],
                &[64, 255],
                IndexSpace {
                    base: [0; 5],
                    grid: [1, 1, 1, 1, 1],
                    box_size: [1; 5],
                    first_tpc: 0,
                },
                Cache::Prefetch,
            )
            .unwrap();
        let train_up = state
            .bind_compact_train(
                2048,
                1024,
                8,
                64,
                &[(64, Input::Bf16)],
                a_up.span(),
                b_up.span(),
                256,
                2048 * 1024 * 2,
                c_up.span(),
                routes_64,
            )
            .unwrap();
        let train_down = state
            .bind_compact_train(
                512,
                2048,
                8,
                64,
                &[(64, Input::Bf16)],
                a_down.span(),
                b_down.span(),
                256,
                512 * 2048 * 2,
                c_down.span(),
                routes_64,
            )
            .unwrap();
        let prog_up = prepare_offline(
            &mut state,
            &[
                Node {
                    op: Operation::Tpc(tpc),
                    after: vec![],
                },
                Node {
                    op: Operation::CompactMme(train_up),
                    after: vec![0],
                },
            ],
        )
        .unwrap();
        let prog_down = prepare_offline(
            &mut state,
            &[Node {
                op: Operation::CompactMme(train_down),
                after: vec![],
            }],
        )
        .unwrap();
        assert!(prog_up.uses_compact_mme());
        assert!(prog_down.uses_compact_mme());
        assert_eq!(
            state.compact.as_ref().unwrap().free_table_slots(),
            COMPACT_TABLE_SLOTS - 2
        );
        state.validate_prepared(&prog_up).unwrap();
        state.validate_prepared(&prog_down).unwrap();

        // Release prog_up frees both command pages AND its Compact run-table slot!
        let old_id = prog_up.slot_id;
        let old_tbl = prog_up.graph.compact_plan().unwrap().table_span;
        state.release_prepared(prog_up).unwrap();
        assert_eq!(
            state.compact.as_ref().unwrap().free_table_slots(),
            COMPACT_TABLE_SLOTS - 1
        );
        state.validate_prepared(&prog_down).unwrap();

        // Preparing a replacement Compact DAG reuses the exact freed table slot
        // address while minting a strictly fresh `slot_id` so the runtime always
        // re-publishes `cfg_seq` to snapshot the new run table into MME DCCM.
        let train_up2 = state
            .bind_compact_train(
                2048,
                1024,
                8,
                64,
                &[(64, Input::Bf16)],
                a_up.span(),
                b_up.span(),
                256,
                2048 * 1024 * 2,
                c_up.span(),
                routes_64,
            )
            .unwrap();
        let prog_up2 = prepare_offline(
            &mut state,
            &[Node {
                op: Operation::CompactMme(train_up2),
                after: vec![],
            }],
        )
        .unwrap();
        assert_eq!(prog_up2.graph.compact_plan().unwrap().table_span, old_tbl);
        assert_ne!(prog_up2.slot_id, old_id);

        // Reset reclaims remaining slots and invalidates stale handles.
        state.reset_programs().unwrap();
        assert_eq!(
            state.compact.as_ref().unwrap().free_table_slots(),
            COMPACT_TABLE_SLOTS
        );
        assert!(state.validate_prepared(&prog_down).is_err());
    }
}
