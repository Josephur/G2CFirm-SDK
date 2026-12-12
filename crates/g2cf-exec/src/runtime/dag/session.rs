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

/// Minimum caller-selected global HBM data capacity (1 MiB).
pub const MIN_HBM_BYTES: u64 = 1 << 20;
/// Maximum caller-selected global HBM data capacity (32 GiB).
pub const MAX_HBM_BYTES: u64 = 32 << 30;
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
        self.hbm_bytes
            .checked_add(H6_BYTES)
            .ok_or("HBM capacity overflow")?;
        self.shared_bytes
            .checked_add(SETUP_PAGES * PAGE)
            .ok_or("shared capacity overflow")?;
        Ok(self)
    }

    fn total_hbm_bytes(self) -> Result<u64> {
        self.validate()?;
        Ok(self.hbm_bytes + H6_BYTES)
    }

    fn total_shared_bytes(self) -> Result<u64> {
        self.validate()?;
        Ok(self.shared_bytes + SETUP_PAGES * PAGE)
    }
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

/// Pure, hardware-independent ownership and admission state for one
/// [`DagSession`]. Kept separate from SCAL FFI so every invariant can be
/// exhaustively unit-tested offline.
struct ResidentState {
    owner_id: u64,
    h6_reserved: Span,
    h6_verified: Option<VerifiedH6>,
    h6_readback: Span,
    hbm_backing: Span,
    hbm: Arena,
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
    fn new(
        global_hbm: Span,
        sram_bytes: u64,
        full_shared: Span,
        pool: &SyncPool,
    ) -> Result<Self> {
        if !Span::disjoint(&[global_hbm, full_shared]) {
            return Err("overlapping global and shared HBM pools".into());
        }
        let sram_arena = Arena::sram(sram_bytes)?;
        let sram_backing = sram_arena.backing();
        if !Span::disjoint(&[global_hbm, full_shared, sram_backing]) {
            return Err("overlapping HBM and SRAM pools".into());
        }
        if !global_hbm.address().is_multiple_of(PAGE)
            || !full_shared.address().is_multiple_of(PAGE)
        {
            return Err("unaligned live SCAL pools".into());
        }
        let h6_reserved = global_hbm.subspan(0, H6_BYTES)?;
        let user_hbm_bytes = global_hbm
            .bytes()
            .checked_sub(H6_BYTES)
            .filter(|&n| n >= MIN_HBM_BYTES)
            .ok_or("global HBM pool too small")?;
        let user_hbm = global_hbm.subspan(H6_BYTES, user_hbm_bytes)?;
        let hbm = Arena::hbm(user_hbm.address(), user_hbm.bytes())?;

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
            hbm_backing: user_hbm,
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
        let arena = match memory {
            Memory::Hbm => &mut self.hbm,
            Memory::Sram => &mut self.sram,
        };
        let span = arena.persistent(bytes, alignment)?;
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
        let backing = match buf.memory {
            Memory::Hbm => self.hbm_backing,
            Memory::Sram => self.sram_backing,
        };
        if !backing.contains(target)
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
    /// addresses from a previous session.
    pub fn open(config: DagConfig) -> Result<Self> {
        let total_hbm = config.total_hbm_bytes()?;
        let total_shared = config.total_shared_bytes()?;
        let session = Session::acquire_sized(Images::Stock, total_hbm, total_shared)?;
        let shared = session.shared_span()?;
        let sync = Resources::discover(&session.dev)?;
        if sync.all_counters() != [0; 8] {
            return Err("private DAG counters already in use".into());
        }
        let state = ResidentState::new(session.hbm, session.sram.bytes(), shared, &sync.pool)?;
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

    /// Remaining unallocated bytes in the caller's global HBM data arena.
    pub fn hbm_remaining(&self) -> u64 {
        self.state.hbm.remaining()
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
                hbm_bytes: 1 << 30,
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
        let big_a = state.alloc_data(Memory::Hbm, 24 << 20, CACHE_LINE).unwrap();
        let big_b = state.alloc_data(Memory::Hbm, 24 << 20, CACHE_LINE).unwrap();
        assert!(big_b.address() - state.hbm_backing.address() >= 24 << 20);
        assert!(big_b.address() + big_b.bytes() - state.hbm_backing.address() == 48 << 20);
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
        let wrong_span = state.hbm_backing.subspan(0, H6_BYTES).unwrap();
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
}
