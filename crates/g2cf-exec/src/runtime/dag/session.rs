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
pub use crate::packets::dag::SramFootprint;
use crate::{
    arena::{Arena, CACHE_LINE, Span},
    packets::{
        self, Group, SyncPool,
        dag::{
            CompactOwner, CompactTrain, Dag, DagCompactPlan, DispatchInfo, DynamicBaseLayout,
            DynamicBaseSlot, EarlyEnd, Fusion, GraphNodes, KernelBinding, MmeContextDmaStats, Node,
            Operation, OwnerPlan, ParallelGemm, ScheduleReport, Signaling, WindowPolicy,
            dynamic_bases::PREFIX_STATIC_ECB_OFFSET, needs_table,
        },
        h6::{READBACK_BYTES, VerifiedH6},
    },
    runtime::{
        compute::mme::pair::{self, MmeReportPending, Pair, RouteRefusal, check_activation},
        sync::ALL_SOBS,
    },
    tpc::{Authenticated, Cache, Coefficients, H6_BYTES, IndexSpace, KERNEL_BYTES, Launch, Tensor},
};
use g2cf_mme_desc::Input;
use g2cf_proto::mme_indirect::{
    CAP_COMPACT_EARLY_END, COMPACT_MAX_RUNS, COMPACT_RUN_BYTES, CTRL_FLAG_RESET_ON_DISPATCH_ECB,
    G2CF_HBM_WINDOW_MASK, G2CF_HBM_WINDOW_SIZE, G2CF_MME_CTRL_SIZE, G2cfMmeCtrlV1,
    MODE_PASSTHROUGH,
};
use std::num::NonZeroU32;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

mod capacity;
pub use capacity::{
    DagConfig, HBM_APERTURE_BYTES, MAX_COMPACT_SHARED_BYTES, MAX_COMPACT_WIDE_SHARED_BYTES,
    MAX_HBM_BYTES, MAX_SHARED_BYTES, MAX_STOCK_SHARED_BYTES, MAX_STOCK_WIDE_SHARED_BYTES,
    MIN_HBM_BYTES, MIN_SHARED_BYTES,
};
pub(in crate::runtime) use capacity::Storage;
use capacity::{
    COMPACT_RESERVE_BYTES, COMPACT_ROUTE_BYTES, COMPACT_TABLE_BYTES, COMPACT_WINDOW_NEED, PAGE,
    SegmentPlan,
};
mod spans;
use spans::{HbmPool, SharedPool, check_reserved_words, disjoint_route_writes, overlaps_reserved};
mod budget;
pub use budget::{CommandFootprint, StockCommandPlan};
mod reservation;
pub use reservation::{DagBreakdown, DagLimits, DagProfile, DagReservation};
mod choice;
pub use choice::{DagCandidate, PoolFree};
pub(in crate::runtime) use choice::{Request, first_fit};
mod exchange;
mod flights;
pub use flights::{Flight, FlightBank, FlightProfile, FlightQueue, FlightReport, PreparedFlight};
mod prefetch;
mod profiles;
pub use prefetch::{
    PrefetchSession, PreparedPrefetch, WeightPlacement, WeightSchedule, WeightStaging,
};
mod sequence;
pub use sequence::{
    CoreSightRun, DeviceMarkers, PreparedQueueTrace, PreparedSplitQueueTrace, ProfiledRun,
    QueueCapture, QueueProfile, SequenceProfile, SplitQueueCapture, SplitQueueProfile,
    SplitWorkerInterval, WindowTimeline, WindowTiming, WorkerInterval,
};

// The H6 register readback uses the first 768 B of private page 1. Keep
// the G2R1 pair and both guards on that page, outside the command pool.
fn report_area(shared: Span) -> Result<Span> {
    use pair::reports::{GUARD, GUARDED};
    const START: u64 = PAGE / 2 - GUARD as u64;
    const _: () = assert!(START >= READBACK_BYTES && START + GUARDED as u64 <= PAGE);
    Ok(shared.subspan(PAGE, PAGE)?.subspan(START, GUARDED as u64)?)
}

const RESET_ECB_OFFSET: usize = 2304;

/// Setup policy for Compact MME execution on a [`DagSession`].
///
/// [`CompactSetupPolicy::default`] is the recommended policy and is what a
/// Compact session starts with: `share_identical_tables`,
/// `carry_verified_idle_state`, `fast_profile_select` and `end_trains_early`
/// are on. Each was faster in its measurements on HL-225 and every drained
/// window still verifies both complete MME ARC records and all private SOBs.
/// The three remaining fields stay off because they have a cost:
/// `allow_nonzero_initial_cursor` was slower on an unchanged table on one
/// image, `parallel_setup_readback` needs a second host CPU for its helper
/// thread, and `end_fused_trains_early` was slower.
///
/// [`CompactSetupPolicy::NONE`] turns every option off: entry cursor reset,
/// serial setup MMIO readback, full post-select readback, one table per
/// program, and a fresh preflight on every call. A tainted session falls
/// back to it. Each field is independent so callers can turn options off or
/// measure them separately.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactSetupPolicy {
    /// Allow a multi-dispatch Compact graph at `run` or sequence entry to align
    /// its table to the freshly read idle `wd_seq` via a validated nonzero
    /// `wd_seq_start`, matching the origin rule already used for subsequent
    /// programs inside [`DagSession::run_sequence`]. Single-dispatch plans and
    /// impending `u32` cursor wraps still reset to zero. Every call still
    /// performs fresh SOB preflight, independent fresh idle ARC readback, and
    /// exact activation checks unless another field changes
    /// that boundary.
    pub allow_nonzero_initial_cursor: bool,
    /// Use a sleeping helper thread to acquire both complete 128-byte MME ARC
    /// control blocks concurrently during idle setup, activation, reset, and
    /// stock mode-0 transitions, while keeping G2R1 completion reports (or the
    /// configured window readback mode) after every drained window. Explicit
    /// [`DagSession::mme_counters`] snapshots, G2R1 probes/audits, taint
    /// recovery, and teardown remain serial. Enabling requires at least two
    /// available host CPUs. Failure leaves the prior policy unchanged.
    pub parallel_setup_readback: bool,
    /// Skip the post-acknowledgement 2×128-byte MMIO control-block readback
    /// after warm G2P1 `SELECT` and `DESELECT` profile transitions once both
    /// MME ARCs acknowledge the command cleanly, deriving the activation
    /// baseline from the prior verified snapshot plus the requested
    /// configuration. Never applies to `INSTALL`, `EVICT`, `EVICT_ALL`, or the
    /// `DESELECT` performed inside [`DagSession::evict_compact_profiles`].
    ///
    /// Verified at select time under this policy:
    /// - The prior idle snapshot `cur` matches the active configuration and
    ///   boot state (`check_pair`), with identical `wd_seq` on both ARCs.
    /// - Firmware verifies idle queues/DMA/LBU, `STATE_RUN`, zero faults and
    ///   status, `cfg_seq == ack_seq`, `arc_num`/`engine_index`, exact
    ///   `expected_wd_seq == wd_seq`, monotonic G2P1 sequence, valid slot and
    ///   wrap headroom, and HBM2 window register readback before mirroring the
    ///   new configuration into G2M1 and publishing `ack == cmd`.
    /// - The host verifies `ack == cmd`, `status == 0`, and the exact expected
    ///   `state_info` word (`installed_mask`, active slot, `used_runs`) on
    ///   both ARCs, then validates the derived snapshot against `check_pair`
    ///   and `check_activation`.
    ///
    /// Not read back over MMIO at select time under this policy:
    /// - The full 128-byte G2M1 control blocks on ARC 31 and ARC 32
    ///   (`heartbeat`, mirrored configuration words, `wd_seq`, counters,
    ///   `win_msb`/`win_lsb`/`win_ofs`, and trap diagnostics).
    ///
    /// Every subsequent drained window still verifies both complete 128-byte
    /// G2M1 records (via G2R1 report or MMIO) against the active configuration,
    /// boot window/caps, and derived counter/cursor baseline; any mismatch
    /// fails closed and taints the session.
    pub fast_profile_select: bool,
    /// Reuse an existing immutable Compact MME run-table slot when a newly
    /// prepared Compact DAG produces byte-identical run-table records and an
    /// identical `G2cfMmeCtrlV1` configuration (every field outside the table
    /// HBM address, plus WD totals, reset behavior, and passthrough-zero route
    /// spans).
    ///
    /// At prepare time, the host still readback-verifies every byte of the
    /// live HBM table and every passthrough-zero span without rewriting the
    /// shared table. The table stays pinned and immutable until the last
    /// referencing [`PreparedDag`] is released or [`DagSession::reset_programs`]
    /// is called; once reclaimed, its table ID is never reused. Switching
    /// between programs sharing a table satisfies the exact `(generation,
    /// table_id)` and `same_active_config` check and skips the G2M1 config
    /// handshake on any Compact MME image without needing G2P1 profiles.
    pub share_identical_tables: bool,
    /// Retain the verified drained idle state (zeroed private SM2 SOBs and
    /// on Compact, both verified 128-byte MME ARC snapshots) across consecutive checked
    /// calls (`run`, `run_sequence`, and profiled/traced sequence methods) on
    /// this exclusive [`DagSession`], eliding the entry SOB preflight and
    /// initial MME ARC `read_setup()` on the next call.
    ///
    /// Cleared immediately on taint and on every call that can change ARC,
    /// SOB, policy, profile, report, command-pool, kernel, H6, or reset state
    /// (`set_compact_setup_policy`, `set_mme_completion_reports`,
    /// `set_parallel_mme_readback`, `install_h6`, `restore_mme_passthrough`,
    /// `install_compact_profiles`, `evict_compact_profiles`, `stage_kernel`,
    /// `prepare*`, `verify_program`, `release`, `reset_programs`,
    /// `prepare_queue_trace`, `release_queue_trace`, `ordered_control`,
    /// `set_selective_clear`, `set_verified_idle_reuse` and `set_completion_spin_limit`). Preserved
    /// across successful data-only `upload`/`download` transfers
    /// (which use PDMA only and taint on error).
    ///
    /// Independent of `allow_nonzero_initial_cursor`: an entry call with
    /// `allow_nonzero_initial_cursor == false` still requires a zero cursor
    /// origin (resetting when misaligned), and impending `u32` cursor wraps
    /// always force a drained reset. Every drained window still verifies all
    /// eight private SOBs and any active 128-byte MME ARC records against
    /// the carried baseline and taints the session on any mismatch.
    pub carry_verified_idle_state: bool,
    /// Complete the empty slots at the end of a routed train with a single
    /// packet per engine in programs prepared from now on. Needs an MME image
    /// that reports `CAP_COMPACT_EARLY_END` and has no effect on others.
    ///
    /// Results, completion objects and all counters stay the same. It applies
    /// to trains whose work descriptors share one context, which excludes the
    /// interleaved slots of a pipelined list.
    ///
    /// Programs in which more than one routed train in six has a TPC program
    /// of its own that publishes its route words keep a packet per slot. The
    /// early end was slower there. See [`Self::end_fused_trains_early`].
    pub end_trains_early: bool,
    /// Extend [`Self::end_trains_early`] to every program, whatever its share
    /// of trains with a publishing TPC program of their own. Such a train
    /// took up to 8 µs longer on HL-225, so measure before turning this on.
    /// No effect without `end_trains_early`.
    pub end_fused_trains_early: bool,
}

impl CompactSetupPolicy {
    fn early_end(self) -> EarlyEnd {
        match (self.end_trains_early, self.end_fused_trains_early) {
            (false, _) => EarlyEnd::Never,
            (true, false) => EarlyEnd::WhereFaster,
            (true, true) => EarlyEnd::Always,
        }
    }

    /// Every option off. Use it to opt out of the defaults or as the
    /// baseline arm of a measurement.
    pub const NONE: Self = Self {
        allow_nonzero_initial_cursor: false,
        parallel_setup_readback: false,
        fast_profile_select: false,
        share_identical_tables: false,
        carry_verified_idle_state: false,
        end_trains_early: false,
        end_fused_trains_early: false,
    };
}

impl Default for CompactSetupPolicy {
    /// The recommended policy: every option that was faster in all recorded
    /// measurements and needs no extra host resource.
    fn default() -> Self {
        Self {
            fast_profile_select: true,
            share_identical_tables: true,
            carry_verified_idle_state: true,
            end_trains_early: true,
            ..Self::NONE
        }
    }
}

// For a multi-dispatch table the firmware selects (wd_seq - start) % wds.
// Within one checked sequence — or at entry when opted in — we can align its
// origin at the ordinary config handshake. A full traversal leaves the same
// origin on replay. None requests the drained zero-WD reset, including before
// any u32 wrap or zero-width defense-in-depth guard.
fn cursor_start(seq: u32, wds: u32, allow_nonzero: bool) -> Option<u32> {
    if wds == 0 {
        return None;
    }
    seq.checked_add(wds)?;
    let start = seq % wds;
    (allow_nonzero || start == 0).then_some(start)
}

fn compact_cursor_origin(
    cur_wd_seq: u32,
    total_mme_wds: u32,
    resets_wd_seq: bool,
    prior: bool,
    policy: CompactSetupPolicy,
) -> Option<u32> {
    if resets_wd_seq {
        // Single-dispatch plans reset at every ECB, including the final signal.
        Some(0)
    } else {
        cursor_start(
            cur_wd_seq,
            total_mme_wds,
            prior || policy.allow_nonzero_initial_cursor,
        )
    }
}

// Only descriptors read the active Compact table, so a program without any
// can leave it for the next Compact program. The drained counter check still
// expects no progress on either ARC and rejects a stray descriptor.
fn leaves_mme_idle(graph: &Dag) -> bool {
    graph.compact_plan().is_none() && graph.stock_mme_wds() == 0
}

// The firmware needs 64-byte alignment and has no page rule. Whole 128-byte
// ARC cache lines keep a table from sharing a line with its neighbors.
const COMPACT_TABLE_LINES: usize = (COMPACT_TABLE_BYTES / CACHE_LINE) as usize;
const COMPACT_LINE_RUNS: usize = CACHE_LINE as usize / COMPACT_RUN_BYTES;

/// The process has used all nonzero DAG session identifiers. Opening another
/// session would allow an old handle to match a new owner. This error can be
/// downcast from the open result and occurs before device acquisition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DagOwnerIdExhausted;

impl std::fmt::Display for DagOwnerIdExhausted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DAG session owner identifiers exhausted")
    }
}

impl std::error::Error for DagOwnerIdExhausted {}

// Consume the reservation once. A failed open burns its ID too. The counter
// publishes no other state, so only atomic uniqueness needs synchronization.
#[derive(Debug)]
struct OwnerId(u64);

impl OwnerId {
    fn reserve() -> Result<Self> {
        static LAST_OWNER_ID: AtomicU64 = AtomicU64::new(0);
        Self::take(&LAST_OWNER_ID)
    }

    fn take(last: &AtomicU64) -> Result<Self> {
        let mut previous = last.load(Ordering::Relaxed);
        loop {
            let id = previous.checked_add(1).ok_or(DagOwnerIdExhausted)?;
            match last.compare_exchange_weak(previous, id, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return Ok(Self(id)),
                Err(current) => previous = current,
            }
        }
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

// Constructed only after exact drain, all eight private SOBs checked and
// confirmed zero, and (if present) both 128-byte MME ARC records verified.
// Carried within an uninterrupted `run_sequence` and, when
// `CompactSetupPolicy::carry_verified_idle_state` is opted in, across
// consecutive checked calls on the same exclusive owner until invalidated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Drained {
    mme: Option<[G2cfMmeCtrlV1; 2]>,
}

fn check_sobs<const N: usize>(actual: [u32; 8], used: [u32; N]) -> Result<()> {
    let mut expected = [0; 8];
    expected[..N].copy_from_slice(&used);
    if actual != expected {
        return Err(format!("DAG SOBs {actual:?}, expected {expected:?}").into());
    }
    Ok(())
}

// Bits of the private SOB words that one post-drain check reads. Every word
// without an audit interval and on each run that completes one. A run in
// between reads the words it signals. Unread words count as zero, so
// [check_sobs] still requires the exact value of every word read.
fn words_to_check(expected: [u32; 4], interval: Option<NonZeroU32>, unaudited: u32) -> u8 {
    match interval {
        Some(n) if unaudited.saturating_add(1) < n.get() => {
            (0..4).fold(0, |mask, i| mask | u8::from(expected[i] != 0) << i)
        }
        _ => ALL_SOBS,
    }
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
    /// Time from a fully drained window to the next doorbell, including
    /// host verification. Zero when only the final drain is requested.
    pub inter_window_gap: Duration,
    /// Credit pacing, only present for an explicitly streamed submission.
    pub streaming: Option<StreamStats>,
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
    compact_table_id: Option<u64>,
    first_page: usize,
    pages: usize,
    h6_table: Option<Span>,
    // Sorted, non-overlapping writes in the private table's HBM2 window.
    // Another graph can reserve zero-valued route slots after preparation.
    route_window_writes: Box<[Span]>,
    sram_footprint: SramFootprint,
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

    /// Selected groups and rejected chain matches for [DagSession::prepare_planned].
    pub fn schedule_report(&self) -> Option<&ScheduleReport> {
        self.graph.schedule_report()
    }

    /// Map each schedule dispatch to work, a static signal or a relay.
    /// Index this slice with the program-local worker interval's dispatch.
    /// Available even when the caller selected a fixed-order schedule.
    pub fn dispatch_map(&self) -> Option<&[DispatchInfo]> {
        self.graph.dispatch_map()
    }

    /// Original input nodes of one work dispatch, in its issue order.
    /// Static lists and out-of-range indices return None.
    pub fn dispatch_nodes(&self, dispatch: usize) -> Option<&[usize]> {
        self.graph.dispatch_nodes(dispatch)
    }

    /// Decode the original ranked lists for an independent activity manifest.
    /// Call [`DagSession::verify_program`] to check the device copy as well.
    pub fn edma_issues(&self) -> Result<Vec<crate::packets::dag::EdmaIssue>> {
        Ok(self.graph.edma_issues()?)
    }

    pub fn increments(&self) -> u32 {
        self.graph.increments()
    }

    /// Exact graph credits per synchronous publication in order. An optional
    /// cursor reset before the graph is separate from these increments.
    pub fn window_increments(&self) -> Vec<u32> {
        self.graph.window_increments()
    }

    pub fn counters(&self) -> [u32; 2] {
        self.graph.counters()
    }

    /// Physical worker count even when MME command processors retire
    /// the short counters before the host checks them.
    pub fn edma_workers(&self) -> u32 {
        self.graph.edma_workers()
    }

    pub fn edma_counter(&self) -> u32 {
        self.graph.edma_counter()
    }

    /// Private eDMA contributions at pool offsets 2 and 3.
    pub fn edma_counters(&self) -> [u32; 2] {
        self.graph.edma_counters()
    }

    pub fn three_way_dispatches(&self) -> usize {
        self.graph.three_way_dispatches()
    }

    pub fn command_span(&self) -> Span {
        self.graph.image().0
    }

    pub(super) fn image_bytes(&self) -> &[u8] {
        self.graph.image().1
    }

    /// SHA-384 of the sealed, unmarked command pages on the host, including
    /// the per-processor static programs and dynamic work contexts. Useful
    /// for comparing two builds with the same buffer addresses. This omits
    /// dispatch metadata, kernel text and external tables. Use
    /// [DagSession::verify_program] for a separate device readback.
    pub fn command_sha384(&self) -> [u8; 48] {
        g2cf_proto::crypto::sha384(self.image_bytes())
    }

    pub fn command_pages(&self) -> usize {
        self.pages
    }

    pub fn needs_h6(&self) -> bool {
        self.graph.needs_h6()
    }

    /// See [Dag::updates_outputs]. Run the complete program each time.
    pub fn updates_outputs(&self) -> bool {
        self.graph.updates_outputs()
    }

    /// Sum of referenced static MME program bytes for each processor in this
    /// unmarked graph. Counts repeated references and in-list gates. Excludes
    /// static-only signals and relays. This is not a bus traffic measurement.
    pub fn mme_static_program_bytes(&self) -> Result<[u64; 2]> {
        Ok(self.graph.mme_static_program_bytes()?)
    }

    /// Independent accounting of MME dynamic ECB context loads and WDs decoded
    /// directly from this unmarked graph's command image.
    pub fn mme_context_dma_stats(&self) -> Result<MmeContextDmaStats> {
        Ok(self.graph.mme_context_dma_stats()?)
    }

    /// Number of Compact Mode 3 run records in this prepared DAG's table, or
    /// `None` for stock DAGs.
    pub fn compact_records(&self) -> Option<u32> {
        self.graph.compact_records()
    }

    pub fn uses_compact_mme(&self) -> bool {
        self.graph.uses_compact_mme()
    }

    /// True if both prepared DAGs share the same immutable Compact MME run
    /// table on the same session and command-pool generation.
    pub fn shares_compact_table(&self, other: &PreparedDag) -> bool {
        self.owner_id == other.owner_id
            && self.generation == other.generation
            && self.compact_table_id.is_some()
            && self.compact_table_id == other.compact_table_id
    }

    /// Declared per-launch dynamic base register slots, or empty for a static
    /// [`PreparedDag`].
    pub fn dynamic_slots(&self) -> &[DynamicBaseSlot] {
        self.graph
            .dynamic_bases()
            .map_or(&[], |plan| plan.slots())
    }

    /// True if this [`PreparedDag`] declares per-launch dynamic base slots
    /// and must be launched via [`DagSession::run_with_bases`] or
    /// [`DagSession::run_sequence_with_bases`].
    pub fn has_dynamic_bases(&self) -> bool {
        self.graph.dynamic_bases().is_some()
    }

    /// Which compute engine groups (`[MME, TPC, eDMA]`) reference dynamic base
    /// slots in this [`PreparedDag`].
    pub fn dynamic_active_groups(&self) -> [bool; 3] {
        self.graph
            .dynamic_bases()
            .map_or([false; 3], |plan| plan.active_groups())
    }

    /// Dedicated 4 KiB shared-HBM prefix page holding per-launch
    /// `QMAN_WR64_BASE_ADDR*` updates and immutable ECBs, if dynamic.
    pub fn dynamic_prefix_page(&self) -> Option<Span> {
        self.graph.dynamic_bases().map(|plan| plan.prefix_page())
    }

    /// Authoritative SRAM footprint of this prepared DAG (merged union of all
    /// validated SRAM operand accesses against the owning session's SRAM
    /// capacity).
    pub const fn sram_footprint(&self) -> SramFootprint {
        self.sram_footprint
    }
}

fn normalized_compact_cfg(mut cfg: G2cfMmeCtrlV1) -> [u8; G2CF_MME_CTRL_SIZE] {
    cfg.table_hbm_addr_lo = 0;
    cfg.table_hbm_addr_hi = 0;
    cfg.to_le_bytes()
}

struct CompactTableSlot {
    table_id: u64,
    lines: Range<usize>,
    span: Span,
    table_bytes: Vec<u8>,
    normalized_cfg: [u8; G2CF_MME_CTRL_SIZE],
    total_mme_wds: u32,
    compact_wds: u32,
    passthrough_wds: u32,
    resets_wd_seq: bool,
    passthrough_zero_spans: Vec<Span>,
    refcount: usize,
}

impl CompactTableSlot {
    fn new(table_id: u64, lines: Range<usize>, plan: &DagCompactPlan) -> Self {
        Self {
            table_id,
            lines,
            span: plan.table_span,
            table_bytes: plan.table_bytes.clone(),
            normalized_cfg: normalized_compact_cfg(plan.cfg),
            total_mme_wds: plan.total_mme_wds,
            compact_wds: plan.compact_wds,
            passthrough_wds: plan.passthrough_wds,
            resets_wd_seq: plan.resets_wd_seq,
            passthrough_zero_spans: plan.passthrough_zero_spans.clone(),
            refcount: 1,
        }
    }

    fn matches(&self, plan: &DagCompactPlan) -> bool {
        self.refcount > 0
            && self.span.bytes() == plan.table_span.bytes()
            && self.table_bytes == plan.table_bytes
            && self.normalized_cfg == normalized_compact_cfg(plan.cfg)
            && self.total_mme_wds == plan.total_mme_wds
            && self.compact_wds == plan.compact_wds
            && self.passthrough_wds == plan.passthrough_wds
            && self.resets_wd_seq == plan.resets_wd_seq
            && self.passthrough_zero_spans == plan.passthrough_zero_spans
    }
}

/// Private Compact MME Mode 3 run-table pool and aligned caller route arena
/// guaranteed to occupy the same 256 MiB `ARC_REGION6_HBM2` window.
struct CompactState {
    table_pool: Span,
    // Table ID of each cache line, or zero when free.
    table_owner: Box<[u64]>,
    // In increasing ID order.
    table_slots: Vec<CompactTableSlot>,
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
            table_owner: vec![0; COMPACT_TABLE_LINES].into(),
            table_slots: Vec::new(),
            route_backing,
            route_arena,
            reset_nop_page,
        })
    }

    fn table_lines(bytes: u64) -> Result<usize> {
        if bytes == 0
            || bytes > u64::from(COMPACT_MAX_RUNS) * COMPACT_RUN_BYTES as u64
            || !bytes.is_multiple_of(COMPACT_RUN_BYTES as u64)
        {
            return Err("invalid Compact MME table size".into());
        }
        Ok(bytes.div_ceil(CACHE_LINE) as usize)
    }

    fn table_holes(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        let mut end = 0;
        self.table_owner
            .chunk_by(|&a, &b| (a == 0) == (b == 0))
            .filter_map(move |owners| {
                let start = end;
                end += owners.len();
                (owners[0] == 0).then_some(start..end)
            })
    }

    // The smallest hole that fits, and the lowest of equal holes, so that
    // small tables leave long holes whole. Runs after schedule validation.
    // The lines stay exclusive to the table through release or reset.
    fn find_table_slot(&self, bytes: u64) -> Result<Span> {
        let lines = Self::table_lines(bytes)?;
        let hole = self
            .table_holes()
            .filter(|hole| hole.len() >= lines)
            .min_by_key(|hole| hole.len())
            .ok_or(packets::PacketError::CompactTableSpace)?;
        Ok(self
            .table_pool
            .subspan(hole.start as u64 * CACHE_LINE, bytes)?)
    }

    fn find_matching_table_slot(&self, plan: &DagCompactPlan) -> Option<(u64, Span)> {
        self.table_slots.iter().find_map(|slot| {
            (slot.matches(plan)
                && self
                    .table_slot(slot.span, slot.table_id)
                    .is_ok_and(|lines| lines == slot.lines))
            .then_some((slot.table_id, slot.span))
        })
    }

    fn table_index(&self, table_id: u64) -> Option<usize> {
        self.table_slots
            .binary_search_by_key(&table_id, |slot| slot.table_id)
            .ok()
            .filter(|&i| self.table_slots[i].refcount > 0)
    }

    fn live_table_slot(&self, table_id: u64) -> Option<&CompactTableSlot> {
        self.table_index(table_id).map(|i| &self.table_slots[i])
    }

    fn table_slot(&self, table: Span, owner: u64) -> Result<Range<usize>> {
        if !self.table_pool.contains(table) || !table.address().is_multiple_of(CACHE_LINE) {
            return Err("invalid Compact MME table address".into());
        }
        let first = ((table.address() - self.table_pool.address()) / CACHE_LINE) as usize;
        let slot = first..first + Self::table_lines(table.bytes())?;
        if !self
            .table_owner
            .get(slot.clone())
            .is_some_and(|ids| ids.iter().all(|&id| id == owner))
        {
            return Err("Compact MME table ownership mismatch".into());
        }
        Ok(slot)
    }

    fn reset_table_slots(&mut self) {
        self.table_owner.fill(0);
        self.table_slots.clear();
    }

    fn free_table_runs(&self) -> usize {
        self.table_holes().map(|hole| hole.len()).sum::<usize>() * COMPACT_LINE_RUNS
    }

    fn largest_table_runs(&self) -> usize {
        let lines = self.table_holes().map(|hole| hole.len()).max().unwrap_or(0);
        (lines * COMPACT_LINE_RUNS).min(COMPACT_MAX_RUNS as usize)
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
    exchange_hbm: Option<Span>,
    shared: SharedPool,
    staged_kernels: Vec<StagedKernel>,
    // Live prepared DAG SRAM footprints keyed by monotonically increasing slot_id.
    prepared_sram: Vec<(u64, SramFootprint)>,
    generation: u64,
    next_slot_id: u64,
    tainted: bool,
    carried_idle: Option<Drained>,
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
        let private = Storage::new(compact_mme).private_bytes();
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

    #[cfg(test)]
    fn from_pools(
        private: Span,
        hbm_segments: &[Span],
        sram_bytes: u64,
        full_shared: Span,
        pool: &SyncPool,
        compact_mme: bool,
    ) -> Result<Self> {
        Self::from_reserved(
            OwnerId::reserve()?,
            private,
            hbm_segments,
            sram_bytes,
            full_shared,
            pool,
            compact_mme,
        )
    }

    fn from_reserved(
        owner: OwnerId,
        private: Span,
        hbm_segments: &[Span],
        sram_bytes: u64,
        full_shared: Span,
        pool: &SyncPool,
        compact_mme: bool,
    ) -> Result<Self> {
        let storage = Storage::new(compact_mme);
        let reserved = storage.private_bytes();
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
        let compact = if compact_mme {
            let reserve = private.subspan(H6_BYTES, storage.reserve_bytes())?;
            let reset = full_shared.subspan(2 * PAGE, PAGE)?;
            Some(CompactState::new(reserve, reset)?)
        } else {
            None
        };
        let setup = storage.setup_bytes();
        let user_shared_bytes = full_shared
            .bytes()
            .checked_sub(setup)
            .filter(|&n| n >= MIN_SHARED_BYTES)
            .ok_or("shared HBM pool too small")?;
        let user_shared = full_shared.subspan(setup, user_shared_bytes)?;
        let shared = SharedPool::new(user_shared)?;

        let mon0 = pool.monitor_plan(0, 0, 1, Group::Mme, None)?;
        let mon1 = pool.monitor_plan(1, 0, 1, Group::Mme, None)?;
        if mon0.configuration() != mon1.configuration() {
            return Err("incompatible SM2 monitor configuration".into());
        }

        Ok(Self {
            owner_id: owner.0,
            h6_reserved,
            h6_verified: None,
            h6_readback,
            compact,
            hbm,
            sram_backing,
            sram: sram_arena,
            data_buffers: Vec::new(),
            exchange_hbm: None,
            shared,
            staged_kernels: Vec::new(),
            prepared_sram: Vec::new(),
            generation: 1,
            next_slot_id: 1,
            tainted: false,
            carried_idle: None,
            monitor_config: mon0.configuration().to_vec(),
        })
    }

    fn is_tainted(&self) -> bool {
        self.tainted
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
        self.carried_idle = None;
    }

    pub(super) fn clear_carried_idle(&mut self) {
        self.carried_idle = None;
    }

    pub(super) fn take_carried_idle(&mut self, enabled: bool) -> Option<Drained> {
        let carried = self.carried_idle.take();
        if enabled && !self.tainted {
            carried
        } else {
            None
        }
    }

    pub(super) fn store_carried_idle(&mut self, enabled: bool, drained: Drained) {
        self.carried_idle = (enabled && !self.tainted).then_some(drained);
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
        self.carried_idle = None;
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

    // A prepared stock interval in a Compact program must remain zero,
    // including when a caller updates a larger allocation of route words.
    fn check_passthrough_upload(&self, target: Span, data: &[u8]) -> Result<()> {
        let Some(c) = &self.compact else {
            return Ok(());
        };
        for slot in &c.table_slots {
            check_reserved_words(target, data, &slot.passthrough_zero_spans)?;
        }
        Ok(())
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
                    || self.exchange_hbm.is_some_and(|b| b.contains(target))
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
        self.carried_idle = None;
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
        self.bind_tpc_launch_with_extra(staged, kernel, tensors, scalars, space, cache, &[])
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_tpc_launch_with_extra(
        &self,
        staged: StagedKernel,
        kernel: &Authenticated<'_>,
        tensors: &[Tensor],
        scalars: &[u32],
        space: IndexSpace,
        cache: Cache,
        extra_buffers: &[Span],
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
            let in_owned = self.data_buffers.iter().any(|b| b.contains(t.buffer))
                || extra_buffers.iter().any(|b| b.contains(t.buffer));
            if !in_owned || self.overlaps_private(t.buffer) {
                return Err("TPC tensor outside owned resident data buffers".into());
            }
        }
        let mut owned = Vec::with_capacity(self.data_buffers.len() + extra_buffers.len() + 1);
        owned.extend_from_slice(&self.data_buffers);
        owned.extend_from_slice(extra_buffers);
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

    #[cfg(test)]
    fn plan_dag(
        &self,
        nodes: &[Node],
        pool: &SyncPool,
        signaling: Signaling,
    ) -> Result<(usize, usize, Dag)> {
        let (first, pages, graph, shared) = self.plan_dag_with_sharing(
            &GraphNodes::plain(nodes),
            pool,
            signaling,
            false,
            EarlyEnd::Never,
        )?;
        if shared.is_some() {
            return Err("unexpected shared Compact MME table".into());
        }
        Ok((first, pages, graph))
    }

    #[cfg(test)]
    fn plan_dag_with_sharing(
        &self,
        input: &GraphNodes<'_>,
        pool: &SyncPool,
        signaling: Signaling,
        share_identical_tables: bool,
        early_end: EarlyEnd,
    ) -> Result<(usize, usize, Dag, Option<u64>)> {
        self.plan_dag_with_options(
            input,
            pool,
            signaling,
            share_identical_tables,
            early_end,
            None,
        )
    }

    fn plan_dag_with_options(
        &self,
        input: &GraphNodes<'_>,
        pool: &SyncPool,
        signaling: Signaling,
        share_identical_tables: bool,
        early_end: EarlyEnd,
        dynamic_bases: Option<&DynamicBaseLayout>,
    ) -> Result<(usize, usize, Dag, Option<u64>)> {
        self.check_healthy()?;
        let nodes = input.nodes;
        if matches!(
            signaling,
            Signaling::Fused {
                policy: Fusion::WindowedTiled,
                ..
            }
        ) && nodes
            .iter()
            .any(|n| matches!(n.op, Operation::CompactMme(_)))
        {
            return Err(
                "stock tiled windows exclude Compact MME trains, prepare them as another program"
                    .into(),
            );
        }
        if matches!(
            signaling,
            Signaling::Fused {
                policy: Fusion::ReusedContexts,
                ..
            }
        ) && self.compact.is_none()
        {
            return Err(
                "reused MME contexts require clean-room MME firmware (DagSession::open_compact_mme, open_compact_mme_reports, or open_compact_mme_sram_b)"
                    .into(),
            );
        }
        let max_pages = if dynamic_bases.is_some() {
            if matches!(signaling, Signaling::Chains) {
                Dag::chain_pages(nodes)?
                    .checked_add(1)
                    .ok_or(packets::PacketError::Length)?
            } else {
                Dag::page_count_dynamic(nodes)?
            }
        } else if matches!(signaling, Signaling::Chains) {
            Dag::chain_pages(nodes)?
        } else {
            Dag::page_count(nodes)?
        };
        let (mut first_page, mut slot_span) = self
            .shared
            .find_command_slot(max_pages, matches!(signaling, Signaling::Fused { .. }))
            .ok_or(packets::PacketError::CommandSpace)?;

        let h6 = self
            .h6_verified
            .as_ref()
            .filter(|v| v.matches(self.h6_reserved))
            .map(|v| (v, self.h6_reserved));

        // Validate the entire private table pool against all user buffers
        // and routes. The exact number of records depends on scheduled stock
        // intervals. No command or table upload occurs before placement.
        let compact = if needs_table(nodes) {
            Some(
                self.compact
                    .as_ref()
                    .ok_or("Compact MME DAG requires DagSession::open_compact_mme")?,
            )
        } else {
            None
        };
        let staged: Vec<_> = self.staged_kernels.iter().map(|k| k.binding()).collect();
        let owner = OwnerPlan::new(
            input,
            &self.data_buffers,
            &staged,
            pool,
            compact.map(|c| c.table_pool),
            signaling,
        )?
        .with_h6(h6)?
        .with_dynamic_bases(dynamic_bases)
        .with_sram_capacity(self.sram_backing.bytes());
        let mut graph = owner.compile(slot_span)?;
        // The bound picks a run far longer than a windowed image needs.
        // Encode again in the first run that fits the image, so that small
        // programs fill small holes and long runs stay whole. The size does
        // not depend on the address. Without a hole below there is no
        // second pass.
        if matches!(
            signaling,
            Signaling::Fused {
                policy: Fusion::WindowedTiled,
                ..
            }
        ) {
            let pages = graph.command_pages();
            if let Some((first, span)) = self
                .shared
                .find_command_slot(pages, false)
                .filter(|&(first, _)| first < first_page)
            {
                graph = owner.compile(span)?;
                (first_page, slot_span) = (first, span);
            }
        }
        graph.end_trains_early(early_end);
        let mut shared_table_id = None;
        if let Some(c) = compact {
            let plan = graph.compact_plan().ok_or("missing Compact MME plan")?;
            let matching = share_identical_tables
                .then(|| c.find_matching_table_slot(plan))
                .flatten();
            let table = if let Some((table_id, span)) = matching {
                shared_table_id = Some(table_id);
                span
            } else {
                c.find_table_slot(plan.table_span.bytes())?
            };
            graph.place_compact_table(c.table_pool, table)?;
        }
        let actual_bytes = graph.reserved_bytes();
        if actual_bytes == 0
            || !actual_bytes.is_multiple_of(PAGE)
            || actual_bytes > slot_span.bytes()
        {
            return Err("DAG command page count mismatch".into());
        }
        let actual_pages = (actual_bytes / PAGE) as usize;
        Ok((first_page, actual_pages, graph, shared_table_id))
    }

    fn table_slot(&self, graph: &Dag, owner: u64) -> Result<Option<Range<usize>>> {
        let Some(plan) = graph.compact_plan() else {
            return Ok(None);
        };
        let c = self
            .compact
            .as_ref()
            .ok_or("Compact MME plan on stock session")?;
        if plan.cfg.table_hbm_addr() != plan.table_span.address()
            || u64::from(plan.cfg.table_entries) * COMPACT_RUN_BYTES as u64
                != plan.table_span.bytes()
            || plan.table_bytes.len() as u64 != plan.table_span.bytes()
        {
            return Err("Compact MME table binding mismatch".into());
        }
        Ok(Some(c.table_slot(plan.table_span, owner)?))
    }

    #[cfg(test)]
    fn commit_prepared(
        &mut self,
        first_page: usize,
        pages: usize,
        graph: Dag,
    ) -> Result<PreparedDag> {
        self.commit_prepared_with_table(first_page, pages, graph, None)
    }

    fn commit_prepared_with_table(
        &mut self,
        first_page: usize,
        pages: usize,
        graph: Dag,
        shared_table_id: Option<u64>,
    ) -> Result<PreparedDag> {
        self.check_healthy()?;
        let slot_id = self.next_slot_id;
        let next = slot_id.checked_add(1).ok_or("slot id overflow")?;
        enum TableCommit {
            None,
            Fresh(Range<usize>),
            Shared(u64),
        }
        let table_commit = match (graph.compact_plan(), shared_table_id) {
            (None, None) => TableCommit::None,
            (None, Some(_)) => return Err("unexpected shared Compact MME table id".into()),
            (Some(_), None) => {
                let range = self
                    .table_slot(&graph, 0)?
                    .ok_or("missing Compact MME table slot")?;
                TableCommit::Fresh(range)
            }
            (Some(plan), Some(existing_id)) => {
                if existing_id == 0 {
                    return Err("invalid shared Compact MME table id".into());
                }
                let range = self
                    .table_slot(&graph, existing_id)?
                    .ok_or("missing shared Compact MME table slot")?;
                let c = self
                    .compact
                    .as_ref()
                    .ok_or("Compact MME plan on stock session")?;
                let slot = c
                    .live_table_slot(existing_id)
                    .ok_or("stale shared Compact MME table slot")?;
                if slot.lines != range
                    || slot.span != plan.table_span
                    || !slot.matches(plan)
                    || slot.refcount.checked_add(1).is_none()
                {
                    return Err("shared Compact MME table mismatch".into());
                }
                TableCommit::Shared(existing_id)
            }
        };
        let sram_footprint = graph.sram_footprint();
        if sram_footprint.capacity_bytes() != self.sram_backing.bytes() {
            return Err("prepared DAG SRAM footprint capacity mismatch".into());
        }
        self.shared
            .commit_command_slot(first_page, pages, slot_id)?;
        let compact_table_id = match table_commit {
            TableCommit::None => None,
            TableCommit::Fresh(range) => {
                let plan = graph
                    .compact_plan()
                    .ok_or("missing Compact MME plan during commit")?;
                let c = self
                    .compact
                    .as_mut()
                    .ok_or("Compact MME plan on stock session")?;
                c.table_owner[range.clone()].fill(slot_id);
                c.table_slots
                    .push(CompactTableSlot::new(slot_id, range, plan));
                Some(slot_id)
            }
            TableCommit::Shared(existing_id) => {
                let c = self
                    .compact
                    .as_mut()
                    .ok_or("Compact MME plan on stock session")?;
                let i = c
                    .table_index(existing_id)
                    .ok_or("missing shared Compact MME table slot during commit")?;
                c.table_slots[i].refcount += 1;
                Some(existing_id)
            }
        };
        self.prepared_sram.push((slot_id, sram_footprint));
        self.next_slot_id = next;
        self.carried_idle = None;
        let h6_table = graph.needs_h6().then_some(self.h6_reserved);
        Ok(PreparedDag {
            owner_id: self.owner_id,
            generation: self.generation,
            slot_id,
            compact_table_id,
            first_page,
            pages,
            h6_table,
            route_window_writes: Box::default(),
            sram_footprint,
            graph,
        })
    }

    fn validate_prepared(&self, program: &PreparedDag) -> Result<Option<Range<usize>>> {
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
        match (program.graph.compact_plan(), program.compact_table_id) {
            (None, None) => Ok(None),
            (None, Some(_)) | (Some(_), None) => Err("Compact MME table binding mismatch".into()),
            (Some(plan), Some(table_id)) => {
                if table_id == 0 {
                    return Err("invalid Compact MME table id".into());
                }
                let range = self
                    .table_slot(&program.graph, table_id)?
                    .ok_or("missing Compact MME table slot")?;
                let c = self
                    .compact
                    .as_ref()
                    .ok_or("Compact MME plan on stock session")?;
                let slot = c
                    .live_table_slot(table_id)
                    .ok_or("released or invalid Compact MME table slot")?;
                if slot.lines != range || slot.span != plan.table_span || !slot.matches(plan) {
                    return Err("Compact MME table metadata mismatch".into());
                }
                Ok(Some(range))
            }
        }
    }

    fn validate_sequence_allowing_dynamic(&self, programs: &[&PreparedDag]) -> Result<()> {
        if programs.is_empty() {
            return Err("empty resident DAG sequence".into());
        }
        for program in programs {
            self.validate_prepared(program)?;
        }
        Ok(())
    }

    fn validate_sequence(&self, programs: &[&PreparedDag]) -> Result<()> {
        self.validate_sequence_allowing_dynamic(programs)?;
        if programs.iter().any(|p| p.has_dynamic_bases()) {
            return Err(
                "PreparedDag has dynamic base slots; launch with run_with_bases or run_sequence_with_bases"
                    .into(),
            );
        }
        Ok(())
    }

    fn validate_dynamic_bindings(
        &self,
        program: &PreparedDag,
        bases: &[Span],
    ) -> Result<Option<(Span, Vec<u8>)>> {
        self.validate_prepared(program)?;
        let Some(plan) = program.graph.dynamic_bases() else {
            if !bases.is_empty() {
                return Err("static PreparedDag accepts no dynamic base bindings".into());
            }
            return Ok(None);
        };
        if bases.iter().any(|&span| self.overlaps_private(span)) {
            return Err("dynamic base span overlaps private session reservation".into());
        }
        let addrs = plan.validate_launch_bindings(bases, Some(&self.data_buffers))?;
        if let Some(c) = &self.compact {
            for (i, (&span, &slot)) in bases.iter().zip(plan.slots()).enumerate() {
                if (plan.slot_writes() >> i) & 1 != 0 {
                    let eff = span.subspan(0, slot.bytes)?;
                    if c.table_slots
                        .iter()
                        .any(|ts| overlaps_reserved(&[eff], &ts.passthrough_zero_spans))
                    {
                        return Err(
                            "dynamic base write overlaps a reserved Compact passthrough slot"
                                .into(),
                        );
                    }
                }
            }
        }
        if plan.prefix_increments() == 0 {
            return Ok(None);
        }
        Ok(Some(plan.build_prefix_upload(&addrs)?))
    }

    fn release_prepared(&mut self, program: PreparedDag) -> Result<Option<u64>> {
        let table = self.validate_prepared(&program)?;
        self.carried_idle = None;
        self.shared
            .release_command_slot(program.first_page, program.pages, program.slot_id)?;
        if let Ok(pos) = self
            .prepared_sram
            .binary_search_by_key(&program.slot_id, |&(id, _)| id)
        {
            self.prepared_sram.remove(pos);
        }
        let mut freed_table = None;
        if let (Some(c), Some(slot), Some(table_id)) =
            (&mut self.compact, table, program.compact_table_id)
        {
            let pos = c
                .table_index(table_id)
                .ok_or("missing Compact MME table slot during release")?;
            c.table_slots[pos].refcount -= 1;
            if c.table_slots[pos].refcount == 0 {
                c.table_owner[slot].fill(0);
                c.table_slots.remove(pos);
                freed_table = Some(table_id);
            }
        }
        Ok(freed_table)
    }

    fn reset_programs(&mut self) -> Result<()> {
        self.check_healthy()?;
        self.carried_idle = None;
        self.generation = self
            .generation
            .checked_add(1)
            .ok_or("program generation overflow")?;
        self.shared.reset_command_slots();
        self.prepared_sram.clear();
        if let Some(c) = &mut self.compact {
            c.reset_table_slots();
        }
        Ok(())
    }

    fn sram_capacity(&self) -> u64 {
        self.sram_backing.bytes()
    }

    fn sram_remaining(&self) -> u64 {
        self.sram.remaining()
    }

    fn sram_allocated(&self) -> u64 {
        self.sram_capacity().saturating_sub(self.sram_remaining())
    }

    fn prepared_sram_peak(&self) -> SramFootprint {
        let mut peak = SramFootprint::empty(self.sram_backing.bytes());
        for &(_, footprint) in &self.prepared_sram {
            peak = peak
                .peak(footprint)
                .expect("prepared DAG SRAM footprint matches session SRAM capacity");
        }
        peak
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
    /// Add checked producer edges within this ordered list of operations.
    /// Supply control edges explicitly, including effects outside declared
    /// tensor views. See [Dag::with_data_dependencies] for the contract.
    pub fn with_data_dependencies(&self, nodes: Vec<Node>) -> Result<Vec<Node>> {
        self.state.check_healthy()?;
        Ok(Dag::with_data_dependencies(
            nodes,
            &self.state.data_buffers,
        )?)
    }

    /// Infer edges before [DagSession::prepare_tiled_mixed_pipeline] or
    /// [DagSession::prepare_tiled_windows].
    /// See [Dag::with_tiled_dependencies] for the larger logical budget
    /// and the unchanged completion and command ring bounds.
    pub fn with_tiled_dependencies(&self, nodes: Vec<Node>) -> Result<Vec<Node>> {
        self.state.check_healthy()?;
        Ok(Dag::with_tiled_dependencies(
            nodes,
            &self.state.data_buffers,
        )?)
    }

    /// Infer edges before [DagSession::prepare_tiled_windows_reusing],
    /// [DagSession::prepare_tiled_mixed_pipeline_reusing], or
    /// [DagSession::prepare_mixed_pipeline_reusing] with the same `reuse`
    /// spans. See [Dag::with_tiled_reuse].
    pub fn with_tiled_reuse(&self, nodes: Vec<Node>, reuse: &[Span]) -> Result<Vec<Node>> {
        self.state.check_healthy()?;
        Ok(Dag::with_tiled_reuse(
            nodes,
            &self.state.data_buffers,
            reuse,
        )?)
    }

    /// Infer every tensor edge of both products. See
    /// [Dag::with_parallel_dependencies] for required control edges.
    pub fn with_parallel_dependencies(
        &self,
        nodes: Vec<Node>,
        pairs: &[ParallelGemm],
    ) -> Result<Vec<Node>> {
        self.state.check_healthy()?;
        Ok(Dag::with_parallel_dependencies(
            nodes,
            pairs,
            &self.state.data_buffers,
        )?)
    }

    /// Build a graph with optional overlap at designated adjacent pairs.
    /// See [Dag::with_adjacent_pairs] for the ordering and purity contract.
    pub fn with_adjacent_pairs(&self, nodes: Vec<Node>, ordered: &[usize]) -> Result<Vec<Node>> {
        self.state.check_healthy()?;
        Ok(Dag::with_adjacent_pairs(
            nodes,
            &self.state.data_buffers,
            ordered,
        )?)
    }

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

/// Checked helper passed into [`DagSession::prepare_dynamic`] closures.
///
/// Exposes the declared per-launch dynamic base slots (`QMAN_WR64_BASE_ADDR0..K-1`)
/// as disjoint prepare-time template [`Span`]s via [`Self::dynamic_span`] and
/// [`Self::dynamic_subspan`], while keeping all static resident-buffer and
/// staged-kernel checks intact.
pub struct DynamicDagBinder<'a> {
    state: &'a ResidentState,
    layout: &'a DynamicBaseLayout,
}

impl DynamicDagBinder<'_> {
    fn effective_buffers(&self) -> Vec<Span> {
        let mut all = Vec::with_capacity(self.state.data_buffers.len() + self.layout.slot_count());
        all.extend_from_slice(&self.state.data_buffers);
        all.extend_from_slice(self.layout.template_spans());
        all
    }

    /// Number of declared dynamic base slots (`1..=16`).
    pub fn dynamic_slot_count(&self) -> usize {
        self.layout.slot_count()
    }

    /// Declared dynamic base slot metadata (`bytes`, `align`) in slot order.
    pub fn dynamic_slots(&self) -> &[DynamicBaseSlot] {
        self.layout.slots()
    }

    /// Return the full prepare-time template [`Span`] for dynamic base `slot`.
    pub fn dynamic_span(&self, slot: u8) -> Result<Span> {
        Ok(self.layout.template_span(slot)?)
    }

    /// Return a bounds-checked subspan at `(byte_offset, byte_len)` inside
    /// dynamic base `slot`.
    pub fn dynamic_subspan(&self, slot: u8, byte_offset: u64, byte_len: u64) -> Result<Span> {
        Ok(self.layout.subspan(slot, byte_offset, byte_len)?)
    }

    /// True if the owning session currently holds a live verified H6
    /// installation.
    pub fn has_h6(&self) -> bool {
        self.state.has_h6()
    }

    /// True if the owning session was opened with verified Compact MME
    /// firmware on both MME ARCs.
    pub fn has_compact_mme(&self) -> bool {
        self.state.has_compact_mme()
    }

    /// Construct a checked TPC [`Launch`] bound to a kernel staged on this
    /// session and tensors inside resident data buffers or dynamic base slots.
    pub fn tpc_launch(
        &self,
        staged: StagedKernel,
        kernel: &Authenticated<'_>,
        tensors: &[Tensor],
        scalars: &[u32],
        space: IndexSpace,
        cache: Cache,
    ) -> Result<Launch> {
        self.state.bind_tpc_launch_with_extra(
            staged,
            kernel,
            tensors,
            scalars,
            space,
            cache,
            self.layout.template_spans(),
        )
    }

    /// Construct a checked Compact MME Mode 3 [`CompactTrain`] bound to static
    /// resident data buffers on this session (Compact MME operands cannot
    /// reference dynamic base slots).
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

    /// Infer checked producer edges across both static resident buffers and
    /// dynamic base template slots.
    pub fn with_data_dependencies(&self, nodes: Vec<Node>) -> Result<Vec<Node>> {
        self.state.check_healthy()?;
        Ok(Dag::with_data_dependencies(
            nodes,
            &self.effective_buffers(),
        )?)
    }

    /// Infer edges for tiled pipelines / tiled windows across static resident
    /// buffers and dynamic base template slots.
    pub fn with_tiled_dependencies(&self, nodes: Vec<Node>) -> Result<Vec<Node>> {
        self.state.check_healthy()?;
        Ok(Dag::with_tiled_dependencies(
            nodes,
            &self.effective_buffers(),
        )?)
    }

    /// Infer edges with explicit `reuse` spans across static resident buffers
    /// and dynamic base template slots.
    pub fn with_tiled_reuse(&self, nodes: Vec<Node>, reuse: &[Span]) -> Result<Vec<Node>> {
        self.state.check_healthy()?;
        Ok(Dag::with_tiled_reuse(
            nodes,
            &self.effective_buffers(),
            reuse,
        )?)
    }

    /// Infer parallel GEMM dependencies across static resident buffers and
    /// dynamic base template slots.
    pub fn with_parallel_dependencies(
        &self,
        nodes: Vec<Node>,
        pairs: &[ParallelGemm],
    ) -> Result<Vec<Node>> {
        self.state.check_healthy()?;
        Ok(Dag::with_parallel_dependencies(
            nodes,
            pairs,
            &self.effective_buffers(),
        )?)
    }

    /// Build a graph with optional overlap at designated adjacent pairs across
    /// static resident buffers and dynamic base template slots.
    pub fn with_adjacent_pairs(&self, nodes: Vec<Node>, ordered: &[usize]) -> Result<Vec<Node>> {
        self.state.check_healthy()?;
        Ok(Dag::with_adjacent_pairs(
            nodes,
            &self.effective_buffers(),
            ordered,
        )?)
    }
}

/// Exclusive, persistent SCAL 1.24.2 owner for repeated mixed MME + TPC
/// DAG execution over caller-sized resident HBM (>32 MiB) and 48 MiB SRAM
/// allocations, with optional owner-scoped verified H6 table installation and
/// opt-in Compact MME Mode 3 (`caps 0x1ff`) support.
///
/// Synchronous calls and scoped [Self::with_flights] queues exclusively
/// borrow the owner through drain. Command reuse, H6 reinstallation and
/// teardown are unavailable while work is in flight.
///
/// Every `prepare` method needs one contiguous free run of command pages.
/// If the program does not fit, the error downcasts to
/// [packets::PacketError::CommandSpace] and nothing was uploaded or
/// reserved. Release prepared programs and call again. Without anything
/// left to release, the program is too large for this arena.
///
/// ```no_run
/// use g2cf_exec::{packets::{PacketError, dag::Node}, runtime::dag::{DagSession, PreparedDag}};
/// # type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
/// fn prepare(s: &mut DagSession, nodes: &[Node], old: &mut Vec<PreparedDag>) -> Result<PreparedDag> {
///     loop {
///         match s.prepare_tiled_windows(|_| Ok(nodes.to_vec())) {
///             Err(e) if e.downcast_ref() == Some(&PacketError::CommandSpace) => {
///                 s.release(old.pop().ok_or(e)?)?;
///             }
///             result => return result,
///         }
///     }
/// }
/// ```
///
/// All openers load SCAL, which can replace application shutdown handlers
/// and SIGPIPE handling even if initialization fails. Services should
/// register [crate::runtime::install_signal_restore_hook] before preflight
/// so their policy is reapplied on each open, close and drop. Perform
/// shutdown in ordinary code after draining the queue.
pub struct DagSession {
    // Declared BEFORE `session` so MME DCCM mappings are restored to mode 0
    // and unmapped before SCAL teardown even on early drop.
    mme: Option<Pair>,
    // Tracks `(generation, table_id)` of the exact live immutable Compact run
    // table currently snapshotted in MME ARC DCCM. Reclaiming a freed table
    // slot always mints a fresh `table_id`, forcing a `cfg_seq` re-snapshot
    // even when `G2cfMmeCtrlV1` addresses and counts match. Two live programs
    // that explicitly opted into sharing an identical table hold the same
    // `(generation, table_id)` and skip the handshake when their configuration
    // also matches.
    active_compact_table: Option<(u64, u64)>,
    compact_setup: CompactSetupPolicy,
    selective_clear: bool,
    // Opt-in sparse post-drain checks: the full eight-word audit interval
    // and the number of checked runs since the last full read.
    sob_audit: Option<NonZeroU32>,
    unaudited: u32,
    session: Session,
    sync: Resources,
    state: ResidentState,
    // Last so a standalone close checks device health after SCAL teardown.
    exchange: Option<exchange::ExchangeStorage>,
}

// All address, capability, ownership and credit checks precede staging.
// A joined group can plan every card before uploading the first one.
pub(in crate::runtime) struct PlannedDag {
    first_page: usize,
    pages: usize,
    graph: Dag,
    shared_table_id: Option<u64>,
    route_window_writes: Box<[Span]>,
}

impl Drop for DagSession {
    fn drop(&mut self) {
        if let Err(e) = self.end_uploads() {
            eprintln!("Upload drain on DagSession drop failed: {e}");
        }
        if let Some(e) = self.hold_for_report() {
            eprintln!("DagSession dropped, but the card and its memory stay in use: {e}");
        }
        if self.mme.as_ref().is_some_and(Pair::has_profiles) && self.state.check_healthy().is_ok() {
            if let Err(e) = self.evict_compact_profiles() {
                eprintln!("MME profile eviction on DagSession drop failed: {e}");
            }
        }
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
    /// See [DagSession] for process signal handling on success and failure.
    pub fn open(config: DagConfig) -> Result<Self> {
        Self::open_inner(config, None, Images::Stock)
    }

    /// Acquire an exclusive stock-SCAL 1.24.2 context using `stock-sram.json`,
    /// keeping stock `tpc_barrier_in_sram: true` so SCAL places its TPC NOP
    /// barrier kernel in the reserved top 2 KiB of SRAM
    /// (`[SRAM_BASE_ADDR + 0x2FFF800, SRAM_BASE_ADDR + 0x3000000)`).
    ///
    /// Caller SRAM allocations are bounded strictly to the lower
    /// `SRAM_BYTES - SCAL_BARRIER_BYTES` (50,329,600) bytes returned by
    /// `scal_get_sram_size`, guaranteeing zero aliasing with SCAL bytes while
    /// preserving all control, readback, and H6 semantics of [`Self::open`].
    pub fn open_stock_sram(config: DagConfig) -> Result<Self> {
        Self::open_inner(config, None, Images::StockSram)
    }

    /// Like [Self::open], selecting one of the caller's complete stock MME
    /// plans using the live free `hbm_shared` size. Supply plans in strictly
    /// increasing order as for [StockCommandPlan::select]. After opening, use
    /// [Self::shared_bytes] to identify the plan before staging its programs.
    /// No reservation is made for a larger plan, and no allocation is retried.
    /// Offers above [MAX_STOCK_SHARED_BYTES] are skipped unless a wide SCAL
    /// override is selected, so one list serves both pool sizes.
    pub fn open_planned(hbm_bytes: u64, plans: &[StockCommandPlan]) -> Result<Self> {
        Self::open_planned_inner(hbm_bytes, plans, Images::Stock)
    }

    /// Like [Self::open_planned] with the stock SRAM barrier reservation of
    /// [Self::open_stock_sram]. These plans cover shared HBM only.
    pub fn open_stock_sram_planned(hbm_bytes: u64, plans: &[StockCommandPlan]) -> Result<Self> {
        Self::open_planned_inner(hbm_bytes, plans, Images::StockSram)
    }

    pub(in crate::runtime) fn open_planned_inner(
        hbm_bytes: u64,
        plans: &[StockCommandPlan],
        images: Images,
    ) -> Result<Self> {
        if images.dag_mme().is_some() {
            return Err("automatic command sizing requires stock MME".into());
        }
        // Validate all choices and the largest request before opening a device.
        let largest = StockCommandPlan::select(plans, u64::MAX)?;
        let config = DagConfig {
            hbm_bytes,
            shared_bytes: largest.shared_bytes(),
        };
        Self::open_with_plans(config.into(), images, Some(plans))
    }

    /// Acquire an exclusive stock-SCAL 1.24.2 context with `config.hbm_bytes`
    /// partitioned across checked 4 KiB-aligned SCAL segments, each at most
    /// `max_segment_bytes`.
    ///
    /// Private H6 storage and shared command/code pages remain strictly
    /// isolated from all caller segments.
    pub fn open_segmented(config: DagConfig, max_segment_bytes: u64) -> Result<Self> {
        Self::open_inner(config, Some(max_segment_bytes), Images::Stock)
    }

    /// Like [`Self::open_stock_sram`] with caller HBM partitioned as for
    /// [`Self::open_segmented`].
    pub fn open_stock_sram_segmented(config: DagConfig, max_segment_bytes: u64) -> Result<Self> {
        Self::open_inner(config, Some(max_segment_bytes), Images::StockSram)
    }

    /// Acquire an exclusive SCAL 1.24.2 context using the combined full-SRAM +
    /// pinned Compact MME override (`mme-sram.json`, or `mme-sram-wide.json` for
    /// up to [MAX_COMPACT_WIDE_SHARED_BYTES], `eng_g2cf_mme.bin` SHA-256
    /// `ea2502fe...`, `caps 0x1ff`), authenticating both MME ARCs (`ARC 31` and
    /// `ARC 32`), verifying advancing heartbeats and zero faults, and retaining
    /// full 48 MiB SRAM plus optional owner-scoped H6 installation.
    pub fn open_compact_mme(config: DagConfig) -> Result<Self> {
        Self::open_inner(config, None, Images::DagCompactMme)
    }

    /// Like [Self::open_compact_mme] with caller HBM split as for
    /// [Self::open_segmented]. The private H6, table and route storage
    /// share one HBM2 window outside all caller segments.
    pub fn open_compact_mme_segmented(config: DagConfig, max_segment_bytes: u64) -> Result<Self> {
        Self::open_inner(config, Some(max_segment_bytes), Images::DagCompactMme)
    }

    /// Open either pinned G2R1 Compact MME image. The staged firmware selects
    /// serial or paired initial ECB reads. Both images use the same commands,
    /// boot port checks and private HBM1 window. Host readback stays serial
    /// until explicitly configured. The ordinary Compact and stock openers
    /// keep their original digest policy.
    /// See [DagSession] for process signal handling on success and failure.
    pub fn open_compact_mme_reports(config: DagConfig) -> Result<Self> {
        Self::open_inner(config, None, Images::DagCompactReports)
    }

    /// Select the separately pinned Compact image with pitched views and
    /// SRAM B support. Opt-in until both legacy and new paths are qualified.
    pub fn open_compact_mme_sram_b(config: DagConfig) -> Result<Self> {
        Self::open_inner(config, None, Images::DagCompactSramB)
    }

    /// Like [Self::open_compact_mme_reports] with the same segmented data
    /// pool and private window isolation as [Self::open_compact_mme_segmented].
    pub fn open_compact_mme_reports_segmented(
        config: DagConfig,
        max_segment_bytes: u64,
    ) -> Result<Self> {
        Self::open_inner(config, Some(max_segment_bytes), Images::DagCompactReports)
    }

    /// Like [Self::open_compact_mme_sram_b] with the same segmented data pool
    /// and private window isolation as [Self::open_compact_mme_segmented].
    pub fn open_compact_mme_sram_b_segmented(
        config: DagConfig,
        max_segment_bytes: u64,
    ) -> Result<Self> {
        Self::open_inner(config, Some(max_segment_bytes), Images::DagCompactSramB)
    }

    /// Opt into a single guarded HBM transfer of both complete G2M1 records
    /// after each drained window, including stock work on the same owner.
    /// Requires [Self::open_compact_mme_reports] or [Self::open_compact_mme_sram_b]
    /// (including their segmented, choosing, and joined forms) and no parallel
    /// MMIO reader.
    /// First enable uses one TX and two RX completions to initialize storage
    /// and cross-check a probe. Each subsequent window adds one RX credit.
    /// Disabling preserves the generation and returns to serial MMIO.
    pub fn set_mme_completion_reports(&mut self, enabled: bool) -> Result<()> {
        self.configure_reports(enabled, false)
    }

    /// Whether opt-in G2R1 MME completion reports are currently enabled.
    pub fn mme_completion_reports(&self) -> bool {
        self.mme.as_ref().is_some_and(Pair::reports_enabled)
    }

    /// Longest wait for a completion report, [MME_REPORT_LIMIT](super::MME_REPORT_LIMIT) at first.
    /// It also covers the probe of the first
    /// [Self::set_mme_completion_reports]. After it the call returns
    /// [MmeReportPending]. Requires [Self::open_compact_mme_reports] or
    /// [Self::open_compact_mme_sram_b].
    ///
    /// An answer normally takes microseconds. A limit that the engines can
    /// miss in normal operation ends the session for nothing.
    pub fn set_mme_report_limit(&mut self, limit: Duration) -> Result<()> {
        self.state.check_healthy()?;
        self.mme
            .as_mut()
            .ok_or("MME reports require a Compact MME session")?
            .set_report_limit(limit)
    }

    /// Whether this session has recorded a failed transfer, preparation or
    /// run, or one whose end is unknown.
    ///
    /// `true` means that nothing of this session may be released or reused:
    /// not its programs, its buffers, or host memory that a transfer may
    /// still use. An engine may still read or write them. Calls that need a
    /// healthy session are refused, and the answer never goes back to
    /// `false`. Only [Self::close] or a drop is left.
    ///
    /// `false` only says that no such failure is recorded. This reads host
    /// state and does not ask the card. It does not replace
    /// [Self::pending_mme_report] before a close.
    pub fn is_tainted(&self) -> bool {
        self.state.is_tainted()
    }

    /// Ask the engines whether a report that missed its limit is still
    /// missing. This only reads. `None` means that nothing is missing, so
    /// [Self::close] takes the session down as usual. The session stays
    /// closed for work either way.
    pub fn pending_mme_report(&mut self) -> Option<MmeReportPending> {
        self.mme.as_mut()?.poll_owed()
    }

    /// Completion reports that this session can still request, `None` without
    /// an image for them. Each drained window takes one, a streamed program
    /// one in all, and the first enable one. A call that needs more is
    /// refused before anything is submitted.
    ///
    /// The firmware accepts only the next number, so a session cannot start
    /// again. Before they run out, open a new session between two requests, or
    /// turn the reports off, which goes on with serial readback.
    pub fn mme_reports_left(&self) -> Option<u32> {
        self.mme.as_ref()?.reports_left()
    }

    pub(super) fn configure_reports(&mut self, enabled: bool, audit: bool) -> Result<()> {
        self.state.check_healthy()?;
        self.state.clear_carried_idle();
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
    /// result. Explicit snapshots and teardown always use serial reads.
    /// [`Self::set_compact_setup_policy`] controls setup and reset reads
    /// separately. Enabling the helper requires a Compact owner and two
    /// available CPUs. Disabling both options joins the helper.
    pub fn set_parallel_mme_readback(&mut self, enabled: bool) -> Result<()> {
        self.state.check_healthy()?;
        self.state.clear_carried_idle();
        self.mme
            .as_mut()
            .ok_or("parallel readback requires a Compact MME session")?
            .set_parallel_readback(enabled)
    }

    /// Active setup policy. On a stock owner only the idle reuse field
    /// applies. Use [Self::set_verified_idle_reuse] to change it.
    pub fn compact_setup_policy(&self) -> CompactSetupPolicy {
        self.compact_setup
    }

    /// Reuse the last verified zero private SOB snapshot on the next checked
    /// call within this exclusive session. Every drain and clear is still
    /// checked. Disable for an additional eight entry reads on every run.
    pub fn set_verified_idle_reuse(&mut self, enabled: bool) -> Result<()> {
        self.state.check_healthy()?;
        self.state.clear_carried_idle();
        self.compact_setup.carry_verified_idle_state = enabled;
        Ok(())
    }

    /// Limit the second readback to SOBs changed by the host. Every path
    /// checks all eight private words after the exact CG drain. Disable for
    /// an additional full snapshot after clearing any nonzero counters.
    pub fn set_selective_clear(&mut self, enabled: bool) -> Result<()> {
        self.state.check_healthy()?;
        if !enabled && self.sob_audit.is_some() {
            return Err("disable sparse SOB checks first".into());
        }
        self.state.clear_carried_idle();
        self.selective_clear = enabled;
        Ok(())
    }

    /// Whether the post-clear readback covers only the words changed by the host.
    pub fn selective_clear(&self) -> bool {
        self.selective_clear
    }

    /// Opt-in sparse post-drain checks. With `Some(n)`, an ordinary run
    /// reads only the private SOB words it signals and requires their exact
    /// values. The other words are expected to stay zero. A full eight-word
    /// read covers them at least every `n` runs, on [Self::audit_sobs] and on
    /// any run that needs a full entry check. Requires selective clearing.
    ///
    /// Off by default, because it reports an unexpected signal late: on an
    /// unread word it surfaces at the next full read, up to `n` runs after
    /// the one that caused it. Call [Self::audit_sobs] before the host relies
    /// on device results. Flights always read every word. Passing `None`
    /// audits any pending runs first.
    pub fn set_sob_audit_interval(&mut self, interval: Option<NonZeroU32>) -> Result<()> {
        self.state.check_healthy()?;
        if interval.is_some() && !self.selective_clear {
            return Err("sparse SOB checks require selective clearing".into());
        }
        if interval.is_none() {
            self.audit_sobs()?;
        }
        self.sob_audit = interval;
        Ok(())
    }

    /// Active sparse-check audit interval, if any.
    pub fn sob_audit_interval(&self) -> Option<NonZeroU32> {
        self.sob_audit
    }

    /// Read all eight private SOB words and require zero when any run since
    /// the last full read was checked sparsely. A no-op otherwise. A failure
    /// taints the session like a failed run.
    pub fn audit_sobs(&mut self) -> Result<()> {
        self.state.check_healthy()?;
        if self.unaudited == 0 {
            return Ok(());
        }
        check_sobs(self.sync.all_counters(), [0; 4])
            .map_err(|e| format!("SOB audit after {} sparse runs: {e}", self.unaudited))
            .inspect_err(|_| self.taint_and_restore())?;
        self.unaudited = 0;
        Ok(())
    }

    /// Runs checked sparsely since the last full eight-word read.
    pub fn unaudited_runs(&self) -> u32 {
        self.unaudited
    }

    /// Active bounded user-space spin-poll duration used before the blocking
    /// SCAL completion-group wait (`Duration::ZERO` by default).
    pub fn completion_spin_limit(&self) -> Duration {
        self.session.completion_spin_limit()
    }

    /// Configure an opt-in bounded user-space spin-poll duration before the
    /// blocking SCAL completion-group wait on compute and DMA ports.
    ///
    /// Defaults to `Duration::ZERO` (blocking wait only, zero spin). When
    /// nonzero (up to [`MAX_COMPLETION_SPIN`]), each submission polls
    /// `scal_completion_group_wait(cg, target, 0)` (a pure user-space read of
    /// the host-mapped completion counter) until completion or budget expiry,
    /// then falls back to the exact blocking wait, counter checks, and timeout
    /// diagnostics. Rejecting an out-of-range duration leaves the prior limit
    /// unchanged without tainting the session.
    pub fn set_completion_spin_limit(&mut self, limit: Duration) -> Result<()> {
        self.state.check_healthy()?;
        self.state.clear_carried_idle();
        self.session.set_completion_spin_limit(limit)
    }

    /// Configure Compact MME setup optimizations while idle.
    ///
    /// Applies to every checked execution path on this owner (`run`,
    /// `run_sequence`, profiled, rank-zero traced, and one-shot/resident/
    /// attributed queue traces). All options are independent. A Compact
    /// session starts on [`CompactSetupPolicy::default`]; pass
    /// [`CompactSetupPolicy::NONE`] to turn every option off. A rejected
    /// configuration (such as requesting parallel setup
    /// readback on a single-CPU host) leaves the prior policy unchanged without
    /// tainting the session.
    pub fn set_compact_setup_policy(&mut self, policy: CompactSetupPolicy) -> Result<()> {
        self.state.check_healthy()?;
        self.state.clear_carried_idle();
        let pair = self
            .mme
            .as_mut()
            .ok_or("Compact setup policy requires a Compact MME session")?;
        pair.set_parallel_setup_readback(policy.parallel_setup_readback)?;
        pair.set_fast_profile_select(policy.fast_profile_select);
        self.compact_setup = policy;
        Ok(())
    }

    pub(in crate::runtime) fn open_inner(
        config: DagConfig,
        max_segment_bytes: Option<u64>,
        images: Images,
    ) -> Result<Self> {
        let candidate = DagCandidate {
            config,
            max_segment_bytes,
        };
        Self::open_with_plans(candidate, images, None)
    }

    fn open_with_plans(
        candidate: DagCandidate,
        images: Images,
        plans: Option<&[StockCommandPlan]>,
    ) -> Result<Self> {
        let storage = images.storage();
        let request = candidate.request(storage, storage.shared_limit(true))?;
        let shared_bytes = candidate.config.shared_bytes;
        // Plans instead fall back to a smaller size on a smaller pool.
        if plans.is_none() && shared_bytes > storage.shared_limit(false) {
            check_fixed_arena(images, shared_bytes, read_override()?.as_deref())?;
        }
        let owner = OwnerId::reserve()?;
        let dev = Device::open(images)?;
        let acquired = Session::acquire_dag_on(dev, images, &request, plans)?;
        Self::from_acquired(owner, acquired, images)
    }

    /// Finish setup on the storage just acquired for `images`.
    fn from_acquired(
        owner: OwnerId,
        (mut session, private, user_segments): AcquiredDag,
        images: Images,
    ) -> Result<Self> {
        use crate::firmware::MmeImage;
        let compact = images.dag_mme().is_some();
        let shared = session.shared_span()?;
        // Both modes carry only verified idle evidence. A stock session
        // has no MME pair, so only the zero-SOB snapshot is applicable.
        let compact_setup = if compact {
            CompactSetupPolicy::default()
        } else {
            CompactSetupPolicy {
                carry_verified_idle_state: true,
                ..CompactSetupPolicy::NONE
            }
        };
        let mme = if compact {
            let mut pair = Pair::open(&session.dev, MmeLayout::Compact)?;
            if matches!(images, Images::CustomDag(_)) {
                let expected = match images.dag_mme() {
                    Some(MmeImage::Compact) => g2cf_proto::mme_indirect::CAP_ALL,
                    Some(MmeImage::Reports) => pair::PROFILE_CAPS | CAP_COMPACT_EARLY_END,
                    Some(MmeImage::SramB) => pair::SRAM_B_CAPS | pair::LATER_CAPS,
                    None => return Err("missing MME image for custom Compact DAG".into()),
                };
                if pair.capabilities() != expected {
                    return Err("active MME capabilities disagree with the deployment".into());
                }
            }
            if (images.dag_mme() == Some(MmeImage::SramB)) != (pair.kind() == pair::SRAM_B_CAPS) {
                return Err("Compact MME image and SRAM capabilities disagree".into());
            }
            if matches!(images.dag_mme(), Some(MmeImage::Reports | MmeImage::SramB)) {
                pair.probe_reports(report_area(shared)?)?;
            }
            pair.set_parallel_setup_readback(compact_setup.parallel_setup_readback)?;
            pair.set_fast_profile_select(compact_setup.fast_profile_select);
            Some(pair)
        } else {
            None
        };
        let sync = Resources::discover(&session.dev)?;
        if sync.all_counters() != [0; 8] {
            return Err("private DAG counters already in use".into());
        }
        let state = ResidentState::from_reserved(
            owner,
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
            let staged = session.upload(nop_page, &image).and_then(|()| session.download(nop_page));
            let actual = staged.map_err(|e| -> Box<dyn std::error::Error> {
                if session.tx.group_timeout.is_some() {
                    session.dev.hold();
                    return format!("NOT_DRAINED staging Compact reset page: {e}").into();
                }
                e
            })?;
            if actual != image {
                return Err("MME wd_seq reset NOP page readback mismatch".into());
            }
        }
        sync.configure(&session.dev.api, &state.monitor_config)?;
        Ok(Self {
            mme,
            active_compact_table: None,
            compact_setup,
            selective_clear: true,
            sob_audit: None,
            unaudited: 0,
            session,
            sync,
            state,
            exchange: None,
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
        self.state.clear_carried_idle();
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
    /// (`caps 0x1ff` or higher) firmware on both MME ARCs.
    pub fn has_compact_mme(&self) -> bool {
        self.state.has_compact_mme()
    }

    /// True if this session was opened with the verified SRAM-B / pitched-view
    /// Compact MME image (`CAP_COMPACT_SRAM_B | CAP_COMPACT_PITCHES`) on both ARCs.
    pub(in crate::runtime) fn has_sram_b_mme(&self) -> bool {
        self.state.has_compact_mme()
            && self
                .mme
                .as_ref()
                .is_some_and(|pair| pair.kind() == pair::SRAM_B_CAPS)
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

    /// Total caller-accessible SRAM capacity reported by SCAL for this session
    /// (`SRAM_BYTES` under `full-sram.json`, or `SRAM_BYTES - SCAL_BARRIER_BYTES`
    /// under `stock-sram.json`).
    pub fn sram_capacity(&self) -> u64 {
        self.state.sram_capacity()
    }

    /// Bytes explicitly bump-allocated from this session's SRAM arena via
    /// [`Self::alloc_sram`] / [`Self::alloc_sram_aligned`].
    ///
    /// Reflects arena bump allocations only, not the actual SRAM bytes accessed
    /// by prepared programs (callers may sub-allocate from a pooled span, reuse
    /// double-buffered SRAM banks, or leave allocated bytes untouched). For
    /// authoritative per-program and session peak SRAM usage, use
    /// [`Dag::sram_footprint`], [`PreparedDag::sram_footprint`], and
    /// [`Self::prepared_sram_peak`].
    pub fn sram_allocated(&self) -> u64 {
        self.state.sram_allocated()
    }

    /// Remaining unallocated bytes in the session's SRAM bump arena.
    ///
    /// Reflects explicit arena bump allocations via [`Self::alloc_sram`] /
    /// [`Self::alloc_sram_aligned`] only, not the actual SRAM bytes accessed by
    /// compiled programs. For authoritative planned/accessed SRAM usage, see
    /// [`Dag::sram_footprint`], [`PreparedDag::sram_footprint`], and
    /// [`Self::prepared_sram_peak`].
    pub fn sram_remaining(&self) -> u64 {
        self.state.sram_remaining()
    }

    /// Peak SRAM footprint (`used_bytes` and `high_water_bytes`) across all
    /// currently live [`PreparedDag`] programs owned by this session.
    ///
    /// Returns an empty footprint with `capacity_bytes == self.sram_capacity()`
    /// when no prepared programs are live. Updated as programs are prepared,
    /// released via [`Self::release`] (or flight/prefetch release), or bulk
    /// reclaimed via [`Self::reset_programs`].
    pub fn prepared_sram_peak(&self) -> SramFootprint {
        self.state.prepared_sram_peak()
    }

    /// Actual size of the command and kernel arena selected at open, in bytes.
    /// This excludes private setup pages and remains constant after staging.
    pub fn shared_bytes(&self) -> u64 {
        self.state.shared.backing.bytes()
    }

    /// Count the command pages and staged code windows currently retained.
    /// Measure after preparing the full resident set, before any releases.
    /// Use [StockCommandPlan] to budget a fresh stock session, or
    /// [CommandFootprint::shared_bytes] for either kind. This count excludes
    /// setup, alignment padding, buffers and free space.
    pub fn command_footprint(&self) -> CommandFootprint {
        CommandFootprint {
            command_pages: self.total_command_pages() - self.free_command_pages(),
            kernel_windows: self.state.staged_kernels.len(),
        }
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

    /// Free space in the private pool of Compact run tables, in 64-byte run
    /// records. Zero on a stock session.
    ///
    /// Tables share 4 KiB pages. A table of `n` records takes `n` rounded up
    /// to an even number, and programs that share an identical table take its
    /// space once. The space can be in several pieces. See
    /// [Self::largest_compact_table_runs].
    pub fn free_compact_table_runs(&self) -> usize {
        let compact = self.state.compact.as_ref();
        compact.map_or(0, CompactState::free_table_runs)
    }

    /// Records in the longest table that a program can still place, at most
    /// 512. A new table with more returns
    /// [PacketError::CompactTableSpace](packets::PacketError::CompactTableSpace).
    /// Compare with [PreparedDag::compact_records], or before preparation
    /// with the sum of [CompactTrain::run_records].
    pub fn largest_compact_table_runs(&self) -> usize {
        let compact = self.state.compact.as_ref();
        compact.map_or(0, CompactState::largest_table_runs)
    }

    /// Run records that the empty table pool holds. Zero on a stock session.
    pub fn total_compact_table_runs(&self) -> usize {
        let compact = self.state.compact.as_ref();
        compact.map_or(0, |c| c.table_owner.len() * COMPACT_LINE_RUNS)
    }

    /// Credits in the compute completion group of this session. Pass this
    /// value to [Dag::tiled_window_pages] to count for the open device.
    pub fn completion_depth(&self) -> u32 {
        self.session.compute.state.sos_num
    }

    /// Limits of this session for [Dag::new_tiled_mixed_routed] and
    /// [Dag::new_tiled_mixed_routed_reusing], or `None` on a stock owner.
    pub fn compact_owner(&self) -> Option<CompactOwner> {
        Some(CompactOwner {
            table: self.state.compact.as_ref()?.table_pool,
            depth: self.completion_depth(),
            caps: self.mme.as_ref()?.capabilities(),
        })
    }

    /// Explicitly restore both MME ARCs to `MODE_PASSTHROUGH` (`mode == 0`)
    /// and original `ARC_REGION6_HBM2` windows while idle.
    ///
    /// Programs with stock MME descriptors do this on their own. A program
    /// without any MME descriptor, such as a TPC-only one, leaves the active
    /// Compact table in place for the next program. Call this first to run
    /// it in passthrough.
    pub fn restore_mme_passthrough(&mut self) -> Result<()> {
        self.state.check_healthy()?;
        self.state.clear_carried_idle();
        self.active_compact_table = None;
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
        self.state.clear_carried_idle();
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

    /// Bytes in each transfer of [Self::upload_range], except a shorter last
    /// one. Uploads count one TX completion per transfer.
    pub const UPLOAD_PIECE_BYTES: u64 = crate::runtime::submit::UPLOAD_PIECE;

    /// Upload bytes into a checked subrange of an owned resident data buffer.
    /// Returns when they are on the card. One piece of
    /// [Self::UPLOAD_PIECE_BYTES] is copied while the card reads another.
    /// [Self::upload_from] needs no copy.
    pub fn upload_range(&mut self, dst: ResidentBuffer, offset: u64, bytes: &[u8]) -> Result<()> {
        let target = self
            .state
            .check_data_transfer(dst, offset, bytes.len() as u64)?;
        self.state.check_passthrough_upload(target, bytes)?;
        let result = self.session.upload_pieces(target, bytes);
        if result.is_err() {
            self.state.taint();
        }
        result
    }

    /// The largest size of an [UploadBuffer].
    pub const MAX_UPLOAD_BUFFER_BYTES: u64 = crate::runtime::pinned::MAX_BYTES;

    /// Bytes of pinned host memory that are free for [Self::upload_buffers].
    /// Each buffer takes its size rounded up to 4 KiB. After buffers of
    /// different sizes came and went, the free bytes can be in several parts.
    pub fn upload_space(&mut self) -> Result<u64> {
        self.state.check_healthy()?;
        Ok(self.session.dev.upload_space()?.0)
    }

    /// Lend `count` pinned buffers of `bytes` each, up to
    /// [Self::MAX_UPLOAD_BUFFER_BYTES]. Any thread can fill one, and
    /// [Self::upload_from] sends it to the card without a copy.
    ///
    /// Either all buffers are allocated or none. A request that does not fit
    /// names the free bytes and leaves the session usable. Ask
    /// [Self::upload_space] first. Drop a buffer to give its memory back.
    ///
    /// ```no_run
    /// use g2cf_exec::runtime::dag::{DagSession, ResidentBuffer};
    /// use std::sync::{Mutex, mpsc};
    /// # type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
    /// /// Fill `dst` from `threads` threads. `make` writes the bytes at an offset.
    /// fn load(
    ///     session: &mut DagSession,
    ///     dst: ResidentBuffer,
    ///     threads: usize,
    ///     make: impl Fn(u64, &mut [u8]) + Sync,
    /// ) -> Result<()> {
    ///     const BYTES: u64 = 2 << 20;
    ///     let count = (session.upload_space()? / BYTES).min(36) as usize;
    ///     let (free, empty) = mpsc::channel();
    ///     for buffer in session.upload_buffers(count, BYTES)? {
    ///         free.send(buffer)?;
    ///     }
    ///     let (full, filled) = mpsc::sync_channel(count);
    ///     let work = Mutex::new((empty, (0..dst.bytes()).step_by(BYTES as usize)));
    ///     std::thread::scope(|scope| {
    ///         let (make, work) = (&make, &work);
    ///         for _ in 0..threads {
    ///             let full = full.clone();
    ///             scope.spawn(move || {
    ///                 loop {
    ///                     let (mut buffer, at) = {
    ///                         let mut work = work.lock().unwrap();
    ///                         let Some(at) = work.1.next() else { break };
    ///                         let Ok(buffer) = work.0.recv() else { break };
    ///                         (buffer, at)
    ///                     };
    ///                     let len = BYTES.min(dst.bytes() - at);
    ///                     make(at, &mut buffer[..len as usize]);
    ///                     if full.send((buffer, at, len)).is_err() {
    ///                         break;
    ///                     }
    ///                 }
    ///             });
    ///         }
    ///         drop(full);
    ///         // Drop the sender on every way out, so that no thread waits.
    ///         let free = free;
    ///         loop {
    ///             // Without a filled buffer, finish an upload first. The
    ///             // threads can be waiting for its buffer.
    ///             let next = match filled.try_recv() {
    ///                 Ok(next) => next,
    ///                 Err(_) => match session.wait_uploaded()? {
    ///                     Some(buffer) => {
    ///                         let _ = free.send(buffer);
    ///                         continue;
    ///                     }
    ///                     None => match filled.recv() {
    ///                         Ok(next) => next,
    ///                         Err(_) => return Ok(()),
    ///                     },
    ///                 },
    ///             };
    ///             let (buffer, at, len) = next;
    ///             session.upload_from(dst, at, buffer, len)?;
    ///             for buffer in session.uploaded()? {
    ///                 let _ = free.send(buffer);
    ///             }
    ///         }
    ///     })
    /// }
    /// ```
    pub fn upload_buffers(&mut self, count: usize, bytes: u64) -> Result<Vec<UploadBuffer>> {
        self.state.check_healthy()?;
        self.session.upload_buffers(count, bytes)
    }

    /// Start a transfer of the first `bytes` of `buffer` to `offset` in
    /// `dst` and return while it runs. No byte is copied on the host.
    ///
    /// `offset` and `bytes` need no alignment. `bytes` is 1 up to the length
    /// of the buffer. At most three transfers are in flight, so a further
    /// call first waits for the oldest one.
    ///
    /// The session owns the buffer until the card has read it. Get it back
    /// with [Self::uploaded], [Self::wait_uploaded] or
    /// [Self::finish_uploads], in the order of the calls. Reads, programs and
    /// [Self::upload_range] see all earlier uploads: they first wait for
    /// those they could depend on.
    ///
    /// A refused request returns the buffer in the [UploadError] and changes
    /// nothing. The range must belong to `dst`, the buffer to this session,
    /// and reserved Compact route words must stay zero, as in
    /// [Self::upload_range]. A failed transfer taints the session. It can
    /// also be reported by the later call that waits for it.
    pub fn upload_from(
        &mut self,
        dst: ResidentBuffer,
        offset: u64,
        buffer: UploadBuffer,
        bytes: u64,
    ) -> std::result::Result<(), UploadError> {
        let checked = self
            .state
            .check_data_transfer(dst, offset, bytes)
            .and_then(|target| {
                self.session.check_upload(target, &buffer)?;
                self.state
                    .check_passthrough_upload(target, &buffer[..bytes as usize])?;
                Ok(target)
            });
        let target = match checked {
            Ok(target) => target,
            Err(error) => return Err(UploadError::refused(buffer, error)),
        };
        self.session.upload_from(target, buffer).map_err(|error| {
            self.state.taint();
            UploadError::failed(error)
        })
    }

    /// Buffers of finished [Self::upload_from] calls, oldest first, without
    /// waiting. Each one is returned once.
    pub fn uploaded(&mut self) -> Result<Vec<UploadBuffer>> {
        self.settle_uploads(Session::uploaded)
    }

    /// The buffer of the oldest [Self::upload_from] call that was not given
    /// back yet, after waiting for its transfer. `None` if there is none.
    pub fn wait_uploaded(&mut self) -> Result<Option<UploadBuffer>> {
        self.settle_uploads(Session::wait_uploaded)
    }

    /// Wait for all uploads and take back all their buffers, oldest first.
    pub fn finish_uploads(&mut self) -> Result<Vec<UploadBuffer>> {
        self.settle_uploads(|s| {
            s.finish_uploads()?;
            s.uploaded()
        })
    }

    fn settle_uploads<T>(&mut self, run: impl FnOnce(&mut Session) -> Result<T>) -> Result<T> {
        self.state.check_healthy()?;
        run(&mut self.session).inspect_err(|_| self.state.taint())
    }

    /// Selectively download an entire owned resident data buffer after drain.
    pub fn download(&mut self, src: ResidentBuffer) -> Result<Vec<u8>> {
        self.download_range(src, 0, src.bytes())
    }

    /// Selectively download a checked subrange of an owned resident data
    /// buffer after drain. Most of a large read goes into the pages of the
    /// new vector. Use [Self::consume_range] to avoid it.
    pub fn download_range(
        &mut self,
        src: ResidentBuffer,
        offset: u64,
        bytes: u64,
    ) -> Result<Vec<u8>> {
        let target = self.state.check_data_transfer(src, offset, bytes)?;
        self.session
            .read_vec(target)
            .map_err(|stop| stop.settle(|| self.state.taint()))
    }

    /// Read a checked subrange of an owned resident data buffer after drain
    /// and lend it to `consume` in place, without a vector.
    ///
    /// The pieces arrive in ascending order without gaps. Each has
    /// [Self::READ_PIECE_BYTES] bytes, except a shorter last one. The next
    /// piece can already be on its way while `consume` works, so a slice is
    /// valid only during its call. Copy what you need to keep. Slices start
    /// at a 4 KiB boundary in host memory for any `offset`.
    ///
    /// An error from `consume` ends the read and is returned unchanged. A
    /// panic ends it and continues. In both cases the transfer in flight
    /// completes first and the session stays usable. A failed transfer
    /// taints the session, as with [Self::download_range]. An empty,
    /// foreign or out-of-bounds range is refused before the first call.
    ///
    /// ```no_run
    /// # fn save(
    /// #     session: &mut g2cf_exec::runtime::dag::DagSession,
    /// #     buffer: g2cf_exec::runtime::dag::ResidentBuffer,
    /// #     saved: &mut [u8],
    /// # ) -> Result<(), Box<dyn std::error::Error>> {
    /// let mut at = 0;
    /// session.consume_range(buffer, 0, saved.len() as u64, |piece| {
    ///     saved[at..at + piece.len()].copy_from_slice(piece);
    ///     at += piece.len();
    ///     Ok(())
    /// })
    /// # }
    /// ```
    pub fn consume_range(
        &mut self,
        src: ResidentBuffer,
        offset: u64,
        bytes: u64,
        consume: impl FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        let target = self.state.check_data_transfer(src, offset, bytes)?;
        self.session
            .read_pieces(target, consume)
            .map_err(|stop| stop.settle(|| self.state.taint()))
    }

    /// Bytes in each piece of [Self::consume_range], except a shorter last
    /// one. Reads count one RX completion per piece.
    pub const READ_PIECE_BYTES: u64 = crate::runtime::submit::READ_PIECE;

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

    /// Like [Self::prepare_independent], but allow the planner to move
    /// ordinary stock matrix work within each interval between Compact
    /// publications. Preserves every dependency and the TPC cache order.
    /// The returned [PreparedDag::schedule_report] explains the grouping.
    pub fn prepare_planned(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_optimized(Fusion::Planned, bind)
    }

    /// Like [`Self::prepare_independent`], using the stock physical list
    /// fences to avoid redundant same-group round trips. Cross-group
    /// consumers retain explicit handoffs. Compact publications keep
    /// their virtual waits, static tails and checked drains.
    pub fn prepare_fast_sync(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_optimized(Fusion::FastSync, bind)
    }

    /// Apply [Self::prepare_fast_sync] to the final schedule chosen by
    /// [Self::prepare_planned]. Fork and join proofs retain explicit
    /// signals and both MME command processors' waits.
    pub fn prepare_planned_fast_sync(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_optimized(Fusion::PlannedFastSync, bind)
    }

    /// Like [Self::prepare_planned_fast_sync], also pairing independent
    /// TPC work with a two-part reduction, a multi-tile product, or a
    /// list of consecutive products that share their input gates.
    /// Even without a TPC partner, up to 31 adjacent single-tile BF16
    /// or FP32 products with identical predecessor lists can share one
    /// dispatch. In a Compact program a separate TPC list may accompany a routed train.
    /// One independent product can precede the first publisher-fenced WD
    /// without moving the cursor or its wait. See
    /// [PreparedDag::schedule_report] for the actual choices.
    pub fn prepare_wide_pairs(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_optimized(Fusion::WidePairs, bind)
    }

    /// Extend [Self::prepare_wide_pairs] with consumer-based signaling
    /// after routed lists. Keeps the virtual publication wait, all actual
    /// reader handoffs, terminal signals and per-window validation. The
    /// same wide schedule is used for stock work and reset-on-ECB plans.
    pub fn prepare_routed_sync(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_optimized(Fusion::RoutedSync, bind)
    }

    /// Extend [Self::prepare_routed_sync] with standalone ordinary BF16 and
    /// FP32 matrix lists of up to 64 activations across multiple ECB chunks,
    /// including single multi-tile products (2..=64 tiles) and permuted
    /// identical predecessor sets. Keeps every routed train, independent TPC
    /// pair, chain, reduction, lead reservation, consumer proof, cursor and
    /// window bound unchanged.
    pub fn prepare_long_runs(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_optimized(Fusion::LongRuns, bind)
    }

    /// Keep validated order and lower ordinary single-tile products and TPC
    /// launches to paired lists of up to 20 WDs per engine. Each pair has
    /// one fresh virtual SO set. Routed publications, reductions and larger
    /// products keep their own checked boundaries. Requires the same verified
    /// stock pools as [Self::prepare_fast_sync].
    pub fn prepare_pipelined(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_optimized(Fusion::Pipelined, bind)
    }

    /// As [Self::prepare_pipelined], with smaller static MME programs on
    /// ordinary lists. Each engine reloads every register at list entry.
    /// Routed WDs, publication boundaries, contexts and waits are unchanged.
    pub fn prepare_pipelined_short(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_optimized(Fusion::PipelinedShort, bind)
    }

    /// Extend [Self::prepare_pipelined_short] to pack `Operation::Reduction`
    /// nodes into ordinary mixed MME/TPC pipeline batches (up to 20 physical
    /// WDs per engine). Each reduction emits two ordered 736-byte descriptor
    /// reloads per CP with zero virtual signal on the partial WD and one
    /// virtual signal increment on the final WD. Compact and multi-tile
    /// boundaries stay unchanged.
    pub fn prepare_reduction_pipeline(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_optimized(Fusion::ReductionPipeline, bind)
    }

    /// Extend [Self::prepare_pipelined_short] up to 64 ordinary WDs per engine
    /// across multiple 256-byte dynamic and static ECB chunks, reusing the
    /// same 8-slot context ring, checked virtual waits, and per-CP shorter
    /// MME register programs with full reloads at every list entry. Multi-tile
    /// products, reductions, and Compact publication boundaries stay unchanged.
    pub fn prepare_long_pipeline(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_optimized(Fusion::LongPipeline, bind)
    }

    /// Like [Self::prepare_long_pipeline], allowing a full Compact train
    /// and its optional TPC publisher to end the preceding batch. The
    /// firmware must still observe the publisher before reading route data.
    /// No later operation can consume an empty slot as a virtual completion.
    pub fn prepare_routed_pipeline(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_optimized(Fusion::RoutedPipeline, bind)
    }

    /// Pack ordinary work, complete reduction pairs and interleaved
    /// Compact trains behind checked virtual waits. Up to 64 physical
    /// descriptors per engine share a dispatch. Every route publisher
    /// stays with its consuming train. An MME consumer observes the last
    /// signal of a train, including zero-row descriptors.
    ///
    /// On long Compact schedules the compiler also tries placing cuts
    /// where fewer dependencies cross engines. It takes the alternative
    /// only when it removes at least two MME-to-TPC relays and reduces
    /// compute credits without increasing command storage or completion
    /// windows. For the one-pass control see [Self::prepare_greedy_mixed_pipeline].
    pub fn prepare_mixed_pipeline(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_mixed_pipeline_reusing(&[], bind)
    }

    /// Like [Self::prepare_mixed_pipeline], for a graph that rewrites caller
    /// scratch in order inside `reuse` spans. Plain writes inside `reuse` may
    /// cover bytes that earlier operations (including Compact MME trains
    /// reading `A` or `B`) read or wrote, when each earlier view lies inside
    /// the write and its operation is already an ancestor through explicit
    /// `after` edges. Compact MME outputs (`C`), route words, and routed FP32
    /// products ([`CompactTrain::from_fp32`]) cannot overlap `reuse`. Infer
    /// data edges with [DagBinder::with_tiled_reuse] and the same spans. Every
    /// span must lie inside one owned data buffer. Other bytes keep single
    /// assignment.
    pub fn prepare_mixed_pipeline_reusing(
        &mut self,
        reuse: &[Span],
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_reusing(
            Signaling::Fused {
                table: None,
                depth: self.completion_depth(),
                policy: Fusion::MixedThroughput,
            },
            reuse,
            bind,
        )
    }

    /// Pack eligible BF16 and FP8-143 tiles, and the tiles of every
    /// [Operation::Fp32] product, in mixed dispatches.
    /// Each tile retains its own physical work descriptor and signal.
    /// Consumers wait for the entire product. A large product can delay
    /// independent work at the next list boundary, so measure this policy.
    /// See [Dag::new_tiled_mixed_pipeline] for eligibility.
    pub fn prepare_tiled_mixed_pipeline(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_tiled_mixed_pipeline_reusing(&[], bind)
    }

    /// Like [Self::prepare_tiled_mixed_pipeline], for a graph that rewrites
    /// caller scratch in order inside `reuse` spans, including graphs that
    /// hold [Operation::CompactMme] trains reading `A` or `B` from reused
    /// banks (such as alternating SRAM banks). Plain writes inside `reuse`
    /// may cover bytes that earlier operations read or wrote, when each
    /// earlier view lies inside the write and its operation is already an
    /// ancestor through explicit `after` edges. Compact MME outputs (`C`),
    /// route words, and routed FP32 products ([`CompactTrain::from_fp32`])
    /// cannot overlap `reuse`. Infer data edges with
    /// [DagBinder::with_tiled_reuse] and the same spans, and compile or count
    /// pages offline with [Dag::new_tiled_mixed_routed_reusing]. Every span
    /// must lie inside one owned data buffer. Other bytes keep single
    /// assignment.
    pub fn prepare_tiled_mixed_pipeline_reusing(
        &mut self,
        reuse: &[Span],
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_reusing(
            Signaling::Fused {
                table: None,
                depth: self.completion_depth(),
                policy: Fusion::TiledMixed,
            },
            reuse,
            bind,
        )
    }

    /// Pack tiled MME and TPC work, splitting publication only after a
    /// complete signal group. Use [DagBinder::with_tiled_dependencies]
    /// for dependency inference. The command image must fit one contiguous
    /// allocation from the shared pool. Every group must fit one window.
    /// Excludes Compact MME, parallel products and compute eDMA.
    ///
    /// Works on a stock and on a Compact MME owner. A graph that holds an
    /// [Operation::CompactMme] node is refused on both. Prepare such work as
    /// another program and run them in turn, for example in one
    /// [Self::run_sequence]. The Compact owner puts both MME ARCs into
    /// passthrough before this program and checks at every drained window
    /// that they forwarded exactly its descriptors.
    ///
    /// Opt in when a single publication runs out of completion credits.
    /// [Self::run] drains each window and checks the cumulative counters.
    /// [Self::run_streamed] checks the counters once after the last credit.
    ///
    /// The tiles of an [Operation::Fp32] product share lists of up to 64,
    /// as in [Self::prepare_tiled_mixed_pipeline].
    /// [Operation::DenseF32] uses a native hardware batch loop and counts
    /// as one MME work descriptor per engine for the entire stack.
    ///
    /// This is the only policy for a [g2cf_mme_desc::DenseF32Selection].
    /// An output update needs its seed in the same graph. Infer its edge
    /// with [DagBinder::with_tiled_dependencies]. Such a program runs only
    /// as a whole, through [Self::run], [Self::run_sequence], [Self::run_streamed]
    /// or the unmarked sequence profiles. Queue and marker traces refuse it.
    ///
    /// The program keeps exactly [Dag::tiled_window_pages] command pages and
    /// needs no more during preparation. It takes the first contiguous free
    /// run of that size. If none exists the call fails with
    /// [`PacketError::CommandSpace`], even when more pages are free in shorter
    /// runs. No page is taken and the session stays usable.
    ///
    /// [`PacketError::CommandSpace`]: crate::packets::PacketError::CommandSpace
    pub fn prepare_tiled_windows(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_tiled_windows_reusing(&[], bind)
    }

    /// Like [Self::prepare_tiled_windows], for a graph that rewrites caller
    /// scratch in order. Plain writes inside the `reuse` spans may cover
    /// bytes that earlier operations read or wrote, when each of them is an
    /// ancestor through explicit edges and lies inside the write. Infer data
    /// edges with [DagBinder::with_tiled_reuse] and the same spans. Every
    /// span must lie inside one owned data buffer. Other bytes keep single
    /// assignment.
    pub fn prepare_tiled_windows_reusing(
        &mut self,
        reuse: &[Span],
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_reusing(Signaling::tiled_windows(self.completion_depth()), reuse, bind)
    }

    fn prepare_reusing(
        &mut self,
        signaling: Signaling,
        reuse: &[Span],
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        if !reuse
            .iter()
            .all(|r| self.state.data_buffers.iter().any(|b| b.contains(*r)))
        {
            return Err("reused spans must lie inside owned data buffers".into());
        }
        self.state.check_healthy()?;
        self.session.dev.check_chain_pools()?;
        self.state.clear_carried_idle();
        let nodes = {
            let binder = DagBinder { state: &self.state };
            bind(&binder)?
        };
        self.prepare_graph(&GraphNodes::plain(&nodes).reusing(reuse), signaling, None)
    }

    /// Prepare a mixed pipeline with explicit [ParallelGemm] companions.
    /// Each selected node uses both engines for different narrow products.
    /// It occupies one passthrough slot, with one set of predecessors and
    /// one completion. A short result can wait longer for its sibling.
    /// Recompute any Compact route offsets from that combined schedule.
    ///
    /// Supply all dependencies or call [DagBinder::with_parallel_dependencies]
    /// with the final indices and the same companions. Both outputs remain
    /// owned by this graph until completion. Compute eDMA nodes are excluded.
    pub fn prepare_parallel_gemms(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<(Vec<Node>, Vec<ParallelGemm>)>,
    ) -> Result<PreparedDag> {
        self.state.check_healthy()?;
        self.session.dev.check_chain_pools()?;
        self.state.clear_carried_idle();
        let (nodes, pairs) = bind(&DagBinder { state: &self.state })?;
        self.prepare_graph(
            &GraphNodes::new(&nodes, &pairs)?,
            Signaling::Fused {
                table: None,
                depth: self.session.compute.state.sos_num,
                policy: Fusion::MixedThroughput,
            },
            None,
        )
    }

    /// Also consider cuts that save compute credits but remove fewer
    /// than two relays. This can fit a smaller command pool on later
    /// preparations, at the cost of a second lowering pass and sometimes
    /// longer execution. The initial, greedy layout must still fit.
    pub fn prepare_mixed_for_credits(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_optimized(Fusion::BalancedMixed, bind)
    }

    /// Fill each mixed list as far as possible. Avoids considering a
    /// second layout during preparation and preserves the original cuts.
    pub fn prepare_greedy_mixed_pipeline(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_optimized(Fusion::MixedPipeline, bind)
    }

    /// Opt-in variant of [Self::prepare_greedy_mixed_pipeline] that pins the canonical
    /// wait-free `mme_context(CMD_COMMIT)` in context slot 0 on its first use
    /// in each mixed MME list and reuses it (`dma_completion = 0`) on
    /// subsequent identical WDs, cycling custom WDs through slots `1..=7` with
    /// ordered FIFO channel-2 DMA retirement. These lists keep the original
    /// cuts and can use more credits than [Self::prepare_mixed_pipeline].
    ///
    /// Strictly gated to clean-room MME ARC sessions
    /// ([Self::open_compact_mme] / [Self::open_compact_mme_reports] /
    /// [Self::open_compact_mme_sram_b]), which
    /// verify pinned clean-room `eng_g2cf_mme.bin` images proving ordered
    /// channel-2 DMA retirement and `dma_completion = 0` context reuse.
    /// Fails closed on stock MME sessions.
    pub fn prepare_reused_contexts(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.state.check_healthy()?;
        if !self.has_compact_mme() || self.mme.is_none() {
            return Err(
                "reused MME contexts require clean-room MME firmware (DagSession::open_compact_mme, open_compact_mme_reports, or open_compact_mme_sram_b)"
                    .into(),
            );
        }
        self.prepare_optimized(Fusion::ReusedContexts, bind)
    }

    /// Extend [Self::prepare_long_runs] with opt-in checked shorter static
    /// QMAN programs (`WREG_32` / aligned `WREG_BULK` / `NOP`) on WDs `1..` of
    /// eligible ordinary stock multi-WD MME lists (`2..=64` WDs). Keeps exact
    /// list boundaries, full 736-byte WD 0 descriptors per engine (no
    /// cross-list carry), WD contexts, waits, switches, gates, completion
    /// checks, barrier counts, and Compact routed train encodings.
    pub fn prepare_short_programs(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_optimized(Fusion::ShortPrograms, bind)
    }

    /// Single-barrier two-bank compute eDMA pipeline fast path.
    ///
    /// Packs up to two compute eDMA transfers (using dedicated private SM2 SOB
    /// offsets 2 and 3), an ordered MME work-descriptor list with per-WD SM2
    /// eDMA wait gates, and an optional TPC work-descriptor list behind one
    /// outer scheduler barrier. Rejects unsupported schedules fail-closed.
    pub fn prepare_edma_pipeline(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_optimized(Fusion::EdmaRetire, bind)
    }

    /// Retain both eDMA counter values through host readback and clear.
    pub fn prepare_edma_pipeline_host_clear(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_optimized(Fusion::EdmaPipeline, bind)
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
        self.state.clear_carried_idle();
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
        self.settle_uploads(Session::finish_uploads)?;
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

    pub(in crate::runtime) fn check_kernel_image(
        &mut self,
        code: StagedKernel,
        image: &[u8],
    ) -> Result<()> {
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

    /// Validate, compile, upload, and readback-verify a DAG with per-launch
    /// dynamic base registers (`QMAN_WR64_BASE_ADDR0..K-1`, `1 <= K <= 16`).
    ///
    /// Tensor base addresses inside MME, TPC, and eDMA descriptors referencing
    /// [`DynamicDagBinder::dynamic_span`] / [`DynamicDagBinder::dynamic_subspan`]
    /// are encoded with Gaudi 2 `PACKET_WREG_64_SHORT` / `PACKET_WREG_64_LONG`
    /// packets so a single immutable [`PreparedDag`] can serve arbitrary
    /// per-launch HBM [`Span`]s via [`Self::run_with_bases`] or
    /// [`Self::run_sequence_with_bases`] with zero Stage-5 ARC firmware changes.
    pub fn prepare_dynamic(
        &mut self,
        slots: &[DynamicBaseSlot],
        bind: impl FnOnce(&DynamicDagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_dynamic_with(slots, Signaling::PerNode, &[], false, bind)
    }

    /// Like [`Self::prepare_dynamic`] with [`Self::prepare_grouped`] signaling.
    pub fn prepare_dynamic_grouped(
        &mut self,
        slots: &[DynamicBaseSlot],
        bind: impl FnOnce(&DynamicDagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_dynamic_with(slots, Signaling::Grouped, &[], false, bind)
    }

    /// Like [`Self::prepare_dynamic`] with [`Self::prepare_mixed_pipeline`]
    /// packing.
    pub fn prepare_dynamic_mixed_pipeline(
        &mut self,
        slots: &[DynamicBaseSlot],
        bind: impl FnOnce(&DynamicDagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_dynamic_with(
            slots,
            Signaling::Fused {
                table: None,
                depth: self.completion_depth(),
                policy: Fusion::MixedThroughput,
            },
            &[],
            true,
            bind,
        )
    }

    /// Like [`Self::prepare_dynamic`] with [`Self::prepare_short_programs`]
    /// MME list packing.
    pub fn prepare_dynamic_short_programs(
        &mut self,
        slots: &[DynamicBaseSlot],
        bind: impl FnOnce(&DynamicDagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_dynamic_with(
            slots,
            Signaling::Fused {
                table: None,
                depth: self.completion_depth(),
                policy: Fusion::ShortPrograms,
            },
            &[],
            true,
            bind,
        )
    }

    /// Like [`Self::prepare_dynamic`] with [`Self::prepare_tiled_windows`]
    /// multi-window packing.
    pub fn prepare_dynamic_tiled_windows(
        &mut self,
        slots: &[DynamicBaseSlot],
        bind: impl FnOnce(&DynamicDagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_dynamic_tiled_windows_reusing(slots, &[], bind)
    }

    /// Like [`Self::prepare_dynamic_tiled_windows`] with explicit `reuse`
    /// spans (which may lie in static resident buffers or dynamic base slots).
    pub fn prepare_dynamic_tiled_windows_reusing(
        &mut self,
        slots: &[DynamicBaseSlot],
        reuse: &[Span],
        bind: impl FnOnce(&DynamicDagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_dynamic_with(
            slots,
            Signaling::tiled_windows(self.completion_depth()),
            reuse,
            true,
            bind,
        )
    }

    /// Like [`Self::prepare_dynamic`] with [`Self::prepare_edma_pipeline`]
    /// single-barrier compute eDMA + MME + TPC packing.
    pub fn prepare_dynamic_edma_pipeline(
        &mut self,
        slots: &[DynamicBaseSlot],
        bind: impl FnOnce(&DynamicDagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.prepare_dynamic_with(
            slots,
            Signaling::Fused {
                table: None,
                depth: self.completion_depth(),
                policy: Fusion::EdmaRetire,
            },
            &[],
            true,
            bind,
        )
    }

    fn prepare_dynamic_with(
        &mut self,
        slots: &[DynamicBaseSlot],
        signaling: Signaling,
        reuse: &[Span],
        check_chain_pools: bool,
        bind: impl FnOnce(&DynamicDagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.state.check_healthy()?;
        if check_chain_pools {
            self.session.dev.check_chain_pools()?;
        }
        self.state.clear_carried_idle();
        let mut reserved = self.state.hbm.segment_spans();
        reserved.push(self.state.h6_reserved);
        reserved.push(self.state.h6_readback);
        reserved.push(self.state.shared.backing);
        if let Some(ex) = self.state.exchange_hbm {
            reserved.push(ex);
        }
        if let Some(c) = &self.state.compact {
            reserved.push(c.table_pool);
            reserved.push(c.route_backing);
            reserved.push(c.reset_nop_page);
        }
        let layout = DynamicBaseLayout::new(slots, &reserved)?;
        let effective = {
            let binder = DynamicDagBinder {
                state: &self.state,
                layout: &layout,
            };
            binder.effective_buffers()
        };
        if !reuse
            .iter()
            .all(|r| effective.iter().any(|b| b.contains(*r)))
        {
            return Err("reused spans must lie inside owned data buffers or dynamic base slots".into());
        }
        let nodes = {
            let binder = DynamicDagBinder {
                state: &self.state,
                layout: &layout,
            };
            bind(&binder)?
        };
        let input = GraphNodes::plain(&nodes).reusing(reuse);
        if input.nodes.iter().any(|n| {
            matches!(
                n.op,
                Operation::ExternalSignal(_) | Operation::ExternalWait(_)
            )
        }) {
            return Err(crate::packets::PacketError::UnsupportedExchangePath.into());
        }
        let plan = self.plan_resident_with_dynamic(&input, signaling, None, Some(&layout))?;
        self.stage_resident(plan, None)
    }

    fn prepare_with(
        &mut self,
        signaling: Signaling,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.state.check_healthy()?;
        self.state.clear_carried_idle();
        let nodes = {
            let binder = DagBinder { state: &self.state };
            bind(&binder)?
        };
        self.prepare_nodes(&nodes, signaling, None)
    }

    fn prepare_nodes(
        &mut self,
        nodes: &[Node],
        signaling: Signaling,
        flight: Option<FlightBank>,
    ) -> Result<PreparedDag> {
        self.prepare_graph(&GraphNodes::plain(nodes), signaling, flight)
    }

    fn prepare_graph(
        &mut self,
        input: &GraphNodes<'_>,
        signaling: Signaling,
        flight: Option<FlightBank>,
    ) -> Result<PreparedDag> {
        // Only ExchangeSession owns the matching NIC leases and remote waits.
        if input.nodes.iter().any(|n| matches!(n.op,
            Operation::ExternalSignal(_) | Operation::ExternalWait(_))) {
            return Err(crate::packets::PacketError::UnsupportedExchangePath.into());
        }
        let plan = self.plan_resident(input, signaling, flight)?;
        self.stage_resident(plan, flight)
    }

    fn plan_resident(
        &self,
        input: &GraphNodes<'_>,
        signaling: Signaling,
        flight: Option<FlightBank>,
    ) -> Result<PlannedDag> {
        self.plan_resident_with_dynamic(input, signaling, flight, None)
    }

    fn plan_resident_with_dynamic(
        &self,
        input: &GraphNodes<'_>,
        signaling: Signaling,
        flight: Option<FlightBank>,
        dynamic_bases: Option<&DynamicBaseLayout>,
    ) -> Result<PlannedDag> {
        if dynamic_bases.is_some() && flight.is_some() {
            return Err("overlapping flights do not support dynamic base registers".into());
        }
        let second = flight == Some(FlightBank::B);
        let alternate = second.then(|| self.sync.second_pool()).transpose()?;
        let pool = alternate.as_ref().unwrap_or(&self.sync.pool);
        let early_end = if self
            .mme
            .as_ref()
            .is_some_and(|p| p.capabilities() & CAP_COMPACT_EARLY_END != 0)
        {
            self.compact_setup.early_end()
        } else {
            EarlyEnd::Never
        };
        let (first_page, pages, graph, shared_table_id) = self.state.plan_dag_with_options(
            input,
            pool,
            signaling,
            self.compact_setup.share_identical_tables,
            early_end,
            dynamic_bases,
        )?;
        // Sealed Compact run tables may require SRAM B or pitched clips.
        // Reject unsupported bindings before the first table or page upload.
        if let Some(plan) = graph.compact_plan() {
            let pair = self.mme.as_ref().ok_or("Compact MME pair unavailable")?;
            plan.validate_caps(pair.capabilities())
                .map_err(|_| "unsupported Compact MME bindings on this firmware pair")?;
        }
        // All legal Compact route arrays share the table's HBM2 window.
        // Remember writes even on graphs prepared before a conflicting table.
        // Dynamic base writes are checked against live tables at launch time.
        let route_window_writes = if let Some(c) = &self.state.compact {
            let window = c.table_pool.address() >> 28;
            let mut effective_buffers = self.state.data_buffers.clone();
            if let Some(layout) = dynamic_bases {
                effective_buffers.extend_from_slice(layout.template_spans());
            }
            let writes: Vec<_> = packets::dag::graph_accesses(input, &effective_buffers)?
                .into_iter()
                .filter_map(|(s, write)| {
                    let is_template = dynamic_bases.is_some_and(|l| l.overlaps_any(s));
                    (write
                        && !is_template
                        && s.address() >> 28 <= window
                        && (s.address() + s.bytes() - 1) >> 28 >= window)
                        .then_some(s)
                })
                .collect();
            disjoint_route_writes(writes)?
        } else {
            Vec::new().into_boxed_slice()
        };
        // Each flight has a single target. Windowed preflight would prove
        // only that the pieces fit, while submit_inflight sends one CCB.
        // Enforce this before changing monitors or uploading commands.
        if flight.is_some() {
            flights::check_single_ccb(&graph, self.session.compute.state.sos_num)?;
            self.session.dag_ccb(&graph)?.finish()?;
        } else {
            self.session.preflight_graph(&graph)?;
        }
        Ok(PlannedDag { first_page, pages, graph, shared_table_id, route_window_writes })
    }

    fn stage_resident(&mut self, plan: PlannedDag, flight: Option<FlightBank>) -> Result<PreparedDag> {
        let PlannedDag { first_page, pages, graph, shared_table_id, route_window_writes } = plan;
        let second = flight == Some(FlightBank::B);
        let copies = graph.edma_workers() != 0;
        if copies {
            crate::runtime::edma::verify_cluster(&self.session.dev)?;
            if !second {
                self.sync
                    .configure(&self.session.dev.api, graph.configuration())
                    .inspect_err(|_| self.state.taint())?;
            }
        }
        if second {
            self.sync
                .configure_second(&self.session.dev.api, graph.configuration())
                .inspect_err(|_| self.state.taint())?;
        }
        let (span, image) = graph.image();
        let stage = (|| -> Result<()> {
            self.session.upload(span, image)?;
            if self.session.download(span)? != image {
                return Err("DAG command page readback mismatch".into());
            }
            if let Some(plan) = graph.dynamic_bases() {
                let prefix_span = plan.prefix_page();
                let prefix_image = plan.prefix_ecb_image();
                self.session.upload(prefix_span, prefix_image)?;
                if self.session.download(prefix_span)? != prefix_image {
                    return Err("DAG dynamic base prefix page readback mismatch".into());
                }
            }
            if let Some(plan) = graph.compact_plan() {
                if shared_table_id.is_none() {
                    self.session.upload(plan.table_span, &plan.table_bytes)?;
                }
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
        let mut prepared =
            self.state
                .commit_prepared_with_table(first_page, pages, graph, shared_table_id)?;
        prepared.route_window_writes = route_window_writes;
        Ok(prepared)
    }

    /// Re-read a prepared DAG's command pages (and Compact MME run table /
    /// immutable dynamic-base prefix ECB tail when applicable) from device
    /// memory and verify they remain byte-for-byte identical.
    pub fn verify_program(&mut self, program: &PreparedDag) -> Result<()> {
        self.state.validate_prepared(program)?;
        self.state.clear_carried_idle();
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
        if let Some(plan) = program.graph.dynamic_bases() {
            let prefix = match self.session.download(plan.prefix_page()) {
                Ok(d) => d,
                Err(e) => {
                    self.state.taint();
                    return Err(e);
                }
            };
            let expected = plan.prefix_ecb_image();
            if prefix.len() != expected.len()
                || prefix[PREFIX_STATIC_ECB_OFFSET..] != expected[PREFIX_STATIC_ECB_OFFSET..]
            {
                self.state.taint();
                return Err("DAG dynamic base prefix ECB changed after execution".into());
            }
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
            .apply_setup(reset_cfg)?;
        let mut ccb = self.session.compute.builder()?;
        ccb.compute(
            self.session.compute.info.index,
            self.session.compute.completion(),
            &[job],
        )?;
        let timing = self.session.compute.submit(&self.session.dev, ccb, 1)?;
        let after = self
            .mme
            .as_mut()
            .ok_or("missing MME ARC pair")?
            .read_setup()?;
        check_activation(before, after, true)?;
        Ok(timing.drained)
    }

    // `alone` promises that nothing else is published before the next checked
    // drain. A flight that may be joined by stock descriptors is not alone.
    fn prepare_mme<const PROFILE: bool>(
        &mut self,
        program: &PreparedDag,
        prior: Option<[G2cfMmeCtrlV1; 2]>,
        in_sequence: bool,
        alone: bool,
        profile: &mut RunProfile,
    ) -> Result<Option<[G2cfMmeCtrlV1; 2]>> {
        let Some(pair) = &mut self.mme else {
            return Ok(None);
        };
        let keep = alone && leaves_mme_idle(&program.graph);
        if pair.has_profiles() {
            return self
                .prepare_profile::<PROFILE>(program, prior, keep, profile)
                .map(Some);
        }
        let Some(plan) = program.graph.compact_plan() else {
            // A released table is no longer live and is not worth keeping.
            let keep = keep && self.active_compact_table.is_some();
            if !keep {
                self.active_compact_table = None;
            }
            let start = PROFILE.then(Instant::now);
            let (snapshot, applied) = pair.enter_uncompacted(prior, keep)?;
            if let Some(t) = start.filter(|_| applied) {
                profile.mme_apply = t.elapsed();
            }
            return Ok(Some(snapshot));
        };
        let table_id = program
            .compact_table_id
            .ok_or("missing Compact MME table binding")?;
        let key = (program.generation, table_id);
        let cur = prior.map_or_else(|| pair.read_setup(), Ok)?;
        if cur[0].wd_seq != cur[1].wd_seq {
            return Err("MME ARC 31/32 wd_seq diverged before submission".into());
        }
        let mut cfg = plan.cfg;
        let origin = compact_cursor_origin(
            cur[0].wd_seq,
            plan.total_mme_wds,
            plan.resets_wd_seq,
            in_sequence,
            self.compact_setup,
        );
        if let Some(start) = origin {
            cfg.wd_seq_start = start;
            if self.active_compact_table == Some(key) && pair.same_active_config(cfg) {
                return Ok(Some(cur));
            }
        } else {
            self.active_compact_table = None;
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
            .apply_setup(cfg)?;
        check_activation(cur, applied, origin.is_none())?;
        if let Some(t) = start {
            profile.mme_apply = t.elapsed();
        }
        self.active_compact_table = Some(key);
        Ok(Some(applied))
    }

    fn taint_and_restore(&mut self) {
        self.state.taint();
        // A bounded local submission may still be using the active table.
        // The group retains mappings and handles the terminal drain.
        if self.exchange.is_some() && self.session.compute.group_timeout.is_some() {
            self.retain_exchange_device();
            return;
        }
        self.active_compact_table = None;
        self.compact_setup = CompactSetupPolicy::NONE;
        self.selective_clear = false;
        let _ = self.session.set_completion_spin_limit(Duration::ZERO);
        if let Some(pair) = &mut self.mme {
            pair.disable_parallel();
            pair.set_fast_profile_select(false);
            // Refused while an engine owes a report. See hold_for_report.
            let _ = pair.restore_passthrough();
        }
    }

    fn validate_for_execution(&self, programs: &[&PreparedDag]) -> Result<()> {
        self.state.validate_sequence(programs)?;
        self.validate_execution_capacity::<false>(programs)
    }

    fn validate_execution_capacity<const STREAM: bool>(
        &self,
        programs: &[&PreparedDag],
    ) -> Result<()> {
        self.state.check_replay_writes(programs)?;
        if let Some(pair) = &self.mme {
            if pair.has_profiles() {
                pair.check_profile_capacity(programs.len())?;
                for p in programs {
                    if p.graph.compact_plan().is_some()
                        && !pair.registered((p.generation, p.slot_id))
                    {
                        return Err("Compact graph is outside the retained MME profile set".into());
                    }
                }
            }
            // A streamed graph requests only its final boundary, irrespective
            // of the number of strict windows or credit-sized publications.
            pair.check_report_capacity(programs.iter().map(|p| {
                if STREAM {
                    1
                } else {
                    p.graph.windows.len().max(1)
                }
            }))?;
        }
        Ok(())
    }

    /// Execute a prepared DAG with resident operands. Opt-in G2R1 uses one
    /// private RX per drained window. Wait synchronously for exact V3 CG drain, verify
    /// all eight private SM2 SOBs (and per-ARC MME counters when opened with
    /// Compact MME), and clear the used SOBs back to zero. A multi-dispatch
    /// graph may first need a drained zero-WD cursor reset. Its credit is
    /// counted in compute_increments. Timings cover the graph itself.
    pub fn run(&mut self, program: &PreparedDag) -> Result<RunReport> {
        self.validate_for_execution(&[program])?;
        let prior = self
            .state
            .take_carried_idle(self.compact_setup.carry_verified_idle_state);
        let (report, drained, _) = self.run_validated::<false>(
            program,
            &program.graph,
            prior,
            false,
            Session::encode_graph,
        )?;
        self.state
            .store_carried_idle(self.compact_setup.carry_verified_idle_state, drained);
        Ok(report)
    }

    /// Execute a [`PreparedDag`] after binding concrete caller-owned HBM
    /// [`Span`]s to its declared dynamic base register slots
    /// (`QMAN_WR64_BASE_ADDR0..K-1`).
    ///
    /// Fails closed before issuing any DMA upload or doorbell if any `Span` is
    /// unowned, non-HBM, misaligned, smaller than its declared slot size, or
    /// aliases a written dynamic or static buffer. Synchronously uploads the
    /// per-launch base-load prefix payload (`<= 760` bytes) to the program's
    /// dedicated prefix page, executes the broadcast `WREG_BULK 0xa900` +
    /// H6-3262 `QmanDelay` prefix dispatch ahead of the immutable DAG body,
    /// and drains synchronously to exact V3 completion.
    pub fn run_with_bases(
        &mut self,
        program: &PreparedDag,
        bases: &[Span],
    ) -> Result<RunReport> {
        let (report, _) = self.run_with_bases_inner::<false>(program, bases)?;
        Ok(report)
    }

    /// Like [`Self::run_with_bases`], returning host phase timings.
    pub fn run_with_bases_profiled(
        &mut self,
        program: &PreparedDag,
        bases: &[Span],
    ) -> Result<(RunReport, RunProfile)> {
        self.run_with_bases_inner::<true>(program, bases)
    }

    fn run_with_bases_inner<const PROFILE: bool>(
        &mut self,
        program: &PreparedDag,
        bases: &[Span],
    ) -> Result<(RunReport, RunProfile)> {
        let start = PROFILE.then(Instant::now);
        self.state.validate_sequence_allowing_dynamic(&[program])?;
        self.validate_execution_capacity::<false>(&[program])?;
        let prefix_upload = self.state.validate_dynamic_bindings(program, bases)?;
        let validation = start.map_or(Duration::ZERO, |t| t.elapsed());
        let prior = self
            .state
            .take_carried_idle(self.compact_setup.carry_verified_idle_state);
        if let Some((upload_span, upload_bytes)) = prefix_upload {
            self.session
                .upload(upload_span, &upload_bytes)
                .inspect_err(|_| self.taint_and_restore())?;
        }
        let (report, drained, mut profile) = self.run_validated::<PROFILE>(
            program,
            &program.graph,
            prior,
            false,
            Session::encode_graph,
        )?;
        self.state
            .store_carried_idle(self.compact_setup.carry_verified_idle_state, drained);
        profile.validation = validation;
        Ok((report, profile))
    }

    /// Execute a nonempty ordered sequence of `(PreparedDag, &[Span])` pairs,
    /// validating every handle and every per-launch dynamic base binding
    /// upfront before issuing any upload or doorbell.
    ///
    /// Each step drains synchronously before the next step updates its
    /// `QMAN_WR64_BASE_ADDR*` prefix page, guaranteeing zero overlap or race
    /// on shared QMAN base registers across steps (including repeated launches
    /// of the same [`PreparedDag`] with different concrete HBM [`Span`]s).
    /// Static programs may be mixed in the same sequence by passing `&[]`.
    pub fn run_sequence_with_bases(
        &mut self,
        steps: &[(&PreparedDag, &[Span])],
    ) -> Result<Vec<RunReport>> {
        if steps.is_empty() {
            return Err("empty resident DAG sequence".into());
        }
        let programs: Vec<&PreparedDag> = steps.iter().map(|&(p, _)| p).collect();
        self.state.validate_sequence_allowing_dynamic(&programs)?;
        self.validate_execution_capacity::<false>(&programs)?;
        let mut uploads = Vec::with_capacity(steps.len());
        for &(program, bases) in steps {
            uploads.push(self.state.validate_dynamic_bindings(program, bases)?);
        }
        let mut reports = Vec::with_capacity(steps.len());
        let mut prior = self
            .state
            .take_carried_idle(self.compact_setup.carry_verified_idle_state);
        for (i, (&(program, _), prefix_upload)) in steps.iter().zip(uploads).enumerate() {
            if let Some((upload_span, upload_bytes)) = prefix_upload {
                self.session
                    .upload(upload_span, &upload_bytes)
                    .inspect_err(|_| self.taint_and_restore())
                    .map_err(|e| RouteRefusal::at(e, i))?;
            }
            let (report, drained, _) = self
                .run_validated::<false>(
                    program,
                    &program.graph,
                    prior,
                    i > 0,
                    Session::encode_graph,
                )
                .map_err(|e| RouteRefusal::at(e, i))?;
            reports.push(report);
            prior = Some(drained);
        }
        if let Some(drained) = prior {
            self.state
                .store_carried_idle(self.compact_setup.carry_verified_idle_state, drained);
        }
        Ok(reports)
    }

    /// Execute a nonempty ordered slice, including repeats, with a separate
    /// synchronous drain per window and report per graph. Validate every handle before
    /// publishing anything. Only within this call (or across calls when
    /// [`CompactSetupPolicy::carry_verified_idle_state`] is opted in), the previous
    /// verified zero readback and ARC snapshots serve as the next idle preflight.
    /// A subsequent multi-dispatch Compact table can align its first slot
    /// during activation. The first graph and an impending cursor wrap may
    /// still require a reset credit, included in the affected report.
    ///
    /// Stops at the first error. Already executed graphs are not rolled back.
    /// Use separate [`Self::run`] calls for intervening host operations.
    pub fn run_sequence(&mut self, programs: &[&PreparedDag]) -> Result<Vec<RunReport>> {
        self.validate_for_execution(programs)?;
        let mut reports = Vec::with_capacity(programs.len());
        let mut prior = self
            .state
            .take_carried_idle(self.compact_setup.carry_verified_idle_state);
        for (i, program) in programs.iter().enumerate() {
            let (report, drained, _) = self
                .run_validated::<false>(
                    program,
                    &program.graph,
                    prior,
                    i > 0,
                    Session::encode_graph,
                )
                .map_err(|e| RouteRefusal::at(e, i))?;
            reports.push(report);
            prior = Some(drained);
        }
        if let Some(drained) = prior {
            self.state
                .store_carried_idle(self.compact_setup.carry_verified_idle_state, drained);
        }
        Ok(reports)
    }

    pub(super) fn profile_run(&mut self, program: &PreparedDag) -> Result<(RunReport, RunProfile)> {
        let start = Instant::now();
        self.validate_for_execution(&[program])?;
        let validation = start.elapsed();
        let prior = self
            .state
            .take_carried_idle(self.compact_setup.carry_verified_idle_state);
        let (report, drained, mut profile) = self.run_validated::<true>(
            program,
            &program.graph,
            prior,
            false,
            Session::encode_graph,
        )?;
        self.state
            .store_carried_idle(self.compact_setup.carry_verified_idle_state, drained);
        profile.validation = validation;
        Ok((report, profile))
    }

    /// Publish ordered portions of the same validated command list as CG
    /// slots retire. Requires one free credit and one free 256-byte fetch.
    /// Only the final drain samples all eight SOBs and both ARC records.
    /// Keep [Self::run] for diagnostic checks at every window boundary.
    /// Opt-in because a bad intermediate state is diagnosed later.
    pub fn run_streamed(&mut self, program: &PreparedDag) -> Result<ProfiledRun> {
        let start = Instant::now();
        self.state.validate_sequence(&[program])?;
        self.validate_execution_capacity::<true>(&[program])?;
        let validation = start.elapsed();
        let prior = self
            .state
            .take_carried_idle(self.compact_setup.carry_verified_idle_state);
        let (report, drained, mut host) = self
            .publish_and_check::<true, true>(
                program,
                &program.graph,
                prior,
                false,
                Session::encode_graph,
                |_| {},
            )
            .inspect_err(|_| self.taint_and_restore())?;
        self.state
            .store_carried_idle(self.compact_setup.carry_verified_idle_state, drained);
        host.validation = validation;
        Ok(ProfiledRun {
            report,
            host,
            device: None,
        })
    }

    fn run_validated<const PROFILE: bool>(
        &mut self,
        program: &PreparedDag,
        commands: &Dag,
        prior: Option<Drained>,
        in_sequence: bool,
        encode: impl FnOnce(&Session, &Dag) -> Result<(Ccb, Vec<Ccb>)>,
    ) -> Result<(RunReport, Drained, RunProfile)> {
        self.publish_and_check::<PROFILE, false>(
            program,
            commands,
            prior,
            in_sequence,
            encode,
            |_| {},
        )
        .inspect_err(|_| self.taint_and_restore())
    }

    // Only after the exact CG drain. Preserve cumulative thresholds on
    // intermediate windows. Independent G2R1 writers can run while the host
    // reads the eight SOBs. Charge overlapping time to the SOB phases once.
    //
    // `passed` is what a table active since its snapshot must have counted.
    fn check_window<const PROFILE: bool>(
        &mut self,
        expected: [u32; 4],
        final_window: bool,
        sparse: bool,
        passed: Option<pair::Passed>,
        profile: &mut RunProfile,
    ) -> Result<([u32; 8], Option<[G2cfMmeCtrlV1; 2]>, Duration)> {
        // A sparse check reads only the words this run signals. The next
        // full read covers the others (see set_sob_audit_interval).
        let interval = self.sob_audit.filter(|_| sparse && self.selective_clear);
        let mask = words_to_check(expected, interval, self.unaudited);
        let full = mask == ALL_SOBS;
        let mut sobs = [0; 8];
        let mut spent = Duration::ZERO;
        let mut check = |session: &Session| -> Result<Duration> {
            let start = PROFILE.then(Instant::now);
            sobs = self.sync.selected_counters(mask);
            check_sobs(sobs, expected)?;
            let counters = start.map_or(Duration::ZERO, |t| t.elapsed());
            profile.counters += counters;
            // A virtual-only chain has no pending SOB clear.
            if final_window && sobs != [0; 8] {
                if self.selective_clear {
                    self.sync.clear_changed(&session.dev.api, false, expected)?;
                } else if expected[2] != 0 || expected[3] != 0 {
                    self.sync
                        .clear_compute(&session.dev.api, expected[3] != 0)?;
                } else {
                    self.sync.clear_pair(&session.dev.api)?;
                }
                spent = start.map_or(Duration::ZERO, |t| t.elapsed());
                profile.clear_readback += spent - counters;
            } else {
                spent = counters;
            }
            Ok(spent)
        };
        let cores = if let Some(pair) = &mut self.mme {
            let cores =
                pair.read_boundary::<PROFILE>(&mut self.session, &mut profile.mme_readback, check);
            Some(cores.map_err(|e| {
                // A checked final window has also cleared the counters.
                let expected = if final_window { [0; 4] } else { expected };
                pair.explain(e, passed, || check_sobs(self.sync.all_counters(), expected))
            })?)
        } else {
            check(&self.session)?;
            None
        };
        // A full read after the drain (and the clear above) covers every
        // earlier sparse run. Count runs, not intermediate windows.
        if full {
            self.unaudited = 0;
        } else if final_window {
            self.unaudited = self.unaudited.saturating_add(1);
        }
        Ok((sobs, cores, spent))
    }

    fn publish_and_check<const PROFILE: bool, const STREAM: bool>(
        &mut self,
        program: &PreparedDag,
        commands: &Dag,
        prior: Option<Drained>,
        in_sequence: bool,
        encode: impl FnOnce(&Session, &Dag) -> Result<(Ccb, Vec<Ccb>)>,
        mut observe: impl FnMut((u32, Timing)),
    ) -> Result<(RunReport, Drained, RunProfile)> {
        self.session.finish_uploads()?;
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
            // The full entry read also covers earlier sparse runs.
            self.unaudited = 0;
        }
        profile.preflight = elapsed();
        let before_compute = self.session.counts()[0];
        let mme_before = self.prepare_mme::<PROFILE>(
            program,
            prior.and_then(|d| d.mme),
            in_sequence,
            true,
            &mut profile,
        )?;
        profile.mme_setup = elapsed();
        // A cursor reset can change PI. Select the encoding only now.
        let mut doorbell = Duration::ZERO;
        let mut drained = Duration::ZERO;
        let passed = |window: usize, resets: bool, slots: u32| {
            mme_before.map(|before| pair::Passed {
                before,
                resets,
                slots,
                program: Some(0),
                window,
            })
        };
        let timing = if STREAM {
            let port = &self.session.compute;
            let batches = commands.stream_batches(
                port.builder()?,
                port.info.index,
                port.completion(),
                [
                    self.session.mme.num_completions,
                    self.session.tpc.num_completions,
                ],
                port.state.sos_num,
            )?;
            profile.encoding = elapsed();
            let (timing, stats) = self
                .session
                .stream_compute(batches, program.graph.increments())?;
            profile.streaming = Some(stats);
            timing
        } else {
            let mut previous = None;
            let (ccb, prefix) = encode(&self.session, commands)?;
            profile.encoding = elapsed();
            let extra = commands.dynamic_prefix_increments();
            let mut start = 0u32;
            let mut submitted = 0u32;
            // The following CCBs were encoded using this exact CG configuration.
            let depth = self.session.compute.state.sos_num;
            let cg = self.session.compute.completion();
            for (i, (part, w)) in prefix.into_iter().zip(&commands.windows).enumerate() {
                let credits = (w.end - start) + if i == 0 { extra } else { 0 };
                let timing = self
                    .session
                    .compute
                    .submit(&self.session.dev, part, credits)?;
                start = w.end;
                submitted += credits;
                if PROFILE {
                    if let Some(boundary) = previous {
                        profile.inter_window_gap += timing.submitted.duration_since(boundary);
                    }
                    previous = Some(timing.completed);
                    observe((submitted, timing));
                }
                let current = self.session.compute.completion();
                if depth != self.session.compute.state.sos_num
                    || cg.index != current.index
                    || cg.tdr != current.tdr
                    || cg.force_order_inc != current.force_order_inc
                {
                    return Err("compute completion configuration changed between windows".into());
                }
                doorbell += timing.doorbell;
                drained += timing.drained;
                profile.submission += elapsed();
                let sparse = self.sob_audit.is_some();
                let (_, cores, spent) = self.check_window::<PROFILE>(
                    [w.counters[0], w.counters[1], w.edma, w.edma_bank],
                    false,
                    sparse,
                    passed(i, false, w.routed + w.stock),
                    &mut profile,
                )?;
                match (mme_before, cores) {
                    (Some(before), Some(after)) => {
                        // Without a run table the cursor may wrap, as in
                        // the check after the last window.
                        let compact = program.graph.compact_plan();
                        let compact = compact.map(|_| (false, w.routed, w.stock));
                        pair::check_progress(before, after, compact, w.stock)?;
                    }
                    (None, None) if program.graph.compact_plan().is_none() && w.routed == 0 => {}
                    _ => return Err("inconsistent MME owner at window boundary".into()),
                }
                profile.mme_check += elapsed() - spent;
            }
            let timing = self.session.compute.submit(
                &self.session.dev,
                ccb,
                program.graph.increments() - submitted,
            )?;
            if let Some(boundary) = previous {
                profile.inter_window_gap += timing.submitted.duration_since(boundary);
            }
            if PROFILE {
                observe((program.graph.increments(), timing));
            }
            timing
        };
        profile.submission += elapsed();
        let [edma0, edma1] = program.edma_counters();
        let sparse = self.sob_audit.is_some();
        let (sobs, mme_after, spent) = self.check_window::<PROFILE>(
            [program.counters()[0], program.counters()[1], edma0, edma1],
            true,
            sparse,
            program.graph.compact_plan().and_then(|p| {
                let last = commands.windows.len().saturating_sub(1);
                passed(last, p.resets_wd_seq, p.total_mme_wds)
            }),
            &mut profile,
        )?;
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
        self.state.clear_carried_idle();
        let generation = program.generation;
        let prog_key = (generation, program.slot_id);
        if self.mme.as_ref().is_some_and(|p| p.registered(prog_key)) {
            self.state.validate_prepared(&program)?;
            self.evict_compact_profiles()?;
        }
        if self
            .state
            .release_prepared(program)?
            .is_some_and(|id| self.active_compact_table == Some((generation, id)))
        {
            self.active_compact_table = None;
        }
        Ok(())
    }

    /// Advance the command-pool generation while idle and reclaim all command
    /// pages and Compact MME run-table slots. Any previously prepared
    /// [`PreparedDag`] handles from earlier generations fail closed on use.
    pub fn reset_programs(&mut self) -> Result<()> {
        self.state.clear_carried_idle();
        self.evict_compact_profiles()?;
        self.state.reset_programs()?;
        self.active_compact_table = None;
        Ok(())
    }

    /// Cumulative `[compute, tx, rx]` completion group counters for this owner.
    /// Counts an [Self::upload_from] transfer once a call has seen its end.
    pub fn completions(&self) -> [u64; 3] {
        self.session.counts()
    }

    /// Current compute stream CCB byte producer index (wraps modulo `u32::MAX + 1`).
    pub fn compute_pi(&self) -> u32 {
        self.session.compute.info.current_pi
    }

    /// Restore MME ARCs to `mode == 0` (when opened with Compact MME), unmap
    /// DCCM mappings, and close the exclusive SCAL context.
    /// The registered signal hook runs during teardown even on failure.
    /// For implicit drop, check [crate::runtime::signal_restore_status].
    ///
    /// Returns an error if an [UploadBuffer] is still in use. The session
    /// ends anyway, but the card stays open until the last one is dropped.
    /// Uploads that are still running end first. If the last one ended late or
    /// unexpectedly, the session closes completely and this returns the error.
    ///
    /// If an engine still owes a completion report, the card and all memory
    /// stay in use and this returns [MmeReportPending]. Ask
    /// [Self::pending_mme_report] first to keep the choice.
    pub fn close(mut self) -> Result<()> {
        let mut result = self.end_uploads();
        if let Some(e) = self.hold_for_report() {
            return after_unload(self, Err(e.into()));
        }
        if self.mme.as_ref().is_some_and(Pair::has_profiles) && self.state.check_healthy().is_ok() {
            result = Device::combine(result, self.evict_compact_profiles());
        }
        if let Some(mut pair) = self.mme.take() {
            result = Device::combine(result, pair.restore_passthrough().map(|_| ()));
            drop(pair);
        }
        let result = Device::combine(result, self.session.dev.close());
        let exchange = self.exchange.take();
        let result = after_unload(self, result);
        match exchange {
            Some(mut storage) => Device::combine(result, storage.check_health()),
            None => result,
        }
    }

    /// Leave the mappings, SCAL and all memory in place if an engine can
    /// still write its report. Uploads must have ended.
    fn hold_for_report(&mut self) -> Option<MmeReportPending> {
        let pending = self.mme.as_mut()?.poll_owed()?;
        std::mem::forget(self.mme.take());
        self.session.dev.hold();
        Some(pending)
    }

    /// Let all uploads end before a close. A failure taints the session, as in
    /// [Self::finish_uploads].
    fn end_uploads(&mut self) -> Result<()> {
        self.session
            .drop_uploads()
            .inspect_err(|_| self.state.taint())
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::capacity::{COMPACT_SETUP_PAGES, SETUP_PAGES};
    mod active_table;
    mod budget;
    mod capacity;
    mod compact_windows;
    mod dynamic_bases;
    mod host_compile;
    mod page_bound;
    mod sram_footprint;
    mod table_pool;
    mod window_pages;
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

    #[test]
    fn owner_id_exhaustion_is_typed_and_permanent() {
        let counter = AtomicU64::new(u64::MAX - 2);
        assert_eq!(OwnerId::take(&counter).unwrap().0, u64::MAX - 1);
        assert_eq!(OwnerId::take(&counter).unwrap().0, u64::MAX);
        for _ in 0..2 {
            let error = OwnerId::take(&counter).unwrap_err();
            assert!(error.is::<DagOwnerIdExhausted>());
            assert_eq!(counter.load(Ordering::Relaxed), u64::MAX);
        }
    }

    #[test]
    fn owner_id_last_reservation_has_one_winner() {
        let counter = AtomicU64::new(u64::MAX - 1);
        std::thread::scope(|scope| {
            let workers = [(); 4].map(|_| {
                scope.spawn(|| match OwnerId::take(&counter) {
                    Ok(id) => {
                        assert_eq!(id.0, u64::MAX);
                        true
                    }
                    Err(error) => {
                        assert!(error.is::<DagOwnerIdExhausted>());
                        false
                    }
                })
            });
            let won = workers.map(|worker| worker.join().unwrap());
            assert_eq!(won.into_iter().filter(|&ok| ok).count(), 1);
        });
    }

    pub(super) fn make_state(hbm_bytes: u64, shared_bytes: u64) -> ResidentState {
        make_state_sram(hbm_bytes, shared_bytes, SRAM_BYTES)
    }

    pub(in crate::runtime::dag) struct OfflineState(ResidentState);

    impl OfflineState {
        pub(in crate::runtime::dag) fn new(
            hbm_bytes: u64,
            shared_bytes: u64,
            sram_bytes: u64,
        ) -> Self {
            Self(make_state_sram(hbm_bytes, shared_bytes, sram_bytes))
        }

        pub(in crate::runtime::dag) fn stage(&mut self, k: &Authenticated<'_>) -> StagedKernel {
            stage_offline(&mut self.0, k)
        }

        pub(in crate::runtime::dag) fn alloc_sram(&mut self, bytes: u64) -> Result<ResidentBuffer> {
            self.0.alloc_data(Memory::Sram, bytes, CACHE_LINE)
        }

        pub(in crate::runtime::dag) fn binder(&self) -> DagBinder<'_> {
            DagBinder { state: &self.0 }
        }

        pub(in crate::runtime::dag) fn prepare_fused(
            &mut self,
            nodes: &[Node],
            trains: bool,
        ) -> Result<PreparedDag> {
            let policy = if trains {
                Fusion::Trains
            } else {
                Fusion::Chains
            };
            let (first, pages, graph) = self.0.plan_dag(
                nodes,
                &sync_pool(),
                Signaling::Fused {
                    table: None,
                    depth: 128,
                    policy,
                },
            )?;
            self.0.commit_prepared(first, pages, graph)
        }

        pub(in crate::runtime::dag) fn release(&mut self, prog: PreparedDag) -> Result<()> {
            self.0.release_prepared(prog).map(|_| ())
        }

        pub(in crate::runtime::dag) fn free_command_pages(&self) -> usize {
            self.0.shared.free_command_pages()
        }

        pub(in crate::runtime::dag) fn trace_images(
            &self,
            prog: &PreparedDag,
        ) -> Result<(Vec<u8>, Vec<u8>)> {
            let mark_scratch = self.0.trace_scratch(prog.graph.marker_pages())?;
            let marked = prog.graph.marked(mark_scratch)?;
            let queue_scratch = self.0.trace_scratch(prog.queue_trace_pages())?;
            let (queued, _) = prog.graph.worker_markers(queue_scratch)?;
            Ok((marked.image().1.to_vec(), queued.image().1.to_vec()))
        }
    }

    pub(in crate::runtime::dag) struct OfflineCompactState(ResidentState);

    impl OfflineCompactState {
        pub(in crate::runtime::dag) fn new(hbm_bytes: u64, shared_bytes: u64) -> Self {
            Self(make_compact_state(HBM_BASE, hbm_bytes, shared_bytes))
        }

        pub(in crate::runtime::dag) fn stage(&mut self, k: &Authenticated<'_>) -> StagedKernel {
            stage_offline(&mut self.0, k)
        }

        pub(in crate::runtime::dag) fn alloc_hbm(&mut self, bytes: u64) -> Result<ResidentBuffer> {
            self.0.alloc_data(Memory::Hbm, bytes, CACHE_LINE)
        }

        pub(in crate::runtime::dag) fn alloc_sram(&mut self, bytes: u64) -> Result<ResidentBuffer> {
            self.0.alloc_data(Memory::Sram, bytes, CACHE_LINE)
        }

        pub(in crate::runtime::dag) fn alloc_compact_routes(
            &mut self,
            bytes: u64,
        ) -> Result<ResidentBuffer> {
            self.0.alloc_compact_routes(bytes)
        }

        pub(in crate::runtime::dag) fn binder(&self) -> DagBinder<'_> {
            DagBinder { state: &self.0 }
        }

        /// Pages kept by a program under the given policy, or under the
        /// windowed policy without one. Keeps nothing allocated.
        pub(in crate::runtime::dag) fn pages_with(
            &self,
            nodes: &[Node],
            policy: Option<Fusion>,
        ) -> Result<usize> {
            let signaling = match policy {
                Some(policy) => Signaling::Fused {
                    table: None,
                    depth: 128,
                    policy,
                },
                None => Signaling::Windowed(WindowPolicy {
                    depth: 128,
                    pair_relays: false,
                }),
            };
            Ok(self.0.plan_dag(nodes, &sync_pool(), signaling)?.1)
        }

        pub(in crate::runtime::dag) fn prepare_mixed(
            &mut self,
            nodes: &[Node],
            share_identical_tables: bool,
        ) -> Result<PreparedDag> {
            let (first, pages, graph, shared) = self.0.plan_dag_with_sharing(
                &GraphNodes::plain(nodes),
                &sync_pool(),
                Signaling::Fused {
                    table: None,
                    depth: 128,
                    policy: Fusion::MixedPipeline,
                },
                share_identical_tables,
                EarlyEnd::Never,
            )?;
            self.0
                .commit_prepared_with_table(first, pages, graph, shared)
        }
    }

    /// What an open would take from both pools.
    fn need(config: DagConfig, profile: DagProfile) -> PoolFree {
        let reservation = DagCandidate::from(config).reservation(profile);
        reservation.unwrap().need
    }

    fn plan_hbm_segments(total: u64, cap: u64) -> Result<Vec<u64>> {
        SegmentPlan::new(total, cap).map(SegmentPlan::sizes)
    }

    fn make_state_sram(hbm_bytes: u64, shared_bytes: u64, sram_bytes: u64) -> ResidentState {
        let cfg = DagConfig {
            hbm_bytes,
            shared_bytes,
        };
        let global = Arena::hbm(HBM_BASE, need(cfg, DagProfile::StockWide).global_hbm)
            .unwrap()
            .backing();
        let shared = Arena::hbm(SHARED_BASE, need(cfg, DagProfile::StockWide).hbm_shared)
            .unwrap()
            .backing();
        ResidentState::new(global, sram_bytes, shared, &sync_pool(), false).unwrap()
    }

    fn make_compact_state(base: u64, hbm_bytes: u64, shared_bytes: u64) -> ResidentState {
        let cfg = DagConfig {
            hbm_bytes,
            shared_bytes,
        };
        let global = Arena::hbm(base, need(cfg, DagProfile::CompactWide).global_hbm)
            .unwrap()
            .backing();
        let shared = Arena::hbm(SHARED_BASE, need(cfg, DagProfile::CompactWide).hbm_shared)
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

    pub(super) fn prepare_offline(
        state: &mut ResidentState,
        nodes: &[Node],
    ) -> Result<PreparedDag> {
        let (first, pages, graph) = state.plan_dag(nodes, &sync_pool(), Signaling::PerNode)?;
        state.commit_prepared(first, pages, graph)
    }

    #[test]
    fn stock_shared_capacity_is_explicit_and_bounded() {
        assert_eq!(DagConfig::default().shared_bytes, 1 << 20);
        assert_eq!(MAX_SHARED_BYTES, 64 << 20);
        assert_eq!(MAX_STOCK_SHARED_BYTES + 2 * PAGE, 128 << 20);
        assert_eq!(MAX_COMPACT_SHARED_BYTES + 3 * PAGE, 128 << 20);
        for shared_bytes in [
            64 << 20,
            MAX_SHARED_BYTES + PAGE,
            80 << 20,
            96 << 20,
            104 << 20,
            112 << 20,
            120 << 20,
            127 << 20,
            MAX_COMPACT_SHARED_BYTES,
            MAX_STOCK_SHARED_BYTES,
        ] {
            let cfg = DagConfig {
                hbm_bytes: MIN_HBM_BYTES,
                shared_bytes,
            };
            assert_eq!(cfg.validate().unwrap(), cfg);
            assert_eq!(need(cfg, DagProfile::StockWide).hbm_shared, shared_bytes + 2 * PAGE);
            let compact = shared_bytes <= MAX_COMPACT_SHARED_BYTES;
            assert_eq!(cfg.validate_compact().is_ok(), compact);
            assert_eq!(cfg.validate_compact_wide().unwrap(), cfg);
            if !compact {
                // All three paths must refuse before SCAL or the device lease.
                for images in [
                    Images::DagCompactMme,
                    Images::DagCompactReports,
                    Images::DagCompactSramB,
                ] {
                    for result in [
                        DagSession::open_inner(cfg, None, images),
                        DagSession::open_inner(cfg, Some(MIN_HBM_BYTES), images),
                    ] {
                        assert!(
                            matches!(result, Err(e) if e.to_string().contains("mme-sram-wide.json"))
                        );
                    }
                }
            }
        }
        for shared_bytes in [
            MAX_SHARED_BYTES + 1,
            MAX_STOCK_SHARED_BYTES - 1,
            MAX_STOCK_SHARED_BYTES + PAGE,
            128 << 20,
            u64::MAX,
        ] {
            let bad = DagConfig {
                hbm_bytes: MIN_HBM_BYTES,
                shared_bytes,
            };
            assert!(bad.validate().is_err());
            assert!(bad.validate_compact().is_err());
        }
    }

    #[test]
    fn wide_stock_capacity_is_separate_and_bounded() {
        assert_eq!(MAX_STOCK_WIDE_SHARED_BYTES + 2 * PAGE, 224 << 20);
        let config = |shared_bytes| DagConfig {
            hbm_bytes: MIN_HBM_BYTES,
            shared_bytes,
        };
        for shared_bytes in [MIN_SHARED_BYTES, MAX_STOCK_SHARED_BYTES] {
            config(shared_bytes).validate().unwrap();
            config(shared_bytes).validate_wide().unwrap();
        }
        for shared_bytes in [
            MAX_STOCK_SHARED_BYTES + PAGE,
            128 << 20,
            MAX_STOCK_WIDE_SHARED_BYTES,
        ] {
            let cfg = config(shared_bytes);
            assert!(cfg.validate().is_err());
            assert!(cfg.validate_compact().is_err());
            assert_eq!(cfg.validate_wide().unwrap(), cfg);
            assert_eq!(need(cfg, DagProfile::StockWide).hbm_shared, shared_bytes + 2 * PAGE);
        }
        for shared_bytes in [
            MAX_STOCK_WIDE_SHARED_BYTES - 1,
            MAX_STOCK_WIDE_SHARED_BYTES + PAGE,
            224 << 20,
            256 << 20,
            u64::MAX,
        ] {
            let cfg = config(shared_bytes);
            assert!(cfg.validate_wide().is_err());
            // Both stock paths refuse before SCAL or the device lease.
            for images in [Images::Stock, Images::StockSram] {
                for result in [
                    DagSession::open_inner(cfg, None, images),
                    DagSession::open_inner(cfg, Some(PAGE), images),
                ] {
                    assert!(
                        matches!(result, Err(e) if e.to_string().starts_with("invalid shared HBM capacity"))
                    );
                }
            }
        }
    }

    #[test]
    fn wide_compact_capacity_is_separate_and_bounded() {
        assert_eq!(MAX_COMPACT_WIDE_SHARED_BYTES + 3 * PAGE, 224 << 20);
        let config = |shared_bytes| DagConfig {
            hbm_bytes: MIN_HBM_BYTES,
            shared_bytes,
        };
        for shared_bytes in [MIN_SHARED_BYTES, MAX_COMPACT_SHARED_BYTES] {
            config(shared_bytes).validate_compact().unwrap();
            config(shared_bytes).validate_compact_wide().unwrap();
        }
        for shared_bytes in [
            MAX_COMPACT_SHARED_BYTES + PAGE,
            128 << 20,
            MAX_COMPACT_WIDE_SHARED_BYTES,
        ] {
            let cfg = config(shared_bytes);
            assert!(cfg.validate_compact().is_err());
            assert_eq!(cfg.validate_compact_wide().unwrap(), cfg);
            assert_eq!(
                need(cfg, DagProfile::CompactWide).hbm_shared,
                shared_bytes + 3 * PAGE
            );
        }
        // The private HBM reserve still counts against the aperture.
        let shared_bytes = MAX_COMPACT_WIDE_SHARED_BYTES;
        let hbm_bytes = MAX_HBM_BYTES - COMPACT_RESERVE_BYTES;
        let full = DagConfig {
            hbm_bytes,
            shared_bytes,
        };
        full.validate_compact_wide().unwrap();
        let over = DagConfig {
            hbm_bytes: hbm_bytes + PAGE,
            shared_bytes,
        };
        assert!(over.validate_compact_wide().is_err());
        for shared_bytes in [
            MAX_COMPACT_WIDE_SHARED_BYTES - 1,
            MAX_COMPACT_WIDE_SHARED_BYTES + PAGE,
            224 << 20,
            256 << 20,
            u64::MAX,
        ] {
            let cfg = config(shared_bytes);
            assert!(cfg.validate_compact_wide().is_err());
            // Both paths refuse before SCAL or the device lease.
            for images in [
                Images::DagCompactMme,
                Images::DagCompactReports,
                Images::DagCompactSramB,
            ] {
                for result in [
                    DagSession::open_inner(cfg, None, images),
                    DagSession::open_inner(cfg, Some(PAGE), images),
                ] {
                    assert!(
                        matches!(result, Err(e) if e.to_string().starts_with("invalid shared HBM capacity"))
                    );
                }
            }
        }
    }

    #[test]
    fn stock_shared_command_and_code_edges() {
        for bytes in [
            64_u64 << 20,
            80 << 20,
            96 << 20,
            104 << 20,
            112 << 20,
            120 << 20,
            127 << 20,
            MAX_STOCK_SHARED_BYTES,
            128 << 20,
            192 << 20,
            MAX_STOCK_WIDE_SHARED_BYTES,
        ] {
            for offset in 0..16 {
                let available = Arena::hbm(SHARED_BASE + offset * PAGE, bytes)
                    .unwrap()
                    .backing();
                let mut pool = SharedPool::new(available).unwrap();
                let (code, pages) = pool.peek_code().unwrap();
                assert!(code.address().is_multiple_of(KERNEL_BYTES));
                assert_eq!(code.address(), available.address() + pages as u64 * PAGE);
                pool.commit_code(code, pages).unwrap();
                let (first, data) = pool.find_command_slot(pages - 1, false).unwrap();
                assert_eq!(first, 0);
                assert!(!data.overlaps(code));
                pool.commit_command_slot(first, pages - 1, 1).unwrap();
                let (last, end) = pool.find_command_slot(1, false).unwrap();
                assert_eq!(last, pages - 1);
                assert_eq!(end.address() + PAGE, code.address());
                pool.commit_command_slot(last, 1, 2).unwrap();
                assert!(pool.find_command_slot(1, true).is_none());
                assert!(pool.peek_code().is_err());
                assert!(pool.commit_command_slot(pages, 1, 3).is_err());
                assert!(pool.release_command_slot(last, 1, 1).is_err());
                pool.release_command_slot(last, 1, 2).unwrap();
                assert_eq!(pool.find_command_slot(1, false), Some((last, end)));
                pool.reset_command_slots();
                assert_eq!(pool.free_command_pages(), pages);
                assert!(!pool.is_slot_live(0, pages - 1, 1));
            }
        }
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
                shared_bytes: MAX_STOCK_SHARED_BYTES + PAGE,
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
    fn only_a_failure_taints_a_session_and_nothing_heals_it() {
        const REFUSAL: &str = "DAG session tainted by previous hardware or transfer error";
        let mut other = make_state(4 << 20, 1 << 20);
        let mut state = make_state(4 << 20, 1 << 20);
        assert!(!state.is_tainted());
        let buffers = [0; 2].map(|_| state.alloc_data(Memory::Hbm, 128, CACHE_LINE).unwrap());
        let foreign = other.alloc_data(Memory::Hbm, 128, CACHE_LINE).unwrap();
        let [from, to] = buffers.map(ResidentBuffer::span);
        let copy = packets::dag::EdmaTransfer::linear(from, to, 128, Element::U8).unwrap();
        let nodes = [Node {
            op: Operation::Edma(copy),
            after: vec![],
        }];
        let prepare = |state: &mut ResidentState| prepare_offline(state, &nodes).unwrap();

        // Refused handles and ranges reach no engine.
        assert!(state.check_data_transfer(foreign, 0, 1).is_err());
        assert!(state.check_data_transfer(buffers[0], 128, 1).is_err());
        let stale = prepare(&mut state);
        state.reset_programs().unwrap();
        assert!(state.release_prepared(stale).is_err());
        let program = prepare(&mut state);
        assert!(other.validate_prepared(&program).is_err());
        assert!(!state.is_tainted() && !other.is_tainted());

        // An ordinary end releases all programs before the close.
        state.release_prepared(program).unwrap();
        state.reset_programs().unwrap();
        assert!(!state.is_tainted());

        // A failure stays, also through every call that could start afresh.
        let program = prepare(&mut state);
        state.taint();
        assert!(state.is_tainted());
        for refused in [
            state.check_healthy(),
            state.validate_prepared(&program).map(drop),
            state.check_data_transfer(buffers[0], 0, 1).map(drop),
            state.release_prepared(program).map(drop),
            state.reset_programs(),
            state.alloc_data(Memory::Hbm, 128, CACHE_LINE).map(drop),
        ] {
            assert_eq!(refused.unwrap_err().to_string(), REFUSAL);
            assert!(state.is_tainted());
        }
        state.clear_carried_idle();
        assert!(state.take_carried_idle(true).is_none());
        assert!(state.is_tainted());
    }

    #[test]
    fn refused_reads_leave_the_session_usable() {
        let mut state = make_state(4 << 20, 1 << 20);
        let a = state.alloc_data(Memory::Hbm, 8192, CACHE_LINE).unwrap();
        let other = make_state(4 << 20, 1 << 20);
        for (offset, bytes) in [(0, 0), (8192, 0), (8192, 1), (8191, 2), (u64::MAX, 2)] {
            assert!(state.check_data_transfer(a, offset, bytes).is_err());
        }
        assert!(other.check_data_transfer(a, 0, 1).is_err());
        let whole = state.check_data_transfer(a, 0, 8192).unwrap();
        let odd = state.check_data_transfer(a, 8191, 1).unwrap();
        assert!(whole.contains(odd));
        state.taint();
        assert!(state.check_data_transfer(a, 0, 1).is_err());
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
    fn sparse_checks_read_every_signaled_word_and_all_words_on_schedule() {
        let every = |n| NonZeroU32::new(n);
        for used in 0..16u8 {
            let expected = std::array::from_fn(|i| u32::from(used >> i & 1) * (7 + i as u32));
            // No interval and an interval of one read all eight words.
            for unaudited in [0, 1, u32::MAX] {
                assert_eq!(words_to_check(expected, None, unaudited), ALL_SOBS);
                assert_eq!(words_to_check(expected, every(1), unaudited), ALL_SOBS);
            }
            // In between, exactly the words this run signals.
            for unaudited in 0..3 {
                assert_eq!(words_to_check(expected, every(4), unaudited), used);
            }
            for unaudited in [3, 4, u32::MAX] {
                assert_eq!(words_to_check(expected, every(4), unaudited), ALL_SOBS);
            }
            // The run count saturates without skipping a full read.
            assert_eq!(
                words_to_check(expected, every(u32::MAX), u32::MAX),
                ALL_SOBS
            );

            // A wrong value on a signaled word always fails. An unexpected
            // signal on any other word waits for the next full read.
            let mut actual = [0; 8];
            actual[..4].copy_from_slice(&expected);
            for word in 0..8 {
                let mut bad = actual;
                bad[word] ^= 1;
                let read = |mask: u8| std::array::from_fn(|i| bad[i] * u32::from(mask >> i & 1));
                let signaled = word < 4 && used >> word & 1 != 0;
                assert_eq!(check_sobs(read(used), expected).is_err(), signaled);
                assert!(check_sobs(read(ALL_SOBS), expected).is_err());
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
        let (start, size, auto) = automatic(&state).unwrap();
        assert_eq!((start, size, auto.fused_chains()), (0, 2, 1));
        let (first, pages, graph) = plan(&state).unwrap();
        assert_eq!(auto.image(), graph.image());
        assert_eq!((first, pages, graph.uses_compact_mme()), (0, 2, false));
        let p = state.commit_prepared(first, pages, graph).unwrap();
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
        other.owner_id = OwnerId::reserve().unwrap().0;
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
        assert_eq!(cursor_start(0, 0, true), None);
        assert_eq!(cursor_start(1, 0, false), None);
        for width in [1, 2, 16, 17, 18, 64, 129, 681, 720, 4096] {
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
    fn compact_setup_policy_preserves_single_dispatch_wrap_and_alternating_widths() {
        let default = CompactSetupPolicy::NONE;
        assert!(!default.allow_nonzero_initial_cursor);
        assert!(!default.parallel_setup_readback);
        assert!(!default.fast_profile_select);
        assert!(!default.share_identical_tables);
        assert!(!default.carry_verified_idle_state);
        assert!(!default.end_trains_early);
        assert_eq!(default.early_end(), EarlyEnd::Never);
        assert_eq!(
            CompactSetupPolicy::default().early_end(),
            EarlyEnd::WhereFaster
        );
        // The recommended policy turns on the options with no recorded cost
        // and leaves the three with a trade-off off.
        assert_eq!(
            CompactSetupPolicy::default(),
            CompactSetupPolicy {
                fast_profile_select: true,
                share_identical_tables: true,
                carry_verified_idle_state: true,
                end_trains_early: true,
                ..CompactSetupPolicy::NONE
            }
        );
        let opt_in = CompactSetupPolicy {
            allow_nonzero_initial_cursor: true,
            ..CompactSetupPolicy::NONE
        };
        let parallel_only = CompactSetupPolicy {
            parallel_setup_readback: true,
            ..CompactSetupPolicy::NONE
        };

        // Single-dispatch plans always force origin 0 regardless of policy or cursor.
        for policy in [default, opt_in, parallel_only] {
            for prior in [false, true] {
                for seq in [0, 1, 17, 720, u32::MAX] {
                    assert_eq!(compact_cursor_origin(seq, 64, true, prior, policy), Some(0));
                }
            }
        }

        // Default and parallel-only policies still require a reset at misaligned entry,
        // while continuing programs inside a sequence may still align.
        for policy in [default, parallel_only] {
            assert_eq!(compact_cursor_origin(1, 720, false, false, policy), None);
            assert_eq!(
                compact_cursor_origin(720, 720, false, false, policy),
                Some(0)
            );
            assert_eq!(compact_cursor_origin(1, 720, false, true, policy), Some(1));
        }

        // Opt-in nonzero initial cursor aligns entry without reset, except before u32 wrap.
        assert_eq!(compact_cursor_origin(1, 720, false, false, opt_in), Some(1));
        assert_eq!(
            compact_cursor_origin(1402, 720, false, false, opt_in),
            Some(682)
        );
        assert_eq!(
            compact_cursor_origin(1402, 681, false, false, opt_in),
            Some(40)
        );
        assert_eq!(
            compact_cursor_origin(u32::MAX - 719, 720, false, false, opt_in),
            None
        );
        assert_eq!(
            compact_cursor_origin(u32::MAX - 720, 720, false, false, opt_in),
            Some((u32::MAX - 720) % 720)
        );
        // Zero-width defense-in-depth fails closed even under opt-in policy.
        assert_eq!(compact_cursor_origin(0, 0, false, false, opt_in), None);
        assert_eq!(compact_cursor_origin(5, 0, false, true, opt_in), None);

        // Simulate firmware poll_indirect_cfg + claim_index across alternating
        // unequal-width multi-window tables (720 and 681) + 1-WD stock tail and
        // same-program repeated runs without reset.
        let mut wd_seq = 1u32; // misaligned after an initial stock tail
        for step in 0..32u32 {
            let widths = if step % 2 == 0 {
                [720, 681]
            } else {
                [681, 720]
            };
            for (i, wds) in widths.into_iter().enumerate() {
                let start = compact_cursor_origin(wd_seq, wds, false, i > 0, opt_in).unwrap();
                let mut ind_cursor = if wd_seq > start {
                    (wd_seq - start) % wds
                } else {
                    0
                };
                assert_eq!(ind_cursor, 0);
                for slot in 0..wds {
                    let cur = wd_seq;
                    assert!(cur >= start);
                    let idx = if cur == start { 0 } else { ind_cursor };
                    assert_eq!(idx, slot);
                    ind_cursor = if idx + 1 == wds { 0 } else { idx + 1 };
                    wd_seq = wd_seq.checked_add(1).unwrap();
                }
                assert_eq!(ind_cursor, 0);
            }
            // Stock tail advances wd_seq by 1 in passthrough mode.
            wd_seq = wd_seq.checked_add(1).unwrap();
        }
        // Same-program repeated control: second run keeps identical wd_seq_start
        // so same_active_config skips apply while firmware ind_cursor stays at 0.
        let start0 = compact_cursor_origin(wd_seq, 720, false, false, opt_in).unwrap();
        assert_ne!(start0, 0);
        wd_seq = wd_seq.checked_add(720).unwrap();
        let start1 = compact_cursor_origin(wd_seq, 720, false, false, opt_in).unwrap();
        assert_eq!(start1, start0);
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
        assert!(cfg.validate_compact_wide().is_err());
        let bytes = H6_BYTES + COMPACT_RESERVE_BYTES;
        let shared_bytes = cfg.shared_bytes + Storage::Compact.setup_bytes();
        let shared = Arena::hbm(SHARED_BASE, shared_bytes).unwrap().backing();
        let segments = [2u64, 28, 54].map(|gb| {
            Arena::hbm(HBM_BASE + (gb << 30), 24 << 30)
                .unwrap()
                .backing()
        });
        assert_eq!(
            plan_hbm_segments(72 << 30, 24 << 30).unwrap(),
            [24 << 30; 3]
        );
        assert_eq!(Images::Stock.storage().alignment(true), PAGE);
        for images in [
            Images::DagCompactMme,
            Images::DagCompactReports,
            Images::DagCompactSramB,
        ] {
            assert_eq!(images.storage().alignment(false), PAGE);
            let align = images.storage().alignment(true);
            assert!(align.is_power_of_two() && align >= bytes);
            // Highest admissible base before a 256 MiB boundary.
            let end = HBM_BASE + (80 << 30);
            let private = Arena::hbm(end - align, bytes).unwrap().backing();
            let make = |ss: &[Span]| {
                ResidentState::from_pools(private, ss, SRAM_BYTES, shared, &sync_pool(), true)
            };
            let mut state = make(&segments).unwrap();
            assert_eq!(state.hbm.capacity(), 72 << 30);
            let route = state.alloc_compact_routes(COMPACT_ROUTE_BYTES).unwrap();
            let c = state.compact.as_ref().unwrap();
            let reserved = [state.h6_reserved, c.table_pool, route.span()];
            assert!(Span::disjoint(&reserved));
            for region in reserved {
                assert!(private.contains(region));
                assert_eq!(region.address() >> 28, (end - 1) >> 28);
                assert!(segments.iter().all(|s| !s.overlaps(region)));
                assert!(make(&[segments[0], region]).is_err());
            }
            assert!(Span::disjoint(&[
                state.h6_readback,
                report_area(shared).unwrap(),
                c.reset_nop_page,
                state.shared.backing
            ]));
            assert!(
                state
                    .check_data_transfer(route, COMPACT_ROUTE_BYTES - 4, 4)
                    .is_ok()
            );
            assert!(
                state
                    .check_data_transfer(route, COMPACT_ROUTE_BYTES - 4, 8)
                    .is_err()
            );
            for segment in segments {
                let buf = state
                    .alloc_data(Memory::Hbm, segment.bytes(), PAGE)
                    .unwrap();
                assert_eq!(buf.span(), segment);
            }
            assert_eq!(state.hbm.remaining(), 0);
        }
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
        let (_, _, grouped) = state
            .plan_dag(&nodes, &sync_pool(), Signaling::Grouped)
            .unwrap();
        let (_, _, control) = state
            .plan_dag(&nodes, &sync_pool(), Signaling::PerNode)
            .unwrap();
        assert_eq!(grouped.image(), control.image());
        assert_eq!(grouped.counters(), [2, 0]);
        assert_eq!(grouped.increments(), control.increments());
        // Leave only the last 128 cache lines, next to the routes.
        const LOW: usize = COMPACT_TABLE_LINES - 128;
        state.compact.as_mut().unwrap().table_owner[..LOW].fill(u64::MAX);
        let mut programs = Vec::new();
        for i in 0..128 {
            let p = prepare_offline(&mut state, &nodes).unwrap();
            let table = p.graph.compact_plan().unwrap().table_span;
            let line = LOW + i;
            assert_eq!(state.validate_prepared(&p).unwrap(), Some(line..line + 1));
            assert_eq!(
                table.address() + (128 - i as u64) * CACHE_LINE,
                routes.address()
            );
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
        let last_table = last.graph.compact_plan().unwrap().table_span;
        let compact = state.compact.as_ref().unwrap();
        assert!(compact.table_slot(last_table, 0).is_err());
        assert!(compact.table_slot(last_table, old_id + 1).is_err());
        state.release_prepared(last).unwrap();
        let replacement = prepare_offline(&mut state, &nodes).unwrap();
        assert_eq!(
            state.validate_prepared(&replacement).unwrap(),
            Some(COMPACT_TABLE_LINES - 1..COMPACT_TABLE_LINES)
        );
        assert_ne!(replacement.slot_id, old_id);
        let compact = state.compact.as_ref().unwrap();
        assert!(compact.table_slot(last_table, old_id).is_err());
        let sequence = [&programs[0], &replacement];
        state.validate_sequence(&sequence).unwrap();
        state.compact.as_mut().unwrap().table_owner[COMPACT_TABLE_LINES - 1] = 0;
        assert!(state.validate_sequence(&sequence).is_err());
        state.compact.as_mut().unwrap().table_owner[COMPACT_TABLE_LINES - 1] = replacement.slot_id;
        for p in &programs {
            state.validate_prepared(p).unwrap();
        }
        state.reset_programs().unwrap();
        assert!(state.validate_prepared(&replacement).is_err());
        assert_eq!(
            state.compact.as_ref().unwrap().free_table_runs(),
            capacity::POOL_RUNS
        );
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
        assert_eq!(c.free_table_runs(), capacity::POOL_RUNS);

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
            state.compact.as_ref().unwrap().free_table_runs(),
            capacity::POOL_RUNS - 4
        );
        state.validate_prepared(&prog_up).unwrap();
        state.validate_prepared(&prog_down).unwrap();

        // Release prog_up frees both command pages AND its Compact run-table slot!
        let old_id = prog_up.slot_id;
        let old_tbl = prog_up.graph.compact_plan().unwrap().table_span;
        state.release_prepared(prog_up).unwrap();
        assert_eq!(
            state.compact.as_ref().unwrap().free_table_runs(),
            capacity::POOL_RUNS - 2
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
            state.compact.as_ref().unwrap().free_table_runs(),
            capacity::POOL_RUNS
        );
        assert!(state.validate_prepared(&prog_down).is_err());
    }

    #[test]
    fn stock_sram_reservation_isolates_top_2kib_and_preserves_low_vas() {
        use crate::arena::SCAL_BARRIER_BYTES;
        use g2cf_proto::mem_map::SRAM_BASE_ADDR;
        let usable = SRAM_BYTES - SCAL_BARRIER_BYTES;
        let reserved_top = Arena::sram(SRAM_BYTES)
            .unwrap()
            .backing()
            .subspan(usable, SCAL_BARRIER_BYTES)
            .unwrap();

        let mut full = make_state_sram(4 << 20, MIN_SHARED_BYTES, SRAM_BYTES);
        let mut stock = make_state_sram(4 << 20, MIN_SHARED_BYTES, usable);
        assert_eq!(full.sram_backing.bytes(), SRAM_BYTES);
        assert_eq!(stock.sram_backing.bytes(), usable);
        assert!(!stock.sram_backing.overlaps(reserved_top));

        // Caller allocations within `usable` receive identical SRAM device VAs.
        let a_full = full.alloc_data(Memory::Sram, 819_200, CACHE_LINE).unwrap();
        let a_stock = stock.alloc_data(Memory::Sram, 819_200, CACHE_LINE).unwrap();
        assert_eq!(a_full.address(), SRAM_BASE_ADDR);
        assert_eq!(a_stock.address(), a_full.address());
        assert_eq!(a_stock.bytes(), a_full.bytes());
        assert!(!a_stock.span().overlaps(reserved_top));

        // Exhausting the exact usable stock span succeeds; crossing into the
        // reserved top 2 KiB fails closed.
        let rem = stock.sram.remaining();
        let tail = stock.alloc_data(Memory::Sram, rem, CACHE_LINE).unwrap();
        assert_eq!(tail.address() + tail.bytes(), SRAM_BASE_ADDR + usable);
        assert!(!tail.span().overlaps(reserved_top));
        assert_eq!(stock.sram.remaining(), 0);
        assert!(
            stock
                .alloc_data(Memory::Sram, CACHE_LINE, CACHE_LINE)
                .is_err()
        );
        assert!(stock.check_data_transfer(tail, 0, rem).is_ok());
        assert!(stock.check_data_transfer(tail, 0, rem + 1).is_err());

        // Arbitrary unverified SRAM sizes are rejected by Arena::sram.
        let cfg = DagConfig {
            hbm_bytes: 4 << 20,
            shared_bytes: MIN_SHARED_BYTES,
        };
        let global = Arena::hbm(HBM_BASE, need(cfg, DagProfile::StockWide).global_hbm)
            .unwrap()
            .backing();
        let shared = Arena::hbm(SHARED_BASE, need(cfg, DagProfile::StockWide).hbm_shared)
            .unwrap()
            .backing();
        for bad in [usable - 2048, usable + 128, SRAM_BYTES + 2048] {
            assert!(ResidentState::new(global, bad, shared, &sync_pool(), false).is_err());
        }
    }

    #[test]
    fn reused_contexts_gated_to_clean_room_compact_mme_profile() {
        use g2cf_mme_desc::{Bf16Matrix, Gemm};

        let pool = sync_pool();
        let make_nodes = |state: &mut ResidentState| -> Vec<Node> {
            let a = state.alloc_data(Memory::Hbm, 8192, CACHE_LINE).unwrap();
            let b = state.alloc_data(Memory::Hbm, 8192, CACHE_LINE).unwrap();
            let mut nodes = Vec::new();
            for _ in 0..8 {
                let c = state.alloc_data(Memory::Hbm, 8192, CACHE_LINE).unwrap();
                nodes.push(Node {
                    op: Operation::Gemm(
                        Gemm::bf16(
                            64,
                            64,
                            64,
                            Bf16Matrix::new(a.address(), 8192, 64),
                            Bf16Matrix::new(b.address(), 8192, 64),
                            Bf16Matrix::new(c.address(), 8192, 64),
                        )
                        .unwrap(),
                    ),
                    after: vec![],
                });
            }
            nodes
        };

        // 1. Stock session fails closed on Fusion::ReusedContexts, while MixedPipeline succeeds.
        let mut stock = make_state(16 << 20, 1 << 20);
        assert!(!stock.has_compact_mme());
        let stock_nodes = make_nodes(&mut stock);
        assert!(
            stock
                .plan_dag(
                    &stock_nodes,
                    &pool,
                    Signaling::Fused {
                        table: None,
                        depth: 128,
                        policy: Fusion::ReusedContexts,
                    },
                )
                .is_err()
        );
        let (_, _, stock_mixed) = stock
            .plan_dag(
                &stock_nodes,
                &pool,
                Signaling::Fused {
                    table: None,
                    depth: 128,
                    policy: Fusion::MixedPipeline,
                },
            )
            .unwrap();
        assert_eq!(stock_mixed.mme_context_dma_stats().unwrap().sched_dmas, 8);

        // 2. Clean-room Compact MME session admits Fusion::ReusedContexts, preserves
        //    schedule/static bytes, and reduces MME context DMAs from 8 to 1.
        let mut compact = make_compact_state(HBM_BASE, 64 << 20, 2 << 20);
        assert!(compact.has_compact_mme());
        let compact_nodes = make_nodes(&mut compact);
        let (_, _, cmp_mixed) = compact
            .plan_dag(
                &compact_nodes,
                &pool,
                Signaling::Fused {
                    table: None,
                    depth: 128,
                    policy: Fusion::MixedPipeline,
                },
            )
            .unwrap();
        let (_, _, cmp_reused) = compact
            .plan_dag(
                &compact_nodes,
                &pool,
                Signaling::Fused {
                    table: None,
                    depth: 128,
                    policy: Fusion::ReusedContexts,
                },
            )
            .unwrap();
        assert_eq!(cmp_reused.increments(), cmp_mixed.increments());
        assert_eq!(cmp_reused.counters(), cmp_mixed.counters());
        assert_eq!(
            cmp_reused.mme_static_program_bytes().unwrap(),
            cmp_mixed.mme_static_program_bytes().unwrap()
        );
        let m_stats = cmp_mixed.mme_context_dma_stats().unwrap();
        let r_stats = cmp_reused.mme_context_dma_stats().unwrap();
        assert_eq!(m_stats.wds, 8);
        assert_eq!(m_stats.sched_dmas, 8);
        assert_eq!(r_stats.wds, 8);
        assert_eq!(r_stats.sched_dmas, 1);
        assert_eq!(r_stats.reused_wds, 7);
        assert_eq!(r_stats.dma_bytes, 36);
    }

    #[test]
    fn carried_idle_state_invalidates_on_every_mutation_and_taint() {
        let mut state = make_compact_state(HBM_BASE, 16 << 20, 4 << 20);
        assert!(state.carried_idle.is_none());

        let snapshot = Drained {
            mme: Some([
                G2cfMmeCtrlV1 {
                    arc_num: 31,
                    engine_index: 0,
                    wd_seq: 64,
                    patched_count: 10,
                    ..Default::default()
                },
                G2cfMmeCtrlV1 {
                    arc_num: 32,
                    engine_index: 1,
                    wd_seq: 64,
                    patched_count: 10,
                    ..Default::default()
                },
            ]),
        };

        // Default off: store_carried_idle(false, _) retains nothing.
        state.store_carried_idle(false, snapshot);
        assert!(state.carried_idle.is_none());
        assert_eq!(state.take_carried_idle(false), None);
        assert_eq!(state.take_carried_idle(true), None);

        // Opt-in on: store + one-shot take (subsequent take is None).
        state.store_carried_idle(true, snapshot);
        assert_eq!(state.take_carried_idle(true), Some(snapshot));
        assert_eq!(state.take_carried_idle(true), None);

        // Disabling policy drops any previously stored snapshot.
        state.store_carried_idle(true, snapshot);
        assert_eq!(state.take_carried_idle(false), None);
        assert!(state.carried_idle.is_none());

        // Data transfers (upload/download validation) preserve carried idle state.
        let buf = state.alloc_data(Memory::Hbm, 4096, PAGE).unwrap();
        state.store_carried_idle(true, snapshot);
        state.check_data_transfer(buf, 0, 4096).unwrap();
        assert_eq!(state.carried_idle, Some(snapshot));

        // Explicit clear (called on policy, report, parallel, passthrough, profile,
        // verify, ordered_control, queue-trace mutations).
        state.clear_carried_idle();
        assert!(state.carried_idle.is_none());

        // set_verified_h6 clears carried_idle.
        state.store_carried_idle(true, snapshot);
        let proof = fake_verified_h6(state.h6_reserved);
        state.set_verified_h6(proof).unwrap();
        assert!(state.carried_idle.is_none());

        // commit_staged_kernel clears carried_idle.
        state.store_carried_idle(true, snapshot);
        let kernel = table_free_kernel();
        let _staged = stage_offline(&mut state, &kernel);
        assert!(state.carried_idle.is_none());

        // commit_prepared_with_table clears carried_idle.
        let a = state.alloc_data(Memory::Hbm, 64 * 128, PAGE).unwrap();
        let b = state.alloc_data(Memory::Hbm, 64 * 128, PAGE).unwrap();
        let c = state.alloc_data(Memory::Hbm, 64 * 128, PAGE).unwrap();
        let nodes = vec![Node {
            op: Operation::Gemm(
                Gemm::contiguous(
                    64,
                    64,
                    64,
                    Input::Bf16,
                    a.address(),
                    b.address(),
                    c.address(),
                )
                .unwrap(),
            ),
            after: vec![],
        }];
        state.store_carried_idle(true, snapshot);
        let prog = prepare_offline(&mut state, &nodes).unwrap();
        assert!(state.carried_idle.is_none());

        // release_prepared clears carried_idle.
        state.store_carried_idle(true, snapshot);
        state.release_prepared(prog).unwrap();
        assert!(state.carried_idle.is_none());

        // reset_programs clears carried_idle.
        state.store_carried_idle(true, snapshot);
        state.reset_programs().unwrap();
        assert!(state.carried_idle.is_none());

        // taint clears carried_idle and blocks further stores/takes.
        state.store_carried_idle(true, snapshot);
        state.taint();
        assert!(state.carried_idle.is_none());
        state.store_carried_idle(true, snapshot);
        assert!(state.carried_idle.is_none());
        assert_eq!(state.take_carried_idle(true), None);
    }

    #[test]
    fn carried_idle_preserves_nonzero_cursor_gating_and_wrap_guards() {
        let carry_only = CompactSetupPolicy {
            carry_verified_idle_state: true,
            ..CompactSetupPolicy::NONE
        };
        let carry_and_nonzero = CompactSetupPolicy {
            carry_verified_idle_state: true,
            allow_nonzero_initial_cursor: true,
            ..CompactSetupPolicy::NONE
        };

        // Entry call (in_sequence = false) with carry_only still requires aligned cursor.
        assert_eq!(
            compact_cursor_origin(0, 720, false, false, carry_only),
            Some(0)
        );
        assert_eq!(
            compact_cursor_origin(720, 720, false, false, carry_only),
            Some(0)
        );
        assert_eq!(
            compact_cursor_origin(13, 720, false, false, carry_only),
            None
        );

        // Continuing inside a sequence (in_sequence = true) or opting into
        // allow_nonzero_initial_cursor allows nonzero origin.
        assert_eq!(
            compact_cursor_origin(13, 720, false, true, carry_only),
            Some(13)
        );
        assert_eq!(
            compact_cursor_origin(13, 720, false, false, carry_and_nonzero),
            Some(13)
        );

        // Wrap guard always triggers reset regardless of carry or in_sequence.
        for policy in [carry_only, carry_and_nonzero] {
            for in_sequence in [false, true] {
                assert_eq!(
                    compact_cursor_origin(u32::MAX - 719, 720, false, in_sequence, policy),
                    None
                );
                assert_eq!(
                    compact_cursor_origin(u32::MAX - 720, 720, false, in_sequence, policy),
                    if in_sequence || policy.allow_nonzero_initial_cursor {
                        Some((u32::MAX - 720) % 720)
                    } else {
                        None
                    }
                );
            }
        }
    }
}
