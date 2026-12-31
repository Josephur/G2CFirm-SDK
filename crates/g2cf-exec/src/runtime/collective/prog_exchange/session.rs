// SPDX-License-Identifier: MIT OR Apache-2.0
//! One owner for all participating cards. The owner verifies each card's plan
//! and prepares one compute graph per card. No host action releases a step.
//!
//! # Long programs
//!
//! One NIC registration spans the entire graph, including stock and Compact
//! lists. At the standard CG depth a graph under 128 completions fits one
//! submission. Larger graphs use batches of up to 42 complete barriers.
//! [ExchangeSession::submit] fills each queue in turn while previous work
//! runs. It keeps one credit and 256 bytes of the 64 KiB command ring free.
//! Keep the submitting thread available. A delayed refill may stall the
//! card. [ExchangeSession::queue_stats] reports observed empty refills.
//! Inspect [Dag::exchange_window_increments] before opening a session.
//! Cuts neither reset thresholds nor shorten any buffer lifetime. Final
//! drain checks the whole graph. A fault or timeout cancels unpublished
//! work and ends the group. No outputs can be used after an abort.
//!
//! # Publishing a shard and consuming the gather
//!
//! Build an [ExchangePlan] with each card's send span and each peer's receive
//! span. Add `Operation::ExternalSignal(plan.signal_op(card, k)?)` after the
//! producer, then `Operation::ExternalWait(plan.wait_op(card, k)?)` after the
//! signal. Make every eDMA, MME and TPC reader depend on that wait. The MME0 command
//! processor waits for the whole gather and wakes MME1. A dependent TPC list
//! consumes all 24 relay fences. Place independent work between the signal and
//! wait, since the wait holds both MME queues and any later TPC relay. There
//! is no NIC reduction. Sum in a fixed card order in a following compute node.
//!
//! Register all cards together with [ExchangeSession::register]. Each of 24
//! slots holds up to 512 exchanges, including an extra closing exchange on
//! odd counts. Use the session's HBM or SRAM (excluding the top 2 KiB), up to
//! 64 MiB per shard, with addresses and lengths divisible by 16. TPC views need
//! 128-byte alignment. Keep sends immutable through the next wait (through drain for the
//! last send). Finish receive readers before the signal preceding reuse.
//! Explicitly enable the inter-step barrier for reuse across program tails.
//! A two-in-flight pair uses distinct destinations, immutable sends and
//! a barrier after both. Call [ExchangeSession::arm] early for independent
//! work before [ExchangeSession::submit], or use [ExchangeSession::run].
//!
//! Compute owns SM2 SOBs 512..519 and monitors 640..663. Rows 640/641 are
//! rearmed in order. Five eDMA ranks use 642..646 to wait independently.
//! Each copy or compute eDMA wait adds five to SOB 514, including idle
//! ranks (maximum 32765). Only the eDMA waiter uses SOB 515 for fan-out.
//! The compiler checks the whole program, including any extra local copies.
//! Network monitors 768..791 track their port. Each trigger
//! 792..800 peaks at one and is cleared by the following wait, or at drain.
//! The wait subtracts up to nine arrivals from 801/802 on two to four
//! cards by default. Five through eight cards need explicit
//! [ExchangeScale::QualifyFiveToEight] at open and use up to 21 arrivals.
//! These group sizes remain unqualified on hardware. [ExchangeGraph::replay]
//! and [ExchangeMemory::offline_for_cards] need no opt-in for offline use.
//! Port ACKs 768..791
//! peak at 32. Compute SOBs peak at 32766 (MME) and 32760 (TPC). Exact completion,
//! marker, ACK and counter checks precede host clearing and slot reuse.
//!
//! Use [ExchangeSession::prepare_exchange] for plain lists or
//! [ExchangeSession::prepare_tiled_exchange] for tiled mixed lists.
//! Both accept GEMM, FP32 stores, dense FP32 batches and paired reductions.
//! With the pinned `mme-sram-net.json` configuration they also accept
//! [CompactMme](crate::packets::dag::Operation::CompactMme). Allocate words
//! with [ExchangeSession::alloc_compact_routes]. Count one per physical MME
//! descriptor pair, including a zero for each stock WD. Signals and waits
//! consume none. Split a train into two nodes at an exchange, with the next
//! route slice immediately following the first. Use
//! [ExchangeSession::prepare_exchange_reusing] for explicit scratch spans.
//!
//! An independent TPC node immediately before an external wait can share
//! its dispatch when both have just the same signal as predecessor. Place
//! unrelated MME work after the wait to keep it off the arrival queue.
//! An MME product before the wait delays the timestamp on that queue.
//!
//! # Five to eight cards (unqualified)
//!
//! Use [ExchangeSession::open_for_scale] with [ExchangeScale::QualifyFiveToEight],
//! or [DagSession::open_exchange_for_scale] on every card before joining.
//! This reserves 16 MiB for 24 table slots and 24 MiB for command pages.
//! Leave room for old and new pages when replacing a program. A 32-bit NIC
//! lease includes the 1 MiB prefix, one source and all destination buffers.
//! Regular open calls preserve the two- to four-card layout.
//!
//! # Joining normal stock sessions
//!
//! Open the explicit modules under the normal exclusive lease. Keep local
//! programs and allocators, join once and switch programs only after drain.
//! Only wire data needs the additional NIC allocation. The example uses
//! 8 GiB per card for ordinary data and 1 MiB per card for exchanges.
//!
//! ```no_run
//! use g2cf_exec::{
//!     arena::Span, kernel::Kernel,
//!     packets::dag::{ExchangePlan, ExchangeStepSpec, Node, Operation},
//!     runtime::{collective::ExchangeSession, dag::{DagConfig, DagSession}},
//!     tpc::{Cache, IndexSpace, Tensor, native::{Plan, Pointwise}},
//! };
//! type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
//! # fn main() -> Result<()> {
//! let copy = Plan { kernel: Pointwise::Bf16Copy, unroll: 1 };
//! let text = copy.emit()?;
//! let kernel = copy.authenticate(Kernel::binary(&text)?)?;
//! let cfg = DagConfig { hbm_bytes: 8 << 30, ..Default::default() };
//! let mut cards = vec![];
//! let mut work = vec![];
//! for id in [0, 1] {
//!     let mut card = DagSession::open_exchange(id, cfg, 1 << 20)?;
//!     let input = card.alloc_hbm(256)?;
//!     let output = card.alloc_hbm(256)?;
//!     card.upload(input, &[id + 1; 256])?;
//!     work.push((card.stage_kernel(&kernel)?, input.span(), output.span()));
//!     cards.push(card);
//! }
//! let mut group = ExchangeSession::join(cards, 30)?;
//! let m = group.memory();
//! let tx = [m[0].hbm.subspan(0,256)?, m[1].hbm.subspan(0,256)?];
//! let rx = [m[0].hbm.subspan(256,256)?, m[1].hbm.subspan(256,256)?];
//! let step = ExchangeStepSpec::all_gather(tx.to_vec(),
//!     vec![vec![None,Some(rx[0])], vec![Some(rx[1]),None]]);
//! let plan = ExchangePlan::build(&[0,1], &[step],
//!     &[m[0].dummy_tx,m[1].dummy_tx], &[m[0].dummy_rx,m[1].dummy_rx], 0)?
//!     .with_inter_step_barrier(true);
//! group.prepare_exchange(0, &[&plan, &plan], |c, bind| {
//!     let (code, input, output) = work[c];
//!     let tile = |a: Span, b: Span| -> Result<Operation> {
//!         Ok(Operation::Tpc(bind.tpc_launch(code, &kernel,
//!             &[Tensor::dense(a,&[128,1])?, Tensor::dense(b,&[128,1])?], &[],
//!             IndexSpace { base:[0;5], grid:[1;5], box_size:[1;5], first_tpc:0 },
//!             Cache::Prefetch)?))
//!     };
//!     let mut nodes = vec![
//!         Node { op:tile(input,tx[c])?, after:vec![] },
//!         Node { op:Operation::ExternalSignal(plan.signal_op(c,0)?), after:vec![0] },
//!         Node { op:Operation::ExternalWait(plan.wait_op(c,0)?), after:vec![1] },
//!         Node { op:tile(rx[c],output)?, after:vec![2] },
//!     ];
//!     plan.append_closing_nodes(c, &mut nodes, vec![3])?;
//!     Ok(nodes)
//! })?;
//! group.arm(0)?;
//! group.submit()?;
//! assert_eq!(group.download(0, work[0].2)?, [2;256]);
//! assert_eq!(group.download(1, work[1].2)?, [1;256]);
//! group.close()?;
//! # Ok(())
//! # }
//! ```
//!
//! [ExchangeSession::run_local] accepts an ordinary program prepared before
//! joining. [ExchangeSession::prepare_local] binds new ordinary work while
//! idle. Any device failure makes the group terminal. If one card's drain
//! is uncertain, all cards retain their counters.

use super::*;
use crate::{
    arena::{Arena, Span, SRAM_BYTES, SCAL_BARRIER_BYTES},
    packets::{Ccb, SyncPool, dag::{
        CompactOwner, Dag, ExchangeError, ExchangePlan, Fusion, GraphNodes, KernelBinding,
        MAX_RESIDENT_PROGRAMS, Node, OwnerPlan, PlanPort, Signaling,
        ProgramBoundarySpans, validate_cross_step_receive_reuse, verify_matching_schedule_digests,
    }},
    runtime::dag::{CompactSetupPolicy, DagBinder, DagConfig, DagSession, PreparedDag, ResidentBuffer, RunReport, StagedKernel},
    tpc::Authenticated,
};
use g2cf_proto::network::sm2::SM2_BASE_64;
use crate::runtime::submit::ExchangeQueue;

// Tier B prog.h REGISTER requires packed zero on 03bfe56d. The NIC
// increments 801/802 independently of which compute queue consumes them.
const NIC_REGISTER_WAITER: u32 = g2cf_proto::network::prog::WAITER_MME0;

pub(in crate::runtime) const PREFIX: u64 = 1 << 20;
pub(in crate::runtime) const COMMAND_BASE: u64 = ExchangeScale::Standard.table_bytes();
#[cfg(test)]
const COMMAND_STRIDE: u64 = 1 << 20;
pub(in crate::runtime) const COMMAND_POOL: u64 = 24 << 20;
#[cfg(test)]
pub(in crate::runtime) const SHARED: u64 = COMMAND_BASE + COMMAND_POOL;
// The live layout reserves three peers even for a two-card group.
// Keep that stride and those schedule digests for every qualified size.
const PORTS: usize = 9;
const MAX_PORTS_PER_CARD: usize = 3 * (HLS2_MODULES - 1);

fn table_offset(cards: usize, slot: usize, port: usize) -> Result<u64> {
    if !(2..=HLS2_MODULES).contains(&cards) || slot >= MAX_RESIDENT_PROGRAMS
        || port >= 3 * (cards - 1) {
        return Err(ExchangeError::BadModules.into());
    }
    let stride = PORTS.max(3 * (cards - 1));
    Ok((slot * stride + port) as u64 * SHARED_TABLE_STRIDE)
}
const _: () = assert!(SHARED_TABLE_STRIDE * MAX_PORTS_PER_CARD as u64 * MAX_RESIDENT_PROGRAMS as u64
    <= ExchangeScale::QualifyFiveToEight.table_bytes());
const _: () = assert!(SHARED_TABLE_STRIDE * PORTS as u64 * MAX_RESIDENT_PROGRAMS as u64 <= COMMAND_BASE);

/// Card-local application arenas and two private empty-shard reservations.
/// The prefix for the wiring proof and the command arena are excluded.
#[derive(Clone, Copy, Debug)]
pub struct ExchangeMemory {
    /// Application HBM in the NIC lease. Live kernels use staged code windows.
    pub hbm: Span,
    /// Usable SRAM, excluding the upper barrier reservation.
    pub sram: Span,
    /// Pass this to [ExchangePlan::build]. No application accesses.
    pub dummy_tx: Span,
    /// Pass this to [ExchangePlan::build]. No application accesses.
    pub dummy_rx: Span,
}

impl ExchangeMemory {
    /// Mirror the live partition on a synthetic HBM span without device access.
    pub fn offline(allocation: Span) -> Result<Self> {
        Self::offline_for_cards(allocation, 4)
    }

    /// Prepare synthetic memory for a two- to eight-card packet replay.
    /// Above four cards reserve two 64-byte sink lines for each of the
    /// three links from each peer. Live qualification needs the same
    /// number of peers on all cards and the explicit larger reservation.
    pub fn offline_for_cards(allocation: Span, cards: usize) -> Result<Self> {
        if !(2..=HLS2_MODULES).contains(&cards) {
            return Err(ExchangeError::BadCardCount { cards }.into());
        }
        let addr = allocation.address();
        if allocation.bytes() <= PREFIX || !addr.is_multiple_of(4096)
            || !safe_hbm_pool(addr as u32, (addr >> 32) as u32, u32::try_from(allocation.bytes())?)
        {
            return Err(ExchangeError::BadBufferSpan.into());
        }
        Ok(Self {
            hbm: allocation.subspan(PREFIX, allocation.bytes()-PREFIX)?,
            sram: Arena::sram(SRAM_BYTES - SCAL_BARRIER_BYTES)?.backing(),
            dummy_tx: allocation.subspan(8192, 64)?,
            dummy_rx: allocation.subspan(12288, ExchangePlan::dummy_sink_bytes(cards.max(4)))?,
        })
    }

    fn owns(self, span: Span) -> bool {
        self.hbm.contains(span) || self.sram.contains(span)
    }
}

/// Lowering of the work between external signals and waits. Every policy
/// retains the same route order and the same validated scratch lifetimes.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum ExchangeLayout {
    /// One publication per work node.
    Plain,
    /// Group consecutive work into mixed lists.
    Mixed,
    /// Pack eligible products into mixed lists by tile.
    Tiled,
}

impl ExchangeLayout {
    pub(in crate::runtime) fn signaling(self, depth: u32) -> Signaling {
        match self {
            Self::Plain => Signaling::PerNode,
            Self::Mixed | Self::Tiled => Signaling::Fused {table: None, depth,
                policy: if self == Self::Tiled {Fusion::TiledMixed} else {Fusion::MixedThroughput}},
        }
    }
}

/// One independently bound card graph. Order graphs by the plan's module
/// list. Registration owns the compiled images and retains no caller borrow.
pub struct ExchangeGraph<'a> {
    /// Complete schedule as agreed by this card, including peer addresses.
    pub plan: &'a ExchangePlan,
    /// Mixed DAG, including closing nodes for an odd count.
    pub nodes: Vec<Node>,
    /// Disjoint data ranges, excluding code, command tables and dummy spans.
    pub buffers: Vec<Span>,
    /// Ordered scratch subranges, disjoint from receive destinations.
    /// List a ping-pong receive slot by its exact span for network writes only.
    /// For two-card ADD, list each exact output once to permit its seed copy
    /// followed by the NIC write. Keep send spans outside all reuse ranges.
    pub reuse: Vec<Span>,
    /// Offline code windows, or staged kernel attestations for live use.
    /// Live registration always resolves launches against the session's
    /// immutable kernels. No code is uploaded during registration.
    pub kernels: Vec<(Span, &'a Authenticated<'a>)>,
}

impl ExchangeGraph<'_> {
    /// Lower an offline graph with one synthetic application arena.
    /// Live registration instead verifies the resident ranges of each session.
    pub fn compile(&self, card: usize, memory: ExchangeMemory, commands: Span) -> Result<Dag> {
        self.compile_in(card,memory,commands,memory.hbm,memory.hbm,false)
    }

    /// As [Self::compile], packing ordinary work between exchanges into
    /// stock tiled MME/TPC lists with the same checked scratch reuse.
    pub fn compile_tiled(&self, card: usize, memory: ExchangeMemory, commands: Span) -> Result<Dag> {
        self.compile_in(card,memory,commands,memory.hbm,memory.hbm,true)
    }

    /// Compile offline with the table, completion depth and verified
    /// capabilities of a Compact owner. Only the wire spans require NIC
    /// leases. As for [Dag::new_tiled_mixed_routed_reusing], the caller
    /// supplies the other disjoint data and kernel spans.
    pub fn compile_routed(&self, card: usize, memory: ExchangeMemory, commands: Span,
        owner: CompactOwner, layout: ExchangeLayout) -> Result<Dag> {
        self.validate(card,memory)?;
        let pool = SyncPool::new(SM2_BASE_64,512,8,640,24)?;
        let input = GraphNodes::plain(&self.nodes).reusing(&self.reuse);
        let staged: Vec<_> = self.kernels.iter().map(|&(w,k)| KernelBinding::from_authenticated(w,k)).collect();
        let dag = OwnerPlan::new(&input,&self.buffers,&staged,&pool,Some(owner.table),
            layout.signaling(owner.depth))?.compile(commands)?;
        if let Some(plan) = dag.compact_plan() { plan.validate_caps(owner.caps)?; }
        dag.exchange_window_increments(owner.depth)?;
        Self::check_limits(dag)
    }

    pub(super) fn compile_in(&self, card: usize, memory: ExchangeMemory, commands: Span,
        data: Span, code: Span, tiled: bool) -> Result<Dag> {
        self.validate(card,memory)?;
        if self.buffers.iter().any(|&b| !memory.owns(b) && !data.contains(b))
            || self.kernels.iter().any(|(window, _)| !code.contains(*window))
        {
            return Err(ExchangeError::BadBufferSpan.into());
        }
        let pool = SyncPool::new(SM2_BASE_64, 512, 8, 640, 24)?;
        let compile = if tiled { Dag::new_tiled_mixed_pipeline_reusing } else { Dag::new_reusing };
        let dag = compile(&self.nodes, &self.buffers, &self.reuse, commands, &self.kernels, &pool)?;
        Self::check_limits(dag)
    }

    // Only externally visible accesses need a NIC lease. The resident
    // compiler separately proves ownership of all compute operands.
    pub(in crate::runtime) fn validate(&self, card: usize, memory: ExchangeMemory) -> Result<()> {
        self.plan.validate_dag(card, &self.nodes)?;
        if self.plan.scratch(card) != Some([memory.dummy_tx, memory.dummy_rx]) {
            return Err(ExchangeError::BadBufferSpan.into());
        }
        for step in self.plan.steps() {
            for span in step.card_send_spans(card).into_iter().chain(step.card_recv_spans(card)) {
                if !memory.owns(span) || !self.buffers.iter().any(|b| b.contains(span)) {
                    return Err(ExchangeError::BadBufferSpan.into());
                }
            }
        }
        if !self.reuse.is_empty() || self.plan.steps().iter().any(|s| s.reduction != 0) {
            self.check_receive_slots(card)?;
        }
        if self.nodes.iter().any(|n| matches!(&n.op, crate::packets::dag::Operation::Tpc(t)
            if t.cache != crate::tpc::Cache::Prefetch)) {
            return Err("exchange programs require TPC instruction prefetch".into());
        }
        Ok(())
    }

    // A peer can write ahead of our wait. Check the entire declared
    // scratch extent, even when this tile writes only a subrange.
    fn check_receive_slots(&self, card: usize) -> Result<()> {
        let mut slots = vec![];
        let mut sums = vec![];
        for step in self.plan.steps().iter().filter(|s| s.reduction != 0) {
            let tx = step.send_spans[card].ok_or(ExchangeError::BadBufferSpan)?;
            let rx = step.recv_spans[card][1 - card].ok_or(ExchangeError::BadBufferSpan)?;
            // Single assignment for tx keeps the seed identical to what we send.
            if !self.reuse.contains(&rx) || self.reuse.iter().any(|r| r.overlaps(tx)) {
                return Err(ExchangeError::BadBufferSpan.into());
            }
            sums.push(rx);
        }
        for &range in &self.reuse {
            let mut count = 0;
            for &rx in self.plan.steps().iter().flat_map(|s| s.recv_spans[card].iter().flatten()) {
                if range == rx {
                    count += 1;
                } else if range.overlaps(rx) {
                    return Err(format!("card {card} receive destination overlaps declared scratch reuse").into());
                }
            }
            if sums.contains(&range) {
                if count != 1 {
                    return Err(ExchangeError::BadBufferSpan.into());
                }
                continue;
            }
            match count {
                0 => {}
                1 => return Err(format!("card {card} receive destination overlaps declared scratch reuse").into()),
                _ => slots.push(range),
            }
        }
        // Repeated exact spans can describe dedicated ping-pong slots.
        // Only the NIC can write them. The DAG checks intervening signals
        // and readers. Timestamp writes are local even on an external node.
        if !slots.is_empty() || !sums.is_empty() {
            for node in &self.nodes {
                let views = crate::packets::dag::accesses(&node.op,&self.buffers)?;
                // validate_dag already proved exactly one dense eDMA seed
                // per sum. Reject any additional local store, including stamps.
                let edma = matches!(node.op, crate::packets::dag::Operation::Edma(_));
                if views.iter().any(|a| a.write && !a.raw_bytes
                    && (slots.iter().any(|r| r.overlaps(a.span))
                        || !edma && sums.iter().any(|r| r.overlaps(a.span)))) {
                    return Err(format!("card {card} receive destination overlaps a local scratch write").into());
                }
            }
        }
        Ok(())
    }

    pub(in crate::runtime) fn check_limits(dag: Dag) -> Result<Dag> {
        Self::check_submission(&dag)?;
        Ok(dag)
    }

    pub(in crate::runtime) fn check_submission(dag: &Dag) -> Result<()> {
        if !(1..=PROG_MAX_EXCHANGES).contains(&dag.external_exchanges()) {
            return Err("exchange graph needs 1..512 wire steps".into());
        }
        dag.exchange_window_increments(128)?;
        Ok(())
    }
}

// Both image sets use the resident allocator. Fixed images are temporary
// stock trace copies in separate scratch space.
pub(in crate::runtime) enum ExchangeImage {
    Fixed(Box<Dag>),
    Resident(Box<PreparedDag>),
}

struct CardProgram {
    image: ExchangeImage,
    boundary: ProgramBoundarySpans,
    digest: u64,
}

struct PortProgram {
    port: PlanPort,
    entry: ProgDirEntry,
    before: u64,
}

struct Program {
    cards: Vec<CardProgram>,
    ports: Vec<PortProgram>,
    expected_triggers: [u32; 9],
    /// True once all 8 words of `ProgDirEntry` have been re-verified on every
    /// active port since this slot was registered (and no `run_local()` has run).
    dir_verified: bool,
}

fn residual_triggers(plan: &ExchangePlan) -> [u32; 9] {
    let mut expected_triggers = [0;9];
    for step in plan.steps().iter().rev().take(if plan.is_two_in_flight() {2} else {1}) {
        for (lane, bank) in step.trig_banks.iter().enumerate() {
            if step.active_lanes & (1 << lane) != 0 {
                expected_triggers[3*lane + usize::from(*bank)] = 1;
            }
        }
    }
    expected_triggers
}

struct Armed<Q, B, S> {
    slot: usize,
    queues: Vec<Q>,
    baselines: Vec<B>,
    span_states: Option<Vec<S>>,
    deadline: Instant,
    arm_duration: Duration,
    full_audit: bool,
}

/// Host observations for one card during the last successful submission.
/// An empty queue between observations may go undetected.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct ExchangeQueueStats {
    /// Compute doorbells, including the first.
    pub submissions: u32,
    /// Refills following an observation that all submitted work retired.
    pub empty_refills: u32,
    /// Peak outstanding completion credits based on observed retirements.
    pub peak_credits: u32,
    /// Peak padded command bytes still reserved.
    pub peak_ring_bytes: usize,
}

/// Structured host phase timings, per-card compute queue statistics, and optional
/// 50 MHz PSOC device entry/exit spans for one drained exchange run.
///
/// Returned by [`ExchangeSession::submit_report`] and [`ExchangeSession::run_report`],
/// and retained for inspection via [`ExchangeSession::last_report`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExchangeRunReport {
    /// Wall time spent inside the preceding [`ExchangeSession::arm`] call
    /// (pre-arm audit, optional device-span scratch staging, compute queue
    /// preparation, NIC `LAUNCH`, and first-arm wait).
    pub arm_duration: Duration,
    /// Host time in `submit` verifying all armed NIC ports before the first
    /// compute doorbell.
    pub pre_submit_check: Duration,
    /// Host time from the first compute submission until all cards' compute
    /// completion groups retired and passed counter/MME verification.
    pub submit_to_drain: Duration,
    /// Host time after compute retirement verifying NIC port idle, completion
    /// counts, scrubbed ring markers, local ACK counters, idle monitors, and
    /// network SOBs.
    pub post_audit: Duration,
    /// Host time clearing verified non-zero local network and compute SOBs.
    pub clear_counters: Duration,
    /// Total wall time of the `submit` call (including optional device-span
    /// scratch readback when [`ExchangeSession::set_device_span_timestamps`]
    /// is enabled).
    pub total: Duration,
    /// Per-card compute queue publication counts in module order (identical to
    /// [`ExchangeSession::queue_stats`]).
    pub queue_stats: Vec<ExchangeQueueStats>,
    /// Optional per-card 50 MHz PSOC device spans (`exit - entry` ticks,
    /// 20 ns/tick) in module order when
    /// [`ExchangeSession::set_device_span_timestamps`] was enabled before
    /// `arm()`. `None` when disabled (default, zero extra device commands).
    pub device_span_ticks: Option<Vec<u64>>,
    /// Optional per-card raw 32-bit `(entry, exit)` 50 MHz PSOC ticks in
    /// module order corresponding to `device_span_ticks`. Use
    /// `sig0.wrapping_sub(entry)` and `exit.wrapping_sub(wait_last)` to bracket
    /// `program_entry -> sig0` and `wait_last -> program_exit` against
    /// `ExternalSignal`/`ExternalWait` timestamps on the same card clock.
    pub device_entry_exit_ticks: Option<Vec<(u32, u32)>>,
}

impl ExchangeRunReport {
    /// Format host phase durations in microseconds for structured CLI reporting.
    pub fn format_host_line(&self) -> String {
        format!(
            "arm_us={:.1} pre_us={:.1} drain_us={:.1} post_us={:.1} clear_us={:.1} total_us={:.1}",
            self.arm_duration.as_secs_f64() * 1e6,
            self.pre_submit_check.as_secs_f64() * 1e6,
            self.submit_to_drain.as_secs_f64() * 1e6,
            self.post_audit.as_secs_f64() * 1e6,
            self.clear_counters.as_secs_f64() * 1e6,
            self.total.as_secs_f64() * 1e6,
        )
    }
}

struct PreparedCompute<Q, B, S> {
    queue: Q,
    baseline: B,
    span: Option<S>,
}

trait SessionFabric: ProgExchangeFabric {
    type Queue;
    type Baseline;
    type SpanState;

    fn prepare_compute(
        &mut self,
        card: usize,
        image: &ExchangeImage,
        span_timestamps: bool,
    ) -> Result<PreparedCompute<Self::Queue, Self::Baseline, Self::SpanState>>;
    fn queue_pending(queue: &Self::Queue) -> bool;
    fn submit_compute(
        &mut self,
        card: usize,
        queue: &mut Self::Queue,
        active: &mut Option<u64>,
    ) -> Result<bool>;
    fn verify_compute(
        &mut self,
        card: usize,
        target: u64,
        image: &ExchangeImage,
        baseline: &Self::Baseline,
    ) -> Result<()>;
    fn clear_compute(&self, card: usize, image: &ExchangeImage) -> Result<()>;
    fn queue_stats(queue: &Self::Queue) -> ExchangeQueueStats;
    fn read_device_span(
        &mut self,
        card: usize,
        state: Self::SpanState,
    ) -> Result<(u64, (u32, u32))>;
    fn card_healthy(&self, card: usize) -> bool;
}

impl SessionFabric for LiveProgExchangeFabric {
    type Queue = ExchangeQueue;
    type Baseline = Option<[g2cf_proto::mme_indirect::G2cfMmeCtrlV1; 2]>;
    type SpanState = (Dag, crate::scal::TimeSync);

    fn prepare_compute(
        &mut self,
        card: usize,
        image: &ExchangeImage,
        span_timestamps: bool,
    ) -> Result<PreparedCompute<Self::Queue, Self::Baseline, Self::SpanState>> {
        let dag = self.cards[card].dag_mut()?;
        if span_timestamps {
            let (marked, before) = dag.stage_exchange_span_markers(image.graph())?;
            let (queue, baseline) = dag.exchange_queue(image, Some(&marked))?;
            Ok(PreparedCompute { queue, baseline, span: Some((marked, before)) })
        } else {
            let (queue, baseline) = dag.exchange_queue(image, None)?;
            Ok(PreparedCompute { queue, baseline, span: None })
        }
    }

    fn queue_pending(queue: &Self::Queue) -> bool {
        queue.pending()
    }

    fn submit_compute(
        &mut self,
        card: usize,
        queue: &mut Self::Queue,
        active: &mut Option<u64>,
    ) -> Result<bool> {
        self.cards[card].dag_mut()?.submit_exchange(queue, active)
    }

    fn verify_compute(
        &mut self,
        card: usize,
        target: u64,
        image: &ExchangeImage,
        baseline: &Self::Baseline,
    ) -> Result<()> {
        self.cards[card]
            .dag_mut()?
            .verify_exchange(target, image.graph(), *baseline)
    }

    fn clear_compute(&self, card: usize, image: &ExchangeImage) -> Result<()> {
        self.cards[card].dag()?.clear_exchange_compute(image.graph())
    }

    fn queue_stats(queue: &Self::Queue) -> ExchangeQueueStats {
        let (submissions, empty_refills, peak_credits, peak_ring_bytes) = queue.stats();
        ExchangeQueueStats {
            submissions,
            empty_refills,
            peak_credits,
            peak_ring_bytes,
        }
    }

    fn read_device_span(
        &mut self,
        card: usize,
        (marked, before): Self::SpanState,
    ) -> Result<(u64, (u32, u32))> {
        self.cards[card]
            .dag_mut()?
            .read_exchange_span_markers(&marked, &before)
    }

    fn card_healthy(&self, card: usize) -> bool {
        self.cards[card].dag().and_then(|d| d.exchange_info()).is_ok()
    }
}

struct SessionCore<F: SessionFabric> {
    fabric: Option<F>,
    topology: ProgExchangePlan,
    bindings: Bindings,
    bound_ports: Vec<Vec<u8>>,
    sequences: BTreeMap<(usize, u8), u32>,
    slots: Vec<Option<Program>>,
    armed: Option<Armed<F::Queue, F::Baseline, F::SpanState>>,
    active: Vec<Option<u64>>,
    queue_stats: Vec<ExchangeQueueStats>,
    last_report: Option<ExchangeRunReport>,
    /// True only after a completely verified, drained `submit` with no intervening
    /// `register()`, `run_local()`, or fault. When false, `arm()` and `submit()`
    /// scan all 48 pool monitors, all 64 network SOBs, and full 8-word directory
    /// entries. When true, steady-state audits verify every bound port monitor,
    /// every bound local ACK, all 9 trigger SOBs, and all upper/arrival SOBs
    /// (`NET_ARR_OFFSET..NET_SOB_COUNT`), skipping only unbound ports and unconfigured
    /// auxiliary monitors proven idle at open and first launch.
    steady_clean: bool,
    device_span_timestamps: bool,
    failed: Option<DrainState>,
    job_deadline: Option<Instant>,
}

impl<F: SessionFabric> SessionCore<F> {
    fn new(fabric: F, topology: ProgExchangePlan, bindings: Bindings) -> Self {
        let n_cards = topology.modules.len();
        let bound_ports = (0..n_cards)
            .map(|c| {
                let mut ports: Vec<u8> = topology
                    .active_ports_from(c)
                    .into_iter()
                    .map(|p| p.link.local_port)
                    .collect();
                ports.sort_unstable();
                ports.dedup();
                ports
            })
            .collect();
        Self {
            fabric: Some(fabric),
            topology,
            bindings,
            bound_ports,
            sequences: BTreeMap::new(),
            slots: (0..MAX_RESIDENT_PROGRAMS).map(|_| None).collect(),
            armed: None,
            active: vec![None; n_cards],
            queue_stats: Vec::new(),
            last_report: None,
            steady_clean: false,
            device_span_timestamps: false,
            failed: None,
            job_deadline: None,
        }
    }

    fn invalidate_steady_audit(&mut self) {
        self.steady_clean = false;
        for slot in self.slots.iter_mut().flatten() {
            slot.dir_verified = false;
        }
    }

    fn operation_deadline(&self) -> Instant {
        let end = Instant::now() + Duration::from_secs(self.topology.timeout_secs);
        self.job_deadline.map_or(end, |deadline| end.min(deadline))
    }

    fn idle(&self) -> Result<()> {
        if self.failed.is_some() || self.armed.is_some() {
            return Err(ExchangeError::BusyWhileRunning.into());
        }
        if self.job_deadline.is_some_and(|end| Instant::now() >= end) {
            return Err("exchange job deadline".into());
        }
        self.fabric.as_ref().unwrap().check_stop()
    }

    fn arm(&mut self, slot: u8) -> Result<()> {
        self.idle()?;
        let ix = usize::from(slot);
        if self.slots.get(ix).and_then(Option::as_ref).is_none() {
            return Err(ExchangeError::BadProgramSlot { slot }.into());
        }
        self.arm_checked(slot, ix, None)
            .map_err(|e| self.stop_on_error(e))
    }

    fn arm_checked(
        &mut self,
        slot: u8,
        ix: usize,
        trace_images: Option<&[&ExchangeImage]>,
    ) -> Result<()> {
        let arm_start = Instant::now();
        let deadline = self.operation_deadline();
        let full_audit = !self.steady_clean;
        let full_dir = full_audit || !self.slots[ix].as_ref().unwrap().dir_verified;
        let span_timestamps = self.device_span_timestamps && trace_images.is_none();
        let p = self.slots[ix].as_mut().unwrap();
        let fab = self.fabric.as_mut().unwrap();
        verify_matching_schedule_digests(
            &p.cards.iter().map(|card| card.digest).collect::<Vec<_>>(),
        )?;
        let mut queues = Vec::with_capacity(p.cards.len());
        let mut baselines = Vec::with_capacity(p.cards.len());
        let mut span_states = span_timestamps.then(|| Vec::with_capacity(p.cards.len()));
        for (c, card) in p.cards.iter().enumerate() {
            // A failed pre-arm audit cannot establish that every queue and
            // counter is idle. Keep counters on all cards in that case.
            self.active[c] = Some(CG_TARGET_UNKNOWN);
            fab.check_async_errors(c)?;
            if full_audit {
                fab.audit_pool_monitors_idle(c)?;
                for i in 0..g2cf_proto::network::sm2::NET_SOB_COUNT {
                    if fab.read_sob(c, i)? != 0 {
                        return Err(format!("card {c} residual network counter {i}").into());
                    }
                }
            } else {
                // Steady-state clean audit: verify every bound port's monitor,
                // every bound port's local ACK, all 9 trigger SOBs, and every
                // arrival/upper SOB (`NET_ARR_OFFSET..NET_SOB_COUNT`). Unbound
                // ports and unconfigured aux monitors were audited idle at open
                // and first launch and cannot be touched without `run_local()`
                // or `register()`, both of which clear `steady_clean`.
                for &hw in &self.bound_ports[c] {
                    let st = fab.read_mon_status(c, u32::from(hw))?;
                    if !g2cf_proto::network::sm2::is_mon_status_idle(st) {
                        return Err(format!("card {c} port {hw} monitor not idle: {st:#x}").into());
                    }
                }
                for &hw in &self.bound_ports[c] {
                    let i = u32::from(hw);
                    if fab.read_sob(c, i)? != 0 {
                        return Err(format!("card {c} residual network counter {i}").into());
                    }
                }
                for i in NET_TRIG_OFFSET..g2cf_proto::network::sm2::NET_SOB_COUNT {
                    if fab.read_sob(c, i)? != 0 {
                        return Err(format!("card {c} residual network counter {i}").into());
                    }
                }
            }
            let image = trace_images.map_or(&card.image, |imgs| imgs[c]);
            let PreparedCompute { queue, baseline, span } =
                fab.prepare_compute(c, image, span_timestamps)?;
            queues.push(queue);
            baselines.push(baseline);
            if let Some(states) = &mut span_states {
                states.push(span.ok_or("missing device span marker state")?);
            }
            self.active[c] = None;
        }
        let mut commands = Vec::with_capacity(p.ports.len());
        for port in &mut p.ports {
            let c = port.port.src_card;
            let hw = port.port.link.local_port;
            let (arm_w, complete_w, prog_state, pulses) = fab.read_prog_idle_snapshot(c, hw)?;
            let dir_ok = if full_dir {
                fab.read_prog_dir_entry(c, hw, u32::from(slot))? == port.entry
            } else {
                let (prog_gen, valid) = fab.read_prog_dir_header(c, hw, u32::from(slot))?;
                prog_gen == port.entry.prog_gen && valid == 1
            };
            if !dir_ok || prog_state != PROG_STATE_IDLE || complete_w != arm_w {
                return Err(format!("card {c} port {hw} busy or stale directory").into());
            }
            let seq = next_seq(self.sequences[&(c, hw)]);
            let cmd = ProgCmd::launch(seq, u32::from(slot), port.entry.prog_gen);
            let (owner, lease, qpn) = &self.bindings[&(c, hw)];
            cmd.validate(owner, lease, *qpn, seq)
                .map_err(|e| format!("invalid LAUNCH {e:?}"))?;
            commands.push((c, hw, cmd));
            port.before = pulses;
        }
        let launched = (|| -> Result<()> {
            for (c, hw, cmd) in commands {
                fab.check_stop()?;
                if Instant::now() >= deadline {
                    return Err("exchange job deadline".into());
                }
                self.sequences.insert((c, hw), cmd.seq);
                fab.write_prog_cmd(c, hw, cmd)?;
                fab.publish_prog_arm(c, hw, cmd.seq)?;
            }
            for port in &p.ports {
                let c = port.port.src_card;
                let hw = port.port.link.local_port;
                let id = NET_SOB_BASE + NET_TRIG_OFFSET + 3 * u32::from(port.port.sub_nic);
                loop {
                    fab.check_stop()?;
                    fab.poll_progress()?;
                    fab.check_async_errors(c)?;
                    let (state, fault) = fab.read_ctrl_status(c, hw)?;
                    if fault != 0 || state != n::READY || Instant::now() >= deadline {
                        return Err(format!(
                            "card {c} port {hw} first arm failed, state {state} fault {fault}"
                        )
                        .into());
                    }
                    let (issued, prog_state) = fab.read_prog_run_status(c, hw)?;
                    if issued == self.sequences[&(c, hw)]
                        && prog_state == PROG_STATE_RUNNING
                        && is_mon_status_armed_for_id(fab.read_mon_status(c, u32::from(hw))?, id)
                    {
                        break;
                    }
                    std::hint::spin_loop();
                }
            }
            Ok(())
        })();
        launched?;
        if full_dir {
            p.dir_verified = true;
        }
        self.armed = Some(Armed {
            slot: ix,
            queues,
            baselines,
            span_states,
            deadline,
            arm_duration: arm_start.elapsed(),
            full_audit,
        });
        Ok(())
    }

    fn submit_report(&mut self) -> Result<ExchangeRunReport> {
        let total_start = Instant::now();
        let mut armed = self.armed.take().ok_or("no armed exchange program")?;
        let full_audit = armed.full_audit || !self.steady_clean;
        let p = self.slots[armed.slot].as_ref().unwrap();
        let fab = self.fabric.as_mut().unwrap();
        let result = (|| -> Result<ExchangeRunReport> {
            // Phase 1: An early arm may have been held while independent work ran.
            // Recheck all ports before the first compute submission using targeted
            // 2-word Ctrl + 4-word ProgCtrl BAR0 reads.
            let t_pre = Instant::now();
            for pp in &p.ports {
                fab.check_stop()?;
                let c = pp.port.src_card;
                let hw = pp.port.link.local_port;
                fab.check_async_errors(c)?;
                let (state, fault) = fab.read_ctrl_status(c, hw)?;
                let (issued, active_prog, active_gen, prog_state) =
                    fab.read_prog_armed_status(c, hw)?;
                if fault != 0
                    || state != n::READY
                    || prog_state != PROG_STATE_RUNNING
                    || issued != self.sequences[&(c, hw)]
                    || active_gen != pp.entry.prog_gen
                    || active_prog != armed.slot as u32
                {
                    return Err(format!("card {c} port {hw} lost armed program before submit").into());
                }
            }
            let pre_submit_check = t_pre.elapsed();

            // Phase 2: Issue one batch per card per round until all compute CGs
            // retire and pass exact counter / MME verification.
            let t_drain = Instant::now();
            let mut port_cursor = 0;
            loop {
                fab.check_stop()?;
                fab.poll_progress()?;
                if Instant::now() >= armed.deadline {
                    return Err("compute exchange deadline".into());
                }
                let mut issued = false;
                for (c, queue) in armed.queues.iter_mut().enumerate() {
                    if F::queue_pending(queue) {
                        fab.check_stop()?;
                        fab.check_async_errors(c)?;
                        if Instant::now() >= armed.deadline {
                            return Err("armed program expired".into());
                        }
                        issued |= fab.submit_compute(c, queue, &mut self.active[c])?;
                    } else if let Some(t) = self.active[c] {
                        fab.check_async_errors(c)?;
                        if fab.wait_compute_cg(c, t, Duration::ZERO)? {
                            self.active[c] = Some(CG_TARGET_UNKNOWN);
                            fab.verify_compute(c, t, &p.cards[c].image, &armed.baselines[c])?;
                            self.active[c] = None;
                        }
                    }
                }
                if self.active.iter().all(Option::is_none) {
                    break;
                }
                // Sample one NIC per round with a targeted 2-word BAR0 read
                // (state + fault). Scanning every active port synchronously
                // over BAR0 MMIO stalls compute CG refills on multi-card runs.
                if !p.ports.is_empty() {
                    let pp = &p.ports[port_cursor];
                    port_cursor = (port_cursor + 1) % p.ports.len();
                    let c = pp.port.src_card;
                    let hw = pp.port.link.local_port;
                    let (state, fault) = fab.read_ctrl_status(c, hw)?;
                    if fault != 0 || state != n::READY {
                        return Err(format!("card {c} port {hw} exchange fault {fault}").into());
                    }
                }
                if !issued {
                    std::hint::spin_loop();
                }
            }
            let submit_to_drain = t_drain.elapsed();

            // Phase 3: Every compute queue retired. Retain evidence if the independent
            // completion, marker, ACK, monitor or counter checks disagree on any peer.
            let t_post = Instant::now();
            self.active.fill(Some(CG_TARGET_UNKNOWN));
            for pp in &p.ports {
                let c = pp.port.src_card;
                let hw = pp.port.link.local_port;
                let seq = self.sequences[&(c, hw)];
                let (completed_exchanges, pulses) =
                    wait_port_prog_done(fab, c, hw, seq, armed.deadline, "exchange")?;
                if completed_exchanges != pp.entry.count
                    || pulses.wrapping_sub(pp.before) != u64::from(pp.entry.count)
                    || fab.read_prog_markers(c, hw)? != [0; 8]
                {
                    return Err(format!("card {c} port {hw} completion mismatch").into());
                }
                loop {
                    fab.check_stop()?;
                    fab.poll_progress()?;
                    fab.check_async_errors(c)?;
                    let got = fab.read_sob(c, u32::from(hw))?;
                    if got == pp.port.expected_local_acks {
                        break;
                    }
                    if got > pp.port.expected_local_acks || Instant::now() >= armed.deadline {
                        return Err(format!("card {c} port {hw} ACK mismatch {got}").into());
                    }
                    std::hint::spin_loop();
                }
            }
            let expected_sob = |c: usize, i: u32| -> u32 {
                if i < NET_TRIG_OFFSET {
                    p.ports
                        .iter()
                        .find(|pp| {
                            pp.port.src_card == c && u32::from(pp.port.link.local_port) == i
                        })
                        .map_or(0, |pp| pp.port.expected_local_acks)
                } else if i < NET_ARR_OFFSET {
                    p.expected_triggers[(i - NET_TRIG_OFFSET) as usize]
                } else {
                    0
                }
            };
            for (c, ports) in self.bound_ports.iter().enumerate() {
                if full_audit {
                    fab.audit_pool_monitors_idle(c)?;
                } else {
                    for &hw in ports {
                        let st = fab.read_mon_status(c, u32::from(hw))?;
                        if !g2cf_proto::network::sm2::is_mon_status_idle(st) {
                            return Err(format!(
                                "card {c} port {hw} monitor not idle after drain: {st:#x}"
                            )
                            .into());
                        }
                    }
                }
                fab.check_async_errors(c)?;
                if full_audit {
                    for i in 0..g2cf_proto::network::sm2::NET_SOB_COUNT {
                        let expected = expected_sob(c, i);
                        if fab.read_sob(c, i)? != expected {
                            return Err(
                                format!("card {c} SOB {} expected {expected}", NET_SOB_BASE + i)
                                    .into(),
                            );
                        }
                    }
                } else {
                    for &hw in ports {
                        let i = u32::from(hw);
                        let expected = expected_sob(c, i);
                        if fab.read_sob(c, i)? != expected {
                            return Err(
                                format!("card {c} SOB {} expected {expected}", NET_SOB_BASE + i)
                                    .into(),
                            );
                        }
                    }
                    for i in NET_TRIG_OFFSET..g2cf_proto::network::sm2::NET_SOB_COUNT {
                        let expected = expected_sob(c, i);
                        if fab.read_sob(c, i)? != expected {
                            return Err(
                                format!("card {c} SOB {} expected {expected}", NET_SOB_BASE + i)
                                    .into(),
                            );
                        }
                    }
                }
            }
            let post_audit = t_post.elapsed();

            // Phase 4: All cards are drained and every audited SOB matched `expected`.
            // Clear only the exact non-zero local ACK and trigger SOBs directly
            // without re-reading `0..NET_ARR_OFFSET`. Leave the arrival banks
            // untouched so an unexpected late increment is visible at the next launch.
            let t_clear = Instant::now();
            for c in 0..fab.card_count() {
                for pp in &p.ports {
                    if pp.port.src_card == c && pp.port.expected_local_acks != 0 {
                        fab.clear_sob(c, u32::from(pp.port.link.local_port))?;
                    }
                }
                for (t, &exp) in p.expected_triggers.iter().enumerate() {
                    if exp != 0 {
                        fab.clear_sob(c, NET_TRIG_OFFSET + t as u32)?;
                    }
                }
                fab.clear_compute(c, &p.cards[c].image)?;
            }
            let clear_counters = t_clear.elapsed();

            self.active.fill(None);
            self.steady_clean = true;
            let (device_span_ticks, device_entry_exit_ticks) =
                if let Some(states) = armed.span_states {
                    let mut spans = Vec::with_capacity(states.len());
                    let mut pairs = Vec::with_capacity(states.len());
                    for (c, state) in states.into_iter().enumerate() {
                        let (span, pair) = fab.read_device_span(c, state)?;
                        spans.push(span);
                        pairs.push(pair);
                    }
                    (Some(spans), Some(pairs))
                } else {
                    (None, None)
                };
            let queue_stats: Vec<ExchangeQueueStats> =
                armed.queues.iter().map(F::queue_stats).collect();
            let report = ExchangeRunReport {
                arm_duration: armed.arm_duration,
                pre_submit_check,
                submit_to_drain,
                post_audit,
                clear_counters,
                total: total_start.elapsed(),
                queue_stats: queue_stats.clone(),
                device_span_ticks,
                device_entry_exit_ticks,
            };
            self.queue_stats = queue_stats;
            self.last_report = Some(report.clone());
            Ok(report)
        })();
        result.map_err(|e| self.stop_on_error(e))
    }

    fn stop_on_error(&mut self, error: Box<dyn std::error::Error>) -> Box<dyn std::error::Error> {
        let drain = self.abort();
        format!("{error} ({})", drain.as_str()).into()
    }

    fn abort(&mut self) -> DrainState {
        if let Some(state) = self.failed {
            return state;
        }
        self.armed = None;
        self.steady_clean = false;
        let fab = self.fabric.as_mut().unwrap();
        for (c, active_slot) in self.active.iter_mut().enumerate() {
            if !fab.card_healthy(c) {
                *active_slot = Some(CG_TARGET_UNKNOWN);
            }
        }
        let state = teardown_uncoordinated_all_cards(
            &self.topology,
            fab,
            &mut self.sequences,
            &self.active,
        );
        self.failed = Some(state);
        state
    }
}

/// Exclusive live owner. Call [Self::close] to see post-close reset checks.
/// A failed launch, submit or drain ends the session. No QP or slot is reused.
pub struct ExchangeSession {
    core: SessionCore<LiveProgExchangeFabric>,
    health: Vec<CardHealthSnapshot>,
    memory: Vec<ExchangeMemory>,
}

impl ExchangeSession {
    /// Verify the pinned environment, connect all three links per pair and
    /// perform the isolated wiring proof. `hbm_bytes` excludes private storage.
    /// Install the CLI stop handlers separately if desired.
    pub fn open(modules: &[u8], hbm_bytes: u32, timeout_secs: u64) -> Result<Self> {
        Self::open_for_scale(modules,hbm_bytes,timeout_secs,ExchangeScale::Standard)
    }

    /// Explicit larger-group qualification. Five to eight cards are unproven
    /// on hardware. Every card reserves 16 MiB of tables plus 24 MiB of commands.
    pub fn open_for_scale(modules: &[u8], hbm_bytes: u32, timeout_secs: u64, scale: ExchangeScale) -> Result<Self> {
        Self::topology(modules, timeout_secs,scale)?;
        let cards = modules.iter().map(|&m| DagSession::open_exchange_for_scale(m, DagConfig::default(), hbm_bytes,scale))
            .collect::<Result<Vec<_>>>()?;
        Self::join(cards, timeout_secs)
    }

    fn topology(modules: &[u8], timeout_secs: u64, scale: ExchangeScale) -> Result<ProgExchangePlan> {
        let mut plan = ProgExchangePlan::build_for_scale(&ProgExchangeConfig {
            modules: modules.to_vec(), mode: ExchangeMode::AllToAll,
            steps: PROG_MAX_EXCHANGES, sizes: vec![4096], timeout_secs,
            ..Default::default()
        },scale)?;
        // The wiring proof needs only the prefix. Each card supplies its own
        // full lease length, independently checked when building descriptors.
        plan.hbm_layout.total_hbm_bytes = PREFIX as u32;
        Ok(plan)
    }

    /// Consume sessions in plan order. The two- to four-card layout and
    /// five- to eight-card qualification layout cannot be mixed. Only
    /// [DagSession::open_exchange_for_scale] can allocate the latter.
    /// Keep one owner thread and one submitter for the group's whole lifetime.
    /// Join settles pending uploads. Drop any borrowed upload buffers first.
    /// Ordinary prepared DAGs and allocations remain valid across a join.
    pub fn join(mut sessions: Vec<DagSession>, timeout_secs: u64) -> Result<Self> {
        let modules = sessions.iter().map(|d| Ok(d.exchange_info()?.0.module_id))
            .collect::<Result<Vec<_>>>()?;
        let scale = sessions.first().ok_or("no exchange sessions")?.exchange_scale()?;
        let topology = Self::topology(&modules,timeout_secs,scale)?;
        for dag in &sessions {
            if dag.exchange_scale()? != scale { return Err("inconsistent exchange group reservations".into()); }
            let (_,allocation,tables) = dag.exchange_info()?;
            ExchangeMemory::offline_for_cards(allocation,modules.len())?;
            topology.check_shared_layout(tables.address() as u32,tables.bytes(),false)?;
        }
        let joined = crate::runtime::collective::nic_card::verify_joined_images(modules.len())?;
        for dag in &sessions {
            if dag.has_compact_mme() != joined.compact
                || dag.has_sram_b_mme() != joined.sram_b
                || dag.exchange_wide()? != joined.wide
            {
                return Err("joined MME or wide shared configuration changed between open and join".into());
            }
        }
        let current = discover_cards_sysfs()?;
        for dag in &mut sessions {
            dag.join_ready(Duration::from_secs(timeout_secs))?;
            let (id,_,_) = dag.exchange_info()?;
            if current.get(&id.module_id) != Some(id) {
                return Err("exchange module identity changed".into());
            }
        }
        let health = sessions.iter_mut().map(DagSession::take_exchange_health)
            .collect::<Result<Vec<_>>>()?;
        let deadline = Instant::now() + Duration::from_secs(timeout_secs);
        let fab = match LiveProgExchangeFabric::join(&topology,sessions) {
            Ok(fab) => fab,
            Err(e) => { check_closed(&health)?; return Err(e); }
        };
        let mut session = Self {
            core: SessionCore::new(fab, topology, Bindings::new()),
            health,
            memory: vec![],
        };
        let setup = (|| -> Result<()> {
            let fab = session.core.fabric.as_mut().unwrap();
            check_arenas(&session.core.topology, fab, false)?;
            for c in 0..fab.card_count() {
                let memory = ExchangeMemory::offline_for_cards(
                    fab.cards[c].dag()?.exchange_info()?.1,
                    modules.len(),
                )?;
                fab.upload(c, memory.dummy_tx.address(), &[0; 64])?;
                session.memory.push(memory);
            }
            session.core.bindings =
                bind_and_probe(&session.core.topology, fab, deadline, &mut 0, false)
                    .map_err(|(_, err)| err)?;
            Ok(())
        })();
        if let Err(e) = setup {
            // An incomplete wiring proof may still have a WTD write in flight.
            session.core.active.fill(Some(CG_TARGET_UNKNOWN));
            session.abort();
            let close = session
                .close()
                .err()
                .map(|v| v.to_string())
                .unwrap_or_default();
            return Err(format!("exchange setup failed: {e} {close}").into());
        }
        Ok(session)
    }

    /// Memory indexed by position in the module list.
    pub fn memory(&self) -> &[ExchangeMemory] { &self.memory }

    /// Enable or disable opt-in 50 MHz PSOC entry/exit timestamp markers on MME CP0
    /// for subsequent [`Self::arm`] / [`Self::submit_report`] / [`Self::run_report`]
    /// calls. Disabled (`false`) by default for zero extra pages or device commands.
    ///
    /// When enabled, `arm()` stages 2 trailing scratch command pages (8 KiB) per card:
    /// an entry timestamp immediately ahead of dispatch 0 and an exit timestamp after
    /// monitor 640 gates on every non-zero final compute SOB (`512..=515`) with `EB=1`.
    /// No wire exchange is added and all compute SOB totals, WDs, and Compact route
    /// cursors remain unchanged.
    pub fn set_device_span_timestamps(&mut self, enabled: bool) -> Result<()> {
        self.idle()?;
        self.core.device_span_timestamps = enabled;
        Ok(())
    }

    /// Whether opt-in MME CP0 entry/exit device span timestamps are enabled.
    pub fn device_span_timestamps(&self) -> bool {
        self.core.device_span_timestamps
    }

    // A multi-case qualification has one budget across all program launches.
    pub(super) fn limit_deadline(&mut self, deadline: Instant) {
        self.core.job_deadline = Some(deadline);
    }

    fn operation_deadline(&self) -> Instant {
        self.core.operation_deadline()
    }

    fn idle(&self) -> Result<()> {
        self.core.idle()
    }

    fn card(&self, index: usize) -> Result<&DagSession> {
        self.core
            .fabric
            .as_ref()
            .unwrap()
            .cards
            .get(index)
            .ok_or("card index out of range")?
            .dag()
    }

    // Never lend out a replaceable DagSession. Its descriptor also owns the
    // verbs mappings, private sync pools and immutable program directory.
    fn local<T>(&mut self, index: usize, f: impl FnOnce(&mut DagSession) -> Result<T>) -> Result<T> {
        self.idle()?;
        let fab = self.core.fabric.as_mut().unwrap();
        let card = fab
            .cards
            .get_mut(index)
            .ok_or("card index out of range")?
            .dag_mut()?;
        let result = f(card);
        if card.exchange_info().is_err() {
            // An uncertain local submission cannot be released with a
            // network arrival. Suppress clearing on *all* peers.
            self.core.active[index] = Some(CG_TARGET_UNKNOWN);
            self.abort();
            return Err(format!(
                "card {index} failed: {} (NOT_DRAINED)",
                result
                    .err()
                    .map_or_else(|| "tainted session".into(), |e| e.to_string())
            )
            .into());
        }
        result
    }

    /// Get the leased buffer for an ordinary program or an exchange graph.
    pub fn exchange_buffer(&self, card: usize) -> Result<ResidentBuffer> {
        self.idle()?;
        self.card(card)?.exchange_buffer()
    }

    /// Allocate ordinary 64-bit data outside the exchange lease.
    pub fn alloc_hbm(&mut self, card: usize, bytes: u64) -> Result<ResidentBuffer> {
        self.local(card,|d| d.alloc_hbm(bytes))
    }

    /// Allocate resident SRAM. Only the range in [ExchangeMemory] is valid for NIC traffic.
    pub fn alloc_sram(&mut self, card: usize, bytes: u64) -> Result<ResidentBuffer> {
        self.local(card,|d| d.alloc_sram(bytes))
    }

    /// Allocate the route words in the same private 256 MiB HBM window
    /// as this card's Compact tables. Include one zero word per stock WD.
    pub fn alloc_compact_routes(&mut self, card: usize, bytes: u64) -> Result<ResidentBuffer> {
        self.local(card,|d| d.alloc_compact_routes(bytes))
    }

    /// Stage one authenticated kernel in the session's private code pool.
    pub fn stage_kernel(&mut self, card: usize, kernel: &Authenticated<'_>) -> Result<StagedKernel> {
        self.local(card,|d| d.stage_kernel(kernel))
    }

    /// Prepare ordinary single-card work between drained exchanges.
    pub fn prepare_local(&mut self, card: usize, bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>)
        -> Result<PreparedDag> {
        self.local(card,|d| d.prepare(bind))
    }

    /// Prepare ordinary multi-window tiled single-card work with explicit scratch reuse
    /// while idle (matching [`DagSession::prepare_tiled_windows_reusing`]).
    pub fn prepare_local_tiled_windows_reusing(
        &mut self,
        card: usize,
        reuse: &[Span],
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.local(card, |d| d.prepare_tiled_windows_reusing(reuse, bind))
    }

    /// Enable or disable G2R1 MME completion reports on one Compact card while idle.
    pub fn set_mme_completion_reports(&mut self, card: usize, enabled: bool) -> Result<()> {
        self.local(card, |d| d.set_mme_completion_reports(enabled))
    }

    /// Whether G2R1 MME completion reports are currently enabled on `card`.
    pub fn mme_completion_reports(&self, card: usize) -> Result<bool> {
        self.idle()?;
        Ok(self.card(card)?.mme_completion_reports())
    }

    /// Active [`CompactSetupPolicy`] on `card`.
    pub fn compact_setup_policy(&self, card: usize) -> Result<CompactSetupPolicy> {
        self.idle()?;
        Ok(self.card(card)?.compact_setup_policy())
    }

    /// Configure [`CompactSetupPolicy`] on one Compact card while idle.
    pub fn set_compact_setup_policy(&mut self, card: usize, policy: CompactSetupPolicy) -> Result<()> {
        self.local(card, |d| d.set_compact_setup_policy(policy))
    }

    /// Run an ordinary program prepared before or after joining.
    /// Invalidates steady-state exchange audit state so the next exchange run
    /// performs a full network monitor, SOB, and directory check.
    pub fn run_local(&mut self, card: usize, program: &PreparedDag) -> Result<RunReport> {
        self.core.invalidate_steady_audit();
        self.local(card, |d| d.run(program))
    }

    /// Release the command pages of a drained ordinary program.
    pub fn release_local(&mut self, card: usize, program: PreparedDag) -> Result<()> {
        self.local(card,|d| d.release(program))
    }

    /// Transfer a subspan of one resident data allocation while idle.
    pub fn upload(&mut self, card: usize, span: Span, bytes: &[u8]) -> Result<()> {
        self.local(card,|d| {
            if bytes.len() as u64 != span.bytes() || !d.exchange_binder()?.1.iter().any(|b| b.contains(span)) {
                return Err(ExchangeError::BadBufferSpan.into());
            }
            d.exchange_upload(span,bytes)
        })
    }

    /// Read resident data only after a successful all-card drain.
    pub fn download(&mut self, card: usize, span: Span) -> Result<Vec<u8>> {
        self.local(card,|d| {
            if !d.exchange_binder()?.1.iter().any(|b| b.contains(span)) {
                return Err(ExchangeError::BadBufferSpan.into());
            }
            d.exchange_download(span)
        })
    }

    /// Bind an exchange graph on each card with its own normal [DagBinder].
    /// Supply one schedule per card, in group order. For explicit scratch
    /// reuse supply [ExchangeGraph]s directly to [Self::register].
    pub fn prepare_exchange(&mut self, slot: u8, plans: &[&ExchangePlan],
        bind: impl FnMut(usize, &DagBinder<'_>) -> Result<Vec<Node>>) -> Result<()> {
        self.prepare_bound(slot, plans, bind, ExchangeLayout::Plain)
    }

    /// Like [Self::prepare_exchange], packing stock TPC and MME lists on
    /// either side of each external node. Use [Self::register_tiled] with
    /// explicit graphs to declare ordered scratch reuse.
    pub fn prepare_tiled_exchange(&mut self, slot: u8, plans: &[&ExchangePlan],
        bind: impl FnMut(usize, &DagBinder<'_>) -> Result<Vec<Node>>) -> Result<()> {
        self.prepare_bound(slot, plans, bind, ExchangeLayout::Tiled)
    }

    fn prepare_bound(&mut self, slot: u8, plans: &[&ExchangePlan],
        mut bind: impl FnMut(usize, &DagBinder<'_>) -> Result<Vec<Node>>, layout: ExchangeLayout) -> Result<()> {
        self.prepare_exchange_reusing(slot,plans,layout,|c,binder| Ok((bind(c,binder)?,vec![])))
    }

    /// Bind each program and its ordered scratch spans together. Select
    /// [ExchangeLayout::Mixed] or [ExchangeLayout::Tiled] for the corresponding
    /// resident mixed pipeline with reuse. A train consumes one word per slot,
    /// an ordinary matrix consumes one zero word per physical descriptor.
    ///
    /// Pass the same scratch spans to [DagBinder::with_tiled_reuse]. Supply
    /// explicit edges from every previous reader to the next writer. In a
    /// serial program, a rewrite of send source k must also depend on
    /// `ExternalWait(k + 1)`. Wait k proves only the local gather. Hold the
    /// final send and both sends of a two-in-flight pair through group drain.
    /// Keep scratch disjoint from receive destinations, including unused
    /// portions. See [ExchangeGraph::reuse] for dedicated receive slots.
    pub fn prepare_exchange_reusing(&mut self, slot: u8, plans: &[&ExchangePlan], layout: ExchangeLayout,
        mut bind: impl FnMut(usize, &DagBinder<'_>) -> Result<(Vec<Node>,Vec<Span>)>) -> Result<()> {
        self.idle()?;
        if plans.len() != self.memory.len() { return Err(ExchangeError::BadModules.into()); }
        let graphs = plans.iter().enumerate().map(|(c,&plan)| {
            let (binder,data) = self.card(c)?.exchange_binder()?;
            let (nodes,reuse) = bind(c,&binder)?;
            Ok(ExchangeGraph {plan, nodes, buffers:data.to_vec(),reuse,kernels:vec![]})
        }).collect::<Result<Vec<_>>>()?;
        self.register_bound(slot, &graphs, layout)
    }

    /// Compile every card and check all leases, dependencies, schedule digests
    /// and cross-program aliases before uploading or publishing any REGISTER.
    /// Replaces an existing slot only when every card is idle.
    pub fn register(&mut self, slot: u8, graphs: &[ExchangeGraph<'_>]) -> Result<()> {
        self.register_bound(slot, graphs, ExchangeLayout::Plain)
    }

    /// Like [Self::register], using stock tiled mixed lists. Each exchange
    /// ends the current lists. Dependencies within each list use virtual SOBs.
    pub fn register_tiled(&mut self, slot: u8, graphs: &[ExchangeGraph<'_>]) -> Result<()> {
        self.register_bound(slot, graphs, ExchangeLayout::Tiled)
    }

    /// As [Self::register_tiled], leaving wide products at ordinary tile boundaries.
    pub fn register_mixed(&mut self, slot: u8, graphs: &[ExchangeGraph<'_>]) -> Result<()> {
        self.register_bound(slot,graphs,ExchangeLayout::Mixed)
    }

    fn register_bound(&mut self, slot: u8, graphs: &[ExchangeGraph<'_>], layout: ExchangeLayout) -> Result<()> {
        self.idle()?;
        let deadline = self.operation_deadline();
        let ix = usize::from(slot);
        if ix >= self.core.slots.len() { return Err(ExchangeError::BadProgramSlot {slot}.into()); }
        if graphs.len() != self.memory.len() || graphs.iter().any(|g| g.plan.modules() != self.core.topology.modules) {
            return Err(ExchangeError::BadModules.into());
        }
        let plan = graphs[0].plan;
        let fab = self.core.fabric.as_mut().unwrap();
        let mut builds = vec![];
        for (c, graph) in graphs.iter().enumerate() {
            graph.validate(c,self.memory[c])?;
            let build = fab.cards[c].dag()?.plan_exchange(graph,layout)?;
            let boundary = ProgramBoundarySpans::from_dag_nodes(
                &graph.nodes, &graph.buffers, graph.plan.inter_step_barrier())?;
            let mut boundaries = vec![boundary.clone()];
            for (i, old) in self.core.slots.iter().enumerate() {
                if let Some(old) = old.as_ref().filter(|_| i != ix) {
                    boundaries.push(old.cards[c].boundary.clone());
                }
            }
            validate_cross_step_receive_reuse(&boundaries)?;
            builds.push((build,boundary,graph.plan.schedule_digest()));
        }
        verify_matching_schedule_digests(&builds.iter().map(|p| p.2).collect::<Vec<_>>())?;
        let mut tables = vec![];
        for (port, link) in plan.ports().iter().zip(&self.core.topology.active_ports) {
            if (port.src_card,port.dst_card,port.sub_nic,port.link) !=
                (link.src_card,link.dst_card,link.sub_nic,link.link) {
                return Err(ExchangeError::BadModules.into());
            }
            if port.active_exchanges == 0 { continue; }
            let c = port.src_card;
            let hw = port.link.local_port;
            let (owner, lease, qpn) = &self.core.bindings[&(c,hw)];
            let (descs, crc) = plan.build_port_descs(c, port.dst_card, port.sub_nic)?;
            let trig = trig_base_for_lane(u32::from(port.sub_nic)).ok_or("bad lane")?;
            validate_desc_table(owner, lease, trig, &descs).map_err(|e| format!("invalid descriptor table {e:?}"))?;
            let off = table_offset(plan.card_count(),ix,link.src_table_slot)?;
            if off+SHARED_TABLE_STRIDE>fab.shared_bytes(c) {
                return Err(format!("card {c} slot {slot} table exceeds reserved shared HBM").into());
            }
            let lo = fab.shared_core_addr(c).checked_add(u32::try_from(off)?).ok_or("table overflow")?;
            let seq = next_seq(*self.core.sequences.get(&(c,hw)).unwrap_or(&0));
            let cmd = ProgCmd::register(seq, u32::from(slot), lo, port.active_exchanges, crc,
                NET_MON_BASE + u32::from(hw), trig, NIC_REGISTER_WAITER);
            cmd.validate(owner, lease, *qpn, seq).map_err(|e| format!("invalid REGISTER {e:?}"))?;
            tables.push((*port, cmd, off, serialize_descs(&descs)));
        }
        let mut cards = vec![];
        let result = (|| -> Result<Vec<PortProgram>> {
            for (c,(build,boundary,digest)) in builds.into_iter().enumerate() {
                fab.check_stop()?;
                if Instant::now() >= deadline { return Err("exchange job deadline".into()); }
                let image = fab.cards[c].dag_mut()?.stage_exchange(build)?;
                cards.push(CardProgram { image,boundary,digest });
            }
            // The new tables own their references before an old table can
            // be released, even for an identical slot replacement.
            if let Some(old) = self.core.slots[ix].take() {
                for (c,card) in old.cards.into_iter().enumerate() {
                    if let ExchangeImage::Resident(p) = card.image {
                        fab.cards[c].dag_mut()?.release(*p)?;
                    }
                }
            }
            let mut ports = vec![];
            for (port, cmd, off, table) in tables {
                fab.check_stop()?;
                if Instant::now() >= deadline { return Err("exchange job deadline".into()); }
                let c = port.src_card;
                let hw = port.link.local_port;
                fab.upload(c, fab.shared_device_va(c) + off, &table)?;
                let (arm_w, complete_w, prog_state, _) = fab.read_prog_idle_snapshot(c, hw)?;
                if prog_state != PROG_STATE_IDLE || arm_w != complete_w { return Err("REGISTER while busy".into()); }
                self.core.sequences.insert((c,hw),cmd.seq);
                fab.write_prog_cmd(c,hw,cmd)?;
                fab.publish_prog_arm(c,hw,cmd.seq)?;
                let pc = wait_port_prog_idle(fab,c,hw,cmd.seq,deadline,"REGISTER")?;
                let entry = fab.read_prog_dir_entry(c,hw,u32::from(slot))?;
                if entry != (ProgDirEntry {
                    valid: 1, prog_gen: pc.last_reg_gen, count: cmd.count, hbm_lo: cmd.hbm_lo,
                    crc32: cmd.crc32, mon_row: cmd.mon_row, trig_sob_base: cmd.trig_sob_base,
                    waiter_packed: cmd.waiter_packed,
                }) || entry.prog_gen == 0 { return Err("REGISTER directory mismatch".into()); }
                ports.push(PortProgram {port, entry, before: 0});
            }
            Ok(ports)
        })();
        let ports = match result {
            Ok(ports) => ports,
            Err(e) => return Err(self.stop_on_error(e)),
        };
        let expected_triggers = residual_triggers(plan);
        self.core.steady_clean = false;
        self.core.slots[ix] = Some(Program {cards, ports, expected_triggers, dir_verified: false});
        Ok(())
    }

    /// Launch NIC programs early and wait for all first monitor arms. The
    /// deadline includes any host delay before [Self::submit]. Only independent
    /// work outside these allocations is safe while armed.
    pub fn arm(&mut self, slot: u8) -> Result<()> {
        self.core.arm(slot)
    }

    /// Per-card publication counts in module order. Empty before the first
    /// successful run. Use these to check how far the host queued ahead.
    pub fn queue_stats(&self) -> &[ExchangeQueueStats] { &self.core.queue_stats }

    /// Structured host phase timings, per-card queue statistics, and optional
    /// device spans from the last successful [`Self::submit`] / [`Self::submit_report`]
    /// / [`Self::run`] / [`Self::run_report`]. `None` before the first successful run.
    pub fn last_report(&self) -> Option<&ExchangeRunReport> {
        self.core.last_report.as_ref()
    }

    /// Feed pre-encoded compute windows on all cards, then check the exact
    /// compute and NIC totals. The host replenishes credits on long graphs.
    /// It never signals, waits for or clears an individual exchange.
    pub fn submit(&mut self) -> Result<()> {
        self.submit_report().map(|_| ())
    }

    /// Like [`Self::submit`], returning the structured [`ExchangeRunReport`]
    /// with per-phase host timings, per-card [`ExchangeQueueStats`], and
    /// optional 50 MHz PSOC entry/exit device spans.
    pub fn submit_report(&mut self) -> Result<ExchangeRunReport> {
        self.core.submit_report()
    }

    /// Equivalent to [Self::arm] immediately followed by [Self::submit].
    pub fn run(&mut self, slot: u8) -> Result<()> {
        self.run_report(slot).map(|_| ())
    }

    /// Equivalent to [`Self::arm`] immediately followed by [`Self::submit_report`],
    /// returning the combined [`ExchangeRunReport`] (including `arm_duration`).
    pub fn run_report(&mut self, slot: u8) -> Result<ExchangeRunReport> {
        self.arm(slot)?;
        self.submit_report()
    }

    // Independent of the per-launch checks. Audit the first `slots` entries,
    // including slots which are no longer selected, while nothing is armed.
    // No other slot may hold a program.
    pub(super) fn port_snapshot(&mut self, slots: usize, generation: u32) -> Result<Vec<ProgCtrl>> {
        self.idle()?;
        self.core.active.fill(Some(CG_TARGET_UNKNOWN));
        let result = (|| {
            let fab = self.core.fabric.as_mut().unwrap();
            for c in 0..fab.card_count() {
                fab.check_async_errors(c)?;
                fab.audit_pool_monitors_idle(c)?;
                fab.cards[c].dag_mut()?.check_exchange_idle()?;
                for i in 0..g2cf_proto::network::sm2::NET_SOB_COUNT {
                    if fab.read_sob(c,i)?!=0 { return Err(format!("card {c} residual SOB {}",NET_SOB_BASE+i).into()); }
                }
            }
            let mut out = Vec::new();
            for link in &self.core.topology.active_ports {
                fab.check_stop()?;
                let (c,hw) = (link.src_card,link.link.local_port);
                let pc = fab.read_prog_ctrl(c,hw)?;
                if pc.state!=PROG_STATE_IDLE || pc.complete!=pc.arm || pc.issued!=pc.complete ||
                    pc.wqe_index>=DEFAULT_WQ_SIZE || fab.read_prog_markers(c,hw)?!=[0;8] {
                    return Err(format!("card {c} port {hw} not idle").into());
                }
                if self.core.slots.iter().skip(slots).any(Option::is_some) {
                    return Err("unexpected resident program".into());
                }
                for (id,program) in self.core.slots.iter().take(slots).enumerate() {
                    let entry = fab.read_prog_dir_entry(c,hw,id as u32)?;
                    let expected = program.as_ref().and_then(|p| p.ports.iter().find(|pp|
                        pp.port.src_card==c && pp.port.link.local_port==hw));
                    if entry.prog_gen!=generation || expected.is_none_or(|pp| pp.entry!=entry) {
                        return Err(format!("card {c} port {hw} slot {id} directory mismatch").into());
                    }
                }
                out.push(pc);
            }
            Ok(out)
        })();
        let out = result.map_err(|e| self.stop_on_error(e))?;
        self.core.active.fill(None);
        Ok(out)
    }

    fn stop_on_error(&mut self, error: Box<dyn std::error::Error>) -> Box<dyn std::error::Error> {
        self.core.stop_on_error(error)
    }

    /// Terminal abort on all cards. Never reuse a ring or expose outputs after
    /// abort. An uncertain submission or failed disarm preserves all counters.
    pub fn abort(&mut self) -> DrainState {
        self.core.abort()
    }

    /// Release QPs, SCAL and device descriptors, then compare health snapshots.
    pub fn close(mut self) -> Result<()> {
        if self.core.armed.is_some() { self.abort(); }
        disconnect(
            self.core.fabric.take().unwrap(),
            &self.health,
            self.core.failed == Some(DrainState::NotDrained),
        )
    }
}

impl Drop for ExchangeSession {
    fn drop(&mut self) {
        if self.core.fabric.is_some()
            && (self.core.armed.is_some() || self.core.active.iter().any(Option::is_some))
        {
            self.abort();
        }
        if let Some(fab) = self.core.fabric.take()
            && let Err(e) = disconnect(fab, &self.health, self.core.failed == Some(DrainState::NotDrained))
        {
            eprintln!("exchange close failed: {e}");
        }
    }
}

pub(super) mod model;
mod participant;
pub(super) mod trace;
#[cfg(test)]
mod audit_tests;

pub use participant::{
    ExchangeParticipant, RANK_CONNECT_INFO_BYTES, RANK_CONNECT_INFO_MAGIC,
    RANK_CONNECT_INFO_VERSION, RankConnectInfo,
};
