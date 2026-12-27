// SPDX-License-Identifier: MIT OR Apache-2.0
//! Card-started multi-card exchange nodes, plans, validation, and SOB/monitor
//! budgets for [`Dag`](super::Dag).
//!
//! This module is strictly offline and platform-independent: it builds
//! immutable descriptor tables (`WtdDesc`), deterministic cross-card
//! `schedule_digest` values, [`ExternalSignal`] / [`ExternalWait`] DAG nodes,
//! and static cross-step buffer-reuse checks without opening any accelerator.

mod hw_reduce;
pub use hw_reduce::HwReduction;

use crate::arena::Span;
use g2cf_proto::crypto::sha384;
use g2cf_proto::network::{
    prog::{
        PROG_ARR0_LBW, PROG_ARR1_LBW, PROG_MAX_EXCHANGES, PROG_MAX_LOCAL_SOBS,
        WAITER_COMPUTE_EDMA, WAITER_MME0, WAITER_TPC, WtdDesc, crc32c_descs, pack_waiter,
        trig_base_for_lane,
    },
    sm2::{
        NET_ARR_OFFSET, NET_MON_BASE, NET_MON_COUNT, NET_SOB_BASE, NET_SOB_COUNT, SOB_ADD_ONE,
        SOB_MAX_VAL,
    },
    topology::{HLS2_INTERNAL_MASK, HLS2_MODULES, ScaleUpLink, hls2_peer_links},
    wtd::{WTD_FLAG_ACKREQ, WTD_FLAG_LOCAL_SOB, WTD_FLAG_REMOTE_SOB, WTD_FLAG_WAIT_FENCE},
};
use std::collections::BTreeSet;
use std::fmt;

/// Default payload-size threshold (bytes per peer) below or equal to which an
/// exchange uses 1 active port (`sub_nic = k % 3`, round-robin) and above which
/// it stripes across all 3 ports (`active_lanes = 0b111`). Configurable per
/// [`ExchangePlan`].
pub const DEFAULT_STRIPE_CUTOFF_BYTES: u32 = 8192;

/// Maximum payload bytes per peer in a single exchange (`16 MiB`), supporting
/// large contiguous block transfers (including 9 MiB / 9 MB per-peer steps).
pub const MAX_EXCHANGE_BYTES: u32 = 16 << 20;

/// Maximum resident exchange programs per port in the NIC ARC directory.
pub const MAX_RESIDENT_PROGRAMS: usize = g2cf_proto::network::prog::PROG_SLOTS as usize;

/// Size (bytes) of the signal-only dummy RDMA write used for odd-`N` closing
/// exchanges (`E_close`) and for cards contributing `0` payload bytes in an
/// uneven all-to-all exchange.
pub const SIGNAL_ONLY_DUMMY_BYTES: u32 = 64;

/// Maximum consecutive wire sends without `ACKREQ | LOCAL_SOB` for default
/// `wq_size = 64` (keeps `<= 32` `LOCAL_SOB`s on 512-exchange programs, well
/// under the firmware's `NET_PROG_MAX_LOCAL_SOBS = 64` cap).
pub const DEFAULT_ACKREQ_STRIDE: u32 = 16;

/// External caller single-card SM2 SOBs reserved by other software; no compute
/// or network pool may overlap them.
pub const EXTERNAL_CALLER_SOBS: [u32; 2] = [4000, 4001];

pub use g2cf_proto::network::sm2::{
    COMPUTE_MON_BASE, COMPUTE_MON_COUNT, COMPUTE_SOB_BASE, COMPUTE_SOB_COUNT,
};

/// Designated hardware queue that executes [`ExternalWait`] on the receiving card.
///
/// This selects a compute list. The pinned NIC only raises the arrival
/// SOB and still requires the legacy zero in its REGISTER command.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExchangeWaiter {
    /// MME pair waiter (`MME CP0`, SM2 monitor row 640; wakes `MME CP1` and
    /// relays to up to 24 TPCs). The plain TPC DAG can issue independent
    /// work while the two MME queues are occupied.
    Mme0,
    /// Dedicated TPC queue waiter (reserved for future MME-overlapping waits;
    /// refused in v1).
    Tpc(u8),
    /// Opt-in compute eDMA rank 0 on SM2 row 642. Other ranks are refused.
    ComputeEdma(u8),
}

impl ExchangeWaiter {
    /// Encode the schedule digest field. NIC v1 REGISTER always uses `WAITER_MME0`.
    pub const fn pack(self) -> u32 {
        match self {
            Self::Mme0 => pack_waiter(WAITER_MME0 as u8, 0),
            Self::Tpc(idx) => pack_waiter(WAITER_TPC as u8, idx),
            Self::ComputeEdma(idx) => pack_waiter(WAITER_COMPUTE_EDMA as u8, idx),
        }
    }

    /// True if this waiter kind is supported in version 1.
    pub const fn is_supported_v1(self) -> bool {
        matches!(self, Self::Mme0 | Self::ComputeEdma(0))
    }
}

/// Typed validation and runtime errors for card-started multi-card exchanges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExchangeError {
    /// Card count outside `2..=8`.
    BadCardCount { cards: usize },
    /// Duplicate, out-of-range (`>= 8`), or mismatched HLS2 module list.
    BadModules,
    /// Exchange count exceeds `512` (`511` when odd with auto-close), or odd
    /// non-zero count supplied without a closing exchange.
    BadExchangeCount { count: usize },
    /// Non-all-to-all exchange shape (subset send/broadcast/reduce-scatter is
    /// unsupported in v1).
    NonAllToAllUnsupported,
    /// Waiter kind is not supported by the compute DAG.
    UnsupportedWaiter(ExchangeWaiter),
    /// Exchange IDs out of order, missing signal/wait pair, duplicate ID, or
    /// missing sequential `sig(k) -> wait(k) -> sig(k + 1)` dependency chain.
    ExchangeOrder { exchange_id: u16 },
    /// Invalid active lane mask, per-lane trigger bank rotation, or arrival
    /// bank parity (`arr_bank != exchange_id & 1`).
    BadExchangeBank { exchange_id: u16 },
    /// Invalid expected arrival count (`0`, `> 32,767`, or mismatch with plan).
    BadExpectedArrivals { exchange_id: u16 },
    /// Send buffer rewritten before `ExternalWait(k + 1)` (or in the tail after
    /// the final exchange of a program).
    SendBufferReuseBeforeComplete { exchange_id: u16 },
    /// Receive buffer read before `ExternalWait(k)` or missing an explicit
    /// `after` dependency path from `ExternalWait(k)`.
    ReceiveBufferReadBeforeWait { exchange_id: u16 },
    /// Receive buffer rewritten or reused before all readers finished (or
    /// before an intervening `ExternalSignal(j)` for ping-pong receive reuse).
    ReceiveBufferReuseBeforeReaders { exchange_id: u16 },
    /// Cross-step receive buffer reuse without explicit `inter_step_barrier`.
    CrossStepReceiveReuse {
        prev_program: usize,
        next_program: usize,
    },
    /// Different cards produced different `schedule_digest` values.
    ScheduleDigestMismatch { card_a: usize, card_b: usize },
    /// A card's DAG exchange nodes do not match its [`ExchangePlan`].
    DagPlanMismatch { exchange_id: u16 },
    /// Helper roles on NIC ARCs are refused in multi-card exchange sessions.
    HelperRoleRefused,
    /// Program directory slot out of range (`0..24`) or not registered.
    BadProgramSlot { slot: u8 },
    /// Program registration or unregistration attempted while a program runs.
    BusyWhileRunning,
    /// Stale `prog_gen` supplied on launch after slot re-registration.
    StaleProgramGeneration { slot: u8, expected: u32, got: u32 },
    /// Buffer span violates first-128 MiB HBM guard, alignment, or ownership.
    BadBufferSpan,
    /// NIC ADD requires exactly two cards.
    ReductionCardCount { cards: usize },
    /// Each reduction stripe must consist of aligned HBM elements.
    BadReductionStripe,
    /// Missing, incorrect or unordered local copy or readiness handshake.
    MissingReductionSeed { exchange_id: u16 },
    /// Unsupported opcode, exchange shape or scheduling mode.
    UnexpectedReduction,
}

impl fmt::Display for ExchangeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::BadCardCount { cards } => {
                write!(f, "exchange plan requires 2..=8 cards, got {cards}")
            }
            Self::BadModules => {
                f.write_str("exchange modules must be distinct HLS2 module IDs in 0..8")
            }
            Self::BadExchangeCount { count } => write!(
                f,
                "invalid exchange count {count} (must be 0 or even 2..={PROG_MAX_EXCHANGES}; odd user N requires closing exchange E_close)"
            ),
            Self::NonAllToAllUnsupported => f.write_str(
                "non-all-to-all exchange shapes (subset send, broadcast, reduce-scatter) are unsupported in v1",
            ),
            Self::UnsupportedWaiter(w) => write!(
                f,
                "unsupported external exchange waiter {w:?} in v1 (expected Mme0 or ComputeEdma(0))"
            ),
            Self::ExchangeOrder { exchange_id } => write!(
                f,
                "exchange {exchange_id} is out of order, duplicated, unpaired, or missing sequential sig(k)->wait(k)->sig(k+1) edges"
            ),
            Self::BadExchangeBank { exchange_id } => write!(
                f,
                "exchange {exchange_id} has invalid active_lanes, per-lane trig_banks rotation, or arr_bank parity"
            ),
            Self::BadExpectedArrivals { exchange_id } => write!(
                f,
                "exchange {exchange_id} has invalid expected_arrivals count"
            ),
            Self::SendBufferReuseBeforeComplete { exchange_id } => write!(
                f,
                "send buffer of exchange {exchange_id} is rewritten before ExternalWait({}) completes (or after the final exchange)",
                exchange_id.saturating_add(1)
            ),
            Self::ReceiveBufferReadBeforeWait { exchange_id } => write!(
                f,
                "receive buffer of exchange {exchange_id} is read before ExternalWait({exchange_id}) or lacks an after edge from it"
            ),
            Self::ReceiveBufferReuseBeforeReaders { exchange_id } => write!(
                f,
                "receive buffer of exchange {exchange_id} is rewritten or reused before its readers complete and precede the next wait/signal"
            ),
            Self::CrossStepReceiveReuse {
                prev_program,
                next_program,
            } => write!(
                f,
                "cross-step receive buffer reuse between program {prev_program} and program {next_program} refused by default (set inter_step_barrier = true explicitly to allow)"
            ),
            Self::ScheduleDigestMismatch { card_a, card_b } => write!(
                f,
                "exchange schedule_digest mismatch between card {card_a} and card {card_b}"
            ),
            Self::DagPlanMismatch { exchange_id } => write!(
                f,
                "DAG external node for exchange {exchange_id} does not match the ExchangePlan"
            ),
            Self::HelperRoleRefused => f.write_str(
                "helper roles on NIC ARCs are refused while a multi-card exchange session is active",
            ),
            Self::BadProgramSlot { slot } => write!(
                f,
                "exchange program slot {slot} is out of range (0..{MAX_RESIDENT_PROGRAMS}) or unregistered"
            ),
            Self::BusyWhileRunning => f.write_str(
                "cannot register, re-register, or unregister an exchange program while any program is running",
            ),
            Self::StaleProgramGeneration {
                slot,
                expected,
                got,
            } => write!(
                f,
                "stale launch generation for program slot {slot}: expected gen={expected}, got gen={got}"
            ),
            Self::BadBufferSpan => {
                f.write_str("exchange buffer span fails alignment, ownership, or first-128 MiB HBM guard")
            }
            Self::ReductionCardCount { cards } => write!(
                f, "NIC ADD requires exactly two cards, got {cards}"
            ),
            Self::BadReductionStripe => f.write_str(
                "NIC ADD requires aligned HBM addresses and whole elements in every stripe",
            ),
            Self::MissingReductionSeed { exchange_id } => write!(
                f, "exchange {exchange_id} requires a typed send-to-output copy before signaling readiness and peer readiness before ADD"
            ),
            Self::UnexpectedReduction => f.write_str(
                "only two-card FP32/BF16 ADD after a sequential readiness exchange is supported",
            ),
        }
    }
}

impl std::error::Error for ExchangeError {}

/// DAG operation that raises the per-lane SM2 trigger SOBs for exchange `k`
/// after all of its `after` predecessors have completed and committed their
/// writes to memory.
///
/// Lowers to paired static MME commands. After all producers complete,
/// CP0 raises each active lane once. Adjacent commands can share a page.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternalSignal {
    /// Zero-based exchange index inside the bound exchange program (`0..512`).
    pub exchange_id: u16,
    /// Non-empty 3-bit mask of active scale-up sub-NIC lanes (`1..=7`).
    pub active_lanes: u8,
    /// Per-lane rotating trigger bank `a(lane) % 3` (`0..=2` for active lanes,
    /// `0` for inactive lanes).
    pub trig_banks: [u8; 3],
    /// Local send buffer spans read by the NICs during this exchange. Empty
    /// only for signal-only closing exchanges (`E_close`) or 0-byte card shards.
    pub reads: Vec<Span>,
    /// Optional 128-byte aligned HBM span (`>= 8 B`) inside `buffers` to record
    /// a 50 MHz PSOC start timestamp immediately before raising `trig`.
    pub timestamp: Option<Span>,
}

impl ExternalSignal {
    /// Construct an [`ExternalSignal`] with no diagnostic timestamp.
    pub fn new(exchange_id: u16, active_lanes: u8, trig_banks: [u8; 3], reads: Vec<Span>) -> Self {
        Self {
            exchange_id,
            active_lanes,
            trig_banks,
            reads,
            timestamp: None,
        }
    }

    /// Attach a checked HBM span (inside `buffers`, 128-byte aligned, `>= 8 B`)
    /// for 50 MHz PSOC start-timestamp capture on `MME CP0`.
    pub fn with_timestamp(mut self, ts: Span) -> Self {
        self.timestamp = Some(ts);
        self
    }
}

/// DAG operation that holds only its dependants until all peer arrivals for
/// exchange `k` have landed on `arr[k & 1]`.
///
/// For [`ExchangeWaiter::Mme0`], `MME CP0` arms its private SM2 monitor row
/// `640` watching `arr[k & 1] >= expected_arrivals`, stalls on `CP_FENCE3`,
/// subtracts `expected_arrivals` via signed 16-bit two's-complement addition
/// (preserving any surplus arrival for wrong-count detection), clears the
/// previous exchange's active trigger banks (for `k >= 1`), and wakes
/// `MME CP1`. Downstream MME consumers follow directly behind the MME list
/// fence; downstream TPC consumers hold on a 24-rank `CP_FENCE3` relay;
/// downstream compute eDMA consumers hold all 5 ranks on their private SM2
/// monitors (`642..=646`).
///
/// With [`ExchangeWaiter::ComputeEdma`] rank zero, row 642 performs the
/// arrival wait and SOB 515 releases the other four ranks. Readers use
/// the same five-rank SOB 514 threshold as for a compute copy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternalWait {
    /// Matching zero-based exchange index (`0..512`).
    pub exchange_id: u16,
    /// Alternating arrival bank (`exchange_id & 1`: `0` -> SM2 SOB 801,
    /// `1` -> SM2 SOB 802).
    pub arr_bank: u8,
    /// Exact total expected remote SOB increments (`1..=0x7fff`).
    pub expected_arrivals: u16,
    /// Designated waiter queue.
    pub waiter: ExchangeWaiter,
    /// Local receive buffer spans populated by remote peers during this
    /// exchange. Every compute reader must depend on this node via `after`.
    pub writes: Vec<Span>,
    /// Optional 128-byte aligned HBM span (`>= 8 B`) inside `buffers` to record
    /// a 50 MHz PSOC release timestamp immediately after `CP_FENCE3` unblocks.
    pub timestamp: Option<Span>,
}

impl ExternalWait {
    /// Construct an [`ExternalWait`] with no diagnostic timestamp.
    pub fn new(
        exchange_id: u16,
        arr_bank: u8,
        expected_arrivals: u16,
        waiter: ExchangeWaiter,
        writes: Vec<Span>,
    ) -> Self {
        Self {
            exchange_id,
            arr_bank,
            expected_arrivals,
            waiter,
            writes,
            timestamp: None,
        }
    }

    /// Attach a checked HBM span (inside `buffers`, 128-byte aligned, `>= 8 B`)
    /// for 50 MHz PSOC release-timestamp capture on the selected compute queue.
    pub fn with_timestamp(mut self, ts: Span) -> Self {
        self.timestamp = Some(ts);
        self
    }
}

/// Complete SM2 SOB and monitor budget for one compiled [`ExchangePlan`].
///
/// Proves statically that up to 512 exchanges stay strictly within the frozen
/// pools, collide with neither compute pools (`512..=519`, `640..=663`) nor
/// external caller SOBs (`4000`, `4001`), and never approach the 15-bit SOB
/// overflow limit (`32,767`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SobBudget {
    /// Number of participating cards (`2..=8`).
    pub cards: usize,
    /// Total exchanges executed on wire including any auto-appended `E_close`
    /// (`0` or even `2..=512`).
    pub total_exchanges: u32,
    /// Compute SOBs reserved (`g2cf_sos`: `512..=519`, count `8`).
    pub compute_sob_range: (u32, u32),
    /// Compute monitors reserved (`g2cf_monitors`: `640..=663`, count `24`).
    pub compute_mon_range: (u32, u32),
    /// Network SOBs reserved (`g2cf_net_sos`: `768..=831`, count `64`).
    pub net_sob_range: (u32, u32),
    /// Network monitors reserved (`g2cf_net_monitors`: `768..=815`, count `48`).
    pub net_mon_range: (u32, u32),
    /// Maximum compute monitors used simultaneously (`2` for MME/TPC, `7` with eDMA).
    pub compute_monitors_used: u32,
    /// Network monitors used per card (`3 * (cards - 1)` max, constant across 1..=512 exchanges).
    pub net_monitors_per_card: u32,
    /// Maximum live value of `arr[0..=1]` (`<= 3 * (cards - 1) <= 21`).
    pub max_arr_sob_value: u32,
    /// Maximum live value of any `trig[lane][bank]` (`1`).
    pub max_trig_sob_value: u32,
    /// Maximum `local_ack_sob` value per port in one program run (`<= 32 <= 64`).
    pub max_local_ack_sob_value: u32,
    /// Maximum admitted MME SOB value, including static exchanges (four increments per pair) and matrix results.
    pub max_compute_mme_sob_value: u32,
    /// Worst-case compute TPC SOB (`513`) value admitted by the compiler (24 per dispatch).
    pub max_compute_tpc_sob_value: u32,
    /// Worst-case compute eDMA SOB (`514`) value with a producer, waiter and reader per exchange (`<= 7,680`).
    pub max_compute_edma_sob_value: u32,
}

impl SobBudget {
    /// Verify disjointness against compute pools and external caller SOBs
    /// (`4000`, `4001`) and confirm every peak value stays strictly inside
    /// `0..=32,767`.
    pub const fn is_valid(&self) -> bool {
        const fn disjoint_ranges(a: (u32, u32), b: (u32, u32)) -> bool {
            a.1 < b.0 || b.1 < a.0
        }
        const fn contains(r: (u32, u32), id: u32) -> bool {
            id >= r.0 && id <= r.1
        }
        if self.cards < 2 || self.cards > HLS2_MODULES
            || self.total_exchanges > PROG_MAX_EXCHANGES || !self.total_exchanges.is_multiple_of(2) {
            return false;
        }
        let links = 3 * (self.cards as u32 - 1);
        disjoint_ranges(self.compute_sob_range, self.net_sob_range)
            && disjoint_ranges(self.compute_mon_range, self.net_mon_range)
            && !contains(self.compute_sob_range, EXTERNAL_CALLER_SOBS[0])
            && !contains(self.compute_sob_range, EXTERNAL_CALLER_SOBS[1])
            && !contains(self.net_sob_range, EXTERNAL_CALLER_SOBS[0])
            && !contains(self.net_sob_range, EXTERNAL_CALLER_SOBS[1])
            && self.compute_monitors_used <= COMPUTE_MON_COUNT
            && self.net_monitors_per_card <= NET_MON_COUNT
            && self.net_monitors_per_card <= links
            && self.max_arr_sob_value <= self.net_monitors_per_card
            && self.max_trig_sob_value <= 1
            && self.max_local_ack_sob_value <= self.total_exchanges.div_ceil(DEFAULT_ACKREQ_STRIDE)
            // Even a second full program added to a disposal release fits.
            && 2 * self.total_exchanges * self.max_arr_sob_value <= SOB_MAX_VAL
            && self.max_local_ack_sob_value <= PROG_MAX_LOCAL_SOBS
            && self.max_compute_mme_sob_value <= SOB_MAX_VAL
            && self.max_compute_tpc_sob_value <= SOB_MAX_VAL
            && self.max_compute_edma_sob_value <= SOB_MAX_VAL
    }
}

/// One directed point-to-point transfer (`src_card -> dst_card`) inside an
/// [`ExchangeStepSpec::send_recv`] step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectedTransfer {
    /// Sending card index in `0..cards`.
    pub src_card: usize,
    /// Receiving card index in `0..cards` (must differ from `src_card`).
    pub dst_card: usize,
    /// Source span on `src_card`.
    pub send_span: Span,
    /// Destination span on `dst_card` (must equal `send_span.bytes()`).
    pub recv_span: Span,
}

/// Caller specification for one collective exchange step inside an [`ExchangePlan`].
///
/// Supports both single-source-per-card patterns (`all_gather`,
/// `all_gather_uneven`, `all_reduce_gather`, `broadcast` via `send_spans`) and
/// per-`(src, dst)` directed patterns (`send_recv`, `reduce_scatter` via
/// `send_matrix`). Any inactive `(src -> dst)` edge emits a 64-byte
/// signal-only dummy write (`dummy_tx` -> `dummy_rx`) on the step's active
/// lanes so Theorem 1's lockstep bank rotation and `expected_arrivals` hold
/// without firmware changes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExchangeStepSpec {
    /// Per-card local send buffer span (`len == cards`) for broadcast /
    /// all-gather steps (`send_matrix == None`). `None` means this card sends
    /// 0 payload bytes in this step (emitting 64 B signal-only dummy writes).
    pub send_spans: Vec<Option<Span>>,
    /// Optional per-`(src, dst)` directed send matrix (`send_matrix[src][dst]`)
    /// for `send_recv` and `reduce_scatter` steps. When `Some`, `send_spans`
    /// must be all `None`, diagonals must be `None`, and each `(src, dst)`
    /// entry must match `recv_spans[dst][src]` in presence and byte length.
    pub send_matrix: Option<Vec<Vec<Option<Span>>>>,
    /// Per-receiver, per-sender destination span (`recv_spans[dst][src]`).
    /// Must be `Some(span)` with `span.bytes() == send.bytes()` whenever
    /// `src != dst` and `(src -> dst)` carries payload; must be `None` for
    /// `src == dst` or inactive edges.
    pub recv_spans: Vec<Vec<Option<Span>>>,
    /// Optional explicit 3-bit active lane mask (`1..=7`). When `None`, derived
    /// automatically from `max_bytes > stripe_cutoff_bytes` (`0b111` for 3-port
    /// striping, or `1 << (step_idx % 3)` for 1-port round-robin).
    pub active_lanes: Option<u8>,
    /// Designated waiter queue (default [`ExchangeWaiter::Mme0`]).
    pub waiter: ExchangeWaiter,
    /// NIC reduction opcode (`0` = plain bit-exact write, the only allowed
    /// default). Any non-zero value is refused unless explicitly constructed
    /// with opt-in reduction (never default).
    pub reduction: u32,
}

impl ExchangeStepSpec {
    /// Build a uniform all-gather step where every card `c` sends `send_spans[c]`
    /// of identical size to every peer `dst != c`, landing at
    /// `recv_spans[dst][c]`.
    ///
    /// Use this for both AllGather and bit-exact AllReduce (gather peer shards
    /// into distinct receive spans, then follow [`ExternalWait`] with a
    /// compute reduction node in fixed card order `0, 1, ..., C - 1`).
    pub fn all_gather(send_spans: Vec<Span>, recv_spans: Vec<Vec<Option<Span>>>) -> Self {
        Self {
            send_spans: send_spans.into_iter().map(Some).collect(),
            send_matrix: None,
            recv_spans,
            active_lanes: None,
            waiter: ExchangeWaiter::Mme0,
            reduction: 0,
        }
    }

    /// Build an uneven all-gather step where one or more cards may contribute
    /// `0` payload bytes (`None` in `send_spans[c]`).
    pub fn all_gather_uneven(
        send_spans: Vec<Option<Span>>,
        recv_spans: Vec<Vec<Option<Span>>>,
    ) -> Self {
        Self {
            send_spans,
            send_matrix: None,
            recv_spans,
            active_lanes: None,
            waiter: ExchangeWaiter::Mme0,
            reduction: 0,
        }
    }

    /// Alias for [`Self::all_gather`], documenting the required bit-exact
    /// gather-then-fixed-order-compute AllReduce pattern (never NIC sum on
    /// arrival by default).
    pub fn all_reduce_gather(send_spans: Vec<Span>, recv_spans: Vec<Vec<Option<Span>>>) -> Self {
        Self::all_gather(send_spans, recv_spans)
    }

    /// Build a broadcast step where `root` sends `send_span` to every peer
    /// `dst != root`, landing at `recv_spans[dst]` (`recv_spans[root]` must be
    /// `None`). Every non-root card emits 64-byte signal-only dummy writes on
    /// active lanes so `expected_arrivals` and bank rotation remain invariant.
    pub fn broadcast(
        cards: usize,
        root: usize,
        send_span: Span,
        recv_spans: Vec<Option<Span>>,
    ) -> Result<Self, ExchangeError> {
        if !(2..=HLS2_MODULES).contains(&cards) {
            return Err(ExchangeError::BadCardCount { cards });
        }
        if root >= cards {
            return Err(ExchangeError::BadModules);
        }
        if recv_spans.len() != cards || recv_spans[root].is_some() {
            return Err(ExchangeError::BadBufferSpan);
        }
        let mut send_vec = vec![None; cards];
        send_vec[root] = Some(send_span);
        let mut recv_matrix = vec![vec![None; cards]; cards];
        for (dst, slot) in recv_spans.into_iter().enumerate() {
            if dst == root {
                continue;
            }
            let Some(rx) = slot else {
                return Err(ExchangeError::BadBufferSpan);
            };
            if rx.bytes() != send_span.bytes() {
                return Err(ExchangeError::BadBufferSpan);
            }
            recv_matrix[dst][root] = Some(rx);
        }
        Ok(Self {
            send_spans: send_vec,
            send_matrix: None,
            recv_spans: recv_matrix,
            active_lanes: None,
            waiter: ExchangeWaiter::Mme0,
            reduction: 0,
        })
    }

    /// Build a directed point-to-point / subset / ring / pairwise step from
    /// explicit [`DirectedTransfer`] edges `(src -> dst, send_span, recv_span)`.
    ///
    /// Refuses out-of-range card indices, self-sends (`src == dst`), duplicate
    /// directed edges, and mismatched edge lengths. Inactive `(src -> dst)`
    /// edges emit 64-byte signal-only dummy writes on active lanes.
    pub fn send_recv(
        cards: usize,
        transfers: &[DirectedTransfer],
    ) -> Result<Self, ExchangeError> {
        if !(2..=HLS2_MODULES).contains(&cards) {
            return Err(ExchangeError::BadCardCount { cards });
        }
        let mut send_matrix = vec![vec![None; cards]; cards];
        let mut recv_spans = vec![vec![None; cards]; cards];
        for &t in transfers {
            if t.src_card >= cards || t.dst_card >= cards || t.src_card == t.dst_card {
                return Err(ExchangeError::BadModules);
            }
            if send_matrix[t.src_card][t.dst_card].is_some()
                || t.send_span.bytes() != t.recv_span.bytes()
            {
                return Err(ExchangeError::BadBufferSpan);
            }
            send_matrix[t.src_card][t.dst_card] = Some(t.send_span);
            recv_spans[t.dst_card][t.src_card] = Some(t.recv_span);
        }
        Ok(Self {
            send_spans: vec![None; cards],
            send_matrix: Some(send_matrix),
            recv_spans,
            active_lanes: None,
            waiter: ExchangeWaiter::Mme0,
            reduction: 0,
        })
    }

    /// Build a directed step directly from caller-supplied `send_matrix[src][dst]`
    /// and `recv_spans[dst][src]` matrices (validated by [`ExchangePlan::build`]).
    pub fn send_recv_matrix(
        send_matrix: Vec<Vec<Option<Span>>>,
        recv_spans: Vec<Vec<Option<Span>>>,
    ) -> Self {
        let cards = send_matrix.len();
        Self {
            send_spans: vec![None; cards],
            send_matrix: Some(send_matrix),
            recv_spans,
            active_lanes: None,
            waiter: ExchangeWaiter::Mme0,
            reduction: 0,
        }
    }

    /// Build a reduce-scatter exchange step where each card `src` sends a
    /// distinct per-destination shard `send_shards[src][dst]` to every peer
    /// `dst != src`, landing at `recv_shards[dst][src]` (distinct from `dst`'s
    /// own local shard).
    ///
    /// Diagonal entries `(c, c)` must be `None`. All off-diagonal shards must
    /// be present, equal in byte length, and mutually disjoint on every card.
    /// Follow [`ExternalWait`] with a fixed-order compute reduction over
    /// `[recv(0), ..., local(c), ..., recv(C-1)]` in card order `0..C-1` so
    /// FP32 and BF16 sums match single-card order bit for bit.
    pub fn reduce_scatter(
        send_shards: Vec<Vec<Option<Span>>>,
        recv_shards: Vec<Vec<Option<Span>>>,
    ) -> Result<Self, ExchangeError> {
        let cards = send_shards.len();
        if !(2..=HLS2_MODULES).contains(&cards) {
            return Err(ExchangeError::BadCardCount { cards });
        }
        if recv_shards.len() != cards
            || send_shards.iter().any(|r| r.len() != cards)
            || recv_shards.iter().any(|r| r.len() != cards)
        {
            return Err(ExchangeError::BadBufferSpan);
        }
        let mut expected_bytes: Option<u64> = None;
        for src in 0..cards {
            if send_shards[src][src].is_some() || recv_shards[src][src].is_some() {
                return Err(ExchangeError::BadBufferSpan);
            }
            let mut outgoing = Vec::with_capacity(cards - 1);
            for (dst, dst_recvs) in recv_shards.iter().enumerate().take(cards) {
                if dst == src {
                    continue;
                }
                let (Some(tx), Some(rx)) = (send_shards[src][dst], dst_recvs[src]) else {
                    return Err(ExchangeError::BadBufferSpan);
                };
                if tx.bytes() != rx.bytes() {
                    return Err(ExchangeError::BadBufferSpan);
                }
                if let Some(prev) = expected_bytes {
                    if tx.bytes() != prev {
                        return Err(ExchangeError::BadBufferSpan);
                    }
                } else {
                    expected_bytes = Some(tx.bytes());
                }
                outgoing.push(tx);
            }
            if !Span::disjoint(&outgoing) {
                return Err(ExchangeError::BadBufferSpan);
            }
        }
        Ok(Self {
            send_spans: vec![None; cards],
            send_matrix: Some(send_shards),
            recv_spans: recv_shards,
            active_lanes: None,
            waiter: ExchangeWaiter::Mme0,
            reduction: 0,
        })
    }

    /// Override the waiter queue.
    pub fn with_waiter(mut self, waiter: ExchangeWaiter) -> Self {
        self.waiter = waiter;
        self
    }

    /// Override the active 3-bit sub-NIC lane mask (`1..=7`).
    pub fn with_active_lanes(mut self, mask: u8) -> Self {
        self.active_lanes = Some(mask);
        self
    }
}

/// Resolved internal representation of one exchange step (user step or
/// auto-appended odd-`N` closing exchange `E_close`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedExchange {
    pub exchange_id: u16,
    pub is_closing: bool,
    /// Zero for ordinary writes and signal-only steps.
    pub reduction: u32,
    pub active_lanes: u8,
    pub trig_banks: [u8; 3],
    pub arr_bank: u8,
    pub expected_arrivals: u16,
    pub waiter: ExchangeWaiter,
    pub send_spans: Vec<Option<Span>>,
    pub send_matrix: Option<Vec<Vec<Option<Span>>>>,
    pub recv_spans: Vec<Vec<Option<Span>>>,
}

impl PlannedExchange {
    /// Return the source span sent on directed edge `(src_card -> dst_card)`,
    /// or `None` when that edge sends a 64-byte signal-only dummy write.
    pub fn send_span_for(&self, src_card: usize, dst_card: usize) -> Option<Span> {
        if src_card == dst_card {
            return None;
        }
        if let Some(ref matrix) = self.send_matrix {
            matrix
                .get(src_card)
                .and_then(|row| row.get(dst_card))
                .copied()
                .flatten()
        } else {
            self.send_spans.get(src_card).copied().flatten()
        }
    }

    /// Return all distinct source spans read by `card` during this step in
    /// deterministic order.
    pub fn card_send_spans(&self, card: usize) -> Vec<Span> {
        if let Some(ref matrix) = self.send_matrix {
            let mut out = Vec::new();
            if let Some(row) = matrix.get(card) {
                for sp in row.iter().flatten() {
                    if !out.contains(sp) {
                        out.push(*sp);
                    }
                }
            }
            out
        } else {
            self.send_spans
                .get(card)
                .copied()
                .flatten()
                .into_iter()
                .collect()
        }
    }

    /// Return all destination spans written on `card` during this step in
    /// sender card order.
    pub fn card_recv_spans(&self, card: usize) -> Vec<Span> {
        self.recv_spans
            .get(card)
            .map(|row| row.iter().filter_map(|o| *o).collect())
            .unwrap_or_default()
    }
}

/// One directed scale-up port in an [`ExchangePlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanPort {
    pub src_card: usize,
    pub dst_card: usize,
    pub sub_nic: u8,
    pub link: ScaleUpLink,
    /// Number of active exchanges emitted on this port in this program (`0..=512`).
    pub active_exchanges: u32,
    /// Expected `local_ack_sob` count for this port in one program run (`<= 64`).
    pub expected_local_acks: u32,
}

/// Checked, immutable multi-card exchange plan for one program (0 to 512
/// exchanges, 2 to 8 cards).
///
/// Builds:
/// - exact [`ExternalSignal`] and [`ExternalWait`] DAG nodes per card,
/// - exact per-port `nic-up-prog` [`WtdDesc`] tables and Castagnoli CRC-32C,
/// - deterministic 64-bit `schedule_digest` checked across all cards before
///   launch,
/// - automatic signal-only closing exchange `E_close` for odd user exchange
///   counts `N >= 1` (enforcing Theorem 1's even-`M` program-boundary rule),
/// - static [`SobBudget`] proving zero pool overlap and zero 15-bit overflow.
#[derive(Clone, Debug)]
pub struct ExchangePlan {
    modules: Vec<u8>,
    user_steps: usize,
    has_closing_exchange: bool,
    stripe_cutoff_bytes: u32,
    ackreq_stride: u32,
    /// Dedicated 64 B immutable dummy source span per card (for `E_close` / 0-byte shards).
    dummy_tx: Vec<Span>,
    /// Dedicated sink per card, with a private line per peer, lane and bank.
    dummy_rx: Vec<Span>,
    steps: Vec<PlannedExchange>,
    ports: Vec<PlanPort>,
    schedule_digest: u64,
    inter_step_barrier: bool,
    two_in_flight: bool,
}

/// Split `bytes` across `n_parts` (`1..=3`) non-empty stripes (matching
/// `collectives::plan_stripes` with `align = 1` so unaligned tails work).
fn split_stripes(bytes: u32, n_parts: u32) -> Result<Vec<(u32, u32)>, ExchangeError> {
    if bytes == 0 || n_parts == 0 || n_parts > 3 {
        return Err(ExchangeError::BadBufferSpan);
    }
    if n_parts == 1 {
        return Ok(vec![(0, bytes)]);
    }
    if bytes < n_parts {
        return Err(ExchangeError::BadBufferSpan);
    }
    let base = bytes / n_parts;
    let rem = bytes % n_parts;
    let mut out = Vec::with_capacity(n_parts as usize);
    let mut off = 0u32;
    for i in 0..n_parts {
        let len = base + u32::from(i < rem);
        out.push((off, len));
        off += len;
    }
    Ok(out)
}

fn check_card_span(span: Span) -> Result<(), ExchangeError> {
    let addr = span.address();
    let len = u32::try_from(span.bytes()).map_err(|_| ExchangeError::BadBufferSpan)?;
    if len == 0 {
        return Err(ExchangeError::BadBufferSpan);
    }
    let hbm_ok = g2cf_proto::network::wtd::safe_hbm_pool(addr as u32, (addr >> 32) as u32, len);
    let sram_ok = g2cf_proto::network::wtd::safe_sram_pool(addr as u32, len)
        && (addr >> 32) == 0x1000_ffff;
    if !hbm_ok && !sram_ok {
        return Err(ExchangeError::BadBufferSpan);
    }
    Ok(())
}

impl ExchangePlan {
    /// Distinct 64-byte sink per incoming port and arrival bank.
    pub const fn dummy_sink_bytes(cards: usize) -> u64 {
        2 * 3 * SIGNAL_ONLY_DUMMY_BYTES as u64 * cards.saturating_sub(1) as u64
    }

    /// The two reserved areas must be disjoint from application data and code.
    pub fn scratch(&self, card: usize) -> Option<[Span; 2]> {
        Some([*self.dummy_tx.get(card)?, *self.dummy_rx.get(card)?])
    }

    /// Build a checked multi-card [`ExchangePlan`] for `modules` (`2..=8`
    /// distinct HLS2 module IDs), `user_steps` (`0..=512`, or `0..=511` when
    /// odd because an automatic signal-only closing exchange `E_close` is
    /// appended to enforce even `M`). Reserve a private 64-byte dummy source
    /// and [Self::dummy_sink_bytes] of private sink per card for empty shards.
    pub fn build(
        modules: &[u8],
        user_steps: &[ExchangeStepSpec],
        dummy_tx: &[Span],
        dummy_rx: &[Span],
        stripe_cutoff_bytes: u32,
    ) -> Result<Self, ExchangeError> {
        let n_cards = modules.len();
        if !(2..=HLS2_MODULES).contains(&n_cards) {
            return Err(ExchangeError::BadCardCount { cards: n_cards });
        }
        if n_cards != 2 && user_steps.iter().any(|s| s.reduction != 0) {
            return Err(ExchangeError::ReductionCardCount { cards: n_cards });
        }
        let mut uniq = BTreeSet::new();
        for &m in modules {
            if usize::from(m) >= HLS2_MODULES || !uniq.insert(m) {
                return Err(ExchangeError::BadModules);
            }
        }
        if dummy_tx.len() != n_cards || dummy_rx.len() != n_cards {
            return Err(ExchangeError::BadBufferSpan);
        }
        for c in 0..n_cards {
            if dummy_tx[c].bytes() < u64::from(SIGNAL_ONLY_DUMMY_BYTES)
                || dummy_rx[c].bytes() < Self::dummy_sink_bytes(n_cards)
                || dummy_tx[c].overlaps(dummy_rx[c])
            {
                return Err(ExchangeError::BadBufferSpan);
            }
            check_card_span(dummy_tx[c])?;
            check_card_span(dummy_rx[c])?;
        }

        let need_close = !user_steps.is_empty() && (user_steps.len() & 1) == 1;
        let total_steps = user_steps.len() + usize::from(need_close);
        if total_steps > PROG_MAX_EXCHANGES as usize {
            return Err(ExchangeError::BadExchangeCount { count: total_steps });
        }

        let mut lane_active_counts = [0u32; 3];
        let mut planned = Vec::with_capacity(total_steps);

        for (k, spec) in user_steps.iter().enumerate() {
            let exch_id = k as u16;
            if !spec.waiter.is_supported_v1() {
                return Err(ExchangeError::UnsupportedWaiter(spec.waiter));
            }
            if spec.reduction != 0
                && (!matches!(spec.reduction, g2cf_proto::network::wtd::RED_FP32_ADD
                    | g2cf_proto::network::wtd::RED_BF16_ADD)
                    || k == 0
                    || user_steps[k - 1].send_matrix.is_some()
                    || user_steps[k - 1].send_spans.iter().any(Option::is_some))
            {
                return Err(ExchangeError::UnexpectedReduction);
            }
            let mut max_bytes = 0u32;
            let mut active_tx_lengths: Vec<u32> = Vec::new();
            if let Some(ref send_matrix) = spec.send_matrix {
                if spec.send_spans.len() != n_cards
                    || spec.send_spans.iter().any(Option::is_some)
                    || send_matrix.len() != n_cards
                    || send_matrix.iter().any(|row| row.len() != n_cards)
                    || spec.recv_spans.len() != n_cards
                    || spec.recv_spans.iter().any(|row| row.len() != n_cards)
                {
                    return Err(ExchangeError::BadBufferSpan);
                }
                for src in 0..n_cards {
                    if send_matrix[src][src].is_some() || spec.recv_spans[src][src].is_some() {
                        return Err(ExchangeError::BadBufferSpan);
                    }
                    for (dst, dst_recvs) in spec.recv_spans.iter().enumerate().take(n_cards) {
                        if dst == src {
                            continue;
                        }
                        match (send_matrix[src][dst], dst_recvs[src]) {
                            (Some(s), Some(r)) => {
                                check_card_span(s)?;
                                check_card_span(r)?;
                                let len = u32::try_from(s.bytes())
                                    .map_err(|_| ExchangeError::BadBufferSpan)?;
                                if len > MAX_EXCHANGE_BYTES || r.bytes() != s.bytes() {
                                    return Err(ExchangeError::BadBufferSpan);
                                }
                                max_bytes = max_bytes.max(len);
                                active_tx_lengths.push(len);
                            }
                            (None, None) => {}
                            (Some(_), None) | (None, Some(_)) => {
                                return Err(ExchangeError::BadBufferSpan);
                            }
                        }
                    }
                }
                // Per-card disjointness: concurrent receives and dummies must be pairwise
                // disjoint, no send may overlap any receive or dummy, and distinct sends
                // from one card may not partially overlap.
                for card in 0..n_cards {
                    let mut rx_and_dummies: Vec<Span> = spec.recv_spans[card]
                        .iter()
                        .filter_map(|o| *o)
                        .collect();
                    rx_and_dummies.push(dummy_tx[card]);
                    rx_and_dummies.push(dummy_rx[card]);
                    if !Span::disjoint(&rx_and_dummies) {
                        return Err(ExchangeError::BadBufferSpan);
                    }
                    let tx_list: Vec<Span> = send_matrix[card]
                        .iter()
                        .filter_map(|o| *o)
                        .collect();
                    for (i, &tx) in tx_list.iter().enumerate() {
                        if rx_and_dummies.iter().any(|rx| tx.overlaps(*rx)) {
                            return Err(ExchangeError::BadBufferSpan);
                        }
                        for &other in &tx_list[i + 1..] {
                            if tx != other && tx.overlaps(other) {
                                return Err(ExchangeError::BadBufferSpan);
                            }
                        }
                    }
                }
            } else {
                if spec.send_spans.len() != n_cards
                    || spec.recv_spans.len() != n_cards
                    || spec.recv_spans.iter().any(|row| row.len() != n_cards)
                {
                    return Err(ExchangeError::NonAllToAllUnsupported);
                }
                for src in 0..n_cards {
                    if spec.recv_spans[src][src].is_some() {
                        return Err(ExchangeError::NonAllToAllUnsupported);
                    }
                    match spec.send_spans[src] {
                        Some(s) => {
                            check_card_span(s)?;
                            let len = u32::try_from(s.bytes())
                                .map_err(|_| ExchangeError::BadBufferSpan)?;
                            if len > MAX_EXCHANGE_BYTES {
                                return Err(ExchangeError::BadBufferSpan);
                            }
                            max_bytes = max_bytes.max(len);
                            active_tx_lengths.push(len);
                            for (dst, dst_recvs) in spec.recv_spans.iter().enumerate().take(n_cards) {
                                if dst == src {
                                    continue;
                                }
                                let Some(r) = dst_recvs[src] else {
                                    // Every peer must receive from every active sender (all-to-all).
                                    return Err(ExchangeError::NonAllToAllUnsupported);
                                };
                                check_card_span(r)?;
                                if r.bytes() != s.bytes() {
                                    return Err(ExchangeError::BadBufferSpan);
                                }
                            }
                        }
                        None => {
                            // 0-byte shard from `src`: every peer must have None for `recv[dst][src]`.
                            for dst_recvs in spec.recv_spans.iter().take(n_cards) {
                                if dst_recvs[src].is_some() {
                                    return Err(ExchangeError::BadBufferSpan);
                                }
                            }
                        }
                    }
                }
                // Disjoint receive spans per receiver card so concurrent peers never overlap.
                for dst in 0..n_cards {
                    let mut rx_list: Vec<Span> = spec.recv_spans[dst]
                        .iter()
                        .filter_map(|o| *o)
                        .collect();
                    rx_list.extend(spec.send_spans[dst]);
                    rx_list.push(dummy_tx[dst]);
                    rx_list.push(dummy_rx[dst]);
                    if !Span::disjoint(&rx_list) {
                        return Err(ExchangeError::BadBufferSpan);
                    }
                }
            }

            let active_lanes = match spec.active_lanes {
                Some(mask) => {
                    if mask == 0 || (mask & !0x7) != 0 {
                        return Err(ExchangeError::BadExchangeBank {
                            exchange_id: exch_id,
                        });
                    }
                    mask
                }
                None => {
                    if max_bytes > stripe_cutoff_bytes {
                        0b111
                    } else {
                        1u8 << (k % 3)
                    }
                }
            };
            // Ensure any non-zero send has enough bytes to split across active lanes.
            let n_lanes = active_lanes.count_ones();
            if active_tx_lengths.iter().any(|&len| len < n_lanes) {
                return Err(ExchangeError::BadBufferSpan);
            }

            if spec.reduction != 0 {
                spec.check_add(n_lanes)?;
            }
            let mut trig_banks = [0u8; 3];
            for (lane, bank_slot) in trig_banks.iter_mut().enumerate() {
                if (active_lanes & (1u8 << lane)) != 0 {
                    *bank_slot = (lane_active_counts[lane] % 3) as u8;
                    lane_active_counts[lane] += 1;
                }
            }
            let expected_arrivals = u16::try_from(n_lanes * (n_cards as u32 - 1))
                .map_err(|_| ExchangeError::BadExpectedArrivals { exchange_id: exch_id })?;
            if expected_arrivals == 0 || u32::from(expected_arrivals) > SOB_MAX_VAL {
                return Err(ExchangeError::BadExpectedArrivals {
                    exchange_id: exch_id,
                });
            }
            planned.push(PlannedExchange {
                exchange_id: exch_id,
                is_closing: false,
                reduction: spec.reduction,
                active_lanes,
                trig_banks,
                arr_bank: (k & 1) as u8,
                expected_arrivals,
                waiter: spec.waiter,
                send_spans: spec.send_spans.clone(),
                send_matrix: spec.send_matrix.clone(),
                recv_spans: spec.recv_spans.clone(),
            });
        }

        // Auto-append signal-only closing exchange `E_close` on odd user `N >= 1`.
        if need_close {
            let k = user_steps.len();
            let exch_id = k as u16;
            let active_lanes = 0b001u8; // 1 port (lane 0), 64 B signal-only
            let trig_banks = [(lane_active_counts[0] % 3) as u8, 0, 0];
            lane_active_counts[0] += 1;
            let expected_arrivals = (n_cards - 1) as u16;
            planned.push(PlannedExchange {
                exchange_id: exch_id,
                is_closing: true,
                reduction: 0,
                active_lanes,
                trig_banks,
                arr_bank: (k & 1) as u8,
                expected_arrivals,
                waiter: ExchangeWaiter::Mme0,
                send_spans: vec![None; n_cards],
                send_matrix: None,
                recv_spans: vec![vec![None; n_cards]; n_cards],
            });
        }

        // Build per-port topology table and active exchange / ACK counts.
        let ackreq_stride = DEFAULT_ACKREQ_STRIDE;
        let mut ports = Vec::new();
        for src in 0..n_cards {
            // The physical port indexes both the monitor and the ACK
            // counter. No two peers may share either, even on sparse runs.
            let mut available = HLS2_INTERNAL_MASK;
            for dst in 0..n_cards {
                if src == dst {
                    continue;
                }
                let fwd = hls2_peer_links(modules[src], modules[dst])
                    .map_err(|_| ExchangeError::BadModules)?;
                let rev = hls2_peer_links(modules[dst], modules[src])
                    .map_err(|_| ExchangeError::BadModules)?;
                for sub in 0..3u8 {
                    let link = fwd[usize::from(sub)];
                    let rlink = rev[usize::from(sub)];
                    let bit = 1u32.checked_shl(u32::from(link.local_port)).unwrap_or(0);
                    if available & bit == 0 || link.sub_nic != sub
                        || link.remote_port != rlink.local_port || rlink.remote_port != link.local_port
                    {
                        return Err(ExchangeError::BadModules);
                    }
                    available &= !bit;
                    let active_exchanges = lane_active_counts[usize::from(sub)];
                    let expected_local_acks = if active_exchanges == 0 {
                        0
                    } else {
                        let periodic = active_exchanges / ackreq_stride;
                        if active_exchanges.is_multiple_of(ackreq_stride) {
                            periodic
                        } else {
                            periodic + 1
                        }
                    };
                    if expected_local_acks > PROG_MAX_LOCAL_SOBS {
                        return Err(ExchangeError::BadExchangeCount {
                            count: active_exchanges as usize,
                        });
                    }
                    ports.push(PlanPort {
                        src_card: src,
                        dst_card: dst,
                        sub_nic: sub,
                        link,
                        active_exchanges,
                        expected_local_acks,
                    });
                }
            }
        }

        let schedule_digest = compute_schedule_digest(modules, &planned, dummy_tx, dummy_rx);
        Ok(Self {
            modules: modules.to_vec(),
            user_steps: user_steps.len(),
            has_closing_exchange: need_close,
            stripe_cutoff_bytes,
            ackreq_stride,
            dummy_tx: dummy_tx.to_vec(),
            dummy_rx: dummy_rx.to_vec(),
            steps: planned,
            ports,
            schedule_digest,
            inter_step_barrier: false,
            two_in_flight: false,
        })
    }

    /// Enable the bounded 2-in-flight schedule (`sig(0) -> sig(1) -> wait(0) -> wait(1)`).
    ///
    /// With 2 arrival banks (`arr[0]`, `arr[1]`) and 3 trigger banks per lane,
    /// this implementation admits exactly two user exchanges with disjoint
    /// receive buffers and an
    /// explicit inter-step host barrier (`inter_step_barrier = true`) before
    /// any subsequent program. Larger counts (`M > 2`) are refused with
    /// [`ExchangeError::BadExchangeCount`].
    pub fn with_two_in_flight(mut self) -> Result<Self, ExchangeError> {
        if self.steps.iter().any(|step| step.reduction != 0) {
            return Err(ExchangeError::UnexpectedReduction);
        }
        if self.user_steps != 2 {
            return Err(ExchangeError::BadExchangeCount {
                count: self.user_steps,
            });
        }
        // Both exchanges run concurrently, so their receive spans on every card
        // must be disjoint and neither exchange's send span may overlap the other's receive span.
        for c in 0..self.modules.len() {
            let mut spans: Vec<Span> = Vec::new();
            for s in &self.steps {
                for r in s.recv_spans[c].iter().flatten() {
                    spans.push(*r);
                }
            }
            if !Span::disjoint(&spans)
                || self
                    .steps
                    .iter()
                    .flat_map(|s| s.card_send_spans(c))
                    .any(|tx| spans.iter().any(|rx| tx.overlaps(*rx)))
            {
                return Err(ExchangeError::ReceiveBufferReuseBeforeReaders { exchange_id: 1 });
            }
        }
        self.two_in_flight = true;
        self.inter_step_barrier = true;
        Ok(self)
    }

    /// True if this plan uses the bounded `M == 2` 2-in-flight schedule.
    pub fn is_two_in_flight(&self) -> bool {
        self.two_in_flight
    }

    /// Explicitly opt into a host inter-step barrier when cross-step receive
    /// buffers alias across back-to-back programs (default is `false`:
    /// cross-step receive reuse is refused at prepare/register time, never
    /// silently worked around).
    pub fn with_inter_step_barrier(mut self, enabled: bool) -> Self {
        self.inter_step_barrier = enabled;
        self
    }

    pub fn inter_step_barrier(&self) -> bool {
        self.inter_step_barrier
    }

    pub fn modules(&self) -> &[u8] {
        &self.modules
    }

    pub fn card_count(&self) -> usize {
        self.modules.len()
    }

    pub fn user_exchange_count(&self) -> usize {
        self.user_steps
    }

    /// Total wire exchanges (`0` or even `2..=512`), including any auto-appended
    /// closing exchange `E_close` for odd user `N >= 1`.
    pub fn total_exchange_count(&self) -> usize {
        self.steps.len()
    }

    pub fn has_closing_exchange(&self) -> bool {
        self.has_closing_exchange
    }

    pub fn stripe_cutoff_bytes(&self) -> u32 {
        self.stripe_cutoff_bytes
    }

    pub fn steps(&self) -> &[PlannedExchange] {
        &self.steps
    }

    pub fn ports(&self) -> &[PlanPort] {
        &self.ports
    }

    /// Deterministic 64-bit schedule digest over modules, padded
    /// exchange count, per-step active lanes, per-card payload byte lengths,
    /// expected arrivals, and waiter kind. Every card verifies identical
    /// digests before launch.
    pub fn schedule_digest(&self) -> u64 {
        // Both flags affect launch ordering. Include them in agreement.
        self.schedule_digest ^ (u64::from(self.two_in_flight) << 63)
            ^ (u64::from(self.inter_step_barrier) << 62)
    }

    /// Compute the static SM2 SOB and monitor budget for this plan (valid for
    /// 2..=8 cards and up to 512 exchanges). The eDMA allowance assumes one
    /// producer and one reader per step when requested. Each compute eDMA
    /// waiter adds five receipts on 514 and one release on 515 (at most 512).
    /// Compilation checks the actual count.
    pub fn sob_budget(&self, has_edma: bool) -> SobBudget {
        let total = self.steps.len() as u32;
        let max_arr = self
            .steps
            .iter()
            .map(|s| u32::from(s.expected_arrivals))
            .max()
            .unwrap_or(0);
        let max_local_ack = self
            .ports
            .iter()
            .map(|p| p.expected_local_acks)
            .max()
            .unwrap_or(0);
        let active_ports_per_card = self
            .ports
            .iter()
            .filter(|p| p.src_card == 0 && p.active_exchanges > 0)
            .count() as u32;
        let edma_waits = self.steps.iter()
            .filter(|s| s.waiter == ExchangeWaiter::ComputeEdma(0)).count() as u32;
        let budget = SobBudget {
            cards: self.modules.len(),
            total_exchanges: total,
            compute_sob_range: (COMPUTE_SOB_BASE, COMPUTE_SOB_BASE + COMPUTE_SOB_COUNT - 1),
            compute_mon_range: (COMPUTE_MON_BASE, COMPUTE_MON_BASE + COMPUTE_MON_COUNT - 1),
            net_sob_range: (NET_SOB_BASE, NET_SOB_BASE + NET_SOB_COUNT - 1),
            net_mon_range: (NET_MON_BASE, NET_MON_BASE + NET_MON_COUNT - 1),
            compute_monitors_used: if has_edma || edma_waits != 0 { 7 } else { 2 },
            net_monitors_per_card: active_ports_per_card,
            max_arr_sob_value: max_arr,
            max_trig_sob_value: u32::from(total > 0),
            max_local_ack_sob_value: max_local_ack,
            max_compute_mme_sob_value: (SOB_MAX_VAL / 2) * 2,
            max_compute_tpc_sob_value: (SOB_MAX_VAL / 24) * 24,
            max_compute_edma_sob_value: edma_waits * 5 + if has_edma { total * 10 } else { 0 },
        };
        debug_assert!(budget.is_valid());
        budget
    }

    /// Build the [`ExternalSignal`] operation for `card` at exchange `k`
    /// (`0..total_exchange_count()`).
    pub fn signal_op(&self, card: usize, k: usize) -> Result<ExternalSignal, ExchangeError> {
        if card >= self.modules.len() {
            return Err(ExchangeError::BadCardCount { cards: card + 1 });
        }
        let step = self
            .steps
            .get(k)
            .ok_or(ExchangeError::ExchangeOrder { exchange_id: k as u16 })?;
        let reads = step.card_send_spans(card);
        Ok(ExternalSignal::new(
            step.exchange_id,
            step.active_lanes,
            step.trig_banks,
            reads,
        ))
    }

    /// Build the [`ExternalWait`] operation for `card` at exchange `k`
    /// (`0..total_exchange_count()`).
    pub fn wait_op(&self, card: usize, k: usize) -> Result<ExternalWait, ExchangeError> {
        if card >= self.modules.len() {
            return Err(ExchangeError::BadCardCount { cards: card + 1 });
        }
        let step = self
            .steps
            .get(k)
            .ok_or(ExchangeError::ExchangeOrder { exchange_id: k as u16 })?;
        let writes = step.card_recv_spans(card);
        Ok(ExternalWait::new(
            step.exchange_id,
            step.arr_bank,
            step.expected_arrivals,
            step.waiter,
            writes,
        ))
    }

    /// Append the automatic signal-only closing exchange (`E_close`) nodes to
    /// `nodes` for `card` when `self.has_closing_exchange()` is true (no-op for
    /// even `N` or `N == 0`). `after_tail` must include the last user
    /// [`ExternalWait`] and any tail compute nodes that must finish before
    /// `E_close` signals.
    pub fn append_closing_nodes(
        &self,
        card: usize,
        nodes: &mut Vec<super::Node>,
        after_tail: Vec<usize>,
    ) -> Result<Option<(usize, usize)>, ExchangeError> {
        if !self.has_closing_exchange {
            return Ok(None);
        }
        let k = self.user_steps;
        let sig_idx = nodes.len();
        nodes.push(super::Node {
            op: super::Operation::ExternalSignal(self.signal_op(card, k)?),
            after: after_tail,
        });
        let wait_idx = nodes.len();
        nodes.push(super::Node {
            op: super::Operation::ExternalWait(self.wait_op(card, k)?),
            after: vec![sig_idx],
        });
        Ok(Some((sig_idx, wait_idx)))
    }

    /// Build the immutable `WtdDesc` descriptor table and Castagnoli CRC-32C
    /// for one directed port (`src_card -> dst_card`, `sub_nic`).
    ///
    /// Returns an empty `Vec` and `crc = 0` if this port is inactive in every
    /// exchange of this plan (no `SKIP` slots are ever emitted).
    pub fn build_port_descs(
        &self,
        src_card: usize,
        dst_card: usize,
        sub_nic: u8,
    ) -> Result<(Vec<WtdDesc>, u32), ExchangeError> {
        if src_card >= self.modules.len()
            || dst_card >= self.modules.len()
            || src_card == dst_card
            || sub_nic >= 3
        {
            return Err(ExchangeError::BadModules);
        }
        let lane_bit = 1u8 << sub_nic;
        let active_indices: Vec<usize> = self
            .steps
            .iter()
            .enumerate()
            .filter_map(|(idx, s)| ((s.active_lanes & lane_bit) != 0).then_some(idx))
            .collect();
        let total_active = active_indices.len() as u32;
        if total_active == 0 {
            return Ok((Vec::new(), 0));
        }

        let mut descs = Vec::with_capacity(active_indices.len());
        for (a_idx, &step_idx) in active_indices.iter().enumerate() {
            let step = &self.steps[step_idx];
            let a_u32 = a_idx as u32;
            let (local_addr, remote_addr, bytes) = match (
                step.send_span_for(src_card, dst_card),
                step.recv_spans[dst_card][src_card],
            ) {
                (Some(tx), Some(rx)) => {
                    let active_list: Vec<u8> = (0..3u8)
                        .filter(|&l| (step.active_lanes & (1u8 << l)) != 0)
                        .collect();
                    let pos = active_list
                        .iter()
                        .position(|&l| l == sub_nic)
                        .ok_or(ExchangeError::BadExchangeBank {
                            exchange_id: step.exchange_id,
                        })?;
                    let total_bytes = u32::try_from(tx.bytes())
                        .map_err(|_| ExchangeError::BadBufferSpan)?;
                    let stripes = split_stripes(total_bytes, active_list.len() as u32)?;
                    let (off, len) = stripes[pos];
                    (tx.address() + u64::from(off), rx.address() + u64::from(off), len)
                }
                (None, None) => {
                    // Signal-only closing exchange or 0-byte card shard -> 64 B dummy write.
                    (
                        self.dummy_tx[src_card].address(),
                        self.dummy_rx[dst_card].address()
                            + u64::from(SIGNAL_ONLY_DUMMY_BYTES)
                                * ((src_card - usize::from(src_card > dst_card)) as u64 * 6
                                    + u64::from(sub_nic) * 2 + u64::from(step.arr_bank)),
                        SIGNAL_ONLY_DUMMY_BYTES,
                    )
                }
                _ => return Err(ExchangeError::BadBufferSpan),
            };
            let arr_lbw = if step.arr_bank == 0 {
                PROG_ARR0_LBW
            } else {
                PROG_ARR1_LBW
            };
            let mut flags = WTD_FLAG_REMOTE_SOB | WTD_FLAG_WAIT_FENCE;
            if (a_u32 + 1).is_multiple_of(self.ackreq_stride) || a_u32 + 1 == total_active {
                flags |= WTD_FLAG_ACKREQ | WTD_FLAG_LOCAL_SOB;
            }
            let trig_bank = u32::from(step.trig_banks[usize::from(sub_nic)]);
            descs.push(WtdDesc::write_linear(
                u32::from(step.exchange_id),
                local_addr,
                remote_addr,
                bytes,
                flags,
                arr_lbw,
                SOB_ADD_ONE,
                trig_bank,
                1,
                step.reduction,
            ));
        }
        let crc = crc32c_descs(&descs);
        Ok((descs, crc))
    }

    /// Verify that a card's DAG node list matches this [`ExchangePlan`]
    /// identically (same exchange count, IDs, lane masks, trigger banks,
    /// arrival banks, expected arrival counts, waiter kind, and send/receive
    /// buffer spans).
    pub fn validate_dag(&self, card: usize, nodes: &[super::Node]) -> Result<(), ExchangeError> {
        if card >= self.modules.len() {
            return Err(ExchangeError::BadCardCount { cards: card + 1 });
        }
        if self.two_in_flight && !self.inter_step_barrier {
            return Err(ExchangeError::ExchangeOrder { exchange_id: 1 });
        }
        let mut sigs: Vec<&ExternalSignal> = Vec::new();
        let mut waits: Vec<&ExternalWait> = Vec::new();
        for node in nodes {
            match &node.op {
                super::Operation::ExternalSignal(s) => sigs.push(s),
                super::Operation::ExternalWait(w) => waits.push(w),
                _ => {}
            }
        }
        if sigs.len() != self.steps.len() || waits.len() != self.steps.len() {
            return Err(ExchangeError::BadExchangeCount {
                count: sigs.len().max(waits.len()),
            });
        }
        if self.steps.len() == 2 {
            let s1 = nodes.iter().position(|n| matches!(&n.op, super::Operation::ExternalSignal(s) if s.exchange_id == 1));
            let w0 = nodes.iter().position(|n| matches!(&n.op, super::Operation::ExternalWait(w) if w.exchange_id == 0));
            let valid = s1.zip(w0).is_some_and(|(s, w)| if self.two_in_flight {
                reaches(nodes, w, s)
            } else { reaches(nodes, s, w) });
            if !valid { return Err(ExchangeError::DagPlanMismatch { exchange_id: 1 }); }
        }
        for step in &self.steps {
            let k = step.exchange_id;
            if step.reduction != 0 {
                step.check_seed(card, nodes)?;
            }
            let expected_sig = self.signal_op(card, usize::from(k))?;
            let expected_wait = self.wait_op(card, usize::from(k))?;
            let Some(sig) = sigs.iter().find(|s| s.exchange_id == k) else {
                return Err(ExchangeError::DagPlanMismatch { exchange_id: k });
            };
            let Some(wait) = waits.iter().find(|w| w.exchange_id == k) else {
                return Err(ExchangeError::DagPlanMismatch { exchange_id: k });
            };
            if sig.active_lanes != expected_sig.active_lanes
                || sig.trig_banks != expected_sig.trig_banks
                || sig.reads != expected_sig.reads
                || wait.arr_bank != expected_wait.arr_bank
                || wait.expected_arrivals != expected_wait.expected_arrivals
                || wait.waiter != expected_wait.waiter
                || wait.writes != expected_wait.writes
            {
                return Err(ExchangeError::DagPlanMismatch { exchange_id: k });
            }
        }
        Ok(())
    }

    /// Return all receive spans written by exchange `0` on `card` (`empty` if
    /// `total_exchange_count() == 0` or `E_close`-only).
    pub fn first_exchange_rx_spans(&self, card: usize) -> Vec<Span> {
        let Some(first) = self.steps.first() else {
            return Vec::new();
        };
        if card >= first.recv_spans.len() {
            return Vec::new();
        }
        first.recv_spans[card].iter().filter_map(|o| *o).collect()
    }
}

/// Summary of one registered program's boundary buffer spans for cross-step
/// receive-buffer reuse validation.
#[derive(Clone, Debug)]
pub struct ProgramBoundarySpans {
    /// Whether this program executes any exchanges (`M >= 2`) vs compute-only (`N == 0`).
    pub has_exchanges: bool,
    /// Receive spans written by `ExternalWait(0)` on this card (`empty` if `N == 0`).
    pub first_wait_rx_spans: Vec<Span>,
    /// All spans read or written by tail compute nodes AFTER the final
    /// `ExternalWait(M - 1)` (or by ANY node in an `N == 0` compute-only program).
    pub tail_or_zero_step_spans: Vec<Span>,
    /// Explicit opt-in flag allowing cross-step receive reuse via a host barrier.
    pub inter_step_barrier: bool,
}

impl ProgramBoundarySpans {
    /// Extract exact boundary spans directly from a validated card DAG.
    pub fn from_dag_nodes(
        nodes: &[super::Node],
        buffers: &[Span],
        inter_step_barrier: bool,
    ) -> Result<Self, ExchangeError> {
        let mut first_wait_rx_spans = Vec::new();
        let mut last_signal: Option<(u16, usize)> = None;
        for (i, node) in nodes.iter().enumerate() {
            if let super::Operation::ExternalWait(w) = &node.op {
                if w.exchange_id == 0 {
                    first_wait_rx_spans.extend_from_slice(&w.writes);
                }
            }
            if let super::Operation::ExternalSignal(s) = &node.op
                && last_signal.is_none_or(|(best, _)| s.exchange_id >= best)
            {
                last_signal = Some((s.exchange_id, i));
            }
        }
        let has_exchanges = last_signal.is_some();
        // Only ancestors of the final signal are guaranteed to be done
        // before a fast peer can start the next program. Include parallel work.
        let mut tail_nodes = vec![true; nodes.len()];
        let mut stack: Vec<_> = last_signal.map(|(_, i)| i).into_iter().collect();
        while let Some(i) = stack.pop() {
            if i >= nodes.len() { return Err(ExchangeError::BadBufferSpan); }
            if tail_nodes[i] {
                tail_nodes[i] = false;
                stack.extend_from_slice(&nodes[i].after);
            }
        }
        let mut tail_or_zero_step_spans = Vec::new();
        for (i, node) in nodes.iter().enumerate() {
            let include = if has_exchanges {
                tail_nodes[i]
            } else {
                true
            };
            if !include {
                continue;
            }
            if matches!(
                node.op,
                super::Operation::ExternalSignal(_) | super::Operation::ExternalWait(_)
            ) {
                continue;
            }
            let accs = super::validate::accesses(&node.op, buffers)
                .map_err(|_| ExchangeError::BadBufferSpan)?;
            for a in accs {
                tail_or_zero_step_spans.push(a.span);
            }
        }
        Ok(Self {
            has_exchanges,
            first_wait_rx_spans,
            tail_or_zero_step_spans,
            inter_step_barrier,
        })
    }
}

/// Validate cross-step receive-buffer safety across a set of resident programs.
///
/// Refuses any pair `(prev, next)` where `next` has exchanges and its
/// `ExternalWait(0).writes` overlaps any span touched by `prev`'s post-`M-1`
/// tail compute (or any span touched by an `N == 0` compute-only program),
/// UNLESS `next.inter_step_barrier == true` was explicitly set by the caller.
pub fn validate_cross_step_receive_reuse(
    programs: &[ProgramBoundarySpans],
) -> Result<(), ExchangeError> {
    for (prev_idx, prev) in programs.iter().enumerate() {
        if prev.tail_or_zero_step_spans.is_empty() {
            continue;
        }
        for (next_idx, next) in programs.iter().enumerate() {
            if !next.has_exchanges || next.inter_step_barrier {
                continue;
            }
            for rx in &next.first_wait_rx_spans {
                if prev
                    .tail_or_zero_step_spans
                    .iter()
                    .any(|tail| tail.overlaps(*rx))
                {
                    return Err(ExchangeError::CrossStepReceiveReuse {
                        prev_program: prev_idx,
                        next_program: next_idx,
                    });
                }
            }
        }
    }
    Ok(())
}

/// Verify that all participating cards computed the exact same 64-bit
/// `schedule_digest` before launch.
pub fn verify_matching_schedule_digests(digests: &[u64]) -> Result<u64, ExchangeError> {
    let Some(&first) = digests.first() else {
        return Err(ExchangeError::BadCardCount { cards: 0 });
    };
    for (idx, &d) in digests.iter().enumerate().skip(1) {
        if d != first {
            return Err(ExchangeError::ScheduleDigestMismatch {
                card_a: 0,
                card_b: idx,
            });
        }
    }
    Ok(first)
}

fn reaches(nodes: &[super::Node], start: usize, goal: usize) -> bool {
    let mut seen = vec![false; nodes.len()];
    let mut stack = vec![start];
    while let Some(i) = stack.pop() {
        if i == goal { return true; }
        if i < nodes.len() && !seen[i] {
            seen[i] = true;
            stack.extend_from_slice(&nodes[i].after);
        }
    }
    false
}

fn compute_schedule_digest(
    modules: &[u8], steps: &[PlannedExchange], dummy_tx: &[Span], dummy_rx: &[Span],
) -> u64 {
    let mut buf = Vec::with_capacity(64 + steps.len() * (16 + modules.len() * 8));
    buf.extend_from_slice(b"G2CF_EXCH_PLAN_V1");
    buf.push(modules.len() as u8);
    buf.extend_from_slice(modules);
    // Empty contributions still perform real writes. Every card must agree
    // on the private endpoints, including those belonging to other cards.
    for span in dummy_tx.iter().chain(dummy_rx) {
        buf.extend_from_slice(&span.address().to_le_bytes());
        buf.extend_from_slice(&span.bytes().to_le_bytes());
    }
    buf.extend_from_slice(&(steps.len() as u32).to_le_bytes());
    for s in steps {
        buf.extend_from_slice(&s.exchange_id.to_le_bytes());
        buf.push(u8::from(s.is_closing));
        buf.push(s.active_lanes);
        buf.extend_from_slice(&s.trig_banks);
        buf.push(s.arr_bank);
        buf.extend_from_slice(&s.expected_arrivals.to_le_bytes());
        buf.extend_from_slice(&s.waiter.pack().to_le_bytes());
        if s.reduction != 0 {
            buf.extend_from_slice(b"NIC_ADD");
            buf.extend_from_slice(&s.reduction.to_le_bytes());
        }
        if let Some(ref matrix) = s.send_matrix {
            buf.extend_from_slice(b"DIRECTED_TX");
            for sp in matrix.iter().flatten() {
                buf.extend_from_slice(&sp.map_or(0, Span::address).to_le_bytes());
                let bytes = sp.map_or(0u64, |x| x.bytes());
                buf.extend_from_slice(&bytes.to_le_bytes());
            }
        } else {
            for sp in &s.send_spans {
                buf.extend_from_slice(&sp.map_or(0, Span::address).to_le_bytes());
                let bytes = sp.map_or(0u64, |x| x.bytes());
                buf.extend_from_slice(&bytes.to_le_bytes());
            }
        }
        for sp in s.recv_spans.iter().flatten() {
            buf.extend_from_slice(&sp.map_or(0, Span::address).to_le_bytes());
        }
    }
    let h = sha384(&buf);
    u64::from_le_bytes(h[0..8].try_into().expect("sha384 >= 8 bytes"))
}

pub(super) struct ValidatedExchanges {
    pub(super) sig_lanes: Vec<(u8, [u8; 3])>,
    pub(super) two_in_flight: bool,
}

/// Helper: validate all external exchange invariants on a DAG node graph during
/// `validate::order` (runs before any packets are emitted!).
///
/// Accepts EITHER:
/// - **1-in-flight (`0..=512` exchanges):** `sig(k) < wait(k)` and
///   `wait(k) < sig(k + 1)` for all `k` (`two_in_flight = false`), OR
/// - **Exact 2-in-flight (`M == 2` exchanges only):** `sig(0) < sig(1)`,
///   `sig(0) < wait(0)`, `sig(1) < wait(1)`, and `wait(0) < wait(1)` where
///   `wait(0)` does NOT precede `sig(1)` (`two_in_flight = true`). Any `M > 2`
///   attempt to overlap `sig(k + 1)` before `wait(k)` is refused because 2
///   arrival banks cannot safely separate `k + 2` from an in-flight `k`.
pub(super) fn validate_dag_exchanges(
    nodes: &[super::Node],
    accesses: &[Vec<super::validate::Access>],
    has_ancestor: &dyn Fn(usize, usize) -> bool,
) -> Result<ValidatedExchanges, ExchangeError> {
    let mut sig_nodes: Vec<(u16, usize, &ExternalSignal)> = Vec::new();
    let mut wait_nodes: Vec<(u16, usize, &ExternalWait)> = Vec::new();
    for (i, node) in nodes.iter().enumerate() {
        match &node.op {
            super::Operation::ExternalSignal(s) => {
                sig_nodes.push((s.exchange_id, i, s));
            }
            super::Operation::ExternalWait(w) => {
                if !w.waiter.is_supported_v1() {
                    return Err(ExchangeError::UnsupportedWaiter(w.waiter));
                }
                wait_nodes.push((w.exchange_id, i, w));
            }
            _ => {}
        }
    }
    if sig_nodes.is_empty() && wait_nodes.is_empty() {
        return Ok(ValidatedExchanges {
            sig_lanes: Vec::new(),
            two_in_flight: false,
        });
    }
    let m = sig_nodes.len();
    if m != wait_nodes.len() || m > PROG_MAX_EXCHANGES as usize {
        return Err(ExchangeError::ExchangeOrder {
            exchange_id: sig_nodes
                .first()
                .map(|x| x.0)
                .or_else(|| wait_nodes.first().map(|x| x.0))
                .unwrap_or(0),
        });
    }

    let mut sig_by_k: Vec<Option<(usize, &ExternalSignal)>> = vec![None; m];
    let mut wait_by_k: Vec<Option<(usize, &ExternalWait)>> = vec![None; m];
    for (k, i, s) in sig_nodes {
        let idx = usize::from(k);
        if idx >= m || sig_by_k[idx].is_some() {
            return Err(ExchangeError::ExchangeOrder { exchange_id: k });
        }
        sig_by_k[idx] = Some((i, s));
    }
    for (k, i, w) in wait_nodes {
        let idx = usize::from(k);
        if idx >= m || wait_by_k[idx].is_some() {
            return Err(ExchangeError::ExchangeOrder { exchange_id: k });
        }
        wait_by_k[idx] = Some((i, w));
    }

    let mut lane_counts = [0u32; 3];
    let mut sig_lanes = Vec::with_capacity(m);
    let mut two_in_flight = false;
    for k in 0..m {
        let exch_id = k as u16;
        let (sig_idx, sig) = sig_by_k[k].ok_or(ExchangeError::ExchangeOrder { exchange_id: exch_id })?;
        let (wait_idx, wait) =
            wait_by_k[k].ok_or(ExchangeError::ExchangeOrder { exchange_id: exch_id })?;

        // Check active_lanes, rotating per-lane trig_banks, arr_bank, expected_arrivals.
        if sig.active_lanes == 0 || (sig.active_lanes & !0x7) != 0 {
            return Err(ExchangeError::BadExchangeBank {
                exchange_id: exch_id,
            });
        }
        for lane in 0..3usize {
            if (sig.active_lanes & (1u8 << lane)) != 0 {
                let expected_bank = (lane_counts[lane] % 3) as u8;
                if sig.trig_banks[lane] != expected_bank {
                    return Err(ExchangeError::BadExchangeBank {
                        exchange_id: exch_id,
                    });
                }
                lane_counts[lane] += 1;
            } else if sig.trig_banks[lane] != 0 {
                return Err(ExchangeError::BadExchangeBank {
                    exchange_id: exch_id,
                });
            }
        }
        if wait.arr_bank != (k & 1) as u8 {
            return Err(ExchangeError::BadExchangeBank {
                exchange_id: exch_id,
            });
        }
        if wait.expected_arrivals == 0 || u32::from(wait.expected_arrivals) > SOB_MAX_VAL {
            return Err(ExchangeError::BadExpectedArrivals {
                exchange_id: exch_id,
            });
        }

        // Strict ordering: sig(k) < wait(k).
        if !has_ancestor(wait_idx, sig_idx) {
            return Err(ExchangeError::ExchangeOrder {
                exchange_id: exch_id,
            });
        }
        if k > 0 {
            let (prev_sig_idx, _) = sig_by_k[k - 1].unwrap();
            let (prev_wait_idx, _) = wait_by_k[k - 1].unwrap();
            // Signals and waits always retire in monotonically increasing order.
            if !has_ancestor(sig_idx, prev_sig_idx) || !has_ancestor(wait_idx, prev_wait_idx) {
                return Err(ExchangeError::ExchangeOrder {
                    exchange_id: exch_id,
                });
            }
            if !has_ancestor(sig_idx, prev_wait_idx) {
                // Overlapping sig(k) before wait(k - 1) is mathematically safe with 2
                // arrival banks ONLY when M == 2 (exchanges 0 and 1 in flight as one pair).
                if m == 2 && k == 1 && has_ancestor(prev_wait_idx, sig_idx) {
                    two_in_flight = true;
                } else {
                    return Err(ExchangeError::ExchangeOrder {
                        exchange_id: exch_id,
                    });
                }
            }
        }
        sig_lanes.push((sig.active_lanes, sig.trig_banks));
    }

    // Rule 5 (A4): Send-buffer reuse safety.
    for k in 0..m {
        let exch_id = k as u16;
        let (sig_idx, sig) = sig_by_k[k].unwrap();
        // In 2-in-flight (M == 2), wait(1) does not prove peers received 0 (they launched 1
        // before waiting for 0), so neither tx_buf[0] nor tx_buf[1] may be overwritten inside
        // the program after its signal.
        let next_wait_idx = if !two_in_flight && k + 1 < m {
            Some(wait_by_k[k + 1].unwrap().0)
        } else {
            None
        };
        for &tx_span in &sig.reads {
            for (u, accs) in accesses.iter().enumerate() {
                if u == sig_idx {
                    continue;
                }
                let writes_tx = accs.iter().any(|a| a.write && a.span.overlaps(tx_span));
                if !writes_tx {
                    continue;
                }
                let before_sig = has_ancestor(sig_idx, u);
                let after_next_wait = next_wait_idx.is_some_and(|nw| has_ancestor(u, nw));
                if !before_sig && !after_next_wait {
                    return Err(ExchangeError::SendBufferReuseBeforeComplete {
                        exchange_id: exch_id,
                    });
                }
            }
        }
    }

    // Rule 6: Receive-buffer read & reuse safety.
    for k in 0..m {
        let exch_id = k as u16;
        let (wait_idx, wait) = wait_by_k[k].unwrap();
        let next_wait_idx = if !two_in_flight && k + 1 < m {
            Some(wait_by_k[k + 1].unwrap().0)
        } else {
            None
        };
        // In 2-in-flight (M == 2), both 0 and 1 can arrive concurrently -> no reuse allowed
        // between wait(0) and wait(1), and no touch of wait(1).writes before wait(1)!
        let prev_sig_idx = if !two_in_flight && k > 0 {
            Some(sig_by_k[k - 1].unwrap().0)
        } else {
            None
        };
        for &rx_span in &wait.writes {
            for (u, accs) in accesses.iter().enumerate() {
                if u == wait_idx {
                    continue;
                }
                let is_ext_wait = matches!(nodes[u].op, super::Operation::ExternalWait(_));
                for a in accs {
                    if !a.span.overlaps(rx_span) {
                        continue;
                    }
                    if is_ext_wait && (two_in_flight || (k > 0 && u == wait_by_k[k - 1].unwrap().0)) {
                        return Err(ExchangeError::ReceiveBufferReuseBeforeReaders {
                            exchange_id: exch_id,
                        });
                    }
                    if !a.write {
                        if !has_ancestor(u, wait_idx) {
                            // A dependency on an unrelated old wait cannot authorize
                            // reading a fresh receive span before its own wait.
                            let from_earlier_wait = wait_by_k[..k].iter().flatten().any(|(idx, old)| {
                                has_ancestor(u, *idx) && old.writes.iter().any(|r| {
                                    r.address() <= a.span.address().max(rx_span.address())
                                        && r.address() + r.bytes() >= (a.span.address() + a.span.bytes())
                                            .min(rx_span.address() + rx_span.bytes())
                                })
                            });
                            if !from_earlier_wait || !prev_sig_idx.is_some_and(|ps| has_ancestor(ps, u)) {
                                if from_earlier_wait {
                                    return Err(ExchangeError::ReceiveBufferReuseBeforeReaders {
                                        exchange_id: exch_id,
                                    });
                                }
                                return Err(ExchangeError::ReceiveBufferReadBeforeWait {
                                    exchange_id: exch_id,
                                });
                            }
                        }
                    } else if !is_ext_wait {
                        if has_ancestor(u, wait_idx) {
                            let after_next_wait = next_wait_idx.is_some_and(|nw| has_ancestor(u, nw));
                            if !after_next_wait {
                                return Err(ExchangeError::ReceiveBufferReuseBeforeReaders {
                                    exchange_id: exch_id,
                                });
                            }
                        } else {
                            let earlier_writer_finished =
                                prev_sig_idx.is_some_and(|ps| has_ancestor(ps, u));
                            if !earlier_writer_finished {
                                return Err(ExchangeError::ReceiveBufferReuseBeforeReaders {
                                    exchange_id: exch_id,
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(ValidatedExchanges {
        sig_lanes,
        two_in_flight,
    })
}

/// Static compile-time guard confirming our compute and network SM2 pools never
/// overlap each other or external caller SOBs `4000` and `4001`.
const _: () = {
    assert!(COMPUTE_SOB_BASE + COMPUTE_SOB_COUNT <= NET_SOB_BASE);
    assert!(COMPUTE_MON_BASE + COMPUTE_MON_COUNT <= NET_MON_BASE);
    assert!(NET_SOB_BASE + NET_SOB_COUNT <= EXTERNAL_CALLER_SOBS[0]);
    assert!(EXTERNAL_CALLER_SOBS[0] < EXTERNAL_CALLER_SOBS[1]);
    assert!(PROG_ARR0_LBW == 0xfc50_0000 + 4 * (NET_SOB_BASE + NET_ARR_OFFSET));
    assert!(PROG_ARR1_LBW == 0xfc50_0000 + 4 * (NET_SOB_BASE + NET_ARR_OFFSET + 1));
    assert!(trig_base_for_lane(0).is_some());
    assert!(trig_base_for_lane(1).is_some());
    assert!(trig_base_for_lane(2).is_some());
};
