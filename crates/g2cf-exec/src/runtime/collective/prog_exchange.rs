// SPDX-License-Identifier: MIT OR Apache-2.0
//! Multi-card card-started exchange live test (`g2cf-net prog-exchange`) using
//! `nic-up-prog` (`03bfe56d`, `CAP_WTD_PROG`) and real scale-up wire RDMA sends
//! on two to four cards by default. Only [ExchangeScale::QualifyFiveToEight]
//! admits the unqualified larger all-to-all and fan-in layouts.
//!
//! Supported modes (each runnable as a separate short job, default 200 steps):
//! - `one-way` (2 cards): Card 0 sends 3-port striped payload to Card 1; Card 1
//!   copies received bytes on-card immediately upon release and sends a 64 B
//!   return ack on `sub_nic 0` so Card 0 measures exact single-card 50 MHz PSOC
//!   round-trip latency while Card 1 measures its own local copy duration.
//! - `both-ways` (2 cards): both cards send full 3-port striped payloads on every
//!   step; step `k + 1` on each card starts strictly after step `k` arrived and
//!   copied (true cross-card dependency chain).
//! - `fan-in` (3 or 4 cards by default): all senders transmit 3-port striped payloads simultaneously to
//!   the receiver (last module); receiver waits for `3 * S` arrivals in any
//!   order, copies all `S` peer buffers on-card, and returns a 64 B ack to each
//!   sender to release step `k + 1`.
//! - `all-to-all` (2..=4 cards by default): every card sends its shard on
//!   all 3 ports to all `C - 1` peers (`3 * (C - 1)` active ports/card), waits
//!   for `3 * (C - 1)` arrivals in any order, and copies all received shards
//!   on-card before step `k + 1`.
//!
//! Safety & verification guarantees:
//! - Exclusive multi-card ownership (`SessionPolicy::multi_card_exchange`):
//!   refuses helper roles on NIC ARCs and custom `network_edma_0`/schedulers
//!   before opening any card.
//! - Pre-open `Operational` health check, 24-port sysfs link & non-interference
//!   snapshot, and isolated per-port 64 B physical wiring proof before the first
//!   chained exchange.
//! - All SOB words strictly through `g2cf_proto::network::sm2` (`sob_set`,
//!   `sob_sub`, `SOB_ADD_ONE`, `SOB_SUB_ONE`).
//! - Uncoordinated teardown on any fault/timeout/signal:
//!   `PROG_ABORT` -> `destroy_qp` FIRST across all cards -> disarm NIC monitors
//!   silently -> drain parked `compute_edma` CGs with bounded `arr` writes ->
//!   NEVER clear any SOB on any card if ANY card is `NotDrained`!
//! - Post-close sysfs `status` + `hard_reset_cnt` verification across the ~41 s
//!   reset window on every card used.
//!
//! Exit codes:
//! - `0`: PASS (all bytes exact across all steps/sizes, exact counts, drained, no reset)
//! - `1`: CLI / configuration error (no card opened)
//! - `2`: FAIL (byte mismatch, stale data, early release, wrong count/residual, drained)
//! - `3`: HW_ERROR (open/auth/link/wiring/ARC/IB fault/timeout/stop/reset, drained)
//! - `4`: NOT_DRAINED (at least one card's compute queue could not be emptied; SOBs kept uncleared)
//! - `5`: INCOMPLETE (`--chain` only: time budget spent before the last launch, drained, no mismatch)

use super::collectives::plan_stripes;
use super::nic_card::{
    G2CF_NET_SOB_BASE, MonitorArmConfig, NIC_PROG_SHA256, NicCard, check_not_stopped,
    compute_edma_fence3_addrs, install_graceful_shutdown, load_verified_api,
    verify_prog_environment_for_cards,
};
use super::prog_check::{
    CardClockStats, DrainState, decode_card_clock_samples_with_gaps, pace_copy_bytes,
    serialize_descs,
};
use super::uverbs::{
    AsyncEvent, CardHealthSnapshot, CardPortSnapshot, CqHandle, PdHandle, QpHandle, WqPlacement,
    async_event_name, decode_qp_syndrome, discover_cards_sysfs, format_runner_reset_check,
    verify_post_close_health, verify_pre_open_operational,
};
use crate::packets::{Job, qman_fence3, qman_nop};
use g2cf_proto::network::{
    self as n,
    prog::{
        CAP_WTD_PROG, PROG_ARR0_LBW, PROG_ARR1_LBW, PROG_MAX_EXCHANGES, PROG_MAX_LOCAL_SOBS,
        PROG_STATE_IDLE, PROG_STATE_RUNNING, ProgCmd, ProgCtrl, ProgDirEntry,
        WtdDesc, crc32c_descs, hbm_shared_ok, local_ack_sob_for_port, next_seq,
        trig_base_for_lane, validate_desc_table,
    },
    sm2::{
        NET_ARR_OFFSET, NET_AUX_MON_OFFSET, NET_MON_BASE, NET_SOB_BASE, NET_TRIG_OFFSET,
        SOB_ADD_ONE, SOB_MAX_VAL, SOB_SUB_ONE, is_mon_status_armed_for_id, sm2_mon_arm_lbw64,
        sob_set, sob_sub,
    },
    topology::{HLS2_MODULES, ScaleUpLink, hls2_peer_links, nic_qman_fence3_addr},
    wtd::{
        CAP_WTD, WTD_FLAG_ACKREQ, WTD_FLAG_LOCAL_SOB, WTD_FLAG_REMOTE_SOB, WTD_FLAG_WAIT_FENCE,
        WTD_MAGIC, WTD_MAX_TIMEOUT, WtdCmd, WtdLease, safe_hbm_pool,
    },
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::time::{Duration, Instant};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Exit codes for `g2cf-net prog-exchange`.
pub const EXIT_PASS: u8 = 0;
pub const EXIT_FAIL: u8 = 2;
pub const EXIT_HW_ERROR: u8 = 3;
pub const EXIT_NOT_DRAINED: u8 = 4;
/// A chain used up its time budget before the last launch. Drained, no mismatch.
pub const EXIT_INCOMPLETE: u8 = 5;

/// Default payload sizes per peer (bytes):
/// 4 KiB, 14 KiB (exact 14,336 B), 56 KiB (exact 57,344 B), 64 KiB,
/// 64 KiB + 1 B (unaligned non-multiple-of-3), and 256 KiB.
pub const DEFAULT_EXCHANGE_SIZES: [u32; 6] = [4096, 14_336, 57_344, 65_536, 65_537, 262_144];
pub const DEFAULT_STEPS: u32 = 200;
pub const DEFAULT_TIMEOUT_SECS: u64 = 30;
pub const MAX_EXCHANGE_SIZE_BYTES: u32 = 262_144;
pub const MIN_EXCHANGE_SIZE_BYTES: u32 = 64;

const DEFAULT_WQ_SIZE: u32 = 64;
const DEFAULT_CQ_SIZE: u32 = 256;
const ACKREQ_STRIDE: u32 = 16; // <= wq_size / 2 (32), <= 32 LOCAL_SOBs at 512 steps (<= 64 cap)
const RETURN_ACK_BYTES: u32 = 64;
const LINE_BYTES: u32 = 128;
const TS_PAIR_STRIDE: usize = 256;
const TS_POISON_WORD: u32 = 0xa5a5_a5a5;
const WIRE_3PORT_GB_PER_S: f64 = 35.0; // Tier A HL-225 measured ~34-35 GB/s across 3 ports
const BATCH_STEPS: u32 = 25; // Keep the qualified grouping when it fits.
const STATIC_DESC_MAX: u32 = ((1 << 13) - 1) & !7;
const SHARED_TABLE_STRIDE: u64 = 0x0000_8000; // 32 KiB per active port (fits 512 x 64 B)
const SHARED_EDMA_BASE_OFF: u64 = 320 << 10;
const LARGE_EDMA_BASE_OFF: u64 = 704 << 10; // 21 full tables plus 32 KiB
const SHARED_EDMA_BATCH_STRIDE: u64 = 0x0000_C000; // five rank lists and the static ECB
const CG_TARGET_UNKNOWN: u64 = u64::MAX;
/// Time for the last 8 ring slots per port to run out after `PROG_ABORT`: 8 steps of
/// at most 256 KiB per peer plus the largest pace delay (180 us) stay below 3 ms.
const TEARDOWN_QUIET: Duration = Duration::from_millis(5);

const SOB_ARR0_IDX: u32 = NET_ARR_OFFSET; // relative 33 -> SM2 801
const SOB_ARR1_IDX: u32 = NET_ARR_OFFSET + 1; // relative 34 -> SM2 802
const MON_WAITER_IDX: u32 = NET_AUX_MON_OFFSET + 1; // relative 25 -> SM2 row 793 (DCORE0_EDMA_0)

// QMAN packet control words (Tier B gaudi2_packets.h).
const PKT_MSG_LONG_MB_CTL: u32 = 0x8300_0000;
const PKT_MSG_LONG_EB_MB_CTL: u32 = 0xa300_0000;
const PKT_TS_MB_CTL: u32 = 0x8310_0000;
const PKT_TS_EB_MB_CTL: u32 = 0xa310_0000;
const PKT_LIN_DMA_MB_CTL: u32 = 0x8900_0000;
const LBW_HI32: u32 = 0x1000_007f;

/// Multi-card card-started exchange test mode.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExchangeMode {
    /// 2 cards: Card 0 sends 3-port payload -> Card 1 copies + returns 64 B ack (single-card RTT).
    OneWay,
    /// 2 cards: Card 0 <-> Card 1 simultaneous 3-port payload, chained on arrival.
    BothWays,
    /// All senders into one receiver (last module), with 64 B return ACKs.
    FanIn,
    /// Every card sends its shard to all peers and waits for all peers.
    AllToAll,
}

impl ExchangeMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "one-way" | "oneway" => Ok(Self::OneWay),
            "both-ways" | "bothways" => Ok(Self::BothWays),
            "fan-in" | "fanin" => Ok(Self::FanIn),
            "all-to-all" | "alltoall" => Ok(Self::AllToAll),
            other => Err(format!(
                "invalid --mode '{other}' (expected one-way, both-ways, fan-in, or all-to-all)"
            )
            .into()),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OneWay => "one-way",
            Self::BothWays => "both-ways",
            Self::FanIn => "fan-in",
            Self::AllToAll => "all-to-all",
        }
    }
}

/// Live group admission. Larger groups are experimental and have only
/// been exercised in the packet model. No environment variable enables them.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ExchangeScale {
    /// Preserve the qualified two- to four-card layout and limits.
    #[default]
    Standard,
    /// Explicit opt-in for a five- to eight-card qualification session.
    QualifyFiveToEight,
}

impl ExchangeScale {
    pub(in crate::runtime) const fn table_bytes(self) -> u64 {
        match self {
            Self::Standard => 8 << 20,
            Self::QualifyFiveToEight => 16 << 20,
        }
    }

    fn check(self, cards: usize) -> Result<()> {
        match self {
            Self::Standard if (5..=HLS2_MODULES).contains(&cards) =>
                Err("five to eight cards require explicit --qualify-5-8 (unqualified on hardware)".into()),
            Self::QualifyFiveToEight if !(5..=HLS2_MODULES).contains(&cards) =>
                Err("--qualify-5-8 requires five to eight modules".into()),
            _ => Ok(()),
        }
    }
}

/// CLI / runner configuration for `g2cf-net prog-exchange`.
#[derive(Clone, Debug)]
pub struct ProgExchangeConfig {
    pub mode: ExchangeMode,
    pub modules: Vec<u8>,
    pub sizes: Vec<u32>,
    pub steps: u32,
    pub timeout_secs: u64,
    /// Default `true`: wait until every active port on every card has armed its first
    /// slot before dispatching the first trigger (`--no-wait-armed` starts immediately).
    pub wait_armed: bool,
    /// On-card inter-exchange pace delay in microseconds (`0`, `10`, `40`, up to `180`).
    pub pace_us: u32,
    pub dry_run: bool,
    pub prog_sha: Option<String>,
}

impl Default for ProgExchangeConfig {
    fn default() -> Self {
        Self {
            mode: ExchangeMode::AllToAll,
            modules: vec![0, 1, 2, 3],
            sizes: DEFAULT_EXCHANGE_SIZES.to_vec(),
            steps: DEFAULT_STEPS,
            timeout_secs: DEFAULT_TIMEOUT_SECS,
            wait_armed: true,
            pace_us: 0,
            dry_run: false,
            prog_sha: None,
        }
    }
}

/// Role of one card inside a [`ProgExchangePlan`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CardRole {
    /// Sends 3-port payload to receiver (`OneWay` / `FanIn`), awaits 1 return 64 B ack.
    PayloadSender { dst_card: usize },
    /// Receives 3-port payloads from `sender_count` senders (`OneWay` / `FanIn`), sends 64 B ack back.
    PayloadReceiver { sender_count: usize },
    /// Sends 3-port payload to all `peer_count` peers and receives from all `peer_count` peers (`BothWays` / `AllToAll`).
    SymmetricPeer { peer_count: usize },
}

/// One active directed scale-up port in the plan.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ActivePortPlan {
    pub src_card: usize,
    pub dst_card: usize,
    pub sub_nic: u8,
    pub link: ScaleUpLink,
    /// `true` for 3-port payload stripes; `false` for 64 B return ack on `sub_nic 0`.
    pub is_payload: bool,
    /// Receive peer slot index on `dst_card` (`0..max_rx_peers`) when `is_payload == true`.
    pub dst_rx_slot: usize,
    /// Trigger lane (`0..=2`) on `src_card` watching `trig[lane][k % 3]`.
    pub trig_lane: u32,
    /// Port index on `src_card` for `hbm_shared` descriptor table slot placement.
    pub src_table_slot: usize,
}

/// Provable upper bounds on every SM2 SOB touched by this plan (all strictly `<= SOB_MAX_VAL`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SobBounds {
    pub max_arr_per_card: u32,
    pub max_trig_per_card: u32,
    pub max_local_ack_per_port: u32,
    pub max_drain_arr_write: u32,
}

/// Per-card HBM memory map inside `global_hbm` (every offset 4096-byte aligned).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CardHbmLayout {
    pub wiring_probe_off: u64,
    pub ack_src_off: u64,
    pub ack_dst_off: u64,
    pub ts_off: u64,
    pub rx_off: u64,
    pub rx_slot_stride: u64,
    pub pace_src_off: u64,
    pub pace_dst_off: u64,
    pub tx_off: u64,
    pub tx_slot_stride: u64,
    pub snap_off: u64,
    pub snap_slot_stride: u64,
    pub total_hbm_bytes: u32,
}

impl CardHbmLayout {
    pub fn build(steps: u32, max_size: u32, max_rx_peers: usize, pace_bytes: u32) -> Result<Self> {
        let aligned_slot = u64::from(aligned_copy_bytes(max_size)).max(4096);
        let slot_stride = aligned_slot.next_multiple_of(4096);
        let wiring_probe_off = 0x0000_0000u64;
        let ack_src_off = 0x0001_0000u64;
        let ack_dst_off = 0x0001_1000u64;
        let ts_off = 0x0002_0000u64; // 256 KiB (covers 512 * 256 B = 128 KiB)
        let rx_off = 0x0008_0000u64;
        let rx_peers = max_rx_peers.max(1) as u64;
        let rx_bytes = (2 * rx_peers * slot_stride).next_multiple_of(4096);
        let mut cur = (rx_off + rx_bytes).next_multiple_of(1 << 20);
        let (pace_src_off, pace_dst_off) = if pace_bytes > 0 {
            let p_slot = 32u64 << 20;
            let s = cur;
            let d = cur + p_slot;
            cur = d + p_slot;
            (s, d)
        } else {
            (0, 0)
        };
        let tx_off = cur;
        let tx_bytes = (u64::from(steps) * slot_stride).next_multiple_of(1 << 20);
        cur += tx_bytes;
        let snap_off = cur;
        let snap_bytes = (u64::from(steps) * rx_peers * slot_stride).next_multiple_of(1 << 20);
        cur += snap_bytes;
        let total = cur.max(16 << 20).next_multiple_of(4 << 20);
        let total_hbm_bytes = u32::try_from(total)
            .map_err(|_| format!("HBM layout {total} exceeds 4 GiB u32 lease bound"))?;
        Ok(Self {
            wiring_probe_off,
            ack_src_off,
            ack_dst_off,
            ts_off,
            rx_off,
            rx_slot_stride: slot_stride,
            pace_src_off,
            pace_dst_off,
            tx_off,
            tx_slot_stride: slot_stride,
            snap_off,
            snap_slot_stride: slot_stride,
            total_hbm_bytes,
        })
    }

    pub const fn rx_addr(&self, hbm_va: u64, bank: u32, peer_slot: usize, max_rx_peers: usize) -> u64 {
        let idx = (bank as usize) * max_rx_peers + peer_slot;
        hbm_va + self.rx_off + (idx as u64) * self.rx_slot_stride
    }

    pub const fn tx_addr(&self, hbm_va: u64, step: u32) -> u64 {
        hbm_va + self.tx_off + (step as u64) * self.tx_slot_stride
    }

    pub const fn snap_addr(
        &self,
        hbm_va: u64,
        step: u32,
        peer_slot: usize,
        max_rx_peers: usize,
    ) -> u64 {
        let idx = (step as usize) * max_rx_peers + peer_slot;
        hbm_va + self.snap_off + (idx as u64) * self.snap_slot_stride
    }
}

/// Complete, validated multi-card execution plan for `g2cf-net prog-exchange`.
#[derive(Clone, Debug)]
pub struct ProgExchangePlan {
    pub mode: ExchangeMode,
    pub modules: Vec<u8>,
    pub roles: Vec<CardRole>,
    /// For each card `c`, ordered list of sender card indices whose payloads `c` receives.
    pub rx_senders: Vec<Vec<usize>>,
    /// All active directed scale-up ports (both payload ports and return-ack ports).
    pub active_ports: Vec<ActivePortPlan>,
    /// Per-card HW port bitmask (strictly internal scale-up ports).
    pub hw_port_masks: Vec<u32>,
    pub sizes: Vec<u32>,
    pub steps: u32,
    pub timeout_secs: u64,
    pub wait_armed: bool,
    pub pace_us: u32,
    pub pace_bytes: u32,
    pub max_rx_peers: usize,
    pub hbm_layout: CardHbmLayout,
    pub sob_bounds: SobBounds,
    pub expected_sha256: String,
}

/// 128-byte aligned copy length (`>= bytes`) used for receiver on-card `LIN_DMA` snapshot
/// (captures both exact payload bytes `[0..bytes)` and poisoned guard tail `[bytes..aligned)`).
pub const fn aligned_copy_bytes(bytes: u32) -> u32 {
    bytes.div_ceil(LINE_BYTES) * LINE_BYTES
}

/// Number of `ACKREQ | LOCAL_SOB` sends emitted per port across `steps` wire exchanges.
pub const fn expected_local_acks(steps: u32) -> u32 {
    if steps == 0 {
        return 0;
    }
    let periodic = steps / ACKREQ_STRIDE;
    if steps.is_multiple_of(ACKREQ_STRIDE) {
        periodic
    } else {
        periodic + 1
    }
}

/// True iff exchange `k` (`0..steps`) sets `ACKREQ | LOCAL_SOB`.
pub const fn step_uses_ackreq(k: u32, steps: u32) -> bool {
    (k + 1).is_multiple_of(ACKREQ_STRIDE) || k + 1 == steps
}

impl ProgExchangePlan {
    pub fn build(cfg: &ProgExchangeConfig) -> Result<Self> {
        Self::build_for_scale(cfg, ExchangeScale::Standard)
    }

    /// Validate group size and every static layout bound before opening devices.
    pub fn build_for_scale(cfg: &ProgExchangeConfig, scale: ExchangeScale) -> Result<Self> {
        let n_cards = cfg.modules.len();
        scale.check(n_cards)?;
        if scale == ExchangeScale::QualifyFiveToEight && cfg.prog_sha.is_some() {
            return Err("large-group qualification requires the pinned NIC image".into());
        }
        let valid_count = match cfg.mode {
            ExchangeMode::OneWay | ExchangeMode::BothWays => n_cards == 2,
            ExchangeMode::FanIn => (3..=HLS2_MODULES).contains(&n_cards),
            ExchangeMode::AllToAll => (2..=HLS2_MODULES).contains(&n_cards),
        };
        if !valid_count {
            return Err(format!(
                "mode '{}' does not accept {} modules (expected {})",
                cfg.mode.as_str(),
                n_cards,
                match cfg.mode {
                    ExchangeMode::OneWay | ExchangeMode::BothWays => "2",
                    ExchangeMode::FanIn => "3 or 4",
                    ExchangeMode::AllToAll => "2..=4",
                }
            )
            .into());
        }
        let mut uniq = BTreeSet::new();
        for &m in &cfg.modules {
            if usize::from(m) >= HLS2_MODULES || !uniq.insert(m) {
                return Err(format!(
                    "invalid --modules {:?}: expected distinct HLS2 module IDs in 0..{HLS2_MODULES}",
                    cfg.modules
                )
                .into());
            }
        }
        if cfg.sizes.is_empty() {
            return Err("sizes list must be non-empty".into());
        }
        for &sz in &cfg.sizes {
            if !(MIN_EXCHANGE_SIZE_BYTES..=MAX_EXCHANGE_SIZE_BYTES).contains(&sz) {
                return Err(format!(
                    "size {sz} out of range ({MIN_EXCHANGE_SIZE_BYTES}..={MAX_EXCHANGE_SIZE_BYTES})"
                )
                .into());
            }
        }
        if cfg.steps == 0 || cfg.steps > PROG_MAX_EXCHANGES {
            return Err(
                format!("steps {} out of range (1..={PROG_MAX_EXCHANGES})", cfg.steps).into(),
            );
        }
        if !(5..=120).contains(&cfg.timeout_secs) {
            return Err(
                format!("timeout_secs {} out of range (5..=120)", cfg.timeout_secs).into(),
            );
        }
        let pace_bytes = pace_copy_bytes(cfg.pace_us)?;
        if let Some(sha) = &cfg.prog_sha
            && (sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()))
        {
            return Err(format!("invalid --wtd-sha '{sha}': expected 64 hex chars").into());
        }

        // Verify ownership policy offline (multi-card exchange, unified pools, zero helper roles).
        super::ownership::validate_session_ownership(
            super::ownership::SessionPolicy::multi_card_exchange(n_cards, true),
            Some(super::ownership::COMPUTE_NET_CONFIG),
        )?;

        // Assign per-card roles and receiver peer slots.
        let mut roles = Vec::with_capacity(n_cards);
        let mut rx_senders: Vec<Vec<usize>> = vec![Vec::new(); n_cards];
        match cfg.mode {
            ExchangeMode::OneWay => {
                roles.push(CardRole::PayloadSender { dst_card: 1 });
                roles.push(CardRole::PayloadReceiver { sender_count: 1 });
                rx_senders[1].push(0);
            }
            ExchangeMode::BothWays => {
                roles.push(CardRole::SymmetricPeer { peer_count: 1 });
                roles.push(CardRole::SymmetricPeer { peer_count: 1 });
                rx_senders[0].push(1);
                rx_senders[1].push(0);
            }
            ExchangeMode::FanIn => {
                let rx_card = n_cards - 1;
                for s in 0..rx_card {
                    roles.push(CardRole::PayloadSender { dst_card: rx_card });
                    rx_senders[rx_card].push(s);
                }
                roles.push(CardRole::PayloadReceiver {
                    sender_count: rx_card,
                });
            }
            ExchangeMode::AllToAll => {
                for (c, senders) in rx_senders.iter_mut().enumerate().take(n_cards) {
                    roles.push(CardRole::SymmetricPeer {
                        peer_count: n_cards - 1,
                    });
                    for p in 0..n_cards {
                        if p != c {
                            senders.push(p);
                        }
                    }
                }
            }
        }

        // Build active directed scale-up ports from Tier B HLS2 topology table and verify reciprocity.
        let mut active_ports = Vec::new();
        let mut hw_port_masks = vec![0u32; n_cards];
        let mut per_card_table_slot = vec![0usize; n_cards];
        let mut add_port = |src: usize, dst: usize, sub: u8, is_payload: bool| -> Result<()> {
            let fwd = hls2_peer_links(cfg.modules[src], cfg.modules[dst])
                .map_err(|e| format!("hls2_peer_links({} -> {}): {e:?}", cfg.modules[src], cfg.modules[dst]))?;
            let rev = hls2_peer_links(cfg.modules[dst], cfg.modules[src])
                .map_err(|e| format!("hls2_peer_links({} -> {}): {e:?}", cfg.modules[dst], cfg.modules[src]))?;
            let link = fwd[usize::from(sub)];
            let rlink = rev[usize::from(sub)];
            if link.remote_port != rlink.local_port || rlink.remote_port != link.local_port {
                return Err(format!(
                    "asymmetric HLS2 wiring mismatch mod {} <-> mod {} sub {sub}",
                    cfg.modules[src], cfg.modules[dst]
                )
                .into());
            }
            let dst_rx_slot = if is_payload {
                rx_senders[dst]
                    .iter()
                    .position(|&s| s == src)
                    .ok_or("internal rx_slot lookup error")?
            } else {
                0
            };
            let src_table_slot = per_card_table_slot[src];
            per_card_table_slot[src] += 1;
            hw_port_masks[src] |= 1u32 << link.local_port;
            hw_port_masks[dst] |= 1u32 << link.remote_port;
            active_ports.push(ActivePortPlan {
                src_card: src,
                dst_card: dst,
                sub_nic: sub,
                link,
                is_payload,
                dst_rx_slot,
                trig_lane: if is_payload { u32::from(sub) } else { 0 },
                src_table_slot,
            });
            Ok(())
        };

        match cfg.mode {
            ExchangeMode::OneWay => {
                for sub in 0..3u8 {
                    add_port(0, 1, sub, true)?;
                }
                add_port(1, 0, 0, false)?;
            }
            ExchangeMode::BothWays => {
                for sub in 0..3u8 {
                    add_port(0, 1, sub, true)?;
                    add_port(1, 0, sub, true)?;
                }
            }
            ExchangeMode::FanIn => {
                let rx_card = n_cards - 1;
                for s in 0..rx_card {
                    for sub in 0..3u8 {
                        add_port(s, rx_card, sub, true)?;
                    }
                    add_port(rx_card, s, 0, false)?;
                }
            }
            ExchangeMode::AllToAll => {
                for c in 0..n_cards {
                    for p in 0..n_cards {
                        if p != c {
                            for sub in 0..3u8 {
                                add_port(c, p, sub, true)?;
                            }
                        }
                    }
                }
            }
        }

        let max_rx_peers = rx_senders.iter().map(Vec::len).max().unwrap_or(1).max(1);
        let max_size = *cfg.sizes.iter().max().unwrap();
        let hbm_layout = CardHbmLayout::build(cfg.steps, max_size, max_rx_peers, pace_bytes)?;

        // Compute and assert strict 15-bit SOB bounds (zero risk of overflow/underflow).
        let max_arr_per_card = (max_rx_peers as u32) * 3;
        let max_local_ack_per_port = expected_local_acks(cfg.steps);
        let max_drain_arr_write = cfg.steps * max_arr_per_card;
        if max_arr_per_card == 0
            || max_arr_per_card > SOB_MAX_VAL
            || max_local_ack_per_port > PROG_MAX_LOCAL_SOBS
            || 2 * max_drain_arr_write > SOB_MAX_VAL
        {
            return Err("computed SOB bounds exceed safe 15-bit hardware envelope".into());
        }
        let sob_bounds = SobBounds {
            max_arr_per_card,
            max_trig_per_card: 1,
            max_local_ack_per_port,
            max_drain_arr_write,
        };

        let plan = Self {
            mode: cfg.mode,
            modules: cfg.modules.clone(),
            roles,
            rx_senders,
            active_ports,
            hw_port_masks,
            sizes: cfg.sizes.clone(),
            steps: cfg.steps,
            timeout_secs: cfg.timeout_secs,
            wait_armed: cfg.wait_armed,
            pace_us: cfg.pace_us,
            pace_bytes,
            max_rx_peers,
            hbm_layout,
            sob_bounds,
            expected_sha256: cfg
                .prog_sha
                .clone()
                .unwrap_or_else(|| NIC_PROG_SHA256.to_owned()),
        };
        plan.check_shared_layout(n::prog::PROG_HBM_SHARED_BASE, super::nic_card::SHARED_BYTES_UNIFIED_NET, true)?;
        Ok(plan)
    }

    fn command_offset(&self) -> u64 {
        if self.modules.len()>4 { LARGE_EDMA_BASE_OFF } else { SHARED_EDMA_BASE_OFF }
    }

    // Worst interior symmetric step includes three trigger clears. This
    // also bounds the shorter sender and receiver lists in asymmetric modes.
    fn batch_steps(&self) -> u32 {
        let words = 42 + 6 * self.max_rx_peers as u32 + 6 * u32::from(self.pace_bytes!=0);
        BATCH_STEPS.min(STATIC_DESC_MAX / (words * 4))
    }

    fn check_shared_layout(&self, core: u32, bytes: u64, standalone: bool) -> Result<()> {
        let ports = 3 * (self.modules.len()-1) as u64;
        let table_end = ports * SHARED_TABLE_STRIDE;
        let required = if standalone {
            let batches = self.steps.div_ceil(self.batch_steps());
            if table_end > self.command_offset() || batches>32 {
                return Err("standalone NIC tables overlap commands or exceed 32 eDMA jobs".into());
            }
            self.command_offset() + u64::from(batches) * SHARED_EDMA_BATCH_STRIDE
        } else {
            let scale = if self.modules.len()>4 {ExchangeScale::QualifyFiveToEight} else {ExchangeScale::Standard};
            if table_end * u64::from(n::prog::PROG_SLOTS) > scale.table_bytes() {
                return Err("resident NIC tables exceed reservation".into());
            }
            scale.table_bytes()
        };
        if !core.is_multiple_of(4096) || !hbm_shared_ok(core,0,self.steps) ||
            bytes<required || bytes>u64::from(n::prog::PROG_HBM_SHARED_END.saturating_sub(core)) {
            return Err(format!("hbm_shared at {core:#x} has {bytes} bytes, need {required} in region 5").into());
        }
        Ok(())
    }

    pub fn expected_arrivals_for_card(&self, card_idx: usize) -> u32 {
        match self.roles[card_idx] {
            CardRole::PayloadSender { .. } => 1,
            CardRole::PayloadReceiver { sender_count } => (sender_count as u32) * 3,
            CardRole::SymmetricPeer { peer_count } => (peer_count as u32) * 3,
        }
    }

    pub fn active_trig_lanes_for_card(&self, card_idx: usize) -> Vec<u32> {
        match self.roles[card_idx] {
            CardRole::PayloadReceiver { .. } => vec![0],
            CardRole::PayloadSender { .. } | CardRole::SymmetricPeer { .. } => vec![0, 1, 2],
        }
    }

    pub fn active_ports_from(&self, card_idx: usize) -> Vec<ActivePortPlan> {
        self.active_ports
            .iter()
            .copied()
            .filter(|p| p.src_card == card_idx)
            .collect()
    }

    /// Both directed QP endpoints for every unique physical link.
    /// Every payload port on `(src -> dst, sub)` requires a connected QP on both sides
    /// `(src -> dst, sub)` and `(dst -> src, sub)` even when only one side sends on `sub`.
    pub fn required_qp_links(&self) -> Vec<(usize, usize, u8, ScaleUpLink)> {
        let mut pairs = BTreeSet::new();
        for p in &self.active_ports {
            let (a, b) = if p.src_card < p.dst_card {
                (p.src_card, p.dst_card)
            } else {
                (p.dst_card, p.src_card)
            };
            pairs.insert((a, b, p.sub_nic));
        }
        let mut out = Vec::with_capacity(pairs.len() * 2);
        for (a, b, sub) in pairs {
            let fwd = hls2_peer_links(self.modules[a], self.modules[b]).unwrap()[usize::from(sub)];
            let rev = hls2_peer_links(self.modules[b], self.modules[a]).unwrap()[usize::from(sub)];
            out.push((a, b, sub, fwd));
            out.push((b, a, sub, rev));
        }
        out
    }

    pub fn format_dry_run(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(
            s,
            "DRY-RUN g2cf-net prog-exchange (no accelerator opened, zero wire traffic)"
        );
        let _ = writeln!(
            s,
            "  Mode          : {} | modules={:?} | steps={} | wait_armed={} | pace_us={} (on-card LIN_DMA {} B)",
            self.mode.as_str(),
            self.modules,
            self.steps,
            self.wait_armed,
            self.pace_us,
            self.pace_bytes
        );
        let _ = writeln!(
            s,
            "  Firmware pin  : eng_g2cf_nic_scale_up.bin (nic-up-prog, CAP_WTD_PROG, sha256={})",
            self.expected_sha256
        );
        let _ = writeln!(
            s,
            "  SCAL override : crates/g2cf-exec/compute-net.json (g2cf_net_sos 768..=831, g2cf_net_monitors 768..=815)"
        );
        let _ = writeln!(
            s,
            "  Ownership     : exclusive exchange domain (helper roles on NIC ARCs & local network_edma_0 copies refused)"
        );
        let _ = writeln!(
            s,
            "  Sizes (bytes) : {:?} (includes 14 KiB=14336, 56 KiB=57344, and non-multiple-of-3 tails)",
            self.sizes
        );
        let _ = writeln!(
            s,
            "  HBM / card    : {} MiB global_hbm (>=128 MiB guard) + 2 MiB hbm_shared",
            self.hbm_layout.total_hbm_bytes >> 20
        );
        let _ = writeln!(
            s,
            "  SOB bounds    : arr<= {} (drain_write<= {}), trig<= {}, local_ack/port<= {}/{} (all << 32767)",
            self.sob_bounds.max_arr_per_card,
            self.sob_bounds.max_drain_arr_write,
            self.sob_bounds.max_trig_per_card,
            self.sob_bounds.max_local_ack_per_port,
            PROG_MAX_LOCAL_SOBS
        );
        let _ = writeln!(s, "  eDMA layout   : table_end={} command_offset={} batch_steps={} jobs={}",
            (self.modules.len()-1) as u64*3*SHARED_TABLE_STRIDE,self.command_offset(),
            self.batch_steps(),self.steps.div_ceil(self.batch_steps()));
        let _ = writeln!(s, "  Roles & ports :");
        for (c, &m) in self.modules.iter().enumerate() {
            let role_s = match self.roles[c] {
                CardRole::PayloadSender { dst_card } => {
                    format!("sender -> mod {} (3 payload ports, awaits 64B return ack)", self.modules[dst_card])
                }
                CardRole::PayloadReceiver { sender_count } => {
                    format!("receiver <- {sender_count} sender(s) ({} payload arrivals, returns 64B ack)", sender_count * 3)
                }
                CardRole::SymmetricPeer { peer_count } => {
                    format!("symmetric peer ({peer_count} peer(s), {} payload ports, {} arrivals/step)", peer_count * 3, peer_count * 3)
                }
            };
            let _ = writeln!(
                s,
                "    card {c} (mod {m}): {role_s} | hw_mask={:#010x}",
                self.hw_port_masks[c]
            );
        }
        let _ = writeln!(s, "  Directed active NIC programs ({} total):", self.active_ports.len());
        for p in &self.active_ports {
            let kind = if p.is_payload { "payload" } else { "ret_ack64B" };
            let _ = writeln!(
                s,
                "    mod {} HW {:>2} -> mod {} HW {:>2} (sub={}, lane={}, kind={})",
                self.modules[p.src_card],
                p.link.local_port,
                self.modules[p.dst_card],
                p.link.remote_port,
                p.sub_nic,
                p.trig_lane,
                kind
            );
        }
        let _ = writeln!(
            s,
            "  Safety        : timeout={} s | destroy_qp-first teardown | post-close 90 s reset check",
            self.timeout_secs
        );
        let _ = writeln!(
            s,
            "  Exit codes    : 0=PASS | 1=CLI error | 2=FAIL (drained) | 3=HW_ERROR (drained) | 4=NOT_DRAINED"
        );
        s
    }
}

/// Deterministic unique payload byte for `(size_idx, src_card, step, offset)`.
///
/// For any fixed `(size_idx, src_card, offset)`:
/// - `poison_byte(size_idx, src_card, offset)` uses `step_tag = 0`,
/// - steps `0..=253` use distinct non-zero `step_tag = (step % 254) + 1`,
/// - later steps carry the wrap count on alternate bytes,
///
/// so every step `0..200` differs from poison AND from every other step at **every single byte**.
#[inline]
pub const fn exchange_pattern_byte(size_idx: u8, src_card: u8, step: u32, offset: usize) -> u8 {
    // Preserve the original 254-step digit cycle. Even and odd
    // offsets carry distinct digits so the same-bank predecessor and a
    // full 254-step-old shard cannot both match.
    let digit = if offset & 1 == 0 { step % 254 } else { (step % 254 + step / 254) % 254 };
    let step_tag = digit as u8 + 1;
    let base = exchange_poison_byte(size_idx, src_card, offset);
    base ^ step_tag
}

/// Deterministic poison byte distinct from every step at every offset.
#[inline]
pub const fn exchange_poison_byte(size_idx: u8, src_card: u8, offset: usize) -> u8 {
    let sm = size_idx.wrapping_add(1).wrapping_mul(0x1d);
    // Vary the sender salt across each four-byte word so that a
    // different sender and step cannot cancel each other under XOR.
    let salt = src_card.wrapping_add(1).wrapping_mul(0x37);
    let cm = if offset & 2 == 0 { salt } else { salt.rotate_left(1) };
    let o0 = (offset as u8).wrapping_mul(0x9d);
    let o1 = ((offset >> 8) as u8).wrapping_mul(0x53);
    let o2 = ((offset >> 16) as u8).wrapping_mul(0x1f);
    sm ^ cm ^ o0 ^ o1 ^ o2 ^ 0x5c
}

pub fn build_tx_buffer(size_idx: u8, src_card: u8, step: u32, payload_bytes: usize) -> Vec<u8> {
    (0..payload_bytes)
        .map(|off| exchange_pattern_byte(size_idx, src_card, step, off))
        .collect()
}

pub fn build_rx_poison_buffer(size_idx: u8, src_card: u8, aligned_bytes: usize) -> Vec<u8> {
    (0..aligned_bytes)
        .map(|off| exchange_poison_byte(size_idx, src_card, off))
        .collect()
}

fn encode_waiter_arm_word(sob_id: u32, target: u32) -> u32 {
    let mask = 0xffu32 ^ (1u32 << (sob_id & 7));
    ((sob_id >> 3) & 0xff) | (mask << 8) | (target << 17)
}

/// Build the `steps`-entry resident descriptor table for one active port on `src_card`
/// for payload size `payload_bytes`.
pub fn build_port_descs(
    plan: &ProgExchangePlan,
    port: ActivePortPlan,
    payload_bytes: u32,
    src_hbm_va: u64,
    dst_hbm_va: u64,
) -> Result<Vec<WtdDesc>> {
    let (stripe_off, stripe_len) = if port.is_payload {
        let stripes = plan_stripes(payload_bytes, 3, 1)?;
        if stripes.len() != 3 {
            return Err(format!("expected 3 stripes for {payload_bytes} B, got {}", stripes.len()).into());
        }
        stripes[usize::from(port.sub_nic)]
    } else {
        (0u32, RETURN_ACK_BYTES)
    };
    let mut descs = Vec::with_capacity(plan.steps as usize);
    for k in 0..plan.steps {
        let local_addr = if port.is_payload {
            plan.hbm_layout.tx_addr(src_hbm_va, k) + u64::from(stripe_off)
        } else {
            src_hbm_va + plan.hbm_layout.ack_src_off
        };
        let remote_addr = if port.is_payload {
            plan.hbm_layout
                .rx_addr(dst_hbm_va, k & 1, port.dst_rx_slot, plan.max_rx_peers)
                + u64::from(stripe_off)
        } else {
            dst_hbm_va + plan.hbm_layout.ack_dst_off
        };
        let arr_lbw = if (k & 1) == 0 {
            PROG_ARR0_LBW
        } else {
            PROG_ARR1_LBW
        };
        let mut flags = WTD_FLAG_REMOTE_SOB | WTD_FLAG_WAIT_FENCE;
        if step_uses_ackreq(k, plan.steps) {
            flags |= WTD_FLAG_ACKREQ | WTD_FLAG_LOCAL_SOB;
        }
        descs.push(WtdDesc::write_linear(
            k,
            local_addr,
            remote_addr,
            stripe_len,
            flags,
            arr_lbw,
            SOB_ADD_ONE,
            k % 3,
            1,
            0,
        ));
    }
    Ok(descs)
}

/// Build one 5-engine static `compute_edma` batch for `card_idx` covering exchanges
/// `batch_start..batch_end` of `plan.steps` at `payload_bytes`.
///
/// On EVERY receiver or symmetric peer, `DCORE0_EDMA_0` issues `LIN_DMA` copying
/// `RX_BUF[k & 1][slot] -> SNAP_BUF[k][slot]` immediately after `CP_FENCE3` releases
/// (before decrementing `arr`, clearing `trig`, or releasing the next exchange), and
/// subtracts `arr[k & 1] -= T` via the shared `sob_sub` encoder (`EB=1` guarantees
/// every snapshot copy finished before the next step triggers).
pub fn build_card_edma_batch(
    plan: &ProgExchangePlan,
    card_idx: usize,
    payload_bytes: u32,
    batch_start: u32,
    batch_end: u32,
    hbm_va: u64,
) -> Result<[Vec<u32>; 5]> {
    edma_batch(plan,card_idx,payload_bytes,batch_start,batch_end,hbm_va,false)
}

fn edma_batch(plan: &ProgExchangePlan, card_idx: usize, payload_bytes: u32,
    batch_start: u32, batch_end: u32, hbm_va: u64, direct: bool) -> Result<[Vec<u32>;5]> {
    if batch_start >= batch_end
        || batch_end > plan.steps
        || batch_end - batch_start > plan.batch_steps()
    {
        return Err("invalid prog-exchange compute_edma batch range".into());
    }
    let expected_arr = plan.expected_arrivals_for_card(card_idx);
    let arr_sub_word = sob_sub(u16::try_from(expected_arr)?)
        .map_err(|e| format!("invalid arr_sub({expected_arr}): {e}"))?;
    let waiter_arm_addr = sm2_mon_arm_lbw64(NET_MON_BASE + MON_WAITER_IDX)
        .map_err(|e| format!("waiter monitor address error: {e:?}"))?;
    let arr0_arm = encode_waiter_arm_word(NET_SOB_BASE + SOB_ARR0_IDX, expected_arr);
    let arr1_arm = encode_waiter_arm_word(NET_SOB_BASE + SOB_ARR1_IDX, expected_arr);
    let copy_bytes = aligned_copy_bytes(payload_bytes);
    let ts_base = hbm_va + plan.hbm_layout.ts_off;
    let role = plan.roles[card_idx];
    let rx_count = plan.rx_senders[card_idx].len();
    let pace_copy = if plan.pace_bytes > 0
        && !matches!(role, CardRole::PayloadReceiver { .. })
    {
        Some((
            hbm_va + plan.hbm_layout.pace_src_off,
            hbm_va + plan.hbm_layout.pace_dst_off,
            plan.pace_bytes,
        ))
    } else {
        None
    };
    let trig_bases: [u32; 3] = [
        trig_base_for_lane(0).unwrap(),
        trig_base_for_lane(1).unwrap(),
        trig_base_for_lane(2).unwrap(),
    ];

    let mut eng0 = Vec::with_capacity((batch_end - batch_start) as usize * 66 + 8);
    for k in batch_start..batch_end {
        let ts_start = ts_base + u64::from(k) * (TS_PAIR_STRIDE as u64);
        let ts_end = ts_start + 128;
        let bank = k & 1;
        let (arr_lbw, arm_val) = if bank == 0 {
            (PROG_ARR0_LBW, arr0_arm)
        } else {
            (PROG_ARR1_LBW, arr1_arm)
        };
        let cur_tb = k % 3;
        let prev_tb = if k > 0 { (k - 1) % 3 } else { 0 };

        match role {
            CardRole::PayloadSender { .. } => {
                // 1. Arm waiter for return 64 B ack on arr[k & 1] >= 1 (EB=1 finishes prior pace).
                eng0.extend_from_slice(&[
                    arm_val,
                    PKT_MSG_LONG_EB_MB_CTL,
                    waiter_arm_addr as u32,
                    (waiter_arm_addr >> 32) as u32,
                ]);
                // 2. Record 50 MHz t_start[k] immediately before raising 3 forward triggers.
                eng0.extend_from_slice(&[
                    0,
                    PKT_TS_MB_CTL,
                    ts_start as u32,
                    (ts_start >> 32) as u32,
                ]);
                // 3. Raise trig[0..=2][k % 3] += 1 (launches all 3 payload stripes).
                for &trig_base in &trig_bases {
                    let trig_lbw = trig_base + (cur_tb << 2);
                    eng0.extend_from_slice(&[SOB_ADD_ONE, PKT_MSG_LONG_MB_CTL, trig_lbw, LBW_HI32]);
                }
                // 4. Stall on CP_FENCE3 until receiver's 64 B return ack arrives.
                eng0.extend_from_slice(&qman_fence3());
                // 5. Record 50 MHz t_end[k] (single-card round-trip!).
                eng0.extend_from_slice(&[0, PKT_TS_MB_CTL, ts_end as u32, (ts_end >> 32) as u32]);
                // 6. Subtract arr[k & 1] -= 1 (shared SOB_SUB_ONE).
                eng0.extend_from_slice(&[SOB_SUB_ONE, PKT_MSG_LONG_MB_CTL, arr_lbw, LBW_HI32]);
                // 7. Clear prior trigger banks (safe: receiver saw k before returning ack k).
                if k > 0 {
                    for &trig_base in &trig_bases {
                        let trig_prev = trig_base + (prev_tb << 2);
                        eng0.extend_from_slice(&[0, PKT_MSG_LONG_MB_CTL, trig_prev, LBW_HI32]);
                    }
                }
                // 8. Optional on-card pace LIN_DMA before next step.
                if let Some((psrc, pdst, pbytes)) = pace_copy
                    && k + 1 < plan.steps
                {
                    eng0.extend_from_slice(&[
                        pbytes,
                        PKT_LIN_DMA_MB_CTL,
                        psrc as u32,
                        (psrc >> 32) as u32,
                        pdst as u32,
                        (pdst >> 32) as u32,
                    ]);
                }
            }
            CardRole::PayloadReceiver { .. } => {
                // 1. Arm waiter for all S*3 payload arrivals on arr[k & 1] >= S*3.
                eng0.extend_from_slice(&[
                    arm_val,
                    PKT_MSG_LONG_EB_MB_CTL,
                    waiter_arm_addr as u32,
                    (waiter_arm_addr >> 32) as u32,
                ]);
                // 2. Stall on CP_FENCE3 until all S senders' stripes arrive (in any order).
                eng0.extend_from_slice(&qman_fence3());
                // 3. Record 50 MHz t_rx_wake[k] immediately on release.
                eng0.extend_from_slice(&[
                    0,
                    PKT_TS_MB_CTL,
                    ts_start as u32,
                    (ts_start >> 32) as u32,
                ]);
                // 4. Copy EVERY received peer buffer RX_BUF[k&1][slot] -> SNAP_BUF[k][slot] immediately!
                for slot in 0..rx_count {
                    let src = plan.hbm_layout.rx_addr(hbm_va, bank, slot, plan.max_rx_peers);
                    let dst = plan.hbm_layout.snap_addr(hbm_va, k, slot, plan.max_rx_peers);
                    eng0.extend_from_slice(&[
                        copy_bytes,
                        PKT_LIN_DMA_MB_CTL,
                        src as u32,
                        (src >> 32) as u32,
                        dst as u32,
                        (dst >> 32) as u32,
                    ]);
                }
                // 5. Record 50 MHz t_rx_done[k] with EB=1 so all snapshot copies finish BEFORE ack!
                eng0.extend_from_slice(&[
                    0,
                    PKT_TS_EB_MB_CTL,
                    ts_end as u32,
                    (ts_end >> 32) as u32,
                ]);
                // 6. Subtract arr[k & 1] -= S*3 (shared sob_sub).
                eng0.extend_from_slice(&[arr_sub_word, PKT_MSG_LONG_MB_CTL, arr_lbw, LBW_HI32]);
                // 7. Clear prior return-ack trigger bank (safe: senders could not send k before receiving ack k-1).
                if k > 0 {
                    let trig_prev = trig_bases[0] + (prev_tb << 2);
                    eng0.extend_from_slice(&[0, PKT_MSG_LONG_MB_CTL, trig_prev, LBW_HI32]);
                }
                // 8. Raise return-ack trigger trig[0][k % 3] += 1 (releases 64 B ack to all senders).
                //    (Final step's trig[0][(steps-1)%3] is cleared by host after NIC ARC drains.)
                let trig_cur = trig_bases[0] + (cur_tb << 2);
                eng0.extend_from_slice(&[SOB_ADD_ONE, PKT_MSG_LONG_MB_CTL, trig_cur, LBW_HI32]);
            }
            CardRole::SymmetricPeer { .. } => {
                // 1. Arm waiter for all P*3 peer arrivals on arr[k & 1] >= P*3 (EB=1 finishes prior pace).
                eng0.extend_from_slice(&[
                    arm_val,
                    PKT_MSG_LONG_EB_MB_CTL,
                    waiter_arm_addr as u32,
                    (waiter_arm_addr >> 32) as u32,
                ]);
                // 2. Record 50 MHz t_start[k] immediately before raising 3 trigger lanes.
                eng0.extend_from_slice(&[
                    0,
                    PKT_TS_MB_CTL,
                    ts_start as u32,
                    (ts_start >> 32) as u32,
                ]);
                if direct {
                    // No NIC is armed. Supply the same threshold in one
                    // local message to time the monitor/fence return path.
                    let arrival = n::sm2::sob_add(i16::try_from(expected_arr)?)
                        .map_err(|e| format!("invalid direct arrival {e:?}"))?;
                    eng0.extend_from_slice(&[arrival,PKT_MSG_LONG_MB_CTL,arr_lbw,LBW_HI32]);
                } else {
                    for &trig_base in &trig_bases {
                        let trig_lbw = trig_base + (cur_tb << 2);
                        eng0.extend_from_slice(&[SOB_ADD_ONE, PKT_MSG_LONG_MB_CTL, trig_lbw, LBW_HI32]);
                    }
                }
                // 4. Stall on CP_FENCE3 until all P*3 stripes from all peers arrive (in any order).
                eng0.extend_from_slice(&qman_fence3());
                // 5. Record 50 MHz t_end[k] immediately on release (excludes local snapshot copy!).
                eng0.extend_from_slice(&[0, PKT_TS_MB_CTL, ts_end as u32, (ts_end >> 32) as u32]);
                // 6. Copy EVERY received peer buffer RX_BUF[k&1][slot] -> SNAP_BUF[k][slot] immediately!
                for slot in 0..rx_count {
                    let src = plan.hbm_layout.rx_addr(hbm_va, bank, slot, plan.max_rx_peers);
                    let dst = plan.hbm_layout.snap_addr(hbm_va, k, slot, plan.max_rx_peers);
                    eng0.extend_from_slice(&[
                        copy_bytes,
                        PKT_LIN_DMA_MB_CTL,
                        src as u32,
                        (src >> 32) as u32,
                        dst as u32,
                        (dst >> 32) as u32,
                    ]);
                }
                // 7. Subtract arr[k & 1] -= P*3 with EB=1 so all snapshot copies complete
                //    BEFORE next step's trigger (prevents rx_buf overwrite & ensures final CG safety!).
                eng0.extend_from_slice(&[arr_sub_word, PKT_MSG_LONG_EB_MB_CTL, arr_lbw, LBW_HI32]);
                // 8. Clear prior trigger banks (k > 0; final step's trig is cleared by host
                //    after all local NIC ARCs finish prog_complete == seq, Theorem 2).
                if k > 0 {
                    for &trig_base in &trig_bases {
                        let trig_prev = trig_base + (prev_tb << 2);
                        eng0.extend_from_slice(&[0, PKT_MSG_LONG_MB_CTL, trig_prev, LBW_HI32]);
                    }
                }
                // 9. Optional on-card pace LIN_DMA before next step.
                if let Some((psrc, pdst, pbytes)) = pace_copy
                    && k + 1 < plan.steps
                {
                    eng0.extend_from_slice(&[
                        pbytes,
                        PKT_LIN_DMA_MB_CTL,
                        psrc as u32,
                        (psrc >> 32) as u32,
                        pdst as u32,
                        (pdst >> 32) as u32,
                    ]);
                }
            }
        }
    }

    if eng0.len() % 2 != 0 {
        eng0.extend_from_slice(&qman_nop());
    }
    let words = eng0.len();
    let program_bytes = words * 4;
    if program_bytes >= (1 << 13) || !program_bytes.is_multiple_of(8) {
        return Err(format!(
            "compute_edma batch {program_bytes} B exceeds 13-bit STATIC_DESC limit (<8192 B)"
        )
        .into());
    }
    let mut nop_prog = Vec::with_capacity(words);
    for _ in 0..(words / 2) {
        nop_prog.extend_from_slice(&qman_nop());
    }
    Ok([
        eng0,
        nop_prog.clone(),
        nop_prog.clone(),
        nop_prog.clone(),
        nop_prog,
    ])
}

/// Measured result for one payload size across all cards.
#[derive(Clone, Debug)]
pub struct SizeCaseReport {
    pub bytes_per_peer: u32,
    pub total_rx_bytes_per_receiver: u64,
    pub wire_est_us: f64,
    pub steps: u32,
    pub primary_stats: CardClockStats,
    pub per_card_stats: Vec<(u8, String, CardClockStats)>,
    pub rx_copy_p50_us: Option<f64>,
    pub overhead_p50_us: f64,
    pub bytes_checked: u64,
    pub byte_mismatches: u64,
}

impl SizeCaseReport {
    pub fn format_lines(&self, mode: ExchangeMode) -> String {
        let mut s = String::new();
        let label = format!("{}_{}B", mode.as_str(), self.bytes_per_peer);
        let rest_p50 = self
            .primary_stats
            .rest
            .map_or(self.primary_stats.p50_us(), |r| r.p50_us());
        let rest_p99 = self
            .primary_stats
            .rest
            .map_or(self.primary_stats.p99_us(), |r| r.p99_us());
        let rest_max = self
            .primary_stats
            .rest
            .map_or(self.primary_stats.max_us(), |r| r.max_us());
        let extra = match mode {
            ExchangeMode::OneWay | ExchangeMode::FanIn => format!(
                " rtt_rest_p50/p99/max={rest_p50:.3}/{rest_p99:.3}/{rest_max:.3} rx_copy_p50_us={:.3} wire_3p_est_us={:.3} est_one_way_overhead_us={:.3}",
                self.rx_copy_p50_us.unwrap_or(0.0),
                self.wire_est_us,
                self.overhead_p50_us
            ),
            ExchangeMode::BothWays | ExchangeMode::AllToAll => format!(
                " rest_p50/p99/max={rest_p50:.3}/{rest_p99:.3}/{rest_max:.3} wire_3p_est_us={:.3} overhead_p50_us={:.3}",
                self.wire_est_us,
                self.overhead_p50_us
            ),
        };
        let _ = writeln!(
            s,
            "CASE {:<20} bytes_per_peer={:>7} rx_bytes_per_step={:>7} steps={:>3} bytes_checked={:>10} mismatches={}{extra}",
            label,
            self.bytes_per_peer,
            self.total_rx_bytes_per_receiver,
            self.steps,
            self.bytes_checked,
            self.byte_mismatches
        );
        for (mod_id, role_tag, st) in &self.per_card_stats {
            let tag = format!("mod{mod_id}_{role_tag}");
            let _ = writeln!(s, "{}", st.format_lines(&tag));
        }
        s
    }
}

#[derive(Clone, Debug)]
pub struct ProgExchangeOutcome {
    pub wiring_links_verified: usize,
    pub cases: Vec<SizeCaseReport>,
    pub total_exchanges: u64,
    pub total_bytes_checked: u64,
    pub total_byte_mismatches: u64,
    pub drain: DrainState,
    pub behavior_error: Option<String>,
    pub hw_error: Option<String>,
    pub elapsed: Duration,
}

impl ProgExchangeOutcome {
    /// An undrained queue can still access device memory. Its mappings must
    /// then outlive the run, until the process exits.
    fn retains_mappings(&self) -> bool {
        self.drain == DrainState::NotDrained
    }

    /// Keep the first error in front. It explains the ones that follow.
    fn add_hw_error(&mut self, error: String) {
        self.hw_error = Some(match self.hw_error.take() {
            Some(first) => format!("{first}; {error}"),
            None => error,
        });
    }

    pub fn exit_code(&self) -> u8 {
        if self.drain == DrainState::NotDrained {
            return EXIT_NOT_DRAINED;
        }
        if self.total_byte_mismatches > 0 || self.behavior_error.is_some() {
            return EXIT_FAIL;
        }
        if self.hw_error.is_some() {
            return EXIT_HW_ERROR;
        }
        EXIT_PASS
    }

    pub fn verdict_str(&self) -> &'static str {
        match self.exit_code() {
            EXIT_PASS => "PASS",
            EXIT_FAIL => "FAIL",
            EXIT_HW_ERROR => "HW_ERROR",
            _ => "NOT_DRAINED",
        }
    }
}

/// Hardware/offline fabric abstraction so every card's encoded QMAN words, NIC ring
/// slots, wire transfers, SOB arithmetic, fault/teardown paths, and mutations are
/// executed verbatim offline.
pub trait ProgExchangeFabric {
    fn card_count(&self) -> usize;
    fn hbm_va(&self, card: usize) -> u64;
    fn hbm_bytes(&self, card: usize) -> u32;
    fn sram_pool(&self, _card: usize) -> (u32, u32) { (0, 0) }
    fn qps_closed_cleanly(&self) -> bool { true }
    fn shared_device_va(&self, card: usize) -> u64;
    fn shared_core_addr(&self, card: usize) -> u32;
    fn shared_bytes(&self, card: usize) -> u64;

    fn qpn(&self, src: usize, dst: usize, sub: u8) -> Result<u32>;
    fn read_ctrl(&self, card: usize, hw_port: u8) -> Result<n::Ctrl>;
    fn read_ctrl_status(&self, card: usize, hw_port: u8) -> Result<(u32, u32)> {
        let ctrl = self.read_ctrl(card, hw_port)?;
        Ok((ctrl.state, ctrl.fault))
    }
    fn read_prog_ctrl(&self, card: usize, hw_port: u8) -> Result<ProgCtrl>;
    fn read_prog_idle_snapshot(&self, card: usize, hw_port: u8) -> Result<(u32, u32, u32, u64)> {
        let pc = self.read_prog_ctrl(card, hw_port)?;
        Ok((pc.arm, pc.complete, pc.state, pc.pulses()))
    }
    fn read_prog_run_status(&self, card: usize, hw_port: u8) -> Result<(u32, u32)> {
        let pc = self.read_prog_ctrl(card, hw_port)?;
        Ok((pc.issued, pc.state))
    }
    fn read_prog_armed_status(&self, card: usize, hw_port: u8) -> Result<(u32, u32, u32, u32)> {
        let pc = self.read_prog_ctrl(card, hw_port)?;
        Ok((pc.issued, pc.active_prog, pc.active_gen, pc.state))
    }
    fn read_prog_done_status(&self, card: usize, hw_port: u8) -> Result<(u32, u32)> {
        let pc = self.read_prog_ctrl(card, hw_port)?;
        Ok((pc.complete, pc.state))
    }
    fn read_prog_completion_counts(&self, card: usize, hw_port: u8) -> Result<(u32, u64)> {
        let pc = self.read_prog_ctrl(card, hw_port)?;
        Ok((pc.completed_exchanges, pc.pulses()))
    }
    fn read_prog_dir_entry(&self, card: usize, hw_port: u8, prog_id: u32) -> Result<ProgDirEntry>;
    fn read_prog_dir_header(&self, card: usize, hw_port: u8, prog_id: u32) -> Result<(u32, u32)> {
        let entry = self.read_prog_dir_entry(card, hw_port, prog_id)?;
        Ok((entry.prog_gen, entry.valid))
    }
    fn read_prog_markers(&self, card: usize, hw_port: u8) -> Result<[u32; 8]>;
    fn write_owner(&mut self, card: usize, hw_port: u8, owner: n::Owner) -> Result<()>;
    fn write_wtd_lease(&mut self, card: usize, hw_port: u8, lease: WtdLease) -> Result<()>;
    fn write_mode(&mut self, card: usize, hw_port: u8, mode: u32) -> Result<()>;
    fn publish_bind(&mut self, card: usize, hw_port: u8, cookie: u32) -> Result<()>;
    fn write_wtd_cmd(&mut self, card: usize, hw_port: u8, cmd: WtdCmd) -> Result<()>;
    fn publish_wtd_arm(&mut self, card: usize, hw_port: u8, seq: u32) -> Result<()>;
    fn read_wtd_complete(&self, card: usize, hw_port: u8) -> Result<u32>;
    fn write_prog_cmd(&mut self, card: usize, hw_port: u8, cmd: ProgCmd) -> Result<()>;
    fn publish_prog_arm(&mut self, card: usize, hw_port: u8, seq: u32) -> Result<()>;

    fn read_sob(&self, card: usize, idx: u32) -> Result<u32>;
    fn write_sob(&mut self, card: usize, idx: u32, raw_val: u32) -> Result<()>;
    fn clear_sob(&mut self, card: usize, idx: u32) -> Result<()>;
    fn clear_all_sobs(&mut self, card: usize) -> Result<()>;
    fn read_mon_status(&self, card: usize, mon_idx: u32) -> Result<u32>;
    fn configure_monitor_unarmed(&mut self, card: usize, cfg: MonitorArmConfig) -> Result<u32>;
    fn retire_nic_monitors_only(&mut self, card: usize) -> Result<usize>;
    fn retire_armed_monitors(&mut self, card: usize) -> Result<usize>;
    fn audit_pool_monitors_idle(&self, card: usize) -> Result<Vec<u32>>;

    fn upload(&mut self, card: usize, dst_va: u64, data: &[u8]) -> Result<()>;
    fn download(&mut self, card: usize, src_va: u64, bytes: usize) -> Result<Vec<u8>>;
    fn upload_compute_edma_programs(
        &mut self,
        card: usize,
        shared_offset: u64,
        programs: &[Vec<u32>; 5],
    ) -> Result<Job>;
    fn dispatch_compute_edma_chain(&mut self, card: usize, jobs: &[Job]) -> Result<u64>;
    /// Fails at once when a stop was requested.
    fn wait_compute_cg(&mut self, card: usize, target: u64, timeout: Duration) -> Result<bool>;
    /// Teardown wait: keeps going after a stop request.
    fn drain_compute_cg(&mut self, card: usize, target: u64, timeout: Duration) -> Result<bool>;

    /// uncoordinated teardown step 2: destroy all QPs on all cards FIRST
    /// (`QPS_RESET`, QPC `VALID=0`) so zero parked wire packets can ever be transmitted.
    fn destroy_all_qps(&mut self);
    fn check_async_errors(&self, card: usize) -> Result<()>;
    fn verify_non_interference(&self) -> Result<()>;
    fn check_stop(&self) -> Result<()>;
    /// Optional simulation hook (no-op on live hardware; advances wire/QMAN step in fakes).
    fn poll_progress(&mut self) -> Result<()> {
        Ok(())
    }
}

mod timing;
use timing::Path as TimingPath;
mod transport;
pub(in crate::runtime) use transport::{check_closed, check_released};
use transport::*;

/// Execute the full multi-card `prog-exchange` plan on any [`ProgExchangeFabric`].
pub fn execute_prog_exchange(
    plan: &ProgExchangePlan,
    fab: &mut impl ProgExchangeFabric,
) -> ProgExchangeOutcome {
    execute_cases(plan,fab,None)
}

fn execute_cases<F: ProgExchangeFabric>(plan: &ProgExchangePlan, fab: &mut F,
    sample: Option<timing::Sample<F>>) -> ProgExchangeOutcome {
    let start = Instant::now();
    let hard_deadline = start + Duration::from_secs(plan.timeout_secs);
    let n_cards = plan.modules.len();
    let mut port_seqs: BTreeMap<(usize, u8), u32> = BTreeMap::new();
    let mut active_cgs: Vec<Option<u64>> = vec![None; n_cards];
    let mut wiring_links_verified = 0usize;
    let mut cases = Vec::new();
    let mut total_exchanges = 0u64;
    let mut total_bytes_checked = 0u64;
    let mut total_byte_mismatches = 0u64;
    let mut behavior_error: Option<String> = None;
    let mut hw_error: Option<String> = None;

    if let Err(error) = check_arenas(plan,fab,true) {
        return ProgExchangeOutcome {wiring_links_verified,cases,total_exchanges,total_bytes_checked,
            total_byte_mismatches,drain:DrainState::NotNeeded,behavior_error,
            hw_error:Some(error.to_string()),elapsed:start.elapsed()};
    }
    let run_res: std::result::Result<(), (bool, String)> = (|| {
        let bound_meta = bind_and_probe(plan, fab, hard_deadline, &mut wiring_links_verified, true)?;

        // ---- Stage 3: Execute every payload size as a full card-started chained run ----
        let trials = if sample.is_some() { timing::trials() }
            else { plan.sizes.iter().copied().map(timing::Trial::wire).collect() };
        let mut split = timing::Split::default();
        for (size_idx, trial) in trials.into_iter().enumerate() {
            let payload_bytes = trial.bytes;
            let control = trial.path!=TimingPath::Wire;
            let direct = trial.path==TimingPath::Direct;
            let ports = if direct { &[][..] } else { &plan.active_ports[..] };
            let exp_local_acks = if control {0} else {expected_local_acks(plan.steps)};
            let size_u8 = size_idx as u8;
            let aligned = aligned_copy_bytes(payload_bytes) as usize;
            let prog_slot = (size_idx as u32) % 24;

            // 3a. Upload unique TX patterns per (card, step, offset), pre-poison RX ping-pong
            //     banks + snapshot buffers + timestamp buffers on every card.
            let ts_bytes = (plan.steps as usize) * TS_PAIR_STRIDE;
            let mut ts_poison = vec![0u8; ts_bytes];
            for chunk in ts_poison.chunks_exact_mut(4) {
                chunk.copy_from_slice(&TS_POISON_WORD.to_le_bytes());
            }
            for c in 0..n_cards {
                let hbm_va = fab.hbm_va(c);
                fab.upload(c, hbm_va + plan.hbm_layout.ts_off, &ts_poison)
                    .map_err(|e| (false, format!("card {c} ts poison upload: {e}")))?;

                // Upload TX slots if this card sends payloads.
                if !matches!(plan.roles[c], CardRole::PayloadReceiver { .. }) {
                    let stride = plan.hbm_layout.tx_slot_stride as usize;
                    let mut tx_arena = vec![0u8; (plan.steps as usize) * stride];
                    for k in 0..plan.steps {
                        let pat = build_tx_buffer(size_u8, c as u8, k, payload_bytes as usize);
                        let off = (k as usize) * stride;
                        tx_arena[off..off + pat.len()].copy_from_slice(&pat);
                    }
                    fab.upload(c, hbm_va + plan.hbm_layout.tx_off, &tx_arena)
                        .map_err(|e| (false, format!("card {c} TX upload: {e}")))?;
                }

                // Poison RX ping-pong banks AND snapshot buffers if this card receives payloads.
                if !plan.rx_senders[c].is_empty() {
                    for bank in 0..2u32 {
                        for (slot, &src_c) in plan.rx_senders[c].iter().enumerate() {
                            let poison = build_rx_poison_buffer(size_u8, src_c as u8, aligned);
                            let dst = plan.hbm_layout.rx_addr(hbm_va, bank, slot, plan.max_rx_peers);
                            fab.upload(c, dst, &poison)
                                .map_err(|e| (false, format!("card {c} RX poison upload: {e}")))?;
                        }
                    }
                    let snap_stride = plan.hbm_layout.snap_slot_stride as usize;
                    let total_snap_slots = (plan.steps as usize) * plan.max_rx_peers;
                    let mut snap_poison = vec![0x99u8; total_snap_slots * snap_stride];
                    for k in 0..plan.steps as usize {
                        for (slot, &src_c) in plan.rx_senders[c].iter().enumerate() {
                            // A control must copy the unchanged RX poison.
                            let mut p = build_rx_poison_buffer(size_u8, src_c as u8, aligned);
                            if control { for b in &mut p { *b = !*b; } }
                            let base = (k * plan.max_rx_peers + slot) * snap_stride;
                            snap_poison[base..base + aligned].copy_from_slice(&p);
                        }
                    }
                    fab.upload(c, hbm_va + plan.hbm_layout.snap_off, &snap_poison)
                        .map_err(|e| (false, format!("card {c} SNAP poison upload: {e}")))?;
                }
            }

            // 3b. Build, validate, upload, and REGISTER resident descriptor tables on all active ports.
            let mut reg_gens: BTreeMap<(usize, u8), u32> = BTreeMap::new();
            let mut pulses_before: BTreeMap<(usize, u8), u64> = BTreeMap::new();
            for p in ports {
                let hw = p.link.local_port;
                let (owner, lease, _) = &bound_meta[&(p.src_card, hw)];
                let descs = if control {
                    timing::echo(plan.steps)
                } else {
                    build_port_descs(plan,*p,payload_bytes,fab.hbm_va(p.src_card),fab.hbm_va(p.dst_card))
                        .map_err(|e| (false,e.to_string()))?
                };
                let trig_base = trig_base_for_lane(p.trig_lane).unwrap();
                validate_desc_table(owner, lease, trig_base, &descs).map_err(|e| {
                    (
                        false,
                        format!("descriptor table failed validation card {} hw {hw}: {e:?}", p.src_card),
                    )
                })?;
                let crc = crc32c_descs(&descs);
                let table_off = (p.src_table_slot as u64) * SHARED_TABLE_STRIDE;
                let hbm_lo = fab.shared_core_addr(p.src_card) + table_off as u32;
                let raw = serialize_descs(&descs);
                fab.upload(
                    p.src_card,
                    fab.shared_device_va(p.src_card) + table_off,
                    &raw,
                )
                .map_err(|e| (false, format!("card {} hw {hw} table upload: {e}", p.src_card)))?;

                let key = (p.src_card, hw);
                let seq = next_seq(port_seqs.get(&key).copied().unwrap_or(0));
                port_seqs.insert(key, seq);
                let cmd = ProgCmd::register(
                    seq,
                    prog_slot,
                    hbm_lo,
                    plan.steps,
                    crc,
                    NET_MON_BASE + u32::from(hw),
                    trig_base,
                    0,
                );
                cmd.validate(owner,lease,bound_meta[&key].2,seq)
                    .map_err(|e| (false,format!("card {} hw {hw} invalid REGISTER {e:?}",p.src_card)))?;
                fab.write_prog_cmd(p.src_card, hw, cmd)
                    .map_err(|e| (false, e.to_string()))?;
                fab.publish_prog_arm(p.src_card, hw, seq)
                    .map_err(|e| (false, e.to_string()))?;
                let pc = wait_port_prog_idle(fab, p.src_card, hw, seq, hard_deadline, "REGISTER")
                    .map_err(|e| (false, e.to_string()))?;
                let dir = fab
                    .read_prog_dir_entry(p.src_card, hw, prog_slot)
                    .map_err(|e| (false, e.to_string()))?;
                if dir.valid != 1 || dir.count != plan.steps || dir.crc32 != crc {
                    return Err((
                        true,
                        format!("card {} hw {hw} REGISTER dir mismatch: {dir:?}", p.src_card),
                    ));
                }
                reg_gens.insert(key, pc.last_reg_gen);
                pulses_before.insert(key, pc.pulses());
            }

            // 3c. Build and upload chained compute_edma static batches on every card.
            let mut card_jobs: Vec<Vec<Job>> = vec![Vec::new(); n_cards];
            for (c, jobs) in card_jobs.iter_mut().enumerate().take(n_cards) {
                let hbm_va = fab.hbm_va(c);
                let mut offset = plan.command_offset();
                let mut bstart = 0u32;
                while bstart < plan.steps {
                    let bend = (bstart + plan.batch_steps()).min(plan.steps);
                    let progs =
                        edma_batch(plan,c,payload_bytes,bstart,bend,hbm_va,direct)
                            .map_err(|e| (false, e.to_string()))?;
                    let job = fab
                        .upload_compute_edma_programs(c, offset, &progs)
                        .map_err(|e| (false, format!("card {c} upload compute_edma: {e}")))?;
                    jobs.push(job);
                    offset += SHARED_EDMA_BATCH_STRIDE;
                    bstart = bend;
                }
            }

            let mut capture = sample.map(|read| timing::Capture::start(fab,n_cards,read,trial))
                .transpose().map_err(|e| (false,e.to_string()))?;

            // 3d. Issue ONE short DCCM LAUNCH command per active port across all cards.
            let mut launch_seqs: BTreeMap<(usize, u8), u32> = BTreeMap::new();
            for p in ports {
                let hw = p.link.local_port;
                let key = (p.src_card, hw);
                let prog_gen = reg_gens[&key];
                let seq = next_seq(port_seqs[&key]);
                port_seqs.insert(key, seq);
                launch_seqs.insert(key, seq);
                fab.write_prog_cmd(p.src_card, hw, ProgCmd::launch(seq, prog_slot, prog_gen))
                    .map_err(|e| (false, e.to_string()))?;
                fab.publish_prog_arm(p.src_card, hw, seq)
                    .map_err(|e| (false, e.to_string()))?;
            }

            // 3e. Default `--wait-armed`: wait until EVERY active port of EVERY card has armed
            //     its first slot (trig[lane][0]) BEFORE dispatching the first compute trigger!
            if plan.wait_armed {
                let arm_dl = hard_deadline.min(Instant::now() + Duration::from_secs(1));
                for p in ports {
                    let hw = p.link.local_port;
                    let watched_sob = G2CF_NET_SOB_BASE + NET_TRIG_OFFSET + p.trig_lane * 3;
                    loop {
                        fab.check_stop().map_err(|e| (false, e.to_string()))?;
                        fab.poll_progress().map_err(|e| (false, e.to_string()))?;
                        let ctrl = fab.read_ctrl(p.src_card, hw).map_err(|e| (false, e.to_string()))?;
                        if ctrl.fault != 0 {
                            return Err((
                                false,
                                format!("card {} hw {hw} ARC fault {} during pre-arm wait", p.src_card, ctrl.fault),
                            ));
                        }
                        let st = fab
                            .read_mon_status(p.src_card, u32::from(hw))
                            .map_err(|e| (false, e.to_string()))?;
                        if is_mon_status_armed_for_id(st, watched_sob) {
                            break;
                        }
                        if Instant::now() >= arm_dl {
                            return Err((
                                true,
                                format!(
                                    "card {} hw {hw} monitor {} did not arm for SOB {watched_sob} (status={st:#x})",
                                    p.src_card,
                                    NET_MON_BASE + u32::from(hw)
                                ),
                            ));
                        }
                        std::hint::spin_loop();
                    }
                }
            }

            // 3f. Dispatch ONE compute1 CCB chain per card (receivers first so waiters are live,
            //     then senders/peers). Zero host steps from here until all `steps` exchanges finish!
            let mut dispatch_order: Vec<usize> = (0..n_cards).collect();
            dispatch_order.sort_by_key(|&c| {
                if matches!(plan.roles[c], CardRole::PayloadReceiver { .. }) {
                    0u8
                } else {
                    1u8
                }
            });
            if trial.reverse { dispatch_order.reverse(); }
            for c in dispatch_order {
                if let Some(cap) = &mut capture { cap.submitting(c); }
                match fab.dispatch_compute_edma_chain(c, &card_jobs[c]) {
                    Ok(target) => active_cgs[c] = Some(target),
                    Err(e) => {
                        // A failed submission may still have reached the queue -> mark unknown so
                        // teardown refuses to clear SOBs.
                        active_cgs[c] = Some(CG_TARGET_UNKNOWN);
                        return Err((
                            false,
                            format!("card {c} dispatch_compute_edma_chain failed: {e}"),
                        ));
                    }
                }
                if let Some(cap) = &mut capture { cap.submitted(c); }
            }

            // 3g. Wait (bounded) for all cards' compute CGs, all active NIC ARCs, and all local ACKs.
            loop {
                fab.check_stop().map_err(|e| (false, e.to_string()))?;
                fab.poll_progress().map_err(|e| (false, e.to_string()))?;
                let mut all_cg_done = true;
                for (c, cg_slot) in active_cgs.iter_mut().enumerate().take(n_cards) {
                    fab.check_async_errors(c).map_err(|e| (false, e.to_string()))?;
                    if let Some(target) = *cg_slot {
                        let done = fab
                            .wait_compute_cg(c, target, Duration::from_millis(1))
                            .map_err(|e| (false, format!("card {c} compute CG wait: {e}")))?;
                        if done {
                            *cg_slot = None;
                        } else {
                            all_cg_done = false;
                        }
                    }
                }
                for p in ports {
                    let ctrl = fab
                        .read_ctrl(p.src_card, p.link.local_port)
                        .map_err(|e| (false, e.to_string()))?;
                    if ctrl.fault != 0 {
                        return Err((
                            false,
                            format!(
                                "card {} hw {} NIC ARC fault {} mid-run (size={payload_bytes})",
                                p.src_card, p.link.local_port, ctrl.fault
                            ),
                        ));
                    }
                }
                if all_cg_done {
                    break;
                }
                if Instant::now() >= hard_deadline {
                    let mut diag = String::new();
                    for (c, cg_slot) in active_cgs.iter().enumerate().take(n_cards) {
                        let a0 = fab.read_sob(c, SOB_ARR0_IDX).unwrap_or(0) & SOB_MAX_VAL;
                        let a1 = fab.read_sob(c, SOB_ARR1_IDX).unwrap_or(0) & SOB_MAX_VAL;
                        let _ = write!(diag, " card{c}(arr={a0},{a1},cg_open={})", cg_slot.is_some());
                    }
                    return Err((
                        false,
                        format!("timeout after {} s during size={payload_bytes}B:{diag}", plan.timeout_secs),
                    ));
                }
            }

            // Wait for every active NIC ARC to retire all `steps` markers & return to IDLE,
            // AND verify exact cumulative pulses and local_ack_sob count!
            for p in ports {
                let hw = p.link.local_port;
                let key = (p.src_card, hw);
                let seq = launch_seqs[&key];
                let pc = wait_port_prog_idle(fab, p.src_card, hw, seq, hard_deadline, "LAUNCH")
                    .map_err(|e| (false, e.to_string()))?;
                if pc.completed_exchanges != plan.steps
                    || pc.pulses() != pulses_before[&key] + u64::from(plan.steps)
                {
                    return Err((
                        true,
                        format!(
                            "card {} hw {hw} counter mismatch completed={} (exp {}) pulses={} (exp {})",
                            p.src_card,
                            pc.completed_exchanges,
                            plan.steps,
                            pc.pulses(),
                            pulses_before[&key] + u64::from(plan.steps)
                        ),
                    ));
                }
                let markers = fab
                    .read_prog_markers(p.src_card, hw)
                    .map_err(|e| (false, e.to_string()))?;
                if markers != [0u32; 8] {
                    return Err((
                        true,
                        format!("card {} hw {hw} ring markers not scrubbed: {markers:?}", p.src_card),
                    ));
                }
                // Wait for final RDMA ACK on local_ack_sob[hw] to prove SQ fully drained.
                let ack_dl = hard_deadline.min(Instant::now() + Duration::from_secs(2));
                loop {
                    fab.check_stop().map_err(|e| (false, e.to_string()))?;
                    fab.poll_progress().map_err(|e| (false, e.to_string()))?;
                    let v = fab
                        .read_sob(p.src_card, u32::from(hw))
                        .map_err(|e| (false, e.to_string()))?
                        & SOB_MAX_VAL;
                    if v == exp_local_acks {
                        break;
                    }
                    if v > exp_local_acks {
                        return Err((
                            true,
                            format!(
                                "card {} hw {hw} local_ack_sob={v} exceeded expected {exp_local_acks}",
                                p.src_card
                            ),
                        ));
                    }
                    if Instant::now() >= ack_dl {
                        return Err((
                            false,
                            format!(
                                "card {} hw {hw} local_ack_sob timeout: got {v}, expected {exp_local_acks}",
                                p.src_card
                            ),
                        ));
                    }
                    std::hint::spin_loop();
                }
            }

            // 3h. Exact post-run SOB verification (at this host barrier ALL cards & QPs are idle):
            //     arr[0..=1] MUST be strictly 0 (catches duplicate arrivals & late arrivals!),
            //     then clear local trig & local_ack_sob to 0 before the next size!
            for c in 0..n_cards {
                fab.check_async_errors(c).map_err(|e| (false, e.to_string()))?;
                let a0 = fab.read_sob(c, SOB_ARR0_IDX).map_err(|e| (false, e.to_string()))? & SOB_MAX_VAL;
                let a1 = fab.read_sob(c, SOB_ARR1_IDX).map_err(|e| (false, e.to_string()))? & SOB_MAX_VAL;
                if a0 != 0 || a1 != 0 {
                    return Err((
                        true,
                        format!(
                            "card {c} (mod {}) residual arrival SOB after size={payload_bytes}B drain: arr=({a0},{a1}) (expected 0,0 — duplicate or late arrival)",
                            plan.modules[c]
                        ),
                    ));
                }
                for lane in 0..3u32 {
                    for bank in 0..3u32 {
                        fab.clear_sob(c, NET_TRIG_OFFSET + lane * 3 + bank)
                            .map_err(|e| (false, e.to_string()))?;
                    }
                }
                for p in plan.active_ports_from(c) {
                    fab.clear_sob(c, u32::from(p.link.local_port))
                        .map_err(|e| (false, e.to_string()))?;
                }
                // Verify all monitors idle after this size.
                fab.audit_pool_monitors_idle(c)
                    .map_err(|e| (true, format!("card {c} post-size monitor audit failed: {e}")))?;
            }

            if let (Some(cap),Some(read)) = (&mut capture,sample) {
                cap.finish(fab,read).map_err(|e| (false,e.to_string()))?;
            }
            // 3i. Download and verify EVERY SINGLE BYTE OF EVERY STEP (plus trailing guard bytes
            //     for unaligned sizes!) on every receiving card!
            let mut case_bytes_checked = 0u64;
            let mut case_mismatches = 0u64;
            let mut first_mismatch: Option<String> = None;
            let snap_stride = plan.hbm_layout.snap_slot_stride as usize;
            let p_len = payload_bytes as usize;
            for c in 0..n_cards {
                if plan.rx_senders[c].is_empty() {
                    continue;
                }
                let total_snap_bytes =
                    (plan.steps as usize) * plan.max_rx_peers * snap_stride;
                let snap = fab
                    .download(c, fab.hbm_va(c) + plan.hbm_layout.snap_off, total_snap_bytes)
                    .map_err(|e| (false, format!("card {c} SNAP download: {e}")))?;
                for k in 0..plan.steps {
                    for (slot, &src_c) in plan.rx_senders[c].iter().enumerate() {
                        let base = ((k as usize) * plan.max_rx_peers + slot) * snap_stride;
                        let slice = &snap[base..base + aligned];
                        for (off, &got) in slice.iter().enumerate() {
                            let exp = if !control && off < p_len {
                                exchange_pattern_byte(size_u8, src_c as u8, k, off)
                            } else {
                                exchange_poison_byte(size_u8, src_c as u8, off)
                            };
                            case_bytes_checked += 1;
                            if got != exp {
                                case_mismatches += 1;
                                if first_mismatch.is_none() {
                                    let kind = if off < p_len { "payload" } else { "tail_guard" };
                                    first_mismatch = Some(format!(
                                        "size={payload_bytes}B dst_mod={} src_mod={} step={k} off={off} ({kind}): got={got:#04x} exp={exp:#04x}",
                                        plan.modules[c], plan.modules[src_c]
                                    ));
                                }
                            }
                        }
                    }
                }
            }
            if !control { total_bytes_checked += case_bytes_checked; }
            total_byte_mismatches += case_mismatches;
            if let Some(m) = first_mismatch {
                return Err((
                    true,
                    format!("byte verification FAILED ({case_mismatches} mismatches, first: {m})"),
                ));
            }

            // 3j. Download & decode 50 MHz PSOC timestamps on every card (single-card clock only!).
            let mut per_card_stats = Vec::with_capacity(n_cards);
            let mut rx_copy_p50_us = None;
            for c in 0..n_cards {
                let raw_ts = fab
                    .download(c, fab.hbm_va(c) + plan.hbm_layout.ts_off, ts_bytes)
                    .map_err(|e| (false, format!("card {c} TS download: {e}")))?;
                let (deltas, gaps) =
                    decode_card_clock_samples_with_gaps(&raw_ts, plan.steps as usize)
                        .map_err(|e| (true, format!("card {c} size={payload_bytes}B: {e}")))?;
                let stats = CardClockStats::from_samples(&deltas, &gaps)
                    .map_err(|e| (true, format!("card {c}: {e}")))?;
                if let Some(cap) = &mut capture {
                    cap.record(c,plan.modules[c],&raw_ts,&stats).map_err(|e| (true,e.to_string()))?;
                }
                let role_tag = match plan.roles[c] {
                    CardRole::PayloadSender { .. } => "sender_rtt".to_owned(),
                    CardRole::PayloadReceiver { .. } => {
                        rx_copy_p50_us = Some(
                            stats.rest.map_or(stats.p50_us(), |r| r.p50_us()),
                        );
                        "rx_copy".to_owned()
                    }
                    CardRole::SymmetricPeer { .. } => "exch".to_owned(),
                };
                per_card_stats.push((plan.modules[c], role_tag, stats));
            }

            if let Some(cap) = capture {
                split.add(trial,cap,&per_card_stats);
                if control {
                    for (module,_,stats) in &per_card_stats {
                        println!("{}",stats.format_lines(&format!("mod{module}_{}",trial.label())));
                    }
                    continue;
                }
            }
            let primary_stats = per_card_stats[0].2.clone();
            let rest_p50 = primary_stats
                .rest
                .map_or(primary_stats.p50_us(), |r| r.p50_us());
            let wire_est_us = f64::from(payload_bytes) / (WIRE_3PORT_GB_PER_S * 1000.0);
            let overhead_p50_us = match plan.mode {
                ExchangeMode::OneWay | ExchangeMode::FanIn => {
                    (rest_p50 - rx_copy_p50_us.unwrap_or(0.0) - wire_est_us) / 2.0
                }
                ExchangeMode::BothWays | ExchangeMode::AllToAll => rest_p50 - wire_est_us,
            };
            let rx_peers_on_receiver = match plan.mode {
                ExchangeMode::OneWay => 1u64,
                ExchangeMode::BothWays => 1u64,
                ExchangeMode::FanIn => (n_cards - 1) as u64,
                ExchangeMode::AllToAll => (n_cards - 1) as u64,
            };
            let report = SizeCaseReport {
                bytes_per_peer: payload_bytes,
                total_rx_bytes_per_receiver: u64::from(payload_bytes) * rx_peers_on_receiver,
                wire_est_us,
                steps: plan.steps,
                primary_stats,
                per_card_stats,
                rx_copy_p50_us,
                overhead_p50_us,
                bytes_checked: case_bytes_checked,
                byte_mismatches: case_mismatches,
            };
            print!("{}", report.format_lines(plan.mode));
            cases.push(report);
            total_exchanges += u64::from(plan.steps);
        }

        if sample.is_some() { split.report(&plan.modules).map_err(|e| (true,e.to_string()))?; }

        // ---- Stage 4: Final monitor, arrival-after-drain, and 24-port non-interference audit ----
        fab.poll_progress().map_err(|e| (false, e.to_string()))?;
        for c in 0..n_cards {
            fab.check_async_errors(c).map_err(|e| (false, e.to_string()))?;
            let a0 = fab.read_sob(c, SOB_ARR0_IDX).map_err(|e| (false, e.to_string()))? & SOB_MAX_VAL;
            let a1 = fab.read_sob(c, SOB_ARR1_IDX).map_err(|e| (false, e.to_string()))? & SOB_MAX_VAL;
            if a0 != 0 || a1 != 0 {
                return Err((
                    true,
                    format!("card {c} late arrival detected after drain: arr=({a0},{a1})"),
                ));
            }
            fab.retire_armed_monitors(c)
                .map_err(|e| (false, format!("card {c} retire monitors: {e}")))?;
            fab.audit_pool_monitors_idle(c)
                .map_err(|e| (true, format!("card {c} final monitor audit: {e}")))?;
        }
        fab.verify_non_interference()
            .map_err(|e| (false, format!("24-port sysfs non-interference failed: {e}")))?;
        Ok(())
    })();

    let drain = match run_res {
        Ok(()) => {
            for c in 0..n_cards {
                let _ = fab.clear_all_sobs(c);
            }
            DrainState::NotNeeded
        }
        Err((is_behavior, msg)) => {
            if is_behavior {
                behavior_error = Some(msg);
            } else {
                hw_error = Some(msg);
            }
            teardown_uncoordinated_all_cards(plan, fab, &mut port_seqs, &active_cgs)
        }
    };

    ProgExchangeOutcome {
        wiring_links_verified,
        cases,
        total_exchanges,
        total_bytes_checked,
        total_byte_mismatches,
        drain,
        behavior_error,
        hw_error,
        elapsed: start.elapsed(),
    }
}

/// Top-level entry point for `g2cf-net prog-exchange`.
pub fn run_prog_exchange(cfg: ProgExchangeConfig) -> Result<ProgExchangeOutcome> {
    ExchangeScale::Standard.run_prog_exchange(cfg)
}

impl ExchangeScale {
    /// Standalone eDMA qualification with this group size policy.
    pub fn run_prog_exchange(self, cfg: ProgExchangeConfig) -> Result<ProgExchangeOutcome> {
        run_standalone(cfg,false,self)
    }
}

/// Repeat the standalone all-to-all path with local controls and a reversed
/// host submission order. The pinned NIC program and wire packets are unchanged.
/// This diagnostic fixes the payload sweep and requires at least two steps.
pub fn run_breakdown(mut cfg: ProgExchangeConfig) -> Result<ProgExchangeOutcome> {
    if cfg.mode!=ExchangeMode::AllToAll || cfg.steps<2 || !cfg.wait_armed ||
        cfg.pace_us!=0 || cfg.prog_sha.is_some() {
        return Err("breakdown requires pre-armed pinned all-to-all, at least two steps and zero pacing".into());
    }
    cfg.sizes = timing::SIZES.to_vec();
    run_standalone(cfg,true,ExchangeScale::Standard)
}

fn run_standalone(cfg: ProgExchangeConfig, breakdown: bool, scale: ExchangeScale) -> Result<ProgExchangeOutcome> {
    install_graceful_shutdown();
    let plan = ProgExchangePlan::build_for_scale(&cfg,scale)?;
    if scale==ExchangeScale::QualifyFiveToEight {
        // Exercise every actual batch boundary and the exact static ECB
        // footprint before acquiring any device. Address relocation leaves
        // packet lengths and rank counts unchanged.
        for c in 0..plan.modules.len() {
            let mut start = 0;
            while start<plan.steps {
                let end = (start+plan.batch_steps()).min(plan.steps);
                let progs = build_card_edma_batch(&plan,c,plan.sizes[0],start,end,0x1001_6002_0000_0000)?;
                let bytes = progs[0].len()*4;
                let ecb = super::nic_card::build_edma_static_ecb(u32::try_from(bytes)?);
                let reserved = ((5*bytes).next_multiple_of(256)+ecb.len()*4).next_multiple_of(4096);
                if reserved as u64 > SHARED_EDMA_BATCH_STRIDE {
                    return Err(format!("eDMA batch {start}..{end} needs {reserved} shared bytes").into());
                }
                start=end;
            }
        }
    }
    if breakdown && cfg.dry_run {
        for trial in timing::trials() {
            println!("DRY_RUN path={} bytes={} reverse={} steps={}",trial.label(),trial.bytes,trial.reverse,plan.steps);
        }
    }
    if cfg.dry_run {
        print!("{}", plan.format_dry_run());
        return Ok(ProgExchangeOutcome {
            wiring_links_verified: 0,
            cases: Vec::new(),
            total_exchanges: 0,
            total_bytes_checked: 0,
            total_byte_mismatches: 0,
            drain: DrainState::NotNeeded,
            behavior_error: None,
            hw_error: None,
            elapsed: Duration::ZERO,
        });
    }

    let (mut fab, pre_health) = connect(&plan, cfg.prog_sha.as_deref())?;
    let mut out = if breakdown { execute_cases(&plan,&mut fab,Some(timing::sample)) }
        else { execute_prog_exchange(&plan,&mut fab) };
    if let Err(err) = disconnect(fab, &pre_health, out.retains_mappings()) {
        out.add_hw_error(err.to_string());
    }
    print_outcome(&plan, &out);
    Ok(out)
}

pub fn print_outcome(plan: &ProgExchangePlan, out: &ProgExchangeOutcome) {
    println!(
        "DRAIN status={} mode={} modules={:?}",
        out.drain.as_str(),
        plan.mode.as_str(),
        plan.modules
    );
    if let Some(err) = &out.behavior_error {
        eprintln!("FAIL_DETAIL: {err}");
    }
    if let Some(err) = &out.hw_error {
        eprintln!("HW_DETAIL: {err}");
    }
    println!(
        "VERDICT status={} exit={} mode={} modules={:?} wiring_ok={} cases={} exchanges={} bytes_checked={} mismatches={} elapsed_s={:.2}",
        out.verdict_str(),
        out.exit_code(),
        plan.mode.as_str(),
        plan.modules,
        out.wiring_links_verified,
        out.cases.len(),
        out.total_exchanges,
        out.total_bytes_checked,
        out.total_byte_mismatches,
        out.elapsed.as_secs_f64()
    );
}

#[cfg(test)]
mod tests {
    use super::super::nic_card::is_mon_status_idle;
    use super::*;
    use g2cf_proto::network::{
        Fault,
        prog::{
            PROG_MARKERS, PROG_OP_ABORT, PROG_OP_LAUNCH, PROG_OP_REGISTER, PROG_OP_UNREGISTER,
            PROG_STATE_ABORTING, next_marker,
        },
        sm2::{SM2_BASE_64, sob_apply_write},
        topology::HLS2_INTERNAL_MASK,
        wtd::{WTD_OP_WRITE, WTD_PROBE},
    };
    use std::collections::VecDeque;

    // Offline only. Nothing here is reachable from a live session.
    mod missing_sender;

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    enum WireDeliveryOrder {
        /// Normal FIFO delivery across cards/ports.
        Fifo,
        /// Reverse sender/port completion order (proves arbitrary arrival order in fan-in & all-to-all).
        Reversed,
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    enum FabricFaultMode {
        None,
        /// Deliver arrival signal BEFORE writing the last byte of stripe `target_stripe`
        /// from `src_card` on step `target_step`! Must be caught by receiver's on-card snapshot.
        SignalBeforeLastByte {
            src_card: usize,
            target_step: u32,
            target_stripe: u8,
        },
        /// Inject a duplicate `+1` remote arrival on `dst_card` at `target_step`.
        DuplicateArrival { dst_card: usize, target_step: u32 },
        /// Inject a late `+1` arrival onto `dst_card` `arr[0]` right after all sizes complete (post-drain).
        ArrivalAfterDrain { dst_card: usize },
        /// Inject wrong sign (`SOB_SUB_ONE` or `0x8000_7fff`) on a remote arrival write -> card reset!
        WrongSignRemoteArrival { raw_sob_word: u32 },
        /// Dead peer: `dead_card` stops transmitting after `after_steps` -> all cards drain cleanly.
        DeadPeer { dead_card: usize, after_steps: u32 },
        /// Lost packet: drop one stripe from `src_card` at `target_step` -> timeout + clean drain.
        LostPacket { src_card: usize, target_step: u32 },
        /// Mid-run SIGTERM/SIGINT after `after_steps` -> clean drain on all cards.
        MidRunStop { after_steps: u32 },
        /// `dispatch_compute_edma_chain` on `card` returns an error after queuing -> NOT_DRAINED + SOBs kept.
        SubmitErrorAfterQueued { card: usize },
        /// One card keeps its part of one exchange back, for a while or forever.
        Withhold(missing_sender::Withhold),
    }

    #[derive(Clone, Debug)]
    struct WireWrite {
        src_card: usize,
        dst_card: usize,
        sub_nic: u8,
        local_va: u64,
        remote_va: u64,
        bytes: u32,
        remote_sob_lbw: u32,
        remote_sob_data: u32,
        local_ack_sob: u32,
        has_local_sob: bool,
        has_remote_sob: bool,
        step_hint: u32,
        is_wtd_probe: bool,
    }

    struct FakeNicArc {
        hw_port: u8,
        sub_nic: u8,
        dst_card: usize,
        ctrl: n::Ctrl,
        owner: n::Owner,
        lease: WtdLease,
        wtd_cmd: WtdCmd,
        wtd_complete: u32,
        prog_ctrl: ProgCtrl,
        prog_cmd: ProgCmd,
        prog_dir: [ProgDirEntry; 24],
        ring_slots: [[u32; 32]; 8],
        ring_slot_words: [usize; 8],
        ring_expected_tok: [u32; 8],
        markers: [u32; 8],
        active_descs: Vec<WtdDesc>,
        active_mon_row: u32,
        active_trig_base: u32,
        prog_total: u32,
        prog_issued: u32,
        prog_retired: u32,
        prog_launch_seq: u32,
        marker_tok_cursor: u32,
        ring_ci: usize,
        ring_pi: usize,
        in_flight: usize,
        slot_pc: usize,
        fence3_cnt: u32,
        wqe_index: u32,
        qpn: u32,
        // Latched QPC WREG_BULK staging (decoded directly from encoded ring slot words!)
        qpc_static: [u32; 10],
        qpc_dynamic: [u32; 8],
    }

    impl FakeNicArc {
        fn new(hw_port: u8, sub_nic: u8, dst_card: usize, qpn: u32) -> Self {
            Self {
                hw_port,
                sub_nic,
                dst_card,
                ctrl: n::Ctrl {
                    magic: n::MAGIC,
                    abi: n::ABI,
                    caps: n::caps(n::NIC_UP) | CAP_WTD | CAP_WTD_PROG,
                    state: n::UNBOUND,
                    arc: 45 + u32::from(hw_port),
                    role: n::NIC_UP,
                    rank: (HLS2_INTERNAL_MASK & ((1u32 << hw_port) - 1)).count_ones(),
                    engines: HLS2_INTERNAL_MASK.count_ones(),
                    heartbeat: 1,
                    ..n::Ctrl::default()
                },
                owner: n::Owner::default(),
                lease: WtdLease::default(),
                wtd_cmd: WtdCmd::default(),
                wtd_complete: 0,
                prog_ctrl: ProgCtrl {
                    active_prog: u32::MAX,
                    active_qpn: qpn,
                    ..ProgCtrl::default()
                },
                prog_cmd: ProgCmd::default(),
                prog_dir: [ProgDirEntry::default(); 24],
                ring_slots: [[0; 32]; 8],
                ring_slot_words: [0; 8],
                ring_expected_tok: [0; 8],
                markers: [0; 8],
                active_descs: Vec::new(),
                active_mon_row: 0,
                active_trig_base: 0,
                prog_total: 0,
                prog_issued: 0,
                prog_retired: 0,
                prog_launch_seq: 0,
                marker_tok_cursor: 0,
                ring_ci: 0,
                ring_pi: 0,
                in_flight: 0,
                slot_pc: 0,
                fence3_cnt: 0,
                wqe_index: 0,
                qpn,
                qpc_static: [0; 10],
                qpc_dynamic: [0; 8],
            }
        }
    }

    struct FakeCard {
        hbm_va: u64,
        hbm: Vec<u8>,
        shared_va: u64,
        shared_core: u32,
        shared_len: u64,
        shared_mem: BTreeMap<u64, Vec<u8>>,
        sobs: [u16; 64],
        max_sobs: [u16; 64],
        mon_status: [u32; 48],
        mon_cfg: [Option<(u64, u32)>; 48],
        mon_armed: [Option<(u32, u32)>; 48],
        mon_qman_armed: [bool; 48],
        edma_store: BTreeMap<u32, Vec<u32>>,
        edma_jobs: VecDeque<Vec<u32>>,
        edma_pc: usize,
        edma_fence3_cnt: u32,
        cg_seq: u64,
        cg_done: u64,
        tick_cursor: u32,
        arcs: BTreeMap<u8, FakeNicArc>,
        clear_all_sobs_calls: u32,
    }

    impl FakeCard {
        fn new(card_idx: usize, hbm_bytes: u32) -> Self {
            Self {
                hbm_va: 0x1001_6000_2000_0000 + (card_idx as u64) * 0x4000_0000,
                hbm: vec![0u8; hbm_bytes as usize],
                shared_va: 0x1001_6000_5000_0000,
                shared_core: 0x5000_0000,
                shared_len: 2 << 20,
                shared_mem: BTreeMap::new(),
                sobs: [0; 64],
                max_sobs: [0; 64],
                mon_status: [0; 48],
                mon_cfg: [None; 48],
                mon_armed: [None; 48],
                mon_qman_armed: [false; 48],
                edma_store: BTreeMap::new(),
                edma_jobs: VecDeque::new(),
                edma_pc: 0,
                edma_fence3_cnt: 0,
                cg_seq: 0,
                cg_done: 0,
                tick_cursor: 0x2000_0000 + (card_idx as u32) * 0x0100_0000,
                arcs: BTreeMap::new(),
                clear_all_sobs_calls: 0,
            }
        }

        fn hbm_slice(&self, va: u64, bytes: usize) -> Result<&[u8]> {
            let off = va
                .checked_sub(self.hbm_va)
                .ok_or_else(|| format!("HBM read VA {va:#x} below base {:#x}", self.hbm_va))?
                as usize;
            if off + bytes > self.hbm.len() {
                return Err(format!("HBM read {va:#x}+{bytes} out of bounds").into());
            }
            Ok(&self.hbm[off..off + bytes])
        }

        fn hbm_slice_mut(&mut self, va: u64, bytes: usize) -> Result<&mut [u8]> {
            let off = va
                .checked_sub(self.hbm_va)
                .ok_or_else(|| format!("HBM write VA {va:#x} below base {:#x}", self.hbm_va))?
                as usize;
            if off + bytes > self.hbm.len() {
                return Err(format!("HBM write {va:#x}+{bytes} out of bounds").into());
            }
            Ok(&mut self.hbm[off..off + bytes])
        }
    }

    /// Multi-card packet-executing offline fabric simulator:
    /// executes EVERY encoded `compute_edma` QMAN packet and EVERY encoded `NET_PROG_RING`
    /// (`WtdDesc::slot_program`) packet across 2..=8 cards, routes EVERY SOB write through
    /// `sob_apply_write` (overflow/underflow -> `"card reset"`), models out-of-order wire
    /// delivery, and tracks exact SOB high-water marks.
    struct FakeMultiCardFabric {
        cards: Vec<FakeCard>,
        qps_alive: bool,
        qpn_map: BTreeMap<(usize, usize, u8), u32>,
        wire_queue: VecDeque<WireWrite>,
        order: WireDeliveryOrder,
        fault: FabricFaultMode,
        sob_reset_fault: Option<String>,
        injected_dup: bool,
        injected_late: bool,
        injected_loss: bool,
        stop_requested: bool,
        total_wire_steps_seen: u32,
        destroy_qps_calls: u32,
        hb_tick: std::cell::Cell<u32>,
        hold: missing_sender::Hold,
        abort_hook: AbortTestHook,
    }

    #[derive(Default)]
    struct AbortTestHook {
        /// Sleep once on the first `PROG_OP_ABORT` publish (preemption past 50 ms in pass 1).
        preempt_first_abort: Option<Duration>,
        /// On the first `poll_progress`, sleep and transition this port from unacknowledged LAUNCH to RUNNING.
        late_launch_port: Option<((usize, u8), Duration)>,
        /// Leave this port unacknowledged (`arm != issued`) when `PROG_OP_ABORT` is published.
        never_ack_abort_port: Option<(usize, u8)>,
        abort_cmd_writes: usize,
        abort_arm_writes: usize,
    }

    impl FakeMultiCardFabric {
        fn new(
            plan: &ProgExchangePlan,
            order: WireDeliveryOrder,
            fault: FabricFaultMode,
        ) -> Self {
            let mut cards: Vec<FakeCard> = (0..plan.modules.len())
                .map(|c| FakeCard::new(c, plan.hbm_layout.total_hbm_bytes))
                .collect();
            let mut qpn_map = BTreeMap::new();
            for (next_qpn, (src, dst, sub, _)) in (100u32..).zip(plan.required_qp_links()) {
                qpn_map.insert((src, dst, sub), next_qpn);
            }
            for p in &plan.active_ports {
                let qpn = qpn_map[&(p.src_card, p.dst_card, p.sub_nic)];
                cards[p.src_card].arcs.insert(
                    p.link.local_port,
                    FakeNicArc::new(p.link.local_port, p.sub_nic, p.dst_card, qpn),
                );
            }
            Self {
                cards,
                qps_alive: true,
                qpn_map,
                wire_queue: VecDeque::new(),
                order,
                fault,
                sob_reset_fault: None,
                injected_dup: false,
                injected_late: false,
                injected_loss: false,
                stop_requested: false,
                total_wire_steps_seen: 0,
                destroy_qps_calls: 0,
                hb_tick: std::cell::Cell::new(1),
                hold: missing_sender::Hold::default(),
                abort_hook: AbortTestHook::default(),
            }
        }

        fn apply_sob(&mut self, card: usize, idx: usize, raw: u32) -> Result<()> {
            if let Some(err) = &self.sob_reset_fault {
                return Err(err.clone().into());
            }
            match sob_apply_write(self.cards[card].sobs[idx], raw) {
                Ok(next) => {
                    self.cards[card].sobs[idx] = next;
                    if next > self.cards[card].max_sobs[idx] {
                        self.cards[card].max_sobs[idx] = next;
                    }
                    Ok(())
                }
                Err(e) => {
                    let msg = format!(
                        "SM2_AXI_ERROR_RESPONSE (card reset) on card {card} SOB[{idx}] (SM2 {}): {e}",
                        NET_SOB_BASE + idx as u32
                    );
                    self.sob_reset_fault = Some(msg.clone());
                    Err(msg.into())
                }
            }
        }

        fn check_monitors(&mut self, card: usize) -> bool {
            let mut fired = false;
            let edma0_fence = compute_edma_fence3_addrs()[0];
            for m in 0..48usize {
                if let Some((sob_idx, target)) = self.cards[card].mon_armed[m]
                    && u32::from(self.cards[card].sobs[sob_idx as usize]) >= target
                {
                    self.cards[card].mon_armed[m] = None;
                    self.cards[card].mon_status[m] =
                        if self.cards[card].mon_qman_armed[m] {
                            0x200
                        } else {
                            0
                        };
                    if let Some((dst, pay)) = self.cards[card].mon_cfg[m] {
                        if dst == edma0_fence {
                            self.cards[card].edma_fence3_cnt =
                                self.cards[card].edma_fence3_cnt.saturating_add(pay);
                        } else {
                            for arc in self.cards[card].arcs.values_mut() {
                                if nic_qman_fence3_addr(arc.hw_port).ok() == Some(dst) {
                                    arc.fence3_cnt = arc.fence3_cnt.saturating_add(pay);
                                }
                            }
                        }
                    }
                    fired = true;
                }
            }
            fired
        }

        fn parse_shared_descs(
            &self,
            card: usize,
            hbm_lo: u32,
            count: u32,
        ) -> std::result::Result<Vec<WtdDesc>, u32> {
            if count == 0 {
                return Ok(Vec::new());
            }
            let off = hbm_lo
                .checked_sub(self.cards[card].shared_core)
                .ok_or(8u32)?;
            let dev_va = self.cards[card].shared_va + u64::from(off);
            let raw = self.cards[card].shared_mem.get(&dev_va).ok_or(8u32)?;
            if raw.len() < (count as usize) * 64 {
                return Err(8);
            }
            let mut descs = Vec::with_capacity(count as usize);
            for i in 0..count as usize {
                let mut words = [0u32; 16];
                for (j, w) in words.iter_mut().enumerate() {
                    let b = i * 64 + j * 4;
                    *w = u32::from_le_bytes(raw[b..b + 4].try_into().unwrap());
                }
                descs.push(WtdDesc {
                    flags: words[0],
                    bytes: words[1],
                    local_lo: words[2],
                    local_hi: words[3],
                    remote_lo: words[4],
                    remote_hi: words[5],
                    remote_sob_lbw: words[6],
                    remote_sob_data: words[7],
                    trig_bank: words[8],
                    trig_target: words[9],
                    tag: words[10],
                    reduction: words[11],
                    exchange_idx: words[12],
                    reserved: [words[13], words[14], words[15]],
                });
            }
            Ok(descs)
        }

        fn refill_arc_ring(&mut self, card: usize, hw_port: u8) -> Result<()> {
            let arc = self.cards[card].arcs.get_mut(&hw_port).unwrap();
            if arc.ctrl.state != n::READY
                || arc.ctrl.fault != 0
                || arc.prog_ctrl.state != PROG_STATE_RUNNING
            {
                return Ok(());
            }
            while arc.in_flight < 8 && arc.prog_issued < arc.prog_total {
                let d = arc.active_descs[arc.prog_issued as usize];
                let ws = arc.ring_pi;
                let tok = next_marker(arc.marker_tok_cursor);
                arc.marker_tok_cursor = tok;
                let wqe_idx = arc.wqe_index;
                let (slot_words, nwords) = d
                    .slot_program(
                        &arc.owner,
                        &arc.lease,
                        arc.active_mon_row,
                        arc.active_trig_base,
                        arc.qpn,
                        wqe_idx,
                        ws as u32,
                        tok,
                    )
                    .map_err(|f| format!("slot_program fault {f:?}"))?;
                arc.ring_slots[ws] = slot_words;
                arc.ring_slot_words[ws] = nwords;
                arc.ring_expected_tok[ws] = tok;
                arc.markers[ws] = 0;
                arc.ring_pi = (arc.ring_pi + 1) & 7;
                arc.in_flight += 1;
                arc.prog_issued += 1;
                if d.flags & n::prog::DESC_FLAG_LOCAL_SIGNAL==0 {
                    let wq_mask = (arc.lease.wq_size.min(256)) - 1;
                    arc.wqe_index = (arc.wqe_index + 1) & wq_mask;
                    arc.prog_ctrl.wqe_index = arc.wqe_index;
                }
            }
            Ok(())
        }

        fn retire_arc(&mut self, card: usize, hw_port: u8) -> Result<()> {
            {
                let arc = self.cards[card].arcs.get_mut(&hw_port).unwrap();
                if arc.ctrl.state != n::READY || arc.ctrl.fault != 0 {
                    return Ok(());
                }
                if !matches!(
                    arc.prog_ctrl.state,
                    PROG_STATE_RUNNING | PROG_STATE_ABORTING
                ) {
                    return Ok(());
                }
                loop {
                    let ws = (arc.prog_retired as usize) & 7;
                    let exp = arc.ring_expected_tok[ws];
                    if exp == 0 || arc.markers[ws] != exp {
                        break;
                    }
                    arc.markers[ws] = 0;
                    arc.ring_expected_tok[ws] = 0;
                    arc.prog_ctrl.last_marker = exp;
                    arc.prog_retired += 1;
                    arc.prog_ctrl.completed_exchanges = arc.prog_retired;
                    let p = arc.prog_ctrl.pulses() + 1;
                    arc.prog_ctrl.pulses_lo = p as u32;
                    arc.prog_ctrl.pulses_hi = (p >> 32) as u32;
                }
            }
            self.refill_arc_ring(card, hw_port)?;
            let arc = self.cards[card].arcs.get_mut(&hw_port).unwrap();
            if arc.prog_ctrl.state == PROG_STATE_RUNNING
                && arc.prog_retired == arc.prog_total
                && arc.in_flight == 0
            {
                arc.prog_ctrl.prog_runs = arc.prog_ctrl.prog_runs.wrapping_add(1);
                arc.prog_ctrl.complete = arc.prog_launch_seq;
                arc.prog_ctrl.state = PROG_STATE_IDLE;
                arc.ring_slots = [[0; 32]; 8];
                arc.ring_slot_words = [0; 8];
                arc.markers = [0; 8];
            } else if arc.prog_ctrl.state == PROG_STATE_ABORTING && arc.in_flight == 0 {
                arc.prog_ctrl.abort_ack = arc.prog_ctrl.abort_ack.wrapping_add(1);
                arc.prog_ctrl.complete = arc.prog_ctrl.issued;
                arc.prog_ctrl.state = PROG_STATE_IDLE;
                arc.ring_slots = [[0; 32]; 8];
                arc.ring_slot_words = [0; 8];
                arc.markers = [0; 8];
            }
            Ok(())
        }

        fn deliver_one_wire(&mut self, w: WireWrite) -> Result<()> {
            if !self.qps_alive {
                return Ok(());
            }
            if self.hold_wire(&w) {
                return Ok(());
            }
            if !w.is_wtd_probe {
                // Fault hooks on real chained wire sends.
                match self.fault {
                    FabricFaultMode::DeadPeer {
                        dead_card,
                        after_steps,
                    } if w.src_card == dead_card && w.step_hint >= after_steps => {
                        return Ok(());
                    }
                    FabricFaultMode::LostPacket {
                        src_card,
                        target_step,
                    } if !self.injected_loss
                        && w.src_card == src_card
                        && w.step_hint == target_step =>
                    {
                        self.injected_loss = true;
                        return Ok(());
                    }
                    FabricFaultMode::MidRunStop { after_steps }
                        if w.step_hint >= after_steps =>
                    {
                        self.stop_requested = true;
                    }
                    _ => {}
                }
            }

            // Copy payload from src HBM to dst HBM (optionally dropping the last byte to
            // simulate signal-arriving-before-last-byte!).
            let skip_last_byte = !w.is_wtd_probe
                && matches!(
                    self.fault,
                    FabricFaultMode::SignalBeforeLastByte {
                        src_card,
                        target_step,
                        target_stripe,
                    } if src_card == w.src_card
                        && target_step == w.step_hint
                        && target_stripe == w.sub_nic
                );
            let copy_len = if skip_last_byte && w.bytes > 0 {
                (w.bytes - 1) as usize
            } else {
                w.bytes as usize
            };
            let payload = self.cards[w.src_card]
                .hbm_slice(w.local_va, copy_len)?
                .to_vec();
            self.cards[w.dst_card]
                .hbm_slice_mut(w.remote_va, copy_len)?
                .copy_from_slice(&payload);

            // Advance receiver clock slightly for wire transit.
            let wire_ticks = ((u64::from(w.bytes) * 50) / 35_000).max(20) as u32;
            self.cards[w.dst_card].tick_cursor =
                self.cards[w.dst_card].tick_cursor.wrapping_add(wire_ticks);

            // Apply remote arrival SOB update on dst_card via sob_apply_write!
            if w.has_remote_sob {
                let sob_base = g2cf_proto::network::sm2::SM2_BASE_LBW + 4 * NET_SOB_BASE;
                let sob_idx = ((w.remote_sob_lbw - sob_base) / 4) as usize;
                let raw_word = if !w.is_wtd_probe
                    && let FabricFaultMode::WrongSignRemoteArrival { raw_sob_word } = self.fault
                {
                    raw_sob_word
                } else {
                    w.remote_sob_data
                };
                self.apply_sob(w.dst_card, sob_idx, raw_word)?;
                if !w.is_wtd_probe
                    && !self.injected_dup
                    && matches!(
                        self.fault,
                        FabricFaultMode::DuplicateArrival {
                            dst_card,
                            target_step,
                        } if dst_card == w.dst_card && target_step == w.step_hint
                    )
                {
                    self.injected_dup = true;
                    self.apply_sob(w.dst_card, sob_idx, SOB_ADD_ONE)?;
                }
                self.check_monitors(w.dst_card);
            }

            // Apply local_ack_sob update on src_card via sob_apply_write!
            if w.has_local_sob {
                let sob_base = g2cf_proto::network::sm2::SM2_BASE_LBW + 4 * NET_SOB_BASE;
                let ack_idx = ((w.local_ack_sob - sob_base) / 4) as usize;
                self.apply_sob(w.src_card, ack_idx, SOB_ADD_ONE)?;
                self.check_monitors(w.src_card);
            }
            if !w.is_wtd_probe {
                self.total_wire_steps_seen = self.total_wire_steps_seen.max(w.step_hint + 1);
            }
            Ok(())
        }

        fn execute_msg_long(
            &mut self,
            card: usize,
            hw_port: Option<u8>,
            w0: u32,
            ctl: u32,
            addr_lo: u32,
            addr_hi: u32,
        ) -> Result<()> {
            let op = (ctl >> 20) & 3;
            let addr64 = (u64::from(addr_hi) << 32) | u64::from(addr_lo);
            if op == 1 {
                // WR_TIMESTAMP (50 MHz PSOC clock into HBM)
                self.cards[card].tick_cursor = self.cards[card].tick_cursor.wrapping_add(120);
                let tick = self.cards[card].tick_cursor;
                self.cards[card]
                    .hbm_slice_mut(addr64, 4)?
                    .copy_from_slice(&tick.to_le_bytes());
                return Ok(());
            }

            let sob_base = SM2_BASE_64 + 4 * u64::from(NET_SOB_BASE);
            let mon_base = sm2_mon_arm_lbw64(NET_MON_BASE).unwrap();
            let marker_base = (u64::from(LBW_HI32) << 32) | u64::from(0xfca0_0000 + PROG_MARKERS);

            if addr64 >= sob_base && addr64 < sob_base + 64 * 4 {
                let sob_idx = ((addr64 - sob_base) / 4) as usize;
                self.apply_sob(card, sob_idx, w0)?;
                self.check_monitors(card);
                return Ok(());
            }
            if addr64 >= mon_base && addr64 < mon_base + 48 * 4 {
                let row_idx = ((addr64 - mon_base) / 4) as usize;
                let sid = w0 & 0xff;
                let mask = (w0 >> 8) & 0xff;
                let bit = (!mask & 0xff).trailing_zeros();
                let sob_id = (sid << 3) | bit;
                let sob_idx = sob_id
                    .checked_sub(NET_SOB_BASE)
                    .ok_or("arm SOB out of pool")?;
                let target = (w0 >> 17) & 0x7fff;
                self.cards[card].mon_armed[row_idx] = Some((sob_idx, target));
                self.cards[card].mon_qman_armed[row_idx] = true;
                self.cards[card].mon_status[row_idx] = 1 | (mask << 1) | (1 << 9);
                self.check_monitors(card);
                return Ok(());
            }
            if let Some(hw) = hw_port
                && addr64 >= marker_base
                && addr64 < marker_base + 8 * 4
            {
                let ws = ((addr64 - marker_base) / 4) as usize;
                self.cards[card].arcs.get_mut(&hw).unwrap().markers[ws] = w0;
                return Ok(());
            }
            Err(format!("card {card}: unexpected MSG_LONG dst {addr64:#x}").into())
        }

        fn step_all(&mut self) -> Result<()> {
            let mut guard = 0usize;
            loop {
                guard += 1;
                if guard > 500_000 {
                    return Err("fake multi-card fabric step loop exceeded safety bound".into());
                }
                let mut progressed = false;

                // 1. Check monitors on every card.
                for c in 0..self.cards.len() {
                    if self.check_monitors(c) {
                        progressed = true;
                    }
                }

                // 2. Step NIC QMAN ring slots across all cards & active ports (executing REAL encoded words!).
                for c in 0..self.cards.len() {
                    let hw_ports: Vec<u8> = self.cards[c].arcs.keys().copied().collect();
                    for hw in hw_ports {
                        let (in_flight, ws, pc, len) = {
                            let a = &self.cards[c].arcs[&hw];
                            (a.in_flight, a.ring_ci, a.slot_pc, a.ring_slot_words[a.ring_ci])
                        };
                        if in_flight == 0 {
                            continue;
                        }
                        if pc < len {
                            let words = self.cards[c].arcs[&hw].ring_slots[ws];
                            let w0 = words[pc];
                            let ctl = words[pc + 1];
                            let opcode = (ctl >> 24) & 0x1f;
                            match opcode {
                                0x0a => {
                                    self.cards[c].arcs.get_mut(&hw).unwrap().slot_pc += 2;
                                    progressed = true;
                                }
                                0x08 => {
                                    let a = self.cards[c].arcs.get_mut(&hw).unwrap();
                                    if a.fence3_cnt >= 1 {
                                        a.fence3_cnt -= 1;
                                        a.slot_pc += 2;
                                        progressed = true;
                                    }
                                }
                                0x03 => {
                                    let lo = words[pc + 2];
                                    let hi = words[pc + 3];
                                    self.execute_msg_long(c, Some(hw), w0, ctl, lo, hi)?;
                                    self.cards[c].arcs.get_mut(&hw).unwrap().slot_pc += 4;
                                    progressed = true;
                                }
                                0x02 => {
                                    // PACKET_WREG_BULK -> decode real QPC LINEAR_WQE_STATIC (0xFA00)
                                    // and LINEAR_WQE_DYNAMIC + QPN (0xFA40) words!
                                    let size64 = (w0 & 0xffff) as usize;
                                    let nwords = size64 * 2;
                                    let reg = (ctl >> 8) & 0xffff;
                                    let a = self.cards[c].arcs.get_mut(&hw).unwrap();
                                    if reg == 0xfa00 && nwords == 10 {
                                        a.qpc_static.copy_from_slice(&words[pc + 2..pc + 12]);
                                    } else if reg == 0xfa40 && nwords == 8 {
                                        a.qpc_dynamic.copy_from_slice(&words[pc + 2..pc + 10]);
                                        let static_w = a.qpc_static;
                                        let dyn_w = a.qpc_dynamic;
                                        let has_local_sob = (static_w[0] & 0x8000_0000) != 0;
                                        let local_ack_sob =
                                            0xf800_0000 | (static_w[1] & 0x07ff_ffff);
                                        let local_va = (u64::from(static_w[5]) << 32)
                                            | u64::from(static_w[4]);
                                        let remote_va = (u64::from(static_w[7]) << 32)
                                            | u64::from(static_w[6]);
                                        let has_remote_sob = (static_w[9] & 0x4000_0000) != 0;
                                        let remote_sob_lbw =
                                            0xf800_0000 | (static_w[9] & 0x07ff_ffff);
                                        let remote_sob_data = static_w[8];
                                        let bytes = dyn_w[1];
                                        let step_hint = a.prog_retired;
                                        let wire = WireWrite {
                                            src_card: c,
                                            dst_card: a.dst_card,
                                            sub_nic: a.sub_nic,
                                            local_va,
                                            remote_va,
                                            bytes,
                                            remote_sob_lbw,
                                            remote_sob_data,
                                            local_ack_sob,
                                            has_local_sob,
                                            has_remote_sob,
                                            step_hint,
                                            is_wtd_probe: false,
                                        };
                                        self.wire_queue.push_back(wire);
                                    } else {
                                        return Err(format!(
                                            "unexpected NIC WREG_BULK reg={reg:#x} nwords={nwords}"
                                        )
                                        .into());
                                    }
                                    self.cards[c].arcs.get_mut(&hw).unwrap().slot_pc += 2 + nwords;
                                    progressed = true;
                                }
                                other => {
                                    return Err(
                                        format!("unexpected NIC ring QMAN opcode {other:#x}").into(),
                                    );
                                }
                            }
                        }
                        let finished = {
                            let a = &self.cards[c].arcs[&hw];
                            a.slot_pc >= a.ring_slot_words[a.ring_ci]
                        };
                        if finished {
                            {
                                let a = self.cards[c].arcs.get_mut(&hw).unwrap();
                                a.ring_ci = (a.ring_ci + 1) & 7;
                                a.in_flight -= 1;
                                a.slot_pc = 0;
                            }
                            self.retire_arc(c, hw)?;
                            progressed = true;
                        }
                    }
                }

                // 3. Deliver queued wire writes (FIFO or Reversed to test arbitrary finish order).
                if !self.wire_queue.is_empty() {
                    let next = match self.order {
                        WireDeliveryOrder::Fifo => self.wire_queue.pop_front().unwrap(),
                        WireDeliveryOrder::Reversed => self.wire_queue.pop_back().unwrap(),
                    };
                    self.deliver_one_wire(next)?;
                    progressed = true;
                }

                // 4. Step compute_edma QMAN programs on all cards (executing REAL encoded words!).
                for c in 0..self.cards.len() {
                    let front_step = self.cards[c].edma_jobs.front().map(|j| {
                        let pc = self.cards[c].edma_pc;
                        if pc < j.len() {
                            Some((pc, j.len(), j[pc], j[pc + 1]))
                        } else {
                            None
                        }
                    });
                    if let Some(Some((pc, _len, w0, ctl))) = front_step {
                        let opcode = (ctl >> 24) & 0x1f;
                        match opcode {
                            0x0a => {
                                self.cards[c].edma_pc += 2;
                                progressed = true;
                            }
                            0x08 => {
                                if self.cards[c].edma_fence3_cnt >= 1 {
                                    self.cards[c].edma_fence3_cnt -= 1;
                                    self.cards[c].edma_pc += 2;
                                    progressed = true;
                                }
                            }
                            0x03 => {
                                let lo = self.cards[c].edma_jobs[0][pc + 2];
                                let hi = self.cards[c].edma_jobs[0][pc + 3];
                                if !self.hold_signal(c, w0, lo, hi) {
                                    self.execute_msg_long(c, None, w0, ctl, lo, hi)?;
                                    self.cards[c].edma_pc += 4;
                                    progressed = true;
                                }
                            }
                            0x09 => {
                                // PACKET_LIN_DMA: copy real bytes in card HBM and advance 50 MHz clock!
                                let bytes = w0 as usize;
                                let s_lo = self.cards[c].edma_jobs[0][pc + 2];
                                let s_hi = self.cards[c].edma_jobs[0][pc + 3];
                                let d_lo = self.cards[c].edma_jobs[0][pc + 4];
                                let d_hi = self.cards[c].edma_jobs[0][pc + 5];
                                let src_va = (u64::from(s_hi) << 32) | u64::from(s_lo);
                                let dst_va = (u64::from(d_hi) << 32) | u64::from(d_lo);
                                let data = self.cards[c].hbm_slice(src_va, bytes)?.to_vec();
                                self.cards[c]
                                    .hbm_slice_mut(dst_va, bytes)?
                                    .copy_from_slice(&data);
                                let dma_ticks =
                                    ((bytes as u64 * 50) / 166_300).max(5) as u32;
                                self.cards[c].tick_cursor =
                                    self.cards[c].tick_cursor.wrapping_add(dma_ticks);
                                self.cards[c].edma_pc += 6;
                                progressed = true;
                            }
                            other => {
                                return Err(
                                    format!("card {c}: unexpected eDMA opcode {other:#x}").into(),
                                );
                            }
                        }
                    }
                    if let Some(front) = self.cards[c].edma_jobs.front()
                        && self.cards[c].edma_pc >= front.len()
                    {
                        self.cards[c].edma_jobs.pop_front();
                        self.cards[c].edma_pc = 0;
                        self.cards[c].cg_done += 1;
                        progressed = true;
                    }
                }

                if !progressed {
                    break;
                }
            }
            Ok(())
        }
    }

    impl ProgExchangeFabric for FakeMultiCardFabric {
        fn card_count(&self) -> usize {
            self.cards.len()
        }
        fn hbm_va(&self, card: usize) -> u64 {
            self.cards[card].hbm_va
        }
        fn hbm_bytes(&self, card: usize) -> u32 {
            self.cards[card].hbm.len() as u32
        }
        fn shared_device_va(&self, card: usize) -> u64 {
            self.cards[card].shared_va
        }
        fn shared_core_addr(&self, card: usize) -> u32 {
            self.cards[card].shared_core
        }
        fn shared_bytes(&self, card: usize) -> u64 {
            self.cards[card].shared_len
        }
        fn qpn(&self, src: usize, dst: usize, sub: u8) -> Result<u32> {
            self.qpn_map
                .get(&(src, dst, sub))
                .copied()
                .ok_or_else(|| format!("missing fake QP ({src}->{dst}, sub={sub})").into())
        }
        fn read_ctrl(&self, card: usize, hw_port: u8) -> Result<n::Ctrl> {
            let hb = self.hb_tick.get().wrapping_add(1);
            self.hb_tick.set(hb);
            let mut c = self.cards[card].arcs[&hw_port].ctrl;
            c.heartbeat = hb;
            Ok(c)
        }
        fn read_prog_ctrl(&self, card: usize, hw_port: u8) -> Result<ProgCtrl> {
            Ok(self.cards[card].arcs[&hw_port].prog_ctrl)
        }
        fn read_prog_dir_entry(
            &self,
            card: usize,
            hw_port: u8,
            prog_id: u32,
        ) -> Result<ProgDirEntry> {
            Ok(self.cards[card].arcs[&hw_port].prog_dir[prog_id as usize])
        }
        fn read_prog_markers(&self, card: usize, hw_port: u8) -> Result<[u32; 8]> {
            Ok(self.cards[card].arcs[&hw_port].markers)
        }
        fn write_owner(&mut self, card: usize, hw_port: u8, owner: n::Owner) -> Result<()> {
            self.cards[card].arcs.get_mut(&hw_port).unwrap().owner = owner;
            Ok(())
        }
        fn write_wtd_lease(&mut self, card: usize, hw_port: u8, lease: WtdLease) -> Result<()> {
            self.cards[card].arcs.get_mut(&hw_port).unwrap().lease = lease;
            Ok(())
        }
        fn write_mode(&mut self, card: usize, hw_port: u8, mode: u32) -> Result<()> {
            self.cards[card].arcs.get_mut(&hw_port).unwrap().ctrl.mode = mode;
            Ok(())
        }
        fn publish_bind(&mut self, card: usize, hw_port: u8, cookie: u32) -> Result<()> {
            let (owner, lease) = {
                let a = self.cards[card].arcs.get_mut(&hw_port).unwrap();
                a.ctrl.bind = cookie;
                (a.owner, a.lease)
            };
            let ok = {
                let a = &self.cards[card].arcs[&hw_port];
                cookie != 0
                    && cookie == owner.cookie
                    && owner.arc == a.ctrl.arc
                    && owner.rank == a.ctrl.rank
                    && owner.engines == a.ctrl.engines
                    && owner.validate().is_ok()
                    && lease.validate(&owner).is_ok()
            };
            if !ok {
                let a = self.cards[card].arcs.get_mut(&hw_port).unwrap();
                a.ctrl.state = n::FAULT;
                a.ctrl.fault = Fault::Owner as u32;
                return Ok(());
            }
            // WTD_PROBE: +1 to local_ack_sob[hw_port]
            let _ = WTD_PROBE;
            self.apply_sob(card, usize::from(hw_port), SOB_ADD_ONE)?;
            let a = self.cards[card].arcs.get_mut(&hw_port).unwrap();
            a.ctrl.cookie = cookie;
            a.ctrl.state = n::READY;
            Ok(())
        }
        fn write_wtd_cmd(&mut self, card: usize, hw_port: u8, cmd: WtdCmd) -> Result<()> {
            self.cards[card].arcs.get_mut(&hw_port).unwrap().wtd_cmd = cmd;
            Ok(())
        }
        fn publish_wtd_arm(&mut self, card: usize, hw_port: u8, seq: u32) -> Result<()> {
            let (owner, lease, qpn, cmd, dst_card, sub_nic) = {
                let a = &self.cards[card].arcs[&hw_port];
                (a.owner, a.lease, a.qpn, a.wtd_cmd, a.dst_card, a.sub_nic)
            };
            if cmd.op != WTD_OP_WRITE || cmd.validate(&owner, &lease, qpn, seq).is_err() {
                let a = self.cards[card].arcs.get_mut(&hw_port).unwrap();
                a.ctrl.state = n::FAULT;
                a.ctrl.fault = Fault::Packet as u32;
                return Ok(());
            }
            let wire = WireWrite {
                src_card: card,
                dst_card,
                sub_nic,
                local_va: (u64::from(cmd.local_hi) << 32) | u64::from(cmd.local_lo),
                remote_va: (u64::from(cmd.remote_hi) << 32) | u64::from(cmd.remote_lo),
                bytes: cmd.bytes,
                remote_sob_lbw: cmd.remote_sob_lbw,
                remote_sob_data: cmd.remote_sob_data,
                local_ack_sob: lease.local_ack_sob,
                has_local_sob: (cmd.flags & WTD_FLAG_LOCAL_SOB) != 0,
                has_remote_sob: (cmd.flags & WTD_FLAG_REMOTE_SOB) != 0,
                step_hint: 0,
                is_wtd_probe: true,
            };
            self.deliver_one_wire(wire)?;
            let a = self.cards[card].arcs.get_mut(&hw_port).unwrap();
            let wq_mask = (a.lease.wq_size.min(256)) - 1;
            a.wqe_index = (a.wqe_index + 1) & wq_mask;
            a.prog_ctrl.wqe_index = a.wqe_index;
            a.wtd_complete = seq;
            Ok(())
        }
        fn read_wtd_complete(&self, card: usize, hw_port: u8) -> Result<u32> {
            Ok(self.cards[card].arcs[&hw_port].wtd_complete)
        }
        fn write_prog_cmd(&mut self, card: usize, hw_port: u8, cmd: ProgCmd) -> Result<()> {
            if cmd.op == PROG_OP_ABORT {
                self.abort_hook.abort_cmd_writes += 1;
            }
            self.cards[card].arcs.get_mut(&hw_port).unwrap().prog_cmd = cmd;
            Ok(())
        }
        fn publish_prog_arm(&mut self, card: usize, hw_port: u8, seq: u32) -> Result<()> {
            let (owner, lease, qpn, cmd, cur_state) = {
                let a = self.cards[card].arcs.get_mut(&hw_port).unwrap();
                a.prog_ctrl.arm = seq;
                (a.owner, a.lease, a.qpn, a.prog_cmd, a.prog_ctrl.state)
            };
            if let Err(f) = cmd.validate(&owner, &lease, qpn, seq) {
                let a = self.cards[card].arcs.get_mut(&hw_port).unwrap();
                a.ctrl.state = n::FAULT;
                a.ctrl.fault = f as u32;
                return Ok(());
            }
            match cmd.op {
                PROG_OP_REGISTER => {
                    if cur_state != PROG_STATE_IDLE {
                        let a = self.cards[card].arcs.get_mut(&hw_port).unwrap();
                        a.ctrl.state = n::FAULT;
                        a.ctrl.fault = Fault::Sequence as u32;
                        return Ok(());
                    }
                    let descs = match self.parse_shared_descs(card, cmd.hbm_lo, cmd.count) {
                        Ok(d) => d,
                        Err(code) => {
                            let a = self.cards[card].arcs.get_mut(&hw_port).unwrap();
                            a.ctrl.state = n::FAULT;
                            a.ctrl.fault = code;
                            return Ok(());
                        }
                    };
                    if let Err(f) = validate_desc_table(&owner, &lease, cmd.trig_sob_base, &descs) {
                        let a = self.cards[card].arcs.get_mut(&hw_port).unwrap();
                        a.ctrl.state = n::FAULT;
                        a.ctrl.fault = f as u32;
                        return Ok(());
                    }
                    if crc32c_descs(&descs) != cmd.crc32 {
                        let a = self.cards[card].arcs.get_mut(&hw_port).unwrap();
                        a.ctrl.state = n::FAULT;
                        a.ctrl.fault = Fault::Packet as u32;
                        return Ok(());
                    }
                    let a = self.cards[card].arcs.get_mut(&hw_port).unwrap();
                    let ent = &mut a.prog_dir[cmd.prog_id as usize];
                    let new_gen = next_seq(ent.prog_gen);
                    *ent = ProgDirEntry {
                        prog_gen: new_gen,
                        valid: 1,
                        count: cmd.count,
                        hbm_lo: cmd.hbm_lo,
                        crc32: cmd.crc32,
                        mon_row: cmd.mon_row,
                        trig_sob_base: cmd.trig_sob_base,
                        waiter_packed: cmd.waiter_packed,
                    };
                    a.prog_ctrl.last_reg_gen = new_gen;
                    a.prog_ctrl.issued = seq;
                    a.prog_ctrl.complete = seq;
                }
                PROG_OP_LAUNCH => {
                    let (ent, fence_cnt) = {
                        let a = &self.cards[card].arcs[&hw_port];
                        (a.prog_dir[cmd.prog_id as usize], a.fence3_cnt)
                    };
                    if cur_state != PROG_STATE_IDLE
                        || fence_cnt != 0
                        || ent.valid != 1
                        || ent.prog_gen != cmd.prog_gen
                    {
                        let a = self.cards[card].arcs.get_mut(&hw_port).unwrap();
                        a.ctrl.state = n::FAULT;
                        a.ctrl.fault = if fence_cnt != 0 {
                            Fault::Qman as u32
                        } else {
                            Fault::Sequence as u32
                        };
                        return Ok(());
                    }
                    let descs = self
                        .parse_shared_descs(card, ent.hbm_lo, ent.count)
                        .expect("registered table still present");
                    {
                        let a = self.cards[card].arcs.get_mut(&hw_port).unwrap();
                        a.active_descs = descs;
                        a.active_mon_row = ent.mon_row;
                        a.active_trig_base = ent.trig_sob_base;
                        a.prog_total = ent.count;
                        // The firmware indexes slots by per-launch issued
                        // and retired counts. The WQE cursor stays on the QP.
                        a.ring_pi = 0;
                        a.ring_ci = 0;
                        a.prog_issued = 0;
                        a.prog_retired = 0;
                        a.prog_launch_seq = seq;
                        a.prog_ctrl.active_prog = cmd.prog_id;
                        a.prog_ctrl.active_gen = cmd.prog_gen;
                        a.prog_ctrl.completed_exchanges = 0;
                        a.prog_ctrl.issued = seq;
                        a.prog_ctrl.state = PROG_STATE_RUNNING;
                    }
                    self.refill_arc_ring(card, hw_port)?;
                    self.step_all()?;
                }
                PROG_OP_ABORT => {
                    self.abort_hook.abort_arm_writes += 1;
                    if let Some(delay) = self.abort_hook.preempt_first_abort.take() {
                        std::thread::sleep(delay);
                    }
                    self.observe_hold(true);
                    if self.abort_hook.never_ack_abort_port == Some((card, hw_port)) {
                        return Ok(());
                    }
                    let a = self.cards[card].arcs.get_mut(&hw_port).unwrap();
                    a.prog_ctrl.issued = seq;
                    a.prog_ctrl.state = PROG_STATE_ABORTING;
                    self.retire_arc(card, hw_port)?;
                }
                PROG_OP_UNREGISTER => {
                    let a = self.cards[card].arcs.get_mut(&hw_port).unwrap();
                    let ent = &mut a.prog_dir[cmd.prog_id as usize];
                    let g = next_seq(ent.prog_gen);
                    *ent = ProgDirEntry {
                        prog_gen: g,
                        ..ProgDirEntry::default()
                    };
                    a.prog_ctrl.last_reg_gen = g;
                    a.prog_ctrl.issued = seq;
                    a.prog_ctrl.complete = seq;
                }
                _ => {}
            }
            Ok(())
        }
        fn read_sob(&self, card: usize, idx: u32) -> Result<u32> {
            Ok(u32::from(self.cards[card].sobs[idx as usize]))
        }
        fn write_sob(&mut self, card: usize, idx: u32, raw_val: u32) -> Result<()> {
            self.apply_sob(card, idx as usize, raw_val)?;
            self.step_all()
        }
        fn clear_sob(&mut self, card: usize, idx: u32) -> Result<()> {
            self.write_sob(card, idx, 0)
        }
        fn clear_all_sobs(&mut self, card: usize) -> Result<()> {
            self.cards[card].clear_all_sobs_calls += 1;
            self.cards[card].sobs.fill(0);
            Ok(())
        }
        fn read_mon_status(&self, card: usize, mon_idx: u32) -> Result<u32> {
            Ok(self.cards[card].mon_status[mon_idx as usize])
        }
        fn configure_monitor_unarmed(
            &mut self,
            card: usize,
            cfg: MonitorArmConfig,
        ) -> Result<u32> {
            let edma_fences = compute_edma_fence3_addrs();
            if cfg.retire_by_firing && !edma_fences.contains(&cfg.dst_lbw64) {
                return Err("NIC fence monitor must use retire_by_firing=false".into());
            }
            self.cards[card].mon_cfg[cfg.mon_idx as usize] =
                Some((cfg.dst_lbw64, cfg.payload_data));
            Ok(0)
        }
        fn retire_nic_monitors_only(&mut self, card: usize) -> Result<usize> {
            let mut n = 0;
            // Disarm ONLY NIC-port monitors 0..24, keeping MON_WAITER_IDX (25) live for CG drain!
            for m in 0..24usize {
                if self.cards[card].mon_armed[m].is_some() {
                    self.cards[card].mon_armed[m] = None;
                    self.cards[card].mon_status[m] = 0;
                    n += 1;
                }
            }
            Ok(n)
        }
        fn retire_armed_monitors(&mut self, card: usize) -> Result<usize> {
            let mut n = 0;
            for m in 0..48usize {
                if self.cards[card].mon_armed[m].is_some() {
                    self.cards[card].mon_armed[m] = None;
                    self.cards[card].mon_status[m] = 0;
                    n += 1;
                }
            }
            Ok(n)
        }
        fn audit_pool_monitors_idle(&self, card: usize) -> Result<Vec<u32>> {
            for (i, &st) in self.cards[card].mon_status.iter().enumerate() {
                if !is_mon_status_idle(st) {
                    return Err(format!("card {card} mon {i} not idle: {st:#x}").into());
                }
            }
            Ok(self.cards[card].mon_status.to_vec())
        }
        fn upload(&mut self, card: usize, dst_va: u64, data: &[u8]) -> Result<()> {
            if dst_va >= self.cards[card].shared_va
                && dst_va.checked_add(data.len() as u64).is_some_and(|end| end <= self.cards[card].shared_va + self.shared_bytes(card))
            {
                self.cards[card].shared_mem.insert(dst_va, data.to_vec());
                return Ok(());
            }
            self.cards[card]
                .hbm_slice_mut(dst_va, data.len())?
                .copy_from_slice(data);
            Ok(())
        }
        fn download(&mut self, card: usize, src_va: u64, bytes: usize) -> Result<Vec<u8>> {
            Ok(self.cards[card].hbm_slice(src_va, bytes)?.to_vec())
        }
        fn upload_compute_edma_programs(
            &mut self,
            card: usize,
            shared_offset: u64,
            programs: &[Vec<u32>; 5],
        ) -> Result<Job> {
            let bytes = programs[0].len()*4;
            let ecb_len = crate::runtime::collective::nic_card::build_edma_static_ecb(bytes as u32).len()*4;
            let len = ((5*bytes).next_multiple_of(256)+ecb_len).next_multiple_of(4096) as u64;
            let start = self.shared_device_va(card)+shared_offset;
            if bytes==0 || bytes>STATIC_DESC_MAX as usize || !bytes.is_multiple_of(8)
                || programs.iter().any(|p| p.len()*4 != bytes)
                || !shared_offset.is_multiple_of(4096) || len>SHARED_EDMA_BATCH_STRIDE
                || shared_offset+len>self.shared_bytes(card)
                || self.cards[card].shared_mem.iter().any(|(&base,table)|
                    base<start+len && start<base+table.len() as u64) {
                return Err("invalid or overlapping fake eDMA upload".into());
            }
            let ecb = shared_offset as u32;
            self.cards[card].edma_store.insert(ecb, programs[0].clone());
            Ok(Job {
                group: crate::packets::Group::Edma,
                program: self.cards[card].shared_va + shared_offset,
                program_bytes: (programs[0].len() * 4) as u32,
                context: None,
                ecb,
                per_engine: true,
                completions: 5,
            })
        }
        fn dispatch_compute_edma_chain(&mut self, card: usize, jobs: &[Job]) -> Result<u64> {
            if !(1..=32).contains(&jobs.len()) { return Err("invalid eDMA job count".into()); }
            for j in jobs {
                let words = self.cards[card].edma_store[&j.ecb].clone();
                self.cards[card].edma_jobs.push_back(words);
                self.cards[card].cg_seq += 1;
            }
            if matches!(self.fault, FabricFaultMode::SubmitErrorAfterQueued { card: c } if c == card) {
                return Err("injected submit error after queuing compute_edma".into());
            }
            let target = self.cards[card].cg_seq;
            self.step_all()?;
            Ok(target)
        }
        fn wait_compute_cg(&mut self, card: usize, target: u64, timeout: Duration) -> Result<bool> {
            self.check_stop()?;
            self.drain_compute_cg(card, target, timeout)
        }
        fn drain_compute_cg(
            &mut self,
            card: usize,
            target: u64,
            _timeout: Duration,
        ) -> Result<bool> {
            self.step_all()?;
            if self.cards[card].cg_done>target { return Err("unexpected CG overshoot".into()); }
            Ok(self.cards[card].cg_done == target)
        }
        fn destroy_all_qps(&mut self) {
            if self.qps_alive {
                self.observe_hold(true);
                self.qps_alive = false;
                self.destroy_qps_calls += 1;
                self.wire_queue.clear();
            }
        }
        fn check_async_errors(&self, card: usize) -> Result<()> {
            if let Some(err) = &self.sob_reset_fault {
                return Err(err.clone().into());
            }
            // Optional post-drain late arrival injection checked in Stage 4.
            let _ = card;
            Ok(())
        }
        fn verify_non_interference(&self) -> Result<()> {
            Ok(())
        }
        fn check_stop(&self) -> Result<()> {
            if self.stop_requested {
                return Err("stopped by SIGTERM/SIGINT; closing cards cleanly".into());
            }
            Ok(())
        }
        fn poll_progress(&mut self) -> Result<()> {
            if let Some(((card, hw_port), delay)) = self.abort_hook.late_launch_port.take() {
                std::thread::sleep(delay);
                let a = self.cards[card].arcs.get_mut(&hw_port).unwrap();
                a.prog_ctrl.issued = a.prog_ctrl.arm;
                a.prog_ctrl.state = PROG_STATE_RUNNING;
            }
            self.step_all()?;
            self.poll_hold()?;
            // Inject late arrival after all sizes drained if configured (caught by Stage 4!).
            if !self.injected_late
                && let FabricFaultMode::ArrivalAfterDrain { dst_card } = self.fault
                && self.total_wire_steps_seen > 0
                && self.cards.iter().all(|c| c.edma_jobs.is_empty())
                && self.cards.iter().all(|c| {
                    c.arcs
                        .values()
                        .all(|a| a.prog_ctrl.state == PROG_STATE_IDLE && a.in_flight == 0)
                })
                && self.cards[dst_card].sobs[SOB_ARR0_IDX as usize] == 0
                && self.cards[dst_card].arcs.values().all(|a| a.prog_ctrl.prog_runs >= 1)
            {
                self.injected_late = true;
                self.apply_sob(dst_card, SOB_ARR0_IDX as usize, SOB_ADD_ONE)?;
            }
            Ok(())
        }
    }

    #[test]
    fn dry_run_plans_cover_all_four_modes_modules_0_3_and_4_7_and_sob_bounds() {
        let cases = [
            (ExchangeMode::OneWay, vec![0, 1], 3, 13),
            (ExchangeMode::BothWays, vec![0, 2], 3, 13), // asymmetric crossed pair (0, 2)!
            (ExchangeMode::BothWays, vec![4, 6], 3, 13), // modules 4-7 asymmetric pair (4, 6)!
            (ExchangeMode::FanIn, vec![0, 1, 2], 6, 13),
            (ExchangeMode::FanIn, vec![4, 5, 6, 7], 9, 13),
            (ExchangeMode::AllToAll, vec![0, 1, 2, 3], 9, 13),
            (ExchangeMode::AllToAll, vec![4, 5, 6, 7], 9, 13),
        ];
        for (mode, modules, exp_arr, exp_ack) in cases {
            let plan = ProgExchangePlan::build(&ProgExchangeConfig {
                mode,
                modules: modules.clone(),
                ..ProgExchangeConfig::default()
            })
            .unwrap();
            assert_eq!(plan.sob_bounds.max_arr_per_card, exp_arr);
            assert_eq!(plan.sob_bounds.max_local_ack_per_port, exp_ack);
            assert!(plan.wait_armed, "wait_armed MUST default to true");
            assert!(plan.sizes.contains(&14_336));
            assert!(plan.sizes.contains(&57_344));
            assert!(plan.sizes.contains(&65_537));
            let text = plan.format_dry_run();
            assert!(text.contains(mode.as_str()));
            assert!(text.contains("wait_armed=true"));
            assert!(text.contains("14336"));
            assert!(text.contains("57344"));
        }

        // Invalid module counts / duplicates refused.
        assert!(
            ProgExchangePlan::build(&ProgExchangeConfig {
                mode: ExchangeMode::OneWay,
                modules: vec![0, 1, 2],
                ..ProgExchangeConfig::default()
            })
            .is_err()
        );
        assert!(
            ProgExchangePlan::build(&ProgExchangeConfig {
                mode: ExchangeMode::FanIn,
                modules: vec![0, 1],
                ..ProgExchangeConfig::default()
            })
            .is_err()
        );
        assert!(
            ProgExchangePlan::build(&ProgExchangeConfig {
                mode: ExchangeMode::AllToAll,
                modules: vec![0, 0],
                ..ProgExchangeConfig::default()
            })
            .is_err()
        );
    }

    #[test]
    fn large_group_packet_replay_requires_opt_in_and_checks_every_link() -> Result<()> {
        for (cards,mode) in [(5,ExchangeMode::AllToAll),(6,ExchangeMode::AllToAll),
            (7,ExchangeMode::AllToAll),(8,ExchangeMode::AllToAll),(8,ExchangeMode::FanIn)] {
            let long = cards==8 && mode==ExchangeMode::AllToAll;
            let cfg = ProgExchangeConfig {modules:(0..cards).rev().collect(),mode,
                sizes:vec![64,257],steps:if long {512} else {26},timeout_secs:120,
                dry_run:true,..Default::default()};
            assert!(ProgExchangePlan::build(&cfg).unwrap_err().to_string().contains("--qualify-5-8"));
            let plan = ProgExchangePlan::build_for_scale(&cfg,ExchangeScale::QualifyFiveToEight)?;
            let mut fab = FakeMultiCardFabric::new(&plan,WireDeliveryOrder::Reversed,FabricFaultMode::None);
            let out = execute_prog_exchange(&plan,&mut fab);
            assert_eq!(out.exit_code(),EXIT_PASS,"{cards} {mode:?} {out:?}");
            assert_eq!(out.total_byte_mismatches,0);
            assert_eq!(out.total_exchanges,2*u64::from(cfg.steps));
            assert_eq!(out.wiring_links_verified,plan.active_ports.len());
            let endpoints = if mode==ExchangeMode::AllToAll {usize::from(cards)} else {2};
            assert_eq!(plan.required_qp_links().len(),3 * (usize::from(cards)-1) * endpoints);
            assert!(fab.sob_reset_fault.is_none());
            for (c,card) in fab.cards.iter().enumerate() {
                assert_eq!(card.sobs,[0;64]);
                assert_eq!(u32::from(card.max_sobs[SOB_ARR0_IDX as usize]),plan.expected_arrivals_for_card(c));
                assert!(card.edma_store.keys().all(|&off| u64::from(off) >= LARGE_EDMA_BASE_OFF));
                assert_eq!(card.shared_mem.len(),plan.active_ports_from(c).len());
            }
        }
        Ok(())
    }

    #[test]
    fn large_group_static_descriptor_edges_and_all_table_ranges() -> Result<()> {
        for count in 2..=8 {
            for pace_us in [0,40] {
                let cfg = ProgExchangeConfig {modules:(0..count).collect(),steps:512,sizes:vec![64],
                    pace_us,dry_run:true,..Default::default()};
                let large = count>4;
                let scale = if large {ExchangeScale::QualifyFiveToEight} else {ExchangeScale::Standard};
                let plan = ProgExchangePlan::build_for_scale(&cfg,scale)?;
                let cap = plan.batch_steps();
                if count==8 { assert_eq!(cap,if pace_us==0 {24} else {22}); }
                if !large {
                    assert_eq!((cap,plan.command_offset()),(25,320<<10));
                    assert!(ProgExchangePlan::build_for_scale(&cfg,ExchangeScale::QualifyFiveToEight).is_err());
                }
                let base = n::prog::PROG_HBM_SHARED_BASE;
                let end = plan.command_offset()+u64::from(plan.steps.div_ceil(cap))*SHARED_EDMA_BATCH_STRIDE;
                plan.check_shared_layout(base,end,true)?;
                assert!(end<=2<<20 && plan.check_shared_layout(base,end-1,true).is_err());
                assert!(plan.check_shared_layout(0x5fff_f000,end,true).is_err());
                plan.check_shared_layout(base,scale.table_bytes(),false)?;
                assert!(plan.check_shared_layout(base,scale.table_bytes()-1,false).is_err());
                for port in &plan.active_ports {
                    assert!((port.src_table_slot+1) as u64*SHARED_TABLE_STRIDE<=plan.command_offset());
                }
                let batch = |steps| build_card_edma_batch(&plan,0,64,1,1+steps,0x1001_6000_2000_0000);
                let programs = batch(cap)?;
                let bytes = (programs[0].len()*4) as u32;
                assert_eq!(bytes,cap*4*(42+6*(u32::from(count)-1)+6*u32::from(pace_us!=0)));
                assert!(bytes<=STATIC_DESC_MAX && (cap==25 || bytes+bytes/cap>STATIC_DESC_MAX));
                assert!(batch(cap+1).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn large_group_rejects_short_last_card_before_issuing_any_work() -> Result<()> {
        let cfg = ProgExchangeConfig {modules:(0..8).collect(),steps:2,sizes:vec![64],..Default::default()};
        let plan = ProgExchangePlan::build_for_scale(&cfg,ExchangeScale::QualifyFiveToEight)?;
        for shared in [false,true] {
            let mut fab = FakeMultiCardFabric::new(&plan,WireDeliveryOrder::Fifo,FabricFaultMode::None);
            if shared { fab.cards[7].shared_len = 672<<10; } else { fab.cards[7].hbm.pop(); }
            let out = execute_prog_exchange(&plan,&mut fab);
            assert_eq!(out.exit_code(),EXIT_HW_ERROR);
            assert!(out.hw_error.unwrap().contains(if shared {"hbm_shared"} else {"global_hbm"}));
            assert_eq!(out.wiring_links_verified,0);
            assert!(fab.cards.iter().all(|c| c.clear_all_sobs_calls==0 && c.edma_store.is_empty()
                && c.shared_mem.is_empty() && c.arcs.values().all(|a| a.ctrl.state==n::UNBOUND)));
        }
        Ok(())
    }

    #[test]
    fn large_group_unique_wire_tags_cover_all_512_steps() {
        let mut tags = BTreeSet::new();
        for src in 0..8 {
            for k in 0..512 {
                let bytes = build_tx_buffer(0,src,k,4);
                assert!(bytes.iter().enumerate().all(|(off,&b)| b!=exchange_poison_byte(0,src,off)));
                assert!(tags.insert(bytes));
            }
        }
    }

    #[test]
    fn offline_fabric_passes_all_four_modes_with_exact_bytes_and_bounded_sobs() {
        let test_sizes = vec![4096, 14_336, 57_344, 65_537];
        let scenarios = [
            (ExchangeMode::OneWay, vec![0, 1], WireDeliveryOrder::Fifo, 32, true, 0),
            (ExchangeMode::BothWays, vec![0, 2], WireDeliveryOrder::Reversed, 32, true, 10),
            (ExchangeMode::FanIn, vec![0, 1, 2], WireDeliveryOrder::Reversed, 24, true, 0),
            (ExchangeMode::FanIn, vec![4, 5, 6, 7], WireDeliveryOrder::Reversed, 24, true, 40),
            (ExchangeMode::AllToAll, vec![0, 1, 2, 3], WireDeliveryOrder::Reversed, 24, false, 0),
        ];
        for (mode, modules, order, steps, wait_armed, pace_us) in scenarios {
            let plan = ProgExchangePlan::build(&ProgExchangeConfig {
                mode,
                modules: modules.clone(),
                sizes: test_sizes.clone(),
                steps,
                timeout_secs: 15,
                wait_armed,
                pace_us,
                ..ProgExchangeConfig::default()
            })
            .unwrap();
            let mut fab = FakeMultiCardFabric::new(&plan, order, FabricFaultMode::None);
            let out = execute_prog_exchange(&plan, &mut fab);
            assert_eq!(
                out.exit_code(),
                EXIT_PASS,
                "mode={mode:?} modules={modules:?}: {out:?}"
            );
            assert_eq!(out.wiring_links_verified, plan.active_ports.len());
            assert_eq!(out.cases.len(), test_sizes.len());
            assert_eq!(out.total_byte_mismatches, 0);
            assert!(out.total_bytes_checked > 0);
            assert!(fab.sob_reset_fault.is_none());

            // Verify every card's SOB high-water marks stayed strictly within declared bounds!
            for (c, card) in fab.cards.iter().enumerate().take(modules.len()) {
                assert!(
                    u32::from(card.max_sobs[SOB_ARR0_IDX as usize])
                        <= plan.sob_bounds.max_arr_per_card,
                    "arr0 exceeded bound on card {c}"
                );
                assert!(
                    u32::from(card.max_sobs[SOB_ARR1_IDX as usize])
                        <= plan.sob_bounds.max_arr_per_card,
                    "arr1 exceeded bound on card {c}"
                );
                for lane in 0..3usize {
                    for b in 0..3usize {
                        assert!(
                            u32::from(card.max_sobs[NET_TRIG_OFFSET as usize + lane * 3 + b])
                                <= plan.sob_bounds.max_trig_per_card
                        );
                    }
                }
                for p in plan.active_ports_from(c) {
                    assert!(
                        u32::from(card.max_sobs[usize::from(p.link.local_port)])
                            <= plan.sob_bounds.max_local_ack_per_port
                    );
                }
            }
            // Verify on-card pacing actually produced >= pace_us gap when pace_us > 0!
            if pace_us > 0 {
                let gap = out.cases[0].primary_stats.gap_p50_us().unwrap();
                assert!(
                    gap >= f64::from(pace_us),
                    "mode={mode:?} pace={pace_us}: expected gap >= {pace_us} us, got {gap:.3}"
                );
            }
            // Verify every case printed top-10 slowest indices and separated first from rest!
            let formatted = out.cases[0].format_lines(mode);
            assert!(formatted.contains("SLOWEST_10"));
            assert!(formatted.contains("first_us="));
        }
    }

    #[test]
    fn offline_fabric_catches_signal_before_last_byte_on_single_and_multi_sender() {
        for (mode, modules, src_card, target_stripe) in [
            (ExchangeMode::OneWay, vec![0, 1], 0, 2),
            (ExchangeMode::FanIn, vec![0, 1, 2, 3], 2, 0),
            (ExchangeMode::AllToAll, vec![0, 1, 2, 3], 3, 1),
        ] {
            let plan = ProgExchangePlan::build(&ProgExchangeConfig {
                mode,
                modules,
                sizes: vec![65_537],
                steps: 8,
                timeout_secs: 10,
                ..ProgExchangeConfig::default()
            })
            .unwrap();
            let mut fab = FakeMultiCardFabric::new(
                &plan,
                WireDeliveryOrder::Reversed,
                FabricFaultMode::SignalBeforeLastByte {
                    src_card,
                    target_step: 5,
                    target_stripe,
                },
            );
            let out = execute_prog_exchange(&plan, &mut fab);
            assert_eq!(out.exit_code(), EXIT_FAIL, "{mode:?}: {out:?}");
            assert!(out.total_byte_mismatches >= 1);
            assert_eq!(out.drain, DrainState::Drained);
            assert!(fab.destroy_qps_calls >= 1);
        }
    }

    #[test]
    fn mutation_test_0x8000_7fff_in_encoded_edma_words_triggers_card_reset() {
        let plan = ProgExchangePlan::build(&ProgExchangeConfig {
            mode: ExchangeMode::BothWays,
            modules: vec![0, 1],
            sizes: vec![4096],
            steps: 2,
            timeout_secs: 10,
            ..ProgExchangeConfig::default()
        })
        .unwrap();
        let mut fab = FakeMultiCardFabric::new(&plan, WireDeliveryOrder::Fifo, FabricFaultMode::None);
        let hbm_va = fab.hbm_va(0);
        let mut progs = build_card_edma_batch(&plan, 0, 4096, 0, 1, hbm_va).unwrap();
        let expect_sub = sob_sub(3).unwrap();
        let mut mutated = 0usize;
        for w in &mut progs[0] {
            if *w == expect_sub {
                *w = 0x8000_7fff; // +32,767 instead of -3 -> overflow!
                mutated += 1;
            }
        }
        assert_eq!(mutated, 1);
        fab.configure_monitor_unarmed(
            0,
            MonitorArmConfig {
                mon_idx: MON_WAITER_IDX,
                sob_idx: SOB_ARR0_IDX,
                target: 1,
                dst_lbw64: compute_edma_fence3_addrs()[0],
                payload_data: 1,
                retire_by_firing: false,
            },
        )
        .unwrap();
        fab.write_sob(0, SOB_ARR0_IDX, sob_set(3).unwrap()).unwrap();
        let job = fab.upload_compute_edma_programs(0, 0, &progs).unwrap();
        let err = fab.dispatch_compute_edma_chain(0, &[job]).unwrap_err();
        assert!(
            err.to_string().contains("card reset") && err.to_string().contains("overflow"),
            "0x8000_7fff mutation MUST fail with overflow card reset: {err}"
        );
    }

    #[test]
    fn mutation_test_wrong_sign_on_remote_arrival_rejected_and_triggers_card_reset() {
        // 1. Validator itself refuses SOB_SUB_ONE and 0x8000_7fff on WtdDesc.remote_sob_data!
        let plan = ProgExchangePlan::build(&ProgExchangeConfig {
            mode: ExchangeMode::BothWays,
            modules: vec![0, 1],
            sizes: vec![4096],
            steps: 2,
            timeout_secs: 10,
            ..ProgExchangeConfig::default()
        })
        .unwrap();
        let tmp_fab = FakeMultiCardFabric::new(&plan, WireDeliveryOrder::Fifo, FabricFaultMode::None);
        let p0 = plan.active_ports[0];
        let mut bad_descs =
            build_port_descs(&plan, p0, 4096, tmp_fab.hbm_va(0), tmp_fab.hbm_va(1)).unwrap();
        let hw = u32::from(p0.link.local_port);
        let dummy_owner = n::Owner {
            cookie: 1,
            role: n::NIC_UP,
            arc: 45 + hw,
            rank: (HLS2_INTERNAL_MASK & ((1u32 << hw) - 1)).count_ones(),
            engines: HLS2_INTERNAL_MASK.count_ones(),
            queue_mask: 3,
            up_ports: HLS2_INTERNAL_MASK,
            out_ports: 0,
            slot: hw,
            qpn: 100,
            comm: 0,
            peer: 1,
            pool_lo: tmp_fab.hbm_va(0) as u32,
            pool_hi: (tmp_fab.hbm_va(0) >> 32) as u32,
            pool_bytes: tmp_fab.hbm_bytes(0),
            sob_lbw: G2CF_NET_SOB_BASE * 4
                + g2cf_proto::network::sm2::SM2_BASE_LBW
                + NET_TRIG_OFFSET * 4,
            sob_count: 40,
            ..n::Owner::default()
        };
        let dummy_lease = WtdLease {
            magic: WTD_MAGIC,
            abi: n::ABI,
            cookie: 1,
            local_ack_sob: local_ack_sob_for_port(hw),
            remote_pool_lo: tmp_fab.hbm_va(1) as u32,
            remote_pool_hi: (tmp_fab.hbm_va(1) >> 32) as u32,
            remote_pool_bytes: tmp_fab.hbm_bytes(1),
            remote_sob_lbw: PROG_ARR0_LBW,
            remote_sob_count: 2,
            peer_module: 1,
            peer_port: u32::from(p0.link.remote_port),
            wq_size: DEFAULT_WQ_SIZE,
            timeout_polls: WTD_MAX_TIMEOUT,
            ..WtdLease::default()
        };
        bad_descs[0].remote_sob_data = SOB_SUB_ONE;
        assert_eq!(
            bad_descs[0].validate(&dummy_owner, &dummy_lease, trig_base_for_lane(0).unwrap(), None),
            Err(Fault::Packet),
            "WtdDesc::validate must refuse negative remote_sob_data (SOB_SUB_ONE)"
        );
        bad_descs[0].remote_sob_data = 0x8000_7fff;
        // 0x8000_7fff is syntactically +32767 (a positive add), so wire injection tests overflow!
        let mut fab = FakeMultiCardFabric::new(
            &plan,
            WireDeliveryOrder::Fifo,
            FabricFaultMode::WrongSignRemoteArrival {
                raw_sob_word: SOB_SUB_ONE,
            },
        );
        // Running with SOB_SUB_ONE injected on remote arrival underflows arr=0 -> -1 (card reset!).
        let out_under = execute_prog_exchange(&plan, &mut fab);
        assert!(
            matches!(out_under.exit_code(), EXIT_HW_ERROR | EXIT_NOT_DRAINED),
            "expected HW_ERROR or NOT_DRAINED on card reset, got {out_under:?}"
        );
        assert!(
            fab.sob_reset_fault
                .as_deref()
                .is_some_and(|s| s.contains("card reset") && s.contains("underflow")),
            "SOB_SUB_ONE remote arrival must trigger underflow card reset, got {:?}",
            fab.sob_reset_fault
        );

        // 2. 0x8000_7fff injected on remote arrival overflows arr -> card reset!
        let mut fab_over = FakeMultiCardFabric::new(
            &plan,
            WireDeliveryOrder::Fifo,
            FabricFaultMode::WrongSignRemoteArrival {
                raw_sob_word: 0x8000_7fff,
            },
        );
        let out_over = execute_prog_exchange(&plan, &mut fab_over);
        assert!(
            matches!(out_over.exit_code(), EXIT_HW_ERROR | EXIT_NOT_DRAINED),
            "expected HW_ERROR or NOT_DRAINED on card reset, got {out_over:?}"
        );
        assert!(
            fab_over
                .sob_reset_fault
                .as_deref()
                .is_some_and(|s| s.contains("card reset") && s.contains("overflow")),
            "0x8000_7fff remote arrival must trigger overflow card reset, got {:?}",
            fab_over.sob_reset_fault
        );
    }

    #[test]
    fn mutation_test_duplicate_arrival_and_arrival_after_drain_are_caught() {
        let plan = ProgExchangePlan::build(&ProgExchangeConfig {
            mode: ExchangeMode::BothWays,
            modules: vec![0, 1],
            sizes: vec![4096],
            steps: 8,
            timeout_secs: 10,
            ..ProgExchangeConfig::default()
        })
        .unwrap();

        // 1. Duplicate arrival (+1 extra on arr at step 3) -> caught as residual arrival count!
        let mut fab_dup = FakeMultiCardFabric::new(
            &plan,
            WireDeliveryOrder::Fifo,
            FabricFaultMode::DuplicateArrival {
                dst_card: 1,
                target_step: 3,
            },
        );
        let out_dup = execute_prog_exchange(&plan, &mut fab_dup);
        assert_eq!(out_dup.exit_code(), EXIT_FAIL, "{out_dup:?}");
        assert!(
            out_dup
                .behavior_error
                .as_deref()
                .is_some_and(|s| s.contains("residual arrival SOB")),
            "duplicate arrival must be caught, got {:?}",
            out_dup.behavior_error
        );
        assert_eq!(out_dup.drain, DrainState::Drained);

        // 2. Late arrival after drain -> caught by Stage 4 post-drain zero check!
        let mut fab_late = FakeMultiCardFabric::new(
            &plan,
            WireDeliveryOrder::Fifo,
            FabricFaultMode::ArrivalAfterDrain { dst_card: 0 },
        );
        let out_late = execute_prog_exchange(&plan, &mut fab_late);
        assert_eq!(out_late.exit_code(), EXIT_FAIL, "{out_late:?}");
        assert!(
            out_late
                .behavior_error
                .as_deref()
                .is_some_and(|s| s.contains("late arrival") || s.contains("residual arrival")),
            "late arrival after drain must be caught, got {:?}",
            out_late.behavior_error
        );
        assert_eq!(out_late.drain, DrainState::Drained);
    }

    #[test]
    fn exchange_abort_drains_only_published_targets_and_never_clears_on_uncertainty() {
        let plan = ProgExchangePlan::build(&ProgExchangeConfig {
            modules: vec![0,1], sizes: vec![4096], steps: 146, ..Default::default()
        }).unwrap();
        for (target,outcome) in [(127,DrainState::Drained),(128,DrainState::NotDrained),
            (CG_TARGET_UNKNOWN,DrainState::NotDrained)] {
            let mut fab = FakeMultiCardFabric::new(&plan, WireDeliveryOrder::Fifo, FabricFaultMode::None);
            for (c,card) in fab.cards.iter_mut().enumerate() {
                card.cg_seq=if c==0 {127} else {168};
                card.cg_done=card.cg_seq;
            }
            let active = [Some(target),Some(168)];
            assert_eq!(teardown_uncoordinated_all_cards(&plan,&mut fab,&mut BTreeMap::new(),&active),outcome);
            assert_eq!(fab.destroy_qps_calls,1);
            assert!(fab.sob_reset_fault.is_none());
            for card in &fab.cards {
                assert_eq!(card.clear_all_sobs_calls,u32::from(outcome==DrainState::Drained));
            }
        }
    }

    #[test]
    fn stop_during_unacknowledged_launch_preserves_all_counters() {
        let plan = ProgExchangePlan::build(&ProgExchangeConfig {
            modules: vec![0, 1], sizes: vec![4096], steps: 2, ..Default::default()
        }).unwrap();
        let mut fab = FakeMultiCardFabric::new(&plan, WireDeliveryOrder::Fifo, FabricFaultMode::None);
        let p = &plan.active_ports[0];
        let key = (p.src_card, p.link.local_port);
        fab.cards[key.0].arcs.get_mut(&key.1).unwrap().prog_ctrl.arm = 1;
        let mut seqs = BTreeMap::from([(key, 1)]);
        assert_eq!(teardown_uncoordinated_all_cards(&plan, &mut fab, &mut seqs, &[None; 2]),
            DrainState::NotDrained);
        assert_eq!(seqs[&key], 1);
        assert_eq!(fab.destroy_qps_calls, 1);
        assert!(fab.cards.iter().all(|card| card.clear_all_sobs_calls == 0));
    }

    #[test]
    fn teardown_abort_final_read_check_handles_deadline_edge_cases() {
        let plan = ProgExchangePlan::build(&ProgExchangeConfig {
            modules: vec![0, 1], sizes: vec![4096], steps: 2, ..Default::default()
        }).unwrap();
        let last = plan.active_ports.last().unwrap();
        let last_key = (last.src_card, last.link.local_port);
        let setup = |late_last: bool| {
            let mut fab = FakeMultiCardFabric::new(&plan, WireDeliveryOrder::Fifo, FabricFaultMode::None);
            let mut verified = 0;
            bind_and_probe(&plan, &mut fab, Instant::now() + Duration::from_secs(2), &mut verified, false)
                .unwrap();
            let mut seqs = BTreeMap::new();
            for p in &plan.active_ports {
                let key = (p.src_card, p.link.local_port);
                let a = fab.cards[key.0].arcs.get_mut(&key.1).unwrap();
                a.in_flight = 1;
                a.ring_slot_words[0] = 2;
                a.ring_slots[0][1] = 0x08 << 24;
                a.prog_total = 1;
                a.prog_issued = 1;
                a.prog_launch_seq = 1;
                a.prog_ctrl.arm = 1;
                if late_last && key == last_key {
                    a.prog_ctrl.issued = 0;
                    a.prog_ctrl.state = PROG_STATE_IDLE;
                } else {
                    a.prog_ctrl.issued = 1;
                    a.prog_ctrl.state = PROG_STATE_RUNNING;
                }
                seqs.insert(key, 1);
            }
            for card in &mut fab.cards {
                card.clear_all_sobs_calls = 0;
                card.cg_seq = 1;
                card.cg_done = 1;
            }
            (fab, seqs)
        };
        let n_ports = plan.active_ports.len();
        let active = [Some(1), Some(1)];

        // 1. Preemption past the 50 ms deadline during pass 1: all ports already
        //    acknowledged ABORT, so the final read-only check decides `Drained`
        //    without any extra write.
        let (mut fab, mut seqs) = setup(false);
        fab.abort_hook.preempt_first_abort = Some(Duration::from_millis(65));
        assert_eq!(teardown_uncoordinated_all_cards(&plan, &mut fab, &mut seqs, &active), DrainState::Drained);
        assert_eq!((fab.abort_hook.abort_cmd_writes, fab.abort_hook.abort_arm_writes), (n_ports, n_ports));
        assert!(fab.cards.iter().all(|c| c.clear_all_sobs_calls == 1));

        // 2. Last port completes LAUNCH and acknowledges ABORT on the final pass
        //    after the deadline has already elapsed: final read-only check sees all
        //    ports halted with no extra write.
        let (mut fab, mut seqs) = setup(true);
        fab.abort_hook.late_launch_port = Some((last_key, Duration::from_millis(65)));
        assert_eq!(teardown_uncoordinated_all_cards(&plan, &mut fab, &mut seqs, &active), DrainState::Drained);
        assert_eq!((fab.abort_hook.abort_cmd_writes, fab.abort_hook.abort_arm_writes), (n_ports, n_ports));
        assert!(fab.cards.iter().all(|c| c.clear_all_sobs_calls == 1));

        // 3. One port never acknowledges ABORT (`arm != issued`): stays `NotDrained`
        //    after 50 ms, preserves all SOBs, and never rewrites the mailbox.
        let (mut fab, mut seqs) = setup(false);
        fab.abort_hook.never_ack_abort_port = Some(last_key);
        let t0 = Instant::now();
        assert_eq!(teardown_uncoordinated_all_cards(&plan, &mut fab, &mut seqs, &active), DrainState::NotDrained);
        assert!(t0.elapsed() < Duration::from_secs(1), "unexpected long wait: {:?}", t0.elapsed());
        assert_eq!((fab.abort_hook.abort_cmd_writes, fab.abort_hook.abort_arm_writes), (n_ports, n_ports));
        assert_eq!(fab.destroy_qps_calls, 1);
        assert!(fab.cards.iter().all(|c| c.clear_all_sobs_calls == 0));
    }

    #[test]
    fn offline_faults_dead_peer_lost_packet_mid_run_stop_and_submit_error_drain_safely() {
        let plan = ProgExchangePlan::build(&ProgExchangeConfig {
            mode: ExchangeMode::AllToAll,
            modules: vec![0, 1, 2, 3],
            sizes: vec![4096],
            steps: 12,
            timeout_secs: 5,
            ..ProgExchangeConfig::default()
        })
        .unwrap();

        // 1. Dead peer (card 2 stops sending after step 4) -> destroy_qp FIRST,
        //    all 4 cards drain cleanly, zero SOB resets, zero wrong data released!
        let mut fab_dead = FakeMultiCardFabric::new(
            &plan,
            WireDeliveryOrder::Fifo,
            FabricFaultMode::DeadPeer {
                dead_card: 2,
                after_steps: 4,
            },
        );
        // Shorten deadline by running with a 5 s timeout? No — test timeout fast by using
        // a 1-second check? Wait: plan enforces timeout >= 5 s, so test DeadPeer/LostPacket
        // with a quick custom plan timeout override inside unit test (still exercises exact code)!
        let mut fast_plan = plan.clone();
        fast_plan.timeout_secs = 1;
        let out_dead = execute_prog_exchange(&fast_plan, &mut fab_dead);
        assert_eq!(out_dead.exit_code(), EXIT_HW_ERROR, "{out_dead:?}");
        assert_eq!(out_dead.drain, DrainState::Drained);
        assert_eq!(fab_dead.destroy_qps_calls, 1);
        assert!(fab_dead.sob_reset_fault.is_none());

        // 2. Lost packet on card 1 step 3 -> timeout + clean drain on all 4 cards!
        let mut fab_loss = FakeMultiCardFabric::new(
            &fast_plan,
            WireDeliveryOrder::Fifo,
            FabricFaultMode::LostPacket {
                src_card: 1,
                target_step: 3,
            },
        );
        let out_loss = execute_prog_exchange(&fast_plan, &mut fab_loss);
        assert_eq!(out_loss.exit_code(), EXIT_HW_ERROR, "{out_loss:?}");
        assert_eq!(out_loss.drain, DrainState::Drained);
        assert_eq!(fab_loss.destroy_qps_calls, 1);
        assert!(fab_loss.sob_reset_fault.is_none());

        // 3. Mid-run SIGTERM/SIGINT -> immediate clean drain on all 4 cards!
        let mut fab_stop = FakeMultiCardFabric::new(
            &fast_plan,
            WireDeliveryOrder::Fifo,
            FabricFaultMode::MidRunStop { after_steps: 2 },
        );
        let out_stop = execute_prog_exchange(&fast_plan, &mut fab_stop);
        assert_eq!(out_stop.exit_code(), EXIT_HW_ERROR, "{out_stop:?}");
        assert_eq!(out_stop.drain, DrainState::Drained);
        assert_eq!(fab_stop.destroy_qps_calls, 1);
        assert!(fab_stop.sob_reset_fault.is_none());

        // 4. SubmitErrorAfterQueued on card 2 -> NOT_DRAINED (exit 4) and ZERO cards clear SOBs!
        let mut fab_sub = FakeMultiCardFabric::new(
            &fast_plan,
            WireDeliveryOrder::Fifo,
            FabricFaultMode::SubmitErrorAfterQueued { card: 2 },
        );
        let out_sub = execute_prog_exchange(&fast_plan, &mut fab_sub);
        assert_eq!(out_sub.exit_code(), EXIT_NOT_DRAINED, "{out_sub:?}");
        assert_eq!(out_sub.drain, DrainState::NotDrained);
        assert_eq!(fab_sub.destroy_qps_calls, 1);
        // Only Stage 0 cleared SOBs (1 call/card); teardown MUST NOT clear any card's SOBs!
        for (c, card) in fab_sub.cards.iter().enumerate().take(4) {
            assert_eq!(
                card.clear_all_sobs_calls, 1,
                "card {c} SOBs must stay uncleared when any card is NOT_DRAINED"
            );
        }
        // 5. Stopped sender in 4-card fan-in -> receiver + all senders drain cleanly!
        let mut fan_plan = ProgExchangePlan::build(&ProgExchangeConfig {
            mode: ExchangeMode::FanIn,
            modules: vec![0, 1, 2, 3],
            sizes: vec![4096],
            steps: 10,
            timeout_secs: 5,
            ..ProgExchangeConfig::default()
        })
        .unwrap();
        fan_plan.timeout_secs = 1;
        let mut fab_stopped = FakeMultiCardFabric::new(
            &fan_plan,
            WireDeliveryOrder::Reversed,
            FabricFaultMode::DeadPeer {
                dead_card: 1,
                after_steps: 3,
            },
        );
        let out_stopped = execute_prog_exchange(&fan_plan, &mut fab_stopped);
        assert_eq!(out_stopped.exit_code(), EXIT_HW_ERROR, "{out_stopped:?}");
        assert_eq!(out_stopped.drain, DrainState::Drained);
        assert_eq!(fab_stopped.destroy_qps_calls, 1);
        assert!(fab_stopped.sob_reset_fault.is_none());
    }

    #[test]
    fn offline_fabric_200_step_all_to_all_wraps_ring_25_times_with_256k_size() {
        let plan = ProgExchangePlan::build(&ProgExchangeConfig {
            mode: ExchangeMode::AllToAll,
            modules: vec![0, 1, 2, 3],
            sizes: vec![4096, 65_536, 262_144],
            steps: 200,
            timeout_secs: 30,
            wait_armed: true,
            pace_us: 0,
            ..ProgExchangeConfig::default()
        })
        .unwrap();
        // Verify static compute_edma batch sizes for 200 steps (8 x 25 steps) fit <8192 B.
        let batch = build_card_edma_batch(&plan, 0, 262_144, 0, BATCH_STEPS, 0x1001_6000_2000_0000).unwrap();
        assert!(batch[0].len() * 4 < 8192 && (batch[0].len() * 4).is_multiple_of(8));

        // Run full 200-step 4-card all-to-all at 4 KiB through the real packet executor (25 ring wraps/port)!
        let plan_200 = ProgExchangePlan::build(&ProgExchangeConfig {
            mode: ExchangeMode::AllToAll,
            modules: vec![0, 1, 2, 3],
            sizes: vec![4096],
            steps: 200,
            timeout_secs: 30,
            wait_armed: true,
            pace_us: 0,
            ..ProgExchangeConfig::default()
        })
        .unwrap();
        let mut fab = FakeMultiCardFabric::new(&plan_200, WireDeliveryOrder::Reversed, FabricFaultMode::None);
        let out = execute_prog_exchange(&plan_200, &mut fab);
        assert_eq!(out.exit_code(), EXIT_PASS, "{out:?}");
        assert_eq!(out.total_exchanges, 200);
        assert_eq!(out.total_byte_mismatches, 0);
        assert_eq!(out.cases[0].primary_stats.count, 200);
        assert_eq!(out.cases[0].primary_stats.slowest.len(), 10);
        // Every active port executed 200 wire sends (25 full 8-slot ring wraps) and 13 LOCAL_SOBs!
        for (c, card) in fab.cards.iter().enumerate().take(4) {
            assert_eq!(card.max_sobs[SOB_ARR0_IDX as usize], 9);
            assert_eq!(card.max_sobs[SOB_ARR1_IDX as usize], 9);
            for p in plan_200.active_ports_from(c) {
                assert_eq!(card.arcs[&p.link.local_port].prog_ctrl.pulses(), 200);
                assert_eq!(card.max_sobs[usize::from(p.link.local_port)], 13);
            }
        }
    }

    #[test]
    fn diagnostic_controls_then_wire_use_the_same_fences_and_distinct_cursors() {
        fn sample(f: &FakeMultiCardFabric, c: usize, _: Instant) -> Result<timing::Anchor> {
            let tick = u64::from(f.cards[c].tick_cursor);
            let lo = (tick-0x0100_0000*c as u64)*20;
            Ok(timing::Anchor {tick,lo,hi:lo+40})
        }
        let plan = ProgExchangePlan::build(&ProgExchangeConfig {
            modules:vec![0,1,2,3],steps:26,sizes:timing::SIZES.to_vec(),..Default::default()
        }).unwrap();
        let mut fab = FakeMultiCardFabric::new(&plan,WireDeliveryOrder::Reversed,FabricFaultMode::None);
        let out = execute_cases(&plan,&mut fab,Some(sample));
        assert_eq!(out.exit_code(),EXIT_PASS,"{out:?}");
        assert_eq!(out.cases.len(),4);
        assert_eq!(out.total_exchanges,4*26);
        assert_eq!(out.total_bytes_checked,12*26*timing::SIZES.map(aligned_copy_bytes).map(u64::from).into_iter().sum::<u64>());
        for (c,card) in fab.cards.iter().enumerate() {
            assert_eq!(card.max_sobs[SOB_ARR0_IDX as usize],9);
            assert_eq!(card.max_sobs[SOB_ARR1_IDX as usize],9);
            assert!(card.sobs.iter().all(|&x| x==0));
            for p in plan.active_ports_from(c) {
                let a = &card.arcs[&p.link.local_port];
                assert_eq!(a.prog_ctrl.pulses(),5*26);
                assert_eq!(a.prog_ctrl.prog_runs,5);
                assert_eq!(a.wqe_index,(1+4*26)%DEFAULT_WQ_SIZE);
            }
        }
    }

    #[test]
    fn helper_roles_are_refused_for_prog_exchange_multi_card_sessions() {
        let helper_policy = super::super::ownership::SessionPolicy {
            card_count: 4,
            exchanges_enabled: true,
            helper_nic_requested: true,
            network_edma_local_copy_requested: false,
            require_unified_net_pools: true,
        };
        let err = super::super::ownership::validate_session_ownership(
            helper_policy,
            Some(super::super::ownership::COMPUTE_NET_CONFIG),
        )
        .unwrap_err();
        assert!(err.to_string().contains("helper roles on NIC ARCs"));

        let custom_nic_json = br#"[
            {"op":"replace","path":"/gaudi2/cores/engine_clusters/6/binary_name","value":"eng_custom_helper"}
        ]"#;
        let err2 = super::super::ownership::validate_session_ownership(
            super::super::ownership::SessionPolicy::multi_card_exchange(2, true),
            Some(custom_nic_json),
        )
        .unwrap_err();
        assert!(err2.to_string().contains("eng_custom_helper"));
    }
}

pub mod session;
mod stock;
/// Check the exact override and binary pins without acquiring a device.
/// Set `compact` for the combined MME and network image set.
pub fn verify_reader_images(card_count: usize, compact: bool) -> Result<()> {
    if crate::runtime::collective::nic_card::verify_joined_images(card_count)?.compact != compact {
        return Err("use mme-sram-net*.json for --waiter compact and compute-net*.json for stock readers".into());
    }
    Ok(())
}

pub use stock::{
    CHAIN_DEFAULT_SIZES, CHAIN_DEFAULT_STEPS, ChainOptions, run_chain,
    COLLECTIVES_DEFAULT_SIZES, COLLECTIVES_DEFAULT_STEPS, CollectivePattern, JoinedReportOptions,
    run_arrival_trace, run_collectives, run_compact_exchange, run_dag_edma_exchange, run_endurance,
    run_mme_exchange, run_tpc_exchange, run_tpc_load_trace,
};
