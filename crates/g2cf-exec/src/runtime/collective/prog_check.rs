// SPDX-License-Identifier: MIT OR Apache-2.0
//! Single-card, zero-wire-traffic live qualification test for `nic-up-prog`
//! (`G2CF_NET_WTD=1 G2CF_NET_WTD_PROG=1`, capability bit `CAP_WTD_PROG = 0x100`).
//!
//! Exercises the real 24-slot resident directory, 8-slot DCCM refill ring,
//! double-buffered 512 B ARC uDMA prefetch from `hbm_shared` (`ARC_REGION5_HBM1`),
//! self-arming SM2 monitor + `CP_FENCE3`, per-lane 3-bank trigger rotation,
//! 64-bit cumulative counters, program switching, zero-exchange programs, and
//! drained-idle slot re-registration with monotonic `prog_gen` — on **ONE card,
//! ONE internal scale-up port, ZERO wire traffic, ZERO `uverbs`, ZERO CQ4 HBM
//! fetch, and ZERO provoked faults**.
//!
//! On-card 50 MHz PSOC timing:
//! - Uses stock `compute_edma` (`DCORE0_EDMA_0`, Tier A proven for 50 MHz
//!   `WR_TIMESTAMP` + SM2 monitor + `CP_FENCE3`) to drive all 512 triggers and
//!   await all 512 local arrival signals in ONE chained `compute1` CCB submission
//!   (zero host steps between exchanges), recording a disjoint 128 B timestamp
//!   pair `(t_start, t_end)` per exchange from local trigger to `DCORE0_EDMA_0`
//!   release, and reporting `min / p50 / p99 / max` in microseconds.
//!
//! Exit codes:
//! - `0`: PASS (all stages passed, exact counts & generations, fresh monotonic 50 MHz
//!   timestamps, all monitors idle, queues drained)
//! - `1`: CLI / configuration error (no card opened)
//! - `2`: FAIL (functional/behavior mismatch such as early release or bad count, drained)
//! - `3`: HW_ERROR (open/auth/preflight/ARC fault/timeout/stop error, drained)
//! - `4`: NOT_DRAINED (parked NIC QMAN or `compute_edma` queue could not be emptied)

use super::nic_card::{
    G2CF_NET_SOB_BASE, LocalNicCard, MonitorArmConfig, NIC_PROG_SHA256, check_not_stopped,
    compute_edma_fence3_addrs, is_mon_status_idle, load_verified_api, verify_prog_environment,
};
use super::uverbs::{
    CardHealthSnapshot, CardPortSnapshot, discover_cards_sysfs, format_runner_reset_check,
    verify_post_close_health, verify_pre_open_operational,
};
use crate::packets::{Job, qman_fence3, qman_nop};
use g2cf_proto::network::{
    self as n,
    prog::{
        CAP_WTD_PROG, PROG_ARR0_LBW, PROG_ARR1_LBW, PROG_MAX_EXCHANGES, PROG_SLOTS,
        PROG_STATE_ABORTING, PROG_STATE_IDLE, PROG_STATE_RUNNING, PROG_TRIG_LANE0_LBW, ProgCmd,
        ProgCtrl, ProgDirEntry, WtdDesc, crc32c_descs, hbm_shared_ok, local_ack_sob_for_port,
        next_seq, trig_base_for_lane, verify_fault_markers_drained,
    },
    sm2::{
        NET_ABORT_SOB_OFFSET, NET_ARR_OFFSET, NET_AUX_MON_OFFSET, NET_MON_BASE, NET_SOB_BASE,
        NET_TRIG_OFFSET, SOB_ADD_ONE, SOB_SUB_ONE, is_mon_status_armed_for_id, sm2_mon_arm_lbw64,
        sob_set,
    },
    topology::{HLS2_EXTERNAL_MASK, nic_qman_fence3_addr},
    wtd::{CAP_WTD, WTD_MAGIC, WTD_MAX_TIMEOUT, WtdLease, safe_hbm_pool},
};
use std::fmt::Write as _;
use std::time::{Duration, Instant};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Exit codes for `g2cf-net nic-prog-check`.
pub const EXIT_PASS: u8 = 0;
pub const EXIT_FAIL: u8 = 2;
pub const EXIT_HW_ERROR: u8 = 3;
pub const EXIT_NOT_DRAINED: u8 = 4;

const PROG_CHECK_HBM_BYTES: u32 = 4 << 20; // 4 MiB in global_hbm (>= 128 MiB guard)
const PROG_CHECK_HBM_BYTES_PACED: u32 = 68 << 20; // 4 MiB base + 2 x 32 MiB on-card pace scratch
const TS_BUF_HBM_OFFSET: u64 = 1 << 20; // +1 MiB in global_hbm (128 KiB for 512 x 2 x 128 B)
const PACE_SRC_HBM_OFFSET: u64 = 4 << 20; // +4 MiB .. +36 MiB (32 MiB)
const PACE_DST_HBM_OFFSET: u64 = 36 << 20; // +36 MiB .. +68 MiB (32 MiB)
const TS_PAIR_STRIDE: usize = 256; // two disjoint 128 B cache lines per exchange
const TS_POISON_WORD: u32 = 0xa5a5_a5a5;
pub const COMMON_CLOCK_MHZ: f64 = 50.0;
const MAX_DELTA_TICKS: u32 = 50_000_000; // 1.0 s sanity upper bound per exchange
/// Maximum supported on-card inter-exchange pace delay in microseconds (`~30 MiB` copy at `166.3 GB/s`).
pub const MAX_PACE_US: u32 = 180;
/// Single `compute_edma` engine HBM->HBM copy throughput (`831.719 GB/s / 5`, measured
/// on HL-225), used to size on-card `--pace-us` copies.
const SINGLE_EDMA_BYTES_PER_US: u64 = 166_300;
const PACE_SLOT_MAX_BYTES: u32 = 32 << 20;

const PROG_A_COUNT: u32 = 512; // 64 full ring wraps, 64 x 512 B uDMA chunks, lane 0
const PROG_B_COUNT: u32 = 17; // odd count, different program & lane 1
const PROG_A2_COUNT: u32 = 511; // odd count > ring, re-registered into slot 0, lane 2
const BATCH_STEPS: u32 = 64; // 64 steps/dispatch -> 6,672 B <= 8,184 B STATIC_DESC limit
const BATCH_STEPS_PACED: u32 = 56; // 56 steps/dispatch with pace LIN_DMA -> 7,184 B <= 8,184 B

// Layout inside `hbm_shared` (`ARC_REGION5_HBM1`):
const SHARED_TABLE_A_OFF: u64 = 0x0000_0000; // 32 KiB (512 x 64 B)
const SHARED_TABLE_B_OFF: u64 = 0x0000_8000; // 4 KiB  (17 x 64 B)
const SHARED_TABLE_A2_OFF: u64 = 0x0000_9000; // 32 KiB (511 x 64 B)
const SHARED_EDMA_BASE_OFF: u64 = 0x0002_0000; // +128 KiB .. (reusable compute_edma batches)
const SHARED_EDMA_BATCH_STRIDE: u64 = 0x0000_B000; // 44 KiB per batch (>= 5*7184 + 1536 = 37,456 B)

/// Completion target of a submission whose outcome is unknown. Never reached, so the
/// drain reports `NOT_DRAINED` instead of assuming that nothing was started.
const CG_TARGET_UNKNOWN: u64 = u64::MAX;
const DUMMY_QPN: u32 = 55; // Never written to QPC in local-signal-only test
const SOB_ARR0_IDX: u32 = NET_ARR_OFFSET; // relative 33 -> SM2 801
const SOB_ARR1_IDX: u32 = NET_ARR_OFFSET + 1; // relative 34 -> SM2 802
const SOB_DRAIN_IDX: u32 = NET_ABORT_SOB_OFFSET; // relative 49 -> SM2 817
const MON_DRAIN_IDX: u32 = NET_AUX_MON_OFFSET; // relative 24 -> SM2 row 792 (NIC fallback drain)
const MON_WAITER_IDX: u32 = NET_AUX_MON_OFFSET + 1; // relative 25 -> SM2 row 793 (DCORE0_EDMA_0)

// QMAN packet control words (Tier B gaudi2_packets.h).
const PKT_MSG_LONG_MB_CTL: u32 = 0x8300_0000;
const PKT_MSG_LONG_EB_MB_CTL: u32 = 0xa300_0000;
const PKT_TS_MB_CTL: u32 = 0x8310_0000;
const PKT_LIN_DMA_MB_CTL: u32 = 0x8900_0000;
const LBW_HI32: u32 = 0x1000_007f;

/// Compute the 128-byte-aligned HBM->HBM `LIN_DMA` copy size for an on-card
/// inter-exchange pace delay of `pace_us` microseconds (`0` -> `0`).
pub fn pace_copy_bytes(pace_us: u32) -> Result<u32> {
    if pace_us > MAX_PACE_US {
        return Err(format!("pace_us {pace_us} out of range (0..={MAX_PACE_US})").into());
    }
    if pace_us == 0 {
        return Ok(0);
    }
    let raw = u64::from(pace_us) * SINGLE_EDMA_BYTES_PER_US;
    let aligned = raw.div_ceil(128) * 128;
    let bytes = u32::try_from(aligned.min(u64::from(PACE_SLOT_MAX_BYTES)))?;
    Ok(bytes)
}

#[derive(Clone, Debug)]
pub struct ProgCheckConfig {
    pub module_id: u8,
    pub hw_port: u8,
    pub reps: u32,
    pub wait_hold_ms: u64,
    pub timeout_secs: u64,
    pub wait_armed: bool,
    pub pace_us: u32,
    pub dry_run: bool,
    pub prog_sha: Option<String>,
}

impl Default for ProgCheckConfig {
    fn default() -> Self {
        Self {
            module_id: 0,
            hw_port: 19,
            reps: 3,
            wait_hold_ms: 20,
            timeout_secs: 30,
            wait_armed: false,
            pace_us: 0,
            dry_run: false,
            prog_sha: None,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProgCheckPlan {
    pub module_id: u8,
    pub hw_port: u8,
    pub arc_id: u32,
    pub reps: u32,
    pub wait_hold_ms: u64,
    pub timeout_secs: u64,
    pub wait_armed: bool,
    pub pace_us: u32,
    pub pace_bytes: u32,
    pub nic_fence3_lbw64: u64,
    pub edma0_fence3_lbw64: u64,
    pub nic_mon_row: u32,
    pub drain_mon_row: u32,
    pub waiter_mon_row: u32,
    pub expected_sha256: String,
}

impl ProgCheckPlan {
    pub fn build(cfg: &ProgCheckConfig) -> Result<Self> {
        if usize::from(cfg.hw_port) >= n::MAX_PORTS
            || (HLS2_EXTERNAL_MASK & (1u32 << cfg.hw_port)) != 0
        {
            return Err(format!(
                "refusing hw_port {}: must be an internal scale-up port (0..23, not external 8/22/23)",
                cfg.hw_port
            )
            .into());
        }
        if !(1..=20).contains(&cfg.reps) {
            return Err(format!("reps {} out of range (1..=20)", cfg.reps).into());
        }
        if !(5..=120).contains(&cfg.timeout_secs) {
            return Err(
                format!("timeout_secs {} out of range (5..=120)", cfg.timeout_secs).into(),
            );
        }
        if !(1..=500).contains(&cfg.wait_hold_ms) {
            return Err(
                format!("wait_hold_ms {} out of range (1..=500)", cfg.wait_hold_ms).into(),
            );
        }
        let pace_bytes = pace_copy_bytes(cfg.pace_us)?;
        if let Some(sha) = &cfg.prog_sha
            && (sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()))
        {
            return Err(format!("invalid --wtd-sha '{sha}': expected 64 hex chars").into());
        }
        let hw = u32::from(cfg.hw_port);
        let nic_fence3_lbw64 = nic_qman_fence3_addr(cfg.hw_port)
            .map_err(|e| format!("nic_qman_fence3_addr({}): {e:?}", cfg.hw_port))?;
        Ok(Self {
            module_id: cfg.module_id,
            hw_port: cfg.hw_port,
            arc_id: 45 + hw,
            reps: cfg.reps,
            wait_hold_ms: cfg.wait_hold_ms,
            timeout_secs: cfg.timeout_secs,
            wait_armed: cfg.wait_armed,
            pace_us: cfg.pace_us,
            pace_bytes,
            nic_fence3_lbw64,
            edma0_fence3_lbw64: compute_edma_fence3_addrs()[0],
            nic_mon_row: NET_MON_BASE + hw,
            drain_mon_row: NET_MON_BASE + MON_DRAIN_IDX,
            waiter_mon_row: NET_MON_BASE + MON_WAITER_IDX,
            expected_sha256: cfg
                .prog_sha
                .clone()
                .unwrap_or_else(|| NIC_PROG_SHA256.to_owned()),
        })
    }

    pub const fn required_hbm_bytes(&self) -> u32 {
        if self.pace_bytes > 0 {
            PROG_CHECK_HBM_BYTES_PACED
        } else {
            PROG_CHECK_HBM_BYTES
        }
    }

    pub fn total_exchanges(&self) -> u64 {
        u64::from(PROG_B_COUNT)
            + u64::from(self.reps) * u64::from(PROG_A_COUNT + PROG_B_COUNT)
            + u64::from(PROG_A2_COUNT)
    }

    pub fn format_dry_run(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "DRY_RUN nic-prog-check plan (no accelerator opened):");
        let _ = writeln!(
            s,
            "  module={} hw_port={} arc={} (one card, zero wire traffic, zero uverbs, zero CQ4 HBM fetch, zero provoked faults)",
            self.module_id, self.hw_port, self.arc_id
        );
        let _ = writeln!(
            s,
            "  scal_override=compute-net.json image=eng_g2cf_nic_scale_up.bin sha256={}",
            self.expected_sha256
        );
        let _ = writeln!(
            s,
            "  frozen_sm2_pools: g2cf_net_sos=768..=831 (64 SOBs), g2cf_net_monitors=768..=815 (48 monitors)"
        );
        let _ = writeln!(
            s,
            "  monitors: nic_self_arm_row={} -> {:#018x}, fallback_drain_row={}, waiter_edma0_row={} -> {:#018x}",
            self.nic_mon_row,
            self.nic_fence3_lbw64,
            self.drain_mon_row,
            self.waiter_mon_row,
            self.edma0_fence3_lbw64
        );
        let _ = writeln!(
            s,
            "  programs: slot 0 ProgA={} exch (lane 0, 64 ring wraps), slot 1 ProgB={} exch (lane 1, odd), slot 2 ProgZ=0 exch, slot 0 re-reg ProgA2={} exch (lane 2, odd, gen 1->2)",
            PROG_A_COUNT, PROG_B_COUNT, PROG_A2_COUNT
        );
        let _ = writeln!(
            s,
            "  stages: Stage 0 auth+bind | Stage 1 register+wait_proof({}ms) | Stage 2 {}x(ProgA+ProgB)+ProgZ | Stage 3 re-register slot 0 + ProgA2 | Stage 4 drain+audit",
            self.wait_hold_ms, self.reps
        );
        let _ = writeln!(
            s,
            "  options: wait_armed={} pace_us={} (on-card LIN_DMA {} B) hbm_mib={}",
            self.wait_armed,
            self.pace_us,
            self.pace_bytes,
            self.required_hbm_bytes() >> 20
        );
        let _ = writeln!(
            s,
            "  total_exchanges={} clock=50MHz_PSOC(DCORE0_EDMA_0) timeout_s={}",
            self.total_exchanges(),
            self.timeout_secs
        );
        let _ = writeln!(
            s,
            "  post_close    : wait for sysfs status=='Operational' (up to 90 s covering ~41 s hard reset) and verify hard_reset_cnt unchanged"
        );
        let _ = writeln!(
            s,
            "  exit_codes: 0=PASS 1=CLI_ERROR 2=FAIL(drained) 3=HW_ERROR(drained) 4=NOT_DRAINED"
        );
        s
    }
}

/// Summary percentiles in 50 MHz PSOC clock ticks (`1 tick = 20 ns`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TickSummary {
    pub count: usize,
    pub min_ticks: u32,
    pub p50_ticks: u32,
    pub p99_ticks: u32,
    pub max_ticks: u32,
}

impl TickSummary {
    pub fn from_unsorted(mut ticks: Vec<u32>) -> Result<Self> {
        if ticks.is_empty() {
            return Err("empty latency sample set".into());
        }
        ticks.sort_unstable();
        let n = ticks.len();
        let p50_idx = (n - 1) / 2;
        let p99_idx = ((99 * n).div_ceil(100)).saturating_sub(1).min(n - 1);
        Ok(Self {
            count: n,
            min_ticks: ticks[0],
            p50_ticks: ticks[p50_idx],
            p99_ticks: ticks[p99_idx],
            max_ticks: ticks[n - 1],
        })
    }

    pub fn min_us(self) -> f64 {
        f64::from(self.min_ticks) / COMMON_CLOCK_MHZ
    }
    pub fn p50_us(self) -> f64 {
        f64::from(self.p50_ticks) / COMMON_CLOCK_MHZ
    }
    pub fn p99_us(self) -> f64 {
        f64::from(self.p99_ticks) / COMMON_CLOCK_MHZ
    }
    pub fn max_us(self) -> f64 {
        f64::from(self.max_ticks) / COMMON_CLOCK_MHZ
    }
}

/// Exact card-clock latency distribution from 50 MHz PSOC timestamps (`1 tick = 20 ns`),
/// separating exchange `0` (`first_ticks`) from exchanges `1..N` (`rest`) and preserving
/// the up-to-10 slowest exchanges with their exact 0-based index plus inter-exchange gap.
#[derive(Clone, Debug, PartialEq)]
pub struct CardClockStats {
    pub count: usize,
    pub min_ticks: u32,
    pub p50_ticks: u32,
    pub p99_ticks: u32,
    pub max_ticks: u32,
    pub first_ticks: u32,
    pub rest: Option<TickSummary>,
    pub slowest: Vec<(usize, u32)>,
    pub gap_p50_ticks: Option<u32>,
}

impl CardClockStats {
    pub fn min_us(&self) -> f64 {
        f64::from(self.min_ticks) / COMMON_CLOCK_MHZ
    }
    pub fn p50_us(&self) -> f64 {
        f64::from(self.p50_ticks) / COMMON_CLOCK_MHZ
    }
    pub fn p99_us(&self) -> f64 {
        f64::from(self.p99_ticks) / COMMON_CLOCK_MHZ
    }
    pub fn max_us(&self) -> f64 {
        f64::from(self.max_ticks) / COMMON_CLOCK_MHZ
    }
    pub fn first_us(&self) -> f64 {
        f64::from(self.first_ticks) / COMMON_CLOCK_MHZ
    }
    pub fn gap_p50_us(&self) -> Option<f64> {
        self.gap_p50_ticks
            .map(|t| f64::from(t) / COMMON_CLOCK_MHZ)
    }

    pub fn from_samples(deltas: &[u32], gaps: &[u32]) -> Result<Self> {
        if deltas.is_empty() {
            return Err("empty latency sample set".into());
        }
        let all = TickSummary::from_unsorted(deltas.to_vec())?;
        let first_ticks = deltas[0];
        let rest = if deltas.len() >= 2 {
            Some(TickSummary::from_unsorted(deltas[1..].to_vec())?)
        } else {
            None
        };
        let mut indexed: Vec<(usize, u32)> = deltas.iter().copied().enumerate().collect();
        indexed.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        indexed.truncate(10);
        let gap_p50_ticks = if gaps.is_empty() {
            None
        } else {
            Some(TickSummary::from_unsorted(gaps.to_vec())?.p50_ticks)
        };
        Ok(Self {
            count: all.count,
            min_ticks: all.min_ticks,
            p50_ticks: all.p50_ticks,
            p99_ticks: all.p99_ticks,
            max_ticks: all.max_ticks,
            first_ticks,
            rest,
            slowest: indexed,
            gap_p50_ticks,
        })
    }

    pub fn from_deltas(deltas: Vec<u32>) -> Result<Self> {
        Self::from_samples(&deltas, &[])
    }

    pub fn format_line(&self, label: &str) -> String {
        let rest_part = if let Some(r) = self.rest {
            format!(
                " first_us={:.3} rest_p50/p99/max={:.3}/{:.3}/{:.3}",
                self.first_us(),
                r.p50_us(),
                r.p99_us(),
                r.max_us()
            )
        } else {
            format!(" first_us={:.3}", self.first_us())
        };
        let gap_part = if let Some(g) = self.gap_p50_us() {
            format!(" gap_p50_us={g:.3}")
        } else {
            String::new()
        };
        format!(
            "  TIMING {:<16} count={:>4} clock=50MHz_PSOC min_us={:.3} p50_us={:.3} p99_us={:.3} max_us={:.3}{rest_part}{gap_part} (ticks={}/{}/{}/{})",
            label,
            self.count,
            self.min_us(),
            self.p50_us(),
            self.p99_us(),
            self.max_us(),
            self.min_ticks,
            self.p50_ticks,
            self.p99_ticks,
            self.max_ticks
        )
    }

    pub fn format_slowest_line(&self, label: &str) -> String {
        let items: Vec<String> = self
            .slowest
            .iter()
            .map(|&(idx, ticks)| format!("#{idx}={:.3}us", f64::from(ticks) / COMMON_CLOCK_MHZ))
            .collect();
        format!("    SLOWEST_10 {:<16}: {}", label, items.join(" "))
    }

    pub fn format_lines(&self, label: &str) -> String {
        format!(
            "{}\n{}",
            self.format_line(label),
            self.format_slowest_line(label)
        )
    }
}

/// Decode and validate `count` disjoint 256 B `(start, end)` 50 MHz PSOC timestamp pairs,
/// returning `(deltas_ticks, inter_exchange_gaps_ticks)`.
pub fn decode_card_clock_samples_with_gaps(
    raw: &[u8],
    count: usize,
) -> Result<(Vec<u32>, Vec<u32>)> {
    if raw.len() != count * TS_PAIR_STRIDE {
        return Err(format!(
            "timestamp buffer size {} != expected {}",
            raw.len(),
            count * TS_PAIR_STRIDE
        )
        .into());
    }
    let mut deltas = Vec::with_capacity(count);
    let mut gaps = Vec::with_capacity(count.saturating_sub(1));
    let mut prev_end: Option<u32> = None;
    for k in 0..count {
        let base = k * TS_PAIR_STRIDE;
        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes(raw[base + off..base + off + 4].try_into().unwrap())
        };
        let s_lo = read_u32(0);
        let s_hi = read_u32(4);
        let e_lo = read_u32(128);
        let e_hi = read_u32(132);
        if s_hi != TS_POISON_WORD || e_hi != TS_POISON_WORD {
            return Err(format!(
                "exchange {k}: upper timestamp word altered (start_hi={s_hi:#x}, end_hi={e_hi:#x})"
            )
            .into());
        }
        if s_lo == TS_POISON_WORD || e_lo == TS_POISON_WORD {
            return Err(format!(
                "exchange {k}: stale/unwritten 50 MHz timestamp (start_lo={s_lo:#x}, end_lo={e_lo:#x})"
            )
            .into());
        }
        let delta = e_lo.wrapping_sub(s_lo);
        if delta == 0 || delta >= MAX_DELTA_TICKS {
            return Err(format!(
                "exchange {k}: invalid 50 MHz delta {delta} ticks (start={s_lo:#x} end={e_lo:#x})"
            )
            .into());
        }
        if let Some(pe) = prev_end {
            let gap = s_lo.wrapping_sub(pe);
            if gap >= MAX_DELTA_TICKS {
                return Err(format!(
                    "exchange {k}: non-monotonic timestamp gap {gap} ticks (prev_end={pe:#x} start={s_lo:#x})"
                )
                .into());
            }
            gaps.push(gap);
        }
        prev_end = Some(e_lo);
        deltas.push(delta);
    }
    Ok((deltas, gaps))
}

/// Decode and validate `count` disjoint 256 B `(start, end)` 50 MHz PSOC timestamp pairs.
pub fn decode_card_clock_samples(raw: &[u8], count: usize) -> Result<Vec<u32>> {
    Ok(decode_card_clock_samples_with_gaps(raw, count)?.0)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DrainState {
    NotNeeded,
    Drained,
    NotDrained,
}

impl DrainState {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NotNeeded | Self::Drained => "DRAINED",
            Self::NotDrained => "NOT_DRAINED",
        }
    }
}

#[derive(Clone, Debug)]
pub struct ProgCheckOutcome {
    pub wait_proof_passed: bool,
    pub exchanges_completed: u64,
    pub reregister_gen_observed: u32,
    pub timings: Vec<(String, CardClockStats)>,
    pub all_512_stats: Option<CardClockStats>,
    pub drain: DrainState,
    pub behavior_error: Option<String>,
    pub hw_error: Option<String>,
    pub elapsed: Duration,
}

impl ProgCheckOutcome {
    pub fn exit_code(&self) -> u8 {
        if self.drain == DrainState::NotDrained {
            return EXIT_NOT_DRAINED;
        }
        if self.behavior_error.is_some() {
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

/// Build `count` local-signal-only descriptors rotating across `trig[lane][k % 3]`
/// and alternating `arr[k & 1]` (`801`/`802`).
pub fn build_local_signal_descs(count: u32) -> Vec<WtdDesc> {
    (0..count)
        .map(|k| {
            let arr = if (k & 1) == 0 {
                PROG_ARR0_LBW
            } else {
                PROG_ARR1_LBW
            };
            WtdDesc::local_signal(k, arr, SOB_ADD_ONE, true, k % 3, 1)
        })
        .collect()
}

pub fn serialize_descs(descs: &[WtdDesc]) -> Vec<u8> {
    let mut out = Vec::with_capacity(descs.len() * 64);
    for d in descs {
        out.extend_from_slice(&d.to_le_bytes());
    }
    out
}

fn encode_waiter_arm_word(sob_id: u32, target: u32) -> u32 {
    let mask = 0xffu32 ^ (1u32 << (sob_id & 7));
    ((sob_id >> 3) & 0xff) | (mask << 8) | (target << 17)
}

/// Build one 5-engine static `compute_edma` batch covering exchanges
/// `batch_start..batch_end` of a `total`-exchange run on `lane` (`0..=2`), with
/// optional on-card inter-exchange `LIN_DMA` pacing (`pace_copy = Some((src, dst, bytes))`).
///
/// `DCORE0_EDMA_0` executes per step:
///   1. Arm waiter monitor `row = 793` watching `arr[k & 1] >= 1` (`EB|MB` when paced so prior pace finishes)
///   2. 50 MHz PSOC start timestamp (`t_start[k]`, `MB=1`)
///   3. `+1` to `trig[lane][k % 3]` (`MB=1`)
///   4. `FENCE(CP_FENCE3, target=1, dec=1, MB=1)`
///   5. 50 MHz PSOC end timestamp (`t_end[k]`, `MB=1`)
///   6. `-1` to `arr[k & 1]` (`MB=1`)
///   7. If `k > 0`: clear `trig[lane][(k - 1) % 3] = 0` (`MB=1`)
///   8. If `k == total - 1`: clear `trig[lane][k % 3] = 0` (`MB=1`)
///   9. If `pace_copy` is `Some` and `k + 1 < total`: `LIN_DMA(src -> dst, bytes)` (`MB=1`)
pub fn build_edma_driver_batch_paced(
    lane: u32,
    batch_start: u32,
    batch_end: u32,
    total: u32,
    ts_base_va: u64,
    pace_copy: Option<(u64, u64, u32)>,
) -> Result<[Vec<u32>; 5]> {
    let max_steps = if pace_copy.is_some() {
        BATCH_STEPS_PACED
    } else {
        BATCH_STEPS
    };
    if batch_start >= batch_end || batch_end > total || batch_end - batch_start > max_steps {
        return Err("invalid compute_edma driver batch range".into());
    }
    let trig_base = trig_base_for_lane(lane).ok_or("invalid trigger lane")?;
    let waiter_arm_addr = sm2_mon_arm_lbw64(NET_MON_BASE + MON_WAITER_IDX)
        .map_err(|e| format!("waiter monitor address error: {e:?}"))?;
    let arr0_arm_val = encode_waiter_arm_word(NET_SOB_BASE + SOB_ARR0_IDX, 1);
    let arr1_arm_val = encode_waiter_arm_word(NET_SOB_BASE + SOB_ARR1_IDX, 1);
    let arm_ctl = if pace_copy.is_some() {
        PKT_MSG_LONG_EB_MB_CTL
    } else {
        PKT_MSG_LONG_MB_CTL
    };

    let mut eng0 = Vec::with_capacity((batch_end - batch_start) as usize * 32 + 8);
    for k in batch_start..batch_end {
        let ts_start = ts_base_va + u64::from(k) * (TS_PAIR_STRIDE as u64);
        let ts_end = ts_start + 128;
        let trig_cur = trig_base + ((k % 3) << 2);
        let (arr_lbw, arm_val) = if (k & 1) == 0 {
            (PROG_ARR0_LBW, arr0_arm_val)
        } else {
            (PROG_ARR1_LBW, arr1_arm_val)
        };

        // 1. Pre-arm DCORE0_EDMA_0 waiter monitor watching arr[k & 1] >= 1
        //    (EB=1 when paced so prior step's pace LIN_DMA finishes before t_start).
        eng0.extend_from_slice(&[
            arm_val,
            arm_ctl,
            waiter_arm_addr as u32,
            (waiter_arm_addr >> 32) as u32,
        ]);
        // 2. Start 50 MHz PSOC timestamp immediately before raising trigger.
        eng0.extend_from_slice(&[
            0,
            PKT_TS_MB_CTL,
            ts_start as u32,
            (ts_start >> 32) as u32,
        ]);
        // 3. Raise local trigger SOB trig[lane][k % 3] += 1.
        eng0.extend_from_slice(&[SOB_ADD_ONE, PKT_MSG_LONG_MB_CTL, trig_cur, LBW_HI32]);
        // 4. Stall on CP_FENCE3 until NIC QMAN writes arr[k & 1] += 1.
        eng0.extend_from_slice(&qman_fence3());
        // 5. End 50 MHz PSOC timestamp immediately after CP_FENCE3 release.
        eng0.extend_from_slice(&[0, PKT_TS_MB_CTL, ts_end as u32, (ts_end >> 32) as u32]);
        // 6. Decrement arr[k & 1] by 1 (signed 16-bit -1 via shared SOB_SUB_ONE, preserving any spurious count).
        eng0.extend_from_slice(&[SOB_SUB_ONE, PKT_MSG_LONG_MB_CTL, arr_lbw, LBW_HI32]);
        // 7. Clear prior trigger bank per Theorem 2.
        if k > 0 {
            let trig_prev = trig_base + (((k - 1) % 3) << 2);
            eng0.extend_from_slice(&[0, PKT_MSG_LONG_MB_CTL, trig_prev, LBW_HI32]);
        }
        // 8. Clear final trigger bank after final arrival proves NIC QMAN retired slot total-1.
        if k + 1 == total {
            eng0.extend_from_slice(&[0, PKT_MSG_LONG_MB_CTL, trig_cur, LBW_HI32]);
        }
        // 9. Optional on-card pace delay (HBM->HBM LIN_DMA) before next exchange.
        if let Some((psrc, pdst, pbytes)) = pace_copy
            && k + 1 < total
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
    if eng0.len() % 2 != 0 {
        eng0.extend_from_slice(&qman_nop());
    }
    let words = eng0.len();
    let nops_len = words / 2;
    let mut nop_prog = Vec::with_capacity(words);
    for _ in 0..nops_len {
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

/// Unpaced convenience wrapper for [`build_edma_driver_batch_paced`].
pub fn build_edma_driver_batch(
    lane: u32,
    batch_start: u32,
    batch_end: u32,
    total: u32,
    ts_base_va: u64,
) -> Result<[Vec<u32>; 5]> {
    build_edma_driver_batch_paced(lane, batch_start, batch_end, total, ts_base_va, None)
}

/// Hardware/fake abstraction for `nic-prog-check` so every stage, timeout, abort,
/// and drain path is tested offline with zero accelerator access.
pub trait ProgCheckDevice {
    fn hbm_va(&self) -> u64;
    fn hbm_bytes(&self) -> u32;
    fn shared_device_va(&self) -> u64;
    fn shared_core_addr(&self) -> u32;
    fn shared_bytes(&self) -> u64;

    fn read_ctrl(&self) -> n::Ctrl;
    fn read_prog_ctrl(&self) -> ProgCtrl;
    fn read_prog_dir_entry(&self, prog_id: u32) -> ProgDirEntry;
    fn read_prog_markers(&self) -> [u32; 8];
    fn read_prog_ring(&self) -> [[u32; 32]; 8];
    fn write_owner(&mut self, owner: n::Owner);
    fn write_wtd_lease(&mut self, lease: WtdLease);
    fn write_mode(&mut self, mode: u32);
    fn publish_bind(&mut self, cookie: u32);
    fn write_prog_cmd(&mut self, cmd: ProgCmd);
    fn publish_prog_arm(&mut self, seq: u32);

    fn read_sob(&self, idx: u32) -> Result<u32>;
    fn write_sob(&mut self, idx: u32, raw_val: u32) -> Result<()>;
    fn clear_sob(&mut self, idx: u32) -> Result<()>;
    fn clear_all_sobs(&mut self) -> Result<()>;
    fn read_mon_status(&self, mon_idx: u32) -> Result<u32>;
    fn configure_monitor_unarmed(&mut self, cfg: MonitorArmConfig) -> Result<u32>;
    fn arm_monitor(&mut self, cfg: MonitorArmConfig) -> Result<()>;
    fn retire_armed_monitors(&mut self) -> Result<usize>;
    fn audit_pool_monitors_idle(&self) -> Result<Vec<u32>>;

    fn upload(&mut self, dst_va: u64, data: &[u8]) -> Result<()>;
    fn download(&mut self, src_va: u64, bytes: usize) -> Result<Vec<u8>>;
    fn upload_compute_edma_programs(&mut self, shared_offset: u64, programs: &[Vec<u32>; 5])
        -> Result<Job>;
    fn dispatch_compute_edma_chain(&mut self, jobs: &[Job]) -> Result<u64>;
    /// Fails at once when a stop was requested.
    fn wait_compute_cg(&mut self, target: u64, timeout: Duration) -> Result<bool>;
    /// Teardown wait: keeps going after a stop request.
    fn drain_compute_cg(&mut self, target: u64, timeout: Duration) -> Result<bool>;
    fn verify_non_interference(&self) -> Result<()>;
    fn check_stop(&self) -> Result<()>;
    fn sleep(&self, dur: Duration);
}

struct LiveProgCheckDevice {
    card: LocalNicCard,
    hw_port: u8,
}

impl ProgCheckDevice for LiveProgCheckDevice {
    fn hbm_va(&self) -> u64 {
        self.card.hbm_va
    }
    fn hbm_bytes(&self) -> u32 {
        self.card.hbm_bytes
    }
    fn shared_device_va(&self) -> u64 {
        self.card.shared_device_va()
    }
    fn shared_core_addr(&self) -> u32 {
        self.card.shared_core_addr()
    }
    fn shared_bytes(&self) -> u64 {
        self.card.shared_bytes()
    }
    fn read_ctrl(&self) -> n::Ctrl {
        self.card.nic_dccms[&self.hw_port].read_ctrl()
    }
    fn read_prog_ctrl(&self) -> ProgCtrl {
        self.card.nic_dccms[&self.hw_port].read_prog_ctrl()
    }
    fn read_prog_dir_entry(&self, prog_id: u32) -> ProgDirEntry {
        self.card.nic_dccms[&self.hw_port].read_prog_dir_entry(prog_id)
    }
    fn read_prog_markers(&self) -> [u32; 8] {
        self.card.nic_dccms[&self.hw_port].read_prog_markers()
    }
    fn read_prog_ring(&self) -> [[u32; 32]; 8] {
        self.card.nic_dccms[&self.hw_port].read_prog_ring()
    }
    fn write_owner(&mut self, owner: n::Owner) {
        self.card.nic_dccms[&self.hw_port].write_owner(owner);
    }
    fn write_wtd_lease(&mut self, lease: WtdLease) {
        self.card.nic_dccms[&self.hw_port].write_wtd_lease(lease);
    }
    fn write_mode(&mut self, mode: u32) {
        self.card.nic_dccms[&self.hw_port].write_mode(mode);
    }
    fn publish_bind(&mut self, cookie: u32) {
        self.card.nic_dccms[&self.hw_port].publish_bind(cookie);
    }
    fn write_prog_cmd(&mut self, cmd: ProgCmd) {
        self.card.nic_dccms[&self.hw_port].write_prog_cmd(cmd);
    }
    fn publish_prog_arm(&mut self, seq: u32) {
        self.card.nic_dccms[&self.hw_port].publish_prog_arm(seq);
    }
    fn read_sob(&self, idx: u32) -> Result<u32> {
        self.card.read_sob(idx)
    }
    fn write_sob(&mut self, idx: u32, raw_val: u32) -> Result<()> {
        self.card.write_sob(idx, raw_val)
    }
    fn clear_sob(&mut self, idx: u32) -> Result<()> {
        self.card.clear_sob(idx)
    }
    fn clear_all_sobs(&mut self) -> Result<()> {
        self.card.clear_all_sobs()
    }
    fn read_mon_status(&self, mon_idx: u32) -> Result<u32> {
        self.card.read_mon_status(mon_idx)
    }
    fn configure_monitor_unarmed(&mut self, cfg: MonitorArmConfig) -> Result<u32> {
        self.card.configure_monitor_unarmed(cfg)
    }
    fn arm_monitor(&mut self, cfg: MonitorArmConfig) -> Result<()> {
        self.card.arm_monitor(cfg)
    }
    fn retire_armed_monitors(&mut self) -> Result<usize> {
        self.card.retire_armed_monitors()
    }
    fn audit_pool_monitors_idle(&self) -> Result<Vec<u32>> {
        self.card.audit_pool_monitors_idle()
    }
    fn upload(&mut self, dst_va: u64, data: &[u8]) -> Result<()> {
        self.card.upload(dst_va, data)
    }
    fn download(&mut self, src_va: u64, bytes: usize) -> Result<Vec<u8>> {
        self.card.download(src_va, bytes)
    }
    fn upload_compute_edma_programs(
        &mut self,
        shared_offset: u64,
        programs: &[Vec<u32>; 5],
    ) -> Result<Job> {
        self.card
            .upload_compute_edma_programs(shared_offset, programs)
    }
    fn dispatch_compute_edma_chain(&mut self, jobs: &[Job]) -> Result<u64> {
        self.card.dispatch_compute_edma_chain(jobs)
    }
    fn wait_compute_cg(&mut self, target: u64, timeout: Duration) -> Result<bool> {
        self.card.wait_compute_cg(target, timeout)
    }
    fn drain_compute_cg(&mut self, target: u64, timeout: Duration) -> Result<bool> {
        self.card.drain_compute_cg(target, timeout)
    }
    fn verify_non_interference(&self) -> Result<()> {
        if self.card.sysfs.ib_name.is_empty() {
            return Ok(());
        }
        let after = CardPortSnapshot::read(&self.card.sysfs.ib_name)?;
        CardPortSnapshot::verify_non_interference(&self.card.pre_snapshot, &after, 0)?;
        Ok(())
    }
    fn check_stop(&self) -> Result<()> {
        check_not_stopped()
    }
    fn sleep(&self, dur: Duration) {
        std::thread::sleep(dur);
    }
}

fn wait_prog_cmd_complete(
    dev: &(impl ProgCheckDevice + ?Sized),
    seq: u32,
    deadline: Instant,
    label: &str,
) -> Result<ProgCtrl> {
    loop {
        dev.check_stop()?;
        let ctrl = dev.read_ctrl();
        if ctrl.state == n::FAULT || ctrl.fault != 0 {
            let pc = dev.read_prog_ctrl();
            return Err(format!(
                "{label}: NIC ARC faulted state={} fault={} prog_state={} completed={} wait_polls={}",
                ctrl.state, ctrl.fault, pc.state, pc.completed_exchanges, pc.wait_polls
            )
            .into());
        }
        let pc = dev.read_prog_ctrl();
        if pc.complete == seq && pc.state == PROG_STATE_IDLE {
            return Ok(pc);
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "{label}: timeout waiting for prog seq={seq} (issued={} complete={} state={} completed={})",
                pc.issued, pc.complete, pc.state, pc.completed_exchanges
            )
            .into());
        }
        std::hint::spin_loop();
    }
}

fn is_nic_queue_drained(plan: &ProgCheckPlan, dev: &impl ProgCheckDevice) -> bool {
    let ctrl = dev.read_ctrl();
    let pc = dev.read_prog_ctrl();
    if ctrl.fault == 0 && ctrl.state != n::FAULT {
        return pc.state == PROG_STATE_IDLE && pc.issued == pc.complete;
    }
    // Point C: when the NIC ARC itself faulted while parked, require EVERY ring slot
    // whose encoded marker token is newer than `last_marker` to hold that exact token
    // in `NET_PROG_MARKERS[ws]` (never accept any single non-zero marker!), AND both
    // the port monitor and fallback monitor to be idle.
    let ring = dev.read_prog_ring();
    let markers = dev.read_prog_markers();
    let all_slots_done = verify_fault_markers_drained(&ring, &markers, pc.last_marker);
    let nic_mon_idle = dev
        .read_mon_status(u32::from(plan.hw_port))
        .is_ok_and(is_mon_status_idle);
    let drain_mon_idle = dev
        .read_mon_status(MON_DRAIN_IDX)
        .is_ok_and(is_mon_status_idle);
    all_slots_done && nic_mon_idle && drain_mon_idle
}

/// Unconditional drain of any parked `compute_edma` CG AND any parked NIC QMAN ring slots.
///
/// Order & safety guarantees (A3, B3, C):
/// 1. Halt NIC refills via `PROG_ABORT` if ARC is alive and `RUNNING`.
/// 2. Drain parked `compute_edma` CG FIRST (`arr[0..=1] = sob_set(512)`: safe against both
///    underflow from `<= 256` decrements/bank and overflow from `<= 8` parked NIC signals).
/// 3. Once compute is stopped, prefer releasing parked NIC slots via their **real trigger
///    banks** (`trig[lane][0..=2] = sob_set(1)`), consuming each `(arm, CP_FENCE3)` pair
///    cleanly so zero leftover monitor or `CP_FENCE3` count remains (B3).
/// 4. Fall back to disarming the port monitor + host-armed `MON_DRAIN_IDX` (`792`) only if
///    real trigger banks did not finish draining; on ARC fault require exact per-slot token
///    verification via `verify_fault_markers_drained` (Point C).
/// 5. **Never clear SOBs when either queue failed to drain** (prevents parked `-1` underflow
///    causing `SM2_AXI_ERROR_RESPONSE` hard reset, A3).
fn drain_parked_state(
    plan: &ProgCheckPlan,
    dev: &mut impl ProgCheckDevice,
    prog_seq: &mut u32,
    active_cg: Option<u64>,
    active_lane: Option<u32>,
) -> DrainState {
    // 1. Halt NIC refills via PROG_ABORT if ARC is still READY and RUNNING.
    let ctrl = dev.read_ctrl();
    let pc = dev.read_prog_ctrl();
    if ctrl.state == n::READY && ctrl.fault == 0 && pc.state == PROG_STATE_RUNNING {
        let abort_seq = next_seq(*prog_seq);
        *prog_seq = abort_seq;
        dev.write_prog_cmd(ProgCmd::abort(abort_seq));
        dev.publish_prog_arm(abort_seq);
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_millis(200) {
            let st = dev.read_prog_ctrl();
            if st.state == PROG_STATE_ABORTING || st.state == PROG_STATE_IDLE {
                break;
            }
            std::hint::spin_loop();
        }
    }

    // 2. Drain parked `compute_edma` CG FIRST so compute is stopped before raising real
    //    trigger banks. `512` covers <= 256 `-1` decrements per bank with zero underflow
    //    and `512 + 8 <= 520 << 32_767` with zero overflow.
    let mut edma_drained = true;
    if let Some(cg_target) = active_cg {
        let release = sob_set(PROG_MAX_EXCHANGES as u16).expect("512 fits in 15-bit SOB");
        let _ = dev.write_sob(SOB_ARR0_IDX, release);
        let _ = dev.write_sob(SOB_ARR1_IDX, release);
        edma_drained = matches!(
            dev.drain_compute_cg(cg_target, Duration::from_secs(2)),
            Ok(true)
        );
    }

    // 3. Drain parked NIC QMAN ring slots (B3 real trigger banks first, fallback second).
    let mut nic_drained = is_nic_queue_drained(plan, dev);
    if !nic_drained {
        // 3a (B3 preferred): with compute stopped, raise the active lane's real trigger
        //    banks to a small bounded target (`1`) covering every parked slot's target
        //    so each self-armed `(monitor, CP_FENCE3)` pair fires and retires cleanly.
        if edma_drained {
            let mut lanes: Vec<u32> = Vec::new();
            if let Some(l) = active_lane {
                lanes.push(l);
            } else {
                let pc_cur = dev.read_prog_ctrl();
                if pc_cur.active_prog < PROG_SLOTS {
                    let ent = dev.read_prog_dir_entry(pc_cur.active_prog);
                    if let Some(diff) = ent.trig_sob_base.checked_sub(PROG_TRIG_LANE0_LBW)
                        && diff % 12 == 0
                        && diff / 12 < 3
                    {
                        lanes.push(diff / 12);
                    }
                }
            }
            if lanes.is_empty() {
                lanes.extend([0, 1, 2]);
            }
            let one = sob_set(1).expect("1 fits in 15-bit SOB");
            for lane in lanes {
                for bank in 0..3u32 {
                    let _ = dev.write_sob(NET_TRIG_OFFSET + lane * 3 + bank, one);
                }
            }
            let t_trig = Instant::now();
            while t_trig.elapsed() < Duration::from_millis(200) {
                if is_nic_queue_drained(plan, dev) {
                    nic_drained = true;
                    break;
                }
                std::hint::spin_loop();
            }
        }

        // 3b (Fallback): if real trigger banks did not finish draining, disarm the port's
        //    own monitor first (so it cannot fire later and leave a spare CP_FENCE3 count),
        //    then pulse fallback monitor row 792 -> NIC CP_FENCE3 up to 8 times.
        if !nic_drained {
            let _ = dev.retire_armed_monitors();
            let one = sob_set(1).expect("1 fits in 15-bit SOB");
            for _step in 0..8u32 {
                let _ = dev.clear_sob(SOB_DRAIN_IDX);
                let arm_res = dev.arm_monitor(MonitorArmConfig {
                    mon_idx: MON_DRAIN_IDX,
                    sob_idx: SOB_DRAIN_IDX,
                    target: 1,
                    dst_lbw64: plan.nic_fence3_lbw64,
                    payload_data: 1,
                    retire_by_firing: false,
                });
                if arm_res.is_ok() {
                    let _ = dev.write_sob(SOB_DRAIN_IDX, one);
                }
                let t_step = Instant::now();
                while t_step.elapsed() < Duration::from_millis(50) {
                    if is_nic_queue_drained(plan, dev) {
                        nic_drained = true;
                        break;
                    }
                    let m = dev.read_mon_status(MON_DRAIN_IDX).unwrap_or(1);
                    if is_mon_status_idle(m) && t_step.elapsed() >= Duration::from_millis(2) {
                        break;
                    }
                    std::hint::spin_loop();
                }
                if nic_drained {
                    break;
                }
            }
            // Final exact check after all fallback pulses.
            if !nic_drained {
                nic_drained = is_nic_queue_drained(plan, dev);
            }
        }
    }

    let _ = dev.retire_armed_monitors();
    // 4 (A3): NEVER clear SOBs if either queue failed to drain — a parked `-1` on
    // `compute_edma` would underflow `arr[0..1]` and hard-reset the card!
    if nic_drained && edma_drained {
        let _ = dev.clear_all_sobs();
        DrainState::Drained
    } else {
        DrainState::NotDrained
    }
}

/// Execute the full single-card zero-wire `nic-prog-check` plan on any [`ProgCheckDevice`].
pub fn execute_prog_check(
    plan: &ProgCheckPlan,
    dev: &mut impl ProgCheckDevice,
) -> ProgCheckOutcome {
    let start = Instant::now();
    let hard_deadline = start + Duration::from_secs(plan.timeout_secs);
    let mut wait_proof_passed = false;
    let mut exchanges_completed = 0u64;
    let mut reregister_gen_observed = 0u32;
    let mut timings: Vec<(String, CardClockStats)> = Vec::new();
    let mut all_512_deltas: Vec<u32> = Vec::new();
    let mut prog_seq = 0u32;
    let mut active_cg: Option<u64> = None;
    let mut active_lane: Option<u32> = None;
    let mut behavior_error: Option<String> = None;
    let mut hw_error: Option<String> = None;

    type RunProgramResult = std::result::Result<Option<(CardClockStats, Vec<u32>)>, (bool, String)>;
    let stage_result: std::result::Result<(), (bool, String)> = (|| {
        // ---- Stage 0: Authenticate NIC ARC & bind zero-wire lease on frozen SM2 pools ----
        let ctrl0 = dev.read_ctrl();
        let expected_caps = n::caps(n::NIC_UP) | CAP_WTD | CAP_WTD_PROG;
        if ctrl0.magic != n::MAGIC || ctrl0.abi != n::ABI || ctrl0.caps != expected_caps {
            return Err((
                false,
                format!(
                    "NIC ARC header mismatch: magic={:#x} abi={} caps={:#x} (expected {:#x})",
                    ctrl0.magic, ctrl0.abi, ctrl0.caps, expected_caps
                ),
            ));
        }
        if ctrl0.state != n::UNBOUND || ctrl0.fault != 0 || ctrl0.arc != plan.arc_id {
            return Err((
                false,
                format!(
                    "NIC ARC unexpected pre-bind state={} fault={} arc={} (expected UNBOUND, arc={})",
                    ctrl0.state, ctrl0.fault, ctrl0.arc, plan.arc_id
                ),
            ));
        }
        // Verify heartbeat advances.
        let hb0 = ctrl0.heartbeat;
        let hb_start = Instant::now();
        while dev.read_ctrl().heartbeat == hb0 {
            dev.check_stop().map_err(|e| (false, e.to_string()))?;
            if hb_start.elapsed() > Duration::from_millis(500) {
                return Err((false, format!("NIC ARC {} heartbeat stalled at {hb0}", plan.arc_id)));
            }
            std::hint::spin_loop();
        }

        let hbm_va = dev.hbm_va();
        let hbm_bytes = dev.hbm_bytes();
        if !safe_hbm_pool(hbm_va as u32, (hbm_va >> 32) as u32, hbm_bytes) {
            return Err((false, "local global_hbm failed first-128 MiB HBM guard".into()));
        }
        let shared_core = dev.shared_core_addr();
        let shared_dev = dev.shared_device_va();
        if dev.shared_bytes() < (1 << 20)
            || !hbm_shared_ok(shared_core, 0, PROG_A_COUNT)
            || !hbm_shared_ok(shared_core + SHARED_TABLE_A2_OFF as u32, 0, PROG_A2_COUNT)
        {
            return Err((
                false,
                format!(
                    "hbm_shared aperture core={shared_core:#x} bytes={} invalid for 512-exchange tables",
                    dev.shared_bytes()
                ),
            ));
        }

        dev.clear_all_sobs().map_err(|e| (false, e.to_string()))?;

        let cookie = 0x1750_0001u32;
        let hw = u32::from(plan.hw_port);
        let (up_ports, out_ports) =
            super::qprobe::scale_up_port_masks(&ctrl0).map_err(|e| (false, e.to_string()))?;
        let owner = n::Owner {
            cookie,
            role: n::NIC_UP,
            arc: ctrl0.arc,
            rank: ctrl0.rank,
            engines: ctrl0.engines,
            queue_mask: 3,
            up_ports,
            out_ports,
            slot: hw,
            qpn: DUMMY_QPN,
            comm: 0,
            peer: 0,
            pool_lo: hbm_va as u32,
            pool_hi: (hbm_va >> 32) as u32,
            pool_bytes: hbm_bytes,
            sob_lbw: G2CF_NET_SOB_BASE * 4 + g2cf_proto::network::sm2::SM2_BASE_LBW + NET_TRIG_OFFSET * 4,
            sob_count: 40, // SM2 792..=831, disjoint from 768..=791 (local_ack_sob)
            ..n::Owner::default()
        };
        let lease = WtdLease {
            magic: WTD_MAGIC,
            abi: n::ABI,
            cookie,
            local_ack_sob: local_ack_sob_for_port(hw),
            remote_pool_lo: hbm_va as u32,
            remote_pool_hi: (hbm_va >> 32) as u32,
            remote_pool_bytes: hbm_bytes,
            remote_sob_lbw: PROG_ARR0_LBW,
            remote_sob_count: 2,
            peer_module: 0,
            peer_port: hw,
            wq_size: 64,
            timeout_polls: WTD_MAX_TIMEOUT,
            local_sram_lo: 0,
            local_sram_bytes: 0,
            remote_sram_lo: 0,
            remote_sram_bytes: 0,
            reserved: [0; 15],
        };
        owner
            .validate()
            .map_err(|e| (false, format!("zero-wire Owner validation failed: {e:?}")))?;
        lease
            .validate(&owner)
            .map_err(|e| (false, format!("zero-wire WtdLease validation failed: {e:?}")))?;

        dev.write_owner(owner);
        dev.write_wtd_lease(lease);
        dev.write_mode(n::MAILBOX);
        dev.publish_bind(cookie);

        let bind_deadline = hard_deadline.min(Instant::now() + Duration::from_secs(2));
        loop {
            dev.check_stop().map_err(|e| (false, e.to_string()))?;
            let c = dev.read_ctrl();
            if c.state == n::FAULT || c.fault != 0 {
                return Err((false, format!("bind probe faulted state={} fault={}", c.state, c.fault)));
            }
            if c.state == n::READY {
                break;
            }
            if Instant::now() >= bind_deadline {
                return Err((false, "bind probe timed out waiting for READY".into()));
            }
            std::hint::spin_loop();
        }
        let ack_val = dev.read_sob(hw).map_err(|e| (false, e.to_string()))? & 0x7fff;
        if ack_val != 1 {
            return Err((
                true,
                format!("bind WTD_PROBE local_ack_sob[{hw}]={ack_val}, expected 1"),
            ));
        }
        dev.clear_sob(hw).map_err(|e| (false, e.to_string()))?;

        // Configure both on-card self-armed monitors UNARMED through sm2.rs:
        //  - row 768 + hw_port -> NIC CP_FENCE3 (armed by NIC QMAN ring slots)
        //  - row 793 -> DCORE0_EDMA_0 CP_FENCE3 (armed by DCORE0_EDMA_0 waiter steps)
        dev.configure_monitor_unarmed(MonitorArmConfig {
            mon_idx: hw,
            sob_idx: NET_TRIG_OFFSET,
            target: 1,
            dst_lbw64: plan.nic_fence3_lbw64,
            payload_data: 1,
            retire_by_firing: false,
        })
        .map_err(|e| (false, format!("configure NIC self-arm monitor failed: {e}")))?;
        dev.configure_monitor_unarmed(MonitorArmConfig {
            mon_idx: MON_WAITER_IDX,
            sob_idx: SOB_ARR0_IDX,
            target: 1,
            dst_lbw64: plan.edma0_fence3_lbw64,
            payload_data: 1,
            retire_by_firing: false,
        })
        .map_err(|e| (false, format!("configure EDMA0 waiter monitor failed: {e}")))?;

        println!(
            "  STAGE 0 PASS: mod={} hw_port={} arc={} caps={:#x} bind_probe=OK monitors_configured=({},{})",
            plan.module_id, plan.hw_port, plan.arc_id, expected_caps, plan.nic_mon_row, plan.waiter_mon_row
        );

        // Helper closure: upload & register a local-signal program in `slot_id`.
        let register_prog = |dev: &mut dyn ProgCheckDevice,
                             prog_seq: &mut u32,
                             slot_id: u32,
                             table_off: u64,
                             count: u32,
                             lane: u32,
                             label: &str|
         -> std::result::Result<u32, (bool, String)> {
            let descs = build_local_signal_descs(count);
            let crc = crc32c_descs(&descs);
            let hbm_lo = if count == 0 {
                0
            } else {
                let raw = serialize_descs(&descs);
                dev.upload(shared_dev + table_off, &raw)
                    .map_err(|e| (false, format!("{label} table upload failed: {e}")))?;
                shared_core + table_off as u32
            };
            let trig_base = trig_base_for_lane(lane).unwrap();
            let seq = next_seq(*prog_seq);
            *prog_seq = seq;
            let cmd = ProgCmd::register(
                seq,
                slot_id,
                hbm_lo,
                count,
                crc,
                plan.nic_mon_row,
                trig_base,
                0,
            );
            dev.write_prog_cmd(cmd);
            dev.publish_prog_arm(seq);
            let pc = wait_prog_cmd_complete(dev, seq, hard_deadline, label)
                .map_err(|e| (false, e.to_string()))?;
            let dir = dev.read_prog_dir_entry(slot_id);
            if dir.valid != 1 || dir.count != count || dir.prog_gen != pc.last_reg_gen || dir.crc32 != crc {
                return Err((
                    true,
                    format!(
                        "{label}: dir[{slot_id}] mismatch valid={} count={} gen={} crc={:#x}",
                        dir.valid, dir.count, dir.prog_gen, dir.crc32
                    ),
                ));
            }
            Ok(pc.last_reg_gen)
        };

        // Helper: run a registered program autonomously on-card with 50 MHz PSOC timestamps.
        let run_program = |dev: &mut dyn ProgCheckDevice,
                           prog_seq: &mut u32,
                           active_cg: &mut Option<u64>,
                           active_lane: &mut Option<u32>,
                           exchanges_completed: &mut u64,
                           slot_id: u32,
                           prog_gen: u32,
                           count: u32,
                           lane: u32,
                           hold_wait_proof: bool,
                           label: &str|
         -> RunProgramResult {
            *active_lane = (count > 0).then_some(lane);
            let ts_va = hbm_va + TS_BUF_HBM_OFFSET;
            let pace_copy = if plan.pace_bytes > 0 {
                Some((
                    hbm_va + PACE_SRC_HBM_OFFSET,
                    hbm_va + PACE_DST_HBM_OFFSET,
                    plan.pace_bytes,
                ))
            } else {
                None
            };
            let batch_steps = if pace_copy.is_some() {
                BATCH_STEPS_PACED
            } else {
                BATCH_STEPS
            };
            let mut jobs = Vec::new();
            if count > 0 {
                // Pre-poison timestamp buffer so any unwritten sample is caught.
                let ts_bytes = count as usize * TS_PAIR_STRIDE;
                let mut poison = vec![0u8; ts_bytes];
                for chunk in poison.chunks_exact_mut(4) {
                    chunk.copy_from_slice(&TS_POISON_WORD.to_le_bytes());
                }
                dev.upload(ts_va, &poison)
                    .map_err(|e| (false, format!("{label}: timestamp poison upload failed: {e}")))?;

                // Build and upload chained static compute_edma batches.
                let mut offset = SHARED_EDMA_BASE_OFF;
                let mut bstart = 0u32;
                while bstart < count {
                    let bend = (bstart + batch_steps).min(count);
                    let progs =
                        build_edma_driver_batch_paced(lane, bstart, bend, count, ts_va, pace_copy)
                            .map_err(|e| (false, e.to_string()))?;
                    let job = dev
                        .upload_compute_edma_programs(offset, &progs)
                        .map_err(|e| (false, format!("{label}: upload compute_edma failed: {e}")))?;
                    jobs.push(job);
                    offset += SHARED_EDMA_BATCH_STRIDE;
                    bstart = bend;
                }
            }

            let pulses_before = dev.read_prog_ctrl().pulses();
            let runs_before = dev.read_prog_ctrl().prog_runs;

            // Single short DCCM LAUNCH command!
            let seq = next_seq(*prog_seq);
            *prog_seq = seq;
            dev.write_prog_cmd(ProgCmd::launch(seq, slot_id, prog_gen));
            dev.publish_prog_arm(seq);

            if count == 0 {
                let pc = wait_prog_cmd_complete(dev, seq, hard_deadline, label)
                    .map_err(|e| (false, e.to_string()))?;
                if pc.completed_exchanges != 0
                    || pc.pulses() != pulses_before
                    || pc.prog_runs != runs_before.wrapping_add(1)
                    || pc.active_gen != prog_gen
                {
                    return Err((
                        true,
                        format!(
                            "{label}: zero-exchange counters mismatch completed={} pulses={} runs={}",
                            pc.completed_exchanges,
                            pc.pulses(),
                            pc.prog_runs
                        ),
                    ));
                }
                return Ok(None);
            }

            if hold_wait_proof || plan.wait_armed {
                // Wait until NIC ARC reaches RUNNING and NIC QMAN arms its monitor on trig[lane][0].
                let arm_deadline = hard_deadline.min(Instant::now() + Duration::from_millis(500));
                let watched_sob_id = G2CF_NET_SOB_BASE + NET_TRIG_OFFSET + lane * 3;
                loop {
                    dev.check_stop().map_err(|e| (false, e.to_string()))?;
                    let c = dev.read_ctrl();
                    if c.fault != 0 {
                        return Err((false, format!("{label}: ARC fault {} during pre-arm wait", c.fault)));
                    }
                    let st = dev.read_mon_status(hw).map_err(|e| (false, e.to_string()))?;
                    if is_mon_status_armed_for_id(st, watched_sob_id) {
                        break;
                    }
                    if Instant::now() >= arm_deadline {
                        return Err((
                            true,
                            format!(
                                "{label}: pre-arm wait failed — NIC monitor {} never armed for SOB {} (status={st:#x})",
                                plan.nic_mon_row, watched_sob_id
                            ),
                        ));
                    }
                    std::hint::spin_loop();
                }
                if hold_wait_proof {
                    dev.sleep(Duration::from_millis(plan.wait_hold_ms));
                    let arr0 = dev.read_sob(SOB_ARR0_IDX).map_err(|e| (false, e.to_string()))? & 0x7fff;
                    let arr1 = dev.read_sob(SOB_ARR1_IDX).map_err(|e| (false, e.to_string()))? & 0x7fff;
                    let pc_hold = dev.read_prog_ctrl();
                    if arr0 != 0 || arr1 != 0 || pc_hold.completed_exchanges != 0 || pc_hold.state != PROG_STATE_RUNNING {
                        return Err((
                            true,
                            format!(
                                "{label}: wait proof FAILED (released early while trig=0): arr=({arr0},{arr1}) completed={} state={}",
                                pc_hold.completed_exchanges, pc_hold.state
                            ),
                        ));
                    }
                }
            }

            // Launch ONE compute1 CCB driving all `count` exchanges on-card with ZERO host steps!
            // A failed submission may still have reached the queue, so the drain must treat
            // it as running: an unreachable target keeps every SOB uncleared.
            let cg_target = dev.dispatch_compute_edma_chain(&jobs).map_err(|e| {
                *active_cg = Some(CG_TARGET_UNKNOWN);
                (false, format!("{label}: dispatch_compute_edma_chain failed: {e}"))
            })?;
            *active_cg = Some(cg_target);

            let rem = hard_deadline.saturating_duration_since(Instant::now());
            let cg_ok = dev
                .wait_compute_cg(cg_target, rem)
                .map_err(|e| (false, format!("{label}: compute CG wait failed: {e}")))?;
            if !cg_ok {
                return Err((false, format!("{label}: compute CG timed out")));
            }
            *active_cg = None;

            let pc = wait_prog_cmd_complete(dev, seq, hard_deadline, label)
                .map_err(|e| (false, e.to_string()))?;
            if pc.completed_exchanges != count
                || pc.pulses() != pulses_before + u64::from(count)
                || pc.active_prog != slot_id
                || pc.active_gen != prog_gen
                || pc.prog_runs != runs_before.wrapping_add(1)
            {
                return Err((
                    true,
                    format!(
                        "{label}: counter mismatch completed={} (exp {count}) pulses={} (exp {}) active=({},{}) runs={}",
                        pc.completed_exchanges,
                        pc.pulses(),
                        pulses_before + u64::from(count),
                        pc.active_prog,
                        pc.active_gen,
                        pc.prog_runs
                    ),
                ));
            }
            let arr0 = dev.read_sob(SOB_ARR0_IDX).map_err(|e| (false, e.to_string()))? & 0x7fff;
            let arr1 = dev.read_sob(SOB_ARR1_IDX).map_err(|e| (false, e.to_string()))? & 0x7fff;
            let t0 = dev
                .read_sob(NET_TRIG_OFFSET + lane * 3)
                .map_err(|e| (false, e.to_string()))?
                & 0x7fff;
            let t1 = dev
                .read_sob(NET_TRIG_OFFSET + lane * 3 + 1)
                .map_err(|e| (false, e.to_string()))?
                & 0x7fff;
            let t2 = dev
                .read_sob(NET_TRIG_OFFSET + lane * 3 + 2)
                .map_err(|e| (false, e.to_string()))?
                & 0x7fff;
            if (arr0, arr1, t0, t1, t2) != (0, 0, 0, 0, 0) {
                return Err((
                    true,
                    format!(
                        "{label}: residual SM2 SOB after drain arr=({arr0},{arr1}) trig=({t0},{t1},{t2})"
                    ),
                ));
            }
            let markers = dev.read_prog_markers();
            if markers != [0u32; 8] {
                return Err((true, format!("{label}: ring markers not scrubbed: {markers:?}")));
            }

            let raw_ts = dev
                .download(ts_va, count as usize * TS_PAIR_STRIDE)
                .map_err(|e| (false, format!("{label}: timestamp download failed: {e}")))?;
            let (deltas, gaps) = decode_card_clock_samples_with_gaps(&raw_ts, count as usize)
                .map_err(|e| (true, format!("{label}: {e}")))?;
            let stats = CardClockStats::from_samples(&deltas, &gaps)
                .map_err(|e| (true, format!("{label}: {e}")))?;
            *exchanges_completed += u64::from(count);
            Ok(Some((stats, deltas)))
        };

        // ---- Stage 1: Register Prog A (512) + Prog B (17) + Wait Proof ----
        let gen_a = register_prog(dev, &mut prog_seq, 0, SHARED_TABLE_A_OFF, PROG_A_COUNT, 0, "REG_ProgA")?;
        let gen_b = register_prog(dev, &mut prog_seq, 1, SHARED_TABLE_B_OFF, PROG_B_COUNT, 1, "REG_ProgB")?;
        if gen_a != 1 || gen_b != 1 {
            return Err((
                true,
                format!("unexpected initial generations gen_a={gen_a} gen_b={gen_b} (expected 1, 1)"),
            ));
        }
        let (st_wait, _) = run_program(
            dev,
            &mut prog_seq,
            &mut active_cg,
            &mut active_lane,
            &mut exchanges_completed,
            1,
            gen_b,
            PROG_B_COUNT,
            1,
            true,
            "Stage1_WaitProof",
        )?
        .unwrap();
        wait_proof_passed = true;
        println!("{}", st_wait.format_lines("wait_proof_17"));
        timings.push(("wait_proof_17".to_owned(), st_wait));

        // ---- Stage 2: Repeated Alternating Runs (Prog A 512 + Prog B 17) + Zero-Exchange Prog Z ----
        for rep in 1..=plan.reps {
            let label_a = format!("rep{rep}_progA_512");
            let (st_a, deltas_a) = run_program(
                dev,
                &mut prog_seq,
                &mut active_cg,
                &mut active_lane,
                &mut exchanges_completed,
                0,
                gen_a,
                PROG_A_COUNT,
                0,
                false,
                &label_a,
            )?
            .unwrap();
            println!("{}", st_a.format_lines(&label_a));
            all_512_deltas.extend(deltas_a);
            timings.push((label_a, st_a));

            let label_b = format!("rep{rep}_progB_17");
            let (st_b, _) = run_program(
                dev,
                &mut prog_seq,
                &mut active_cg,
                &mut active_lane,
                &mut exchanges_completed,
                1,
                gen_b,
                PROG_B_COUNT,
                1,
                false,
                &label_b,
            )?
            .unwrap();
            println!("{}", st_b.format_lines(&label_b));
            timings.push((label_b, st_b));
        }

        // Zero-exchange program in slot 2.
        let gen_z = register_prog(dev, &mut prog_seq, 2, 0, 0, 0, "REG_ProgZ_0")?;
        let _ = run_program(
            dev,
            &mut prog_seq,
            &mut active_cg,
            &mut active_lane,
            &mut exchanges_completed,
            2,
            gen_z,
            0,
            0,
            false,
            "zero_exch_0",
        )?;
        println!("  STAGE 2 PASS: {}x(ProgA=512 + ProgB=17) + ProgZ=0 completed", plan.reps);

        // ---- Stage 3: Drained-Idle Re-Registration of Slot 0 -> Prog A2 (511, odd, lane 2) ----
        let gen_a2 = register_prog(
            dev,
            &mut prog_seq,
            0,
            SHARED_TABLE_A2_OFF,
            PROG_A2_COUNT,
            2,
            "REREG_Slot0_ProgA2",
        )?;
        reregister_gen_observed = gen_a2;
        if gen_a2 != 2 {
            return Err((
                true,
                format!("slot 0 re-registration produced gen={gen_a2}, expected 2"),
            ));
        }
        let (st_a2, deltas_a2) = run_program(
            dev,
            &mut prog_seq,
            &mut active_cg,
            &mut active_lane,
            &mut exchanges_completed,
            0,
            gen_a2,
            PROG_A2_COUNT,
            2,
            false,
            "rereg_progA2_511",
        )?
        .unwrap();
        println!("{}", st_a2.format_lines("rereg_progA2_511"));
        all_512_deltas.extend(deltas_a2);
        timings.push(("rereg_progA2_511".to_owned(), st_a2));
        println!(
            "  STAGE 3 PASS: slot 0 re-registered while idle (gen 1 -> {}) and ran {} exchanges",
            gen_a2, PROG_A2_COUNT
        );

        // ---- Stage 4: Monitor & Non-Interference Audits ----
        dev.retire_armed_monitors()
            .map_err(|e| (false, format!("retire monitors failed: {e}")))?;
        dev.audit_pool_monitors_idle()
            .map_err(|e| (true, format!("post-run monitor audit failed: {e}")))?;
        dev.verify_non_interference()
            .map_err(|e| (false, format!("24-port sysfs non-interference failed: {e}")))?;
        Ok(())
    })();

    let drain = match stage_result {
        Ok(()) => {
            let _ = dev.clear_all_sobs();
            DrainState::NotNeeded
        }
        Err((is_behavior, msg)) => {
            if is_behavior {
                behavior_error = Some(msg);
            } else {
                hw_error = Some(msg);
            }
            drain_parked_state(plan, dev, &mut prog_seq, active_cg, active_lane)
        }
    };

    let all_512_stats = if !all_512_deltas.is_empty() {
        CardClockStats::from_deltas(all_512_deltas).ok()
    } else {
        None
    };

    ProgCheckOutcome {
        wait_proof_passed,
        exchanges_completed,
        reregister_gen_observed,
        timings,
        all_512_stats,
        drain,
        behavior_error,
        hw_error,
        elapsed: start.elapsed(),
    }
}

/// Top-level entry point for `g2cf-net nic-prog-check`.
pub fn run_nic_prog_check(cfg: ProgCheckConfig) -> Result<ProgCheckOutcome> {
    let plan = ProgCheckPlan::build(&cfg)?;
    if cfg.dry_run {
        print!("{}", plan.format_dry_run());
        return Ok(ProgCheckOutcome {
            wait_proof_passed: true,
            exchanges_completed: 0,
            reregister_gen_observed: 0,
            timings: Vec::new(),
            all_512_stats: None,
            drain: DrainState::NotNeeded,
            behavior_error: None,
            hw_error: None,
            elapsed: Duration::ZERO,
        });
    }

    verify_prog_environment(cfg.prog_sha.as_deref())?;
    let api = load_verified_api()?;
    let mut cards = discover_cards_sysfs()?;
    let sysfs = cards
        .remove(&plan.module_id)
        .ok_or_else(|| format!("module {} not found in /sys/class/accel", plan.module_id))?;
    let pre_health = vec![CardHealthSnapshot::read(sysfs.accel_index, sysfs.module_id)?];
    verify_pre_open_operational(&pre_health)?;

    let card = LocalNicCard::open_for_local_prog(
        api,
        sysfs,
        1u32 << plan.hw_port,
        plan.required_hbm_bytes(),
    )?;
    let mut dev = LiveProgCheckDevice {
        card,
        hw_port: plan.hw_port,
    };
    let mut out = execute_prog_check(&plan, &mut dev);
    // Close card before checking sysfs `status` & `hard_reset_cnt` across ~41 s reset window.
    drop(dev);

    match verify_post_close_health(&pre_health) {
        Ok(checks) => {
            for c in &checks {
                println!("{}", c.format_line());
            }
        }
        Err((checks, err)) => {
            for c in &checks {
                println!("{}", c.format_line());
            }
            out.hw_error
                .get_or_insert_with(|| format!("post-close card health check FAILED: {err}"));
        }
    }
    println!("{}", format_runner_reset_check(&pre_health));

    print_outcome(&plan, &out);
    Ok(out)
}

pub fn print_outcome(plan: &ProgCheckPlan, out: &ProgCheckOutcome) {
    if let Some(st) = &out.all_512_stats {
        println!("{}", st.format_lines("ALL_511_512"));
    }
    println!(
        "DRAIN status={} module={} hw_port={}",
        out.drain.as_str(),
        plan.module_id,
        plan.hw_port
    );
    if let Some(err) = &out.behavior_error {
        eprintln!("FAIL_DETAIL: {err}");
    }
    if let Some(err) = &out.hw_error {
        eprintln!("HW_DETAIL: {err}");
    }
    println!(
        "VERDICT status={} exit={} wait_proof={} exchanges={} rereg_gen={} elapsed_s={:.2}",
        out.verdict_str(),
        out.exit_code(),
        out.wait_proof_passed,
        out.exchanges_completed,
        out.reregister_gen_observed,
        out.elapsed.as_secs_f64()
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_proto::network::{
        Fault,
        prog::{
            PROG_MARKERS, PROG_OP_ABORT, PROG_OP_LAUNCH, PROG_OP_REGISTER, PROG_OP_UNREGISTER,
            next_marker, validate_desc_table,
        },
        sm2::{SM2_BASE_64, sob_apply_write},
        topology::HLS2_INTERNAL_MASK,
        wtd::{WTD_FLAG_ACKREQ, WTD_FLAG_LOCAL_SOB, WTD_FLAG_REMOTE_SOB, WTD_FLAG_WAIT_FENCE},
    };
    use std::collections::{BTreeMap, VecDeque};

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    enum FaultMode {
        None,
        EarlyReleaseDuringWaitProof,
        /// Stall mid-512 after `after_exchanges`: drops arrival delivery on exchange `after_exchanges`
        /// so `compute_edma` parks on `arr` AND up to 8 NIC ring slots park on `trig`.
        /// If `drainable == false`, NIC QMAN wedges permanently (never consumes fence releases).
        StallMid512 { after_exchanges: u32, drainable: bool },
        /// ARC faults (`NET_TIMEOUT = 13`) while 8 NIC ring slots are parked on `ProgA`.
        /// `max_slots_retire_on_drain`: how many of the 8 parked slots complete during drain
        /// (`1` tests Point C partial retirement -> MUST be `NOT_DRAINED`, `8` -> `DRAINED`).
        ArcFaultWhileParked { max_slots_retire_on_drain: u32 },
        /// The submission reaches the queue, but the call still reports an error.
        SubmitErrorAfterQueued,
        /// Suppress 50 MHz timestamp write for `target_exchange` (leaves poison word).
        StaleTimestamp { target_exchange: usize },
    }

    fn fault_code(f: Fault) -> u32 {
        f as u32
    }

    /// Faithful offline simulator for `nic-prog-check`:
    /// - Executes ALL encoded `compute_edma` AND NIC QMAN (`NET_PROG_RING`) packet words
    ///   (`NOP`, `CP_FENCE3`, `MSG_LONG` SOB/monitor/marker, `WR_TIMESTAMP`), never a shortcut.
    /// - Routes EVERY SOB write through `g2cf_proto::network::sm2::sob_apply_write` so any
    ///   overflow (e.g. `0x8000_7fff`) or underflow immediately latches a fatal card reset.
    /// - Runs the exact cross-checked `g2cf-proto` validators (`Owner::validate`,
    ///   `WtdLease::validate`, `ProgCmd::validate`, `validate_desc_table`, `crc32c_descs`,
    ///   `WtdDesc::slot_program`, and `CP_FENCE3_CNT_4 == 0` at `LAUNCH` & end of `ABORT`).
    struct FakeProgDevice {
        hw_port: u8,
        mode: FaultMode,
        nic_fence3_lbw64: u64,
        edma0_fence3_lbw64: u64,
        ctrl: n::Ctrl,
        hb: std::cell::Cell<u32>,
        owner: n::Owner,
        lease: WtdLease,
        prog_ctrl: ProgCtrl,
        prog_cmd: ProgCmd,
        prog_dir: [ProgDirEntry; 24],
        ring_slots: [[u32; 32]; 8],
        ring_slot_words: [usize; 8],
        ring_expected_tok: [u32; 8],
        markers: [u32; 8],
        sobs: [u16; 64],
        sob_reset_fault: Option<String>,
        /// A stop request arrives while the test waits for the compute CG.
        stop_on_wait: bool,
        mon_status: [u32; 48],
        mon_cfg: [Option<(u64, u32)>; 48],
        mon_armed: [Option<(u32, u32)>; 48],
        mon_qman_armed: [bool; 48],
        hbm_mem: BTreeMap<u64, Vec<u8>>,
        shared_mem: BTreeMap<u64, Vec<u8>>,
        edma_prog_store: BTreeMap<u32, Vec<u32>>,
        edma_jobs: VecDeque<Vec<u32>>,
        edma_pc: usize,
        edma_fence3_cnt: u32,
        cg_seq: u64,
        cg_done: u64,
        // NIC QMAN + ARC refill state
        active_descs: Vec<WtdDesc>,
        active_mon_row: u32,
        active_trig_base: u32,
        prog_total: u32,
        prog_issued: u32,
        prog_retired: u32,
        prog_launch_seq: u32,
        marker_tok_cursor: u32,
        nic_ring_ci: usize,
        nic_ring_pi: usize,
        nic_in_flight: usize,
        nic_slot_pc: usize,
        nic_fence3_cnt: u32,
        tick_cursor: u32,
        ts_exchange_idx: usize,
        // Fault / observability counters
        stall_triggered: bool,
        fault_slots_retired_during_drain: u32,
        fallback_mon_arms: u32,
        clear_all_sobs_calls: u32,
    }

    impl FakeProgDevice {
        fn new(hw_port: u8, mode: FaultMode) -> Self {
            Self {
                hw_port,
                mode,
                nic_fence3_lbw64: nic_qman_fence3_addr(hw_port).unwrap(),
                edma0_fence3_lbw64: compute_edma_fence3_addrs()[0],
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
                hb: std::cell::Cell::new(1),
                owner: n::Owner::default(),
                lease: WtdLease::default(),
                prog_ctrl: ProgCtrl {
                    active_prog: u32::MAX,
                    active_qpn: DUMMY_QPN,
                    ..ProgCtrl::default()
                },
                prog_cmd: ProgCmd::default(),
                prog_dir: [ProgDirEntry::default(); 24],
                ring_slots: [[0; 32]; 8],
                ring_slot_words: [0; 8],
                ring_expected_tok: [0; 8],
                markers: [0; 8],
                sobs: [0; 64],
                sob_reset_fault: None,
                stop_on_wait: false,
                mon_status: [0; 48],
                mon_cfg: [None; 48],
                mon_armed: [None; 48],
                mon_qman_armed: [false; 48],
                hbm_mem: BTreeMap::new(),
                shared_mem: BTreeMap::new(),
                edma_prog_store: BTreeMap::new(),
                edma_jobs: VecDeque::new(),
                edma_pc: 0,
                edma_fence3_cnt: 0,
                cg_seq: 0,
                cg_done: 0,
                active_descs: Vec::new(),
                active_mon_row: 0,
                active_trig_base: 0,
                prog_total: 0,
                prog_issued: 0,
                prog_retired: 0,
                prog_launch_seq: 0,
                marker_tok_cursor: 0,
                nic_ring_ci: 0,
                nic_ring_pi: 0,
                nic_in_flight: 0,
                nic_slot_pc: 0,
                nic_fence3_cnt: 0,
                tick_cursor: 0x1000_0000,
                ts_exchange_idx: 0,
                stall_triggered: false,
                fault_slots_retired_during_drain: 0,
                fallback_mon_arms: 0,
                clear_all_sobs_calls: 0,
            }
        }

        fn set_fault(&mut self, code: u32) {
            self.ctrl.state = n::FAULT;
            self.ctrl.fault = code;
        }

        fn apply_sob(&mut self, idx: usize, raw: u32) -> Result<()> {
            if let Some(err) = &self.sob_reset_fault {
                return Err(err.clone().into());
            }
            match sob_apply_write(self.sobs[idx], raw) {
                Ok(next) => {
                    self.sobs[idx] = next;
                    Ok(())
                }
                Err(e) => {
                    let msg = format!(
                        "SM2_AXI_ERROR_RESPONSE (card reset) on fake prog SOB[{idx}] (SM2 {}): {e}",
                        NET_SOB_BASE + idx as u32
                    );
                    self.sob_reset_fault = Some(msg.clone());
                    Err(msg.into())
                }
            }
        }

        fn parse_shared_descs(&self, hbm_lo: u32, count: u32) -> std::result::Result<Vec<WtdDesc>, u32> {
            if count == 0 {
                return Ok(Vec::new());
            }
            let off = hbm_lo.checked_sub(self.shared_core_addr()).ok_or(8u32)?;
            let dev_va = self.shared_device_va() + u64::from(off);
            let raw = self.shared_mem.get(&dev_va).ok_or(8u32)?;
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

        fn check_monitors(&mut self) -> bool {
            let mut fired_any = false;
            for m in 0..48usize {
                if let Some((sob_idx, target)) = self.mon_armed[m] {
                    if u32::from(self.sobs[sob_idx as usize]) >= target {
                        self.mon_armed[m] = None;
                        self.mon_status[m] = if self.mon_qman_armed[m] { 0x200 } else { 0 };
                        if let Some((dst, pay)) = self.mon_cfg[m] {
                            if dst == self.nic_fence3_lbw64 {
                                self.nic_fence3_cnt = self.nic_fence3_cnt.saturating_add(pay);
                            } else if dst == self.edma0_fence3_lbw64 {
                                self.edma_fence3_cnt = self.edma_fence3_cnt.saturating_add(pay);
                            }
                        }
                        fired_any = true;
                    }
                }
            }
            fired_any
        }

        fn refill_nic_ring(&mut self) -> Result<()> {
            if self.ctrl.state != n::READY
                || self.ctrl.fault != 0
                || self.prog_ctrl.state != PROG_STATE_RUNNING
            {
                return Ok(());
            }
            while self.nic_in_flight < 8 && self.prog_issued < self.prog_total {
                let d = self.active_descs[self.prog_issued as usize];
                let ws = self.nic_ring_pi;
                let tok = next_marker(self.marker_tok_cursor);
                self.marker_tok_cursor = tok;
                let (slot_words, nwords) = d
                    .slot_program(
                        &self.owner,
                        &self.lease,
                        self.active_mon_row,
                        self.active_trig_base,
                        self.prog_ctrl.active_qpn,
                        self.prog_ctrl.wqe_index,
                        ws as u32,
                        tok,
                    )
                    .map_err(|f| format!("slot_program fault {f:?}"))?;
                self.ring_slots[ws] = slot_words;
                self.ring_slot_words[ws] = nwords;
                self.ring_expected_tok[ws] = tok;
                self.markers[ws] = 0;
                self.nic_ring_pi = (self.nic_ring_pi + 1) & 7;
                self.nic_in_flight += 1;
                self.prog_issued += 1;
            }
            Ok(())
        }

        fn arc_poll_retire(&mut self) -> Result<()> {
            if self.ctrl.state != n::READY || self.ctrl.fault != 0 {
                return Ok(());
            }
            if !matches!(
                self.prog_ctrl.state,
                PROG_STATE_RUNNING | PROG_STATE_ABORTING
            ) {
                return Ok(());
            }
            loop {
                let ws = (self.prog_retired as usize) & 7;
                let exp = self.ring_expected_tok[ws];
                if exp == 0 || self.markers[ws] != exp {
                    break;
                }
                self.markers[ws] = 0;
                self.ring_expected_tok[ws] = 0;
                self.prog_ctrl.last_marker = exp;
                self.prog_retired += 1;
                self.prog_ctrl.completed_exchanges = self.prog_retired;
                let p = self.prog_ctrl.pulses() + 1;
                self.prog_ctrl.pulses_lo = p as u32;
                self.prog_ctrl.pulses_hi = (p >> 32) as u32;
            }

            if self.prog_ctrl.state == PROG_STATE_RUNNING {
                self.refill_nic_ring()?;
                if self.prog_retired == self.prog_total && self.nic_in_flight == 0 {
                    self.prog_ctrl.prog_runs = self.prog_ctrl.prog_runs.wrapping_add(1);
                    self.prog_ctrl.complete = self.prog_launch_seq;
                    self.prog_ctrl.state = PROG_STATE_IDLE;
                    self.ring_slots = [[0; 32]; 8];
                    self.ring_slot_words = [0; 8];
                    self.markers = [0; 8];
                }
            } else if self.prog_ctrl.state == PROG_STATE_ABORTING && self.nic_in_flight == 0 {
                // B3: ARC reads CP_FENCE3_CNT_4 at end of ABORT and faults if non-zero!
                if self.nic_fence3_cnt != 0 {
                    self.set_fault(12); // NET_BAD_QMAN
                    return Ok(());
                }
                self.prog_ctrl.abort_ack = self.prog_ctrl.abort_ack.wrapping_add(1);
                self.prog_ctrl.complete = self.prog_ctrl.issued;
                self.prog_ctrl.state = PROG_STATE_IDLE;
                self.ring_slots = [[0; 32]; 8];
                self.ring_slot_words = [0; 8];
                self.markers = [0; 8];
            }
            Ok(())
        }

        fn execute_msg_long(
            &mut self,
            w0: u32,
            ctl: u32,
            addr_lo: u32,
            addr_hi: u32,
            is_nic: bool,
        ) -> Result<()> {
            let op = (ctl >> 20) & 3;
            let addr64 = (u64::from(addr_hi) << 32) | u64::from(addr_lo);
            if op == 1 {
                // WR_TIMESTAMP (50 MHz PSOC clock into HBM ts_buf)
                let ts_base = self.hbm_va() + TS_BUF_HBM_OFFSET;
                let rel = (addr64 - ts_base) as usize;
                let exch = rel / TS_PAIR_STRIDE;
                let is_end = (rel % TS_PAIR_STRIDE) >= 128;
                let suppress = matches!(
                    self.mode,
                    FaultMode::StaleTimestamp { target_exchange } if target_exchange == exch
                );
                if !suppress {
                    if !is_end {
                        self.tick_cursor = self.tick_cursor.wrapping_add(25);
                    } else {
                        let delta = 75 + ((exch as u32 * 13) % 45);
                        self.tick_cursor = self.tick_cursor.wrapping_add(delta);
                    }
                    let tick = self.tick_cursor;
                    if let Some(buf) = self.hbm_mem.get_mut(&ts_base) {
                        buf[rel..rel + 4].copy_from_slice(&tick.to_le_bytes());
                    }
                }
                if is_end {
                    self.ts_exchange_idx = exch + 1;
                }
                return Ok(());
            }

            let sob_base = SM2_BASE_64 + 4 * u64::from(NET_SOB_BASE);
            let mon_base = sm2_mon_arm_lbw64(NET_MON_BASE).unwrap();
            let marker_base = (u64::from(LBW_HI32) << 32) | u64::from(0xfca0_0000 + PROG_MARKERS);

            if addr64 >= sob_base && addr64 < sob_base + 64 * 4 {
                let sob_idx = ((addr64 - sob_base) / 4) as usize;
                self.apply_sob(sob_idx, w0)?;
                self.check_monitors();
                return Ok(());
            }
            if addr64 >= mon_base && addr64 < mon_base + 48 * 4 {
                let row_idx = ((addr64 - mon_base) / 4) as usize;
                let sid = w0 & 0xff;
                let mask = (w0 >> 8) & 0xff;
                let bit = (!mask & 0xff).trailing_zeros();
                let sob_id = (sid << 3) | bit;
                let sob_idx = sob_id.checked_sub(NET_SOB_BASE).ok_or("arm SOB out of pool")?;
                let target = (w0 >> 17) & 0x7fff;
                self.mon_armed[row_idx] = Some((sob_idx, target));
                self.mon_qman_armed[row_idx] = true;
                // Queue-armed monitor sets PROT bit 9 (0x3fd / 0x3fb form measured on HL-225).
                self.mon_status[row_idx] = 1 | (mask << 1) | (1 << 9);
                self.check_monitors();
                return Ok(());
            }
            if is_nic && addr64 >= marker_base && addr64 < marker_base + 8 * 4 {
                let ws = ((addr64 - marker_base) / 4) as usize;
                self.markers[ws] = w0;
                return Ok(());
            }
            Err(format!("unexpected MSG_LONG destination {addr64:#x} (is_nic={is_nic})").into())
        }

        fn step_all(&mut self) -> Result<()> {
            let mut guard = 0usize;
            loop {
                guard += 1;
                if guard > 200_000 {
                    return Err("fake QMAN step loop exceeded safety bound".into());
                }
                let mut progressed = self.check_monitors();

                // 1. Step NIC QMAN ring slot (unless wedged or ArcFault cap reached).
                let nic_wedged = match self.mode {
                    FaultMode::StallMid512 { drainable: false, .. } if self.stall_triggered => true,
                    FaultMode::ArcFaultWhileParked {
                        max_slots_retire_on_drain,
                    } if self.ctrl.fault != 0
                        && self.fault_slots_retired_during_drain >= max_slots_retire_on_drain =>
                    {
                        true
                    }
                    _ => false,
                };
                if self.nic_in_flight > 0 && !nic_wedged {
                    let ws = self.nic_ring_ci;
                    let len = self.ring_slot_words[ws];
                    if self.nic_slot_pc < len {
                        let w0 = self.ring_slots[ws][self.nic_slot_pc];
                        let ctl = self.ring_slots[ws][self.nic_slot_pc + 1];
                        let opcode = (ctl >> 24) & 0x1f;
                        match opcode {
                            0x0a => {
                                self.nic_slot_pc += 2;
                                progressed = true;
                            }
                            0x08 => {
                                if self.nic_fence3_cnt >= 1 {
                                    self.nic_fence3_cnt -= 1;
                                    self.nic_slot_pc += 2;
                                    progressed = true;
                                }
                            }
                            0x03 => {
                                let lo = self.ring_slots[ws][self.nic_slot_pc + 2];
                                let hi = self.ring_slots[ws][self.nic_slot_pc + 3];
                                // Inject mid-512 stall or ARC fault cleanly before slot delivers!
                                let is_arr_write = (u64::from(hi) << 32 | u64::from(lo))
                                    == SM2_BASE_64 + 4 * u64::from(NET_SOB_BASE + SOB_ARR0_IDX)
                                    || (u64::from(hi) << 32 | u64::from(lo))
                                        == SM2_BASE_64 + 4 * u64::from(NET_SOB_BASE + SOB_ARR1_IDX);
                                if !self.stall_triggered
                                    && self.prog_total == PROG_A_COUNT
                                    && is_arr_write
                                {
                                    match self.mode {
                                        FaultMode::StallMid512 { after_exchanges, .. }
                                            if self.prog_retired >= after_exchanges =>
                                        {
                                            // Drop this arrival write so edma parks on arr AND NIC parks on next trig!
                                            self.stall_triggered = true;
                                            self.nic_slot_pc += 4;
                                            progressed = true;
                                            continue;
                                        }
                                        FaultMode::ArcFaultWhileParked { .. }
                                            if self.prog_retired >= 1 =>
                                        {
                                            // ARC hits NET_TIMEOUT while 8 ring slots are in flight!
                                            self.stall_triggered = true;
                                            self.set_fault(13);
                                            break;
                                        }
                                        _ => {}
                                    }
                                }
                                self.execute_msg_long(w0, ctl, lo, hi, true)?;
                                self.nic_slot_pc += 4;
                                progressed = true;
                            }
                            other => {
                                return Err(format!("unexpected NIC QMAN opcode {other:#x}").into());
                            }
                        }
                    }
                    if self.nic_slot_pc >= len {
                        self.nic_ring_ci = (self.nic_ring_ci + 1) & 7;
                        self.nic_in_flight -= 1;
                        self.nic_slot_pc = 0;
                        if self.ctrl.fault != 0 {
                            self.fault_slots_retired_during_drain += 1;
                        }
                        self.arc_poll_retire()?;
                        progressed = true;
                    }
                }

                // 2. Step compute_edma QMAN job queue (actual encoded words!).
                let edma_wedged =
                    matches!(self.mode, FaultMode::StallMid512 { drainable: false, .. })
                        && self.stall_triggered;
                if !edma_wedged && let Some(front) = self.edma_jobs.front() {
                    if self.edma_pc < front.len() {
                        let w0 = front[self.edma_pc];
                        let ctl = front[self.edma_pc + 1];
                        let opcode = (ctl >> 24) & 0x1f;
                        match opcode {
                            0x0a => {
                                self.edma_pc += 2;
                                progressed = true;
                            }
                            0x08 => {
                                if self.edma_fence3_cnt >= 1 {
                                    self.edma_fence3_cnt -= 1;
                                    self.edma_pc += 2;
                                    progressed = true;
                                }
                            }
                            0x03 => {
                                let lo = front[self.edma_pc + 2];
                                let hi = front[self.edma_pc + 3];
                                self.execute_msg_long(w0, ctl, lo, hi, false)?;
                                self.edma_pc += 4;
                                progressed = true;
                            }
                            0x09 => {
                                // PACKET_LIN_DMA (on-card pace delay copy): advance 50 MHz clock!
                                let bytes = u64::from(w0);
                                let pace_ticks =
                                    ((bytes * 50) / SINGLE_EDMA_BYTES_PER_US).max(1) as u32;
                                self.tick_cursor = self.tick_cursor.wrapping_add(pace_ticks);
                                self.edma_pc += 6;
                                progressed = true;
                            }
                            other => {
                                return Err(format!("unexpected eDMA QMAN opcode {other:#x}").into());
                            }
                        }
                    }
                    if let Some(front) = self.edma_jobs.front()
                        && self.edma_pc >= front.len()
                    {
                        self.edma_jobs.pop_front();
                        self.edma_pc = 0;
                        self.cg_done += 1;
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

    impl ProgCheckDevice for FakeProgDevice {
        fn hbm_va(&self) -> u64 {
            0x1001_6000_2000_0000
        }
        fn hbm_bytes(&self) -> u32 {
            PROG_CHECK_HBM_BYTES_PACED
        }
        fn shared_device_va(&self) -> u64 {
            0x1001_6000_3000_0000
        }
        fn shared_core_addr(&self) -> u32 {
            0x5000_0000
        }
        fn shared_bytes(&self) -> u64 {
            1 << 20
        }
        fn read_ctrl(&self) -> n::Ctrl {
            let next = self.hb.get().wrapping_add(1);
            self.hb.set(next);
            let mut c = self.ctrl;
            c.heartbeat = next;
            c
        }
        fn read_prog_ctrl(&self) -> ProgCtrl {
            self.prog_ctrl
        }
        fn read_prog_dir_entry(&self, prog_id: u32) -> ProgDirEntry {
            self.prog_dir[prog_id as usize]
        }
        fn read_prog_markers(&self) -> [u32; 8] {
            self.markers
        }
        fn read_prog_ring(&self) -> [[u32; 32]; 8] {
            self.ring_slots
        }
        fn write_owner(&mut self, owner: n::Owner) {
            self.owner = owner;
        }
        fn write_wtd_lease(&mut self, lease: WtdLease) {
            self.lease = lease;
        }
        fn write_mode(&mut self, _mode: u32) {}
        fn publish_bind(&mut self, cookie: u32) {
            let o = self.owner;
            if o.cookie != cookie
                || (o.arc, o.rank, o.engines) != (self.ctrl.arc, self.ctrl.rank, self.ctrl.engines)
                || o.validate().is_err()
                || self.lease.validate(&o).is_err()
            {
                self.set_fault(3); // NET_BAD_OWNER
                return;
            }
            if self.apply_sob(usize::from(self.hw_port), SOB_ADD_ONE).is_err() {
                self.set_fault(7);
                return;
            }
            self.prog_ctrl.active_qpn = o.qpn;
            self.ctrl.state = n::READY;
        }
        fn write_prog_cmd(&mut self, cmd: ProgCmd) {
            self.prog_cmd = cmd;
        }
        fn publish_prog_arm(&mut self, seq: u32) {
            if self.ctrl.state != n::READY || self.ctrl.fault != 0 {
                return;
            }
            self.prog_ctrl.arm = seq;
            let expected_seq = next_seq(self.prog_ctrl.issued);
            if let Err(f) = self
                .prog_cmd
                .validate(&self.owner, &self.lease, self.prog_ctrl.active_qpn, expected_seq)
            {
                self.set_fault(fault_code(f));
                return;
            }
            if seq != expected_seq {
                self.set_fault(4);
                return;
            }
            match self.prog_cmd.op {
                PROG_OP_REGISTER => {
                    if self.prog_ctrl.state != PROG_STATE_IDLE {
                        self.set_fault(4);
                        return;
                    }
                    let descs = match self.parse_shared_descs(self.prog_cmd.hbm_lo, self.prog_cmd.count) {
                        Ok(d) => d,
                        Err(code) => {
                            self.set_fault(code);
                            return;
                        }
                    };
                    if crc32c_descs(&descs) != self.prog_cmd.crc32 {
                        self.set_fault(5);
                        return;
                    }
                    if let Err(f) = validate_desc_table(
                        &self.owner,
                        &self.lease,
                        self.prog_cmd.trig_sob_base,
                        &descs,
                    ) {
                        self.set_fault(fault_code(f));
                        return;
                    }
                    let id = self.prog_cmd.prog_id as usize;
                    let new_gen = next_seq(self.prog_dir[id].prog_gen);
                    self.prog_dir[id] = ProgDirEntry {
                        prog_gen: new_gen,
                        valid: 1,
                        count: self.prog_cmd.count,
                        hbm_lo: self.prog_cmd.hbm_lo,
                        crc32: self.prog_cmd.crc32,
                        mon_row: self.prog_cmd.mon_row,
                        trig_sob_base: self.prog_cmd.trig_sob_base,
                        waiter_packed: self.prog_cmd.waiter_packed,
                    };
                    self.prog_ctrl.last_reg_gen = new_gen;
                    self.prog_ctrl.issued = seq;
                    self.prog_ctrl.complete = seq;
                    self.prog_ctrl.state = PROG_STATE_IDLE;
                }
                PROG_OP_UNREGISTER => {
                    if self.prog_ctrl.state != PROG_STATE_IDLE {
                        self.set_fault(4);
                        return;
                    }
                    let id = self.prog_cmd.prog_id as usize;
                    let new_gen = next_seq(self.prog_dir[id].prog_gen);
                    self.prog_dir[id] = ProgDirEntry {
                        prog_gen: new_gen,
                        ..ProgDirEntry::default()
                    };
                    self.prog_ctrl.last_reg_gen = new_gen;
                    self.prog_ctrl.issued = seq;
                    self.prog_ctrl.complete = seq;
                    self.prog_ctrl.state = PROG_STATE_IDLE;
                }
                PROG_OP_LAUNCH => {
                    if self.prog_ctrl.state != PROG_STATE_IDLE {
                        self.set_fault(4);
                        return;
                    }
                    // B3: ARC reads CP_FENCE3_CNT_4 at LAUNCH and faults if non-zero!
                    if self.nic_fence3_cnt != 0 {
                        self.set_fault(12); // NET_BAD_QMAN
                        return;
                    }
                    let id = self.prog_cmd.prog_id as usize;
                    let ent = self.prog_dir[id];
                    if ent.valid != 1 || ent.prog_gen != self.prog_cmd.prog_gen {
                        self.set_fault(4);
                        return;
                    }
                    let descs = match self.parse_shared_descs(ent.hbm_lo, ent.count) {
                        Ok(d) => d,
                        Err(code) => {
                            self.set_fault(code);
                            return;
                        }
                    };
                    if crc32c_descs(&descs) != ent.crc32 {
                        self.set_fault(5);
                        return;
                    }
                    self.prog_ctrl.issued = seq;
                    self.prog_ctrl.active_prog = self.prog_cmd.prog_id;
                    self.prog_ctrl.active_gen = self.prog_cmd.prog_gen;
                    self.prog_ctrl.completed_exchanges = 0;
                    if ent.count == 0 {
                        self.prog_ctrl.prog_runs = self.prog_ctrl.prog_runs.wrapping_add(1);
                        self.prog_ctrl.complete = seq;
                        self.prog_ctrl.state = PROG_STATE_IDLE;
                    } else {
                        self.prog_ctrl.state = PROG_STATE_RUNNING;
                        self.active_descs = descs;
                        self.active_mon_row = ent.mon_row;
                        self.active_trig_base = ent.trig_sob_base;
                        self.prog_total = ent.count;
                        self.prog_issued = 0;
                        self.prog_retired = 0;
                        self.prog_launch_seq = seq;
                        self.nic_ring_ci = 0;
                        self.nic_ring_pi = 0;
                        self.nic_in_flight = 0;
                        self.nic_slot_pc = 0;
                        self.ring_slots = [[0; 32]; 8];
                        self.ring_slot_words = [0; 8];
                        self.ring_expected_tok = [0; 8];
                        self.markers = [0; 8];
                        self.ts_exchange_idx = 0;
                        if self.refill_nic_ring().is_err() || self.step_all().is_err() {
                            self.set_fault(5);
                            return;
                        }
                        if self.mode == FaultMode::EarlyReleaseDuringWaitProof {
                            let _ = self.apply_sob(SOB_ARR0_IDX as usize, SOB_ADD_ONE);
                            self.prog_ctrl.completed_exchanges = 1;
                        }
                    }
                }
                PROG_OP_ABORT => {
                    self.prog_ctrl.issued = seq;
                    self.prog_ctrl.state = PROG_STATE_ABORTING;
                    let _ = self.arc_poll_retire();
                }
                _ => {
                    self.set_fault(5);
                }
            }
        }
        fn read_sob(&self, idx: u32) -> Result<u32> {
            if let Some(err) = &self.sob_reset_fault {
                return Err(err.clone().into());
            }
            Ok(u32::from(self.sobs[idx as usize]))
        }
        fn write_sob(&mut self, idx: u32, raw_val: u32) -> Result<()> {
            self.apply_sob(idx as usize, raw_val)?;
            self.step_all()?;
            if let Some(err) = &self.sob_reset_fault {
                return Err(err.clone().into());
            }
            Ok(())
        }
        fn clear_sob(&mut self, idx: u32) -> Result<()> {
            self.apply_sob(idx as usize, sob_set(0).unwrap())
        }
        fn clear_all_sobs(&mut self) -> Result<()> {
            self.clear_all_sobs_calls += 1;
            for idx in 0..self.sobs.len() {
                self.apply_sob(idx, sob_set(0).unwrap())?;
            }
            Ok(())
        }
        fn read_mon_status(&self, mon_idx: u32) -> Result<u32> {
            Ok(self.mon_status[mon_idx as usize])
        }
        fn configure_monitor_unarmed(&mut self, cfg: MonitorArmConfig) -> Result<u32> {
            if cfg.mon_idx >= 48
                || cfg.sob_idx >= 64
                || cfg.target == 0
                || cfg.target > 32_767
                || cfg.retire_by_firing
            {
                return Err(format!("invalid monitor config: {cfg:?}").into());
            }
            self.mon_cfg[cfg.mon_idx as usize] = Some((cfg.dst_lbw64, cfg.payload_data));
            self.mon_armed[cfg.mon_idx as usize] = None;
            self.mon_status[cfg.mon_idx as usize] = 0;
            Ok(0)
        }
        fn arm_monitor(&mut self, cfg: MonitorArmConfig) -> Result<()> {
            if cfg.mon_idx >= 48
                || cfg.sob_idx >= 64
                || cfg.target == 0
                || cfg.target > 32_767
                || cfg.retire_by_firing
            {
                return Err(format!("invalid arm monitor config: {cfg:?}").into());
            }
            if cfg.mon_idx == MON_DRAIN_IDX {
                self.fallback_mon_arms += 1;
            }
            let i = cfg.mon_idx as usize;
            self.mon_cfg[i] = Some((cfg.dst_lbw64, cfg.payload_data));
            self.mon_armed[i] = Some((cfg.sob_idx, cfg.target));
            self.mon_qman_armed[i] = false;
            let sob_id = NET_SOB_BASE + cfg.sob_idx;
            let mask = 0xff ^ (1u32 << (sob_id & 7));
            self.mon_status[i] = 1 | (mask << 1);
            self.step_all()?;
            Ok(())
        }
        fn retire_armed_monitors(&mut self) -> Result<usize> {
            let mut n = 0;
            for i in 0..48usize {
                if self.mon_armed[i].is_some() || (self.mon_status[i] & 1) != 0 {
                    self.mon_armed[i] = None;
                    self.mon_status[i] = 0;
                    n += 1;
                }
            }
            Ok(n)
        }
        fn audit_pool_monitors_idle(&self) -> Result<Vec<u32>> {
            for (i, &st) in self.mon_status.iter().enumerate() {
                if !is_mon_status_idle(st) {
                    return Err(format!("monitor {i} not idle: {st:#x}").into());
                }
            }
            Ok(self.mon_status.to_vec())
        }
        fn upload(&mut self, dst_va: u64, data: &[u8]) -> Result<()> {
            if dst_va >= self.shared_device_va()
                && dst_va < self.shared_device_va() + self.shared_bytes()
            {
                self.shared_mem.insert(dst_va, data.to_vec());
            } else {
                self.hbm_mem.insert(dst_va, data.to_vec());
            }
            Ok(())
        }
        fn download(&mut self, src_va: u64, bytes: usize) -> Result<Vec<u8>> {
            let buf = self
                .hbm_mem
                .get(&src_va)
                .ok_or("missing fake HBM buffer")?;
            Ok(buf[..bytes].to_vec())
        }
        fn upload_compute_edma_programs(
            &mut self,
            shared_offset: u64,
            programs: &[Vec<u32>; 5],
        ) -> Result<Job> {
            let ecb = self.shared_core_addr() + shared_offset as u32;
            self.edma_prog_store.insert(ecb, programs[0].clone());
            Ok(Job {
                group: crate::packets::Group::Edma,
                program: self.shared_device_va() + shared_offset,
                program_bytes: (programs[0].len() * 4) as u32,
                context: None,
                ecb,
                per_engine: true,
                completions: 5,
            })
        }
        fn dispatch_compute_edma_chain(&mut self, jobs: &[Job]) -> Result<u64> {
            for j in jobs {
                let words = self
                    .edma_prog_store
                    .get(&j.ecb)
                    .ok_or("missing uploaded compute_edma program")?
                    .clone();
                self.edma_jobs.push_back(words);
            }
            self.cg_seq += jobs.len() as u64;
            if self.mode == FaultMode::SubmitErrorAfterQueued {
                return Err("scal_stream_submit failed".into());
            }
            self.step_all()?;
            if let Some(err) = &self.sob_reset_fault {
                return Err(err.clone().into());
            }
            Ok(self.cg_seq)
        }
        fn wait_compute_cg(&mut self, target: u64, timeout: Duration) -> Result<bool> {
            if self.stop_on_wait {
                return Err("stopped by SIGTERM/SIGINT; closing cards cleanly".into());
            }
            self.drain_compute_cg(target, timeout)
        }
        fn drain_compute_cg(&mut self, target: u64, _timeout: Duration) -> Result<bool> {
            self.step_all()?;
            if let Some(err) = &self.sob_reset_fault {
                return Err(err.clone().into());
            }
            Ok(self.cg_done >= target)
        }
        fn verify_non_interference(&self) -> Result<()> {
            Ok(())
        }
        fn check_stop(&self) -> Result<()> {
            Ok(())
        }
        fn sleep(&self, _dur: Duration) {}
    }

    #[test]
    fn dry_run_works_for_any_module_and_rejects_external_ports() {
        let p = ProgCheckPlan::build(&ProgCheckConfig {
            module_id: 5,
            hw_port: 19,
            reps: 3,
            dry_run: true,
            ..ProgCheckConfig::default()
        })
        .unwrap();
        let text = p.format_dry_run();
        assert!(text.contains("module=5 hw_port=19 arc=64"));
        assert!(text.contains("compute-net.json"));
        assert!(text.contains("total_exchanges=2115"));
        assert!(text.contains("hard_reset_cnt"));
        for ext in [8u8, 22, 23, 24] {
            assert!(
                ProgCheckPlan::build(&ProgCheckConfig {
                    hw_port: ext,
                    ..ProgCheckConfig::default()
                })
                .is_err()
            );
        }
    }

    #[test]
    fn fake_card_happy_path_executes_real_encoded_qman_packets_for_all_2115_exchanges() {
        let plan = ProgCheckPlan::build(&ProgCheckConfig {
            module_id: 3,
            hw_port: 19,
            reps: 3,
            wait_hold_ms: 5,
            timeout_secs: 10,
            ..ProgCheckConfig::default()
        })
        .unwrap();
        let mut fake = FakeProgDevice::new(19, FaultMode::None);
        let out = execute_prog_check(&plan, &mut fake);
        assert_eq!(out.exit_code(), EXIT_PASS, "{out:?}");
        assert!(out.wait_proof_passed);
        assert_eq!(out.exchanges_completed, 2115);
        assert_eq!(out.reregister_gen_observed, 2);
        assert_eq!(out.drain, DrainState::NotNeeded);
        assert_eq!(fake.nic_fence3_cnt, 0);
        assert_eq!(fake.edma_fence3_cnt, 0);
        assert!(fake.sob_reset_fault.is_none());
        let st = out.all_512_stats.as_ref().unwrap();
        assert_eq!(st.count, 3 * 512 + 511);
        assert!(st.min_us() >= 1.5 && st.max_us() <= 2.5);
        assert_eq!(st.slowest.len(), 10);
        assert!(st.rest.is_some());
    }

    #[test]
    fn card_clock_stats_separates_first_from_rest_and_tracks_top_10_slowest_indices() {
        let mut deltas = vec![76u32; 64]; // 1.520 us baseline
        deltas[0] = 716; // 14.320 us cold LAUNCH on #0
        deltas[8] = 268; // 5.360 us
        deltas[16] = 264; // 5.280 us
        deltas[32] = 260; // 5.200 us
        let gaps = vec![500u32; 63]; // 10.000 us gap
        let st = CardClockStats::from_samples(&deltas, &gaps).unwrap();
        assert_eq!(st.first_ticks, 716);
        assert!((st.first_us() - 14.320).abs() < 1e-6);
        let rest = st.rest.unwrap();
        assert_eq!(rest.count, 63);
        assert_eq!(rest.p50_ticks, 76);
        assert_eq!(rest.max_ticks, 268);
        assert_eq!(st.slowest.len(), 10);
        assert_eq!(st.slowest[0], (0, 716));
        assert_eq!(st.slowest[1], (8, 268));
        assert_eq!(st.slowest[2], (16, 264));
        assert_eq!(st.slowest[3], (32, 260));
        assert_eq!(st.gap_p50_ticks, Some(500));
        let txt = st.format_lines("test_prog");
        assert!(txt.contains("first_us=14.320"));
        assert!(txt.contains("rest_p50/p99/max=1.520/5.360/5.360"));
        assert!(txt.contains("gap_p50_us=10.000"));
        assert!(txt.contains("SLOWEST_10"));
        assert!(txt.contains("#0=14.320us #8=5.360us #16=5.280us #32=5.200us"));
    }

    #[test]
    fn fake_card_supports_wait_armed_and_on_card_pace_us_10_and_40() {
        for pace_us in [10u32, 40u32] {
            let plan = ProgCheckPlan::build(&ProgCheckConfig {
                module_id: 2,
                hw_port: 19,
                reps: 1,
                wait_hold_ms: 5,
                timeout_secs: 10,
                wait_armed: true,
                pace_us,
                ..ProgCheckConfig::default()
            })
            .unwrap();
            let mut fake = FakeProgDevice::new(19, FaultMode::None);
            let out = execute_prog_check(&plan, &mut fake);
            assert_eq!(out.exit_code(), EXIT_PASS, "pace={pace_us}: {out:?}");
            assert_eq!(out.exchanges_completed, 1057);
            let prog_a_st = &out.timings[1].1;
            let gap_us = prog_a_st.gap_p50_us().expect("gap_p50_us populated");
            assert!(
                gap_us >= f64::from(pace_us),
                "pace_us={pace_us}: expected on-card gap >= {pace_us} us, got {gap_us}"
            );
        }
    }

    #[test]
    fn mutation_test_0x8000_7fff_in_encoded_edma_words_fails_with_card_reset() {
        // Prove our fake executes the ACTUAL encoded eDMA QMAN words:
        // mutate SOB_SUB_ONE (0x8000_ffff) -> 0x8000_7fff (the exact HL-225 Run 2 bug)
        // in the encoded batch from build_edma_driver_batch and verify it triggers Overflow!
        let mut fake = FakeProgDevice::new(19, FaultMode::None);
        let plan = ProgCheckPlan::build(&ProgCheckConfig {
            module_id: 0,
            hw_port: 19,
            reps: 1,
            wait_hold_ms: 5,
            timeout_secs: 10,
            ..ProgCheckConfig::default()
        })
        .unwrap();
        let ts_va = fake.hbm_va() + TS_BUF_HBM_OFFSET;
        fake.upload(ts_va, &vec![0xa5u8; 4 * TS_PAIR_STRIDE]).unwrap();
        fake.configure_monitor_unarmed(MonitorArmConfig {
            mon_idx: MON_WAITER_IDX,
            sob_idx: SOB_ARR0_IDX,
            target: 1,
            dst_lbw64: plan.edma0_fence3_lbw64,
            payload_data: 1,
            retire_by_firing: false,
        })
        .unwrap();
        // Pre-satisfy arr[0] = 1 so step 0 releases CP_FENCE3 and executes the mutated decrement!
        fake.write_sob(SOB_ARR0_IDX, SOB_ADD_ONE).unwrap();

        let mut progs = build_edma_driver_batch(0, 0, 1, 1, ts_va).unwrap();
        let mut replaced = 0usize;
        for w in &mut progs[0] {
            if *w == SOB_SUB_ONE {
                *w = 0x8000_7fff; // HL-225 Run 2 bug: +32,767 instead of -1!
                replaced += 1;
            }
        }
        assert_eq!(replaced, 1, "expected exactly 1 SOB_SUB_ONE in 1-step batch");
        let job = fake.upload_compute_edma_programs(0, &progs).unwrap();
        let err = fake.dispatch_compute_edma_chain(&[job]).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("card reset") && msg.contains("overflow"),
            "0x8000_7fff mutation MUST fail with overflow card reset, got: {msg}"
        );
    }

    #[test]
    fn premature_arr_clear_underflow_fails_with_card_reset() {
        // Prove clearing arr[0]=0 while a parked compute_edma `-1` still executes triggers Underflow!
        let mut fake = FakeProgDevice::new(19, FaultMode::None);
        let ts_va = fake.hbm_va() + TS_BUF_HBM_OFFSET;
        fake.upload(ts_va, &vec![0xa5u8; 4 * TS_PAIR_STRIDE]).unwrap();
        fake.edma_fence3_cnt = 1; // release step 0 without arr[0] being >= 1 (simulates premature clear!)
        let progs = build_edma_driver_batch(0, 0, 1, 1, ts_va).unwrap();
        let job = fake.upload_compute_edma_programs(0, &progs).unwrap();
        let err = fake.dispatch_compute_edma_chain(&[job]).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("card reset") && msg.contains("underflow"),
            "premature arr clear MUST fail with underflow card reset, got: {msg}"
        );
    }

    #[test]
    fn fake_card_catches_early_release_during_wait_proof() {
        let plan = ProgCheckPlan::build(&ProgCheckConfig {
            module_id: 0,
            hw_port: 19,
            reps: 1,
            wait_hold_ms: 5,
            timeout_secs: 10,
            ..ProgCheckConfig::default()
        })
        .unwrap();
        let mut fake = FakeProgDevice::new(19, FaultMode::EarlyReleaseDuringWaitProof);
        let out = execute_prog_check(&plan, &mut fake);
        assert_eq!(out.exit_code(), EXIT_FAIL);
        assert!(!out.wait_proof_passed);
        assert_eq!(out.drain, DrainState::Drained);
        assert_eq!(fake.nic_fence3_cnt, 0);
        assert_eq!(fake.fallback_mon_arms, 0, "B3: should drain via real trigger banks");
        assert!(out.behavior_error.as_deref().unwrap().contains("released early"));
    }

    #[test]
    fn fake_card_mid_512_stall_drains_via_real_triggers_and_preserves_sobs_when_wedged() {
        let plan = ProgCheckPlan::build(&ProgCheckConfig {
            module_id: 0,
            hw_port: 19,
            reps: 1,
            wait_hold_ms: 5,
            timeout_secs: 5,
            ..ProgCheckConfig::default()
        })
        .unwrap();

        // 1. Drainable stall mid-512: stops compute_edma first, then releases all 8 parked
        //    NIC slots via real trigger banks trig[0][0..=2] with CP_FENCE3_CNT == 0 and 0 fallback arms!
        let mut drainable = FakeProgDevice::new(
            19,
            FaultMode::StallMid512 {
                after_exchanges: 8,
                drainable: true,
            },
        );
        let out_ok = execute_prog_check(&plan, &mut drainable);
        assert_eq!(out_ok.exit_code(), EXIT_HW_ERROR, "{out_ok:?}");
        assert_eq!(out_ok.drain, DrainState::Drained);
        assert_eq!(drainable.nic_in_flight, 0);
        assert_eq!(drainable.nic_fence3_cnt, 0);
        assert_eq!(drainable.edma_jobs.len(), 0);
        assert_eq!(
            drainable.fallback_mon_arms, 0,
            "B3: real trigger banks should consume every (arm, fence) pair cleanly"
        );
        assert!(drainable.sob_reset_fault.is_none());

        // 2. Wedged stall mid-512: MUST report NOT_DRAINED (exit 4) AND MUST NOT clear arr SOBs (A3)!
        let mut wedged = FakeProgDevice::new(
            19,
            FaultMode::StallMid512 {
                after_exchanges: 8,
                drainable: false,
            },
        );
        let clears_before_drain = wedged.clear_all_sobs_calls;
        let out_bad = execute_prog_check(&plan, &mut wedged);
        assert_eq!(out_bad.exit_code(), EXIT_NOT_DRAINED, "{out_bad:?}");
        assert_eq!(out_bad.drain, DrainState::NotDrained);
        // Only Stage 0 called clear_all_sobs; drain_parked_state did NOT clear arr while parked!
        assert_eq!(wedged.clear_all_sobs_calls, clears_before_drain + 1);
        assert_eq!(
            wedged.sobs[SOB_ARR0_IDX as usize], PROG_MAX_EXCHANGES as u16,
            "A3: arr0 must stay at 512 (not cleared) when compute_edma failed to drain"
        );
        assert!(wedged.sob_reset_fault.is_none());
    }

    #[test]
    fn stop_request_during_a_parked_run_still_drains() {
        let plan = ProgCheckPlan::build(&ProgCheckConfig {
            hw_port: 19,
            reps: 1,
            wait_hold_ms: 5,
            timeout_secs: 10,
            ..ProgCheckConfig::default()
        })
        .unwrap();
        let mut fake = FakeProgDevice::new(
            19,
            FaultMode::StallMid512 {
                after_exchanges: 8,
                drainable: true,
            },
        );
        fake.stop_on_wait = true;
        let out = execute_prog_check(&plan, &mut fake);
        assert_eq!(out.exit_code(), EXIT_HW_ERROR, "{out:?}");
        assert!(out.hw_error.as_deref().unwrap().contains("SIGTERM"));
        assert_eq!(out.drain, DrainState::Drained);
        assert!(fake.sob_reset_fault.is_none());
    }

    #[test]
    fn failed_submission_is_never_assumed_idle() {
        let plan = ProgCheckPlan::build(&ProgCheckConfig {
            hw_port: 19,
            reps: 1,
            wait_hold_ms: 5,
            timeout_secs: 10,
            ..ProgCheckConfig::default()
        })
        .unwrap();
        let mut fake = FakeProgDevice::new(19, FaultMode::SubmitErrorAfterQueued);
        let out = execute_prog_check(&plan, &mut fake);
        assert_eq!(out.exit_code(), EXIT_NOT_DRAINED, "{out:?}");
        // Only Stage 0 clears: the queued decrements may still be pending.
        assert_eq!(fake.clear_all_sobs_calls, 1);
        assert!(fake.sob_reset_fault.is_none());
    }

    #[test]
    fn point_c_arc_fault_requires_every_in_flight_slot_exact_marker_token() {
        let plan = ProgCheckPlan::build(&ProgCheckConfig {
            module_id: 0,
            hw_port: 19,
            reps: 1,
            wait_hold_ms: 5,
            timeout_secs: 5,
            ..ProgCheckConfig::default()
        })
        .unwrap();

        // Case 1 (Point C regression): ARC faults with 8 in-flight ring slots; only 1 slot
        // retires (so markers.iter().any(|&m| m != 0) IS TRUE, yet 7 slots are still parked!).
        // MUST return EXIT_NOT_DRAINED (4)!
        let mut partial = FakeProgDevice::new(
            19,
            FaultMode::ArcFaultWhileParked {
                max_slots_retire_on_drain: 1,
            },
        );
        let out_partial = execute_prog_check(&plan, &mut partial);
        assert_eq!(
            out_partial.exit_code(),
            EXIT_NOT_DRAINED,
            "Point C: partial marker retirement after ARC fault MUST be NOT_DRAINED, got {out_partial:?}"
        );
        assert_eq!(out_partial.drain, DrainState::NotDrained);
        assert!(partial.markers.iter().any(|&m| m != 0));

        // Case 2: ARC faults with 8 in-flight ring slots; ALL 8 slots drain via real trigger
        // banks and write their exact tokens into NET_PROG_MARKERS[ws] -> DrainState::Drained!
        let mut full = FakeProgDevice::new(
            19,
            FaultMode::ArcFaultWhileParked {
                max_slots_retire_on_drain: 8,
            },
        );
        let out_full = execute_prog_check(&plan, &mut full);
        assert_eq!(out_full.exit_code(), EXIT_HW_ERROR, "{out_full:?}");
        assert_eq!(out_full.drain, DrainState::Drained);
        assert_eq!(full.nic_in_flight, 0);
        assert_eq!(full.nic_fence3_cnt, 0);
        assert_eq!(full.fallback_mon_arms, 0);
    }

    #[test]
    fn fake_card_catches_stale_timestamp_poison() {
        let plan = ProgCheckPlan::build(&ProgCheckConfig {
            module_id: 0,
            hw_port: 19,
            reps: 1,
            wait_hold_ms: 5,
            timeout_secs: 10,
            ..ProgCheckConfig::default()
        })
        .unwrap();
        let mut fake = FakeProgDevice::new(19, FaultMode::StaleTimestamp { target_exchange: 7 });
        let out = execute_prog_check(&plan, &mut fake);
        assert_eq!(out.exit_code(), EXIT_FAIL);
        assert!(out.behavior_error.as_deref().unwrap().contains("stale/unwritten"));
    }

    #[test]
    fn fake_card_enforces_firmware_validators_and_fence3_zero_check() {
        let make_bound_fake = || {
            let mut f = FakeProgDevice::new(19, FaultMode::None);
            let hbm_va = f.hbm_va();
            let hbm_bytes = f.hbm_bytes();
            let ctrl0 = f.read_ctrl();
            let (up_ports, out_ports) = super::super::qprobe::scale_up_port_masks(&ctrl0).unwrap();
            let owner = n::Owner {
                cookie: 0x1750_0001,
                role: n::NIC_UP,
                arc: ctrl0.arc,
                rank: ctrl0.rank,
                engines: ctrl0.engines,
                queue_mask: 3,
                up_ports,
                out_ports,
                slot: 19,
                qpn: DUMMY_QPN,
                comm: 0,
                peer: 0,
                pool_lo: hbm_va as u32,
                pool_hi: (hbm_va >> 32) as u32,
                pool_bytes: hbm_bytes,
                sob_lbw: G2CF_NET_SOB_BASE * 4
                    + g2cf_proto::network::sm2::SM2_BASE_LBW
                    + NET_TRIG_OFFSET * 4,
                sob_count: 40,
                ..n::Owner::default()
            };
            let lease = WtdLease {
                magic: WTD_MAGIC,
                abi: n::ABI,
                cookie: 0x1750_0001,
                local_ack_sob: local_ack_sob_for_port(19),
                remote_pool_lo: hbm_va as u32,
                remote_pool_hi: (hbm_va >> 32) as u32,
                remote_pool_bytes: hbm_bytes,
                remote_sob_lbw: PROG_ARR0_LBW,
                remote_sob_count: 2,
                peer_module: 0,
                peer_port: 19,
                wq_size: 64,
                timeout_polls: WTD_MAX_TIMEOUT,
                ..WtdLease::default()
            };
            f.write_owner(owner);
            f.write_wtd_lease(lease);
            f.publish_bind(0x1750_0001);
            assert_eq!(f.read_ctrl().state, n::READY);
            f
        };

        // 1. Bad Owner (wrong rank/engines) -> fault 3 (NET_BAD_OWNER).
        let mut f_bad_owner = FakeProgDevice::new(19, FaultMode::None);
        f_bad_owner.write_owner(n::Owner {
            cookie: 1,
            role: n::NIC_UP,
            arc: f_bad_owner.ctrl.arc,
            rank: 0,
            engines: 1,
            ..n::Owner::default()
        });
        f_bad_owner.publish_bind(1);
        assert_eq!(f_bad_owner.ctrl.state, n::FAULT);
        assert_eq!(f_bad_owner.ctrl.fault, 3);

        // 2. Bad descriptor table: final wire send missing ACKREQ -> fault 5 (NET_BAD_PACKET).
        let mut f_no_ack = make_bound_fake();
        let hbm_va = f_no_ack.hbm_va();
        let bad_wire = vec![WtdDesc::write_linear(
            0,
            hbm_va,
            hbm_va,
            64,
            WTD_FLAG_REMOTE_SOB | WTD_FLAG_WAIT_FENCE, // missing ACKREQ!
            PROG_ARR0_LBW,
            SOB_ADD_ONE,
            0,
            1,
            0,
        )];
        f_no_ack
            .upload(f_no_ack.shared_device_va(), &serialize_descs(&bad_wire))
            .unwrap();
        f_no_ack.write_prog_cmd(ProgCmd::register(
            1,
            0,
            f_no_ack.shared_core_addr(),
            1,
            crc32c_descs(&bad_wire),
            NET_MON_BASE + 19,
            PROG_TRIG_LANE0_LBW,
            0,
        ));
        f_no_ack.publish_prog_arm(1);
        assert_eq!(f_no_ack.ctrl.state, n::FAULT);
        assert_eq!(f_no_ack.ctrl.fault, 5);

        // 3. Bad descriptor table: 65 wire sends with LOCAL_SOB -> fault 7 (NET_BAD_SOB).
        let mut f_lsob = make_bound_fake();
        let bad_lsob: Vec<WtdDesc> = (0..65u32)
            .map(|i| {
                WtdDesc::write_linear(
                    i,
                    hbm_va,
                    hbm_va,
                    64,
                    WTD_FLAG_ACKREQ | WTD_FLAG_LOCAL_SOB | WTD_FLAG_REMOTE_SOB | WTD_FLAG_WAIT_FENCE,
                    if (i & 1) == 0 { PROG_ARR0_LBW } else { PROG_ARR1_LBW },
                    SOB_ADD_ONE,
                    i % 3,
                    1,
                    0,
                )
            })
            .collect();
        f_lsob
            .upload(f_lsob.shared_device_va(), &serialize_descs(&bad_lsob))
            .unwrap();
        f_lsob.write_prog_cmd(ProgCmd::register(
            1,
            0,
            f_lsob.shared_core_addr(),
            65,
            crc32c_descs(&bad_lsob),
            NET_MON_BASE + 19,
            PROG_TRIG_LANE0_LBW,
            0,
        ));
        f_lsob.publish_prog_arm(1);
        assert_eq!(f_lsob.ctrl.state, n::FAULT);
        assert_eq!(f_lsob.ctrl.fault, 7);

        // 4. B3: Non-zero CP_FENCE3_CNT at LAUNCH -> fault 12 (NET_BAD_QMAN)!
        let mut f_fence = make_bound_fake();
        let ok_descs = build_local_signal_descs(2);
        f_fence
            .upload(f_fence.shared_device_va(), &serialize_descs(&ok_descs))
            .unwrap();
        f_fence.write_prog_cmd(ProgCmd::register(
            1,
            0,
            f_fence.shared_core_addr(),
            2,
            crc32c_descs(&ok_descs),
            NET_MON_BASE + 19,
            PROG_TRIG_LANE0_LBW,
            0,
        ));
        f_fence.publish_prog_arm(1);
        assert_eq!(f_fence.ctrl.state, n::READY);
        f_fence.nic_fence3_cnt = 1; // leftover credit!
        f_fence.write_prog_cmd(ProgCmd::launch(2, 0, 1));
        f_fence.publish_prog_arm(2);
        assert_eq!(f_fence.ctrl.state, n::FAULT);
        assert_eq!(f_fence.ctrl.fault, 12);

        // 5. Invalid monitor config (retire_by_firing=true on NIC fence) refused.
        assert!(
            f_fence
                .configure_monitor_unarmed(MonitorArmConfig {
                    mon_idx: 19,
                    sob_idx: 0,
                    target: 1,
                    dst_lbw64: f_fence.nic_fence3_lbw64,
                    payload_data: 1,
                    retire_by_firing: true,
                })
                .is_err()
        );
    }

    #[test]
    fn edma_driver_batch_fits_static_desc_limit_and_aligns_8b() {
        let progs = build_edma_driver_batch(0, 448, 512, 512, 0x1001_6000_2010_0000).unwrap();
        let bytes = progs[0].len() * 4;
        assert!(bytes <= 7192 && bytes.is_multiple_of(8), "batch bytes={bytes}");
        assert!(progs.iter().all(|p| p.len() == progs[0].len()));
    }
}
