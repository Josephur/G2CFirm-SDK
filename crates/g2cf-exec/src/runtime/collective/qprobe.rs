// SPDX-License-Identifier: MIT OR Apache-2.0
//! Single-card, zero-wire-traffic `Q1` (and optional `--with-hbm` `Q2`)
//! hardware experiment for Gaudi 2 card-started exchanges.
//!
//! Answers open hardware questions on ONE HL-225 card without opening
//! `/dev/infiniband/uverbs*` or sending any packet on the wire:
//! - **Q1 (default):** Can a NIC QMAN (`ARC_CQ` / CP4) arm its own private SM2
//!   monitor (`MON_ARM`) and stall on the `CP_FENCE3` that monitor releases?
//!   Proves it actually waits (output SOB stays `0` while wait SOB is held `0`
//!   for `wait_hold_ms`), then chains `dccm_steps` steps in one DCCM launch.
//! - **Q2 (opt-in via `--with-hbm`):** Can a NIC QMAN (`CQ4`, switched cleanly
//!   from `ARC_CQ` via `NOP | MB | SWTC` and back via `SWTC=1`) fetch and
//!   execute long programs from user HBM (`global_hbm`, strictly above the
//!   first 128 MiB) across increasing lengths (`128 B` .. `128 KiB`), reporting
//!   50 MHz card-clock timestamps, plus a fenced multi-step Q1+Q2 HBM chain?
//!
//! Safety & teardown invariants:
//! - Default runs ONLY `Q1` (Stages 0, 1, 2, Cleanup); HBM `CQ4` fetch and HBM
//!   timestamp writes require explicit `--with-hbm`.
//! - Zero live negative hardware probes (protected-register writes and
//!   unmapped HBM fetches raise `EVENT_RESET_TYPE_HARD` in driver 1.24.2).
//! - Opens ONLY one normal user process context via
//!   `LocalNicCard::open_for_local_qprobe` (zero `uverbs`, zero QPs, zero
//!   link-up requirement so any single module works, zero SerDes/PHY/MAC/FEC
//!   writes, zero resets).
//! - Host stage timeouts (`default 1000 ms`, Q1 arm check `<= 250 ms`) fire
//!   well before the NIC ARC's `WTD_MAX_TIMEOUT` (`0x4000_0000` ≈ 5–10 s).
//! - Unconditional drain on any failure, `Q1=NO`, ARC fault, or stop signal:
//!   falls back to the already-proven host path (`Sm2Bank::arm_monitor` on
//!   private monitor row `641` -> `CP_FENCE3_RDATA_4`), checking progress on
//!   both `out_sob` and the DCCM completion marker (`WTD_LOCAL_SLOT`), and
//!   never skips drain when the ARC has faulted.
//! - Distinct exit codes:
//!   - `0`: `Q1=YES` (and `Q2=YES` when `--with-hbm` is set), clean teardown.
//!   - `1`: CLI / configuration error (no card opened).
//!   - `2`: `Q1=NO` (or `Q2=NO` with `--with-hbm`), clean answer, queue drained.
//!   - `3`: `INCONCLUSIVE` (open/auth/preflight/ARC fault/stop), queue drained.
//!   - `4`: `NOT_DRAINED` (parked NIC QMAN queue could not be emptied).

use super::nic_card::{
    G2CF_MON_BASE, G2CF_SOB_BASE, LocalNicCard, MonitorArmConfig, check_not_stopped,
    expected_armed_mon_status, is_mon_status_idle, load_verified_api, verify_wtd_environment,
};
use super::uverbs::{
    CardHealthSnapshot, CardPortSnapshot, discover_cards_sysfs, format_runner_reset_check,
    verify_post_close_health, verify_pre_open_operational,
};
use g2cf_proto::network::{
    self as n,
    sm2::SOB_ADD_ONE,
    topology::{HLS2_EXTERNAL_MASK, nic_qman_fence3_addr},
    wtd::{
        CAP_WTD, CAP_WTD_QPROBE, WTD_LOCAL_SLOT, WTD_MAGIC, WTD_MAX_TIMEOUT, WTD_PROBE,
        WTD_QPROBE_MAX_HBM_BYTES, WTD_QPROBE_MAX_STEPS, WTD_QPROBE_MON_BASE, WTD_QPROBE_MON_COUNT,
        WTD_QPROBE_SM2_BASE, WTD_QPROBE_SM2_MON_ARM, WtdCmd, WtdCtrl, WtdLease, safe_hbm_pool,
    },
};
use std::fmt::Write as _;
use std::time::{Duration, Instant};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Pinned SHA-256 of the ARC GCC 16.2 `G2CF_NET_WTD=1 G2CF_NET_WTD_QPROBE=1`
/// `eng_g2cf_nic_scale_up.bin` image (opt-in experiment build; production
/// `nic-up-wtd` `0d277545` is unchanged).
pub const NIC_WTD_QPROBE_SHA256: &str =
    "13d298ccd19f86e058d6d021472e7187b93fe9ed9c0442f243cb76a3f254a1db";

/// Exit codes for `g2cf-net nic-qprobe`.
pub const EXIT_YES: u8 = 0;
pub const EXIT_NO: u8 = 2;
pub const EXIT_INCONCLUSIVE: u8 = 3;
pub const EXIT_NOT_DRAINED: u8 = 4;

const QPROBE_HBM_BYTES: u32 = 4 << 20; // 4 MiB in global_hbm (>= 128 MiB guard enforced)
const QPROBE_TS_OFFSET: u64 = 0x10_0000; // +1 MiB inside global_hbm for 50 MHz timestamps
const QPROBE_TS_BYTES: u32 = 4096;
/// Set ARC poll timeout to maximum (`0x4000_0000` ≈ 5–10 s on silicon) so host
/// timeouts (`default 1000 ms`, Q1 arm check `<= 250 ms`) always fire well
/// before the ARC faults.
const QPROBE_ARC_TIMEOUT_POLLS: u32 = WTD_MAX_TIMEOUT;
const QPROBE_DUMMY_QPN: u32 = 55; // Never written to hardware QPC; satisfies WTD session ABI
const SOB_WAIT_IDX: u32 = 0; // SM2 SOB 512 (Q1 self-armed monitor watches this)
const SOB_OUT_IDX: u32 = 1; // SM2 SOB 513 (QMAN increments +1 per released step)
const SOB_DRAIN_IDX: u32 = 2; // SM2 SOB 514 (host-armed fallback drain watches this)
const SOB_LOCAL_ACK_IDX: u32 = 4; // SM2 SOB 516 (for bind WTD_PROBE only)
const MON_IDX: u32 = 0; // SM2 monitor row 640 (Q1 target under test)
const MON_DRAIN_IDX: u32 = 1; // SM2 monitor row 641 (proven host-armed fallback drain)

// QMAN packet encodings (Tier B gaudi2_packets.h).
/// `MON_STATUS.PROT` (bit 9): protection attribute of the write that armed the
/// monitor. A NIC QMAN arm reads back with it set (`0x3fd`, Tier A HL-225); a host
/// arm through BAR0 reads back without it (`0x1fd`). It is not part of the armed state.
const MON_STATUS_PROT: u32 = 1 << 9;

const PKT_NOP_W0: u32 = 0;
const PKT_NOP_CTL: u32 = 0x0a00_0000;
const PKT_FENCE3_W0: u32 = 0xc001_0001;
const PKT_FENCE3_CTL: u32 = 0x8800_0000;
const PKT_MSG_LONG_MB_CTL: u32 = 0x8300_0000;
const PKT_MSG_LONG_EB_MB_CTL: u32 = 0xa300_0000;
const PKT_MSG_LONG_EB_MB_SWTC_CTL: u32 = 0xe300_0000;
const PKT_TS_MB_CTL: u32 = 0x8310_0000;
const PKT_TS_EB_MB_CTL: u32 = 0xa310_0000;
const LBW_HI32: u32 = 0x1000_007f;
const DCCM_MARKER_LO: u32 = 0xfca0_0000 + WTD_LOCAL_SLOT;
const COMMON_CLOCK_MHZ: f64 = 50.0;

#[derive(Clone, Debug)]
pub struct QprobeConfig {
    pub module_id: u8,
    pub hw_port: u8,
    /// Opt-in flag enabling Q2 HBM `CQ4` fetch & timestamp stages (default `false`: Q1 only).
    pub with_hbm: bool,
    pub dccm_steps: u32,
    pub hbm_lengths: Vec<u32>,
    pub hbm_fenced_bytes: u32,
    pub hbm_fenced_steps: u32,
    pub wait_hold_ms: u64,
    pub timeout_ms: u64,
    pub dry_run: bool,
    pub wtd_sha: Option<String>,
}

impl Default for QprobeConfig {
    fn default() -> Self {
        Self {
            module_id: 0,
            hw_port: 19,
            with_hbm: false,
            dccm_steps: 16,
            hbm_lengths: vec![128, 4096, 16_384, 65_536, 131_072],
            hbm_fenced_bytes: 65_536,
            hbm_fenced_steps: 16,
            wait_hold_ms: 20,
            timeout_ms: 1000,
            dry_run: false,
            wtd_sha: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QprobePlan {
    pub module_id: u8,
    pub hw_port: u8,
    pub arc_id: u32,
    pub with_hbm: bool,
    pub fence3_lbw64: u64,
    pub mon_row: u32,
    pub drain_mon_row: u32,
    pub wait_sob_id: u32,
    pub out_sob_id: u32,
    pub drain_sob_id: u32,
    pub local_ack_sob_id: u32,
    pub dccm_steps: u32,
    pub hbm_lengths: Vec<u32>,
    pub hbm_fenced_bytes: u32,
    pub hbm_fenced_steps: u32,
    pub wait_hold_ms: u64,
    pub stage_timeout_ms: u64,
    pub arm_timeout_ms: u64,
    pub hard_deadline_ms: u64,
    pub expected_sha256: String,
}

impl QprobePlan {
    pub fn build(cfg: &QprobeConfig) -> Result<Self> {
        // Any u8 module_id is valid (single-card carriers may use module IDs outside 0..7).
        if usize::from(cfg.hw_port) >= n::MAX_PORTS
            || (HLS2_EXTERNAL_MASK & (1u32 << cfg.hw_port)) != 0
        {
            return Err(format!(
                "refusing hw_port {}: must be an internal scale-up port (0..23, not external 8/22/23)",
                cfg.hw_port
            )
            .into());
        }
        if !(1..=WTD_QPROBE_MAX_STEPS).contains(&cfg.dccm_steps) {
            return Err(format!(
                "dccm_steps {} out of range (1..={WTD_QPROBE_MAX_STEPS})",
                cfg.dccm_steps
            )
            .into());
        }
        if cfg.with_hbm {
            if cfg.hbm_lengths.is_empty() {
                return Err("hbm_lengths must be non-empty when --with-hbm is set".into());
            }
            for &len in &cfg.hbm_lengths {
                if !(128..=WTD_QPROBE_MAX_HBM_BYTES).contains(&len) || !len.is_multiple_of(8) {
                    return Err(format!(
                        "invalid Q2 HBM program length {len}: must be 8-byte aligned in 128..={WTD_QPROBE_MAX_HBM_BYTES}"
                    )
                    .into());
                }
            }
            if !(1..=WTD_QPROBE_MAX_STEPS).contains(&cfg.hbm_fenced_steps) {
                return Err(format!(
                    "hbm_fenced_steps {} out of range (1..={WTD_QPROBE_MAX_STEPS})",
                    cfg.hbm_fenced_steps
                )
                .into());
            }
            let min_fenced = cfg.hbm_fenced_steps * 56 + 16;
            if cfg.hbm_fenced_bytes < min_fenced
                || cfg.hbm_fenced_bytes > WTD_QPROBE_MAX_HBM_BYTES
                || !cfg.hbm_fenced_bytes.is_multiple_of(8)
            {
                return Err(format!(
                    "invalid hbm_fenced_bytes {}: must be 8-byte aligned in {min_fenced}..={WTD_QPROBE_MAX_HBM_BYTES}",
                    cfg.hbm_fenced_bytes
                )
                .into());
            }
        }
        if !(1..=500).contains(&cfg.wait_hold_ms) {
            return Err(
                format!("wait_hold_ms {} out of range (1..=500)", cfg.wait_hold_ms).into(),
            );
        }
        if !(100..=3_000).contains(&cfg.timeout_ms) {
            return Err(format!(
                "timeout_ms {} out of range (100..=3000; must stay well below ARC WTD_MAX_TIMEOUT ~5-10s)",
                cfg.timeout_ms
            )
            .into());
        }
        let expected_sha256 = cfg
            .wtd_sha
            .clone()
            .unwrap_or_else(|| NIC_WTD_QPROBE_SHA256.to_owned());
        if expected_sha256.len() != 64 || !expected_sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!(
                "invalid --wtd-sha '{expected_sha256}': expected 64 hex chars"
            )
            .into());
        }

        let fence3_lbw64 = nic_qman_fence3_addr(cfg.hw_port)
            .map_err(|e| format!("nic_qman_fence3_addr({}): {e:?}", cfg.hw_port))?;
        let arm_timeout_ms = cfg.timeout_ms.min(250);
        let hard_deadline_ms = (cfg.timeout_ms.saturating_mul(8)).clamp(5_000, 30_000);
        Ok(Self {
            module_id: cfg.module_id,
            hw_port: cfg.hw_port,
            arc_id: 45 + u32::from(cfg.hw_port),
            with_hbm: cfg.with_hbm,
            fence3_lbw64,
            mon_row: G2CF_MON_BASE + MON_IDX,
            drain_mon_row: G2CF_MON_BASE + MON_DRAIN_IDX,
            wait_sob_id: G2CF_SOB_BASE + SOB_WAIT_IDX,
            out_sob_id: G2CF_SOB_BASE + SOB_OUT_IDX,
            drain_sob_id: G2CF_SOB_BASE + SOB_DRAIN_IDX,
            local_ack_sob_id: G2CF_SOB_BASE + SOB_LOCAL_ACK_IDX,
            dccm_steps: cfg.dccm_steps,
            hbm_lengths: cfg.hbm_lengths.clone(),
            hbm_fenced_bytes: cfg.hbm_fenced_bytes,
            hbm_fenced_steps: cfg.hbm_fenced_steps,
            wait_hold_ms: cfg.wait_hold_ms,
            stage_timeout_ms: cfg.timeout_ms,
            arm_timeout_ms,
            hard_deadline_ms,
            expected_sha256,
        })
    }

    pub fn format_dry_run(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(
            s,
            "DRY-RUN g2cf-net nic-qprobe (no device opened, zero wire traffic)"
        );
        let _ = writeln!(
            s,
            "  Target card   : module {} (--modules {}) | internal scale-up HW port {} (ARC {}, hw_mask={:#010x})",
            self.module_id,
            self.module_id,
            self.hw_port,
            self.arc_id,
            1u32 << self.hw_port
        );
        let _ = writeln!(
            s,
            "  Mode          : {}",
            if self.with_hbm {
                "Q1 + Q2 HBM (--with-hbm enabled)"
            } else {
                "Q1 only (default; pass --with-hbm to enable Q2 CQ4 HBM fetch & timestamp stages)"
            }
        );
        let _ = writeln!(
            s,
            "  Firmware pin  : eng_g2cf_nic_scale_up.bin (G2CF_NET_WTD=1 G2CF_NET_WTD_QPROBE=1, caps=0xc7, sha256={})",
            self.expected_sha256
        );
        let _ = writeln!(
            s,
            "  SM2 resources : wait_sob=SM2[{}] out_sob=SM2[{}] drain_sob=SM2[{}] bind_probe_sob=SM2[{}] q1_mon=SM2_MON[{}] drain_mon=SM2_MON[{}]",
            self.wait_sob_id,
            self.out_sob_id,
            self.drain_sob_id,
            self.local_ack_sob_id,
            self.mon_row,
            self.drain_mon_row
        );
        let _ = writeln!(
            s,
            "  Monitor target: NIC{}_QM{}_CP_FENCE3_RDATA_4 = {:#018x} (payload=1, host configures unarmed)",
            self.hw_port >> 1,
            self.hw_port & 1,
            self.fence3_lbw64
        );
        let _ = writeln!(
            s,
            "  Time limits   : q1_arm_timeout={} ms | stage_timeout={} ms | hard_deadline={} ms | Q1 wait_hold={} ms | ARC timeout_polls={:#x} (~5-10 s)",
            self.arm_timeout_ms,
            self.stage_timeout_ms,
            self.hard_deadline_ms,
            self.wait_hold_ms,
            QPROBE_ARC_TIMEOUT_POLLS
        );
        let _ = writeln!(s, "  Stages:");
        let _ = writeln!(
            s,
            "    Stage 0: Preflight nic-wtd.json + firmware SHA-256 + zero libibverbs/Synapse; open module {} without uverbs/link-up check; auth ARC {} (caps=0xc7) + bind WTD_PROBE",
            self.module_id, self.arc_id
        );
        let _ = writeln!(
            s,
            "    Stage 1 (Q1 single): Host configures SM2_MON[{}] unarmed; NIC QMAN executes DCCM MSG_LONG(MON_ARM) -> FENCE(CP_FENCE3) -> MSG_LONG(SM2[{}]+=1) -> marker.",
            self.mon_row, self.out_sob_id
        );
        let _ = writeln!(
            s,
            "             Proves MON_STATUS becomes {:#x} and SM2[{}] stays 0 for {} ms before host raises SM2[{}]+=1.",
            expected_armed_mon_status(SOB_WAIT_IDX),
            self.out_sob_id,
            self.wait_hold_ms,
            self.wait_sob_id
        );
        let _ = writeln!(
            s,
            "    Stage 2 (Q1 chain):  1 ARC_CQ DCCM launch of {} chained self-arming monitor+fence steps ({} B); host pulses SM2[{}] step-by-step verifying monotonic SM2[{}].",
            self.dccm_steps,
            (self.dccm_steps * 10 + 4) * 4,
            self.wait_sob_id,
            self.out_sob_id
        );
        if self.with_hbm {
            let _ = writeln!(
                s,
                "    Stage 3 (Q2 HBM):    CQ4 fetch from global_hbm (>=128 MiB guard) across lengths {:?} B; 3 SOB checkpoints + 50 MHz card timestamps + final SWTC=1.",
                self.hbm_lengths
            );
            let _ = writeln!(
                s,
                "    Stage 4 (Q1+Q2):     {} B HBM program on CQ4 with {} fenced self-arming steps + per-step 50 MHz card timestamps + final SWTC=1.",
                self.hbm_fenced_bytes, self.hbm_fenced_steps
            );
        } else {
            let _ = writeln!(
                s,
                "    Stages 3-4 (Q2 HBM): SKIPPED (default Q1-only mode; pass --with-hbm to enable)."
            );
        }
        let _ = writeln!(
            s,
            "    Stage 5 (Cleanup):   Unconditional drain via proven host-armed SM2_MON[{}] -> CP_FENCE3 (even on Q1=NO, ARC fault, or stop signal), check out_sob + DCCM marker, audit all 24 monitors == 0x0, 24-port sysfs check.",
            self.drain_mon_row
        );
        let _ = writeln!(
            s,
            "  Exit codes    : 0=YES | 1=CLI error | 2=NO (drained) | 3=INCONCLUSIVE (drained) | 4=NOT_DRAINED"
        );
        let _ = writeln!(
            s,
            "  Safety rules  : zero wire traffic, zero uverbs/QPs, zero protected-reg probes, zero unmapped-HBM probes, zero SerDes/PHY/MAC/FEC writes."
        );
        s
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrainStatus {
    Idle,
    Drained,
    NotDrained,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DrainReport {
    pub status: DrainStatus,
    pub out_sob: u32,
    pub expected_steps: u32,
    pub local_slot: u32,
    pub expected_marker: u32,
    pub wait_sob_releases: u32,
    pub host_arm_releases: u32,
    pub arc_fault: u32,
    pub detail: String,
}

impl DrainReport {
    pub fn idle() -> Self {
        Self {
            status: DrainStatus::Idle,
            out_sob: 0,
            expected_steps: 0,
            local_slot: 0,
            expected_marker: 0,
            wait_sob_releases: 0,
            host_arm_releases: 0,
            arc_fault: 0,
            detail: "no parked probe steps".to_owned(),
        }
    }

    pub fn format_line(&self) -> String {
        let tag = match self.status {
            DrainStatus::Idle => "IDLE",
            DrainStatus::Drained => "DRAINED",
            DrainStatus::NotDrained => "NOT_DRAINED",
        };
        format!(
            "DRAIN status={tag} steps={}/{} marker={}/{} wait_sob_releases={} host_arm_releases={} arc_fault={} ({})",
            self.out_sob,
            self.expected_steps,
            self.local_slot,
            self.expected_marker,
            self.wait_sob_releases,
            self.host_arm_releases,
            self.arc_fault,
            self.detail
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QprobeVerdict {
    Yes {
        q2_tested: bool,
        max_hbm_bytes: u32,
    },
    No {
        q1_ok: bool,
        q2_tested: bool,
        reason: String,
    },
    Inconclusive {
        reason: String,
    },
    NotDrained {
        base: String,
        detail: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QprobeOutcome {
    pub verdict: QprobeVerdict,
    pub drain: DrainReport,
}

impl QprobeOutcome {
    pub fn exit_code(&self) -> u8 {
        match self.verdict {
            QprobeVerdict::Yes { .. } => EXIT_YES,
            QprobeVerdict::No { .. } => EXIT_NO,
            QprobeVerdict::Inconclusive { .. } => EXIT_INCONCLUSIVE,
            QprobeVerdict::NotDrained { .. } => EXIT_NOT_DRAINED,
        }
    }

    pub fn format_verdict_line(&self) -> String {
        match &self.verdict {
            QprobeVerdict::Yes {
                q2_tested: false, ..
            } => "VERDICT Q1=YES (Q2 skipped; pass --with-hbm to test CQ4 HBM fetch)".to_owned(),
            QprobeVerdict::Yes {
                q2_tested: true,
                max_hbm_bytes,
            } => format!("VERDICT Q1=YES Q2=YES (CQ4 HBM up to {max_hbm_bytes} B)"),
            QprobeVerdict::No {
                q1_ok: false,
                reason,
                ..
            } => format!("VERDICT Q1=NO: {reason}"),
            QprobeVerdict::No {
                q1_ok: true,
                reason,
                ..
            } => format!("VERDICT Q1=YES Q2=NO: {reason}"),
            QprobeVerdict::Inconclusive { reason } => {
                format!("VERDICT INCONCLUSIVE: {reason}")
            }
            QprobeVerdict::NotDrained { base, detail } => {
                format!("VERDICT NOT_DRAINED (base={base}): {detail}")
            }
        }
    }
}

// ---------- HBM QMAN Program Builders & Strict Packet Auditor (Stage 3/4, --with-hbm) ----------

fn push_nop(out: &mut Vec<u32>) {
    out.push(PKT_NOP_W0);
    out.push(PKT_NOP_CTL);
}

fn push_msg_long(out: &mut Vec<u32>, value: u32, ctl: u32, addr_lo: u32, addr_hi: u32) {
    out.push(value);
    out.push(ctl);
    out.push(addr_lo);
    out.push(addr_hi);
}

fn push_fence3(out: &mut Vec<u32>) {
    out.push(PKT_FENCE3_W0);
    out.push(PKT_FENCE3_CTL);
}

/// Build an audited `Q2` HBM length-sweep program (`total_bytes` in `128..=262_144`,
/// 8-byte aligned) executed by NIC QMAN `CQ4`.
pub fn build_hbm_sweep_program(
    total_bytes: u32,
    out_sob_lbw: u32,
    ts_va: u64,
    marker: u32,
) -> Result<Vec<u32>> {
    if !(128..=WTD_QPROBE_MAX_HBM_BYTES).contains(&total_bytes) || !total_bytes.is_multiple_of(8) {
        return Err(format!("invalid Q2 HBM sweep length {total_bytes}").into());
    }
    if !safe_hbm_pool(ts_va as u32, (ts_va >> 32) as u32, 16) || !ts_va.is_multiple_of(8) {
        return Err(format!("unsafe timestamp VA {ts_va:#x}").into());
    }
    if marker == 0 || marker == WTD_PROBE {
        return Err(format!("invalid completion marker {marker:#x}").into());
    }
    let nop_bytes = total_bytes - 96;
    let total_nops = (nop_bytes / 8) as usize;
    let first_half = total_nops / 2;
    let second_half = total_nops - first_half;

    let mut out = Vec::with_capacity((total_bytes / 4) as usize);
    push_msg_long(
        &mut out,
        0,
        PKT_TS_MB_CTL,
        ts_va as u32,
        (ts_va >> 32) as u32,
    );
    push_msg_long(
        &mut out,
        SOB_ADD_ONE,
        PKT_MSG_LONG_EB_MB_CTL,
        out_sob_lbw,
        LBW_HI32,
    );
    for _ in 0..first_half {
        push_nop(&mut out);
    }
    push_msg_long(
        &mut out,
        SOB_ADD_ONE,
        PKT_MSG_LONG_EB_MB_CTL,
        out_sob_lbw,
        LBW_HI32,
    );
    for _ in 0..second_half {
        push_nop(&mut out);
    }
    push_msg_long(
        &mut out,
        SOB_ADD_ONE,
        PKT_MSG_LONG_EB_MB_CTL,
        out_sob_lbw,
        LBW_HI32,
    );
    let ts_end = ts_va + 8;
    push_msg_long(
        &mut out,
        0,
        PKT_TS_EB_MB_CTL,
        ts_end as u32,
        (ts_end >> 32) as u32,
    );
    push_msg_long(
        &mut out,
        marker,
        PKT_MSG_LONG_EB_MB_SWTC_CTL,
        DCCM_MARKER_LO,
        LBW_HI32,
    );
    debug_assert_eq!(out.len() * 4, total_bytes as usize);
    Ok(out)
}

/// Build an audited `Q1 + Q2` combined HBM program (`total_bytes` 8-byte aligned)
/// containing `steps` self-arming SM2 monitor + `CP_FENCE3` + timestamp + SOB
/// steps spread evenly across `total_bytes`, ending with `SWTC=1` marker.
pub fn build_hbm_fenced_program(
    total_bytes: u32,
    steps: u32,
    wait_sob_lbw: u32,
    mon_row: u32,
    out_sob_lbw: u32,
    ts_va: u64,
    marker: u32,
) -> Result<Vec<u32>> {
    if !(1..=WTD_QPROBE_MAX_STEPS).contains(&steps) {
        return Err(format!("invalid Q1+Q2 steps {steps}").into());
    }
    let min_bytes = steps * 56 + 16;
    if total_bytes < min_bytes
        || total_bytes > WTD_QPROBE_MAX_HBM_BYTES
        || !total_bytes.is_multiple_of(8)
    {
        return Err(format!("invalid Q1+Q2 HBM bytes {total_bytes} (min {min_bytes})").into());
    }
    if !(WTD_QPROBE_MON_BASE..WTD_QPROBE_MON_BASE + WTD_QPROBE_MON_COUNT).contains(&mon_row) {
        return Err(format!("monitor row {mon_row} outside private pool").into());
    }
    if wait_sob_lbw < WTD_QPROBE_SM2_BASE
        || wait_sob_lbw - WTD_QPROBE_SM2_BASE >= 2048 * 4
        || wait_sob_lbw == out_sob_lbw
    {
        return Err(format!("invalid wait_sob_lbw {wait_sob_lbw:#x}").into());
    }
    if !safe_hbm_pool(ts_va as u32, (ts_va >> 32) as u32, steps * 8) || !ts_va.is_multiple_of(8) {
        return Err(format!("unsafe timestamp buffer {ts_va:#x}").into());
    }

    let wait_id = (wait_sob_lbw - WTD_QPROBE_SM2_BASE) >> 2;
    let mask = 0xffu32 ^ (1u32 << (wait_id & 7));
    let arm_base = ((wait_id >> 3) & 0xff) | (mask << 8);
    let mon_arm_lo = WTD_QPROBE_SM2_MON_ARM + (mon_row << 2);

    let total_nops = ((total_bytes - min_bytes) / 8) as usize;
    let nops_per_gap = total_nops / (steps as usize);
    let mut rem_nops = total_nops % (steps as usize);

    let mut out = Vec::with_capacity((total_bytes / 4) as usize);
    for s in 0..steps {
        push_msg_long(
            &mut out,
            arm_base | ((s + 1) << 17),
            PKT_MSG_LONG_MB_CTL,
            mon_arm_lo,
            LBW_HI32,
        );
        push_fence3(&mut out);
        let slot_va = ts_va + u64::from(s) * 8;
        push_msg_long(
            &mut out,
            0,
            PKT_TS_MB_CTL,
            slot_va as u32,
            (slot_va >> 32) as u32,
        );
        push_msg_long(
            &mut out,
            SOB_ADD_ONE,
            PKT_MSG_LONG_EB_MB_CTL,
            out_sob_lbw,
            LBW_HI32,
        );
        let extra = if rem_nops > 0 {
            rem_nops -= 1;
            1
        } else {
            0
        };
        for _ in 0..(nops_per_gap + extra) {
            push_nop(&mut out);
        }
    }
    push_msg_long(
        &mut out,
        marker,
        PKT_MSG_LONG_EB_MB_SWTC_CTL,
        DCCM_MARKER_LO,
        LBW_HI32,
    );
    debug_assert_eq!(out.len() * 4, total_bytes as usize);
    Ok(out)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HbmProgramAudit {
    pub total_bytes: usize,
    pub nops: usize,
    pub fences: usize,
    pub mon_arms: usize,
    pub sob_incs: usize,
    pub timestamps: usize,
}

/// Strictly audit every word of a `Q2` HBM QMAN program BEFORE uploading it to
/// the card. Refuses any opcode or destination outside the strict allowlist.
pub fn audit_qprobe_hbm_program(
    words: &[u32],
    ts_pool_va: u64,
    ts_pool_bytes: u32,
    wait_sob_lbw: u32,
    out_sob_lbw: u32,
    allowed_mon_row: Option<u32>,
    expected_marker: u32,
) -> Result<HbmProgramAudit> {
    if words.len() < 8 || !words.len().is_multiple_of(2) {
        return Err(format!("HBM program word count {} invalid", words.len()).into());
    }
    let expected_mon_lo = allowed_mon_row.map(|row| WTD_QPROBE_SM2_MON_ARM + (row << 2));
    let mut i = 0usize;
    let mut nops = 0usize;
    let mut fences = 0usize;
    let mut mon_arms = 0usize;
    let mut sob_incs = 0usize;
    let mut timestamps = 0usize;
    let mut saw_final_marker = false;

    while i < words.len() {
        let w0 = words[i];
        let ctl = words[i + 1];
        let opcode = (ctl >> 24) & 0x1f;
        let swtc = (ctl >> 30) & 1;
        match opcode {
            0x0a => {
                if w0 != 0 || ctl != PKT_NOP_CTL {
                    return Err(format!("audit: unexpected NOP at word {i}: {w0:#x} {ctl:#x}").into());
                }
                nops += 1;
                i += 2;
            }
            0x08 => {
                if w0 != PKT_FENCE3_W0 || ctl != PKT_FENCE3_CTL {
                    return Err(
                        format!("audit: unexpected FENCE at word {i}: {w0:#x} {ctl:#x}").into(),
                    );
                }
                fences += 1;
                i += 2;
            }
            0x03 => {
                if i + 4 > words.len() {
                    return Err(format!("audit: truncated MSG_LONG at word {i}").into());
                }
                let addr_lo = words[i + 2];
                let addr_hi = words[i + 3];
                let addr64 = (u64::from(addr_hi) << 32) | u64::from(addr_lo);
                let op = (ctl >> 20) & 3;
                let is_last = i + 4 == words.len();
                if op == 1 {
                    if swtc != 0 || (ctl != PKT_TS_MB_CTL && ctl != PKT_TS_EB_MB_CTL) || w0 != 0 {
                        return Err(format!(
                            "audit: bad timestamp MSG_LONG at word {i}: {w0:#x} {ctl:#x}"
                        )
                        .into());
                    }
                    if !addr64.is_multiple_of(8)
                        || addr64 < ts_pool_va
                        || addr64 + 8 > ts_pool_va + u64::from(ts_pool_bytes)
                        || !safe_hbm_pool(addr_lo & !15u32, addr_hi, 16)
                    {
                        return Err(format!(
                            "audit: timestamp addr {addr64:#x} outside safe ts_pool at word {i}"
                        )
                        .into());
                    }
                    timestamps += 1;
                } else if op == 0 {
                    if addr_hi != LBW_HI32 {
                        return Err(format!(
                            "audit: MSG_LONG addr_hi {addr_hi:#x} != LBW_HI32 at word {i}"
                        )
                        .into());
                    }
                    if is_last {
                        if addr_lo != DCCM_MARKER_LO
                            || ctl != PKT_MSG_LONG_EB_MB_SWTC_CTL
                            || w0 != expected_marker
                        {
                            return Err(format!(
                                "audit: final packet must be SWTC=1 DCCM marker ({expected_marker:#x}), got lo={addr_lo:#x} ctl={ctl:#x} w0={w0:#x}"
                            )
                            .into());
                        }
                        saw_final_marker = true;
                    } else {
                        if swtc != 0 {
                            return Err(
                                format!("audit: premature SWTC=1 at word {i}").into(),
                            );
                        }
                        if addr_lo == out_sob_lbw {
                            if w0 != SOB_ADD_ONE || ctl != PKT_MSG_LONG_EB_MB_CTL {
                                return Err(format!(
                                    "audit: bad out_sob write at word {i}: w0={w0:#x} ctl={ctl:#x}"
                                )
                                .into());
                            }
                            sob_incs += 1;
                        } else if Some(addr_lo) == expected_mon_lo {
                            let wait_id = (wait_sob_lbw - WTD_QPROBE_SM2_BASE) >> 2;
                            let expect_low =
                                ((wait_id >> 3) & 0xff) | ((0xffu32 ^ (1u32 << (wait_id & 7))) << 8);
                            if (w0 & 0x1ffff) != expect_low
                                || (w0 >> 17) == 0
                                || ctl != PKT_MSG_LONG_MB_CTL
                            {
                                return Err(format!(
                                    "audit: bad monitor-arm packet at word {i}: w0={w0:#x} ctl={ctl:#x}"
                                )
                                .into());
                            }
                            mon_arms += 1;
                        } else {
                            return Err(format!(
                                "audit: forbidden LBW destination {addr_lo:#x} at word {i}"
                            )
                            .into());
                        }
                    }
                } else {
                    return Err(format!("audit: disallowed MSG_LONG op={op} at word {i}").into());
                }
                i += 4;
            }
            other => {
                return Err(format!("audit: forbidden QMAN opcode {other:#x} at word {i}").into());
            }
        }
    }
    if !saw_final_marker {
        return Err("audit: missing final SWTC=1 DCCM completion marker".into());
    }
    Ok(HbmProgramAudit {
        total_bytes: words.len() * 4,
        nops,
        fences,
        mon_arms,
        sob_incs,
        timestamps,
    })
}

// ---------- Card Hardware Abstraction (Live + Fake-Card Unit Tests, B6) ----------

pub trait QprobeCard {
    fn hbm_va(&self) -> u64;
    fn hbm_bytes(&self) -> u32;
    fn sob_lbw(&self, sob_idx: u32) -> Result<u32>;
    fn read_sob(&self, sob_idx: u32) -> Result<u32>;
    fn write_sob(&mut self, sob_idx: u32, val: u32) -> Result<()>;
    fn clear_sob(&mut self, sob_idx: u32) -> Result<()>;
    fn clear_all_sobs(&mut self) -> Result<()>;
    fn read_mon_status(&self, mon_idx: u32) -> Result<u32>;
    fn configure_monitor_unarmed(&mut self, cfg: MonitorArmConfig) -> Result<u32>;
    fn arm_monitor(&mut self, cfg: MonitorArmConfig) -> Result<()>;
    fn retire_armed_monitors(&mut self) -> Result<usize>;
    fn audit_monitors_idle(&self) -> Result<()>;
    fn read_ctrl(&self) -> n::Ctrl;
    fn read_ctrl_fault(&self) -> u32;
    fn read_wtd_ctrl(&self) -> WtdCtrl;
    fn read_wtd_complete(&self) -> u32;
    fn read_local_slot(&self) -> u32;
    fn write_owner(&mut self, owner: n::Owner);
    fn write_wtd_lease(&mut self, lease: WtdLease);
    fn write_mode(&mut self, mode: u32);
    fn publish_bind(&mut self, cookie: u32);
    fn write_wtd_cmd(&mut self, cmd: WtdCmd);
    fn publish_wtd_arm(&mut self, seq: u32);
    fn upload(&mut self, device_va: u64, data: &[u8]) -> Result<()>;
    fn download(&mut self, device_va: u64, bytes: usize) -> Result<Vec<u8>>;
    fn is_stopped(&self) -> bool;
    /// Advance poll tick / sleep. Fake card implements instant simulated ticks so
    /// timeout and hold tests finish in milliseconds offline.
    fn poll_sleep(&mut self, dur: Duration);
}

struct LiveQprobeCard {
    card: LocalNicCard,
    hw_port: u8,
}

impl QprobeCard for LiveQprobeCard {
    fn hbm_va(&self) -> u64 {
        self.card.hbm_va
    }
    fn hbm_bytes(&self) -> u32 {
        self.card.hbm_bytes
    }
    fn sob_lbw(&self, sob_idx: u32) -> Result<u32> {
        self.card.sob_lbw(sob_idx)
    }
    fn read_sob(&self, sob_idx: u32) -> Result<u32> {
        self.card.read_sob(sob_idx)
    }
    fn write_sob(&mut self, sob_idx: u32, val: u32) -> Result<()> {
        self.card.write_sob(sob_idx, val)
    }
    fn clear_sob(&mut self, sob_idx: u32) -> Result<()> {
        self.card.clear_sob(sob_idx)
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
    fn audit_monitors_idle(&self) -> Result<()> {
        let _ = self.card.audit_monitors_idle()?;
        Ok(())
    }
    fn read_ctrl(&self) -> n::Ctrl {
        self.card.nic_dccms.get(&self.hw_port).unwrap().read_ctrl()
    }
    fn read_ctrl_fault(&self) -> u32 {
        self.card
            .nic_dccms
            .get(&self.hw_port)
            .unwrap()
            .read_ctrl_fault()
    }
    fn read_wtd_ctrl(&self) -> WtdCtrl {
        self.card
            .nic_dccms
            .get(&self.hw_port)
            .unwrap()
            .read_wtd_ctrl()
    }
    fn read_wtd_complete(&self) -> u32 {
        self.card
            .nic_dccms
            .get(&self.hw_port)
            .unwrap()
            .read_wtd_complete()
    }
    fn read_local_slot(&self) -> u32 {
        self.card
            .nic_dccms
            .get(&self.hw_port)
            .unwrap()
            .read_local_slot()
    }
    fn write_owner(&mut self, owner: n::Owner) {
        self.card
            .nic_dccms
            .get(&self.hw_port)
            .unwrap()
            .write_owner(owner);
    }
    fn write_wtd_lease(&mut self, lease: WtdLease) {
        self.card
            .nic_dccms
            .get(&self.hw_port)
            .unwrap()
            .write_wtd_lease(lease);
    }
    fn write_mode(&mut self, mode: u32) {
        self.card
            .nic_dccms
            .get(&self.hw_port)
            .unwrap()
            .write_mode(mode);
    }
    fn publish_bind(&mut self, cookie: u32) {
        self.card
            .nic_dccms
            .get(&self.hw_port)
            .unwrap()
            .publish_bind(cookie);
    }
    fn write_wtd_cmd(&mut self, cmd: WtdCmd) {
        self.card
            .nic_dccms
            .get(&self.hw_port)
            .unwrap()
            .write_wtd_cmd(cmd);
    }
    fn publish_wtd_arm(&mut self, seq: u32) {
        self.card
            .nic_dccms
            .get(&self.hw_port)
            .unwrap()
            .publish_wtd_arm(seq);
    }
    fn upload(&mut self, device_va: u64, data: &[u8]) -> Result<()> {
        self.card.upload(device_va, data)
    }
    fn download(&mut self, device_va: u64, bytes: usize) -> Result<Vec<u8>> {
        self.card.download(device_va, bytes)
    }
    fn is_stopped(&self) -> bool {
        check_not_stopped().is_err()
    }
    fn poll_sleep(&mut self, dur: Duration) {
        if dur.is_zero() {
            std::hint::spin_loop();
        } else {
            std::thread::sleep(dur);
        }
    }
}

// ---------- Core Q1 Wait Proof & Stage Failure Classification ----------

#[derive(Clone, Debug)]
enum StageError {
    /// Clean hardware answer (`Q1=NO` or `Q2=NO`): exit code `2` if drained cleanly.
    HardwareNo { q1_ok: bool, reason: String },
    /// Open/auth/ARC-fault/stop/unexpected failure: exit code `3` if drained cleanly.
    Inconclusive(String),
}

fn check_active(card: &impl QprobeCard, deadline: Instant, stage: &str) -> std::result::Result<(), StageError> {
    if card.is_stopped() {
        return Err(StageError::Inconclusive(format!(
            "stop signal received during {stage}"
        )));
    }
    if Instant::now() >= deadline {
        return Err(StageError::Inconclusive(format!(
            "hard experiment deadline exceeded during {stage}"
        )));
    }
    Ok(())
}

struct Q1StepSpec<'a> {
    expected_before: u32,
    expected_armed_status: u32,
    hold_checks: u32,
    arm_timeout: Duration,
    release_timeout: Duration,
    hard_deadline: Instant,
    stage: &'a str,
}

/// Core Q1 wait-proof state machine for one step.
///
/// Classifies every failure cleanly:
/// - ARC fault or stop signal -> `StageError::Inconclusive`
/// - Monitor never arms within `arm_timeout`, premature `out_sob` rise before
///   `wait_sob` pulse, or `out_sob` fails to advance after pulsing `wait_sob`
///   -> `StageError::HardwareNo { q1_ok: false, .. }` (`Q1=NO`, exit `2` once drained!).
fn verify_q1_step(
    card: &mut impl QprobeCard,
    spec: &Q1StepSpec<'_>,
) -> std::result::Result<Duration, StageError> {
    let Q1StepSpec {
        expected_before,
        expected_armed_status,
        hold_checks,
        arm_timeout,
        release_timeout,
        hard_deadline,
        stage,
    } = *spec;
    // 1. Wait for NIC QMAN MSG_LONG(MON_ARM) -> MON_STATUS == expected_armed_status.
    let arm_start = Instant::now();
    let mut armed = false;
    let mut arm_polls = 0u32;
    loop {
        check_active(card, hard_deadline, stage)?;
        let f = card.read_ctrl_fault();
        if f != 0 {
            return Err(StageError::Inconclusive(format!(
                "NIC ARC fault={f} during {stage} while waiting for Q1 monitor arm"
            )));
        }
        let out = card
            .read_sob(SOB_OUT_IDX)
            .map_err(|e| StageError::Inconclusive(e.to_string()))?
            & 0x7fff;
        if out != expected_before {
            return Err(StageError::HardwareNo {
                q1_ok: false,
                reason: format!(
                    "wait proof failed during {stage}: out_sob rose to {out} (expected {expected_before}) BEFORE wait_sob was raised"
                ),
            });
        }
        let st = card
            .read_mon_status(MON_IDX)
            .map_err(|e| StageError::Inconclusive(e.to_string()))?;
        if without_prot(st) == expected_armed_status {
            armed = true;
            break;
        }
        if arm_start.elapsed() >= arm_timeout || arm_polls >= 5000 {
            break;
        }
        arm_polls += 1;
        card.poll_sleep(Duration::from_micros(50));
    }
    if !armed {
        let got = card
            .read_mon_status(MON_IDX)
            .map_err(|e| StageError::Inconclusive(e.to_string()))?;
        return Err(StageError::HardwareNo {
            q1_ok: false,
            reason: format!(
                "NIC QMAN did not arm SM2 monitor during {stage} (MON_STATUS={got:#x}, expected {expected_armed_status:#x})"
            ),
        });
    }

    // 2. Hold while wait_sob stays 0: prove NIC QMAN remains stalled on CP_FENCE3.
    for _ in 0..hold_checks {
        check_active(card, hard_deadline, stage)?;
        card.poll_sleep(Duration::from_millis(2));
        let f = card.read_ctrl_fault();
        if f != 0 {
            return Err(StageError::Inconclusive(format!(
                "NIC ARC fault={f} during {stage} wait-proof hold"
            )));
        }
        let st = card
            .read_mon_status(MON_IDX)
            .map_err(|e| StageError::Inconclusive(e.to_string()))?;
        if without_prot(st) != expected_armed_status {
            return Err(StageError::HardwareNo {
                q1_ok: false,
                reason: format!(
                    "wait proof failed during {stage}: MON_STATUS changed to {st:#x} during hold (expected {expected_armed_status:#x})"
                ),
            });
        }
        let out = card
            .read_sob(SOB_OUT_IDX)
            .map_err(|e| StageError::Inconclusive(e.to_string()))?
            & 0x7fff;
        if out != expected_before {
            return Err(StageError::HardwareNo {
                q1_ok: false,
                reason: format!(
                    "wait proof failed during {stage}: out_sob rose to {out} during hold (expected {expected_before})"
                ),
            });
        }
    }

    // 3. Raise wait_sob and verify out_sob advances by exactly +1.
    let t0 = Instant::now();
    card.write_sob(SOB_WAIT_IDX, SOB_ADD_ONE)
        .map_err(|e| StageError::Inconclusive(e.to_string()))?;
    let target = expected_before + 1;
    let mut wait_polls = 0u32;
    loop {
        check_active(card, hard_deadline, stage)?;
        let out = card
            .read_sob(SOB_OUT_IDX)
            .map_err(|e| StageError::Inconclusive(e.to_string()))?
            & 0x7fff;
        if out >= target {
            if out != target {
                return Err(StageError::HardwareNo {
                    q1_ok: false,
                    reason: format!(
                        "during {stage}: expected out_sob == {target}, got {out}"
                    ),
                });
            }
            return Ok(t0.elapsed());
        }
        let f = card.read_ctrl_fault();
        if f != 0 {
            return Err(StageError::Inconclusive(format!(
                "NIC ARC fault={f} during {stage} while awaiting CP_FENCE3 release"
            )));
        }
        if t0.elapsed() >= release_timeout || wait_polls >= 5000 {
            let st = card.read_mon_status(MON_IDX).unwrap_or(0xffff_ffff);
            return Err(StageError::HardwareNo {
                q1_ok: false,
                reason: format!(
                    "SM2 monitor armed ({expected_armed_status:#x}) during {stage}, host pulsed wait_sob, but CP_FENCE3 did not release (out_sob={out}, expected {target}, post_MON_STATUS={st:#x})"
                ),
            });
        }
        wait_polls += 1;
        // Read back to back at first so the reported time is not the sleep interval.
        if wait_polls > 200 {
            card.poll_sleep(Duration::from_micros(50));
        }
    }
}

fn poll_ctrl_card(
    card: &mut impl QprobeCard,
    timeout: Duration,
    hard_deadline: Instant,
    stage: &str,
    pred: impl Fn(&n::Ctrl) -> bool,
) -> std::result::Result<n::Ctrl, StageError> {
    let start = Instant::now();
    let mut polls = 0u32;
    loop {
        check_active(card, hard_deadline, stage)?;
        let c = card.read_ctrl();
        if pred(&c) {
            return Ok(c);
        }
        if start.elapsed() >= timeout || polls >= 50_000 {
            return Err(StageError::Inconclusive(format!(
                "NIC ARC ctrl timeout during {stage}: {c:x?}"
            )));
        }
        polls += 1;
        card.poll_sleep(Duration::from_micros(20));
    }
}

fn poll_complete_card(
    card: &mut impl QprobeCard,
    expected_seq: u32,
    timeout: Duration,
    hard_deadline: Instant,
    stage: &str,
) -> std::result::Result<WtdCtrl, StageError> {
    let start = Instant::now();
    let mut polls = 0u32;
    loop {
        check_active(card, hard_deadline, stage)?;
        let done = card.read_wtd_complete();
        let fault = card.read_ctrl_fault();
        if fault != 0 {
            let c = card.read_ctrl();
            let w = card.read_wtd_ctrl();
            return Err(StageError::Inconclusive(format!(
                "NIC ARC fault={fault} during {stage}: ctrl={c:x?} wtd={w:x?}"
            )));
        }
        if done >= expected_seq {
            return Ok(card.read_wtd_ctrl());
        }
        if start.elapsed() >= timeout || polls >= 50_000 {
            let c = card.read_ctrl();
            let w = card.read_wtd_ctrl();
            return Err(StageError::Inconclusive(format!(
                "NIC ARC timeout during {stage} (want seq={expected_seq}, complete={done}): ctrl={c:x?} wtd={w:x?}"
            )));
        }
        polls += 1;
        card.poll_sleep(Duration::from_micros(20));
    }
}

// ---------- Unconditional Host-Armed Fallback Drain (B1, B2, B3) ----------

#[derive(Clone, Copy, Debug)]
struct ParkedProbe {
    expected_steps: u32,
    expected_seq: u32,
    expected_marker: u32,
}

/// Monitor status without the `PROT` attribute; every other bit must still match exactly.
const fn without_prot(status: u32) -> u32 {
    status & !MON_STATUS_PROT
}

/// Unconditionally drain any parked `QPROBE` `CP_FENCE3` steps before closing
/// the card:
/// - **Ignores `ctrl.fault != 0` and stop signals** (B2, B6): even if the NIC
///   ARC already faulted or `SIGINT` fired mid-chain, the NIC QMAN itself still
///   responds to `CP_FENCE3` releases and writes `out_sob` + `WTD_LOCAL_SLOT`.
/// - **Proven host-armed monitor fallback** (B1): when `MON_STATUS(MON_IDX)` is
///   `0` (e.g. `Q1 = NO`) or pulsing `SOB_WAIT_IDX` produced no progress, arms
///   separate private monitor row `MON_DRAIN_IDX` (`641`) via proven
///   `Sm2Bank::arm_monitor` targeting `plan.fence3_lbw64` (`payload = 1`) and
///   pulses `SOB_DRAIN_IDX` (`514`), checking progress on both `out_sob` and
///   `WTD_LOCAL_SLOT == expected_marker`.
/// - **Explicit outcome** (B3): returns `DrainStatus::Drained` iff BOTH
///   `out_sob >= expected_steps` AND `WTD_LOCAL_SLOT == expected_marker` are
///   confirmed; otherwise returns `DrainStatus::NotDrained` (exit code `4`).
fn drain_parked_qprobe(
    card: &mut impl QprobeCard,
    plan: &QprobePlan,
    parked: ParkedProbe,
) -> DrainReport {
    let drain_deadline = Instant::now() + Duration::from_secs(3);
    let mut wait_sob_releases = 0u32;
    let mut host_arm_releases = 0u32;
    let mut drain_sob_target = 0u32;
    let _ = card.clear_sob(SOB_DRAIN_IDX);

    let mut stalled_host_attempts = 0u32;
    let max_iters = parked.expected_steps.saturating_add(4);

    for _ in 0..max_iters {
        let out_before = card.read_sob(SOB_OUT_IDX).unwrap_or(0) & 0x7fff;
        let slot_before = card.read_local_slot();
        if out_before >= parked.expected_steps && slot_before == parked.expected_marker {
            break;
        }
        if Instant::now() >= drain_deadline {
            break;
        }

        let mon_st = card.read_mon_status(MON_IDX).unwrap_or(0);
        let mut made_progress = false;

        // Path A: If Q1 monitor row 640 is currently armed (e.g. Q1=YES aborted
        // mid-chain), try releasing via SOB_WAIT_IDX first so row 640 disarms cleanly.
        if mon_st != 0 {
            wait_sob_releases += 1;
            let _ = card.write_sob(SOB_WAIT_IDX, SOB_ADD_ONE);
            for _ in 0..40 {
                card.poll_sleep(Duration::from_millis(1));
                let out_now = card.read_sob(SOB_OUT_IDX).unwrap_or(0) & 0x7fff;
                let slot_now = card.read_local_slot();
                if out_now > out_before || slot_now == parked.expected_marker {
                    made_progress = true;
                    break;
                }
                if card.read_mon_status(MON_IDX).unwrap_or(0) == 0 {
                    // Monitor fired/cleared without releasing the fence -> fall through to Path B.
                    break;
                }
            }
            if made_progress {
                stalled_host_attempts = 0;
                continue;
            }
            // Still armed or didn't advance: silently retire row 640 before Path B.
            let _ = card.retire_armed_monitors();
        }

        // Path B (B1): Proven host-armed monitor on dedicated row MON_DRAIN_IDX (641)
        // targeting NIC<m>_QM<p>_CP_FENCE3_RDATA_4 directly with payload = 1.
        drain_sob_target += 1;
        let drain_cfg = MonitorArmConfig {
            mon_idx: MON_DRAIN_IDX,
            sob_idx: SOB_DRAIN_IDX,
            target: drain_sob_target,
            dst_lbw64: plan.fence3_lbw64,
            payload_data: 1,
            retire_by_firing: false,
        };
        if let Err(e) = card.arm_monitor(drain_cfg) {
            let out_now = card.read_sob(SOB_OUT_IDX).unwrap_or(0) & 0x7fff;
            let slot_now = card.read_local_slot();
            return DrainReport {
                status: DrainStatus::NotDrained,
                out_sob: out_now,
                expected_steps: parked.expected_steps,
                local_slot: slot_now,
                expected_marker: parked.expected_marker,
                wait_sob_releases,
                host_arm_releases,
                arc_fault: card.read_ctrl_fault(),
                detail: format!("host-armed drain monitor failed: {e}"),
            };
        }
        host_arm_releases += 1;
        let _ = card.write_sob(SOB_DRAIN_IDX, SOB_ADD_ONE);
        for _ in 0..50 {
            card.poll_sleep(Duration::from_millis(1));
            let out_now = card.read_sob(SOB_OUT_IDX).unwrap_or(0) & 0x7fff;
            let slot_now = card.read_local_slot();
            if out_now > out_before || slot_now == parked.expected_marker {
                made_progress = true;
                break;
            }
        }
        if made_progress {
            stalled_host_attempts = 0;
        } else {
            stalled_host_attempts += 1;
            if stalled_host_attempts >= 2 {
                break;
            }
        }
    }

    // Give a non-faulted ARC a brief moment to observe the landed DCCM marker.
    let mut out_final = card.read_sob(SOB_OUT_IDX).unwrap_or(0) & 0x7fff;
    let mut slot_final = card.read_local_slot();
    if out_final >= parked.expected_steps && slot_final == parked.expected_marker {
        for _ in 0..20 {
            if card.read_ctrl_fault() != 0 || card.read_wtd_complete() >= parked.expected_seq {
                break;
            }
            card.poll_sleep(Duration::from_millis(1));
        }
    } else {
        // Final re-read in case the marker landed right on the last tick.
        out_final = card.read_sob(SOB_OUT_IDX).unwrap_or(0) & 0x7fff;
        slot_final = card.read_local_slot();
    }

    let arc_fault = card.read_ctrl_fault();
    let drained = out_final >= parked.expected_steps && slot_final == parked.expected_marker;
    if drained {
        DrainReport {
            status: DrainStatus::Drained,
            out_sob: out_final,
            expected_steps: parked.expected_steps,
            local_slot: slot_final,
            expected_marker: parked.expected_marker,
            wait_sob_releases,
            host_arm_releases,
            arc_fault,
            detail: if arc_fault != 0 {
                "queue emptied despite ARC fault (out_sob + DCCM marker confirmed)".to_owned()
            } else {
                "queue emptied cleanly (out_sob + DCCM marker confirmed)".to_owned()
            },
        }
    } else {
        DrainReport {
            status: DrainStatus::NotDrained,
            out_sob: out_final,
            expected_steps: parked.expected_steps,
            local_slot: slot_final,
            expected_marker: parked.expected_marker,
            wait_sob_releases,
            host_arm_releases,
            arc_fault,
            detail: format!(
                "queue NOT emptied after {} host-armed + {} wait_sob releases",
                host_arm_releases, wait_sob_releases
            ),
        }
    }
}

/// Port masks that match the scale-up engine count this NIC ARC read at boot.
/// The firmware refuses an owner whose rank, count or masks differ from its own.
pub(super) fn scale_up_port_masks(boot: &n::Ctrl) -> Result<(u32, u32)> {
    match boot.engines {
        21 => Ok((
            g2cf_proto::network::topology::HLS2_INTERNAL_MASK,
            HLS2_EXTERNAL_MASK,
        )),
        24 => Ok((0x00ff_ffff, 0)),
        other => Err(format!(
            "unsupported scale-up NIC engine count {other} on ARC {}",
            boot.arc
        )
        .into()),
    }
}

fn build_qprobe_owner_and_lease(
    boot: &n::Ctrl,
    plan: &QprobePlan,
    hbm_va: u64,
    hbm_bytes: u32,
    sob_base_lbw: u32,
    local_ack_sob_lbw: u32,
) -> Result<(n::Owner, WtdLease)> {
    let (up_ports, out_ports) = scale_up_port_masks(boot)?;
    // Dummy peer index in 0..7 (zero wire traffic; allows any u8 module_id in B7).
    let dummy_peer = u32::from(plan.module_id % 8);
    let owner = n::Owner {
        cookie: 0x5150_0001, // "QP\0\1"
        role: n::NIC_UP,
        arc: boot.arc,
        rank: boot.rank,
        engines: boot.engines,
        queue_mask: 3,
        up_ports,
        out_ports,
        slot: u32::from(plan.hw_port),
        qpn: QPROBE_DUMMY_QPN,
        comm: 0,
        peer: dummy_peer,
        pool_lo: hbm_va as u32,
        pool_hi: (hbm_va >> 32) as u32,
        pool_bytes: hbm_bytes,
        sob_lbw: sob_base_lbw,
        sob_count: 4, // SOBs 512..515 (local_ack_sob is 516, disjoint from owner SOB aperture)
        reserved: [0; 15],
    };
    owner
        .validate()
        .map_err(|e| format!("invalid QPROBE Owner: {e:?}"))?;
    let lease = WtdLease {
        magic: WTD_MAGIC,
        abi: n::ABI,
        cookie: owner.cookie,
        local_ack_sob: local_ack_sob_lbw,
        remote_pool_lo: hbm_va as u32,
        remote_pool_hi: (hbm_va >> 32) as u32,
        remote_pool_bytes: hbm_bytes,
        remote_sob_lbw: sob_base_lbw,
        remote_sob_count: 4,
        peer_module: dummy_peer,
        peer_port: u32::from(plan.hw_port),
        wq_size: 64,
        timeout_polls: QPROBE_ARC_TIMEOUT_POLLS,
        local_sram_lo: 0,
        local_sram_bytes: 0,
        remote_sram_lo: 0,
        remote_sram_bytes: 0,
        reserved: [0; 15],
    };
    lease
        .validate(&owner)
        .map_err(|e| format!("invalid QPROBE WtdLease: {e:?}"))?;
    Ok((owner, lease))
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn bytes_to_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Core experiment runner parameterized by [`QprobeCard`] so both live silicon
/// and fake-card unit tests exercise the exact same stage, drain, and verdict logic.
pub fn execute_qprobe_on_card(plan: &QprobePlan, card: &mut impl QprobeCard) -> QprobeOutcome {
    let hard_deadline = Instant::now() + Duration::from_millis(plan.hard_deadline_ms);
    let stage_timeout = Duration::from_millis(plan.stage_timeout_ms);
    let arm_timeout = Duration::from_millis(plan.arm_timeout_ms);
    let mut parked: Option<ParkedProbe> = None;

    let stage_res: std::result::Result<QprobeVerdict, StageError> = (|| {
        card.clear_all_sobs()
            .map_err(|e| StageError::Inconclusive(e.to_string()))?;
        card.audit_monitors_idle()
            .map_err(|e| StageError::Inconclusive(e.to_string()))?;

        // ---------- Stage 0: Auth NIC ARC + Bind WTD_PROBE ----------
        let first = poll_ctrl_card(card, stage_timeout, hard_deadline, "Stage 0 boot", |c| {
            c.magic != 0 || c.fault != 0 || c.state == n::FAULT
        })?;
        let want_caps = n::caps(n::NIC_UP) | CAP_WTD | CAP_WTD_QPROBE;
        if first.fault != 0
            || first.state != n::UNBOUND
            || first.magic != n::MAGIC
            || first.abi != n::ABI
            || first.caps != want_caps
            || first.role != n::NIC_UP
            || first.arc != plan.arc_id
        {
            return Err(StageError::Inconclusive(format!(
                "NIC ARC {} auth failed: got {first:x?}, expected caps={want_caps:#x}",
                plan.arc_id
            )));
        }
        let boot = poll_ctrl_card(
            card,
            stage_timeout,
            hard_deadline,
            "Stage 0 heartbeat",
            |c| c.heartbeat != first.heartbeat,
        )?;

        let sob_base_lbw = card
            .sob_lbw(SOB_WAIT_IDX)
            .map_err(|e| StageError::Inconclusive(e.to_string()))?;
        let wait_sob_lbw = sob_base_lbw;
        let out_sob_lbw = card
            .sob_lbw(SOB_OUT_IDX)
            .map_err(|e| StageError::Inconclusive(e.to_string()))?;
        let local_ack_sob_lbw = card
            .sob_lbw(SOB_LOCAL_ACK_IDX)
            .map_err(|e| StageError::Inconclusive(e.to_string()))?;
        let (owner, lease) = build_qprobe_owner_and_lease(
            &boot,
            plan,
            card.hbm_va(),
            card.hbm_bytes(),
            sob_base_lbw,
            local_ack_sob_lbw,
        )
        .map_err(|e| StageError::Inconclusive(e.to_string()))?;

        card.write_owner(owner);
        card.write_wtd_lease(lease);
        card.write_mode(n::MAILBOX);
        card.publish_bind(owner.cookie);
        let ready = poll_ctrl_card(card, stage_timeout, hard_deadline, "Stage 0 bind", |c| {
            c.state == n::READY || c.state == n::FAULT || c.fault != 0
        })?;
        if ready.state != n::READY || ready.fault != 0 {
            return Err(StageError::Inconclusive(format!(
                "NIC ARC {} bind/probe failed: {ready:x?}",
                plan.arc_id
            )));
        }
        let ack_val = card
            .read_sob(SOB_LOCAL_ACK_IDX)
            .map_err(|e| StageError::Inconclusive(e.to_string()))?
            & 0x7fff;
        if ack_val != 1 {
            return Err(StageError::Inconclusive(format!(
                "bind WTD_PROBE expected local_ack_sob==1, got {ack_val}"
            )));
        }
        println!(
            "  PASS Stage 0 (Auth + Bind): module={} ARC {} caps={:#x} bind_probe_sob=1",
            plan.module_id, plan.arc_id, ready.caps
        );

        // Configure SM2 monitor row 640 unarmed targeting NIC CP_FENCE3_RDATA_4 (payload=1).
        let _arm_word = card
            .configure_monitor_unarmed(MonitorArmConfig {
                mon_idx: MON_IDX,
                sob_idx: SOB_WAIT_IDX,
                target: 1,
                dst_lbw64: plan.fence3_lbw64,
                payload_data: 1,
                retire_by_firing: false,
            })
            .map_err(|e| StageError::Inconclusive(e.to_string()))?;

        // ---------- Stage 1: Q1 Single Self-Arming Monitor + Wait Proof ----------
        card.clear_sob(SOB_WAIT_IDX)
            .map_err(|e| StageError::Inconclusive(e.to_string()))?;
        card.clear_sob(SOB_OUT_IDX)
            .map_err(|e| StageError::Inconclusive(e.to_string()))?;
        let seq1 = 1u32;
        let cmd1 = WtdCmd::qprobe_dccm(
            seq1,
            QPROBE_DUMMY_QPN,
            1,
            wait_sob_lbw,
            plan.mon_row,
            out_sob_lbw,
        );
        cmd1.validate_qprobe(&owner, &lease, QPROBE_DUMMY_QPN, seq1)
            .map_err(|e| StageError::Inconclusive(format!("cmd1 validate failed: {e:?}")))?;
        parked = Some(ParkedProbe {
            expected_steps: 1,
            expected_seq: seq1,
            expected_marker: 1,
        });
        card.write_wtd_cmd(cmd1);
        card.publish_wtd_arm(seq1);

        let armed_expected = expected_armed_mon_status(SOB_WAIT_IDX);
        let hold_checks = (plan.wait_hold_ms / 2).max(1) as u32;
        let q1_single_dt = verify_q1_step(
            card,
            &Q1StepSpec {
                expected_before: 0,
                expected_armed_status: armed_expected,
                hold_checks,
                arm_timeout,
                release_timeout: stage_timeout,
                hard_deadline,
                stage: "Stage 1 (Q1 single)",
            },
        )?;
        let w1 = poll_complete_card(
            card,
            seq1,
            stage_timeout,
            hard_deadline,
            "Stage 1 (Q1 single) complete",
        )?;
        parked = None;
        let st1 = card
            .read_mon_status(MON_IDX)
            .map_err(|e| StageError::Inconclusive(e.to_string()))?;
        if !is_mon_status_idle(without_prot(st1)) {
            return Err(StageError::HardwareNo {
                q1_ok: false,
                reason: format!("Stage 1 post-release MON_STATUS={st1:#x}, expected 0x0"),
            });
        }
        println!(
            "  PASS Stage 1 (Q1 single): MON_STATUS 0x0 -> {armed_expected:#x} (PROT ignored; {st1:#x} after release; held {} ms, out_sob=0) -> host pulse -> out_sob=1 in {:.2} us (pulses={}, wqe_idx={})",
            plan.wait_hold_ms,
            q1_single_dt.as_secs_f64() * 1e6,
            w1.pulses,
            w1.wqe_index
        );

        // ---------- Stage 2: Q1 Chained Multi-Step DCCM Program ----------
        card.clear_sob(SOB_WAIT_IDX)
            .map_err(|e| StageError::Inconclusive(e.to_string()))?;
        card.clear_sob(SOB_OUT_IDX)
            .map_err(|e| StageError::Inconclusive(e.to_string()))?;
        let seq2 = 2u32;
        let cmd2 = WtdCmd::qprobe_dccm(
            seq2,
            QPROBE_DUMMY_QPN,
            plan.dccm_steps,
            wait_sob_lbw,
            plan.mon_row,
            out_sob_lbw,
        );
        cmd2.validate_qprobe(&owner, &lease, QPROBE_DUMMY_QPN, seq2)
            .map_err(|e| StageError::Inconclusive(format!("cmd2 validate failed: {e:?}")))?;
        parked = Some(ParkedProbe {
            expected_steps: plan.dccm_steps,
            expected_seq: seq2,
            expected_marker: 2,
        });
        card.write_wtd_cmd(cmd2);
        card.publish_wtd_arm(seq2);

        let mut step_us = Vec::with_capacity(plan.dccm_steps as usize);
        for k in 0..plan.dccm_steps {
            let dt = verify_q1_step(
                card,
                &Q1StepSpec {
                    expected_before: k,
                    expected_armed_status: armed_expected,
                    hold_checks: 1,
                    arm_timeout,
                    release_timeout: stage_timeout,
                    hard_deadline,
                    stage: "Stage 2 (Q1 chain)",
                },
            )?;
            step_us.push(dt.as_secs_f64() * 1e6);
        }
        let _w2 = poll_complete_card(
            card,
            seq2,
            stage_timeout,
            hard_deadline,
            "Stage 2 (Q1 chain) complete",
        )?;
        parked = None;
        let st2 = card
            .read_mon_status(MON_IDX)
            .map_err(|e| StageError::Inconclusive(e.to_string()))?;
        if !is_mon_status_idle(without_prot(st2)) {
            return Err(StageError::HardwareNo {
                q1_ok: false,
                reason: format!("Stage 2 monitor did not return to idle 0x0 (got {st2:#x})"),
            });
        }
        step_us.sort_by(|a, b| a.total_cmp(b));
        println!(
            "  PASS Stage 2 (Q1 DCCM chain x{}): {} B single launch | step host-wake min={:.2} us med={:.2} us max={:.2} us",
            plan.dccm_steps,
            (plan.dccm_steps * 10 + 4) * 4,
            step_us[0],
            step_us[step_us.len() / 2],
            step_us[step_us.len() - 1]
        );

        // Default mode stops here (B5: Q1 only unless --with-hbm is set).
        if !plan.with_hbm {
            return Ok(QprobeVerdict::Yes {
                q2_tested: false,
                max_hbm_bytes: 0,
            });
        }

        // ---------- Stage 3 (opt-in --with-hbm): Q2 Long HBM Program Sweep via CQ4 ----------
        let prog_va = card.hbm_va();
        let ts_va = prog_va + QPROBE_TS_OFFSET;
        let zero_ts = vec![0u8; QPROBE_TS_BYTES as usize];
        let mut next_seq = 3u32;
        let mut next_marker = 3u32;

        for &len_bytes in &plan.hbm_lengths {
            check_active(card, hard_deadline, "Stage 3 (Q2 HBM sweep)")?;
            card.clear_sob(SOB_OUT_IDX)
                .map_err(|e| StageError::Inconclusive(e.to_string()))?;
            card.upload(ts_va, &zero_ts)
                .map_err(|e| StageError::Inconclusive(e.to_string()))?;
            let prog_words = build_hbm_sweep_program(len_bytes, out_sob_lbw, ts_va, next_marker)
                .map_err(|e| StageError::Inconclusive(e.to_string()))?;
            let audit = audit_qprobe_hbm_program(
                &prog_words,
                ts_va,
                QPROBE_TS_BYTES,
                wait_sob_lbw,
                out_sob_lbw,
                None,
                next_marker,
            )
            .map_err(|e| StageError::Inconclusive(e.to_string()))?;
            card.upload(prog_va, &words_to_bytes(&prog_words))
                .map_err(|e| StageError::Inconclusive(e.to_string()))?;

            let cmd = WtdCmd::qprobe_hbm(next_seq, QPROBE_DUMMY_QPN, prog_va, len_bytes);
            cmd.validate_qprobe(&owner, &lease, QPROBE_DUMMY_QPN, next_seq)
                .map_err(|e| StageError::Inconclusive(format!("Q2 HBM cmd validate: {e:?}")))?;
            let t0 = Instant::now();
            card.write_wtd_cmd(cmd);
            card.publish_wtd_arm(next_seq);
            let _w = poll_complete_card(
                card,
                next_seq,
                stage_timeout,
                hard_deadline,
                "Stage 3 (Q2 HBM sweep)",
            )
            .map_err(|e| match e {
                StageError::Inconclusive(msg) if msg.contains("timeout") => StageError::HardwareNo {
                    q1_ok: true,
                    reason: format!("CQ4 HBM {len_bytes} B timed out: {msg}"),
                },
                other => other,
            })?;
            let host_us = t0.elapsed().as_secs_f64() * 1e6;
            let got_sob = card
                .read_sob(SOB_OUT_IDX)
                .map_err(|e| StageError::Inconclusive(e.to_string()))?
                & 0x7fff;
            if got_sob != audit.sob_incs as u32 {
                return Err(StageError::HardwareNo {
                    q1_ok: true,
                    reason: format!(
                        "Stage 3 Q2 HBM {len_bytes} B: out_sob={got_sob}, expected {}",
                        audit.sob_incs
                    ),
                });
            }
            let ts_words = bytes_to_words(
                &card
                    .download(ts_va, 16)
                    .map_err(|e| StageError::Inconclusive(e.to_string()))?,
            );
            let ts_start = ts_words[0];
            let ts_end = ts_words[2];
            if ts_start == 0 || ts_end == 0 {
                return Err(StageError::HardwareNo {
                    q1_ok: true,
                    reason: format!(
                        "Stage 3 Q2 HBM {len_bytes} B: zero card timestamp (start={ts_start:#x}, end={ts_end:#x})"
                    ),
                });
            }
            let card_ticks = ts_end.wrapping_sub(ts_start);
            let card_us = f64::from(card_ticks) / COMMON_CLOCK_MHZ;
            println!(
                "  PASS Stage 3 (Q2 HBM {:>6} B): checkpoints={}/{} nops={} | card={:.2} us ({} ticks @50MHz) | host={:.2} us",
                len_bytes, got_sob, audit.sob_incs, audit.nops, card_us, card_ticks, host_us
            );
            next_seq += 1;
            next_marker += 1;
        }

        // ---------- Stage 4 (opt-in --with-hbm): Q1 + Q2 Combined HBM Fenced Chain ----------
        card.clear_sob(SOB_WAIT_IDX)
            .map_err(|e| StageError::Inconclusive(e.to_string()))?;
        card.clear_sob(SOB_OUT_IDX)
            .map_err(|e| StageError::Inconclusive(e.to_string()))?;
        card.upload(ts_va, &zero_ts)
            .map_err(|e| StageError::Inconclusive(e.to_string()))?;
        let fenced_words = build_hbm_fenced_program(
            plan.hbm_fenced_bytes,
            plan.hbm_fenced_steps,
            wait_sob_lbw,
            plan.mon_row,
            out_sob_lbw,
            ts_va,
            next_marker,
        )
        .map_err(|e| StageError::Inconclusive(e.to_string()))?;
        let audit4 = audit_qprobe_hbm_program(
            &fenced_words,
            ts_va,
            QPROBE_TS_BYTES,
            wait_sob_lbw,
            out_sob_lbw,
            Some(plan.mon_row),
            next_marker,
        )
        .map_err(|e| StageError::Inconclusive(e.to_string()))?;
        card.upload(prog_va, &words_to_bytes(&fenced_words))
            .map_err(|e| StageError::Inconclusive(e.to_string()))?;
        let cmd4 = WtdCmd::qprobe_hbm(next_seq, QPROBE_DUMMY_QPN, prog_va, plan.hbm_fenced_bytes);
        cmd4.validate_qprobe(&owner, &lease, QPROBE_DUMMY_QPN, next_seq)
            .map_err(|e| StageError::Inconclusive(format!("Stage 4 cmd validate: {e:?}")))?;
        parked = Some(ParkedProbe {
            expected_steps: plan.hbm_fenced_steps,
            expected_seq: next_seq,
            expected_marker: next_marker,
        });
        card.write_wtd_cmd(cmd4);
        card.publish_wtd_arm(next_seq);

        let mut hbm_step_us = Vec::with_capacity(plan.hbm_fenced_steps as usize);
        for k in 0..plan.hbm_fenced_steps {
            let checks = if k == 0 { hold_checks } else { 1 };
            let dt = verify_q1_step(
                card,
                &Q1StepSpec {
                    expected_before: k,
                    expected_armed_status: armed_expected,
                    hold_checks: checks,
                    arm_timeout,
                    release_timeout: stage_timeout,
                    hard_deadline,
                    stage: "Stage 4 (Q1+Q2 HBM chain)",
                },
            )
            .map_err(|e| match e {
                StageError::HardwareNo { reason, .. } => StageError::HardwareNo {
                    q1_ok: true,
                    reason,
                },
                other => other,
            })?;
            hbm_step_us.push(dt.as_secs_f64() * 1e6);
        }
        let _w4 = poll_complete_card(
            card,
            next_seq,
            stage_timeout,
            hard_deadline,
            "Stage 4 (Q1+Q2 HBM chain) complete",
        )?;
        parked = None;
        let st4 = card
            .read_mon_status(MON_IDX)
            .map_err(|e| StageError::Inconclusive(e.to_string()))?;
        if !is_mon_status_idle(without_prot(st4)) {
            return Err(StageError::HardwareNo {
                q1_ok: true,
                reason: format!("Stage 4 post-completion MON_STATUS={st4:#x}, expected 0x0"),
            });
        }
        let ts_raw = bytes_to_words(
            &card
                .download(ts_va, (plan.hbm_fenced_steps as usize) * 8)
                .map_err(|e| StageError::Inconclusive(e.to_string()))?,
        );
        let mut card_ts = Vec::with_capacity(plan.hbm_fenced_steps as usize);
        for s in 0..plan.hbm_fenced_steps as usize {
            let t = ts_raw[s * 2];
            if t == 0 {
                return Err(StageError::HardwareNo {
                    q1_ok: true,
                    reason: format!("Stage 4 step {s} wrote zero 50 MHz timestamp"),
                });
            }
            card_ts.push(t);
        }
        let total_span_ticks = card_ts
            .last()
            .unwrap()
            .wrapping_sub(*card_ts.first().unwrap());
        hbm_step_us.sort_by(|a, b| a.total_cmp(b));
        println!(
            "  PASS Stage 4 (Q1+Q2 HBM {} B x{} steps): fences={} mon_arms={} nops={} | host-wake med={:.2} us | card span={:.2} us ({} ticks @50MHz)",
            plan.hbm_fenced_bytes,
            plan.hbm_fenced_steps,
            audit4.fences,
            audit4.mon_arms,
            audit4.nops,
            hbm_step_us[hbm_step_us.len() / 2],
            f64::from(total_span_ticks) / COMMON_CLOCK_MHZ,
            total_span_ticks
        );

        Ok(QprobeVerdict::Yes {
            q2_tested: true,
            max_hbm_bytes: plan.hbm_lengths.iter().copied().max().unwrap_or(0),
        })
    })();

    // ---------- Stage 5: Unconditional Drain + SM2 Cleanup ----------
    let drain = if let Some(p) = parked {
        let rep = drain_parked_qprobe(card, plan, p);
        println!("  {}", rep.format_line());
        rep
    } else {
        DrainReport::idle()
    };

    let retire_res = card.retire_armed_monitors();
    // Never clear SOBs while a parked queue could still modify them (A3).
    let clear_res = if drain.status == DrainStatus::NotDrained {
        Ok(())
    } else {
        card.clear_all_sobs()
    };
    let idle_res = card.audit_monitors_idle();

    let base_verdict = match stage_res {
        Ok(v) => v,
        Err(StageError::HardwareNo { q1_ok, reason }) => QprobeVerdict::No {
            q1_ok,
            q2_tested: plan.with_hbm,
            reason,
        },
        Err(StageError::Inconclusive(reason)) => QprobeVerdict::Inconclusive { reason },
    };

    // Priority 1 (B3): NOT_DRAINED overrides everything with exit code 4.
    if drain.status == DrainStatus::NotDrained {
        return QprobeOutcome {
            verdict: QprobeVerdict::NotDrained {
                base: format!("{base_verdict:?}"),
                detail: drain.detail.clone(),
            },
            drain,
        };
    }

    // Priority 2: Cleanup errors promote YES to INCONCLUSIVE (while keeping NO visible).
    let cleanup_err = retire_res
        .err()
        .or_else(|| clear_res.err())
        .or_else(|| idle_res.err());
    let final_verdict = if let Some(err) = cleanup_err {
        match base_verdict {
            QprobeVerdict::Yes { .. } => QprobeVerdict::Inconclusive {
                reason: format!("SM2 cleanup failed after stages passed: {err}"),
            },
            other => other,
        }
    } else {
        base_verdict
    };

    QprobeOutcome {
        verdict: final_verdict,
        drain,
    }
}

/// Entry point for `g2cf-net nic-qprobe`.
/// Returns `Err` only for CLI/configuration errors (exit `1`); all live hardware
/// runs return `Ok(QprobeOutcome)` with distinct exit codes (`0/2/3/4`).
pub fn run_nic_qprobe(cfg: QprobeConfig) -> Result<QprobeOutcome> {
    let plan = QprobePlan::build(&cfg)?;
    if cfg.dry_run {
        print!("{}", plan.format_dry_run());
        return Ok(QprobeOutcome {
            verdict: QprobeVerdict::Yes {
                q2_tested: plan.with_hbm,
                max_hbm_bytes: 0,
            },
            drain: DrainReport::idle(),
        });
    }

    let t_total = Instant::now();
    println!(
        "=== g2cf-net nic-qprobe ({}) ===",
        if plan.with_hbm {
            "Q1 self-arming monitor + Q2 CQ4 HBM fetch"
        } else {
            "Q1 self-arming monitor only"
        }
    );
    println!(
        "  module={} hw_port={} (ARC {}) q1_arm_timeout={}ms stage_timeout={}ms hard_deadline={}ms",
        plan.module_id,
        plan.hw_port,
        plan.arc_id,
        plan.arm_timeout_ms,
        plan.stage_timeout_ms,
        plan.hard_deadline_ms
    );

    // Stage 0a: Environment + pre-open card health + open 1 card without uverbs or link-up check.
    let mut pre_health: Vec<CardHealthSnapshot> = Vec::new();
    let open_res: Result<LocalNicCard> = (|| {
        verify_wtd_environment(Some(&plan.expected_sha256))?;
        let api = load_verified_api()?;
        let mut cards_sysfs = discover_cards_sysfs()?;
        let sysfs = cards_sysfs
            .remove(&plan.module_id)
            .ok_or_else(|| format!("module {} not found in sysfs", plan.module_id))?;
        let snap = CardHealthSnapshot::read(sysfs.accel_index, sysfs.module_id)?;
        verify_pre_open_operational(std::slice::from_ref(&snap))?;
        pre_health.push(snap);
        let hw_mask = 1u32 << plan.hw_port;
        LocalNicCard::open_for_local_qprobe(api, sysfs, hw_mask, QPROBE_HBM_BYTES)
    })();

    let card = match open_res {
        Ok(c) => c,
        Err(e) => {
            let outcome = QprobeOutcome {
                verdict: QprobeVerdict::Inconclusive {
                    reason: format!("setup/open failed: {e}"),
                },
                drain: DrainReport::idle(),
            };
            println!("{}", outcome.format_verdict_line());
            return Ok(outcome);
        }
    };

    let ib_name = card.sysfs.ib_name.clone();
    let pre_snapshot = card.pre_snapshot.clone();
    let mut live = LiveQprobeCard {
        card,
        hw_port: plan.hw_port,
    };
    let mut outcome = execute_qprobe_on_card(&plan, &mut live);
    drop(live);

    // Post-close card status & hard_reset_cnt check (waits through any ~41 s hard reset).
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
            if !matches!(outcome.verdict, QprobeVerdict::NotDrained { .. }) {
                outcome.verdict = QprobeVerdict::Inconclusive {
                    reason: format!("post-close card health check FAILED: {err}"),
                };
            }
        }
    }
    println!("{}", format_runner_reset_check(&pre_health));

    // Post-close 24-port sysfs non-interference check.
    if !ib_name.is_empty() {
        let non_interf = CardPortSnapshot::read(&ib_name)
            .and_then(|post| CardPortSnapshot::verify_non_interference(&pre_snapshot, &post, 0));
        if let Err(e) = non_interf {
            if matches!(outcome.verdict, QprobeVerdict::Yes { .. }) {
                outcome.verdict = QprobeVerdict::Inconclusive {
                    reason: format!("post-close 24-port non-interference failed: {e}"),
                };
            }
        }
    }

    println!(
        "{} (elapsed {:.2} s)",
        outcome.format_verdict_line(),
        t_total.elapsed().as_secs_f64()
    );
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_proto::network::sm2::{sob_apply_write, sob_set};

    const TEST_HBM_POOL: u64 = 0x1001_6000_0800_0000;
    const TEST_TS_VA: u64 = TEST_HBM_POOL + QPROBE_TS_OFFSET;
    const TEST_WAIT_SOB: u32 = WTD_QPROBE_SM2_BASE + 512 * 4;
    const TEST_OUT_SOB: u32 = WTD_QPROBE_SM2_BASE + 513 * 4;
    const TEST_NET_TIMEOUT_FAULT: u32 = 13; // NET_TIMEOUT

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum FakeMode {
        /// Normal Q1=YES (and Q2=YES when --with-hbm is set).
        NormalYes,
        /// B6-1: QMAN ignores MON_ARM and parks on CP_FENCE3; host-armed drain releases it.
        MonitorNeverArms,
        /// B6-2a: Monitor row 640 arms and clears on wait_sob, but does NOT release CP_FENCE3;
        /// proven host-armed drain on row 641 DOES release CP_FENCE3 -> drained, exit 2 (Q1=NO).
        ArmsButFenceNotReleasedDrainable,
        /// B6-2b: Monitor arms and clears, AND even host-armed drain cannot release the wedged
        /// QMAN -> NOT_DRAINED, exit 4!
        ArmsButFenceWedged,
        /// B6-3: ARC faults (NET_TIMEOUT) while QMAN is parked at Stage 1 step 0; drain must
        /// STILL empty the queue via host-armed monitor and verify out_sob + DCCM marker!
        ArcFaultsWhileParked,
        /// B6-4: Stop signal fires mid-chain in Stage 2 (after 5 of 16 steps); drain must
        /// ignore stop signal and empty all 11 remaining steps cleanly!
        StopSignalMidChain { stop_after_steps: u32 },
    }

    struct FakeQprobeCard {
        mode: FakeMode,
        plan: QprobePlan,
        sobs: [u16; 16],
        sob_reset_fault: Option<String>,
        mon_status: [u32; 24],
        mon_cfg_valid: [bool; 24],
        mon_target: [u32; 24],
        mon_sob: [u32; 24],
        mon_dst: [u64; 24],
        ctrl: n::Ctrl,
        wtd_ctrl: WtdCtrl,
        local_slot: u32,
        owner: Option<n::Owner>,
        lease: Option<WtdLease>,
        pending_cmd: Option<WtdCmd>,
        hbm: Vec<u8>,
        // Simulated QMAN execution state for QPROBE_DCCM / QPROBE_HBM.
        qman_active: bool,
        qman_total_steps: u32,
        qman_done_steps: u32,
        qman_marker: u32,
        qman_seq: u32,
        qman_fenced_hbm_ts_va: Option<u64>,
        qman_is_fenced: bool,
        qman_waiting_fence: bool,
        sim_ticks: u32,
        stopped: bool,
        stage2_releases_seen: u32,
        host_arm_calls: u32,
        poll_count: u32,
    }

    impl FakeQprobeCard {
        fn new(plan: QprobePlan, mode: FakeMode) -> Self {
            let lower_mask = g2cf_proto::network::topology::HLS2_INTERNAL_MASK
                & ((1u32 << plan.hw_port) - 1);
            let ctrl = n::Ctrl {
                magic: n::MAGIC,
                abi: n::ABI,
                caps: n::caps(n::NIC_UP) | CAP_WTD | CAP_WTD_QPROBE,
                state: n::UNBOUND,
                role: n::NIC_UP,
                arc: plan.arc_id,
                engines: 21,
                rank: lower_mask.count_ones(),
                heartbeat: 1,
                ..Default::default()
            };
            Self {
                mode,
                plan,
                sobs: [0; 16],
                sob_reset_fault: None,
                mon_status: [0; 24],
                mon_cfg_valid: [false; 24],
                mon_target: [0; 24],
                mon_sob: [0; 24],
                mon_dst: [0; 24],
                ctrl,
                wtd_ctrl: WtdCtrl::default(),
                local_slot: 0,
                owner: None,
                lease: None,
                pending_cmd: None,
                hbm: vec![0u8; QPROBE_HBM_BYTES as usize],
                qman_active: false,
                qman_total_steps: 0,
                qman_done_steps: 0,
                qman_marker: 0,
                qman_seq: 0,
                qman_fenced_hbm_ts_va: None,
                qman_is_fenced: false,
                qman_waiting_fence: false,
                sim_ticks: 1000,
                stopped: false,
                stage2_releases_seen: 0,
                host_arm_calls: 0,
                poll_count: 0,
            }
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
                        "SM2_AXI_ERROR_RESPONSE (card reset) on fake qprobe SOB[{idx}]: {e}"
                    );
                    self.sob_reset_fault = Some(msg.clone());
                    Err(msg.into())
                }
            }
        }

        fn advance_qman_to_next_fence(&mut self) {
            if !self.qman_active {
                return;
            }
            if self.qman_done_steps >= self.qman_total_steps {
                self.local_slot = self.qman_marker;
                self.qman_active = false;
                self.qman_waiting_fence = false;
                // Only non-faulted ARC updates wtd_ctrl.complete when it sees local_slot!
                if self.ctrl.fault == 0 {
                    self.wtd_ctrl.pulses += 1;
                    self.wtd_ctrl.complete = self.qman_seq;
                }
                return;
            }
            if self.qman_is_fenced && !self.qman_waiting_fence {
                self.qman_waiting_fence = true;
                // Execute QMAN's MSG_LONG(MON_ARM) on row 0 unless mode suppresses it.
                if self.mode != FakeMode::MonitorNeverArms && self.mon_cfg_valid[MON_IDX as usize] {
                    self.mon_target[MON_IDX as usize] = self.qman_done_steps + 1;
                    self.mon_sob[MON_IDX as usize] = SOB_WAIT_IDX;
                    self.mon_status[MON_IDX as usize] =
                        expected_armed_mon_status(SOB_WAIT_IDX) | MON_STATUS_PROT;
                    // Check immediate match if wait_sob already >= target.
                    self.check_monitors();
                }
            }
        }

        fn deliver_fence_release(&mut self, from_host_drain_mon: bool) {
            if !self.qman_active || !self.qman_waiting_fence {
                return;
            }
            if self.mode == FakeMode::ArmsButFenceWedged {
                return; // Wedged QMAN never advances even on host-armed monitor!
            }
            if !from_host_drain_mon && self.mode == FakeMode::ArmsButFenceNotReleasedDrainable {
                return; // Row 640 failed to release CP_FENCE3; row 641 (host drain) WILL!
            }
            self.qman_waiting_fence = false;
            if let Some(ts_base) = self.qman_fenced_hbm_ts_va {
                self.sim_ticks += 250;
                let off = ((ts_base - TEST_HBM_POOL) as usize) + (self.qman_done_steps as usize) * 8;
                self.hbm[off..off + 4].copy_from_slice(&self.sim_ticks.to_le_bytes());
            }
            let _ = self.apply_sob(SOB_OUT_IDX as usize, SOB_ADD_ONE);
            self.qman_done_steps += 1;
            if self.qman_seq == 2 {
                self.stage2_releases_seen += 1;
                if let FakeMode::StopSignalMidChain { stop_after_steps } = self.mode {
                    if self.stage2_releases_seen >= stop_after_steps {
                        self.stopped = true;
                    }
                }
            }
            self.advance_qman_to_next_fence();
        }

        fn check_monitors(&mut self) {
            for idx in 0..24usize {
                if self.mon_status[idx] == 0 {
                    continue;
                }
                let sob = self.mon_sob[idx] as usize;
                let val = u32::from(self.sobs[sob]);
                if val >= self.mon_target[idx] {
                    self.mon_status[idx] = 0;
                    if self.mon_dst[idx] == self.plan.fence3_lbw64 {
                        self.deliver_fence_release(idx == MON_DRAIN_IDX as usize);
                    }
                }
            }
        }
    }

    impl QprobeCard for FakeQprobeCard {
        fn hbm_va(&self) -> u64 {
            TEST_HBM_POOL
        }
        fn hbm_bytes(&self) -> u32 {
            QPROBE_HBM_BYTES
        }
        fn sob_lbw(&self, sob_idx: u32) -> Result<u32> {
            Ok(WTD_QPROBE_SM2_BASE + (G2CF_SOB_BASE + sob_idx) * 4)
        }
        fn read_sob(&self, sob_idx: u32) -> Result<u32> {
            if let Some(err) = &self.sob_reset_fault {
                return Err(err.clone().into());
            }
            Ok(u32::from(self.sobs[sob_idx as usize]))
        }
        fn write_sob(&mut self, sob_idx: u32, val: u32) -> Result<()> {
            self.apply_sob(sob_idx as usize, val)?;
            self.check_monitors();
            if let Some(err) = &self.sob_reset_fault {
                return Err(err.clone().into());
            }
            Ok(())
        }
        fn clear_sob(&mut self, sob_idx: u32) -> Result<()> {
            self.apply_sob(sob_idx as usize, sob_set(0).unwrap())
        }
        fn clear_all_sobs(&mut self) -> Result<()> {
            for idx in 0..self.sobs.len() {
                self.apply_sob(idx, sob_set(0).unwrap())?;
            }
            Ok(())
        }
        fn read_mon_status(&self, mon_idx: u32) -> Result<u32> {
            Ok(self.mon_status[mon_idx as usize])
        }
        fn configure_monitor_unarmed(&mut self, cfg: MonitorArmConfig) -> Result<u32> {
            if cfg.mon_idx >= 24
                || cfg.sob_idx >= 16
                || cfg.target == 0
                || cfg.target > 32_767
                || cfg.retire_by_firing
            {
                return Err(format!("invalid qprobe monitor config: {cfg:?}").into());
            }
            let i = cfg.mon_idx as usize;
            self.mon_cfg_valid[i] = true;
            self.mon_sob[i] = cfg.sob_idx;
            self.mon_dst[i] = cfg.dst_lbw64;
            self.mon_target[i] = cfg.target;
            Ok(0)
        }
        fn arm_monitor(&mut self, cfg: MonitorArmConfig) -> Result<()> {
            if cfg.mon_idx >= 24
                || cfg.sob_idx >= 16
                || cfg.target == 0
                || cfg.target > 32_767
                || cfg.retire_by_firing
            {
                return Err(format!("invalid qprobe arm monitor config: {cfg:?}").into());
            }
            self.host_arm_calls += 1;
            let i = cfg.mon_idx as usize;
            self.mon_cfg_valid[i] = true;
            self.mon_sob[i] = cfg.sob_idx;
            self.mon_dst[i] = cfg.dst_lbw64;
            self.mon_target[i] = cfg.target;
            self.mon_status[i] = expected_armed_mon_status(cfg.sob_idx);
            self.check_monitors();
            Ok(())
        }
        fn retire_armed_monitors(&mut self) -> Result<usize> {
            let mut n = 0;
            for st in &mut self.mon_status {
                if *st != 0 {
                    *st = 0;
                    n += 1;
                }
            }
            Ok(n)
        }
        fn audit_monitors_idle(&self) -> Result<()> {
            for (i, &st) in self.mon_status.iter().enumerate() {
                if st != 0 {
                    return Err(format!("fake monitor {i} not idle: {st:#x}").into());
                }
            }
            Ok(())
        }
        fn read_ctrl(&self) -> n::Ctrl {
            let mut c = self.ctrl;
            c.heartbeat = self.ctrl.heartbeat.wrapping_add(self.poll_count);
            c
        }
        fn read_ctrl_fault(&self) -> u32 {
            self.ctrl.fault
        }
        fn read_wtd_ctrl(&self) -> WtdCtrl {
            self.wtd_ctrl
        }
        fn read_wtd_complete(&self) -> u32 {
            self.wtd_ctrl.complete
        }
        fn read_local_slot(&self) -> u32 {
            self.local_slot
        }
        fn write_owner(&mut self, owner: n::Owner) {
            self.owner = Some(owner);
        }
        fn write_wtd_lease(&mut self, lease: WtdLease) {
            self.lease = Some(lease);
        }
        fn write_mode(&mut self, _mode: u32) {}
        fn publish_bind(&mut self, cookie: u32) {
            let (Some(o), Some(l)) = (self.owner, self.lease) else {
                self.ctrl.state = n::FAULT;
                self.ctrl.fault = 3;
                return;
            };
            if o.cookie != cookie
                || (o.arc, o.rank, o.engines) != (self.ctrl.arc, self.ctrl.rank, self.ctrl.engines)
                || o.validate().is_err()
                || l.validate(&o).is_err()
            {
                self.ctrl.state = n::FAULT;
                self.ctrl.fault = 3;
                return;
            }
            self.ctrl.cookie = cookie;
            self.ctrl.state = n::READY;
            let _ = self.apply_sob(SOB_LOCAL_ACK_IDX as usize, SOB_ADD_ONE);
        }
        fn write_wtd_cmd(&mut self, cmd: WtdCmd) {
            self.pending_cmd = Some(cmd);
        }
        fn publish_wtd_arm(&mut self, seq: u32) {
            let cmd = self.pending_cmd.expect("cmd written before arm");
            let (Some(o), Some(l)) = (self.owner, self.lease) else {
                self.ctrl.state = n::FAULT;
                self.ctrl.fault = 3;
                return;
            };
            if cmd.validate_qprobe(&o, &l, o.qpn, seq).is_err() {
                self.ctrl.state = n::FAULT;
                self.ctrl.fault = 5;
                return;
            }
            self.wtd_ctrl.issued = seq;
            match cmd.op {
                3 => {
                    // NET_WTD_OP_QPROBE_DCCM
                    self.qman_active = true;
                    self.qman_is_fenced = true;
                    self.qman_fenced_hbm_ts_va = None;
                    self.qman_total_steps = cmd.bytes;
                    self.qman_done_steps = 0;
                    self.qman_marker = self.wtd_ctrl.pulses + 1;
                    self.qman_seq = seq;
                    self.qman_waiting_fence = false;
                    self.advance_qman_to_next_fence();
                    if self.mode == FakeMode::ArcFaultsWhileParked && seq == 1 {
                        // Simulate ARC hitting NET_TIMEOUT while QMAN is parked at step 0!
                        self.ctrl.fault = TEST_NET_TIMEOUT_FAULT;
                        self.ctrl.state = n::FAULT;
                    }
                }
                4 => {
                    // NET_WTD_OP_QPROBE_HBM: inspect HBM words to distinguish sweep vs fenced!
                    let off = (((u64::from(cmd.local_hi) << 32) | u64::from(cmd.local_lo))
                        - TEST_HBM_POOL) as usize;
                    let prog_bytes = &self.hbm[off..off + (cmd.bytes as usize)];
                    let words = bytes_to_words(prog_bytes);
                    let marker = words[words.len() - 4];
                    let has_fence = words
                        .windows(2)
                        .any(|w| w[0] == PKT_FENCE3_W0 && w[1] == PKT_FENCE3_CTL);
                    if !has_fence {
                        // Unfenced Stage 3 HBM sweep: write timestamps + 3 SOB checkpoints + marker.
                        let ts_off = QPROBE_TS_OFFSET as usize;
                        let t1 = self.sim_ticks + 100;
                        let t2 = t1 + (cmd.bytes / 16).max(10);
                        self.sim_ticks = t2;
                        self.hbm[ts_off..ts_off + 4].copy_from_slice(&t1.to_le_bytes());
                        self.hbm[ts_off + 8..ts_off + 12].copy_from_slice(&t2.to_le_bytes());
                        for _ in 0..3 {
                            let _ = self.apply_sob(SOB_OUT_IDX as usize, SOB_ADD_ONE);
                        }
                        self.local_slot = marker;
                        self.wtd_ctrl.pulses += 1;
                        self.wtd_ctrl.complete = seq;
                    } else {
                        // Fenced Stage 4 HBM chain.
                        let fences = words
                            .windows(2)
                            .filter(|w| w[0] == PKT_FENCE3_W0 && w[1] == PKT_FENCE3_CTL)
                            .count() as u32;
                        self.qman_active = true;
                        self.qman_is_fenced = true;
                        self.qman_fenced_hbm_ts_va = Some(TEST_TS_VA);
                        self.qman_total_steps = fences;
                        self.qman_done_steps = 0;
                        self.qman_marker = marker;
                        self.qman_seq = seq;
                        self.qman_waiting_fence = false;
                        self.advance_qman_to_next_fence();
                    }
                }
                other => panic!("unexpected fake op {other}"),
            }
        }
        fn upload(&mut self, device_va: u64, data: &[u8]) -> Result<()> {
            let off = (device_va - TEST_HBM_POOL) as usize;
            self.hbm[off..off + data.len()].copy_from_slice(data);
            Ok(())
        }
        fn download(&mut self, device_va: u64, bytes: usize) -> Result<Vec<u8>> {
            let off = (device_va - TEST_HBM_POOL) as usize;
            Ok(self.hbm[off..off + bytes].to_vec())
        }
        fn is_stopped(&self) -> bool {
            self.stopped
        }
        fn poll_sleep(&mut self, _dur: Duration) {
            self.poll_count += 1;
        }
    }

    fn fast_plan(module_id: u8, with_hbm: bool) -> QprobePlan {
        QprobePlan::build(&QprobeConfig {
            module_id,
            with_hbm,
            dccm_steps: 16,
            hbm_lengths: vec![128, 4096],
            hbm_fenced_bytes: 4096,
            hbm_fenced_steps: 4,
            wait_hold_ms: 4,
            timeout_ms: 150,
            ..Default::default()
        })
        .unwrap()
    }

    #[test]
    fn plan_accepts_every_module_id_and_defaults_to_q1_only_in_dry_run() {
        for m in [0u8, 1, 3, 5, 7, 8, 255] {
            let cfg = QprobeConfig {
                module_id: m,
                dry_run: true,
                ..Default::default()
            };
            let plan = QprobePlan::build(&cfg).unwrap();
            assert_eq!(plan.module_id, m);
            assert!(!plan.with_hbm);
            let text = plan.format_dry_run();
            assert!(text.contains(&format!("module {m} (--modules {m})")));
            assert!(text.contains("Q1 only (default"));
            assert!(text.contains("Stages 3-4 (Q2 HBM): SKIPPED"));
            let outcome = run_nic_qprobe(cfg).unwrap();
            assert_eq!(outcome.exit_code(), EXIT_YES);
        }

        // With --with-hbm enabled, dry-run includes Stages 3 and 4.
        let hbm_plan = QprobePlan::build(&QprobeConfig {
            module_id: 5,
            with_hbm: true,
            dry_run: true,
            ..Default::default()
        })
        .unwrap();
        let hbm_text = hbm_plan.format_dry_run();
        assert!(hbm_text.contains("Q1 + Q2 HBM (--with-hbm enabled)"));
        assert!(hbm_text.contains("Stage 3 (Q2 HBM)"));
        assert!(hbm_text.contains("Stage 4 (Q1+Q2)"));

        // External ports 8, 22, 23 and out-of-range timeouts refused.
        for ext in [8u8, 22, 23, 24] {
            assert!(QprobePlan::build(&QprobeConfig {
                hw_port: ext,
                ..Default::default()
            })
            .is_err());
        }
        assert!(QprobePlan::build(&QprobeConfig {
            timeout_ms: 5000,
            ..Default::default()
        })
        .is_err());
    }

    #[test]
    fn fake_card_q1_yes_default_skips_hbm_and_exits_0() {
        let plan = fast_plan(5, false);
        let mut card = FakeQprobeCard::new(plan.clone(), FakeMode::NormalYes);
        let outcome = execute_qprobe_on_card(&plan, &mut card);
        assert_eq!(outcome.exit_code(), EXIT_YES);
        assert_eq!(
            outcome.verdict,
            QprobeVerdict::Yes {
                q2_tested: false,
                max_hbm_bytes: 0
            }
        );
        assert_eq!(outcome.drain.status, DrainStatus::Idle);
        assert_eq!(card.host_arm_calls, 0);
        assert!(outcome.format_verdict_line().starts_with("VERDICT Q1=YES"));
    }

    #[test]
    fn only_the_prot_attribute_is_ignored_in_monitor_status() {
        let armed = expected_armed_mon_status(SOB_WAIT_IDX);
        assert_eq!(armed, 0x1fd);
        assert_eq!(without_prot(0x3fd), armed); // NIC QMAN arm, read on HL-225
        assert_eq!(without_prot(0x1fd), armed); // host arm
        for other in [0x7fd, 0x5fd, 0xbfd, 0x3fc, 0x3ff, 0x200, 0] {
            assert_ne!(without_prot(other), armed, "{other:#x}");
        }
    }

    #[test]
    fn fake_card_b6_monitor_never_arms_drains_via_host_monitor_and_exits_2() {
        let plan = fast_plan(3, false);
        let mut card = FakeQprobeCard::new(plan.clone(), FakeMode::MonitorNeverArms);
        let outcome = execute_qprobe_on_card(&plan, &mut card);
        assert_eq!(outcome.exit_code(), EXIT_NO);
        assert!(matches!(
            outcome.verdict,
            QprobeVerdict::No { q1_ok: false, .. }
        ));
        assert_eq!(outcome.drain.status, DrainStatus::Drained);
        assert_eq!(outcome.drain.out_sob, 1);
        assert_eq!(outcome.drain.local_slot, 1);
        assert!(outcome.drain.host_arm_releases >= 1);
        assert!(card.host_arm_calls >= 1);
        assert!(!card.qman_active);
        assert!(card.audit_monitors_idle().is_ok());
        assert!(outcome.format_verdict_line().starts_with("VERDICT Q1=NO:"));
    }

    #[test]
    fn fake_card_b6_monitor_arms_but_fence_not_released_drains_via_host_and_exits_2() {
        let plan = fast_plan(4, false);
        let mut card = FakeQprobeCard::new(
            plan.clone(),
            FakeMode::ArmsButFenceNotReleasedDrainable,
        );
        let outcome = execute_qprobe_on_card(&plan, &mut card);
        assert_eq!(outcome.exit_code(), EXIT_NO);
        assert!(matches!(
            outcome.verdict,
            QprobeVerdict::No { q1_ok: false, .. }
        ));
        assert_eq!(outcome.drain.status, DrainStatus::Drained);
        assert!(outcome.drain.host_arm_releases >= 1);
        assert!(!card.qman_active);
        assert!(card.audit_monitors_idle().is_ok());
    }

    #[test]
    fn fake_card_b6_wedged_fence_reports_not_drained_and_exits_4() {
        let plan = fast_plan(7, false);
        let mut card = FakeQprobeCard::new(plan.clone(), FakeMode::ArmsButFenceWedged);
        let outcome = execute_qprobe_on_card(&plan, &mut card);
        assert_eq!(outcome.exit_code(), EXIT_NOT_DRAINED);
        assert!(matches!(outcome.verdict, QprobeVerdict::NotDrained { .. }));
        assert_eq!(outcome.drain.status, DrainStatus::NotDrained);
        assert!(outcome.drain.format_line().starts_with("DRAIN status=NOT_DRAINED"));
        assert!(outcome.format_verdict_line().starts_with("VERDICT NOT_DRAINED"));
        assert!(card.audit_monitors_idle().is_ok());
    }

    #[test]
    fn fake_card_b6_arc_faults_while_parked_still_drains_completely_and_exits_3() {
        let plan = fast_plan(0, false);
        let mut card = FakeQprobeCard::new(plan.clone(), FakeMode::ArcFaultsWhileParked);
        let outcome = execute_qprobe_on_card(&plan, &mut card);
        assert_eq!(outcome.exit_code(), EXIT_INCONCLUSIVE);
        assert!(matches!(
            outcome.verdict,
            QprobeVerdict::Inconclusive { .. }
        ));
        // Critical B2 check: queue WAS emptied despite ARC fault!
        assert_eq!(outcome.drain.status, DrainStatus::Drained);
        assert_eq!(outcome.drain.arc_fault, TEST_NET_TIMEOUT_FAULT);
        assert_eq!(outcome.drain.out_sob, 1);
        assert_eq!(outcome.drain.local_slot, 1);
        assert!(!card.qman_active);
        assert!(card.audit_monitors_idle().is_ok());
    }

    #[test]
    fn fake_card_b6_stop_signal_mid_chain_drains_all_remaining_steps_and_exits_3() {
        let plan = fast_plan(8, false);
        let mut card = FakeQprobeCard::new(
            plan.clone(),
            FakeMode::StopSignalMidChain {
                stop_after_steps: 5,
            },
        );
        let outcome = execute_qprobe_on_card(&plan, &mut card);
        assert_eq!(outcome.exit_code(), EXIT_INCONCLUSIVE);
        assert!(matches!(
            outcome.verdict,
            QprobeVerdict::Inconclusive { .. }
        ));
        // All 16 steps of Stage 2 drained despite SIGINT after step 5!
        assert_eq!(outcome.drain.status, DrainStatus::Drained);
        assert_eq!(outcome.drain.out_sob, 16);
        assert_eq!(outcome.drain.expected_steps, 16);
        assert_eq!(outcome.drain.local_slot, 2);
        assert!(!card.qman_active);
        assert!(card.audit_monitors_idle().is_ok());
    }

    #[test]
    fn fake_card_with_hbm_runs_q2_sweep_and_fenced_chain_and_exits_0() {
        let plan = fast_plan(5, true);
        let mut card = FakeQprobeCard::new(plan.clone(), FakeMode::NormalYes);
        let outcome = execute_qprobe_on_card(&plan, &mut card);
        assert_eq!(outcome.exit_code(), EXIT_YES);
        assert_eq!(
            outcome.verdict,
            QprobeVerdict::Yes {
                q2_tested: true,
                max_hbm_bytes: 4096
            }
        );
        assert!(outcome
            .format_verdict_line()
            .contains("VERDICT Q1=YES Q2=YES"));
    }

    #[test]
    fn hbm_sweep_and_fenced_programs_build_audit_and_reject_tampering() {
        for len in [128u32, 4096, 16_384, 65_536, 131_072, 262_144] {
            let words = build_hbm_sweep_program(len, TEST_OUT_SOB, TEST_TS_VA, 7).unwrap();
            assert_eq!(words.len() * 4, len as usize);
            let sum = audit_qprobe_hbm_program(
                &words,
                TEST_TS_VA,
                QPROBE_TS_BYTES,
                TEST_WAIT_SOB,
                TEST_OUT_SOB,
                None,
                7,
            )
            .unwrap();
            assert_eq!(sum.total_bytes, len as usize);
            assert_eq!(sum.sob_incs, 3);
            assert_eq!(sum.timestamps, 2);
            assert_eq!(sum.nops, ((len - 96) / 8) as usize);
        }

        let words = build_hbm_fenced_program(
            65_536,
            16,
            TEST_WAIT_SOB,
            640,
            TEST_OUT_SOB,
            TEST_TS_VA,
            11,
        )
        .unwrap();
        let sum = audit_qprobe_hbm_program(
            &words,
            TEST_TS_VA,
            QPROBE_TS_BYTES,
            TEST_WAIT_SOB,
            TEST_OUT_SOB,
            Some(640),
            11,
        )
        .unwrap();
        assert_eq!(sum.fences, 16);
        assert_eq!(sum.mon_arms, 16);

        // Tamper: wrong monitor row, missing SWTC, first-128 MiB timestamp.
        let mut bad_mon = words.clone();
        bad_mon[2] = WTD_QPROBE_SM2_MON_ARM;
        assert!(audit_qprobe_hbm_program(
            &bad_mon,
            TEST_TS_VA,
            QPROBE_TS_BYTES,
            TEST_WAIT_SOB,
            TEST_OUT_SOB,
            Some(640),
            11
        )
        .is_err());

        let mut no_swtc = words.clone();
        let n = no_swtc.len();
        no_swtc[n - 3] = PKT_MSG_LONG_EB_MB_CTL;
        assert!(audit_qprobe_hbm_program(
            &no_swtc,
            TEST_TS_VA,
            QPROBE_TS_BYTES,
            TEST_WAIT_SOB,
            TEST_OUT_SOB,
            Some(640),
            11
        )
        .is_err());

        let mut bad_ts = words.clone();
        bad_ts[8] = 0x0000_1000;
        assert!(audit_qprobe_hbm_program(
            &bad_ts,
            TEST_TS_VA,
            QPROBE_TS_BYTES,
            TEST_WAIT_SOB,
            TEST_OUT_SOB,
            Some(640),
            11
        )
        .is_err());
    }

    #[test]
    fn fake_qprobe_catches_sob_overflow_0x8000_7fff_and_invalid_owner_cmd() {
        let plan = fast_plan(0, false);
        let mut card = FakeQprobeCard::new(plan.clone(), FakeMode::NormalYes);
        card.write_sob(SOB_WAIT_IDX, SOB_ADD_ONE).unwrap();
        let err = card.write_sob(SOB_WAIT_IDX, 0x8000_7fff).unwrap_err();
        assert!(err.to_string().contains("card reset"), "{err}");

        // Invalid owner rank rejected at publish_bind (matching firmware).
        let mut card2 = FakeQprobeCard::new(plan, FakeMode::NormalYes);
        card2.write_owner(n::Owner {
            cookie: 1,
            role: n::NIC_UP,
            arc: card2.ctrl.arc,
            rank: 0,
            engines: 1,
            ..Default::default()
        });
        card2.write_wtd_lease(WtdLease::default());
        card2.publish_bind(1);
        assert_eq!(card2.ctrl.state, n::FAULT);
        assert_eq!(card2.ctrl.fault, 3);
    }
}
