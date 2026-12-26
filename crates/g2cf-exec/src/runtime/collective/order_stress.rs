// SPDX-License-Identifier: MIT OR Apache-2.0
//! Two-card payload-before-SOB ordering stress test (`g2cf-net order-stress`).
//!
//! Answers on two HL-225 cards — using the **existing pinned `nic-up-wtd`
//! (`0d277545`) image with zero new firmware** — whether the last byte (as well
//! as middle, first, and sampled full payload bytes) of an RDMA write is always
//! visible to an on-card consumer the instant `SOB_REMOTE_ARRIVAL` fires, with
//! and without heavy concurrent HBM load on the receiving card.
//!
//! Architecture:
//! - **Pre-stress link & physical wiring proof:** Verifies sysfs `ACTIVE/LinkUp`,
//!   `GET_CONTEXT` port masks, `QUERY_PORT`, reciprocal `HLS2_MAP` port wiring,
//!   and an isolated 64 B probe across all 6 directed links between `(M0, M1)`
//!   (catching down or miswired links on previously untested modules `1` and `2`
//!   before sending any stress traffic).
//! - **On-card consumer (`DCORE0_EDMA_0`):** Batches `BATCH_SIZE = 64` chained
//!   exchanges into one reusable static `compute_edma` QMAN program (`7,192 B` <
//!   `8,192 B` `STATIC_DESC` limit). On 1-port cases each step reads `last`,
//!   `mid`, `first` 128 B lines; on 3-port cases each step rotates across all
//!   three stripe ends (`stripe0_end`, `stripe1_end`, `last`) plus `mid`/`first`
//!   so every stripe end gets the tightest slot (first DMA right after
//!   `CP_FENCE3`) on `>= 25%` of exchanges (`last` on 100%, `stripe0_end` and
//!   `stripe1_end` on 75% of exchanges), plus a full-buffer copy on step 63.
//! - **Concurrent HBM load (`DCORE0_EDMA_1` .. `DCORE2_EDMA_0`):** When
//!   `hbm_load == true`, the other 4 `compute_edma` engines launch an immediate
//!   HBM->HBM `LIN_DMA` burst sized from the case's expected transfer time with
//!   a `>= 2x` safety margin (`20..189 MiB/engine/step` across `1..=3` copies of
//!   up to `64 MiB` each, based on Tier A `831.7 GB/s` / 5 ≈ `166 GB/s` per
//!   engine) and re-trigger on every `SOB_SNAP_DONE >= g` (`g = 1..64`). Each
//!   load engine increments its own dedicated completion SOB (`SOB 8..=11`)
//!   after its step-`i` burst finishes; the host reads all four SOBs *after*
//!   observing `SOB_SNAP_DONE >= i + 1` (so any delay can only under-count) and
//!   requires `>= 95%` proven overlap (`load_active / iters`) to count as PASS.
//! - **Distinct payload per iteration:** Sender cycles across `R = 8..16`
//!   pre-uploaded slots whose byte bijection differs at **every single byte
//!   position** between consecutive iterations and from initial poison, so any
//!   stale byte is always caught.
//! - **4-run 103,552-exchange suite (`--run 1..4`):** Each run stays below
//!   `NET_MAX_PULSES = 32,767` sends/port (`<= 26,113` pulses/port) and under a
//!   hard wall-clock deadline (default `60 s`), draining queues on every exit
//!   and error path.
//!
//! Exit codes:
//! - `0`: PASS (0 violations, `>= 95%` proven HBM load overlap on all load cases, queues drained)
//! - `1`: CLI / configuration error (no card opened)
//! - `2`: VIOLATION (1+ ordering violations detected, queues drained — never hidden by later HW/load errors)
//! - `3`: HW_ERROR (link / wiring / ARC / IB / timeout / stop error, 0 violations, queues drained)
//! - `4`: NOT_DRAINED (receiver `compute_edma` queue failed to drain before exit)
//! - `5`: INCONCLUSIVE (0 violations, 0 HW errors, queues drained, but `< 95%` proven load overlap)

use super::collectives::plan_stripes;
use super::nic_card::{
    G2CF_MON_BASE, G2CF_SOB_BASE, LocalNicCard, MonitorArmConfig, NIC_WTD_SHA256,
    check_not_stopped, is_mon_status_armed_for_sob,
};
use super::nic_wtd::{WtdFabric, WtdSendDesc};
use super::uverbs::{
    CardHealthSnapshot, discover_cards_sysfs, format_runner_reset_check, verify_post_close_health,
    verify_pre_open_operational,
};
use crate::packets::{Job, qman_fence3, qman_nop};
use g2cf_proto::network::{
    MAX_PULSES as NET_MAX_PULSES,
    sm2::{SM2_BASE_64, SOB_ADD_ONE, sm2_mon_arm_lbw64, sob_set},
    topology::{HLS2_MODULES, ScaleUpLink, hls2_peer_links},
    wtd::{safe_hbm_pool, safe_sram_pool},
};
use std::fmt::Write as _;
use std::time::{Duration, Instant};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Exit codes for `g2cf-net order-stress`.
pub const EXIT_PASS: u8 = 0;
pub const EXIT_VIOLATION: u8 = 2;
pub const EXIT_HW_ERROR: u8 = 3;
pub const EXIT_NOT_DRAINED: u8 = 4;
pub const EXIT_INCONCLUSIVE: u8 = 5;

/// Minimum required percentage of iterations with proven concurrent 4-eDMA HBM load.
pub const LOAD_OVERLAP_MIN_PCT: u64 = 95;

/// Exchanges chained per `compute_edma` static QMAN dispatch (`7,192 B < 8,192 B`).
pub const BATCH_SIZE: u32 = 64;
/// Per-card `global_hbm` allocation (`528 MiB`, strictly above first-128 MiB guard):
/// `12 MiB` fixed buffers + `4 engines x (64 MiB src + 64 MiB dst) = 524 MiB < 528 MiB`.
pub const STRESS_HBM_BYTES: u32 = 528 << 20;
/// Maximum payload size supported by the 5 MiB receive & snapshot slots (`4 MiB + 64 KiB`).
pub const MAX_PAYLOAD_BYTES: u32 = (4 << 20) + (64 << 10);

// Receiver HBM layout (inside 528 MiB `global_hbm`, all 4096-byte aligned).
const WIRING_PROBE_OFF: u64 = 4096;
const RX_BUF_OFF: u64 = 1 << 20; // +1 MiB .. +6 MiB (5 MiB)
const FULL_SNAP_OFF: u64 = 6 << 20; // +6 MiB .. +11 MiB (5 MiB)
const SNAP_BUF_OFF: u64 = 11 << 20; // +11 MiB .. +12 MiB (1 MiB; batch needs 24 KiB)
const LOAD_BASE_OFF: u64 = 12 << 20; // +12 MiB .. +524 MiB (4 engines x (64 MiB src + 64 MiB dst))
const LOAD_SLOT_BYTES: u64 = 64 << 20;
const MAX_LOAD_COPIES_PER_STEP: u32 = 3; // fits inside 7,192 B static program (1,786 <= 1,798 words)

// Sender HBM layout (inside `global_hbm`).
const TX_RING_OFF: u64 = 1 << 20; // +1 MiB .. +49 MiB (up to 48 MiB)

// Receiver SRAM layout (inside usable 47 MiB SRAM under `nic-wtd.json`).
const SRAM_RX_BUF_OFF: u64 = 1 << 20; // +1 MiB .. +6 MiB (5 MiB)

// Private SM2 SOB indices inside `nic-wtd.json` (`g2cf_sos` 512..527, 16 SOBs).
const SOB_REMOTE_ARRIVAL: u32 = 0; // SM2 512: NIC RXE increments +1 per active port
const SOB_SNAP_DONE: u32 = 1; // SM2 513: DCORE0_EDMA_0 increments +1 (EB=1) per exchange
const SOB_LOAD_DONE: u32 = 2; // SM2 514: engines 1..4 increment +1 at batch end when hbm_load == false
const SOB_WIRING_PROBE: u32 = 3; // SM2 515: pre-stress 6-link physical wiring proof
// SOBs 4..=6 (SM2 516..=518): reserved by WtdFabric for 2-card local_ack_sob[0..3].
// SOBs 8..=11 (SM2 520..=523): dedicated per-engine load-step completion counters
// (DCORE0_EDMA_1..DCORE2_EDMA_0 each write +1 with EB=1 after every step's HBM burst).
const SOB_LOAD_STEP_BASE: u32 = 8;
const LOAD_ENGINES: u32 = 4;

// Private SM2 monitor indices inside `nic-wtd.json` (`g2cf_monitors` 640..663).
const MON_CONSUMER: u32 = 0; // SM2 MON 640 -> DCORE0_EDMA_0 CP_FENCE3
// SM2 MON 641..=644 -> DCORE0_EDMA_1..DCORE2_EDMA_0 CP_FENCE3 (when hbm_load == true)

const LINE_BYTES: u32 = 128;
const SNAP_STRIDE_BYTES: u32 = 3 * LINE_BYTES; // last (128) + mid (128) + first (128) = 384 B
const MAX_PRINTED_VIOLATIONS: usize = 64;

// QMAN packet encodings (Tier B gaudi2_packets.h).
const PKT_LIN_DMA_MB: u32 = 0x8900_0000;
const PKT_MSG_LONG_MB: u32 = 0x8300_0000;
const PKT_MSG_LONG_EB_MB: u32 = 0xa300_0000;

/// Destination memory aperture on the receiving card.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DstMemory {
    Hbm,
    Sram,
}

impl DstMemory {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hbm => "HBM",
            Self::Sram => "SRAM",
        }
    }
}

/// Which preset run of the 103,552-exchange suite to execute.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StressRun {
    /// Run 1: HBM destination, 1-port, no-load + heavy HBM load (26,048 exchanges).
    Run1,
    /// Run 2: HBM destination, 3-port striped, no-load + heavy HBM load (26,048 exchanges).
    Run2,
    /// Run 3: HBM destination, heavy HBM load soak, mixed 1-port & 3-port up to 4 MiB+3 B (26,112 exchanges).
    Run3,
    /// Run 4: SRAM destination, 1-port & 3-port, no-load + heavy HBM load (25,344 exchanges).
    Run4,
    /// Quick smoke run covering all 4 axes in 896 exchanges (~1–2 s).
    Smoke,
}

impl StressRun {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "1" | "run1" => Ok(Self::Run1),
            "2" | "run2" => Ok(Self::Run2),
            "3" | "run3" => Ok(Self::Run3),
            "4" | "run4" => Ok(Self::Run4),
            "smoke" => Ok(Self::Smoke),
            other => Err(format!(
                "invalid --run '{other}' (expected 1, 2, 3, 4, or smoke)"
            )
            .into()),
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Run1 => "1 (HBM, 1-port, no-load + HBM-load)",
            Self::Run2 => "2 (HBM, 3-port, no-load + HBM-load)",
            Self::Run3 => "3 (HBM, heavy HBM-load soak, 1p+3p up to 4MiB+3B)",
            Self::Run4 => "4 (SRAM, 1p+3p, no-load + HBM-load)",
            Self::Smoke => "smoke (all axes, 896 exchanges)",
        }
    }

    pub fn cases(self) -> Vec<StressCase> {
        let c = |name: &'static str,
                 dst: DstMemory,
                 ports: u8,
                 bytes: u32,
                 hbm_load: bool,
                 iters: u32| StressCase {
            name,
            dst,
            ports,
            bytes,
            hbm_load,
            iters,
        };
        match self {
            Self::Run1 => vec![
                c("hbm_1p_64B_noload", DstMemory::Hbm, 1, 64, false, 2048),
                c("hbm_1p_64B_load", DstMemory::Hbm, 1, 64, true, 4096),
                c("hbm_1p_65B_noload", DstMemory::Hbm, 1, 65, false, 1024),
                c("hbm_1p_65B_load", DstMemory::Hbm, 1, 65, true, 2048),
                c("hbm_1p_4099B_noload", DstMemory::Hbm, 1, 4099, false, 1024),
                c("hbm_1p_4099B_load", DstMemory::Hbm, 1, 4099, true, 4096),
                c("hbm_1p_65537B_noload", DstMemory::Hbm, 1, 65_537, false, 1024),
                c("hbm_1p_65537B_load", DstMemory::Hbm, 1, 65_537, true, 4096),
                c("hbm_1p_256KiB_noload", DstMemory::Hbm, 1, 262_144, false, 512),
                c("hbm_1p_256KiB_load", DstMemory::Hbm, 1, 262_144, true, 2048),
                c("hbm_1p_1MiB3B_noload", DstMemory::Hbm, 1, (1 << 20) + 3, false, 256),
                c("hbm_1p_1MiB3B_load", DstMemory::Hbm, 1, (1 << 20) + 3, true, 2048),
                c("hbm_1p_3MiB3B_noload", DstMemory::Hbm, 1, (3 << 20) + 3, false, 256),
                c("hbm_1p_3MiB3B_load", DstMemory::Hbm, 1, (3 << 20) + 3, true, 1472),
            ],
            Self::Run2 => vec![
                c("hbm_3p_64B_noload", DstMemory::Hbm, 3, 64, false, 2048),
                c("hbm_3p_64B_load", DstMemory::Hbm, 3, 64, true, 4096),
                c("hbm_3p_65B_noload", DstMemory::Hbm, 3, 65, false, 1024),
                c("hbm_3p_65B_load", DstMemory::Hbm, 3, 65, true, 2048),
                c("hbm_3p_4099B_noload", DstMemory::Hbm, 3, 4099, false, 1024),
                c("hbm_3p_4099B_load", DstMemory::Hbm, 3, 4099, true, 4096),
                c("hbm_3p_65537B_noload", DstMemory::Hbm, 3, 65_537, false, 1024),
                c("hbm_3p_65537B_load", DstMemory::Hbm, 3, 65_537, true, 4096),
                c("hbm_3p_256KiB_noload", DstMemory::Hbm, 3, 262_144, false, 512),
                c("hbm_3p_256KiB_load", DstMemory::Hbm, 3, 262_144, true, 2048),
                c("hbm_3p_1MiB3B_noload", DstMemory::Hbm, 3, (1 << 20) + 3, false, 256),
                c("hbm_3p_1MiB3B_load", DstMemory::Hbm, 3, (1 << 20) + 3, true, 2048),
                c("hbm_3p_3MiB3B_noload", DstMemory::Hbm, 3, (3 << 20) + 3, false, 256),
                c("hbm_3p_3MiB3B_load", DstMemory::Hbm, 3, (3 << 20) + 3, true, 1472),
            ],
            Self::Run3 => vec![
                c("soak_1p_64B_load", DstMemory::Hbm, 1, 64, true, 2048),
                c("soak_3p_129B_load", DstMemory::Hbm, 3, 129, true, 2048),
                c("soak_1p_4096B_load", DstMemory::Hbm, 1, 4096, true, 2048),
                c("soak_3p_8195B_load", DstMemory::Hbm, 3, 8195, true, 3072),
                c("soak_3p_35840B_load", DstMemory::Hbm, 3, 35_840, true, 4096),
                c("soak_1p_35840B_load", DstMemory::Hbm, 1, 35_840, true, 2048),
                c("soak_3p_65536B_load", DstMemory::Hbm, 3, 65_536, true, 4096),
                c("soak_1p_524291B_load", DstMemory::Hbm, 1, 524_291, true, 2048),
                c("soak_3p_2MiB3B_load", DstMemory::Hbm, 3, (2 << 20) + 3, true, 2560),
                c("soak_3p_4MiB3B_load", DstMemory::Hbm, 3, (4 << 20) + 3, true, 1024),
                c("soak_1p_4MiB3B_load", DstMemory::Hbm, 1, (4 << 20) + 3, true, 1024),
            ],
            Self::Run4 => vec![
                c("sram_1p_64B_noload", DstMemory::Sram, 1, 64, false, 1024),
                c("sram_1p_64B_load", DstMemory::Sram, 1, 64, true, 2048),
                c("sram_3p_65B_noload", DstMemory::Sram, 3, 65, false, 1024),
                c("sram_3p_65B_load", DstMemory::Sram, 3, 65, true, 2048),
                c("sram_1p_4099B_noload", DstMemory::Sram, 1, 4099, false, 1024),
                c("sram_1p_4099B_load", DstMemory::Sram, 1, 4099, true, 2048),
                c("sram_3p_4099B_load", DstMemory::Sram, 3, 4099, true, 2048),
                c("sram_1p_65537B_load", DstMemory::Sram, 1, 65_537, true, 2048),
                c("sram_3p_65537B_load", DstMemory::Sram, 3, 65_537, true, 4096),
                c("sram_3p_256KiB_load", DstMemory::Sram, 3, 262_144, true, 2048),
                c("sram_1p_1MiB3B_load", DstMemory::Sram, 1, (1 << 20) + 3, true, 2048),
                c("sram_3p_1MiB3B_load", DstMemory::Sram, 3, (1 << 20) + 3, true, 2048),
                c("sram_1p_3MiB3B_load", DstMemory::Sram, 1, (3 << 20) + 3, true, 768),
                c("sram_3p_3MiB3B_load", DstMemory::Sram, 3, (3 << 20) + 3, true, 1024),
            ],
            Self::Smoke => vec![
                c("smoke_hbm_1p_64B_noload", DstMemory::Hbm, 1, 64, false, 64),
                c("smoke_hbm_1p_65B_load", DstMemory::Hbm, 1, 65, true, 64),
                c("smoke_hbm_3p_4099B_load", DstMemory::Hbm, 3, 4099, true, 128),
                c("smoke_hbm_3p_65537B_load", DstMemory::Hbm, 3, 65_537, true, 128),
                c("smoke_hbm_1p_1MiB3B_load", DstMemory::Hbm, 1, (1 << 20) + 3, true, 64),
                c("smoke_hbm_3p_3MiB3B_load", DstMemory::Hbm, 3, (3 << 20) + 3, true, 64),
                c("smoke_sram_1p_65B_load", DstMemory::Sram, 1, 65, true, 128),
                c("smoke_sram_3p_65537B_load", DstMemory::Sram, 3, 65_537, true, 128),
                c("smoke_sram_3p_1MiB3B_load", DstMemory::Sram, 3, (1 << 20) + 3, true, 128),
            ],
        }
    }
}

/// One stress case inside a run.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StressCase {
    pub name: &'static str,
    pub dst: DstMemory,
    pub ports: u8,
    pub bytes: u32,
    pub hbm_load: bool,
    pub iters: u32,
}

/// Per-step HBM load burst plan sized from the case's expected transfer time.
///
/// An HL-225 measured `831.719 GB/s` across
/// all 5 `compute_edma` engines (`~166.3 GB/s` per engine). We size each load burst for
/// a `2x` margin over conservative expected exchange time (`50 µs` 1p / `80 µs` 3p base +
/// wire at `10 GB/s` per active port) using an upper-bound `200 GB/s` per load engine
/// (`~2.4x` actual margin at `166.3 GB/s`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HbmLoadPlan {
    /// Conservative expected single-exchange duration (`µs`).
    pub est_exch_us: u32,
    /// Target minimum load burst duration (`µs`).
    pub target_load_us: u32,
    /// Number of `LIN_DMA` copies emitted per load engine per step (`1..=3`).
    pub copies_per_step: u32,
    /// Bytes per `LIN_DMA` copy (`128 B` aligned, `<= 64 MiB`).
    pub copy_bytes: u32,
    /// Total bytes copied per load engine per step (`copies_per_step * copy_bytes`).
    pub total_bytes_per_engine: u32,
    /// Estimated actual load duration (`µs`) at Tier A `166.3 GB/s` per engine.
    pub est_load_us: u32,
}

impl StressCase {
    /// Distinct pre-uploaded sender payload ring slots (`R >= 8`).
    pub const fn tx_ring_slots(&self) -> usize {
        if self.bytes <= 262_144 { 16 } else { 8 }
    }

    /// Stride in bytes between consecutive pre-uploaded sender slots (4096 B aligned).
    pub const fn tx_slot_stride(&self) -> u64 {
        let aligned = (self.bytes as u64).div_ceil(4096) * 4096;
        if aligned < 4096 { 4096 } else { aligned }
    }

    /// Case-adaptive HBM load burst schedule sized from `(self.bytes, self.ports)`
    /// so all 4 load engines stay active throughout the entire arrival & snapshot window.
    pub const fn load_plan(&self) -> HbmLoadPlan {
        // Generous upper-bound host + NIC ARC + SM2 + eDMA overhead (µs).
        let base_us: u32 = if self.ports == 1 { 50 } else { 80 };
        // Conservative wire serialization at 10 GB/s per active port (10,000 B/µs/port).
        let rate_b_per_us = 10_000u32 * (self.ports as u32);
        let wire_us = self.bytes.div_ceil(rate_b_per_us);
        let est_exch_us = base_us + wire_us;
        let target_load_us = 2 * est_exch_us;

        // Size at fast 200 GB/s (200,000 B/µs) per load engine so measured 166.3 GB/s
        // gives ~2.4x margin. Round up to 1 MiB, clamped to [16 MiB .. 3 * 64 MiB].
        let raw_bytes = (target_load_us as u64) * 200_000;
        let one_mib = 1u64 << 20;
        let min_bytes = 16 * one_mib;
        let max_bytes = (MAX_LOAD_COPIES_PER_STEP as u64) * LOAD_SLOT_BYTES;
        let rounded = raw_bytes.div_ceil(one_mib) * one_mib;
        let clamped = if rounded < min_bytes {
            min_bytes
        } else if rounded > max_bytes {
            max_bytes
        } else {
            rounded
        };
        let total_req = clamped as u32;
        let slot_u32 = LOAD_SLOT_BYTES as u32;
        let copies_per_step = total_req.div_ceil(slot_u32);
        let raw_chunk = total_req.div_ceil(copies_per_step);
        let aligned_chunk = raw_chunk.div_ceil(LINE_BYTES) * LINE_BYTES;
        let copy_bytes = if aligned_chunk > slot_u32 {
            slot_u32
        } else {
            aligned_chunk
        };
        let total_bytes_per_engine = copies_per_step * copy_bytes;
        let est_load_us = ((total_bytes_per_engine as u64) / 166_300) as u32;

        HbmLoadPlan {
            est_exch_us,
            target_load_us,
            copies_per_step,
            copy_bytes,
            total_bytes_per_engine,
            est_load_us,
        }
    }

    /// 128-byte-aligned full-buffer snapshot length (`>= self.bytes`).
    pub const fn aligned_full_bytes(&self) -> u32 {
        self.bytes.div_ceil(LINE_BYTES) * LINE_BYTES
    }

    /// Number of 64-exchange batches in this case.
    pub const fn batches(&self) -> u32 {
        self.iters / BATCH_SIZE
    }
}

/// One of the 3 on-card 128 B probe slots captured by `DCORE0_EDMA_0` per iteration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProbeSlot {
    pub probe: ProbeKind,
    pub line_base: u32,
    pub key_off: u32,
}

/// Exact 3-slot 128 B probe schedule for `step_in_batch` (`0..BATCH_SIZE`).
///
/// Shared by **both** the QMAN packet encoder (`build_consumer_and_load_programs`)
/// and the snapshot verifier (`check_batch_snapshots`) so the two can never drift.
/// - `1 port`: `[Last, Mid, First]` on every step.
/// - `3 ports`: 4-phase rotation so all three stripe ends (`stripe0_end`,
///   `stripe1_end`, `last`) take slot 0 (the tightest DMA right after `CP_FENCE3`)
///   in `>= 25%` of exchanges, with `last` on 100% and `stripe0_end`/`stripe1_end`
///   on 75% of exchanges, plus `mid`/`first` on 25% — with zero extra program bytes.
pub fn probe_schedule_for_step(case: &StressCase, step_in_batch: u32) -> Result<[ProbeSlot; 3]> {
    let slot = |probe: ProbeKind, key_off: u32| ProbeSlot {
        probe,
        line_base: key_off & !(LINE_BYTES - 1),
        key_off,
    };
    let last_off = case.bytes - 1;
    let mid_off = case.bytes / 2;
    let first_off = 0u32;
    if case.ports == 1 {
        return Ok([
            slot(ProbeKind::Last, last_off),
            slot(ProbeKind::Mid, mid_off),
            slot(ProbeKind::First, first_off),
        ]);
    }
    let stripes = plan_stripes(case.bytes, usize::from(case.ports), 1)?;
    if stripes.len() != 3 {
        return Err(format!(
            "case {} expected 3 stripes for 3-port probe schedule, got {}",
            case.name,
            stripes.len()
        )
        .into());
    }
    let s0_last = stripes[0].0 + stripes[0].1 - 1;
    let s1_last = stripes[1].0 + stripes[1].1 - 1;
    let s2_last = stripes[2].0 + stripes[2].1 - 1;
    debug_assert_eq!(s2_last, last_off);

    Ok(match step_in_batch & 3 {
        0 => [
            slot(ProbeKind::Last, s2_last),
            slot(ProbeKind::Mid, mid_off),
            slot(ProbeKind::First, first_off),
        ],
        1 => [
            slot(ProbeKind::Stripe0End, s0_last),
            slot(ProbeKind::Stripe1End, s1_last),
            slot(ProbeKind::Last, s2_last),
        ],
        2 => [
            slot(ProbeKind::Stripe1End, s1_last),
            slot(ProbeKind::Last, s2_last),
            slot(ProbeKind::Stripe0End, s0_last),
        ],
        _ => [
            slot(ProbeKind::Last, s2_last),
            slot(ProbeKind::Stripe0End, s0_last),
            slot(ProbeKind::Stripe1End, s1_last),
        ],
    })
}

/// CLI / runner configuration for `g2cf-net order-stress`.
#[derive(Clone, Debug)]
pub struct OrderStressConfig {
    pub sender_module: u8,
    pub receiver_module: u8,
    pub run: StressRun,
    pub timeout_secs: u64,
    pub dry_run: bool,
    pub stop_on_violation: bool,
    pub wtd_sha: Option<String>,
}

impl Default for OrderStressConfig {
    fn default() -> Self {
        Self {
            sender_module: 0,
            receiver_module: 1,
            run: StressRun::Run1,
            timeout_secs: 60,
            dry_run: false,
            stop_on_violation: false,
            wtd_sha: None,
        }
    }
}

/// Validated, self-describing execution plan for one `order-stress` invocation.
#[derive(Clone, Debug)]
pub struct OrderStressPlan {
    pub sender_module: u8,
    pub receiver_module: u8,
    pub forward_links: [ScaleUpLink; 3],
    pub reverse_links: [ScaleUpLink; 3],
    pub run: StressRun,
    pub cases: Vec<StressCase>,
    pub total_exchanges: u32,
    pub total_full_compares: u32,
    pub max_pulses_per_port: u32,
    pub timeout_secs: u64,
    pub stop_on_violation: bool,
    pub expected_sha256: String,
}

impl OrderStressPlan {
    pub fn build(cfg: &OrderStressConfig) -> Result<Self> {
        if usize::from(cfg.sender_module) >= HLS2_MODULES
            || usize::from(cfg.receiver_module) >= HLS2_MODULES
            || cfg.sender_module == cfg.receiver_module
        {
            return Err(format!(
                "invalid module pair ({}, {}): expected two distinct HLS2 modules in 0..{HLS2_MODULES}",
                cfg.sender_module, cfg.receiver_module
            )
            .into());
        }
        if !(5..=120).contains(&cfg.timeout_secs) {
            return Err(format!(
                "invalid --timeout-s {}: must be in 5..=120",
                cfg.timeout_secs
            )
            .into());
        }
        let forward_links = hls2_peer_links(cfg.sender_module, cfg.receiver_module)
            .map_err(|e| format!("hls2_peer_links({} -> {}): {e:?}", cfg.sender_module, cfg.receiver_module))?;
        let reverse_links = hls2_peer_links(cfg.receiver_module, cfg.sender_module)
            .map_err(|e| format!("hls2_peer_links({} -> {}): {e:?}", cfg.receiver_module, cfg.sender_module))?;
        for sub in 0..3 {
            if forward_links[sub].remote_port != reverse_links[sub].local_port
                || reverse_links[sub].remote_port != forward_links[sub].local_port
            {
                return Err("asymmetric HLS2 wiring table entry".into());
            }
        }

        let cases = cfg.run.cases();
        let mut total_exchanges = 0u32;
        let mut total_full_compares = 0u32;
        let mut port_pulses = [1u32; 3]; // +1 per port for initial isolated wiring proof
        for case in &cases {
            if case.bytes < 64 || case.bytes > MAX_PAYLOAD_BYTES {
                return Err(format!("case {} bytes {} out of 64..={MAX_PAYLOAD_BYTES}", case.name, case.bytes).into());
            }
            if !matches!(case.ports, 1 | 3) {
                return Err(format!("case {} ports {} must be 1 or 3", case.name, case.ports).into());
            }
            if case.iters == 0 || !case.iters.is_multiple_of(BATCH_SIZE) {
                return Err(format!("case {} iters {} must be a nonzero multiple of {BATCH_SIZE}", case.name, case.iters).into());
            }
            let tx_span = case.tx_slot_stride() * (case.tx_ring_slots() as u64);
            if TX_RING_OFF + tx_span > u64::from(STRESS_HBM_BYTES) {
                return Err(format!("case {} sender ring exceeds {STRESS_HBM_BYTES} B HBM", case.name).into());
            }
            total_exchanges = total_exchanges
                .checked_add(case.iters)
                .ok_or("exchange count overflow")?;
            total_full_compares = total_full_compares
                .checked_add(case.batches())
                .ok_or("full-compare count overflow")?;
            for pulse in port_pulses.iter_mut().take(usize::from(case.ports)) {
                *pulse = pulse
                    .checked_add(case.iters)
                    .ok_or("pulse count overflow")?;
            }
        }
        let max_pulses_per_port = *port_pulses.iter().max().unwrap();
        if max_pulses_per_port > NET_MAX_PULSES {
            return Err(format!(
                "run {} requires {max_pulses_per_port} pulses on one port, exceeding nic-up-wtd NET_MAX_PULSES={NET_MAX_PULSES}",
                cfg.run.label()
            )
            .into());
        }

        Ok(Self {
            sender_module: cfg.sender_module,
            receiver_module: cfg.receiver_module,
            forward_links,
            reverse_links,
            run: cfg.run,
            cases,
            total_exchanges,
            total_full_compares,
            max_pulses_per_port,
            timeout_secs: cfg.timeout_secs,
            stop_on_violation: cfg.stop_on_violation,
            expected_sha256: cfg
                .wtd_sha
                .clone()
                .unwrap_or_else(|| NIC_WTD_SHA256.to_owned()),
        })
    }

    pub fn format_dry_run(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(
            s,
            "DRY-RUN g2cf-net order-stress (no device opened, zero wire traffic)"
        );
        let _ = writeln!(
            s,
            "  Card pair     : sender=module {} -> receiver=module {} (--modules {},{})",
            self.sender_module, self.receiver_module, self.sender_module, self.receiver_module
        );
        let _ = writeln!(
            s,
            "  HLS2 wiring   : Tier B HCL connectivity_autogen_HLS2.cpp (g2cf-proto/src/network/topology.rs)"
        );
        for l in &self.forward_links {
            let _ = writeln!(
                s,
                "    sub_nic {} : mod {} HW port {:>2} <-> mod {} HW port {:>2}",
                l.sub_nic, self.sender_module, l.local_port, self.receiver_module, l.remote_port
            );
        }
        let _ = writeln!(
            s,
            "  Firmware pin  : eng_g2cf_nic_scale_up.bin (existing nic-up-wtd, zero new firmware, sha256={})",
            self.expected_sha256
        );
        let _ = writeln!(
            s,
            "  SCAL override : crates/g2cf-exec/nic-wtd.json (g2cf_sos 512..527, g2cf_monitors 640..663)"
        );
        let _ = writeln!(
            s,
            "  Run preset    : --run {} | cases={} | exchanges={} | full_compares={} | max_pulses/port={}/{NET_MAX_PULSES}",
            self.run.label(),
            self.cases.len(),
            self.total_exchanges,
            self.total_full_compares,
            self.max_pulses_per_port
        );
        let _ = writeln!(
            s,
            "  On-card check : DCORE0_EDMA_0 fenced on SM2 MON[640] (SOB 512) reads 3x128B rotating probes (1p: last/mid/first; 3p: rotating stripe0_end/stripe1_end/last + mid/first) + 1/64 full copy"
        );
        let _ = writeln!(
            s,
            "  HBM load gen  : DCORE0_EDMA_1..DCORE2_EDMA_0 (4 engines, case-adaptive 20..189 MiB/eng/step for >=2x exchange time, per-engine overlap proven via SOB 520..523 >= 95%)"
        );
        let _ = writeln!(
            s,
            "  Memory map    : 528 MiB global_hbm (>=128 MiB guard) + 47 MiB SRAM; zero CQ4 HBM fetch, zero provoked faults"
        );
        let _ = writeln!(
            s,
            "  Time limit    : hard_deadline={} s | stop_on_violation={}",
            self.timeout_secs, self.stop_on_violation
        );
        let _ = writeln!(s, "  Pre-stress    : verify sysfs ACTIVE/LinkUp, GET_CONTEXT masks, QUERY_PORT, ARC bind probe, and 6-link isolated 64B wiring proof");
        let _ = writeln!(s, "  Cases:");
        for case in &self.cases {
            let lp = case.load_plan();
            let load_desc = if case.hbm_load {
                format!(
                    "on ({}x{}MiB ~{}us)",
                    lp.copies_per_step,
                    lp.copy_bytes >> 20,
                    lp.est_load_us
                )
            } else {
                "off".to_owned()
            };
            let _ = writeln!(
                s,
                "    - {:<24} dst={:<4} ports={} size={:>9}B load={:<19} iters={:>5} ({:>2} batches, {} tx slots)",
                case.name,
                case.dst.as_str(),
                case.ports,
                case.bytes,
                load_desc,
                case.iters,
                case.batches(),
                case.tx_ring_slots()
            );
        }
        let _ = writeln!(
            s,
            "  Exit codes    : 0=PASS (0 violations, >=95% load overlap) | 1=CLI error | 2=VIOLATION (drained) | 3=HW_ERROR (drained) | 4=NOT_DRAINED | 5=INCONCLUSIVE (<95% load overlap, drained)"
        );
        s
    }
}

/// Deterministic per-iteration payload byte bijection.
///
/// Because `0x37` is odd, `((slot + 1) * 0x37)` is unique for all `slot in 0..16`,
/// and distinct from `0xfe` (poison). Therefore **every single byte at every
/// offset `0..size`** differs between consecutive iterations and from initial poison!
#[inline]
pub const fn pattern_byte(case_seed: u8, slot: usize, offset: usize) -> u8 {
    let tag = ((slot as u8).wrapping_add(1)).wrapping_mul(0x37);
    let o0 = (offset as u8).wrapping_mul(0x9d);
    let o1 = ((offset >> 8) as u8).wrapping_mul(0x53);
    let o2 = ((offset >> 16) as u8).wrapping_mul(0x1f);
    tag ^ case_seed ^ o0 ^ o1 ^ o2 ^ 0x5c
}

/// Deterministic poison byte distinct from every payload slot `0..16` at every offset.
#[inline]
pub const fn poison_byte(case_seed: u8, offset: usize) -> u8 {
    let tag = 0xfeu8.wrapping_mul(0x37);
    let o0 = (offset as u8).wrapping_mul(0x9d);
    let o1 = ((offset >> 8) as u8).wrapping_mul(0x53);
    let o2 = ((offset >> 16) as u8).wrapping_mul(0x1f);
    tag ^ case_seed ^ o0 ^ o1 ^ o2 ^ 0x5c
}

/// Build one deterministic payload buffer for `(case_seed, slot, bytes)`.
pub fn build_payload(case_seed: u8, slot: usize, bytes: usize) -> Vec<u8> {
    (0..bytes)
        .map(|off| pattern_byte(case_seed, slot, off))
        .collect()
}

/// Build one poison buffer covering `bytes` (including trailing guard past unaligned tails).
pub fn build_poison(case_seed: u8, bytes: usize) -> Vec<u8> {
    (0..bytes).map(|off| poison_byte(case_seed, off)).collect()
}

/// Exact SM2 monitor-arm register value for short SOB `sob_id` and threshold `target` (`SOP = 0`, `>=`).
pub const fn encode_mon_arm(sob_id: u32, target: u32) -> u32 {
    let mask = 0xff ^ (1u32 << (sob_id & 7));
    ((sob_id >> 3) & 0xff) | (mask << 8) | (target << 17)
}

const fn pkt_msg_long(addr: u64, value: u32, eb: bool) -> [u32; 4] {
    let ctl = if eb { PKT_MSG_LONG_EB_MB } else { PKT_MSG_LONG_MB };
    [value, ctl, addr as u32, (addr >> 32) as u32]
}

const fn pkt_lin_dma(src: u64, dst: u64, bytes: u32) -> [u32; 6] {
    [
        bytes,
        PKT_LIN_DMA_MB,
        src as u32,
        (src >> 32) as u32,
        dst as u32,
        (dst >> 32) as u32,
    ]
}

/// Build the five equal-length per-engine static QMAN programs for one `BATCH_SIZE = 64`
/// batch on Receiver Card B's stock `compute_edma` cluster (`DCORE0_EDMA_0..DCORE2_EDMA_0`).
///
/// - Engine 0 (`DCORE0_EDMA_0`): fenced consumer reading 3 rotating 128 B probe lines
///   from [`probe_schedule_for_step`] on all 64 exchanges (plus full `aligned_full_bytes`
///   copy on step 63), incrementing `SOB_SNAP_DONE` (`EB=1`) after each step.
/// - Engines 1..4: when `case.hbm_load`, burst 0 immediately + 63 phase-locked HBM->HBM
///   bursts (`load_plan.copies_per_step x load_plan.copy_bytes`) triggered by
///   `SOB_SNAP_DONE >= 1..64`, each incrementing its own `SOB_LOAD_STEP_BASE + (r - 1)`
///   (`EB=1`) upon finishing each step's burst; otherwise NOPs + `SOB_LOAD_DONE += 1`.
pub fn build_consumer_and_load_programs(
    case: &StressCase,
    rx_va: u64,
    snap_va: u64,
    full_snap_va: u64,
    load_base_va: u64,
) -> Result<[Vec<u32>; 5]> {
    let full_bytes = case.aligned_full_bytes();
    if !rx_va.is_multiple_of(u64::from(LINE_BYTES))
        || !snap_va.is_multiple_of(u64::from(LINE_BYTES))
        || !full_snap_va.is_multiple_of(u64::from(LINE_BYTES))
        || !load_base_va.is_multiple_of(u64::from(LINE_BYTES))
    {
        return Err("all compute_edma LIN_DMA buffer bases must be 128-byte aligned".into());
    }

    let mon0_arm_addr = sm2_mon_arm_lbw64(G2CF_MON_BASE + MON_CONSUMER)
        .map_err(|e| format!("mon0_arm_addr: {e:?}"))?;
    let sob_snap_done_addr = SM2_BASE_64 + 4 * u64::from(G2CF_SOB_BASE + SOB_SNAP_DONE);
    let sob_load_done_addr = SM2_BASE_64 + 4 * u64::from(G2CF_SOB_BASE + SOB_LOAD_DONE);

    // Engine 0: consumer with rotating 3-slot 128 B probes.
    let mut eng0 = Vec::with_capacity(BATCH_SIZE as usize * 28 + 6);
    for i in 0..BATCH_SIZE {
        let target = (i + 1) * u32::from(case.ports);
        let arm = encode_mon_arm(G2CF_SOB_BASE + SOB_REMOTE_ARRIVAL, target);
        eng0.extend_from_slice(&pkt_msg_long(mon0_arm_addr, arm, true));
        eng0.extend_from_slice(&qman_fence3());
        let schedule = probe_schedule_for_step(case, i)?;
        let slot_dst = snap_va + u64::from(i) * u64::from(SNAP_STRIDE_BYTES);
        for (slot_idx, probe_slot) in schedule.iter().enumerate() {
            eng0.extend_from_slice(&pkt_lin_dma(
                rx_va + u64::from(probe_slot.line_base),
                slot_dst + (slot_idx as u64) * u64::from(LINE_BYTES),
                LINE_BYTES,
            ));
        }
        if i + 1 == BATCH_SIZE {
            eng0.extend_from_slice(&pkt_lin_dma(rx_va, full_snap_va, full_bytes));
        }
        eng0.extend_from_slice(&pkt_msg_long(sob_snap_done_addr, SOB_ADD_ONE, true));
    }

    let target_words = eng0.len();
    let program_bytes = u32::try_from(target_words * 4)?;
    if program_bytes >= (1 << 13) || !program_bytes.is_multiple_of(8) {
        return Err(format!(
            "consumer program_bytes {program_bytes} violates 13-bit STATIC_DESC limit (<8192 B)"
        )
        .into());
    }

    // Engines 1..4: case-adaptive concurrent HBM load generators (or idle NOPs).
    let lp = case.load_plan();
    let mut programs: [Vec<u32>; 5] = [eng0, Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for (idx, prog) in programs.iter_mut().enumerate().skip(1) {
        let r = idx as u32; // 1..=4
        prog.reserve(target_words);
        if case.hbm_load {
            let src = load_base_va + u64::from(r - 1) * (2 * LOAD_SLOT_BYTES);
            let dst = src + LOAD_SLOT_BYTES;
            let mon_arm_addr = sm2_mon_arm_lbw64(G2CF_MON_BASE + r)
                .map_err(|e| format!("mon{r}_arm_addr: {e:?}"))?;
            let step_sob_addr =
                SM2_BASE_64 + 4 * u64::from(G2CF_SOB_BASE + SOB_LOAD_STEP_BASE + (r - 1));
            // Burst 0 immediately on dispatch (no fence — HBM load runs before iter 0 arrives).
            for _ in 0..lp.copies_per_step {
                prog.extend_from_slice(&pkt_lin_dma(src, dst, lp.copy_bytes));
            }
            prog.extend_from_slice(&pkt_msg_long(step_sob_addr, SOB_ADD_ONE, true));
            for g in 1..BATCH_SIZE {
                let arm = encode_mon_arm(G2CF_SOB_BASE + SOB_SNAP_DONE, g);
                prog.extend_from_slice(&pkt_msg_long(mon_arm_addr, arm, false));
                prog.extend_from_slice(&qman_fence3());
                for _ in 0..lp.copies_per_step {
                    prog.extend_from_slice(&pkt_lin_dma(src, dst, lp.copy_bytes));
                }
                prog.extend_from_slice(&pkt_msg_long(step_sob_addr, SOB_ADD_ONE, true));
            }
        } else {
            prog.extend_from_slice(&pkt_msg_long(sob_load_done_addr, SOB_ADD_ONE, true));
        }
        if prog.len() > target_words || !(target_words - prog.len()).is_multiple_of(2) {
            return Err("load engine program length mismatch against consumer program".into());
        }
        while prog.len() < target_words {
            prog.extend_from_slice(&qman_nop());
        }
    }

    Ok(programs)
}

/// Which probe caught an ordering/data mismatch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProbeKind {
    Last,
    Stripe0End,
    Stripe1End,
    Mid,
    First,
    Guard,
    Full,
}

impl ProbeKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Last => "last",
            Self::Stripe0End => "stripe0_end",
            Self::Stripe1End => "stripe1_end",
            Self::Mid => "mid",
            Self::First => "first",
            Self::Guard => "guard",
            Self::Full => "full",
        }
    }
}

/// One detected ordering or data violation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Violation {
    pub case_name: &'static str,
    pub dst: DstMemory,
    pub bytes: u32,
    pub ports: u8,
    pub hbm_load: bool,
    pub iter: u32,
    pub probe: ProbeKind,
    pub offset: usize,
    pub got: u8,
    pub expected: u8,
    pub prev_expected: u8,
    pub stale_prev: bool,
}

impl Violation {
    pub fn format_line(&self) -> String {
        format!(
            "VIOLATION case={} dst={} size={} ports={} load={} iter={} probe={} offset={} got={:#04x} expected={:#04x} prev={:#04x} stale_prev={}",
            self.case_name,
            self.dst.as_str(),
            self.bytes,
            self.ports,
            if self.hbm_load { "on" } else { "off" },
            self.iter,
            self.probe.as_str(),
            self.offset,
            self.got,
            self.expected,
            self.prev_expected,
            self.stale_prev
        )
    }
}

/// Drain status recorded on exit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DrainState {
    NotNeeded,
    Drained,
    NotDrained,
}

impl DrainState {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NotNeeded => "DRAINED",
            Self::Drained => "DRAINED",
            Self::NotDrained => "NOT_DRAINED",
        }
    }
}

/// Record of one `load=on` case whose proven 4-eDMA HBM load overlap fell below 95%.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InconclusiveLoadCase {
    pub case_name: &'static str,
    pub load_active: u32,
    pub iters: u32,
}

impl InconclusiveLoadCase {
    pub fn format_line(&self) -> String {
        let pct = if self.iters == 0 {
            0.0
        } else {
            f64::from(self.load_active) * 100.0 / f64::from(self.iters)
        };
        format!(
            "LOW_LOAD case={} load_active={}/{} ({pct:.1}% < {LOAD_OVERLAP_MIN_PCT}%)",
            self.case_name, self.load_active, self.iters
        )
    }
}

/// Final structured outcome of `order-stress`.
#[derive(Clone, Debug)]
pub struct OrderStressOutcome {
    pub exchanges_completed: u32,
    pub full_compares_completed: u32,
    pub violations: Vec<Violation>,
    pub inconclusive_cases: Vec<InconclusiveLoadCase>,
    pub drain: DrainState,
    pub hw_error: Option<String>,
    pub elapsed: Duration,
}

impl OrderStressOutcome {
    /// Strict exit-code priority:
    /// 1. `4` (`NOT_DRAINED`) if receiver queue could not be drained.
    /// 2. `2` (`VIOLATION`) if >= 1 ordering violation was found (never hidden by later errors).
    /// 3. `3` (`HW_ERROR`) if a link/wiring/ARC/IB/timeout/stop error occurred with 0 violations.
    /// 4. `5` (`INCONCLUSIVE`) if 0 violations & 0 HW errors, but >= 1 load case had `< 95%` overlap.
    /// 5. `0` (`PASS`) otherwise.
    pub fn exit_code(&self) -> u8 {
        if self.drain == DrainState::NotDrained {
            EXIT_NOT_DRAINED
        } else if !self.violations.is_empty() {
            EXIT_VIOLATION
        } else if self.hw_error.is_some() {
            EXIT_HW_ERROR
        } else if !self.inconclusive_cases.is_empty() {
            EXIT_INCONCLUSIVE
        } else {
            EXIT_PASS
        }
    }
}

/// Verify a single batch's `snap_buf` (`64 x 384 B`) and `full_snap_buf` (`aligned_full_bytes`).
///
/// Uses [`probe_schedule_for_step`] so every slot is checked against the exact line
/// (including lines shared by two stripes on small 3-port transfers) and trailing guard
/// bytes `[size..last_line_end)` on `ProbeKind::Last` (present on 100% of iterations),
/// plus a full byte-for-byte compare on step `BATCH_SIZE - 1`.
pub fn check_batch_snapshots(
    case: &StressCase,
    case_seed: u8,
    batch_start_iter: u32,
    snap_buf: &[u8],
    full_snap_buf: &[u8],
) -> Vec<Violation> {
    let mut violations = Vec::new();
    let size = case.bytes as usize;
    let slots = case.tx_ring_slots();
    let line = LINE_BYTES as usize;

    for i in 0..BATCH_SIZE as usize {
        let iter = batch_start_iter + i as u32;
        let cur_slot = (iter as usize) % slots;
        let prev_slot = (iter > 0).then(|| ((iter - 1) as usize) % slots);
        let prev_at = |off: usize| match prev_slot {
            Some(ps) => pattern_byte(case_seed, ps, off),
            None => poison_byte(case_seed, off),
        };
        let schedule = probe_schedule_for_step(case, i as u32)
            .expect("validated StressCase must produce valid probe schedule");
        let base = i * SNAP_STRIDE_BYTES as usize;
        let slices = [
            &snap_buf[base..base + line],
            &snap_buf[base + line..base + 2 * line],
            &snap_buf[base + 2 * line..base + 3 * line],
        ];

        // Pass 1: check each slot's exact key byte FIRST so even when two stripes share a
        // 128 B line (e.g. 64 B, 65 B, 129 B), each stripe-end mismatch gets its exact ProbeKind.
        let mut reported_key_offs: [Option<usize>; 3] = [None; 3];
        let mut slot_has_violation = [false; 3];
        for (slot_idx, ps) in schedule.iter().enumerate() {
            let line_base = ps.line_base as usize;
            let key_off = ps.key_off as usize;
            let key_got = slices[slot_idx][key_off - line_base];
            let key_exp = pattern_byte(case_seed, cur_slot, key_off);
            if key_got != key_exp {
                let prev = prev_at(key_off);
                violations.push(Violation {
                    case_name: case.name,
                    dst: case.dst,
                    bytes: case.bytes,
                    ports: case.ports,
                    hbm_load: case.hbm_load,
                    iter,
                    probe: ps.probe,
                    offset: key_off,
                    got: key_got,
                    expected: key_exp,
                    prev_expected: prev,
                    stale_prev: key_got == prev,
                });
                reported_key_offs[slot_idx] = Some(key_off);
                slot_has_violation[slot_idx] = true;
            }
        }

        // Pass 2: verify remaining payload bytes in all 3 captured 128 B lines (skipping
        // offsets already reported in Pass 1) and trailing guard bytes on ProbeKind::Last.
        for (slot_idx, ps) in schedule.iter().enumerate() {
            let line_base = ps.line_base as usize;
            let payload_end = size.min(line_base + line);
            if !slot_has_violation[slot_idx] {
                for off in line_base..payload_end {
                    if reported_key_offs.contains(&Some(off)) {
                        continue;
                    }
                    let got = slices[slot_idx][off - line_base];
                    let exp = pattern_byte(case_seed, cur_slot, off);
                    if got != exp {
                        let prev = prev_at(off);
                        violations.push(Violation {
                            case_name: case.name,
                            dst: case.dst,
                            bytes: case.bytes,
                            ports: case.ports,
                            hbm_load: case.hbm_load,
                            iter,
                            probe: ps.probe,
                            offset: off,
                            got,
                            expected: exp,
                            prev_expected: prev,
                            stale_prev: got == prev,
                        });
                        break;
                    }
                }
            }
            if ps.probe == ProbeKind::Last && payload_end < line_base + line {
                for off in payload_end..(line_base + line) {
                    let got = slices[slot_idx][off - line_base];
                    let guard = poison_byte(case_seed, off);
                    if got != guard {
                        violations.push(Violation {
                            case_name: case.name,
                            dst: case.dst,
                            bytes: case.bytes,
                            ports: case.ports,
                            hbm_load: case.hbm_load,
                            iter,
                            probe: ProbeKind::Guard,
                            offset: off,
                            got,
                            expected: guard,
                            prev_expected: guard,
                            stale_prev: false,
                        });
                        break;
                    }
                }
            }
        }
    }

    // Full byte-for-byte compare on the sampled iteration (final iteration of batch).
    let sample_iter = batch_start_iter + BATCH_SIZE - 1;
    let cur_slot = (sample_iter as usize) % slots;
    let prev_slot = (sample_iter > 0).then(|| ((sample_iter - 1) as usize) % slots);
    for (off, &got) in full_snap_buf[..size].iter().enumerate() {
        let exp = pattern_byte(case_seed, cur_slot, off);
        if got != exp {
            let prev = match prev_slot {
                Some(ps) => pattern_byte(case_seed, ps, off),
                None => poison_byte(case_seed, off),
            };
            violations.push(Violation {
                case_name: case.name,
                dst: case.dst,
                bytes: case.bytes,
                ports: case.ports,
                hbm_load: case.hbm_load,
                iter: sample_iter,
                probe: ProbeKind::Full,
                offset: off,
                got,
                expected: exp,
                prev_expected: prev,
                stale_prev: got == prev,
            });
            break;
        }
    }
    for (rel, &got) in full_snap_buf[size..case.aligned_full_bytes() as usize]
        .iter()
        .enumerate()
    {
        let off = size + rel;
        let guard = poison_byte(case_seed, off);
        if got != guard {
            violations.push(Violation {
                case_name: case.name,
                dst: case.dst,
                bytes: case.bytes,
                ports: case.ports,
                hbm_load: case.hbm_load,
                iter: sample_iter,
                probe: ProbeKind::Guard,
                offset: off,
                got,
                expected: guard,
                prev_expected: guard,
                stale_prev: false,
            });
            break;
        }
    }

    violations
}

/// Parameters for one isolated 64 B pre-stress physical wiring probe.
#[derive(Clone, Copy, Debug)]
pub struct WiringProbeDesc {
    pub src_idx: usize,
    pub dst_idx: usize,
    pub sub_nic: u8,
    pub src_va: u64,
    pub dst_va: u64,
    pub bytes: u32,
    pub remote_sob_idx: u32,
    pub timeout: Duration,
}

/// Abstract two-card fabric interface so the full protocol, on-card QMAN consumer
/// execution, violation checker, wiring check, and error drain run identically
/// against live HL-225 hardware and our offline fault-injecting fake fabric.
pub trait OrderStressTransport {
    fn sender_hbm_va(&self) -> u64;
    fn receiver_hbm_va(&self) -> u64;
    fn receiver_sram_va(&self) -> u64;
    fn card_upload(&mut self, card_idx: usize, dst_va: u64, data: &[u8]) -> Result<()>;
    fn card_download(&mut self, card_idx: usize, src_va: u64, bytes: usize) -> Result<Vec<u8>>;
    fn card_read_sob(&self, card_idx: usize, sob_idx: u32) -> Result<u32>;
    fn card_write_sob(&mut self, card_idx: usize, sob_idx: u32, raw_val: u32) -> Result<()>;
    fn card_clear_sob(&mut self, card_idx: usize, sob_idx: u32) -> Result<()>;
    fn card_clear_all_sobs(&mut self, card_idx: usize) -> Result<()>;
    fn card_read_mon_status(&self, card_idx: usize, mon_idx: u32) -> Result<u32>;
    fn card_audit_monitors_idle(&self, card_idx: usize) -> Result<()>;
    fn receiver_configure_edma_monitors(&mut self, hbm_load: bool) -> Result<()>;
    fn receiver_upload_edma_programs(&mut self, programs: &[Vec<u32>; 5]) -> Result<Job>;
    fn receiver_dispatch_edma_job(&mut self, job: Job) -> Result<u64>;
    /// Fails at once when a stop was requested.
    fn receiver_wait_compute_cg(&mut self, target: u64, timeout: Duration) -> Result<bool>;
    /// Teardown wait: keeps going after a stop request.
    fn receiver_drain_compute_cg(&mut self, target: u64, timeout: Duration) -> Result<bool>;
    fn send_wiring_probe(&mut self, probe: WiringProbeDesc) -> Result<()>;
    fn issue_stress_send(&mut self, sends: &[WtdSendDesc]) -> Result<Vec<(usize, u32)>>;
    fn check_async_errors(&self) -> Result<()>;
    fn destroy_all_qps_now(&mut self);
    fn check_not_stopped(&self) -> Result<()>;
    fn poll_sleep(&self, d: Duration);
}

/// Live two-card HL-225 transport backed by `WtdFabric` (`nic-up-wtd` `0d277545`).
pub struct LiveOrderStressFabric {
    pub fabric: WtdFabric,
}

impl OrderStressTransport for LiveOrderStressFabric {
    fn sender_hbm_va(&self) -> u64 {
        self.fabric.cards[0].hbm_va
    }

    fn receiver_hbm_va(&self) -> u64 {
        self.fabric.cards[1].hbm_va
    }

    fn receiver_sram_va(&self) -> u64 {
        self.fabric.cards[1].sram_va
    }

    fn card_upload(&mut self, card_idx: usize, dst_va: u64, data: &[u8]) -> Result<()> {
        self.fabric.cards[card_idx].upload(dst_va, data)
    }

    fn card_download(&mut self, card_idx: usize, src_va: u64, bytes: usize) -> Result<Vec<u8>> {
        self.fabric.cards[card_idx].download(src_va, bytes)
    }

    fn card_read_sob(&self, card_idx: usize, sob_idx: u32) -> Result<u32> {
        self.fabric.cards[card_idx].read_sob(sob_idx)
    }

    fn card_write_sob(&mut self, card_idx: usize, sob_idx: u32, raw_val: u32) -> Result<()> {
        self.fabric.cards[card_idx].write_sob(sob_idx, raw_val)
    }

    fn card_clear_sob(&mut self, card_idx: usize, sob_idx: u32) -> Result<()> {
        self.fabric.cards[card_idx].clear_sob(sob_idx)
    }

    fn card_clear_all_sobs(&mut self, card_idx: usize) -> Result<()> {
        self.fabric.cards[card_idx].clear_all_sobs()
    }

    fn card_read_mon_status(&self, card_idx: usize, mon_idx: u32) -> Result<u32> {
        self.fabric.cards[card_idx].read_mon_status(mon_idx)
    }

    fn card_audit_monitors_idle(&self, card_idx: usize) -> Result<()> {
        let _ = self.fabric.cards[card_idx].audit_monitors_idle()?;
        Ok(())
    }

    fn receiver_configure_edma_monitors(&mut self, hbm_load: bool) -> Result<()> {
        let fences = LocalNicCard::compute_edma_fence3_addrs();
        // MON 0 -> DCORE0_EDMA_0 CP_FENCE3 (watches SOB_REMOTE_ARRIVAL)
        let _ = self.fabric.cards[1].configure_monitor_unarmed(MonitorArmConfig {
            mon_idx: MON_CONSUMER,
            sob_idx: SOB_REMOTE_ARRIVAL,
            target: 1,
            dst_lbw64: fences[0],
            payload_data: 1,
            retire_by_firing: true,
        })?;
        if hbm_load {
            for (r, &fence_addr) in fences.iter().enumerate().skip(1) {
                let _ = self.fabric.cards[1].configure_monitor_unarmed(MonitorArmConfig {
                    mon_idx: r as u32,
                    sob_idx: SOB_SNAP_DONE,
                    target: 1,
                    dst_lbw64: fence_addr,
                    payload_data: 1,
                    retire_by_firing: true,
                })?;
            }
        }
        Ok(())
    }

    fn receiver_upload_edma_programs(&mut self, programs: &[Vec<u32>; 5]) -> Result<Job> {
        self.fabric.cards[1].upload_compute_edma_programs(0, programs)
    }

    fn receiver_dispatch_edma_job(&mut self, job: Job) -> Result<u64> {
        self.fabric.cards[1].dispatch_compute_edma_job(job)
    }

    fn receiver_wait_compute_cg(&mut self, target: u64, timeout: Duration) -> Result<bool> {
        self.fabric.cards[1].wait_compute_cg(target, timeout)
    }
    fn receiver_drain_compute_cg(&mut self, target: u64, timeout: Duration) -> Result<bool> {
        self.fabric.cards[1].drain_compute_cg(target, timeout)
    }

    fn send_wiring_probe(&mut self, probe: WiringProbeDesc) -> Result<()> {
        let desc = WtdSendDesc {
            src_idx: probe.src_idx,
            dst_idx: probe.dst_idx,
            sub_nic: probe.sub_nic,
            local_addr: probe.src_va,
            remote_addr: probe.dst_va,
            bytes: probe.bytes,
            remote_sob_idx: probe.remote_sob_idx,
            reduction: 0,
        };
        let pre_remote = self.fabric.cards[probe.dst_idx].read_sob(probe.remote_sob_idx)? & 0x7fff;
        let acks = self.fabric.issue_and_poll_arcs(&[desc])?;
        self.fabric.cards[probe.dst_idx].wait_sob(
            probe.remote_sob_idx,
            pre_remote + 1,
            probe.timeout,
        )?;
        for (card_i, ack_idx) in acks {
            self.fabric.cards[card_i].wait_sob(ack_idx, 1, probe.timeout)?;
            self.fabric.cards[card_i].clear_sob(ack_idx)?;
        }
        self.fabric.check_all_async_errors()
    }

    fn issue_stress_send(&mut self, sends: &[WtdSendDesc]) -> Result<Vec<(usize, u32)>> {
        self.fabric.issue_and_poll_arcs(sends)
    }

    fn check_async_errors(&self) -> Result<()> {
        self.fabric.check_all_async_errors()
    }

    fn destroy_all_qps_now(&mut self) {
        self.fabric.destroy_all_qps_now();
    }

    fn check_not_stopped(&self) -> Result<()> {
        check_not_stopped()
    }

    fn poll_sleep(&self, d: Duration) {
        std::thread::sleep(d);
    }
}

/// Pre-stress isolated 6-link physical wiring verification across BOTH directions
/// (`M0 -> M1` and `M1 -> M0`, all 3 `sub_nic`s). Catches down or miswired links
/// on previously untested modules (`1` and `2`) before any stress traffic runs.
pub fn verify_two_card_wiring<T: OrderStressTransport>(
    plan: &OrderStressPlan,
    tx: &mut T,
) -> Result<()> {
    let probe_len = 64usize;
    let slot_va = |base: u64, sub: u8| base + WIRING_PROBE_OFF + u64::from(sub) * 256;
    let src_va_for = |tx: &T, idx: usize| {
        if idx == 0 {
            tx.sender_hbm_va() + WIRING_PROBE_OFF + 2048
        } else {
            tx.receiver_hbm_va() + WIRING_PROBE_OFF + 2048
        }
    };
    let dst_base_for = |tx: &T, idx: usize| {
        if idx == 0 {
            tx.sender_hbm_va()
        } else {
            tx.receiver_hbm_va()
        }
    };

    for (src_idx, dst_idx, links, src_mod, dst_mod) in [
        (0usize, 1usize, &plan.forward_links, plan.sender_module, plan.receiver_module),
        (1usize, 0usize, &plan.reverse_links, plan.receiver_module, plan.sender_module),
    ] {
        for link in links {
            tx.check_not_stopped()?;
            let sub = link.sub_nic;
            let dst_base = dst_base_for(tx, dst_idx);
            // Poison all 3 per-port probe slots on destination so swapped ports fail immediately.
            for s in 0..3u8 {
                let fill = 0xa0u8 ^ ((dst_idx as u8) << 4) ^ s;
                tx.card_upload(dst_idx, slot_va(dst_base, s), &vec![fill; probe_len])?;
            }
            let seed = 0x51u8
                .wrapping_add(src_mod.wrapping_mul(17))
                .wrapping_add(dst_mod.wrapping_mul(5))
                .wrapping_add(sub.wrapping_mul(3));
            let pat = build_payload(seed, usize::from(sub), probe_len);
            let src_va = src_va_for(tx, src_idx);
            tx.card_upload(src_idx, src_va, &pat)?;
            tx.card_clear_sob(dst_idx, SOB_WIRING_PROBE)?;

            tx.send_wiring_probe(WiringProbeDesc {
                src_idx,
                dst_idx,
                sub_nic: sub,
                src_va,
                dst_va: slot_va(dst_base, sub),
                bytes: probe_len as u32,
                remote_sob_idx: SOB_WIRING_PROBE,
                timeout: Duration::from_millis(500),
            })
            .map_err(|e| {
                format!(
                    "wiring proof failed on mod {src_mod}(HW {}) -> mod {dst_mod}(HW {}) sub_nic {sub}: {e}",
                    link.local_port, link.remote_port
                )
            })?;

            let got = tx.card_download(dst_idx, slot_va(dst_base, sub), probe_len)?;
            if got != pat {
                return Err(format!(
                    "wiring mismatch on mod {src_mod}(HW {}) -> mod {dst_mod}(HW {}) sub_nic {sub}: payload did not land in expected port slot",
                    link.local_port, link.remote_port
                )
                .into());
            }
            for s in 0..3u8 {
                if s == sub {
                    continue;
                }
                let fill = 0xa0u8 ^ ((dst_idx as u8) << 4) ^ s;
                let other = tx.card_download(dst_idx, slot_va(dst_base, s), probe_len)?;
                if other.iter().any(|&b| b != fill) {
                    return Err(format!(
                        "wiring cross-talk on mod {src_mod}(HW {}) -> mod {dst_mod}(HW {}) sub_nic {sub}: unexpected write into sub_nic {s} slot",
                        link.local_port, link.remote_port
                    )
                    .into());
                }
            }
            tx.card_clear_sob(dst_idx, SOB_WIRING_PROBE)?;
            println!(
                "  WIRING_OK mod {src_mod}(HW {:>2}) -> mod {dst_mod}(HW {:>2}) sub_nic {sub}: 64B exact + isolated",
                link.local_port, link.remote_port
            );
        }
    }
    Ok(())
}

/// Drain a parked receiver `compute_edma` batch on abort/error/timeout by destroying
/// QPs first and then raising `SOB_REMOTE_ARRIVAL` to `BATCH_SIZE * ports` so every
/// remaining monitor-arm/`CP_FENCE3` step retires cleanly. Never clears SOBs if the
/// queue fails to drain (prevents underflow/overflow card reset).
fn drain_parked_receiver_batch(
    tx: &mut impl OrderStressTransport,
    cg_target: u64,
    ports: u8,
) -> DrainState {
    tx.destroy_all_qps_now();
    let release_val = sob_set((BATCH_SIZE * u32::from(ports)) as u16)
        .expect("BATCH_SIZE * ports <= 192 fits in 15-bit SOB");
    let _ = tx.card_write_sob(1, SOB_REMOTE_ARRIVAL, release_val);
    match tx.receiver_drain_compute_cg(cg_target, Duration::from_secs(2)) {
        Ok(true) => {
            let _ = tx.card_clear_all_sobs(1);
            DrainState::Drained
        }
        _ => DrainState::NotDrained,
    }
}

/// Execute the complete `order-stress` plan over any [`OrderStressTransport`]
/// (live HL-225 cards or offline fake fabric).
pub fn execute_order_stress(
    plan: &OrderStressPlan,
    tx: &mut impl OrderStressTransport,
) -> OrderStressOutcome {
    let run_start = Instant::now();
    let deadline = run_start + Duration::from_secs(plan.timeout_secs);
    let mut exchanges_completed = 0u32;
    let mut full_compares_completed = 0u32;
    let mut violations: Vec<Violation> = Vec::new();
    let mut inconclusive_cases: Vec<InconclusiveLoadCase> = Vec::new();
    let mut printed_violations = 0usize;
    let mut active_cg: Option<(u64, u8)> = None;

    // Step 1: Verify all 6 directed physical links before starting any stress case.
    if let Err(e) = verify_two_card_wiring(plan, tx) {
        return OrderStressOutcome {
            exchanges_completed,
            full_compares_completed,
            violations,
            inconclusive_cases,
            drain: DrainState::NotNeeded,
            hw_error: Some(e.to_string()),
            elapsed: run_start.elapsed(),
        };
    }

    let sender_hbm = tx.sender_hbm_va();
    let rx_hbm = tx.receiver_hbm_va();
    let rx_sram = tx.receiver_sram_va();
    let snap_va = rx_hbm + SNAP_BUF_OFF;
    let full_snap_va = rx_hbm + FULL_SNAP_OFF;
    let load_base_va = rx_hbm + LOAD_BASE_OFF;

    // Validate & seed HBM-load source buffers once if any case enables HBM load.
    if plan.cases.iter().any(|c| c.hbm_load) {
        let load_total_bytes = u32::try_from(u64::from(LOAD_ENGINES) * (2 * LOAD_SLOT_BYTES))
            .expect("load aperture fits in u32");
        if !safe_hbm_pool(
            load_base_va as u32,
            (load_base_va >> 32) as u32,
            load_total_bytes,
        ) {
            return OrderStressOutcome {
                exchanges_completed,
                full_compares_completed,
                violations,
                inconclusive_cases,
                drain: DrainState::NotNeeded,
                hw_error: Some("receiver HBM load aperture failed first-128 MiB/HBM safety check".into()),
                elapsed: run_start.elapsed(),
            };
        }
        let seed_chunk = vec![0x6bu8; 4096];
        for r in 0..u64::from(LOAD_ENGINES) {
            let src = load_base_va + r * (2 * LOAD_SLOT_BYTES);
            if let Err(e) = tx.card_upload(1, src, &seed_chunk) {
                return OrderStressOutcome {
                    exchanges_completed,
                    full_compares_completed,
                    violations,
                    inconclusive_cases,
                    drain: DrainState::NotNeeded,
                    hw_error: Some(format!("failed to seed HBM load buffer {r}: {e}")),
                    elapsed: run_start.elapsed(),
                };
            }
        }
    }

    let mut hw_error: Option<String> = None;

    'cases: for (case_idx, case) in plan.cases.iter().enumerate() {
        let case_seed = ((case_idx as u8).wrapping_mul(29)).wrapping_add(0x13);
        let case_start = Instant::now();
        let rx_va = match case.dst {
            DstMemory::Hbm => rx_hbm + RX_BUF_OFF,
            DstMemory::Sram => rx_sram + SRAM_RX_BUF_OFF,
        };
        let aligned_full = case.aligned_full_bytes() as usize;
        let rx_poison_bytes = aligned_full + LINE_BYTES as usize;
        let stripes = match plan_stripes(case.bytes, usize::from(case.ports), 1) {
            Ok(s) => s,
            Err(e) => {
                hw_error = Some(format!("case {} plan_stripes failed: {e}", case.name));
                break;
            }
        };

        // Validate all HBM/SRAM spans before any hardware write.
        let tx_slots = case.tx_ring_slots();
        let tx_stride = case.tx_slot_stride();
        let tx_ring_bytes = (tx_slots as u32) * (tx_stride as u32);
        if !safe_hbm_pool(
            (sender_hbm + TX_RING_OFF) as u32,
            ((sender_hbm + TX_RING_OFF) >> 32) as u32,
            tx_ring_bytes,
        ) {
            hw_error = Some(format!("case {} sender HBM span failed safety check", case.name));
            break;
        }
        let rx_safe = match case.dst {
            DstMemory::Hbm => safe_hbm_pool(rx_va as u32, (rx_va >> 32) as u32, rx_poison_bytes as u32),
            DstMemory::Sram => safe_sram_pool(rx_va as u32, rx_poison_bytes as u32),
        };
        if !rx_safe {
            hw_error = Some(format!("case {} receiver span failed safety check", case.name));
            break;
        }

        // Upload distinct sender payload ring slots once per case.
        for slot in 0..tx_slots {
            let pat = build_payload(case_seed, slot, case.bytes as usize);
            let dst = sender_hbm + TX_RING_OFF + (slot as u64) * tx_stride;
            if let Err(e) = tx.card_upload(0, dst, &pat) {
                hw_error = Some(format!("case {} sender upload slot {slot}: {e}", case.name));
                break 'cases;
            }
        }
        // Poison receiver destination buffer (including trailing guard past unaligned tails).
        let poison = build_poison(case_seed, rx_poison_bytes);
        if let Err(e) = tx.card_upload(1, rx_va, &poison) {
            hw_error = Some(format!("case {} receiver poison upload: {e}", case.name));
            break;
        }

        // Configure receiver SM2 monitors unarmed & upload reusable static compute_edma job once per case.
        if let Err(e) = tx.card_clear_all_sobs(0).and_then(|()| tx.card_clear_all_sobs(1)) {
            hw_error = Some(format!("case {} clear SOBs: {e}", case.name));
            break;
        }
        if let Err(e) = tx.receiver_configure_edma_monitors(case.hbm_load) {
            hw_error = Some(format!("case {} configure monitors: {e}", case.name));
            break;
        }
        let programs = match build_consumer_and_load_programs(
            case,
            rx_va,
            snap_va,
            full_snap_va,
            load_base_va,
        ) {
            Ok(p) => p,
            Err(e) => {
                hw_error = Some(format!("case {} build eDMA programs: {e}", case.name));
                break;
            }
        };
        let job = match tx.receiver_upload_edma_programs(&programs) {
            Ok(j) => j,
            Err(e) => {
                hw_error = Some(format!("case {} upload eDMA job: {e}", case.name));
                break;
            }
        };

        let snap_bytes = (BATCH_SIZE * SNAP_STRIDE_BYTES) as usize;
        let snap_poison = vec![0xeeu8; snap_bytes];
        let full_poison = vec![0xeeu8; aligned_full];
        let mut case_violations = 0usize;
        let mut case_load_active = 0u32;
        let mut case_iters_done = 0u32;
        let mut stop_after_case = false;

        'batches: for batch in 0..case.batches() {
            if let Err(e) = tx.check_not_stopped() {
                hw_error = Some(e.to_string());
                stop_after_case = true;
                break 'batches;
            }
            if Instant::now() >= deadline {
                hw_error = Some(format!(
                    "hard deadline ({} s) reached at case {} batch {batch}/{}",
                    plan.timeout_secs,
                    case.name,
                    case.batches()
                ));
                stop_after_case = true;
                break 'batches;
            }

            // Poison snapshot buffers and clear SOBs before launching batch.
            if let Err(e) = tx
                .card_upload(1, snap_va, &snap_poison)
                .and_then(|()| tx.card_upload(1, full_snap_va, &full_poison))
                .and_then(|()| tx.card_clear_all_sobs(0))
                .and_then(|()| tx.card_clear_all_sobs(1))
            {
                hw_error = Some(format!("case {} batch {batch} prep: {e}", case.name));
                stop_after_case = true;
                break 'batches;
            }

            // Launch Receiver Card B's on-card consumer (+ 4 HBM load engines if enabled).
            let cg_target = match tx.receiver_dispatch_edma_job(job) {
                Ok(t) => t,
                Err(e) => {
                    hw_error = Some(format!("case {} batch {batch} dispatch eDMA: {e}", case.name));
                    stop_after_case = true;
                    break 'batches;
                }
            };
            active_cg = Some((cg_target, case.ports));

            // Prove DCORE0_EDMA_0 armed SM2 MON[640] (0x1fd or 0x3fd) BEFORE sending iter 0!
            let arm_deadline = Instant::now() + Duration::from_secs(1);
            loop {
                if let Err(e) = tx.check_not_stopped() {
                    hw_error = Some(e.to_string());
                    stop_after_case = true;
                    break 'batches;
                }
                let st = match tx.card_read_mon_status(1, MON_CONSUMER) {
                    Ok(v) => v,
                    Err(e) => {
                        hw_error = Some(format!("case {} read MON_STATUS: {e}", case.name));
                        stop_after_case = true;
                        break 'batches;
                    }
                };
                if is_mon_status_armed_for_sob(st, SOB_REMOTE_ARRIVAL) {
                    break;
                }
                if Instant::now() >= arm_deadline || Instant::now() >= deadline {
                    hw_error = Some(format!(
                        "case {} batch {batch}: DCORE0_EDMA_0 did not arm MON[640] (MON_STATUS={st:#x})",
                        case.name
                    ));
                    stop_after_case = true;
                    break 'batches;
                }
                tx.poll_sleep(Duration::from_micros(20));
            }

            // Drive BATCH_SIZE = 64 exchanges sequentially, waiting for on-card SOB_SNAP_DONE
            // after every exchange so Card A never overwrites rx_buf before DCORE0_EDMA_0 finishes!
            let batch_start_iter = batch * BATCH_SIZE;
            let mut batch_load_active = 0u32;
            for i in 0..BATCH_SIZE {
                if Instant::now() >= deadline {
                    hw_error = Some(format!(
                        "hard deadline ({} s) reached at case {} iter {}",
                        plan.timeout_secs,
                        case.name,
                        batch_start_iter + i
                    ));
                    stop_after_case = true;
                    break 'batches;
                }
                let iter = batch_start_iter + i;
                let slot = (iter as usize) % tx_slots;
                let src_base = sender_hbm + TX_RING_OFF + (slot as u64) * tx_stride;
                let mut sends = Vec::with_capacity(stripes.len());
                for (sub, &(off, len)) in stripes.iter().enumerate() {
                    sends.push(WtdSendDesc {
                        src_idx: 0,
                        dst_idx: 1,
                        sub_nic: sub as u8,
                        local_addr: src_base + u64::from(off),
                        remote_addr: rx_va + u64::from(off),
                        bytes: len,
                        remote_sob_idx: SOB_REMOTE_ARRIVAL,
                        reduction: 0,
                    });
                }
                let acks = match tx.issue_stress_send(&sends) {
                    Ok(a) => a,
                    Err(e) => {
                        hw_error = Some(format!("case {} iter {iter} send: {e}", case.name));
                        stop_after_case = true;
                        break 'batches;
                    }
                };

                // Bounded wait for on-card consumer snapshot completion (`SOB_SNAP_DONE >= i + 1`).
                let step_deadline = (Instant::now() + Duration::from_secs(2)).min(deadline);
                loop {
                    if let Err(e) = tx.check_not_stopped() {
                        hw_error = Some(e.to_string());
                        stop_after_case = true;
                        break 'batches;
                    }
                    let done = match tx.card_read_sob(1, SOB_SNAP_DONE) {
                        Ok(v) => v & 0x7fff,
                        Err(e) => {
                            hw_error = Some(format!("case {} iter {iter} read SOB_SNAP_DONE: {e}", case.name));
                            stop_after_case = true;
                            break 'batches;
                        }
                    };
                    if done > i {
                        break;
                    }
                    if Instant::now() >= step_deadline {
                        let arr = tx.card_read_sob(1, SOB_REMOTE_ARRIVAL).unwrap_or(u32::MAX);
                        hw_error = Some(format!(
                            "case {} iter {iter} timeout waiting for on-card SOB_SNAP_DONE >= {} (got {done}, SOB_REMOTE_ARRIVAL={arr})",
                            case.name,
                            i + 1
                        ));
                        stop_after_case = true;
                        break 'batches;
                    }
                    std::hint::spin_loop();
                }

                // Prove per-iteration HBM load overlap: read all 4 per-engine load-step SOBs
                // AFTER observing SOB_SNAP_DONE >= i + 1 (late read can only under-count).
                // If all 4 read <= i, no engine had finished burst i yet, proving all 4 engines
                // were actively copying HBM when exchange i arrived and was snapshotted.
                if case.hbm_load {
                    let mut all_active = true;
                    for r in 0..LOAD_ENGINES {
                        let step_cnt = match tx.card_read_sob(1, SOB_LOAD_STEP_BASE + r) {
                            Ok(v) => v & 0x7fff,
                            Err(e) => {
                                hw_error = Some(format!(
                                    "case {} iter {iter} read SOB_LOAD_STEP[{r}]: {e}",
                                    case.name
                                ));
                                stop_after_case = true;
                                break 'batches;
                            }
                        };
                        if step_cnt > i {
                            all_active = false;
                        }
                    }
                    if all_active {
                        batch_load_active += 1;
                    }
                }

                // Wait for sender local ACK SOBs to reach i + 1 so QPC SQ never overruns!
                for (card_i, ack_idx) in acks {
                    loop {
                        let ack = match tx.card_read_sob(card_i, ack_idx) {
                            Ok(v) => v & 0x7fff,
                            Err(e) => {
                                hw_error = Some(format!("case {} iter {iter} read local_ack_sob: {e}", case.name));
                                stop_after_case = true;
                                break 'batches;
                            }
                        };
                        if ack > i {
                            break;
                        }
                        if Instant::now() >= step_deadline {
                            hw_error = Some(format!(
                                "case {} iter {iter} timeout waiting for local_ack_sob[{ack_idx}] >= {} (got {ack})",
                                case.name,
                                i + 1
                            ));
                            stop_after_case = true;
                            break 'batches;
                        }
                        std::hint::spin_loop();
                    }
                }
            }

            // Wait for compute1 CG to retire ALL 5 engines cleanly before reading snapshots.
            let remaining = deadline.saturating_duration_since(Instant::now());
            let cg_timeout = remaining.min(Duration::from_secs(2));
            match tx.receiver_wait_compute_cg(cg_target, cg_timeout) {
                Ok(true) => {
                    active_cg = None;
                }
                Ok(false) => {
                    hw_error = Some(format!(
                        "case {} batch {batch}: receiver compute1 CG drain timeout",
                        case.name
                    ));
                    stop_after_case = true;
                    break 'batches;
                }
                Err(e) => {
                    hw_error = Some(format!("case {} batch {batch} CG wait: {e}", case.name));
                    stop_after_case = true;
                    break 'batches;
                }
            }

            // Verify exact batch SOB totals, idle monitors (0x0 or 0x200), and zero IB async errors.
            let arr = tx.card_read_sob(1, SOB_REMOTE_ARRIVAL).unwrap_or(u32::MAX) & 0x7fff;
            let snap_done = tx.card_read_sob(1, SOB_SNAP_DONE).unwrap_or(u32::MAX) & 0x7fff;
            let want_arr = BATCH_SIZE * u32::from(case.ports);
            if arr != want_arr || snap_done != BATCH_SIZE {
                hw_error = Some(format!(
                    "case {} batch {batch} post-batch SOB mismatch: arr={arr}(want {want_arr}) snap={snap_done}(want {BATCH_SIZE})",
                    case.name
                ));
                stop_after_case = true;
                break 'batches;
            }
            if case.hbm_load {
                for r in 0..LOAD_ENGINES {
                    let lc = tx.card_read_sob(1, SOB_LOAD_STEP_BASE + r).unwrap_or(u32::MAX) & 0x7fff;
                    if lc != BATCH_SIZE {
                        hw_error = Some(format!(
                            "case {} batch {batch} post-batch load engine {r} SOB mismatch: got {lc}, want {BATCH_SIZE}",
                            case.name
                        ));
                        stop_after_case = true;
                        break 'batches;
                    }
                }
            } else {
                let load_done = tx.card_read_sob(1, SOB_LOAD_DONE).unwrap_or(u32::MAX) & 0x7fff;
                if load_done != LOAD_ENGINES {
                    hw_error = Some(format!(
                        "case {} batch {batch} post-batch SOB_LOAD_DONE mismatch: got {load_done}, want {LOAD_ENGINES}",
                        case.name
                    ));
                    stop_after_case = true;
                    break 'batches;
                }
            }
            if let Err(e) = tx
                .card_audit_monitors_idle(1)
                .and_then(|()| tx.check_async_errors())
            {
                hw_error = Some(format!("case {} batch {batch} post-batch audit: {e}", case.name));
                stop_after_case = true;
                break 'batches;
            }

            // Download snapshots and check EVERY iteration + sampled full buffer!
            let snap_data = match tx.card_download(1, snap_va, snap_bytes) {
                Ok(d) => d,
                Err(e) => {
                    hw_error = Some(format!("case {} batch {batch} download snap_buf: {e}", case.name));
                    stop_after_case = true;
                    break 'batches;
                }
            };
            let full_data = match tx.card_download(1, full_snap_va, aligned_full) {
                Ok(d) => d,
                Err(e) => {
                    hw_error = Some(format!("case {} batch {batch} download full_snap: {e}", case.name));
                    stop_after_case = true;
                    break 'batches;
                }
            };

            let batch_v = check_batch_snapshots(case, case_seed, batch_start_iter, &snap_data, &full_data);
            exchanges_completed += BATCH_SIZE;
            full_compares_completed += 1;
            case_iters_done += BATCH_SIZE;
            case_load_active += batch_load_active;
            if !batch_v.is_empty() {
                case_violations += batch_v.len();
                for v in &batch_v {
                    if printed_violations < MAX_PRINTED_VIOLATIONS {
                        eprintln!("  {}", v.format_line());
                        printed_violations += 1;
                    }
                }
                violations.extend(batch_v);
                if plan.stop_on_violation {
                    stop_after_case = true;
                    break 'batches;
                }
            }
        }

        if case_iters_done > 0 {
            // Whole wall-clock case duration divided by exchange count (includes
            // host SOB reads, PDMA uploads/downloads, checks, and the end of the
            // HBM-load bursts — NOT isolated on-card exchange latency).
            let case_us_per_exch =
                case_start.elapsed().as_secs_f64() * 1e6 / f64::from(case_iters_done);
            let load_active_str = if case.hbm_load {
                format!("{case_load_active}/{case_iters_done}")
            } else {
                "n/a".to_owned()
            };
            println!(
                "  CASE {:<24} dst={:<4} ports={} size={:>9}B load={:<3} iters={:>5} full={:>2} load_active={:<11} violations={:>4} case_us_per_exch={:>6.2}",
                case.name,
                case.dst.as_str(),
                case.ports,
                case.bytes,
                if case.hbm_load { "on" } else { "off" },
                case_iters_done,
                case_iters_done / BATCH_SIZE,
                load_active_str,
                case_violations,
                case_us_per_exch
            );
            if case.hbm_load
                && u64::from(case_load_active) * 100
                    < u64::from(case_iters_done) * LOAD_OVERLAP_MIN_PCT
            {
                let rec = InconclusiveLoadCase {
                    case_name: case.name,
                    load_active: case_load_active,
                    iters: case_iters_done,
                };
                eprintln!("  {}", rec.format_line());
                inconclusive_cases.push(rec);
            }
        }

        if stop_after_case {
            break 'cases;
        }
    }

    // Drain any parked compute_edma batch before returning.
    let drain = if let Some((cg_target, ports)) = active_cg {
        drain_parked_receiver_batch(tx, cg_target, ports)
    } else {
        DrainState::NotNeeded
    };
    if drain != DrainState::NotDrained {
        let _ = tx.card_clear_all_sobs(0);
        let _ = tx.card_clear_all_sobs(1);
    }

    OrderStressOutcome {
        exchanges_completed,
        full_compares_completed,
        violations,
        inconclusive_cases,
        drain,
        hw_error,
        elapsed: run_start.elapsed(),
    }
}

/// Top-level CLI entry point for `g2cf-net order-stress`.
pub fn run_order_stress(cfg: OrderStressConfig) -> Result<OrderStressOutcome> {
    let plan = OrderStressPlan::build(&cfg)?;
    if cfg.dry_run {
        print!("{}", plan.format_dry_run());
        return Ok(OrderStressOutcome {
            exchanges_completed: 0,
            full_compares_completed: 0,
            violations: Vec::new(),
            inconclusive_cases: Vec::new(),
            drain: DrainState::NotNeeded,
            hw_error: None,
            elapsed: Duration::ZERO,
        });
    }

    println!(
        "=== g2cf-net order-stress: mod {} -> mod {} | --run {} | exchanges={} | timeout={}s ===",
        plan.sender_module, plan.receiver_module, plan.run.label(), plan.total_exchanges, plan.timeout_secs
    );
    for l in &plan.forward_links {
        println!(
            "  HLS2_MAP sub_nic {}: mod {} HW port {:>2} <-> mod {} HW port {:>2}",
            l.sub_nic, plan.sender_module, l.local_port, plan.receiver_module, l.remote_port
        );
    }

    let modules = [plan.sender_module, plan.receiver_module];
    let pre_health_res: Result<Vec<CardHealthSnapshot>> = (|| {
        let cards_sysfs = discover_cards_sysfs()?;
        let mut snaps = Vec::with_capacity(modules.len());
        for m in modules {
            let s = cards_sysfs
                .get(&m)
                .ok_or_else(|| format!("module {m} not found in /sys/class/accel"))?;
            snaps.push(CardHealthSnapshot::read(s.accel_index, s.module_id)?);
        }
        verify_pre_open_operational(&snaps)?;
        Ok(snaps)
    })();
    let pre_health = match pre_health_res {
        Ok(h) => h,
        Err(e) => {
            let msg = format!("pre-open card health check failed (0 stress exchanges sent): {e}");
            eprintln!("DRAIN status=DRAINED");
            eprintln!(
                "VERDICT status=HW_ERROR mod_pair={},{} run={} exchanges=0/{} full_compares=0 violations=0 low_load_cases=0 hw_error=yes drain=DRAINED elapsed=0.00s exit={EXIT_HW_ERROR}",
                plan.sender_module,
                plan.receiver_module,
                plan.run.label(),
                plan.total_exchanges
            );
            eprintln!("DETAIL {msg}");
            return Ok(OrderStressOutcome {
                exchanges_completed: 0,
                full_compares_completed: 0,
                violations: Vec::new(),
                inconclusive_cases: Vec::new(),
                drain: DrainState::NotNeeded,
                hw_error: Some(msg),
                elapsed: Duration::ZERO,
            });
        }
    };

    let fabric = match WtdFabric::open_with_hbm(&modules, cfg.wtd_sha.as_deref(), STRESS_HBM_BYTES) {
        Ok(f) => f,
        Err(e) => {
            let msg = format!("open/link-audit failed (0 stress exchanges sent): {e}");
            eprintln!("DRAIN status=DRAINED");
            eprintln!(
                "VERDICT status=HW_ERROR mod_pair={},{} run={} exchanges=0/{} full_compares=0 violations=0 low_load_cases=0 hw_error=yes drain=DRAINED elapsed=0.00s exit={EXIT_HW_ERROR}",
                plan.sender_module,
                plan.receiver_module,
                plan.run.label(),
                plan.total_exchanges
            );
            eprintln!("DETAIL {msg}");
            return Ok(OrderStressOutcome {
                exchanges_completed: 0,
                full_compares_completed: 0,
                violations: Vec::new(),
                inconclusive_cases: Vec::new(),
                drain: DrainState::NotNeeded,
                hw_error: Some(msg),
                elapsed: Duration::ZERO,
            });
        }
    };

    let mut live = LiveOrderStressFabric { fabric };
    let mut outcome = execute_order_stress(&plan, &mut live);

    // Audit monitors and close cleanly with 24-port non-interference verification.
    if outcome.drain != DrainState::NotDrained {
        if let Err(e) = live.fabric.cards[1].audit_monitors_idle() {
            outcome.hw_error.get_or_insert_with(|| format!("post-run monitor audit: {e}"));
        }
    }
    let close_res = live.fabric.close_and_verify();
    if let Err(e) = close_res {
        outcome
            .hw_error
            .get_or_insert_with(|| format!("close/non-interference audit: {e}"));
    }

    // Post-close card status & hard_reset_cnt check across both cards (waits through ~41 s hard reset).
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
            outcome
                .hw_error
                .get_or_insert_with(|| format!("post-close card health check FAILED: {err}"));
        }
    }
    println!("{}", format_runner_reset_check(&pre_health));

    println!("DRAIN status={}", outcome.drain.as_str());
    let status_label = match outcome.exit_code() {
        EXIT_PASS => "PASS",
        EXIT_VIOLATION => "VIOLATION",
        EXIT_NOT_DRAINED => "NOT_DRAINED",
        EXIT_INCONCLUSIVE => "INCONCLUSIVE",
        _ => "HW_ERROR",
    };
    println!(
        "VERDICT status={status_label} mod_pair={},{} run={} exchanges={}/{} full_compares={} violations={} low_load_cases={} hw_error={} drain={} elapsed={:.2}s exit={}",
        plan.sender_module,
        plan.receiver_module,
        plan.run.label(),
        outcome.exchanges_completed,
        plan.total_exchanges,
        outcome.full_compares_completed,
        outcome.violations.len(),
        outcome.inconclusive_cases.len(),
        if outcome.hw_error.is_some() { "yes" } else { "no" },
        outcome.drain.as_str(),
        outcome.elapsed.as_secs_f64(),
        outcome.exit_code(),
    );
    for rec in &outcome.inconclusive_cases {
        eprintln!("DETAIL {}", rec.format_line());
    }
    if let Some(err) = &outcome.hw_error {
        eprintln!("DETAIL {err}");
    }
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::nic_card::is_mon_status_idle;
    use g2cf_proto::network::sm2::sob_apply_write;
    use std::collections::BTreeMap;

    const FAKE_TX_HBM: u64 = 0x1001_6000_1000_0000;
    const FAKE_RX_HBM: u64 = 0x1001_6000_2000_0000;
    const FAKE_RX_SRAM: u64 = 0x1000_ffff_fd00_0000;

    #[derive(Clone, Copy, Debug)]
    enum FaultMode {
        None,
        /// Deliver SOB_REMOTE_ARRIVAL BEFORE committing the LAST byte of `target_iter`,
        /// then commit the last byte right AFTER DCORE0_EDMA_0 finishes its snapshot
        /// (proving a late host read of rx_buf would miss it, while our on-card consumer catches it!).
        SignalBeforeLastByte { target_iter: u32 },
        /// Deliver SOB_REMOTE_ARRIVAL BEFORE committing the LAST byte of `stripe` (`0` or `1`)
        /// on a 3-port exchange (on an iteration NOT sampled for the full compare!).
        SignalBeforeStripeEnd { target_iter: u32, stripe: usize },
        /// Deliver SOB_REMOTE_ARRIVAL BEFORE committing byte `size / 2`.
        SignalBeforeMidByte { target_iter: u32 },
        /// Deliver SOB_REMOTE_ARRIVAL BEFORE committing byte `0`.
        SignalBeforeFirstByte { target_iter: u32 },
        /// Deliver SOB_REMOTE_ARRIVAL BEFORE committing an interior byte outside captured lines
        /// on the sampled full-compare iteration.
        SignalBeforeFullSampleInterior { target_iter: u32, offset: usize },
        /// Overrun 1 byte past `size` into the trailing guard region on an unaligned tail.
        TailOverrun { target_iter: u32 },
        /// Simulate HBM load bursts finishing early (before payload arrives / snapshot completes)
        /// starting at `early_from_iter`, proving `< 95%` overlap yields `EXIT_INCONCLUSIVE (5)`.
        EarlyLoadCompletion { early_from_iter: u32 },
        /// Simulate a violation on `violation_iter` followed by a mid-batch HW error on `stop_iter`,
        /// proving `EXIT_VIOLATION (2)` is never masked by a later HW error (while `NOT_DRAINED` stays `4`).
        ViolationThenMidBatchStop {
            violation_iter: u32,
            stop_iter: u32,
            drainable: bool,
        },
        /// Simulate miswired physical cable during initial 6-link wiring check.
        WiringMismatch,
        /// Stall/stop midway through a batch; tests full end-to-end drainable vs wedged teardown.
        MidBatchStop { stop_iter: u32, drainable: bool },
    }

    const FAKE_TX_BACKING: usize = 64 << 20;
    const FAKE_RX_BACKING: usize = 16 << 20;

    /// Faithful offline simulator that decodes and executes the ACTUAL encoded 32-bit
    /// `compute_edma` QMAN packets (monitor-arm `MSG_LONG`, `CP_FENCE3`, `LIN_DMA`, SOB `MSG_LONG`).
    struct FakeOrderStressFabric {
        tx_hbm: Vec<u8>,
        rx_hbm: Vec<u8>,
        rx_sram: Vec<u8>,
        sobs: [[u16; 16]; 2],
        sob_reset_fault: Option<String>,
        mon_status: [[u32; 24]; 2],
        edma_programs: Option<[Vec<u32>; 5]>,
        /// Program counter (word index) for Engine 0 & Engines 1..4 inside active batch.
        edma_pc: [usize; 5],
        edma_armed_target: [Option<(u32, u32)>; 5], // (sob_idx, target)
        /// Controls up to which step `SOB_LOAD_STEP[0..4]` may retire so tests model both
        /// real overlapping HBM bursts (retire after snapshot) and early-finishing bursts.
        allow_load_retire_up_to: u32,
        batch_step: u32,
        cg_seq: u64,
        cg_completed: u64,
        stress_iter: u32,
        fault: FaultMode,
        qps_destroyed: bool,
        load_dma_executed: usize,
        load_bytes_copied: u64,
    }

    impl FakeOrderStressFabric {
        fn new(fault: FaultMode) -> Self {
            Self {
                tx_hbm: vec![0; FAKE_TX_BACKING],
                rx_hbm: vec![0; FAKE_RX_BACKING],
                rx_sram: vec![0; 8 << 20],
                sobs: [[0; 16]; 2],
                sob_reset_fault: None,
                mon_status: [[0; 24]; 2],
                edma_programs: None,
                edma_pc: [0; 5],
                edma_armed_target: [None; 5],
                allow_load_retire_up_to: 0,
                batch_step: 0,
                cg_seq: 0,
                cg_completed: 0,
                stress_iter: 0,
                fault,
                qps_destroyed: false,
                load_dma_executed: 0,
                load_bytes_copied: 0,
            }
        }

        fn apply_sob(&mut self, card_idx: usize, sob_idx: usize, raw: u32) -> Result<()> {
            if let Some(err) = &self.sob_reset_fault {
                return Err(err.clone().into());
            }
            match sob_apply_write(self.sobs[card_idx][sob_idx], raw) {
                Ok(next) => {
                    self.sobs[card_idx][sob_idx] = next;
                    Ok(())
                }
                Err(e) => {
                    let msg = format!(
                        "SM2_AXI_ERROR_RESPONSE (card reset) on fake card {card_idx} SOB[{sob_idx}]: {e}"
                    );
                    self.sob_reset_fault = Some(msg.clone());
                    Err(msg.into())
                }
            }
        }

        fn read_mem(&self, card_idx: usize, va: u64, len: usize) -> Result<Vec<u8>> {
            if card_idx == 0 {
                let off = (va.checked_sub(FAKE_TX_HBM).ok_or("bad tx va")?) as usize;
                Ok(self.tx_hbm[off..off + len].to_vec())
            } else if va >= FAKE_RX_HBM && va + len as u64 <= FAKE_RX_HBM + self.rx_hbm.len() as u64
            {
                let off = (va - FAKE_RX_HBM) as usize;
                Ok(self.rx_hbm[off..off + len].to_vec())
            } else if va >= FAKE_RX_SRAM
                && va + len as u64 <= FAKE_RX_SRAM + self.rx_sram.len() as u64
            {
                let off = (va - FAKE_RX_SRAM) as usize;
                Ok(self.rx_sram[off..off + len].to_vec())
            } else {
                Err(format!("unknown va {va:#x} len {len}").into())
            }
        }

        fn write_mem(&mut self, card_idx: usize, va: u64, data: &[u8]) -> Result<()> {
            if card_idx == 0 {
                let off = (va.checked_sub(FAKE_TX_HBM).ok_or("bad tx va")?) as usize;
                self.tx_hbm[off..off + data.len()].copy_from_slice(data);
            } else if va >= FAKE_RX_HBM
                && va + data.len() as u64 <= FAKE_RX_HBM + self.rx_hbm.len() as u64
            {
                let off = (va - FAKE_RX_HBM) as usize;
                self.rx_hbm[off..off + data.len()].copy_from_slice(data);
            } else if va >= FAKE_RX_HBM + LOAD_BASE_OFF
                && va + data.len() as u64 <= FAKE_RX_HBM + u64::from(STRESS_HBM_BYTES)
            {
                // Validated receiver HBM load aperture [12 MiB .. 528 MiB) (not backed in host RAM).
            } else if va >= FAKE_RX_SRAM
                && va + data.len() as u64 <= FAKE_RX_SRAM + self.rx_sram.len() as u64
            {
                let off = (va - FAKE_RX_SRAM) as usize;
                self.rx_sram[off..off + data.len()].copy_from_slice(data);
            } else {
                return Err(format!("unknown va {va:#x} len {}", data.len()).into());
            }
            Ok(())
        }

        /// Advance all 5 simulated `compute_edma` QMAN streams until blocked on a fence,
        /// an in-flight load burst completion barrier, or completion.
        fn step_edma_engines(&mut self) -> Result<()> {
            let Some(programs) = self.edma_programs.clone() else {
                return Ok(());
            };
            loop {
                let mut progressed = false;
                for eng in 0..5usize {
                    let prog = &programs[eng];
                    while self.edma_pc[eng] < prog.len() {
                        let pc = self.edma_pc[eng];
                        let w0 = prog[pc];
                        let w1 = prog[pc + 1];
                        let opcode = (w1 >> 24) & 0x1f;
                        match opcode {
                            0x0a => {
                                // PACKET_NOP (2 words)
                                self.edma_pc[eng] += 2;
                                progressed = true;
                            }
                            0x08 => {
                                // PACKET_FENCE (2 words) — stalls until monitor satisfied!
                                let Some((sob_idx, target)) = self.edma_armed_target[eng] else {
                                    return Err("CP_FENCE3 with unarmed monitor".into());
                                };
                                if u32::from(self.sobs[1][sob_idx as usize]) >= target {
                                    // Monitor fired! Queue-armed monitor leaves PROT (0x200) idle.
                                    self.mon_status[1][eng] = 0x200;
                                    self.edma_armed_target[eng] = None;
                                    self.edma_pc[eng] += 2;
                                    progressed = true;
                                } else {
                                    break; // parked on CP_FENCE3
                                }
                            }
                            0x03 => {
                                // PACKET_MSG_LONG (4 words)
                                let addr = u64::from(prog[pc + 2]) | (u64::from(prog[pc + 3]) << 32);
                                let mon_base = sm2_mon_arm_lbw64(G2CF_MON_BASE).unwrap();
                                let sob_base = SM2_BASE_64 + 4 * u64::from(G2CF_SOB_BASE);
                                if addr >= mon_base && addr < mon_base + 24 * 4 {
                                    let row_idx = ((addr - mon_base) / 4) as usize;
                                    let sid = w0 & 0xff;
                                    let mask = (w0 >> 8) & 0xff;
                                    let bit = (!mask & 0xff).trailing_zeros();
                                    let sob_id = (sid << 3) | bit;
                                    let sob_idx = sob_id - G2CF_SOB_BASE;
                                    let target = (w0 >> 17) & 0x7fff;
                                    self.edma_armed_target[eng] = Some((sob_idx, target));
                                    // Queue-armed monitor reads 0x3fd / 0x3fb (PROT bit 9 set!).
                                    let armed_st = 1u32 | (mask << 1) | (1 << 9);
                                    self.mon_status[1][row_idx] = armed_st;
                                } else if addr >= sob_base && addr < sob_base + 16 * 4 {
                                    let sob_idx = ((addr - sob_base) / 4) as usize;
                                    // Model in-flight HBM load burst duration: hold per-engine
                                    // SOB_LOAD_STEP increment until `allow_load_retire_up_to`.
                                    if eng >= 1
                                        && sob_idx >= SOB_LOAD_STEP_BASE as usize
                                        && sob_idx < (SOB_LOAD_STEP_BASE + LOAD_ENGINES) as usize
                                        && u32::from(self.sobs[1][sob_idx])
                                            >= self.allow_load_retire_up_to
                                    {
                                        break;
                                    }
                                    self.apply_sob(1, sob_idx, w0)?;
                                } else {
                                    return Err(format!("unexpected MSG_LONG addr {addr:#x}").into());
                                }
                                self.edma_pc[eng] += 4;
                                progressed = true;
                            }
                            0x09 => {
                                // PACKET_LIN_DMA (6 words)
                                let bytes = w0 as usize;
                                let src = u64::from(prog[pc + 2]) | (u64::from(prog[pc + 3]) << 32);
                                let dst = u64::from(prog[pc + 4]) | (u64::from(prog[pc + 5]) << 32);
                                assert!(
                                    src.is_multiple_of(128)
                                        && dst.is_multiple_of(128)
                                        && bytes.is_multiple_of(128)
                                );
                                if eng == 0 {
                                    let data = self.read_mem(1, src, bytes)?;
                                    self.write_mem(1, dst, &data)?;
                                } else {
                                    // Validate load src/dst fit strictly inside receiver's 528 MiB HBM.
                                    assert!(src >= FAKE_RX_HBM + LOAD_BASE_OFF);
                                    assert!(
                                        src + bytes as u64
                                            <= FAKE_RX_HBM + u64::from(STRESS_HBM_BYTES)
                                    );
                                    assert!(dst >= FAKE_RX_HBM + LOAD_BASE_OFF);
                                    assert!(
                                        dst + bytes as u64
                                            <= FAKE_RX_HBM + u64::from(STRESS_HBM_BYTES)
                                    );
                                    self.load_dma_executed += 1;
                                    self.load_bytes_copied += bytes as u64;
                                }
                                self.edma_pc[eng] += 6;
                                progressed = true;
                            }
                            other => return Err(format!("unexpected QMAN opcode {other:#x}").into()),
                        }
                    }
                }
                if !progressed {
                    break;
                }
            }
            if (0..5).all(|e| self.edma_pc[e] == programs[e].len()) {
                self.cg_completed = self.cg_seq;
            }
            Ok(())
        }
    }

    impl OrderStressTransport for FakeOrderStressFabric {
        fn sender_hbm_va(&self) -> u64 {
            FAKE_TX_HBM
        }
        fn receiver_hbm_va(&self) -> u64 {
            FAKE_RX_HBM
        }
        fn receiver_sram_va(&self) -> u64 {
            FAKE_RX_SRAM
        }
        fn card_upload(&mut self, card_idx: usize, dst_va: u64, data: &[u8]) -> Result<()> {
            self.write_mem(card_idx, dst_va, data)
        }
        fn card_download(&mut self, card_idx: usize, src_va: u64, bytes: usize) -> Result<Vec<u8>> {
            self.read_mem(card_idx, src_va, bytes)
        }
        fn card_read_sob(&self, card_idx: usize, sob_idx: u32) -> Result<u32> {
            if let Some(err) = &self.sob_reset_fault {
                return Err(err.clone().into());
            }
            Ok(u32::from(self.sobs[card_idx][sob_idx as usize]))
        }
        fn card_write_sob(&mut self, card_idx: usize, sob_idx: u32, raw_val: u32) -> Result<()> {
            self.apply_sob(card_idx, sob_idx as usize, raw_val)?;
            let unwedgeable = match self.fault {
                FaultMode::MidBatchStop {
                    stop_iter,
                    drainable: false,
                }
                | FaultMode::ViolationThenMidBatchStop {
                    stop_iter,
                    drainable: false,
                    ..
                } => self.stress_iter > stop_iter,
                _ => false,
            };
            if card_idx == 1 && !unwedgeable {
                self.allow_load_retire_up_to = BATCH_SIZE;
                self.step_edma_engines()?;
            }
            Ok(())
        }
        fn card_clear_sob(&mut self, card_idx: usize, sob_idx: u32) -> Result<()> {
            self.apply_sob(card_idx, sob_idx as usize, sob_set(0).unwrap())
        }
        fn card_clear_all_sobs(&mut self, card_idx: usize) -> Result<()> {
            for idx in 0..self.sobs[card_idx].len() {
                self.apply_sob(card_idx, idx, sob_set(0).unwrap())?;
            }
            Ok(())
        }
        fn card_read_mon_status(&self, card_idx: usize, mon_idx: u32) -> Result<u32> {
            Ok(self.mon_status[card_idx][mon_idx as usize])
        }
        fn card_audit_monitors_idle(&self, card_idx: usize) -> Result<()> {
            for (i, &st) in self.mon_status[card_idx].iter().enumerate() {
                if !is_mon_status_idle(st) {
                    return Err(format!("card {card_idx} mon {i} not idle: {st:#x}").into());
                }
            }
            Ok(())
        }
        fn receiver_configure_edma_monitors(&mut self, _hbm_load: bool) -> Result<()> {
            self.card_audit_monitors_idle(1)
        }
        fn receiver_upload_edma_programs(&mut self, programs: &[Vec<u32>; 5]) -> Result<Job> {
            self.edma_programs = Some(programs.clone());
            Ok(Job {
                group: crate::packets::Group::Edma,
                program: 0x1001_5000_5000_0000,
                program_bytes: (programs[0].len() * 4) as u32,
                context: None,
                ecb: 0x5000_a000,
                per_engine: true,
                completions: 5,
            })
        }
        fn receiver_dispatch_edma_job(&mut self, _job: Job) -> Result<u64> {
            self.cg_seq += 1;
            self.edma_pc = [0; 5];
            self.edma_armed_target = [None; 5];
            self.batch_step = 0;
            self.allow_load_retire_up_to = 0;
            self.step_edma_engines()?;
            Ok(self.cg_seq)
        }
        fn receiver_wait_compute_cg(&mut self, target: u64, timeout: Duration) -> Result<bool> {
            self.check_not_stopped()?;
            self.receiver_drain_compute_cg(target, timeout)
        }
        fn receiver_drain_compute_cg(&mut self, target: u64, _timeout: Duration) -> Result<bool> {
            let unwedgeable = match self.fault {
                FaultMode::MidBatchStop {
                    stop_iter,
                    drainable: false,
                }
                | FaultMode::ViolationThenMidBatchStop {
                    stop_iter,
                    drainable: false,
                    ..
                } => self.stress_iter > stop_iter,
                _ => false,
            };
            if !unwedgeable {
                // Allow the final in-flight load burst to complete during batch CG drain.
                self.allow_load_retire_up_to = BATCH_SIZE;
                self.step_edma_engines()?;
            }
            Ok(self.cg_completed >= target)
        }
        fn send_wiring_probe(&mut self, probe: WiringProbeDesc) -> Result<()> {
            let data = self.read_mem(probe.src_idx, probe.src_va, probe.bytes as usize)?;
            let target_va = if matches!(self.fault, FaultMode::WiringMismatch) && probe.sub_nic == 1
            {
                // Land in wrong port slot (sub 2 instead of sub 1) to simulate swapped wiring!
                probe.dst_va + 256
            } else {
                probe.dst_va
            };
            self.write_mem(probe.dst_idx, target_va, &data)?;
            self.apply_sob(probe.dst_idx, probe.remote_sob_idx as usize, SOB_ADD_ONE)?;
            Ok(())
        }
        fn issue_stress_send(&mut self, sends: &[WtdSendDesc]) -> Result<Vec<(usize, u32)>> {
            let iter = self.stress_iter;
            let step_i = self.batch_step;
            self.stress_iter += 1;
            self.batch_step += 1;

            match self.fault {
                FaultMode::MidBatchStop { stop_iter, .. }
                | FaultMode::ViolationThenMidBatchStop { stop_iter, .. }
                    if iter >= stop_iter =>
                {
                    return Err("simulated SIGTERM/stop mid-batch".into());
                }
                _ => {}
            }

            // Advance load engines: previous step retires (`step_i`), and burst `step_i` begins.
            // If simulating early load completion on this iteration, let burst `step_i` finish
            // BEFORE the payload/snapshot arrives (`step_i + 1`).
            self.allow_load_retire_up_to = match self.fault {
                FaultMode::EarlyLoadCompletion { early_from_iter } if iter >= early_from_iter => {
                    step_i + 1
                }
                _ => step_i,
            };
            self.step_edma_engines()?;

            // Assemble total span written by this exchange (1-port or 3-port).
            let base_rx = sends.iter().map(|s| s.remote_addr).min().unwrap();
            let total_len: usize = sends.iter().map(|s| s.bytes as usize).sum();
            let mut deferred_writes: Vec<(u64, u8)> = Vec::new();

            for (s_idx, s) in sends.iter().enumerate() {
                let mut payload = self.read_mem(s.src_idx, s.local_addr, s.bytes as usize)?;
                let stripe_off = (s.remote_addr - base_rx) as usize;
                let stripe_end = stripe_off + payload.len();

                // Inject signal-before-data race: withhold 1 byte until AFTER on-card consumer reads!
                let withhold_off = match self.fault {
                    FaultMode::SignalBeforeLastByte { target_iter }
                    | FaultMode::ViolationThenMidBatchStop {
                        violation_iter: target_iter,
                        ..
                    } if iter == target_iter => Some(total_len - 1),
                    FaultMode::SignalBeforeStripeEnd {
                        target_iter,
                        stripe,
                    } if iter == target_iter && s_idx == stripe => Some(stripe_end - 1),
                    FaultMode::SignalBeforeMidByte { target_iter } if iter == target_iter => {
                        Some(total_len / 2)
                    }
                    FaultMode::SignalBeforeFirstByte { target_iter } if iter == target_iter => {
                        Some(0)
                    }
                    FaultMode::SignalBeforeFullSampleInterior {
                        target_iter,
                        offset,
                    } if iter == target_iter => Some(offset),
                    _ => None,
                };
                if let Some(off) = withhold_off {
                    if off >= stripe_off && off < stripe_end {
                        let rel = off - stripe_off;
                        let real_byte = payload[rel];
                        let old_byte = self.read_mem(1, base_rx + off as u64, 1)?[0];
                        // Leave OLD byte in rx_buf while SOB fires, deferring real byte until after!
                        payload[rel] = old_byte;
                        deferred_writes.push((base_rx + off as u64, real_byte));
                    }
                }
                self.write_mem(s.dst_idx, s.remote_addr, &payload)?;
                if let FaultMode::TailOverrun { target_iter } = self.fault {
                    if iter == target_iter && stripe_end == total_len {
                        let guard_va = base_rx + total_len as u64;
                        let g = self.read_mem(1, guard_va, 1)?[0];
                        self.write_mem(1, guard_va, &[g ^ 0xff])?;
                    }
                }
            }

            // Deliver remote SOB increments -> wakes DCORE0_EDMA_0 immediately!
            for s in sends {
                self.apply_sob(s.dst_idx, s.remote_sob_idx as usize, SOB_ADD_ONE)?;
                self.apply_sob(s.src_idx, 4 + usize::from(s.sub_nic), SOB_ADD_ONE)?;
            }
            self.step_edma_engines()?;

            // NOW commit the deferred byte into rx_buf AFTER DCORE0_EDMA_0 already snapshotted it!
            // A host read of rx_buf would see the new byte and MISS this race; our on-card consumer caught it!
            for (va, b) in deferred_writes {
                self.write_mem(1, va, &[b])?;
            }

            Ok(sends
                .iter()
                .map(|s| (s.src_idx, 4 + u32::from(s.sub_nic)))
                .collect())
        }
        fn check_async_errors(&self) -> Result<()> {
            Ok(())
        }
        fn destroy_all_qps_now(&mut self) {
            self.qps_destroyed = true;
        }
        fn check_not_stopped(&self) -> Result<()> {
            Ok(())
        }
        fn poll_sleep(&self, _d: Duration) {}
    }

    fn custom_plan(cases: Vec<StressCase>, m0: u8, m1: u8) -> OrderStressPlan {
        let mut plan = OrderStressPlan::build(&OrderStressConfig {
            sender_module: m0,
            receiver_module: m1,
            run: StressRun::Smoke,
            timeout_secs: 10,
            dry_run: false,
            stop_on_violation: false,
            wtd_sha: None,
        })
        .unwrap();
        plan.total_exchanges = cases.iter().map(|c| c.iters).sum();
        plan.total_full_compares = cases.iter().map(StressCase::batches).sum();
        plan.cases = cases;
        plan
    }

    #[test]
    fn four_run_suite_exceeds_100k_exchanges_and_adaptive_load_fits_budget() {
        let mut grand_total = 0u32;
        let mut saw_1p = false;
        let mut saw_3p = false;
        let mut saw_hbm = false;
        let mut saw_sram = false;
        let mut saw_load_off = false;
        let mut saw_load_on = false;
        let mut saw_unaligned = false;
        let mut distinct_load_sizes = std::collections::BTreeSet::new();
        let mut min_size = u32::MAX;
        let mut max_size = 0u32;

        for run in [StressRun::Run1, StressRun::Run2, StressRun::Run3, StressRun::Run4] {
            let plan = OrderStressPlan::build(&OrderStressConfig {
                sender_module: 0,
                receiver_module: 2,
                run,
                ..OrderStressConfig::default()
            })
            .unwrap();
            assert!(plan.max_pulses_per_port <= NET_MAX_PULSES);
            grand_total += plan.total_exchanges;
            let mut est_run_us = 0u64;
            for c in &plan.cases {
                saw_1p |= c.ports == 1;
                saw_3p |= c.ports == 3;
                saw_hbm |= c.dst == DstMemory::Hbm;
                saw_sram |= c.dst == DstMemory::Sram;
                saw_load_off |= !c.hbm_load;
                saw_load_on |= c.hbm_load;
                saw_unaligned |= !c.bytes.is_multiple_of(64);
                min_size = min_size.min(c.bytes);
                max_size = max_size.max(c.bytes);
                let lp = c.load_plan();
                if c.hbm_load {
                    distinct_load_sizes.insert(lp.total_bytes_per_engine);
                    assert!(
                        lp.est_load_us >= 2 * lp.est_exch_us,
                        "case {} load {}us < 2x est_exch {}us",
                        c.name,
                        lp.est_load_us,
                        lp.est_exch_us
                    );
                    assert!((1..=MAX_LOAD_COPIES_PER_STEP).contains(&lp.copies_per_step));
                    assert!(u64::from(lp.copy_bytes) <= LOAD_SLOT_BYTES);
                    est_run_us += u64::from(c.iters) * u64::from(lp.est_load_us);
                } else {
                    est_run_us += u64::from(c.iters) * u64::from(lp.est_exch_us);
                }
                // Verify generated compute_edma static programs fit < 8192 B and align to 128 B!
                let progs = build_consumer_and_load_programs(
                    c,
                    FAKE_RX_HBM + RX_BUF_OFF,
                    FAKE_RX_HBM + SNAP_BUF_OFF,
                    FAKE_RX_HBM + FULL_SNAP_OFF,
                    FAKE_RX_HBM + LOAD_BASE_OFF,
                )
                .unwrap();
                assert_eq!(progs[0].len() * 4, 7192);
                assert!(progs.iter().all(|p| p.len() == progs[0].len()));
            }
            // Every run must complete comfortably inside its 60 s budget.
            assert!(
                est_run_us < 20_000_000,
                "run {} estimated duration {} us too close to 60 s budget",
                run.label(),
                est_run_us
            );
        }
        assert!(grand_total >= 100_000, "expected >= 100k exchanges, got {grand_total}");
        assert_eq!(grand_total, 103_552);
        assert!(
            distinct_load_sizes.len() >= 8,
            "load size must scale across transfer times, got {:?}",
            distinct_load_sizes
        );
        assert!(saw_1p && saw_3p && saw_hbm && saw_sram && saw_load_off && saw_load_on && saw_unaligned);
        assert_eq!(min_size, 64);
        assert!(max_size >= (4 << 20));
    }

    #[test]
    fn all_six_pairs_of_modules_0_to_3_produce_valid_dry_run_wiring_plans() {
        let expected: BTreeMap<(u8, u8), ([u8; 3], [u8; 3])> = BTreeMap::from([
            ((0, 1), ([13, 14, 15], [13, 14, 15])),
            ((0, 2), ([10, 11, 12], [16, 17, 18])),
            ((0, 3), ([0, 1, 3], [0, 1, 3])),
            ((1, 2), ([0, 1, 3], [0, 1, 3])),
            ((1, 3), ([16, 17, 18], [16, 17, 18])),
            ((2, 3), ([10, 11, 12], [10, 11, 12])),
        ]);
        for (&(m0, m1), &(want_a, want_b)) in &expected {
            let plan = OrderStressPlan::build(&OrderStressConfig {
                sender_module: m0,
                receiver_module: m1,
                run: StressRun::Run1,
                dry_run: true,
                ..OrderStressConfig::default()
            })
            .unwrap();
            let got_a = plan.forward_links.map(|l| l.local_port);
            let got_b = plan.forward_links.map(|l| l.remote_port);
            assert_eq!(got_a, want_a, "pair ({m0},{m1}) local ports");
            assert_eq!(got_b, want_b, "pair ({m0},{m1}) remote ports");
            let text = plan.format_dry_run();
            assert!(text.contains(&format!("--modules {m0},{m1}")));
            assert!(text.contains("HLS2 wiring"));
            assert!(text.contains("zero new firmware"));
            assert!(text.contains("5=INCONCLUSIVE"));
        }
        // Invalid pairs refused.
        assert!(OrderStressPlan::build(&OrderStressConfig {
            sender_module: 2,
            receiver_module: 2,
            ..OrderStressConfig::default()
        })
        .is_err());
        assert!(OrderStressPlan::build(&OrderStressConfig {
            sender_module: 0,
            receiver_module: 8,
            ..OrderStressConfig::default()
        })
        .is_err());
    }

    #[test]
    fn healthy_fake_fabric_passes_all_axes_with_100_percent_proven_load_overlap() {
        let plan = custom_plan(
            vec![
                StressCase { name: "t_hbm_1p_65B", dst: DstMemory::Hbm, ports: 1, bytes: 65, hbm_load: false, iters: 64 },
                StressCase { name: "t_hbm_3p_4099B", dst: DstMemory::Hbm, ports: 3, bytes: 4099, hbm_load: true, iters: 64 },
                StressCase { name: "t_sram_3p_4099B", dst: DstMemory::Sram, ports: 3, bytes: 4099, hbm_load: true, iters: 64 },
            ],
            0,
            2,
        );
        let mut fake = FakeOrderStressFabric::new(FaultMode::None);
        let out = execute_order_stress(&plan, &mut fake);
        assert_eq!(out.exit_code(), EXIT_PASS, "hw_error={:?} violations={:?} inc={:?}", out.hw_error, out.violations, out.inconclusive_cases);
        assert_eq!(out.exchanges_completed, 192);
        assert_eq!(out.full_compares_completed, 3);
        assert!(out.violations.is_empty());
        assert!(out.inconclusive_cases.is_empty());
        assert!(fake.load_dma_executed >= 2 * 4 * BATCH_SIZE as usize);
        assert!(fake.load_bytes_copied > 0);
        fake.card_audit_monitors_idle(1).unwrap();
    }

    #[test]
    fn early_load_completion_reports_inconclusive_below_95_percent() {
        let make_plan = || {
            custom_plan(
                vec![StressCase {
                    name: "load_overlap_check",
                    dst: DstMemory::Hbm,
                    ports: 3,
                    bytes: 4099,
                    hbm_load: true,
                    iters: 64,
                }],
                0,
                1,
            )
        };

        // 1. Load finishes early on ALL 64 iterations (0/64 = 0% < 95%) -> INCONCLUSIVE (exit 5)!
        let mut fake_zero =
            FakeOrderStressFabric::new(FaultMode::EarlyLoadCompletion { early_from_iter: 0 });
        let out_zero = execute_order_stress(&make_plan(), &mut fake_zero);
        assert_eq!(out_zero.exit_code(), EXIT_INCONCLUSIVE);
        assert!(out_zero.violations.is_empty());
        assert!(out_zero.hw_error.is_none());
        assert_eq!(out_zero.inconclusive_cases.len(), 1);
        assert_eq!(out_zero.inconclusive_cases[0].load_active, 0);
        assert_eq!(out_zero.inconclusive_cases[0].iters, 64);

        // 2. Boundary below threshold: 60/64 = 93.75% < 95% -> INCONCLUSIVE (exit 5)!
        let mut fake_low =
            FakeOrderStressFabric::new(FaultMode::EarlyLoadCompletion { early_from_iter: 60 });
        let out_low = execute_order_stress(&make_plan(), &mut fake_low);
        assert_eq!(out_low.exit_code(), EXIT_INCONCLUSIVE);
        assert_eq!(out_low.inconclusive_cases[0].load_active, 60);

        // 3. Boundary at/above threshold: 61/64 = 95.31% >= 95% -> PASS (exit 0)!
        let mut fake_ok =
            FakeOrderStressFabric::new(FaultMode::EarlyLoadCompletion { early_from_iter: 61 });
        let out_ok = execute_order_stress(&make_plan(), &mut fake_ok);
        assert_eq!(out_ok.exit_code(), EXIT_PASS);
        assert!(out_ok.inconclusive_cases.is_empty());
    }

    #[test]
    fn offline_proof_signal_before_stripe0_and_stripe1_ends_on_non_full_iterations() {
        // 1. 3-port 4,099 B: stripes [0..1367), [1367..2733), [2733..4099).
        //    Check stripe 0 end (offset 1366) on iter 13 (13 % 4 == 1 -> tightest slot 0; NOT full-compare iter 63!).
        {
            let plan = custom_plan(
                vec![StressCase {
                    name: "race_s0_4099",
                    dst: DstMemory::Hbm,
                    ports: 3,
                    bytes: 4099,
                    hbm_load: true,
                    iters: 64,
                }],
                0,
                2,
            );
            let mut fake = FakeOrderStressFabric::new(FaultMode::SignalBeforeStripeEnd {
                target_iter: 13,
                stripe: 0,
            });
            let out = execute_order_stress(&plan, &mut fake);
            assert_eq!(out.exit_code(), EXIT_VIOLATION);
            assert_eq!(out.violations.len(), 1);
            let v = &out.violations[0];
            assert_eq!(v.probe, ProbeKind::Stripe0End);
            assert_eq!(v.iter, 13);
            assert_eq!(v.offset, 1366);
            assert!(v.stale_prev);
        }

        // 2. 3-port 4,099 B: check stripe 1 end (offset 2732) on iter 14 (14 % 4 == 2 -> tightest slot 0; NOT iter 63!).
        {
            let plan = custom_plan(
                vec![StressCase {
                    name: "race_s1_4099",
                    dst: DstMemory::Hbm,
                    ports: 3,
                    bytes: 4099,
                    hbm_load: true,
                    iters: 64,
                }],
                1,
                2,
            );
            let mut fake = FakeOrderStressFabric::new(FaultMode::SignalBeforeStripeEnd {
                target_iter: 14,
                stripe: 1,
            });
            let out = execute_order_stress(&plan, &mut fake);
            assert_eq!(out.exit_code(), EXIT_VIOLATION);
            assert_eq!(out.violations.len(), 1);
            let v = &out.violations[0];
            assert_eq!(v.probe, ProbeKind::Stripe1End);
            assert_eq!(v.iter, 14);
            assert_eq!(v.offset, 2732);
            assert!(v.stale_prev);
        }

        // 3. Shared 128 B line on small 3-port transfer (129 B: stripes [0..43), [43..86), [86..129);
        //    stripe 0 end = 42 and stripe 1 end = 85 BOTH live inside line 0..128!).
        for (target_iter, stripe, want_probe, want_off) in [
            (1u32, 0usize, ProbeKind::Stripe0End, 42usize),
            (2u32, 1usize, ProbeKind::Stripe1End, 85usize),
        ] {
            let plan = custom_plan(
                vec![StressCase {
                    name: "race_shared_line_129B",
                    dst: DstMemory::Hbm,
                    ports: 3,
                    bytes: 129,
                    hbm_load: true,
                    iters: 64,
                }],
                0,
                3,
            );
            let mut fake = FakeOrderStressFabric::new(FaultMode::SignalBeforeStripeEnd {
                target_iter,
                stripe,
            });
            let out = execute_order_stress(&plan, &mut fake);
            assert_eq!(out.exit_code(), EXIT_VIOLATION);
            assert_eq!(out.violations.len(), 1, "shared-line dedup for {want_probe:?}");
            assert_eq!(out.violations[0].probe, want_probe);
            assert_eq!(out.violations[0].iter, target_iter);
            assert_eq!(out.violations[0].offset, want_off);
            assert!(out.violations[0].stale_prev);
        }

        // 4. Verify 3-port probe rotation gives EVERY stripe end the tightest slot (slot 0)
        //    in >= 25% of steps across a 64-step batch!
        let case = StressCase {
            name: "rot_check",
            dst: DstMemory::Hbm,
            ports: 3,
            bytes: 4099,
            hbm_load: true,
            iters: 64,
        };
        let mut slot0_counts = BTreeMap::new();
        for step in 0..BATCH_SIZE {
            let sched = probe_schedule_for_step(&case, step).unwrap();
            *slot0_counts.entry(sched[0].probe.as_str()).or_insert(0u32) += 1;
        }
        assert_eq!(slot0_counts["stripe0_end"], 16);
        assert_eq!(slot0_counts["stripe1_end"], 16);
        assert_eq!(slot0_counts["last"], 32);
    }

    #[test]
    fn offline_proof_signal_before_data_caught_for_last_mid_first_full_and_guard() {
        // 1. Signal before LAST byte on 3-port unaligned 4,099 B transfer under HBM load:
        //    rx_buf receives the real last byte right AFTER DCORE0_EDMA_0's snapshot, proving
        //    a host read of rx_buf would miss it while our on-card consumer reports it!
        {
            let plan = custom_plan(
                vec![StressCase {
                    name: "race_last",
                    dst: DstMemory::Hbm,
                    ports: 3,
                    bytes: 4099,
                    hbm_load: true,
                    iters: 64,
                }],
                1,
                2,
            );
            let mut fake = FakeOrderStressFabric::new(FaultMode::SignalBeforeLastByte { target_iter: 17 });
            let out = execute_order_stress(&plan, &mut fake);
            assert_eq!(out.exit_code(), EXIT_VIOLATION);
            assert_eq!(out.violations.len(), 1);
            let v = &out.violations[0];
            assert_eq!(v.probe, ProbeKind::Last);
            assert_eq!(v.bytes, 4099);
            assert_eq!(v.ports, 3);
            assert_eq!(v.iter, 17);
            assert_eq!(v.offset, 4098);
            assert!(v.stale_prev, "must identify stale byte from iteration 16");
            assert_eq!(out.drain, DrainState::NotNeeded);
        }

        // 2. Signal before MIDDLE byte (offset = size / 2 = 2049).
        {
            let plan = custom_plan(
                vec![StressCase {
                    name: "race_mid",
                    dst: DstMemory::Hbm,
                    ports: 1,
                    bytes: 4099,
                    hbm_load: false,
                    iters: 64,
                }],
                0,
                1,
            );
            let mut fake = FakeOrderStressFabric::new(FaultMode::SignalBeforeMidByte { target_iter: 5 });
            let out = execute_order_stress(&plan, &mut fake);
            assert_eq!(out.exit_code(), EXIT_VIOLATION);
            assert_eq!(out.violations[0].probe, ProbeKind::Mid);
            assert_eq!(out.violations[0].offset, 2049);
            assert!(out.violations[0].stale_prev);
        }

        // 3. Signal before FIRST byte (offset = 0) on SRAM destination (iter 0 % 4 == 0 -> First probed!).
        {
            let plan = custom_plan(
                vec![StressCase {
                    name: "race_first",
                    dst: DstMemory::Sram,
                    ports: 3,
                    bytes: 65,
                    hbm_load: true,
                    iters: 64,
                }],
                2,
                3,
            );
            let mut fake = FakeOrderStressFabric::new(FaultMode::SignalBeforeFirstByte { target_iter: 0 });
            let out = execute_order_stress(&plan, &mut fake);
            assert_eq!(out.exit_code(), EXIT_VIOLATION);
            assert_eq!(out.violations.len(), 1);
            assert_eq!(out.violations[0].probe, ProbeKind::First);
            assert_eq!(out.violations[0].offset, 0);
            assert!(out.violations[0].stale_prev);
        }

        // 4. Signal before INTERIOR byte (offset 777, outside captured stripe-end lines)
        //    on the sampled full-compare iteration (iter 63)!
        {
            let plan = custom_plan(
                vec![StressCase {
                    name: "race_full_interior",
                    dst: DstMemory::Hbm,
                    ports: 3,
                    bytes: 4099,
                    hbm_load: true,
                    iters: 64,
                }],
                0,
                3,
            );
            let mut fake = FakeOrderStressFabric::new(FaultMode::SignalBeforeFullSampleInterior {
                target_iter: 63,
                offset: 777,
            });
            let out = execute_order_stress(&plan, &mut fake);
            assert_eq!(out.exit_code(), EXIT_VIOLATION);
            assert_eq!(out.violations.len(), 1);
            assert_eq!(out.violations[0].probe, ProbeKind::Full);
            assert_eq!(out.violations[0].offset, 777);
            assert!(out.violations[0].stale_prev);
        }

        // 5. Tail overrun on unaligned 4,099 B caught at trailing guard offset 4,099.
        {
            let plan = custom_plan(
                vec![StressCase {
                    name: "tail_overrun",
                    dst: DstMemory::Hbm,
                    ports: 1,
                    bytes: 4099,
                    hbm_load: false,
                    iters: 64,
                }],
                0,
                1,
            );
            let mut fake = FakeOrderStressFabric::new(FaultMode::TailOverrun { target_iter: 2 });
            let out = execute_order_stress(&plan, &mut fake);
            assert_eq!(out.exit_code(), EXIT_VIOLATION);
            assert!(out.violations.iter().any(|v| v.probe == ProbeKind::Guard && v.offset == 4099));
        }
    }

    #[test]
    fn violation_followed_by_hw_error_keeps_exit_code_2_and_not_drained_stays_4() {
        let make_plan = || {
            custom_plan(
                vec![StressCase {
                    name: "viol_then_stop",
                    dst: DstMemory::Hbm,
                    ports: 3,
                    bytes: 4099,
                    hbm_load: true,
                    iters: 128, // 2 batches: violation in batch 0 (iter 5), HW error in batch 1 (iter 70)
                }],
                0,
                2,
            )
        };

        // 1. Violation in batch 0 + drainable HW stop in batch 1 -> EXIT_VIOLATION (2),
        //    with BOTH violations and hw_error preserved!
        let mut fake_drained = FakeOrderStressFabric::new(FaultMode::ViolationThenMidBatchStop {
            violation_iter: 5,
            stop_iter: 70,
            drainable: true,
        });
        let out_v = execute_order_stress(&make_plan(), &mut fake_drained);
        assert_eq!(out_v.exit_code(), EXIT_VIOLATION);
        assert_eq!(out_v.violations.len(), 1);
        assert!(out_v.hw_error.is_some());
        assert_eq!(out_v.drain, DrainState::Drained);
        assert!(fake_drained.qps_destroyed);

        // 2. Violation in batch 0 + undrainable HW stop in batch 1 -> EXIT_NOT_DRAINED (4),
        //    with violations and hw_error still preserved!
        let mut fake_wedged = FakeOrderStressFabric::new(FaultMode::ViolationThenMidBatchStop {
            violation_iter: 5,
            stop_iter: 70,
            drainable: false,
        });
        let out_nd = execute_order_stress(&make_plan(), &mut fake_wedged);
        assert_eq!(out_nd.exit_code(), EXIT_NOT_DRAINED);
        assert_eq!(out_nd.violations.len(), 1);
        assert!(out_nd.hw_error.is_some());
        assert_eq!(out_nd.drain, DrainState::NotDrained);
    }

    #[test]
    fn wiring_mismatch_refuses_before_sending_any_stress_exchange() {
        let plan = custom_plan(
            vec![StressCase {
                name: "never_runs",
                dst: DstMemory::Hbm,
                ports: 1,
                bytes: 64,
                hbm_load: false,
                iters: 64,
            }],
            0,
            2,
        );
        let mut fake = FakeOrderStressFabric::new(FaultMode::WiringMismatch);
        let out = execute_order_stress(&plan, &mut fake);
        assert_eq!(out.exit_code(), EXIT_HW_ERROR);
        assert_eq!(out.exchanges_completed, 0);
        let msg = out.hw_error.unwrap();
        assert!(msg.contains("wiring mismatch") && msg.contains("HW 11") && msg.contains("HW 17"), "{msg}");
    }

    #[test]
    fn mid_batch_abort_destroys_qps_and_reports_exact_drain_state() {
        let plan = custom_plan(
            vec![StressCase {
                name: "abort_test",
                dst: DstMemory::Hbm,
                ports: 3,
                bytes: 64,
                hbm_load: true,
                iters: 64,
            }],
            1,
            3,
        );

        // 1. Drainable mid-batch abort (after 7 of 64 exchanges):
        //    execute_order_stress destroys QPs, raises SOB_REMOTE_ARRIVAL = 64 * 3,
        //    drains all 5 compute_edma engines, and exits EXIT_HW_ERROR (3) with DrainState::Drained.
        let mut fake_drain = FakeOrderStressFabric::new(FaultMode::MidBatchStop {
            stop_iter: 7,
            drainable: true,
        });
        let out_ok = execute_order_stress(&plan, &mut fake_drain);
        assert_eq!(out_ok.exit_code(), EXIT_HW_ERROR);
        assert_eq!(out_ok.drain, DrainState::Drained);
        assert!(fake_drain.qps_destroyed);
        assert!(fake_drain.cg_completed == fake_drain.cg_seq);
        fake_drain.card_audit_monitors_idle(1).unwrap();

        // 2. Wedged receiver queue on mid-batch abort:
        //    execute_order_stress destroys QPs, attempts drain, detects CG not retired,
        //    and exits EXIT_NOT_DRAINED (4) with DrainState::NotDrained.
        let mut fake_wedged = FakeOrderStressFabric::new(FaultMode::MidBatchStop {
            stop_iter: 7,
            drainable: false,
        });
        let out_bad = execute_order_stress(&plan, &mut fake_wedged);
        assert_eq!(out_bad.exit_code(), EXIT_NOT_DRAINED);
        assert_eq!(out_bad.drain, DrainState::NotDrained);
        assert!(fake_wedged.qps_destroyed);
    }

    #[test]
    fn fake_order_stress_catches_sob_overflow_0x8000_7fff_and_underflow() {
        let mut fake = FakeOrderStressFabric::new(FaultMode::None);
        fake.card_write_sob(1, SOB_SNAP_DONE, SOB_ADD_ONE).unwrap();
        let err = fake.card_write_sob(1, SOB_SNAP_DONE, 0x8000_7fff).unwrap_err();
        assert!(err.to_string().contains("card reset"), "{err}");

        let mut fake2 = FakeOrderStressFabric::new(FaultMode::None);
        let err2 = fake2
            .card_write_sob(1, SOB_SNAP_DONE, g2cf_proto::network::sm2::SOB_SUB_ONE)
            .unwrap_err();
        assert!(err2.to_string().contains("card reset"), "{err2}");
    }
}
