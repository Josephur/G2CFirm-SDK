// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room `#![no_std]` ABI and preflight validators for Gaudi 2 Stage-5
//! PDMA Engine ARC firmware (`eng_g2cf_pdma_rx` on `PDMA_0` / ARC 41 and
//! `eng_g2cf_pdma_tx` on `PDMA_1` / ARC 42).
//!
//! Layout and constants mirror `upstream pdma_abi.h` word for word.
//!
//! Hardware & protocol provenance (Tier B):
//! - `gaudi2_arc_common_packets.h`: `CPU_ID_PDMA_QMAN_ARC0 = 41`, `ARC1 = 42`,
//!   `ENG_TYPE_PDMA_TX = 5`, `ENG_TYPE_PDMA_RX = 6`
//! - `gaudi2_arc_host_packets.h`: `engine_config_t`, `dccm_queue_count`,
//!   `eng_resp_config`, `watch_dog_sob_id[16]`
//! - `gaudi2_arc_eng_packets.h`: `eng_pdma_arc_cmd_t` (`0, 1, 4, 5`)
//! - `gaudi2_arc_sched_packets.h`: `sched_arc_cmd_pdma_batch_transfer_t`,
//!   `sched_arc_pdma_commands_params_t`, `sched_arc_pdma_dir_t`
//! - `gaudi2_packets.h`: `PACKET_WREG_32`, `PACKET_MSG_LONG`, `PACKET_LIN_DMA`
//! - `pdma0_core_ctx_regs.h`, `pdma0_qm_regs.h`, `pdma0_qm_arc_aux_regs.h`
//! - `gaudi2.h` / `gaudi2P.h`: Host VA, virtual MSI-X hole, SRAM, user HBM VA
//! - `scal/configs/gaudi2/default.json`: `pdma_rx` (2 queues) and `pdma_tx` (3 queues)

use crate::ProtoError;
use crate::mem_map::{CFG_BASE, SRAM_BASE_ADDR, SRAM_SIZE};
use core::mem::{offset_of, size_of};

// ---- DCCM control block identity & placement ----

pub const CTRL_OFFSET: u32 = 0x3000;
pub const MAGIC: u32 = 0x314D_5047; // "GPM1"
pub const RING_MAGIC: u32 = 0x324D_5047; // "GPM2"
pub const ABI: u32 = 1;

// ---- Capability bitmask ----

pub const CAP_ROLE_RX: u32 = 1;
pub const CAP_ROLE_TX: u32 = 2;
pub const CAP_QUEUE_BATCH: u32 = 4;
pub const CAP_RING: u32 = 8;
pub const CAP_FRAGMENT: u32 = 16;
pub const CAP_MEMSET: u32 = 32;
pub const CAP_STRIDED_GATE: u32 = 64;
pub const CAP_WATCHDOG_SOB: u32 = 128;
pub const CAP_QUEUE_LEASE: u32 = 256;
pub const CAP_TX_REDUCE_FP32_ADD_RECEIPT: u32 = 4096;
pub const LEASE_OFFSET: u32 = 0x3400;
pub const LEASE_MAGIC: u32 = 0x314c_5047;
mod lease;
pub use lease::QueueLease;
mod stock;
pub use stock::*;
mod device;
pub use device::*;

pub const COMMON_CAPS: u32 = CAP_QUEUE_BATCH
    | CAP_RING
    | CAP_FRAGMENT
    | CAP_MEMSET
    | CAP_STRIDED_GATE
    | CAP_WATCHDOG_SOB
    | CAP_QUEUE_LEASE;
pub const RX_CAPS: u32 = CAP_ROLE_RX | COMMON_CAPS; // 0x1FD
pub const TX_CAPS: u32 = CAP_ROLE_TX | COMMON_CAPS; // 0x1FE
pub const TX_REDUCE_RECEIPT_CAPS: u32 = TX_CAPS | CAP_TX_REDUCE_FP32_ADD_RECEIPT; // 0x11FE

// ---- Lifecycle states ----

pub const STATE_BOOT: u32 = 1;
pub const STATE_READY: u32 = 2;
pub const STATE_FAULT: u32 = 3;

// ---- Hardware identities & SCAL engine groups (Tier B) ----

pub const ROLE_RX: u32 = 0;
pub const ROLE_TX: u32 = 1;
pub const ARC_RX: u32 = 41;
pub const ARC_TX: u32 = 42;
pub const ENG_TYPE_TX: u32 = 5;
pub const ENG_TYPE_RX: u32 = 6;

pub const PDMA0_DCCM_CFG_OFF: u64 = 0x04C8_0000;
pub const PDMA1_DCCM_CFG_OFF: u64 = 0x04C9_0000;
pub const PDMA0_DCCM_ADDR: u64 = CFG_BASE + PDMA0_DCCM_CFG_OFF;
pub const PDMA1_DCCM_ADDR: u64 = CFG_BASE + PDMA1_DCCM_CFG_OFF;

pub const RX_MAX_QUEUES: u32 = 2;
pub const TX_MAX_QUEUES: u32 = 3;
pub const MAX_QUEUES: u32 = 3;
pub const DCCM_QUEUE_SIZE: u32 = 0x0800;
pub const DCCM_QUEUE_HALF: u32 = 0x0400;
pub const DCCM_QUEUE_POISON: u32 = 0x8F8F_8F8F;

pub const GROUP_TX_CMD: u32 = 4;
pub const GROUP_TX_DATA: u32 = 5;
pub const GROUP_RX: u32 = 6;
pub const GROUP_SCALEOUT_RECV: u32 = 1;
pub const GROUP_SCALEOUT_SEND: u32 = 3;

// ---- Operating modes ----

pub const MODE_STOCK_QUEUE: u32 = 0;
pub const MODE_RING: u32 = 1;

// ---- Transfer directions (Tier B sched_arc_pdma_dir_t) ----

pub const DIR_DEV2HOST: u32 = 0;
pub const DIR_HOST2DEV: u32 = 1;
pub const DIR_DEV2DEV: u32 = 2;
pub const DIR_COUNT: u32 = 3;

// ---- Engine PDMA opcodes (Tier B eng_pdma_arc_cmd_t) ----

pub const CMD_BATCH_WITH_FRAG: u32 = 0;
pub const CMD_BATCH_NO_FRAG: u32 = 1;
pub const CMD_UNUSED2: u32 = 2;
pub const CMD_UNUSED3: u32 = 3;
pub const CMD_BATCH_WITH_FRAG_CAST: u32 = 4;
pub const CMD_BATCH_NO_FRAG_CAST: u32 = 5;
pub const MAX_BATCH_COUNT: usize = 4;

// ---- Ring & sync limits ----

pub const RING_ENTRIES: usize = 16;
pub const RING_BYTES: usize = 640;
pub const RING_WORDS: usize = RING_BYTES / 4;
pub const RING_MAX_REPEAT: u32 = 1024;
pub const SOB_MAX: u32 = crate::network::sm2::SOB_MAX_VAL + 1;
pub const SOB_VAL_MAX: u32 = crate::network::sm2::SOB_MAX_VAL;
pub const SOB_ADD_FLAG: u32 = crate::network::sm2::SOB_INC_BIT;
pub const GATE_CANCEL_TICKET: u32 = 32767;
pub const CG_COUNT: u32 = 16;

pub const MIN_CHUNK_BYTES: u32 = 4096;
pub const DEFAULT_CHUNK_BYTES: u32 = 0x0004_0000; // 256 KiB
pub const MAX_CHUNK_BYTES: u32 = 0x0100_0000; // 16 MiB
pub const MAX_WINDOW_ALIGN: u32 = 4096;

// ---- Descriptor flags ----

pub const DESC_DIR_MASK: u32 = 0x0000_0003;
pub const DESC_FLAG_MEMSET: u32 = 0x0000_0004;
pub const DESC_FLAG_NO_FRAG: u32 = 0x0000_0008;
pub const DESC_FLAG_REDUCE_FP32_ADD: u32 = 0x0000_0010;
pub const DESC_CTX_SHIFT: u32 = 8;
pub const DESC_CTX_MASK: u32 = 0x00FF_FF00;
pub const DESC_VALID_MASK: u32 = 0x00FF_FF0F;
pub const DESC_REDUCE_VALID_MASK: u32 = DESC_VALID_MASK | DESC_FLAG_REDUCE_FP32_ADD;

// ---- last_source op_kind tags (ctrl.last_source[7:0]) ----

pub const OP_KIND_COPY: u32 = 1;
pub const OP_KIND_MEMSET: u32 = 2;
pub const OP_KIND_EMPTY_SYNC: u32 = 3;
pub const OP_KIND_REDUCE_FP32_ADD: u32 = 4;

// ---- Window kinds ----

pub const WIN_HBM: u32 = 0;
pub const WIN_SRAM: u32 = 1;
pub const WIN_HOST: u32 = 2;

// ---- Gaudi 2 VA apertures (Tier B gaudi2.h / gaudi2P.h) ----

pub const SRAM_END: u64 = SRAM_BASE_ADDR + SRAM_SIZE; // 0x1001_0000_0000_0000
pub const HBM_USER_BASE: u64 = 0x1001_6000_0000_0000;
pub const HBM_USER_END: u64 = 0x1001_6100_0000_0000;
pub const HOST_VA_BASE: u64 = 0xFFF0_0000_0000_0000;
pub const HOST_VA_END: u64 = 0xFFF1_0000_0000_0000;
pub const HOST_MSIX_HOLE_BASE: u64 = 0xFFF0_77FF_FFFF_0000;
pub const HOST_MSIX_HOLE_END: u64 = 0xFFF0_7800_0000_0000;

// ---- Fault codes ----

pub const FAULT_NONE: u32 = 0;
pub const FAULT_BAD_ARC: u32 = 1;
pub const FAULT_BOOT_CFG: u32 = 2;
pub const FAULT_BAD_GROUP_CFG: u32 = 3;
pub const FAULT_BAD_CTRL: u32 = 4;
pub const FAULT_BAD_RING: u32 = 5;
pub const FAULT_BAD_SOB_INIT: u32 = 6;
pub const FAULT_BAD_GATE: u32 = 7;
pub const FAULT_GATE_TIMEOUT: u32 = 8;
pub const FAULT_SEQ_MUTATED: u32 = 9;
pub const FAULT_QMAN_FULL: u32 = 10;
pub const FAULT_SOB_OVERSHOOT: u32 = 11;
pub const FAULT_BAD_OPCODE: u32 = 12;
pub const FAULT_UNSUPPORTED_REDUCT: u32 = 13;
pub const FAULT_UNRESOLVED_CG: u32 = 14;
pub const FAULT_BAD_QUEUE_PKT: u32 = 15;
pub const FAULT_BAD_DIRECTION: u32 = 16;
pub const FAULT_BAD_ADDR: u32 = 17;
pub const FAULT_BAD_WATCHDOG: u32 = 18;
pub const FAULT_TRAP: u32 = 0xFF;

// ---- Fault stage tags ----

pub const STAGE_BOOT: u32 = 1;
pub const STAGE_CTRL: u32 = 2;
pub const STAGE_RING_PREFLIGHT: u32 = 3;
pub const STAGE_RING_EXEC: u32 = 4;
pub const STAGE_QUEUE_PREFLIGHT: u32 = 5;
pub const STAGE_QUEUE_EXEC: u32 = 6;

// ---- QMAN register/packet constants (Tier B) ----

pub const G2_LBW_HI32: u32 = 0x1000_007F;
pub const DMA_CTX_REG_AXUSER_HB_WR_REDUCTION: u16 = 0xB810;
pub const DMA_CTX_REG_WR_COMP_ADDR_HI: u16 = 0xB8BC;
pub const DMA_CTX_REG_WR_COMP_ADDR_LO: u16 = 0xB8C0;
pub const DMA_CTX_REG_WR_COMP_WDATA: u16 = 0xB8C4;
/// Tier B (`axuser_regs.h:95`, `dma_descriptor_generator.cpp:12-61`):
/// `IND=1 | DTYPE=7(FP32)<<4 | OP=0(ADD)<<8 | ROUND=0(RNE)<<12 | MAX=0<<16`.
pub const REDUCE_FP32_ADD_VAL: u32 = 0x0000_0071;
pub const REDUCE_DISABLE_VAL: u32 = 0x0000_0000;
pub const QMAN_PKT_WREG32_MB: u32 = 0x8100_0000;
pub const QMAN_PKT_WREG32_MB_EB: u32 = 0xA100_0000;
pub const QMAN_PKT_MSG_LONG_MB_EB: u32 = 0xA300_0000;
pub const QMAN_PKT_LIN_DMA_MB: u32 = 0x8900_0000;

/// Physical PDMA engine role.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Role {
    /// `PDMA_0` (`eng_g2cf_pdma_rx`, ARC 41): D2H, D2D, and device memset.
    Rx = ROLE_RX,
    /// `PDMA_1` (`eng_g2cf_pdma_tx`, ARC 42): H2D and device memset.
    Tx = ROLE_TX,
}

impl Role {
    pub const fn from_u32(v: u32) -> Result<Self, ProtoError> {
        match v {
            ROLE_RX => Ok(Self::Rx),
            ROLE_TX => Ok(Self::Tx),
            _ => Err(ProtoError::UnknownVariant(v)),
        }
    }

    pub const fn arc_id(self) -> u32 {
        match self {
            Self::Rx => ARC_RX,
            Self::Tx => ARC_TX,
        }
    }

    pub const fn eng_type(self) -> u32 {
        match self {
            Self::Rx => ENG_TYPE_RX,
            Self::Tx => ENG_TYPE_TX,
        }
    }

    pub const fn caps(self) -> u32 {
        match self {
            Self::Rx => RX_CAPS,
            Self::Tx => TX_CAPS,
        }
    }

    pub const fn max_queues(self) -> u32 {
        match self {
            Self::Rx => RX_MAX_QUEUES,
            Self::Tx => TX_MAX_QUEUES,
        }
    }

    pub const fn dccm_addr(self) -> u64 {
        match self {
            Self::Rx => PDMA0_DCCM_ADDR,
            Self::Tx => PDMA1_DCCM_ADDR,
        }
    }

    pub const fn stock_binary(self) -> &'static str {
        match self {
            Self::Rx => "eng_pdma_rx",
            Self::Tx => "eng_pdma_tx",
        }
    }

    pub const fn g2cf_binary(self) -> &'static str {
        match self {
            Self::Rx => "eng_g2cf_pdma_rx",
            Self::Tx => "eng_g2cf_pdma_tx",
        }
    }

    pub const fn cluster_name(self) -> &'static str {
        match self {
            Self::Rx => "pdma_rx",
            Self::Tx => "pdma_tx",
        }
    }

    /// Stock 1.24.2 `engine_clusters` index in `gaudi2/default.json`.
    pub const fn scal_cluster_index(self) -> usize {
        match self {
            Self::Rx => 4,
            Self::Tx => 5,
        }
    }

    /// Expected SCAL engine group ID for a given DCCM queue index on this role.
    pub const fn expected_group_for_queue(self, queue: u32) -> Option<u32> {
        match (self, queue) {
            (Self::Rx, 0) => Some(GROUP_RX),
            (Self::Rx, 1) => Some(GROUP_SCALEOUT_SEND),
            (Self::Tx, 0) => Some(GROUP_TX_DATA),
            (Self::Tx, 1) => Some(GROUP_SCALEOUT_RECV),
            (Self::Tx, 2) => Some(GROUP_TX_CMD),
            _ => None,
        }
    }

    /// Whether a transfer direction is legal on this physical engine role.
    pub const fn allows_direction(self, dir: Direction) -> bool {
        matches!(
            (self, dir),
            (Self::Rx, Direction::Dev2Host | Direction::Dev2Dev) | (Self::Tx, Direction::Host2Dev)
        )
    }
}

/// Transfer direction matching Tier B `enum sched_arc_pdma_dir_t`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Direction {
    Dev2Host = DIR_DEV2HOST,
    Host2Dev = DIR_HOST2DEV,
    Dev2Dev = DIR_DEV2DEV,
}

impl Direction {
    pub const fn from_u32(v: u32) -> Result<Self, ProtoError> {
        match v {
            DIR_DEV2HOST => Ok(Self::Dev2Host),
            DIR_HOST2DEV => Ok(Self::Host2Dev),
            DIR_DEV2DEV => Ok(Self::Dev2Dev),
            _ => Err(ProtoError::UnknownVariant(v)),
        }
    }
}

/// Exact preflight validation error corresponding 1:1 to firmware fault codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValidationError {
    BadCtrl,
    BadRing,
    BadOpcode(u32),
    UnsupportedReduction,
    UnresolvedCg,
    BadQueuePkt,
    BadDirection,
    BadAddr,
    BadWatchdog,
}

impl ValidationError {
    pub const fn fault_code(self) -> u32 {
        match self {
            Self::BadCtrl => FAULT_BAD_CTRL,
            Self::BadRing => FAULT_BAD_RING,
            Self::BadOpcode(_) => FAULT_BAD_OPCODE,
            Self::UnsupportedReduction => FAULT_UNSUPPORTED_REDUCT,
            Self::UnresolvedCg => FAULT_UNRESOLVED_CG,
            Self::BadQueuePkt => FAULT_BAD_QUEUE_PKT,
            Self::BadDirection => FAULT_BAD_DIRECTION,
            Self::BadAddr => FAULT_BAD_ADDR,
            Self::BadWatchdog => FAULT_BAD_WATCHDOG,
        }
    }
}

/// Check whether `[addr, addr + bytes)` lies strictly in user HBM VA space.
#[inline]
pub const fn hbm_span_valid(addr: u64, bytes: u32) -> bool {
    if bytes == 0 {
        return false;
    }
    match addr.checked_add(bytes as u64) {
        Some(end) => addr >= HBM_USER_BASE && end <= HBM_USER_END,
        None => false,
    }
}

/// Check whether `[addr, addr + bytes)` lies strictly in 48 MiB device SRAM.
#[inline]
pub const fn sram_span_valid(addr: u64, bytes: u32) -> bool {
    if bytes == 0 {
        return false;
    }
    match addr.checked_add(bytes as u64) {
        Some(end) => addr >= SRAM_BASE_ADDR && end <= SRAM_END,
        None => false,
    }
}

/// Check whether `[addr, addr + bytes)` lies in either HBM or SRAM device space.
#[inline]
pub const fn device_span_valid(addr: u64, bytes: u32) -> bool {
    hbm_span_valid(addr, bytes) || sram_span_valid(addr, bytes)
}

/// Check whether `[addr, addr + bytes)` lies strictly in the Gaudi 2 host VA
/// aperture while excluding the virtual MSI-X hole (`0xFFF0_77FF_FFFF_0000..0xFFF0_7800_0000_0000`).
#[inline]
pub const fn host_span_valid(addr: u64, bytes: u32) -> bool {
    if bytes == 0 {
        return false;
    }
    match addr.checked_add(bytes as u64) {
        Some(end) => {
            addr >= HOST_VA_BASE
                && end <= HOST_VA_END
                && (end <= HOST_MSIX_HOLE_BASE || addr >= HOST_MSIX_HOLE_END)
        }
        None => false,
    }
}

/// Check whether two byte ranges overlap (overflow-safe).
#[inline]
pub const fn spans_overlap(a: u64, a_len: u32, b: u64, b_len: u32) -> bool {
    let (Some(a_end), Some(b_end)) = (a.checked_add(a_len as u64), b.checked_add(b_len as u64))
    else {
        return true;
    };
    a < b_end && b < a_end
}

/// Validate a 32-bit LBW address targets a Sync Manager 0..3 SOB register
/// (`0xFC100000 + dcore * 0x200000 + 4 * sob_idx`, `dcore < 4`, `sob_idx < 8192`).
#[inline]
pub const fn sm_sob_lbw_valid(lbw_lo: u32) -> bool {
    if (lbw_lo & 3) != 0 {
        return false;
    }
    let Some(rel) = lbw_lo.checked_sub(0xFC10_0000) else {
        return false;
    };
    let dcore = rel >> 21;
    let off = rel & 0x001F_FFFF;
    dcore < 4 && off < 0x8000
}

/// Convert an absolute SOB ID (`sm * 8192 + idx`) to its 32-bit LBW low address.
#[inline]
pub const fn sob_id_to_lbw_lo(sob_id: u32) -> Option<u32> {
    if sob_id >= SOB_MAX {
        return None;
    }
    let sm = sob_id >> 13;
    let idx = sob_id & 0x1FFF;
    Some(0xFC10_0000 + sm * 0x0020_0000 + (idx << 2))
}

/// Convert an absolute SOB ID (`sm * 8192 + idx`) to its 32-bit ARC LBU address.
#[inline]
pub const fn sob_id_to_lbu(sob_id: u32) -> Option<u32> {
    if sob_id >= SOB_MAX {
        return None;
    }
    let sm = sob_id >> 13;
    let idx = sob_id & 0x1FFF;
    Some(0xF410_0000 + sm * 0x0020_0000 + (idx << 2))
}

/// Validate a fragmentation chunk size (0 = disabled, or power-of-two in `[4 KiB, 16 MiB]`).
#[inline]
pub const fn chunk_bytes_valid(chunk: u32) -> bool {
    chunk == 0 || (chunk >= MIN_CHUNK_BYTES && chunk <= MAX_CHUNK_BYTES && chunk.is_power_of_two())
}

/// Validate a 32-bit ARC core address for `pdma_ring` (Region 5 HBM or Region 9 Host,
/// 4 KiB-aligned, non-wrapping inside the 256 MiB ARC region).
#[inline]
pub const fn ring_core_addr_valid(addr: u32) -> bool {
    let region = addr >> 28;
    let off = addr & 0x0FFF_FFFF;
    (region == 5 || region == 9) && (addr & 0xFFF) == 0 && off <= (0x1000_0000 - RING_BYTES as u32)
}

/// Caller-supplied pinned memory window (16 bytes, matches `struct pdma_window`).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct PdmaWindow {
    pub base: u64,
    pub bytes: u32,
    pub alignment: u32,
}

impl PdmaWindow {
    pub const fn is_empty(self) -> bool {
        self.base == 0 && self.bytes == 0 && self.alignment == 0
    }

    pub const fn valid(self, kind: u32) -> bool {
        if self.bytes == 0
            || self.alignment == 0
            || self.alignment > MAX_WINDOW_ALIGN
            || !self.alignment.is_power_of_two()
            || (self.base & ((self.alignment as u64) - 1)) != 0
        {
            return false;
        }
        match kind {
            WIN_HBM => hbm_span_valid(self.base, self.bytes),
            WIN_SRAM => sram_span_valid(self.base, self.bytes),
            WIN_HOST => host_span_valid(self.base, self.bytes),
            _ => false,
        }
    }

    pub const fn valid_optional(self, kind: u32) -> bool {
        self.is_empty() || self.valid(kind)
    }

    pub const fn contains(self, addr: u64, bytes: u32) -> bool {
        if self.alignment == 0 || bytes == 0 || bytes > self.bytes {
            return false;
        }
        let mask = (self.alignment as u64) - 1;
        if (addr & mask) != 0 || ((bytes as u64) & mask) != 0 {
            return false;
        }
        match addr.checked_sub(self.base) {
            Some(off) => off <= (self.bytes - bytes) as u64,
            None => false,
        }
    }

    pub const fn words(self) -> [u32; 4] {
        [
            self.base as u32,
            (self.base >> 32) as u32,
            self.bytes,
            self.alignment,
        ]
    }

    pub const fn from_words(w: [u32; 4]) -> Self {
        Self {
            base: (w[0] as u64) | ((w[1] as u64) << 32),
            bytes: w[2],
            alignment: w[3],
        }
    }
}

/// One descriptor in `struct pdma_ring` (32 bytes, matches `struct pdma_desc`).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Desc {
    pub src: u64,
    pub dst: u64,
    pub bytes: u32,
    pub flags: u32,
    pub sob: u32,
    pub delta: u32,
}

impl Desc {
    pub const fn is_zero(self) -> bool {
        self.src == 0
            && self.dst == 0
            && self.bytes == 0
            && self.flags == 0
            && self.sob == 0
            && self.delta == 0
    }

    /// `context_id` is opaque ring metadata. Keep it zero for compatibility
    /// with older PDMA images which forwarded it to the hardware control word.
    pub const fn make_flags(dir: Direction, memset: bool, no_frag: bool, context_id: u16) -> u32 {
        (dir as u32)
            | if memset { DESC_FLAG_MEMSET } else { 0 }
            | if no_frag { DESC_FLAG_NO_FRAG } else { 0 }
            | ((context_id as u32) << DESC_CTX_SHIFT)
    }

    pub const fn direction(self) -> Result<Direction, ProtoError> {
        Direction::from_u32(self.flags & DESC_DIR_MASK)
    }

    pub const fn is_memset(self) -> bool {
        (self.flags & DESC_FLAG_MEMSET) != 0
    }

    pub const fn no_frag(self) -> bool {
        (self.flags & DESC_FLAG_NO_FRAG) != 0
    }

    /// Opt-in bounded TX H2D same-width FP32 ADD reduction descriptor flag.
    pub const fn make_reduce_fp32_add_flags(no_frag: bool, context_id: u16) -> u32 {
        (Direction::Host2Dev as u32)
            | DESC_FLAG_REDUCE_FP32_ADD
            | if no_frag { DESC_FLAG_NO_FRAG } else { 0 }
            | ((context_id as u32) << DESC_CTX_SHIFT)
    }

    pub const fn is_reduce_fp32_add(self) -> bool {
        (self.flags & DESC_FLAG_REDUCE_FP32_ADD) != 0
    }

    /// Caller-supplied ring tag, independent of DMA register state.
    pub const fn context_id(self) -> u16 {
        ((self.flags & DESC_CTX_MASK) >> DESC_CTX_SHIFT) as u16
    }

    pub const fn words(self) -> [u32; 8] {
        [
            self.src as u32,
            (self.src >> 32) as u32,
            self.dst as u32,
            (self.dst >> 32) as u32,
            self.bytes,
            self.flags,
            self.sob,
            self.delta,
        ]
    }

    pub const fn from_words(w: [u32; 8]) -> Self {
        Self {
            src: (w[0] as u64) | ((w[1] as u64) << 32),
            dst: (w[2] as u64) | ((w[3] as u64) << 32),
            bytes: w[4],
            flags: w[5],
            sob: w[6],
            delta: w[7],
        }
    }
}

/// Direct descriptor-ring submission page (640 bytes, matches `struct pdma_ring`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Ring {
    pub magic: u32,
    pub seq: u32,
    pub role: u32,
    pub count: u32,
    pub repeat: u32,
    pub initial: u32,
    pub gate: u32,
    pub chunk_bytes: u32,
    pub src_stride: u32,
    pub dst_stride: u32,
    pub watchdog_cg: u32,
    pub end_seq: u32,
    pub hbm: PdmaWindow,
    pub sram: PdmaWindow,
    pub host: PdmaWindow,
    pub reserved: [u32; 8],
    pub entry: [Desc; RING_ENTRIES],
}

impl Default for Ring {
    fn default() -> Self {
        Self {
            magic: RING_MAGIC,
            seq: 0,
            role: ROLE_RX,
            count: 0,
            repeat: 1,
            initial: 0,
            gate: 0,
            chunk_bytes: 0,
            src_stride: 0,
            dst_stride: 0,
            watchdog_cg: 0,
            end_seq: 0,
            hbm: PdmaWindow::default(),
            sram: PdmaWindow::default(),
            host: PdmaWindow::default(),
            reserved: [0; 8],
            entry: [Desc::default(); RING_ENTRIES],
        }
    }
}

impl Ring {
    /// Account for every physical fragment before publishing a generation.
    /// A zero chunk size disables fragmentation in ring mode.
    pub fn chunks_per_repeat(&self) -> Result<u32, ValidationError> {
        let descs = self
            .entry
            .get(..self.count as usize)
            .ok_or(ValidationError::BadRing)?;
        if descs.is_empty() || !chunk_bytes_valid(self.chunk_bytes) {
            return Err(ValidationError::BadRing);
        }
        descs.iter().try_fold(0u32, |sum, d| {
            if d.bytes == 0 {
                return Err(ValidationError::BadRing);
            }
            let n = if self.chunk_bytes == 0 || d.no_frag() {
                1
            } else {
                d.bytes.div_ceil(self.chunk_bytes)
            };
            sum.checked_add(n).ok_or(ValidationError::BadRing)
        })
    }

    /// Helper checking whether a span fits inside either the declared HBM or SRAM window.
    fn device_window_contains(&self, addr: u64, bytes: u32) -> bool {
        (!self.hbm.is_empty() && self.hbm.contains(addr, bytes))
            || (!self.sram.is_empty() && self.sram.contains(addr, bytes))
    }

    fn device_window_alignment(&self, addr: u64) -> Option<u32> {
        if !self.hbm.is_empty() && hbm_span_valid(addr, 1) {
            Some(self.hbm.alignment)
        } else if !self.sram.is_empty() && sram_span_valid(addr, 1) {
            Some(self.sram.alignment)
        } else {
            None
        }
    }

    /// Full preflight validation matching `upstream validate.h` bit-for-bit.
    pub fn validate(&self, expected_role: Role, expected_seq: u32) -> Result<(), ValidationError> {
        if expected_seq == 0
            || self.magic != RING_MAGIC
            || self.seq != expected_seq
            || self.end_seq != expected_seq
            || self.role != expected_role as u32
            || self.count == 0
            || self.count as usize > RING_ENTRIES
            || self.repeat == 0
            || self.repeat > RING_MAX_REPEAT
            || self.initial > SOB_VAL_MAX
            || self.gate > SOB_MAX
            || !chunk_bytes_valid(self.chunk_bytes)
        {
            return Err(ValidationError::BadRing);
        }
        if self.watchdog_cg > CG_COUNT {
            return Err(ValidationError::BadWatchdog);
        }
        for &r in &self.reserved {
            if r != 0 {
                return Err(ValidationError::BadRing);
            }
        }
        if !self.hbm.valid_optional(WIN_HBM)
            || !self.sram.valid_optional(WIN_SRAM)
            || !self.host.valid_optional(WIN_HOST)
        {
            return Err(ValidationError::BadAddr);
        }
        if self.hbm.is_empty() && self.sram.is_empty() {
            return Err(ValidationError::BadAddr);
        }
        if (self.src_stride != 0 || self.dst_stride != 0) && self.count != 1 {
            return Err(ValidationError::BadRing);
        }

        let first_sob = self.entry[0].sob;
        if first_sob >= SOB_MAX {
            return Err(ValidationError::BadRing);
        }
        if self.gate != 0 && self.gate == first_sob + 1 {
            return Err(ValidationError::BadRing);
        }

        let mut total_delta: u32 = 0;
        for i in 0..RING_ENTRIES {
            let d = self.entry[i];
            if i >= self.count as usize {
                if !d.is_zero() {
                    return Err(ValidationError::BadRing);
                }
                continue;
            }
            if d.bytes == 0
                || (d.flags & !DESC_VALID_MASK) != 0
                || d.sob >= SOB_MAX
                || d.sob != first_sob
                || d.delta == 0
                || d.delta > SOB_VAL_MAX
            {
                return Err(ValidationError::BadRing);
            }
            let Ok(dir) = d.direction() else {
                return Err(ValidationError::BadDirection);
            };
            if !expected_role.allows_direction(dir) {
                return Err(ValidationError::BadDirection);
            }

            if d.is_memset() {
                // Memset is device-target only (HBM or SRAM); src holds the 64-bit fill value.
                if dir == Direction::Dev2Host {
                    return Err(ValidationError::BadDirection);
                }
                if !self.device_window_contains(d.dst, d.bytes) {
                    return Err(ValidationError::BadAddr);
                }
            } else {
                match dir {
                    Direction::Dev2Host => {
                        if !self.device_window_contains(d.src, d.bytes)
                            || self.host.is_empty()
                            || !self.host.contains(d.dst, d.bytes)
                        {
                            return Err(ValidationError::BadAddr);
                        }
                    }
                    Direction::Host2Dev => {
                        if self.host.is_empty()
                            || !self.host.contains(d.src, d.bytes)
                            || !self.device_window_contains(d.dst, d.bytes)
                        {
                            return Err(ValidationError::BadAddr);
                        }
                    }
                    Direction::Dev2Dev => {
                        if !self.device_window_contains(d.src, d.bytes)
                            || !self.device_window_contains(d.dst, d.bytes)
                            || spans_overlap(d.src, d.bytes, d.dst, d.bytes)
                        {
                            return Err(ValidationError::BadAddr);
                        }
                    }
                }
            }
            total_delta = total_delta
                .checked_add(d.delta)
                .filter(|&v| v <= SOB_VAL_MAX)
                .ok_or(ValidationError::BadRing)?;
        }

        // Validate strided repeat full spans and non-overlap.
        if self.src_stride != 0 || self.dst_stride != 0 {
            let d = self.entry[0];
            let dir = d.direction().map_err(|_| ValidationError::BadDirection)?;
            let advances = self.repeat - 1;
            if d.is_memset() && self.src_stride != 0 {
                return Err(ValidationError::BadRing);
            }
            let src_span = if self.src_stride != 0 {
                if self.src_stride < d.bytes {
                    return Err(ValidationError::BadRing);
                }
                let src_align = match dir {
                    Direction::Host2Dev => self.host.alignment,
                    Direction::Dev2Host | Direction::Dev2Dev => self
                        .device_window_alignment(d.src)
                        .ok_or(ValidationError::BadAddr)?,
                };
                if (self.src_stride & (src_align - 1)) != 0 {
                    return Err(ValidationError::BadRing);
                }
                let extra = self
                    .src_stride
                    .checked_mul(advances)
                    .ok_or(ValidationError::BadAddr)?;
                let len = d.bytes.checked_add(extra).ok_or(ValidationError::BadAddr)?;
                let ok = match dir {
                    Direction::Host2Dev => self.host.contains(d.src, len),
                    Direction::Dev2Host | Direction::Dev2Dev => {
                        self.device_window_contains(d.src, len)
                    }
                };
                if !ok {
                    return Err(ValidationError::BadAddr);
                }
                len
            } else {
                d.bytes
            };

            let dst_span = if self.dst_stride != 0 {
                if self.dst_stride < d.bytes {
                    return Err(ValidationError::BadRing);
                }
                let dst_align = match dir {
                    Direction::Dev2Host => self.host.alignment,
                    Direction::Host2Dev | Direction::Dev2Dev => self
                        .device_window_alignment(d.dst)
                        .ok_or(ValidationError::BadAddr)?,
                };
                if (self.dst_stride & (dst_align - 1)) != 0 {
                    return Err(ValidationError::BadRing);
                }
                let extra = self
                    .dst_stride
                    .checked_mul(advances)
                    .ok_or(ValidationError::BadAddr)?;
                let len = d.bytes.checked_add(extra).ok_or(ValidationError::BadAddr)?;
                let ok = match dir {
                    Direction::Dev2Host => self.host.contains(d.dst, len),
                    Direction::Host2Dev | Direction::Dev2Dev => {
                        self.device_window_contains(d.dst, len)
                    }
                };
                if !ok {
                    return Err(ValidationError::BadAddr);
                }
                len
            } else {
                d.bytes
            };

            if dir == Direction::Dev2Dev
                && !d.is_memset()
                && spans_overlap(d.src, src_span, d.dst, dst_span)
            {
                return Err(ValidationError::BadAddr);
            }
        }

        self.chunks_per_repeat()?
            .checked_mul(self.repeat)
            .ok_or(ValidationError::BadRing)?;
        let total_inc = total_delta
            .checked_mul(self.repeat)
            .ok_or(ValidationError::BadRing)?;
        if self
            .initial
            .checked_add(total_inc)
            .is_none_or(|end| end > SOB_VAL_MAX)
        {
            return Err(ValidationError::BadRing);
        }

        Ok(())
    }

    /// Extract the exclusive clear-receipt SOB ID from `reserved[0]` (`1 + clear_sob`)
    /// for a validated receipt-ordered reduction ring.
    pub const fn reduce_clear_sob(&self) -> Option<u32> {
        let enc = self.reserved[0];
        if enc == 0 || enc > SOB_MAX {
            None
        } else {
            Some(enc - 1)
        }
    }

    /// Opt-in preflight validation for the receipt-ordered one-descriptor,
    /// single-fragment TX H2D HBM-only FP32 ADD image (`caps == 0x11FE`),
    /// matching `pdma_validate_ring_reduce_receipt` in `validate.h` bit-for-bit.
    pub fn validate_tx_reduce_receipt(
        &self,
        expected_role: Role,
        expected_seq: u32,
    ) -> Result<(), ValidationError> {
        if expected_seq == 0
            || self.magic != RING_MAGIC
            || self.seq != expected_seq
            || self.end_seq != expected_seq
            || self.role != expected_role as u32
            || self.count == 0
            || self.count as usize > RING_ENTRIES
            || self.repeat == 0
            || self.repeat > RING_MAX_REPEAT
            || self.initial > SOB_VAL_MAX
            || self.gate > SOB_MAX
            || !chunk_bytes_valid(self.chunk_bytes)
        {
            return Err(ValidationError::BadRing);
        }
        if self.watchdog_cg > CG_COUNT {
            return Err(ValidationError::BadWatchdog);
        }
        for &r in &self.reserved[1..] {
            if r != 0 {
                return Err(ValidationError::BadRing);
            }
        }
        let has_reduce = self.entry[..self.count as usize]
            .iter()
            .any(|d| d.is_reduce_fp32_add());
        if !has_reduce {
            if self.reserved[0] != 0 {
                return Err(ValidationError::BadRing);
            }
            return self.validate(expected_role, expected_seq);
        }

        if expected_role != Role::Tx
            || self.count != 1
            || self.repeat != 1
            || self.gate != 0
            || self.chunk_bytes != 0
            || self.src_stride != 0
            || self.dst_stride != 0
            || self.watchdog_cg != 0
        {
            return Err(ValidationError::UnsupportedReduction);
        }
        if !self.hbm.valid(WIN_HBM) || !self.sram.is_empty() || !self.host.valid(WIN_HOST) {
            return Err(ValidationError::BadAddr);
        }
        for &t in &self.entry[1..] {
            if !t.is_zero() {
                return Err(ValidationError::BadRing);
            }
        }

        let Some(clear_sob) = self.reduce_clear_sob() else {
            return Err(ValidationError::BadRing);
        };

        let d = self.entry[0];
        if d.bytes == 0
            || (d.flags & !DESC_REDUCE_VALID_MASK) != 0
            || d.sob >= SOB_MAX
            || clear_sob == d.sob
            || self.initial != 0
            || d.delta != 1
            || self.chunks_per_repeat().is_err()
        {
            return Err(ValidationError::BadRing);
        }
        let Ok(dir) = d.direction() else {
            return Err(ValidationError::BadDirection);
        };
        if dir != Direction::Host2Dev {
            return Err(ValidationError::BadDirection);
        }
        if d.is_memset() {
            return Err(ValidationError::UnsupportedReduction);
        }
        if (((d.src as u32) | (d.dst as u32) | d.bytes) & 3) != 0
            || !self.host.contains(d.src, d.bytes)
            || !self.hbm.contains(d.dst, d.bytes)
        {
            return Err(ValidationError::BadAddr);
        }

        Ok(())
    }

    pub fn to_words(&self) -> [u32; RING_WORDS] {
        let mut w = [0u32; RING_WORDS];
        w[0] = self.magic;
        w[1] = self.seq;
        w[2] = self.role;
        w[3] = self.count;
        w[4] = self.repeat;
        w[5] = self.initial;
        w[6] = self.gate;
        w[7] = self.chunk_bytes;
        w[8] = self.src_stride;
        w[9] = self.dst_stride;
        w[10] = self.watchdog_cg;
        w[11] = self.end_seq;
        w[12..16].copy_from_slice(&self.hbm.words());
        w[16..20].copy_from_slice(&self.sram.words());
        w[20..24].copy_from_slice(&self.host.words());
        w[24..32].copy_from_slice(&self.reserved);
        for (i, d) in self.entry.iter().enumerate() {
            w[32 + i * 8..32 + (i + 1) * 8].copy_from_slice(&d.words());
        }
        w
    }

    pub fn from_words(w: &[u32; RING_WORDS]) -> Self {
        let mut entry = [Desc::default(); RING_ENTRIES];
        for (i, dst) in entry.iter_mut().enumerate() {
            let mut dw = [0u32; 8];
            dw.copy_from_slice(&w[32 + i * 8..32 + (i + 1) * 8]);
            *dst = Desc::from_words(dw);
        }
        let mut reserved = [0u32; 8];
        reserved.copy_from_slice(&w[24..32]);
        Self {
            magic: w[0],
            seq: w[1],
            role: w[2],
            count: w[3],
            repeat: w[4],
            initial: w[5],
            gate: w[6],
            chunk_bytes: w[7],
            src_stride: w[8],
            dst_stride: w[9],
            watchdog_cg: w[10],
            end_seq: w[11],
            hbm: PdmaWindow::from_words([w[12], w[13], w[14], w[15]]),
            sram: PdmaWindow::from_words([w[16], w[17], w[18], w[19]]),
            host: PdmaWindow::from_words([w[20], w[21], w[22], w[23]]),
            reserved,
            entry,
        }
    }
}

/// Evidenced clean-room DCCM queue batch header (16 bytes, mirrors Tier B
/// `sched_arc_cmd_pdma_batch_transfer_t` + `eng_pdma_arc_cmd_t`).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct QueueBatchHdr {
    pub word0: u32,
    pub word1: u32,
    pub pay_data: u32,
    pub pay_addr: u32,
}

/// One transfer inside a DCCM queue batch (20 bytes, mirrors Tier B
/// `sched_arc_pdma_commands_params_t`).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct QueueTransfer {
    pub transfer_size: u32,
    pub src_lo: u32,
    pub src_hi: u32,
    pub dst_lo: u32,
    pub dst_hi: u32,
}

impl QueueTransfer {
    pub const fn new(src: u64, dst: u64, transfer_size: u32) -> Self {
        Self {
            transfer_size,
            src_lo: src as u32,
            src_hi: (src >> 32) as u32,
            dst_lo: dst as u32,
            dst_hi: (dst >> 32) as u32,
        }
    }

    pub const fn src(self) -> u64 {
        (self.src_lo as u64) | ((self.src_hi as u64) << 32)
    }

    pub const fn dst(self) -> u64 {
        (self.dst_lo as u64) | ((self.dst_hi as u64) << 32)
    }

    pub const fn words(self) -> [u32; 5] {
        [
            self.transfer_size,
            self.src_lo,
            self.src_hi,
            self.dst_lo,
            self.dst_hi,
        ]
    }
}

/// Decoded clean-room DCCM queue batch packet (`1..=4` transfers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueueBatch {
    pub hdr: QueueBatchHdr,
    pub transfers: [QueueTransfer; MAX_BATCH_COUNT],
}

impl QueueBatch {
    #[allow(clippy::too_many_arguments)]
    pub const fn build(
        opcode: u32,
        group: u32,
        dir: Direction,
        stream_tag: u8,
        api_id: u8,
        memset: bool,
        pay_addr: u32,
        pay_data: u32,
        watchdog_cg: Option<u8>,
        transfers: &[QueueTransfer],
    ) -> Result<Self, ValidationError> {
        if transfers.is_empty()
            || transfers.len() > MAX_BATCH_COUNT
            || opcode > 0xf
            || group > 0xf
            || (pay_addr == 0 && pay_data != 0)
            || stream_tag > 63
            || api_id > 31
        {
            return Err(ValidationError::BadQueuePkt);
        }
        let (wd_sig, wd_cg) = match watchdog_cg {
            Some(cg) if (cg as u32) < CG_COUNT => (1u32, cg as u32),
            Some(_) => return Err(ValidationError::BadWatchdog),
            None => (0u32, 0u32),
        };
        let has_payload = if pay_addr != 0 { 1u32 } else { 0u32 };
        let stream_ctxt_id = (dir as u32) | (((stream_tag as u32) & 0x3F) << 2);
        let word0 = (opcode & 0x1F) | ((group & 0xF) << 5) | (wd_sig << 9) | (wd_cg << 11);
        let word1 = (opcode & 0xF)
            | ((stream_ctxt_id & 0xFF) << 4)
            | (((api_id as u32) & 0x1F) << 12)
            | (has_payload << 17)
            | (((transfers.len() as u32) & 0x7) << 18)
            | ((if memset { 1u32 } else { 0u32 }) << 21);
        let mut arr = [QueueTransfer {
            transfer_size: 0,
            src_lo: 0,
            src_hi: 0,
            dst_lo: 0,
            dst_hi: 0,
        }; MAX_BATCH_COUNT];
        let mut i = 0;
        while i < transfers.len() {
            arr[i] = transfers[i];
            i += 1;
        }
        Ok(Self {
            hdr: QueueBatchHdr {
                word0,
                word1,
                pay_data: if has_payload != 0 { pay_data } else { 0 },
                pay_addr,
            },
            transfers: arr,
        })
    }

    pub const fn opcode(&self) -> u32 {
        self.hdr.word0 & 0x1F
    }

    pub const fn group(&self) -> u32 {
        (self.hdr.word0 >> 5) & 0xF
    }

    pub const fn batch_count(&self) -> usize {
        ((self.hdr.word1 >> 18) & 0x7) as usize
    }

    pub const fn word_len(&self) -> usize {
        4 + 5 * self.batch_count()
    }

    /// Preflight-validate a DCCM queue batch command matching `upstream validate.h`.
    pub fn validate(&self, role: Role, queue_idx: u32) -> Result<(), ValidationError> {
        let w0 = self.hdr.word0;
        let w1 = self.hdr.word1;

        let opcode = w0 & 0x1F;
        let group = (w0 >> 5) & 0xF;
        let wd_sig = (w0 >> 9) & 1;
        let sig_to_cg = (w0 >> 10) & 1;
        let wd_cg = (w0 >> 11) & 0xF;
        let w0_rsvd = w0 >> 15;

        let workload_type = w1 & 0xF;
        let dir_raw = (w1 >> 4) & 0x3;
        let has_payload = (w1 >> 17) & 1;
        let batch_count = (w1 >> 18) & 0x7;
        let memset = (w1 >> 21) & 1;
        let reduction_ind = (w1 >> 22) & 1;
        let reduction_op = (w1 >> 23) & 0x3;
        let reduction_dtype = (w1 >> 25) & 0xF;
        let w1_rsvd = w1 >> 29;

        if opcode == CMD_BATCH_WITH_FRAG_CAST || opcode == CMD_BATCH_NO_FRAG_CAST {
            return Err(ValidationError::UnsupportedReduction);
        }
        if opcode != CMD_BATCH_WITH_FRAG && opcode != CMD_BATCH_NO_FRAG {
            return Err(ValidationError::BadOpcode(opcode));
        }
        if reduction_ind != 0 || reduction_op != 0 || reduction_dtype != 0 {
            return Err(ValidationError::UnsupportedReduction);
        }
        if sig_to_cg != 0 {
            return Err(ValidationError::UnresolvedCg);
        }
        if w0_rsvd != 0 || w1_rsvd != 0 || (wd_sig == 0 && wd_cg != 0) {
            return Err(ValidationError::BadQueuePkt);
        }
        if role.expected_group_for_queue(queue_idx) != Some(group) {
            return Err(ValidationError::BadQueuePkt);
        }
        if workload_type != opcode || batch_count == 0 || batch_count as usize > MAX_BATCH_COUNT {
            return Err(ValidationError::BadQueuePkt);
        }
        if has_payload != 0 {
            if !sm_sob_lbw_valid(self.hdr.pay_addr)
                || !(SOB_ADD_FLAG + 1..=SOB_ADD_FLAG + SOB_VAL_MAX).contains(&self.hdr.pay_data)
            {
                return Err(ValidationError::BadAddr);
            }
        } else if self.hdr.pay_addr != 0 || self.hdr.pay_data != 0 {
            return Err(ValidationError::BadQueuePkt);
        }

        let Ok(dir) = Direction::from_u32(dir_raw) else {
            return Err(ValidationError::BadDirection);
        };
        if !role.allows_direction(dir) {
            return Err(ValidationError::BadDirection);
        }

        // Synapse empty PDMA sync fence: single zero-size memset with resolved SOB payload.
        let t0 = self.transfers[0];
        if batch_count == 1
            && t0.transfer_size == 0
            && memset != 0
            && has_payload != 0
            && t0.src() == 0
            && t0.dst() == 0
        {
            return Ok(());
        }

        for &t in self.transfers.iter().take(batch_count as usize) {
            let src = t.src();
            let dst = t.dst();
            let len = t.transfer_size;
            if len == 0 || t.words().contains(&DCCM_QUEUE_POISON) {
                return Err(ValidationError::BadQueuePkt);
            }
            if memset != 0 {
                if dir == Direction::Dev2Host {
                    return Err(ValidationError::BadDirection);
                }
                if !device_span_valid(dst, len) {
                    return Err(ValidationError::BadAddr);
                }
            } else {
                match dir {
                    Direction::Dev2Host => {
                        if !device_span_valid(src, len) || !host_span_valid(dst, len) {
                            return Err(ValidationError::BadAddr);
                        }
                    }
                    Direction::Host2Dev => {
                        if !host_span_valid(src, len) || !device_span_valid(dst, len) {
                            return Err(ValidationError::BadAddr);
                        }
                    }
                    Direction::Dev2Dev => {
                        if !device_span_valid(src, len)
                            || !device_span_valid(dst, len)
                            || spans_overlap(src, len, dst, len)
                        {
                            return Err(ValidationError::BadAddr);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    pub fn encode_words(&self, out: &mut [u32]) -> Result<usize, ProtoError> {
        let count = self.batch_count();
        if count == 0 || count > MAX_BATCH_COUNT {
            return Err(ProtoError::InvalidSize {
                expected: 9,
                actual: 4 + 5 * count,
            });
        }
        let needed = 4 + 5 * count;
        if out.len() < needed {
            return Err(ProtoError::BufferTooSmall {
                expected: needed * 4,
                actual: out.len() * 4,
            });
        }
        out[0] = self.hdr.word0;
        out[1] = self.hdr.word1;
        out[2] = self.hdr.pay_data;
        out[3] = self.hdr.pay_addr;
        for i in 0..count {
            out[4 + 5 * i..4 + 5 * (i + 1)].copy_from_slice(&self.transfers[i].words());
        }
        Ok(needed)
    }
}

/// 128-byte DCCM control and diagnostic telemetry block at `0x80003000`.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Ctrl {
    pub magic: u32,
    pub abi: u32,
    pub caps: u32,
    pub state: u32,
    pub fault: u32,
    pub arc: u32,
    pub role: u32,
    pub heartbeat: u32,
    pub seq: u32,
    pub ack: u32,
    pub mode: u32,
    pub ring_addr: u32,
    pub ring_bytes: u32,
    pub default_chunk: u32,
    pub issued_chunks: u32,
    pub completed_ops: u32,
    pub ecr: u32,
    pub eret: u32,
    pub efa: u32,
    pub erstatus: u32,
    pub queue_count: u32,
    pub queue_cmds: u32,
    pub credit_returns: u32,
    pub last_sob: u32,
    pub last_bytes: u32,
    pub last_source: u32,
    pub fault_detail: u32,
    pub fault_aux: u32,
    pub reserved: [u32; 4],
}

impl Ctrl {
    pub const fn to_words(self) -> [u32; 32] {
        [
            self.magic,
            self.abi,
            self.caps,
            self.state,
            self.fault,
            self.arc,
            self.role,
            self.heartbeat,
            self.seq,
            self.ack,
            self.mode,
            self.ring_addr,
            self.ring_bytes,
            self.default_chunk,
            self.issued_chunks,
            self.completed_ops,
            self.ecr,
            self.eret,
            self.efa,
            self.erstatus,
            self.queue_count,
            self.queue_cmds,
            self.credit_returns,
            self.last_sob,
            self.last_bytes,
            self.last_source,
            self.fault_detail,
            self.fault_aux,
            self.reserved[0],
            self.reserved[1],
            self.reserved[2],
            self.reserved[3],
        ]
    }

    pub const fn from_words(w: [u32; 32]) -> Self {
        Self {
            magic: w[0],
            abi: w[1],
            caps: w[2],
            state: w[3],
            fault: w[4],
            arc: w[5],
            role: w[6],
            heartbeat: w[7],
            seq: w[8],
            ack: w[9],
            mode: w[10],
            ring_addr: w[11],
            ring_bytes: w[12],
            default_chunk: w[13],
            issued_chunks: w[14],
            completed_ops: w[15],
            ecr: w[16],
            eret: w[17],
            efa: w[18],
            erstatus: w[19],
            queue_count: w[20],
            queue_cmds: w[21],
            credit_returns: w[22],
            last_sob: w[23],
            last_bytes: w[24],
            last_source: w[25],
            fault_detail: w[26],
            fault_aux: w[27],
            reserved: [w[28], w[29], w[30], w[31]],
        }
    }

    pub fn from_le_bytes(buf: &[u8]) -> Result<Self, ProtoError> {
        if buf.len() < size_of::<Self>() {
            return Err(ProtoError::BufferTooSmall {
                expected: size_of::<Self>(),
                actual: buf.len(),
            });
        }
        let mut w = [0u32; 32];
        for (i, slot) in w.iter_mut().enumerate() {
            *slot = crate::read_u32_le(buf, i * 4);
        }
        Ok(Self::from_words(w))
    }

    pub fn to_le_bytes(self) -> [u8; 128] {
        let mut out = [0u8; 128];
        for (i, word) in self.to_words().into_iter().enumerate() {
            crate::write_u32_le(&mut out, i * 4, word);
        }
        out
    }

    /// True if the firmware booted cleanly for `role` with zero faults/traps.
    pub const fn is_ready_for(self, role: Role) -> bool {
        self.is_ready_with_caps(role, role.caps())
    }

    /// Strong identity check for the separately selected GPQ1 image only.
    pub const fn is_ready_for_stock(self, role: Role) -> bool {
        self.is_ready_with_caps(role, role.stock_caps())
    }

    /// Strong identity check for the opt-in receipt-ordered TX FP32 ADD image (`caps = 0x11FE`).
    pub const fn is_ready_for_tx_reduce_receipt(self) -> bool {
        self.is_ready_with_caps(Role::Tx, TX_REDUCE_RECEIPT_CAPS)
    }

    const fn is_ready_with_caps(self, role: Role, caps: u32) -> bool {
        self.magic == MAGIC
            && self.abi == ABI
            && self.caps == caps
            && self.state == STATE_READY
            && self.fault == FAULT_NONE
            && self.arc == role.arc_id()
            && self.role == role as u32
            && self.queue_count == role.max_queues()
            && self.fault_detail | self.fault_aux == 0
            && self.reserved[0] | self.reserved[1] | self.reserved[2] | self.reserved[3] == 0
            && chunk_bytes_valid(self.default_chunk)
            && (self.ecr | self.eret | self.efa | self.erstatus) == 0
    }

    pub const fn has_trap(self) -> bool {
        self.fault == FAULT_TRAP || (self.ecr | self.eret | self.efa | self.erstatus) != 0
    }
}

// Tier B. The Gaudi 2 hardware packet definition assigns bit 8 to
// context_id_inc, bit 9 to add_offset_0 and reserves bits 10..23.
// A kernel header defines a conflicting 16-bit context mask. Keep all
// these bits clear for both packet lengths, including on memset.
const fn lin_dma_control(memset: bool) -> u32 {
    QMAN_PKT_LIN_DMA_MB | ((memset as u32) << 4)
}

/// Construct three `WREG_32` writes and a final `LIN_DMA` with `WRCOMP`.
/// The historical tag argument is retained for source compatibility and
/// never changes the command. Keep the tag in the descriptor.
pub const fn encode_lin_dma_wrcomp(
    src: u64,
    dst: u64,
    bytes: u32,
    memset: bool,
    _context_id: u16,
    wr_comp_lbw_lo: u32,
    wr_comp_wdata: u32,
) -> [u32; 12] {
    let ctl = lin_dma_control(memset) | 1;
    [
        G2_LBW_HI32,
        QMAN_PKT_WREG32_MB | ((DMA_CTX_REG_WR_COMP_ADDR_HI as u32) << 8),
        wr_comp_lbw_lo,
        QMAN_PKT_WREG32_MB | ((DMA_CTX_REG_WR_COMP_ADDR_LO as u32) << 8),
        wr_comp_wdata,
        QMAN_PKT_WREG32_MB | ((DMA_CTX_REG_WR_COMP_WDATA as u32) << 8),
        bytes,
        ctl,
        src as u32,
        (src >> 32) as u32,
        dst as u32,
        (dst >> 32) as u32,
    ]
}

/// Construct the 6-word (24-byte) QMAN `LIN_DMA` packet without `WRCOMP` (intermediate chunk).
/// As for [`encode_lin_dma_wrcomp`], the tag has no hardware effect.
pub const fn encode_lin_dma_chunk(
    src: u64,
    dst: u64,
    bytes: u32,
    memset: bool,
    _context_id: u16,
) -> [u32; 6] {
    let ctl = lin_dma_control(memset);
    [
        bytes,
        ctl,
        src as u32,
        (src >> 32) as u32,
        dst as u32,
        (dst >> 32) as u32,
    ]
}

/// Construct the 4-word (16-byte) QMAN `MSG_LONG` packet (`MB=1 | EB=1`) for empty PDMA sync fences.
pub const fn encode_msg_long_barrier(lbw_lo: u32, value: u32) -> [u32; 4] {
    [value, QMAN_PKT_MSG_LONG_MB_EB, lbw_lo, G2_LBW_HI32]
}

/// Construct the 2-word (8-byte) `WREG_32(AXUSER_HB_WR_REDUCTION = 0, MB=1 | EB=1)` clear packet.
pub const fn encode_reduce_clear() -> [u32; 2] {
    [
        REDUCE_DISABLE_VAL,
        QMAN_PKT_WREG32_MB_EB | ((DMA_CTX_REG_AXUSER_HB_WR_REDUCTION as u32) << 8),
    ]
}

/// Construct the 14-word (56-byte) Stage-1 QMAN packet for single-fragment TX H2D FP32 ADD:
/// `WREG_32(0xB810, 0x71, MB|EB) + 3 x WREG_32(WR_COMP_{HI,LO,WDATA}) + LIN_DMA(WRCOMP=1, MB)`.
pub const fn encode_reduce_fp32_add_wrcomp(
    src: u64,
    dst: u64,
    bytes: u32,
    comp_lbw_lo: u32,
    comp_wdata: u32,
) -> [u32; 14] {
    let arm_ctl = QMAN_PKT_WREG32_MB_EB | ((DMA_CTX_REG_AXUSER_HB_WR_REDUCTION as u32) << 8);
    let d = encode_lin_dma_wrcomp(src, dst, bytes, false, 0, comp_lbw_lo, comp_wdata);
    [
        REDUCE_FP32_ADD_VAL,
        arm_ctl,
        d[0],
        d[1],
        d[2],
        d[3],
        d[4],
        d[5],
        d[6],
        d[7],
        d[8],
        d[9],
        d[10],
        d[11],
    ]
}

/// Construct the 6-word (24-byte) Stage-2 QMAN packet emitted strictly AFTER ARC observes
/// `DMA_CORE` `WRCOMP=1` completion:
/// `WREG_32(0xB810, 0, MB|EB) + MSG_LONG(clear_lbw_lo, clear_wdata, MB|EB)`.
pub const fn encode_reduce_clear_receipt(clear_lbw_lo: u32, clear_wdata: u32) -> [u32; 6] {
    let c = encode_reduce_clear();
    let m = encode_msg_long_barrier(clear_lbw_lo, clear_wdata);
    [c[0], c[1], m[0], m[1], m[2], m[3]]
}

// Compile-time ABI layout checks matching upstream pdma_abi.h and crt0.S.
const _: () = {
    assert!(size_of::<PdmaWindow>() == 16);
    assert!(size_of::<Desc>() == 32);
    assert!(offset_of!(Desc, bytes) == 16);
    assert!(offset_of!(Desc, sob) == 24);
    assert!(size_of::<Ring>() == RING_BYTES);
    assert!(offset_of!(Ring, hbm) == 48);
    assert!(offset_of!(Ring, sram) == 64);
    assert!(offset_of!(Ring, host) == 80);
    assert!(offset_of!(Ring, reserved) == 96);
    assert!(offset_of!(Ring, entry) == 128);
    assert!(size_of::<QueueBatchHdr>() == 16);
    assert!(size_of::<QueueTransfer>() == 20);
    assert!(size_of::<Ctrl>() == 128);
    // crt0.S trap offsets + control.rs host publication offsets.
    assert!(offset_of!(Ctrl, state) == 12);
    assert!(offset_of!(Ctrl, fault) == 16);
    assert!(offset_of!(Ctrl, seq) == 32);
    assert!(offset_of!(Ctrl, ack) == 36);
    assert!(offset_of!(Ctrl, mode) == 40);
    assert!(offset_of!(Ctrl, ring_addr) == 44);
    assert!(offset_of!(Ctrl, ring_bytes) == 48);
    assert!(offset_of!(Ctrl, default_chunk) == 52);
    assert!(offset_of!(Ctrl, ecr) == 64);
    assert!(offset_of!(Ctrl, eret) == 68);
    assert!(offset_of!(Ctrl, efa) == 72);
    assert!(offset_of!(Ctrl, erstatus) == 76);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_tags_never_change_dma_control_or_addresses() {
        let src = 0x1234_5678_ffff_f000;
        let dst = 0x1001_6001_2000_0080;
        for tag in 0..=u16::MAX {
            for (fill, ctl) in [(false, 0x8900_0000), (true, 0x8900_0010)] {
                let desc = Desc {
                    src,
                    dst,
                    bytes: 4096,
                    flags: Desc::make_flags(Direction::Dev2Dev, fill, false, tag),
                    sob: 519,
                    delta: 3,
                };
                let wire = desc.words();
                assert_eq!(wire[5] >> 8 & 0xffff, u32::from(tag));
                assert_eq!(Desc::from_words(wire).context_id(), tag);
                assert_eq!(
                    encode_lin_dma_chunk(src, dst, 4096, fill, tag),
                    [
                        4096,
                        ctl,
                        0xffff_f000,
                        0x1234_5678,
                        0x2000_0080,
                        0x1001_6001
                    ],
                );
                let add3 = crate::network::sm2::sob_add(3).unwrap();
                assert_eq!(
                    encode_lin_dma_wrcomp(src, dst, 4096, fill, tag, 0xfc50_081c, add3),
                    [
                        0x1000_007f,
                        0x81b8_bc00,
                        0xfc50_081c,
                        0x81b8_c000,
                        add3,
                        0x81b8_c400,
                        4096,
                        ctl | 1,
                        0xffff_f000,
                        0x1234_5678,
                        0x2000_0080,
                        0x1001_6001
                    ],
                );
            }
        }
    }

    #[test]
    fn host_msix_hole_and_apertures() {
        assert!(host_span_valid(HOST_VA_BASE, 4096));
        assert!(host_span_valid(HOST_MSIX_HOLE_BASE - 4096, 4096));
        assert!(!host_span_valid(HOST_MSIX_HOLE_BASE - 4096, 4097));
        assert!(!host_span_valid(HOST_MSIX_HOLE_BASE, 64));
        assert!(!host_span_valid(HOST_MSIX_HOLE_END - 4, 4));
        assert!(host_span_valid(HOST_MSIX_HOLE_END, 4096));
        assert!(!host_span_valid(HOST_VA_END - 16, 32));
        assert!(!host_span_valid(u64::MAX - 8, 16));

        assert!(hbm_span_valid(0x1001_6000_FFFF_FF80, 256)); // crosses 4 GiB boundary
        assert!(sram_span_valid(SRAM_BASE_ADDR, 4096));
        assert!(!sram_span_valid(SRAM_END - 64, 128));
    }

    #[test]
    fn sm_sob_lbw_bounds_only_accept_four_sync_managers() {
        assert!(sm_sob_lbw_valid(0xFC10_0000)); // SM0 SOB 0
        assert!(sm_sob_lbw_valid(0xFC50_0800)); // SM2 SOB 512
        assert!(sm_sob_lbw_valid(0xFC70_7FFC)); // SM3 SOB 8191
        assert!(!sm_sob_lbw_valid(0xFC10_0002)); // unaligned
        assert!(!sm_sob_lbw_valid(0xFC10_8000)); // SM0 monitor space, not SOB
        assert!(!sm_sob_lbw_valid(0xFC90_0000)); // SM4 does not exist
        assert!(!sm_sob_lbw_valid(0xFC0C_A000)); // MME QM, not SM
    }

    #[test]
    fn ring_preflight_accepts_rx_tx_and_rejects_violations() {
        let mut rx = Ring {
            magic: RING_MAGIC,
            seq: 1,
            end_seq: 1,
            role: ROLE_RX,
            count: 2,
            repeat: 1,
            initial: 0,
            chunk_bytes: 4096,
            hbm: PdmaWindow {
                base: 0x1001_6000_FFFF_F000,
                bytes: 0x10000,
                alignment: 128,
            },
            host: PdmaWindow {
                base: 0xFFF0_8000_0000_0000,
                bytes: 0x10000,
                alignment: 128,
            },
            ..Ring::default()
        };
        let sob = 2 * 8192 + 512;
        rx.entry[0] = Desc {
            src: 0x1001_6000_FFFF_F000,
            dst: 0xFFF0_8000_0000_0000,
            bytes: 8192,
            flags: Desc::make_flags(Direction::Dev2Host, false, false, 7),
            sob,
            delta: 1,
        };
        rx.entry[1] = Desc {
            src: 0x1001_6000_FFFF_F000,
            dst: 0x1001_6001_0000_2000,
            bytes: 4096,
            flags: Desc::make_flags(Direction::Dev2Dev, false, true, 9),
            sob,
            delta: 1,
        };
        assert_eq!(rx.validate(Role::Rx, 1), Ok(()));
        // Wrong role rejected.
        assert_eq!(rx.validate(Role::Tx, 1), Err(ValidationError::BadRing));

        // TX ring with H2D + device memset.
        let mut tx = Ring {
            magic: RING_MAGIC,
            seq: 2,
            end_seq: 2,
            role: ROLE_TX,
            count: 2,
            repeat: 1,
            hbm: rx.hbm,
            host: rx.host,
            ..Ring::default()
        };
        tx.entry[0] = Desc {
            src: rx.host.base,
            dst: rx.hbm.base,
            bytes: 4096,
            flags: Desc::make_flags(Direction::Host2Dev, false, false, 1),
            sob,
            delta: 1,
        };
        tx.entry[1] = Desc {
            src: 0xDEAD_BEEF_CAFE_BABE,
            dst: rx.hbm.base + 4096,
            bytes: 4096,
            flags: Desc::make_flags(Direction::Host2Dev, true, false, 2),
            sob,
            delta: 1,
        };
        assert_eq!(tx.validate(Role::Tx, 2), Ok(()));

        // TX rejects D2H direction.
        let mut bad_dir = tx;
        bad_dir.entry[0].flags = Desc::make_flags(Direction::Dev2Host, false, false, 0);
        assert_eq!(
            bad_dir.validate(Role::Tx, 2),
            Err(ValidationError::BadDirection)
        );

        // RX rejects overlapping D2D.
        let mut bad_overlap = rx;
        bad_overlap.entry[1].dst = bad_overlap.entry[1].src + 2048;
        assert_eq!(
            bad_overlap.validate(Role::Rx, 1),
            Err(ValidationError::BadAddr)
        );

        // Ring words round-trip.
        let w = rx.to_words();
        assert_eq!(Ring::from_words(&w), rx);
    }

    #[test]
    fn queue_batch_preflight_checks_evidenced_and_unproved_fields() {
        let xfer = QueueTransfer::new(0xFFF0_8000_0000_0000, 0x1001_6000_0000_0000, 8192);
        let q = QueueBatch::build(
            CMD_BATCH_WITH_FRAG,
            GROUP_TX_DATA,
            Direction::Host2Dev,
            1,
            3,
            false,
            0xFC50_0800,
            SOB_ADD_FLAG | 1,
            Some(2),
            &[xfer],
        )
        .unwrap();
        assert_eq!(q.validate(Role::Tx, 0), Ok(()));
        // Wrong queue index for GROUP_TX_DATA rejected.
        assert_eq!(q.validate(Role::Tx, 2), Err(ValidationError::BadQueuePkt));
        // Unproved castup opcode rejected cleanly.
        let castup = QueueBatch::build(
            CMD_BATCH_WITH_FRAG_CAST,
            GROUP_TX_DATA,
            Direction::Host2Dev,
            0,
            0,
            false,
            0xFC50_0800,
            SOB_ADD_FLAG | 1,
            None,
            &[xfer],
        )
        .unwrap();
        assert_eq!(
            castup.validate(Role::Tx, 0),
            Err(ValidationError::UnsupportedReduction)
        );
        // Unresolved signal_to_cg=1 rejected cleanly.
        let mut unresolved = q;
        unresolved.hdr.word0 |= 1 << 10;
        assert_eq!(
            unresolved.validate(Role::Tx, 0),
            Err(ValidationError::UnresolvedCg)
        );
        // Arbitrary non-SM pay_addr rejected.
        let mut bad_pay = q;
        bad_pay.hdr.pay_addr = 0xFC0C_A000;
        assert_eq!(bad_pay.validate(Role::Tx, 0), Err(ValidationError::BadAddr));
    }

    #[test]
    fn tx_reduce_receipt_abi_validation_and_packets() {
        assert_eq!(TX_REDUCE_RECEIPT_CAPS, 0x11FE);
        assert_ne!(TX_REDUCE_RECEIPT_CAPS, TX_CAPS);
        assert_ne!(TX_REDUCE_RECEIPT_CAPS, RX_CAPS);
        assert_ne!(TX_REDUCE_RECEIPT_CAPS, Role::Tx.stock_caps());
        assert_ne!(TX_REDUCE_RECEIPT_CAPS, DEVICE_RX_CAPS);
        assert_ne!(TX_REDUCE_RECEIPT_CAPS, 0x9FE);

        let comp_sob = 2 * 8192 + 519;
        let clear_sob = 2 * 8192 + 518;
        let hbm = PdmaWindow {
            base: HBM_USER_BASE + 0x10000,
            bytes: 0x10000,
            alignment: 128,
        };
        let host = PdmaWindow {
            base: HOST_VA_BASE + 0x20000,
            bytes: 0x10000,
            alignment: 128,
        };
        let mut r = Ring {
            magic: RING_MAGIC,
            seq: 1,
            end_seq: 1,
            role: ROLE_TX,
            count: 1,
            repeat: 1,
            initial: 0,
            chunk_bytes: 0,
            hbm,
            host,
            reserved: [clear_sob + 1, 0, 0, 0, 0, 0, 0, 0],
            ..Ring::default()
        };
        r.entry[0] = Desc {
            src: host.base,
            dst: hbm.base,
            bytes: 4096,
            flags: Desc::make_reduce_fp32_add_flags(false, 0),
            sob: comp_sob,
            delta: 1,
        };
        // Default non-reduction validator MUST reject both bit 4 and reserved[0].
        assert_eq!(r.validate(Role::Tx, 1), Err(ValidationError::BadRing));
        // Opt-in receipt-ordered TX reduce validator accepts one-descriptor single-fragment H2D FP32 ADD.
        assert_eq!(r.validate_tx_reduce_receipt(Role::Tx, 1), Ok(()));
        assert_eq!(r.reduce_clear_sob(), Some(clear_sob));

        // Missing or aliased clear_sob, non-zero initial, delta != 1 rejected as BadRing.
        for bad in [
            Ring {
                reserved: [0; 8],
                ..r
            },
            Ring {
                reserved: [comp_sob + 1, 0, 0, 0, 0, 0, 0, 0],
                ..r
            },
            Ring {
                reserved: [SOB_MAX + 1, 0, 0, 0, 0, 0, 0, 0],
                ..r
            },
            Ring { initial: 1, ..r },
            {
                let mut x = r;
                x.entry[0].delta = 2;
                x
            },
        ] {
            assert_eq!(
                bad.validate_tx_reduce_receipt(Role::Tx, 1),
                Err(ValidationError::BadRing)
            );
        }

        // Plain ring with non-zero reserved[0] MUST be rejected!
        let mut plain_bad_rsvd = r;
        plain_bad_rsvd.entry[0].flags = Desc::make_flags(Direction::Host2Dev, false, false, 0);
        assert_eq!(
            plain_bad_rsvd.validate_tx_reduce_receipt(Role::Tx, 1),
            Err(ValidationError::BadRing)
        );

        // Fragmented chunk_bytes != 0, count > 1, repeat > 1, gate != 0, watchdog != 0, memset, RX rejected.
        let mut rx = r;
        rx.role = ROLE_RX;
        assert_eq!(
            rx.validate_tx_reduce_receipt(Role::Rx, 1),
            Err(ValidationError::UnsupportedReduction)
        );
        for bad in [
            Ring {
                chunk_bytes: 4096,
                ..r
            },
            Ring { repeat: 2, ..r },
            Ring {
                gate: comp_sob + 2,
                ..r
            },
            Ring {
                watchdog_cg: 1,
                ..r
            },
            {
                let mut x = r;
                x.count = 2;
                x.entry[1] = r.entry[0];
                x
            },
            {
                let mut x = r;
                x.entry[0].flags |= DESC_FLAG_MEMSET;
                x
            },
        ] {
            assert_eq!(
                bad.validate_tx_reduce_receipt(Role::Tx, 1),
                Err(ValidationError::UnsupportedReduction)
            );
        }

        // Exact Stage-1 (56 B) and Stage-2 (24 B) QMAN packet words.
        assert_eq!(encode_reduce_clear(), [0x0000_0000, 0xA1B8_1000]);
        let s1 =
            encode_reduce_fp32_add_wrcomp(host.base, hbm.base, 4096, 0xFC50_081C, SOB_ADD_FLAG | 1);
        assert_eq!(s1[0], 0x0000_0071);
        assert_eq!(s1[1], 0xA1B8_1000);
        assert_eq!(
            &s1[2..],
            &encode_lin_dma_wrcomp(
                host.base,
                hbm.base,
                4096,
                false,
                0,
                0xFC50_081C,
                SOB_ADD_FLAG | 1
            )
        );
        assert_eq!(s1[9], 0x8900_0001); // LIN_DMA WRCOMP=1, MEMSET=0, MB=1

        let s2 = encode_reduce_clear_receipt(0xFC50_0818, SOB_ADD_FLAG | 1);
        assert_eq!(
            s2,
            [
                0x0000_0000,
                0xA1B8_1000,
                SOB_ADD_FLAG | 1,
                0xA300_0000,
                0xFC50_0818,
                G2_LBW_HI32,
            ]
        );
    }
}
