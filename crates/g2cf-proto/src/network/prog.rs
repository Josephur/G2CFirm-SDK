// SPDX-License-Identifier: MIT OR Apache-2.0
//! `#![no_std]` mirror of the Gaudi 2 scale-up NIC ARC resident multi-exchange
//! program ABI (capability
//! bit `NET_CAP_WTD_PROG = 0x100`).
//!
//! Covers:
//! - 24-slot resident program directory (`NET_PROG_DIR`) with monotonic `prog_gen`,
//! - up to 512 active descriptors per port & program in immutable `hbm_shared`
//!   (`ARC_REGION5_HBM1` `[0x5000_0000, 0x6000_0000)`),
//! - 8-slot pipelined DCCM `ARC_CQ` ring (`NET_PROG_RING`) with per-slot `EB|MB`
//!   completion markers (`NET_PROG_MARKERS`) and double-buffered 512 B uDMA
//!   prefetch (`NET_PROG_DESC_BUF`),
//! - frozen SM2 network pool enforcement (`g2cf_net_sos` `768..=831` and
//!   `g2cf_net_monitors` `768..=815`), selectable `waiter_kind` (v1: `Mme0`
//!   only), 64-bit unlimited exchange counters, and CRC-32C table verification.

use super::{
    Ctrl, Fault, NIC_UP, Owner, READY, is_sob,
    sm2::{
        NET_ARR_OFFSET, NET_LOCAL_ACK_OFFSET, NET_MON_BASE, NET_MON_COUNT, NET_SOB_BASE,
        NET_SOB_COUNT, NET_TRIG_OFFSET, SM2_BASE_LBW, SM2_MON_ARM_BASE_LBW,
    },
    wtd::{
        CAP_WTD, SRAM_HI, WTD_FLAG_ACKREQ, WTD_FLAG_LOCAL_SOB, WTD_FLAG_REMOTE_SOB,
        WTD_FLAG_WAIT_FENCE, WTD_LOCAL_SLOT, WTD_PROBE, WtdLease, reduction_ok,
    },
};
use core::mem::{offset_of, size_of};

pub const CAP_WTD_PROG: u32 = 0x100;
pub const PROG_MAGIC: u32 = 0x3152_5057; // "WPR1"
pub const PROG_SLOTS: u32 = 24;
pub const PROG_MAX_EXCHANGES: u32 = 512;
/// Maximum `LOCAL_SOB` increments permitted in one resident program per port
/// so `local_ack_sob[hw_port]` cannot overflow its 15-bit counter. Host clears
/// `local_ack_sob[hw_port] = 0` at every drained wire program boundary.
pub const PROG_MAX_LOCAL_SOBS: u32 = 64;
pub const PROG_RING_SLOTS: u32 = 8;
pub const PROG_RING_MASK: u32 = 7;
pub const PROG_SLOT_BYTES: u32 = 128;
pub const PROG_CHUNK_DESCS: u32 = 8;
pub const PROG_CHUNK_BYTES: u32 = 512;
pub const PROG_DESC_BUFS: u32 = 2;

/// DCCM layout offsets for `NET_CAP_WTD_PROG` (relative to `0x8000_0000`).
pub const PROG_MARKERS: u32 = 0x3ea0;
pub const PROG_CTRL: u32 = 0x3ec0;
pub const PROG_CMD: u32 = 0x3f00;
pub const PROG_RING: u32 = 0x4000;
pub const PROG_DIR: u32 = 0x4400;
pub const PROG_DESC_BUF: u32 = 0x4800;
pub const PROG_DCCM_END: u32 = 0x4c00;
pub const PROG_DCCM_SIZE: u32 = 0x8000;

/// Local LBU address of this NIC ARC's QMAN CP4 Fence 3 counter (14-bit).
/// Tier B `gaudi2_security.c:1943, 3515-3520`: PB-unsecured on both QM0 and QM1.
pub const QMAN_LBU_CP_FENCE3_CNT_4: u32 = 0xf4a0_a32c;
pub const QMAN_CP_FENCE3_CNT_MASK: u32 = 0x3fff;

/// SCAL `hbm_shared` (`ARC_REGION5_HBM1`) ARC address range for descriptor tables.
pub const PROG_HBM_SHARED_BASE: u32 = 0x5000_0000;
pub const PROG_HBM_SHARED_END: u32 = 0x6000_0000;

/// Frozen SM2 network LBW constants (cross-checked against `sm2.rs`).
pub const PROG_TRIG_LANE0_LBW: u32 = SM2_BASE_LBW + (NET_SOB_BASE + NET_TRIG_OFFSET) * 4;
pub const PROG_TRIG_LANE1_LBW: u32 = SM2_BASE_LBW + (NET_SOB_BASE + NET_TRIG_OFFSET + 3) * 4;
pub const PROG_TRIG_LANE2_LBW: u32 = SM2_BASE_LBW + (NET_SOB_BASE + NET_TRIG_OFFSET + 6) * 4;
pub const PROG_ARR0_LBW: u32 = SM2_BASE_LBW + (NET_SOB_BASE + NET_ARR_OFFSET) * 4;
pub const PROG_ARR1_LBW: u32 = SM2_BASE_LBW + (NET_SOB_BASE + NET_ARR_OFFSET + 1) * 4;

/// Command opcodes in [`ProgCmd::op`].
pub const PROG_OP_REGISTER: u32 = 1;
pub const PROG_OP_LAUNCH: u32 = 2;
pub const PROG_OP_ABORT: u32 = 3;
pub const PROG_OP_UNREGISTER: u32 = 4;
pub const PROG_OP_REBIND_QPN: u32 = 5;

/// Runtime states reported in [`ProgCtrl::state`].
pub const PROG_STATE_IDLE: u32 = 0;
pub const PROG_STATE_RUNNING: u32 = 1;
pub const PROG_STATE_ABORTING: u32 = 2;

/// Descriptor flags in [`WtdDesc::flags`] (extends `WTD_FLAG_*`).
pub const DESC_FLAG_LOCAL_SIGNAL: u32 = 0x10;
pub const DESC_FLAGS_MASK: u32 = 0x1f;

/// Selectable waiter kinds in [`ProgCmd::waiter_packed`] `[7:0]`. v1 accepts `WAITER_MME0` only.
pub const WAITER_MME0: u32 = 0;
pub const WAITER_TPC: u32 = 1;
pub const WAITER_COMPUTE_EDMA: u32 = 2;

/// Ring slot program word lengths (`<= PROG_SLOT_BYTES / 4 = 32`).
pub const PROG_WRITE_WORDS: usize = 26;
pub const PROG_FENCED_WRITE_WORDS: usize = 32;
pub const PROG_LOCAL_WORDS: usize = 8;
pub const PROG_FENCED_LOCAL_WORDS: usize = 14;

/// Standard Castagnoli CRC-32C (reflected polynomial `0x82f6_3b78`) nibble table.
const CRC32C_TAB: [u32; 16] = [
    0x0000_0000,
    0x105e_c76f,
    0x20bd_8ede,
    0x30e3_49b1,
    0x417b_1dbc,
    0x5125_dad3,
    0x61c6_9362,
    0x7198_540d,
    0x82f6_3b78,
    0x92a8_fc17,
    0xa24b_b5a6,
    0xb215_72c9,
    0xc38d_26c4,
    0xd3d3_e1ab,
    0xe330_a81a,
    0xf36e_6f75,
];

/// Update running CRC-32C with one little-endian 32-bit word.
pub const fn crc32c_word(mut crc: u32, word: u32) -> u32 {
    let mut s = 0u32;
    while s < 32 {
        let nib = ((crc ^ (word >> s)) & 0x0f) as usize;
        crc = CRC32C_TAB[nib] ^ (crc >> 4);
        s += 4;
    }
    crc
}

/// Compute CRC-32C over a slice of descriptors (`0` for an empty slice, matching C).
pub fn crc32c_descs(descs: &[WtdDesc]) -> u32 {
    if descs.is_empty() {
        return 0;
    }
    let mut crc = 0xffff_ffffu32;
    for d in descs {
        for w in d.to_words() {
            crc = crc32c_word(crc, w);
        }
    }
    crc ^ 0xffff_ffff
}

/// Wrapping non-zero sequence / generation advance: `0xffff_ffff -> 1`.
pub const fn next_seq(cur: u32) -> u32 {
    let n = cur.wrapping_add(1);
    if n == 0 { 1 } else { n }
}

/// Wrapping non-zero ring completion marker token in `1..=0x7fff_ffff`,
/// skipping `0` and [`WTD_PROBE`].
pub const fn next_marker(cur: u32) -> u32 {
    let mut n = cur.wrapping_add(1) & 0x7fff_ffff;
    if n == 0 {
        n = 1;
    }
    if n == WTD_PROBE {
        n = WTD_PROBE + 1;
    }
    n
}

pub const fn marker_valid(tok: u32) -> bool {
    tok != 0 && (tok >> 31) == 0 && tok != WTD_PROBE
}

pub const fn pack_waiter(kind: u8, idx: u8) -> u32 {
    (kind as u32) | ((idx as u32) << 8)
}

pub const fn trig_base_for_lane(lane: u32) -> Option<u32> {
    match lane {
        0 => Some(PROG_TRIG_LANE0_LBW),
        1 => Some(PROG_TRIG_LANE1_LBW),
        2 => Some(PROG_TRIG_LANE2_LBW),
        _ => None,
    }
}

pub const fn local_ack_sob_for_port(hw_port: u32) -> u32 {
    SM2_BASE_LBW + ((NET_SOB_BASE + NET_LOCAL_ACK_OFFSET + hw_port) << 2)
}

/// One 64-byte immutable descriptor in `hbm_shared` (`0..=512` active entries per
/// port and program; inactive exchanges are omitted — zero `SKIP` entries).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Default)]
#[repr(C)]
pub struct WtdDesc {
    pub flags: u32,
    pub bytes: u32,
    pub local_lo: u32,
    pub local_hi: u32,
    pub remote_lo: u32,
    pub remote_hi: u32,
    pub remote_sob_lbw: u32,
    pub remote_sob_data: u32,
    pub trig_bank: u32,
    pub trig_target: u32,
    pub tag: u32,
    pub reduction: u32,
    pub exchange_idx: u32,
    pub reserved: [u32; 3],
}

/// Host-written command at [`PROG_CMD`] before publishing `ProgCtrl.arm = seq`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Default)]
#[repr(C)]
pub struct ProgCmd {
    pub magic: u32,
    pub seq: u32,
    pub op: u32,
    pub prog_id: u32,
    pub prog_gen: u32,
    pub hbm_lo: u32,
    pub hbm_hi: u32,
    pub count: u32,
    pub crc32: u32,
    pub mon_row: u32,
    pub mon_sm_lbw: u32,
    pub trig_sob_base: u32,
    pub waiter_packed: u32,
    pub reserved: [u32; 3],
}

/// DCCM control & status block at [`PROG_CTRL`]. Only `arm` (`+0x00`) is host-written.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Default)]
#[repr(C)]
pub struct ProgCtrl {
    pub arm: u32,
    pub issued: u32,
    pub complete: u32,
    pub active_prog: u32,
    pub active_gen: u32,
    pub last_reg_gen: u32,
    pub completed_exchanges: u32,
    pub prog_runs: u32,
    pub pulses_lo: u32,
    pub pulses_hi: u32,
    pub wqe_index: u32,
    pub active_qpn: u32,
    pub abort_ack: u32,
    pub state: u32,
    pub last_marker: u32,
    pub wait_polls: u32,
}

impl ProgCtrl {
    pub const fn pulses(&self) -> u64 {
        (self.pulses_lo as u64) | ((self.pulses_hi as u64) << 32)
    }
}

/// Validated resident directory slot at [`PROG_DIR`] (ARC-owned, read-only to host).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Default)]
#[repr(C)]
pub struct ProgDirEntry {
    pub prog_gen: u32,
    pub valid: u32,
    pub count: u32,
    pub hbm_lo: u32,
    pub crc32: u32,
    pub mon_row: u32,
    pub trig_sob_base: u32,
    pub waiter_packed: u32,
}

const _: () = {
    assert!(size_of::<WtdDesc>() == 64);
    assert!(offset_of!(WtdDesc, bytes) == 4);
    assert!(offset_of!(WtdDesc, local_lo) == 8);
    assert!(offset_of!(WtdDesc, remote_lo) == 16);
    assert!(offset_of!(WtdDesc, remote_sob_lbw) == 24);
    assert!(offset_of!(WtdDesc, trig_bank) == 32);
    assert!(offset_of!(WtdDesc, reduction) == 44);
    assert!(offset_of!(WtdDesc, exchange_idx) == 48);

    assert!(size_of::<ProgCmd>() == 64);
    assert!(offset_of!(ProgCmd, seq) == 4);
    assert!(offset_of!(ProgCmd, op) == 8);
    assert!(offset_of!(ProgCmd, prog_id) == 12);
    assert!(offset_of!(ProgCmd, prog_gen) == 16);
    assert!(offset_of!(ProgCmd, hbm_lo) == 20);
    assert!(offset_of!(ProgCmd, count) == 28);
    assert!(offset_of!(ProgCmd, crc32) == 32);
    assert!(offset_of!(ProgCmd, mon_row) == 36);
    assert!(offset_of!(ProgCmd, trig_sob_base) == 44);
    assert!(offset_of!(ProgCmd, waiter_packed) == 48);

    assert!(size_of::<ProgCtrl>() == 64);
    assert!(offset_of!(ProgCtrl, arm) == 0);
    assert!(offset_of!(ProgCtrl, issued) == 4);
    assert!(offset_of!(ProgCtrl, complete) == 8);
    assert!(offset_of!(ProgCtrl, active_prog) == 12);
    assert!(offset_of!(ProgCtrl, active_gen) == 16);
    assert!(offset_of!(ProgCtrl, last_reg_gen) == 20);
    assert!(offset_of!(ProgCtrl, completed_exchanges) == 24);
    assert!(offset_of!(ProgCtrl, prog_runs) == 28);
    assert!(offset_of!(ProgCtrl, pulses_lo) == 32);
    assert!(offset_of!(ProgCtrl, pulses_hi) == 36);
    assert!(offset_of!(ProgCtrl, wqe_index) == 40);
    assert!(offset_of!(ProgCtrl, active_qpn) == 44);
    assert!(offset_of!(ProgCtrl, abort_ack) == 48);
    assert!(offset_of!(ProgCtrl, state) == 52);
    assert!(offset_of!(ProgCtrl, last_marker) == 56);
    assert!(offset_of!(ProgCtrl, wait_polls) == 60);

    assert!(size_of::<ProgDirEntry>() == 32);
    assert!(offset_of!(ProgDirEntry, prog_gen) == 0);
    assert!(offset_of!(ProgDirEntry, valid) == 4);
    assert!(offset_of!(ProgDirEntry, count) == 8);
    assert!(offset_of!(ProgDirEntry, hbm_lo) == 12);
    assert!(offset_of!(ProgDirEntry, crc32) == 16);
    assert!(offset_of!(ProgDirEntry, mon_row) == 20);
    assert!(offset_of!(ProgDirEntry, trig_sob_base) == 24);
    assert!(offset_of!(ProgDirEntry, waiter_packed) == 28);

    // Disjoint DCCM map & frozen SM2 cross-checks.
    assert!(WTD_LOCAL_SLOT + 4 <= PROG_MARKERS);
    assert!(PROG_MARKERS + PROG_RING_SLOTS * 4 <= PROG_CTRL);
    assert!(PROG_CTRL + size_of::<ProgCtrl>() as u32 <= PROG_CMD);
    assert!(PROG_CMD + size_of::<ProgCmd>() as u32 <= PROG_RING);
    assert!(PROG_RING + PROG_RING_SLOTS * PROG_SLOT_BYTES <= PROG_DIR);
    assert!(PROG_DIR + PROG_SLOTS * size_of::<ProgDirEntry>() as u32 <= PROG_DESC_BUF);
    assert!(PROG_DESC_BUF + PROG_DESC_BUFS * PROG_CHUNK_BYTES == PROG_DCCM_END);
    assert!(PROG_DCCM_END <= PROG_DCCM_SIZE);
    assert!(PROG_FENCED_WRITE_WORDS * 4 == PROG_SLOT_BYTES as usize);
    assert!(PROG_CHUNK_DESCS as usize * size_of::<WtdDesc>() == PROG_CHUNK_BYTES as usize);

    assert!(NET_SOB_BASE == 768 && NET_SOB_COUNT == 64);
    assert!(NET_MON_BASE == 768 && NET_MON_COUNT == 48);
    assert!(PROG_TRIG_LANE0_LBW == 0xfc50_0c60);
    assert!(PROG_TRIG_LANE1_LBW == 0xfc50_0c6c);
    assert!(PROG_TRIG_LANE2_LBW == 0xfc50_0c78);
    assert!(PROG_ARR0_LBW == 0xfc50_0c84);
    assert!(PROG_ARR1_LBW == 0xfc50_0c88);
};

fn span_ok(pool_lo: u32, pool_hi: u32, pool_bytes: u32, lo: u32, hi: u32, bytes: u32) -> bool {
    let off = lo.wrapping_sub(pool_lo);
    bytes != 0
        && bytes <= pool_bytes
        && off <= pool_bytes - bytes
        && hi == pool_hi.wrapping_add(u32::from(lo < pool_lo))
}

#[allow(clippy::too_many_arguments)]
fn addr_ok(
    pool_lo: u32,
    pool_hi: u32,
    pool_bytes: u32,
    sram_lo: u32,
    sram_bytes: u32,
    lo: u32,
    hi: u32,
    bytes: u32,
) -> bool {
    span_ok(pool_lo, pool_hi, pool_bytes, lo, hi, bytes)
        || (sram_bytes != 0
            && hi == SRAM_HI
            && span_ok(sram_lo, SRAM_HI, sram_bytes, lo, hi, bytes))
}

fn has_sob(base: u32, count: u32, lbw: u32) -> bool {
    lbw & 3 == 0 && is_sob(lbw) && lbw >= base && ((lbw - base) >> 2) < count
}

pub fn trig_base_ok(owner: &Owner, base: u32) -> bool {
    if !matches!(
        base,
        PROG_TRIG_LANE0_LBW | PROG_TRIG_LANE1_LBW | PROG_TRIG_LANE2_LBW
    ) {
        return false;
    }
    has_sob(owner.sob_lbw, owner.sob_count, base)
        && has_sob(owner.sob_lbw, owner.sob_count, base + 4)
        && has_sob(owner.sob_lbw, owner.sob_count, base + 8)
}

pub const fn arr_sob_ok(lbw: u32) -> bool {
    matches!(lbw, PROG_ARR0_LBW | PROG_ARR1_LBW)
}

pub const fn hbm_shared_ok(hbm_lo: u32, hbm_hi: u32, count: u32) -> bool {
    if hbm_hi != 0 {
        return false;
    }
    if count == 0 {
        return hbm_lo == 0;
    }
    if count > PROG_MAX_EXCHANGES || (hbm_lo & 63) != 0 {
        return false;
    }
    if hbm_lo < PROG_HBM_SHARED_BASE || hbm_lo >= PROG_HBM_SHARED_END {
        return false;
    }
    let bytes = count << 6;
    bytes <= PROG_HBM_SHARED_END - hbm_lo
}

impl WtdDesc {
    pub const fn to_words(&self) -> [u32; 16] {
        [
            self.flags,
            self.bytes,
            self.local_lo,
            self.local_hi,
            self.remote_lo,
            self.remote_hi,
            self.remote_sob_lbw,
            self.remote_sob_data,
            self.trig_bank,
            self.trig_target,
            self.tag,
            self.reduction,
            self.exchange_idx,
            self.reserved[0],
            self.reserved[1],
            self.reserved[2],
        ]
    }

    pub fn to_le_bytes(&self) -> [u8; 64] {
        let mut out = [0u8; 64];
        for (i, w) in self.to_words().into_iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    /// Construct a wire RDMA linear write descriptor.
    #[allow(clippy::too_many_arguments)]
    pub const fn write_linear(
        exchange_idx: u32,
        local_addr: u64,
        remote_addr: u64,
        bytes: u32,
        flags: u32,
        remote_sob_lbw: u32,
        remote_sob_data: u32,
        trig_bank: u32,
        trig_target: u32,
        reduction: u32,
    ) -> Self {
        Self {
            flags,
            bytes,
            local_lo: local_addr as u32,
            local_hi: (local_addr >> 32) as u32,
            remote_lo: remote_addr as u32,
            remote_hi: (remote_addr >> 32) as u32,
            remote_sob_lbw,
            remote_sob_data,
            trig_bank,
            trig_target,
            tag: 0,
            reduction,
            exchange_idx,
            reserved: [0; 3],
        }
    }

    /// Construct a zero-wire local signal-only descriptor (`DESC_FLAG_LOCAL_SIGNAL`).
    pub const fn local_signal(
        exchange_idx: u32,
        arr_sob_lbw: u32,
        arr_sob_data: u32,
        fenced: bool,
        trig_bank: u32,
        trig_target: u32,
    ) -> Self {
        Self {
            flags: DESC_FLAG_LOCAL_SIGNAL
                | WTD_FLAG_REMOTE_SOB
                | if fenced { WTD_FLAG_WAIT_FENCE } else { 0 },
            bytes: 0,
            local_lo: 0,
            local_hi: 0,
            remote_lo: 0,
            remote_hi: 0,
            remote_sob_lbw: arr_sob_lbw,
            remote_sob_data: arr_sob_data,
            trig_bank: if fenced { trig_bank } else { 0 },
            trig_target: if fenced { trig_target } else { 0 },
            tag: 0,
            reduction: 0,
            exchange_idx,
            reserved: [0; 3],
        }
    }

    /// Validate one descriptor, returning the exact firmware [`Fault`] reason on failure.
    pub fn validate(
        &self,
        owner: &Owner,
        lease: &WtdLease,
        trig_sob_base: u32,
        prev_exchange_idx: Option<u32>,
    ) -> Result<(), Fault> {
        if self.reserved != [0; 3]
            || (self.flags & !DESC_FLAGS_MASK) != 0
            || self.exchange_idx >= PROG_MAX_EXCHANGES
        {
            return Err(Fault::Packet);
        }
        if let Some(prev) = prev_exchange_idx
            && self.exchange_idx <= prev
        {
            return Err(Fault::Packet);
        }
        if self.flags & WTD_FLAG_WAIT_FENCE != 0 {
            if self.trig_bank >= 3 || self.trig_target == 0 || (self.trig_target >> 15) != 0 {
                return Err(Fault::Packet);
            }
            if !trig_base_ok(owner, trig_sob_base) {
                return Err(Fault::Sob);
            }
        } else if self.trig_bank != 0 || self.trig_target != 0 {
            return Err(Fault::Packet);
        }

        if self.flags & DESC_FLAG_LOCAL_SIGNAL != 0 {
            if self.flags & WTD_FLAG_REMOTE_SOB == 0
                || self.flags & (WTD_FLAG_ACKREQ | WTD_FLAG_LOCAL_SOB) != 0
                || self.bytes != 0
                || self.local_lo != 0
                || self.local_hi != 0
                || self.remote_lo != 0
                || self.remote_hi != 0
                || self.tag != 0
                || self.reduction != 0
            {
                return Err(Fault::Packet);
            }
            if !arr_sob_ok(self.remote_sob_lbw)
                || !has_sob(owner.sob_lbw, owner.sob_count, self.remote_sob_lbw)
            {
                return Err(Fault::Sob);
            }
            let val = self.remote_sob_data & 0x7fff;
            if val == 0 || (self.remote_sob_data & 0x7fff_8000) != 0 {
                return Err(Fault::Packet);
            }
            return Ok(());
        }

        if self.bytes == 0 {
            return Err(Fault::Packet);
        }
        if self.flags & WTD_FLAG_LOCAL_SOB != 0 {
            if self.flags & WTD_FLAG_ACKREQ == 0 {
                return Err(Fault::Packet);
            }
            if lease.local_ack_sob != local_ack_sob_for_port(owner.slot) {
                return Err(Fault::Sob);
            }
        }
        if !addr_ok(
            owner.pool_lo,
            owner.pool_hi,
            owner.pool_bytes,
            lease.local_sram_lo,
            lease.local_sram_bytes,
            self.local_lo,
            self.local_hi,
            self.bytes,
        ) || !addr_ok(
            lease.remote_pool_lo,
            lease.remote_pool_hi,
            lease.remote_pool_bytes,
            lease.remote_sram_lo,
            lease.remote_sram_bytes,
            self.remote_lo,
            self.remote_hi,
            self.bytes,
        ) {
            return Err(Fault::Span);
        }
        if self.reduction != 0 {
            if self.local_hi == SRAM_HI || self.remote_hi == SRAM_HI {
                return Err(Fault::Unsupported);
            }
            if !reduction_ok(self.reduction, self.local_lo, self.remote_lo, self.bytes) {
                return Err(Fault::Packet);
            }
        }
        if self.flags & WTD_FLAG_REMOTE_SOB != 0 {
            if !arr_sob_ok(self.remote_sob_lbw)
                || !has_sob(
                    lease.remote_sob_lbw,
                    lease.remote_sob_count,
                    self.remote_sob_lbw,
                )
            {
                return Err(Fault::Sob);
            }
            let val = self.remote_sob_data & 0x7fff;
            if val == 0 || (self.remote_sob_data & 0x7fff_8000) != 0 || self.tag != 0 {
                return Err(Fault::Packet);
            }
        } else if self.remote_sob_lbw != 0 || self.remote_sob_data != 0 {
            return Err(Fault::Packet);
        }
        Ok(())
    }

    /// Encode the exact audited NIC QMAN `ARC_CQ` ring slot program (`8`, `14`,
    /// `26`, or `32` dwords = `32`, `56`, `104`, or `128` bytes).
    #[allow(clippy::too_many_arguments)]
    pub fn slot_program(
        &self,
        owner: &Owner,
        lease: &WtdLease,
        mon_row: u32,
        trig_sob_base: u32,
        active_qpn: u32,
        wqe_idx: u32,
        slot_idx: u32,
        marker_tok: u32,
    ) -> Result<([u32; PROG_FENCED_WRITE_WORDS], usize), Fault> {
        if lease.validate(owner).is_err() {
            return Err(Fault::Owner);
        }
        if mon_row != NET_MON_BASE + owner.slot || !trig_base_ok(owner, trig_sob_base) {
            return Err(Fault::Sob);
        }
        if !(1..=65535).contains(&active_qpn)
            || wqe_idx > 255
            || slot_idx >= PROG_RING_SLOTS
            || !marker_valid(marker_tok)
        {
            return Err(Fault::Packet);
        }
        self.validate(owner, lease, trig_sob_base, None)?;

        let mut q = [0u32; PROG_FENCED_WRITE_WORDS];
        let mut at = 0usize;
        if self.flags & WTD_FLAG_WAIT_FENCE != 0 {
            let trig_lbw = trig_sob_base + (self.trig_bank << 2);
            let wait_id = (trig_lbw - SM2_BASE_LBW) >> 2;
            let mask = 0xff ^ (1u32 << (wait_id & 7));
            let arm_val = ((wait_id >> 3) & 0xff) | (mask << 8) | (self.trig_target << 17);
            q[at] = arm_val;
            at += 1;
            q[at] = 0x8300_0000;
            at += 1;
            q[at] = SM2_MON_ARM_BASE_LBW + (mon_row << 2);
            at += 1;
            q[at] = 0x1000_007f;
            at += 1;
            q[at] = 0xc001_0001;
            at += 1;
            q[at] = 0x8800_0000;
            at += 1;
        }

        if self.flags & DESC_FLAG_LOCAL_SIGNAL != 0 {
            q[at] = self.remote_sob_data;
            at += 1;
            q[at] = 0xa300_0000;
            at += 1;
            q[at] = self.remote_sob_lbw;
            at += 1;
            q[at] = 0x1000_007f;
            at += 1;
        } else {
            let local_sob = self.flags & WTD_FLAG_LOCAL_SOB != 0;
            let remote_sob = self.flags & WTD_FLAG_REMOTE_SOB != 0;
            let ackreq = self.flags & WTD_FLAG_ACKREQ != 0;
            let idx = wqe_idx << 8;
            let red = self.reduction << 16;

            q[at] = 5;
            at += 1;
            q[at] = 0x82fa_0000;
            at += 1;
            q[at] = 2 | idx | 0x3000_0000 | if local_sob { 0x8000_0000 } else { 0 };
            at += 1;
            q[at] = if local_sob {
                0x4800_0000 | (lease.local_ack_sob & 0x07ff_ffff)
            } else {
                0
            };
            at += 1;
            q[at] = self.tag;
            at += 1;
            q[at] = 2 | idx | red | if ackreq { 0x8000_0000 } else { 0 };
            at += 1;
            q[at] = self.local_lo;
            at += 1;
            q[at] = self.local_hi;
            at += 1;
            q[at] = self.remote_lo;
            at += 1;
            q[at] = self.remote_hi;
            at += 1;
            q[at] = if remote_sob {
                self.remote_sob_data
            } else {
                self.tag
            };
            at += 1;
            q[at] = if remote_sob {
                0x4000_0000 | (self.remote_sob_lbw & 0x07ff_ffff)
            } else {
                0
            };
            at += 1;

            q[at] = 4;
            at += 1;
            q[at] = 0x82fa_4000;
            at += 1;
            q[at] = self.bytes;
            at += 1;
            q[at] = self.bytes;
            at += 1;
            q[at] = 0;
            at += 1;
            q[at] = 0;
            at += 1;
            q[at] = 0;
            at += 1;
            q[at] = 0;
            at += 1;
            q[at] = active_qpn;
            at += 1;
            q[at] = 0;
            at += 1;
        }

        q[at] = marker_tok;
        at += 1;
        q[at] = 0xa300_0000;
        at += 1;
        q[at] = 0xfca0_0000 + PROG_MARKERS + (slot_idx << 2);
        at += 1;
        q[at] = 0x1000_007f;
        at += 1;
        Ok((q, at))
    }
}

/// Per-program wire-send ACKREQ cadence and `LOCAL_SOB` budget tracker
/// (exact mirror of C `struct net_prog_wire_state` / `net_prog_wire_step`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProgWireState {
    pub unacked_wire: u32,
    pub local_sobs: u32,
    pub has_wire: bool,
    pub last_wire_ackreq: bool,
}

impl Default for ProgWireState {
    fn default() -> Self {
        Self {
            unacked_wire: 0,
            local_sobs: 0,
            has_wire: false,
            last_wire_ackreq: true,
        }
    }
}

impl ProgWireState {
    /// Validate wire-send ACKREQ cadence and `LOCAL_SOB` count for one descriptor.
    ///
    /// Wire sends only (`DESC_FLAG_LOCAL_SIGNAL` entries are exempt):
    /// - At most `lease.wq_size / 2` consecutive wire sends without `ACKREQ` (`Fault::Packet`).
    /// - The final wire send in a program MUST set `ACKREQ` (`Fault::Packet`).
    /// - At most [`PROG_MAX_LOCAL_SOBS`] (`64`) wire sends with `LOCAL_SOB` per program (`Fault::Sob`).
    pub fn step(&mut self, lease: &WtdLease, desc: &WtdDesc, is_last: bool) -> Result<(), Fault> {
        if desc.flags & DESC_FLAG_LOCAL_SIGNAL == 0 {
            let max_gap = lease.wq_size >> 1;
            self.has_wire = true;
            if desc.flags & WTD_FLAG_ACKREQ != 0 {
                self.unacked_wire = 0;
                self.last_wire_ackreq = true;
            } else {
                self.unacked_wire += 1;
                self.last_wire_ackreq = false;
                if self.unacked_wire > max_gap {
                    return Err(Fault::Packet);
                }
            }
            if desc.flags & WTD_FLAG_LOCAL_SOB != 0 {
                self.local_sobs += 1;
                if self.local_sobs > PROG_MAX_LOCAL_SOBS {
                    return Err(Fault::Sob);
                }
            }
        }
        if is_last && self.has_wire && !self.last_wire_ackreq {
            return Err(Fault::Packet);
        }
        Ok(())
    }
}

/// Validate a complete descriptor table (`0..=512` entries) using the exact same rules
/// enforced by firmware `REGISTER` (monotonic `exchange_idx`, bounds, ACKREQ cadence,
/// final-wire `ACKREQ`, and `LOCAL_SOB` cap).
pub fn validate_desc_table(
    owner: &Owner,
    lease: &WtdLease,
    trig_sob_base: u32,
    descs: &[WtdDesc],
) -> Result<(), Fault> {
    if lease.validate(owner).is_err() {
        return Err(Fault::Owner);
    }
    if descs.len() > PROG_MAX_EXCHANGES as usize {
        return Err(Fault::Packet);
    }
    if !trig_base_ok(owner, trig_sob_base) {
        return Err(Fault::Sob);
    }
    let mut prev: Option<u32> = None;
    let mut ws = ProgWireState::default();
    let n = descs.len();
    for (idx, d) in descs.iter().enumerate() {
        d.validate(owner, lease, trig_sob_base, prev)?;
        ws.step(lease, d, idx + 1 == n)?;
        prev = Some(d.exchange_idx);
    }
    Ok(())
}

/// Extract the ring-slot marker token encoded at the tail of an audited QMAN slot
/// program in `NET_PROG_RING[slot_idx]`, if that slot holds a valid marker packet
/// targeting `NET_PROG_MARKERS[slot_idx]`.
pub fn extract_ring_slot_marker(
    slot_words: &[u32; PROG_FENCED_WRITE_WORDS],
    slot_idx: u32,
) -> Option<u32> {
    if slot_idx >= PROG_RING_SLOTS {
        return None;
    }
    let expected_addr_lo = 0xfca0_0000 + PROG_MARKERS + (slot_idx << 2);
    for len in [
        PROG_FENCED_WRITE_WORDS,
        PROG_WRITE_WORDS,
        PROG_FENCED_LOCAL_WORDS,
        PROG_LOCAL_WORDS,
    ] {
        let base = len - 4;
        if slot_words[base + 1] == 0xa300_0000
            && slot_words[base + 2] == expected_addr_lo
            && slot_words[base + 3] == 0x1000_007f
            && marker_valid(slot_words[base])
        {
            return Some(slot_words[base]);
        }
    }
    None
}

/// True iff `tok` is strictly newer than `last_marker` within one full 8-slot ring
/// window (`1..=PROG_RING_SLOTS` steps of [`next_marker`] ahead of `last_marker`).
pub fn is_marker_newer(tok: u32, last_marker: u32) -> bool {
    if !marker_valid(tok) {
        return false;
    }
    let mut cur = last_marker;
    for _ in 0..PROG_RING_SLOTS {
        cur = next_marker(cur);
        if cur == tok {
            return true;
        }
    }
    false
}

/// Return the exact expected marker token for every ring slot `0..8` that was encoded
/// with a token strictly newer than `last_marker` (i.e. issued into `ARC_CQ` and not
/// yet retired by the ARC).
pub fn expected_in_flight_markers(
    ring_slots: &[[u32; PROG_FENCED_WRITE_WORDS]; 8],
    last_marker: u32,
) -> [Option<u32>; 8] {
    core::array::from_fn(|ws| {
        extract_ring_slot_marker(&ring_slots[ws], ws as u32)
            .filter(|&tok| is_marker_newer(tok, last_marker))
    })
}

/// Post-ARC-fault drain check (Point C): returns `true` iff EVERY ring slot whose
/// encoded token is strictly newer than `last_marker` has that exact token written in
/// `markers[ws]` (proving its `ARC_CQ` QMAN slot retired through the tail `EB|MB`
/// marker), and no non-in-flight slot holds an unexpected non-zero marker.
pub fn verify_fault_markers_drained(
    ring_slots: &[[u32; PROG_FENCED_WRITE_WORDS]; 8],
    markers: &[u32; 8],
    last_marker: u32,
) -> bool {
    let expected = expected_in_flight_markers(ring_slots, last_marker);
    for ws in 0..8 {
        match expected[ws] {
            Some(tok) => {
                if markers[ws] != tok {
                    return false;
                }
            }
            None => {
                if markers[ws] != 0 {
                    return false;
                }
            }
        }
    }
    true
}

impl ProgCmd {
    #[allow(clippy::too_many_arguments)]
    pub const fn register(
        seq: u32,
        prog_id: u32,
        hbm_lo: u32,
        count: u32,
        crc32: u32,
        mon_row: u32,
        trig_sob_base: u32,
        waiter_packed: u32,
    ) -> Self {
        Self {
            magic: PROG_MAGIC,
            seq,
            op: PROG_OP_REGISTER,
            prog_id,
            prog_gen: 0,
            hbm_lo,
            hbm_hi: 0,
            count,
            crc32,
            mon_row,
            mon_sm_lbw: SM2_MON_ARM_BASE_LBW,
            trig_sob_base,
            waiter_packed,
            reserved: [0; 3],
        }
    }

    pub const fn launch(seq: u32, prog_id: u32, prog_gen: u32) -> Self {
        Self {
            magic: PROG_MAGIC,
            seq,
            op: PROG_OP_LAUNCH,
            prog_id,
            prog_gen,
            hbm_lo: 0,
            hbm_hi: 0,
            count: 0,
            crc32: 0,
            mon_row: 0,
            mon_sm_lbw: 0,
            trig_sob_base: 0,
            waiter_packed: 0,
            reserved: [0; 3],
        }
    }

    pub const fn abort(seq: u32) -> Self {
        Self {
            magic: PROG_MAGIC,
            seq,
            op: PROG_OP_ABORT,
            prog_id: 0,
            prog_gen: 0,
            hbm_lo: 0,
            hbm_hi: 0,
            count: 0,
            crc32: 0,
            mon_row: 0,
            mon_sm_lbw: 0,
            trig_sob_base: 0,
            waiter_packed: 0,
            reserved: [0; 3],
        }
    }

    pub const fn unregister(seq: u32, prog_id: u32) -> Self {
        Self {
            magic: PROG_MAGIC,
            seq,
            op: PROG_OP_UNREGISTER,
            prog_id,
            prog_gen: 0,
            hbm_lo: 0,
            hbm_hi: 0,
            count: 0,
            crc32: 0,
            mon_row: 0,
            mon_sm_lbw: 0,
            trig_sob_base: 0,
            waiter_packed: 0,
            reserved: [0; 3],
        }
    }

    pub const fn rebind_qpn(seq: u32, new_qpn: u32) -> Self {
        Self {
            magic: PROG_MAGIC,
            seq,
            op: PROG_OP_REBIND_QPN,
            prog_id: 0,
            prog_gen: new_qpn,
            hbm_lo: 0,
            hbm_hi: 0,
            count: 0,
            crc32: 0,
            mon_row: 0,
            mon_sm_lbw: 0,
            trig_sob_base: 0,
            waiter_packed: 0,
            reserved: [0; 3],
        }
    }

    /// Validate header fields, returning the exact firmware [`Fault`] code on failure.
    pub fn validate(
        &self,
        owner: &Owner,
        lease: &WtdLease,
        active_qpn: u32,
        expected_seq: u32,
    ) -> Result<(), Fault> {
        if lease.validate(owner).is_err() || self.magic != PROG_MAGIC {
            return Err(Fault::Owner);
        }
        if expected_seq == 0 || self.seq != expected_seq {
            return Err(Fault::Sequence);
        }
        if !(1..=65535).contains(&active_qpn) {
            return Err(Fault::Owner);
        }
        if self.reserved != [0; 3] {
            return Err(Fault::Packet);
        }

        match self.op {
            PROG_OP_REGISTER => {
                if self.prog_id >= PROG_SLOTS
                    || self.prog_gen != 0
                    || self.count > PROG_MAX_EXCHANGES
                    || (self.count == 0 && self.crc32 != 0)
                {
                    return Err(Fault::Packet);
                }
                if !hbm_shared_ok(self.hbm_lo, self.hbm_hi, self.count) {
                    return Err(Fault::Span);
                }
                if self.mon_sm_lbw != SM2_MON_ARM_BASE_LBW
                    || self.mon_row != NET_MON_BASE + owner.slot
                    || !trig_base_ok(owner, self.trig_sob_base)
                {
                    return Err(Fault::Sob);
                }
                if (self.waiter_packed >> 16) != 0 {
                    return Err(Fault::Packet);
                }
                if (self.waiter_packed & 0xff) != WAITER_MME0
                    || ((self.waiter_packed >> 8) & 0xff) != 0
                {
                    return Err(Fault::Unsupported);
                }
                Ok(())
            }
            PROG_OP_LAUNCH => {
                if self.prog_id >= PROG_SLOTS {
                    return Err(Fault::Packet);
                }
                if self.prog_gen == 0 {
                    return Err(Fault::Sequence);
                }
                if self.hbm_lo != 0
                    || self.hbm_hi != 0
                    || self.count != 0
                    || self.crc32 != 0
                    || self.mon_row != 0
                    || self.mon_sm_lbw != 0
                    || self.trig_sob_base != 0
                    || self.waiter_packed != 0
                {
                    return Err(Fault::Packet);
                }
                Ok(())
            }
            PROG_OP_UNREGISTER => {
                if self.prog_id >= PROG_SLOTS
                    || self.prog_gen != 0
                    || self.hbm_lo != 0
                    || self.hbm_hi != 0
                    || self.count != 0
                    || self.crc32 != 0
                    || self.mon_row != 0
                    || self.mon_sm_lbw != 0
                    || self.trig_sob_base != 0
                    || self.waiter_packed != 0
                {
                    return Err(Fault::Packet);
                }
                Ok(())
            }
            PROG_OP_ABORT => {
                if self.prog_id != 0
                    || self.prog_gen != 0
                    || self.hbm_lo != 0
                    || self.hbm_hi != 0
                    || self.count != 0
                    || self.crc32 != 0
                    || self.mon_row != 0
                    || self.mon_sm_lbw != 0
                    || self.trig_sob_base != 0
                    || self.waiter_packed != 0
                {
                    return Err(Fault::Packet);
                }
                Ok(())
            }
            PROG_OP_REBIND_QPN => {
                if self.prog_id != 0
                    || !(1..=65535).contains(&self.prog_gen)
                    || self.hbm_lo != 0
                    || self.hbm_hi != 0
                    || self.count != 0
                    || self.crc32 != 0
                    || self.mon_row != 0
                    || self.mon_sm_lbw != 0
                    || self.trig_sob_base != 0
                    || self.waiter_packed != 0
                {
                    return Err(Fault::Packet);
                }
                Ok(())
            }
            _ => Err(Fault::Packet),
        }
    }
}

impl Ctrl {
    /// Verify `nic-up` `G2CF_NET_WTD=1 G2CF_NET_WTD_PROG=1` READY control header after bind.
    pub fn wtd_prog_ready(&self, owner: &Owner, mode: u32, ack: u32) -> bool {
        let mut expected = *self;
        expected.caps &= !(CAP_WTD | CAP_WTD_PROG);
        self.caps == super::caps(NIC_UP) | CAP_WTD | CAP_WTD_PROG
            && self.state == READY
            && expected.ready(owner, mode, ack)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::{ABI, wtd::*};

    fn sample_owner_lease() -> (Owner, WtdLease) {
        let hw_port = 19u32;
        let owner = Owner {
            cookie: 71,
            role: NIC_UP,
            arc: 45 + hw_port,
            rank: 0,
            engines: 1,
            queue_mask: 3,
            up_ports: 1 << hw_port,
            out_ports: 0,
            slot: hw_port,
            qpn: 55,
            comm: 0,
            peer: 2,
            pool_lo: HBM_SAFE_MIN_LO,
            pool_hi: 0x1001_6000,
            pool_bytes: 16 << 20,
            sob_lbw: PROG_TRIG_LANE0_LBW, // SM2 792..=831 (40 SOBs, disjoint from 768..=791)
            sob_count: 40,
            ..Owner::default()
        };
        let lease = WtdLease {
            magic: WTD_MAGIC,
            abi: ABI,
            cookie: 71,
            local_ack_sob: local_ack_sob_for_port(hw_port),
            remote_pool_lo: 0x1000_0000,
            remote_pool_hi: 0x1001_6000,
            remote_pool_bytes: 16 << 20,
            remote_sob_lbw: PROG_ARR0_LBW,
            remote_sob_count: 2,
            peer_module: 2,
            peer_port: 19,
            wq_size: 64,
            timeout_polls: 1000,
            local_sram_lo: SRAM_BASE_LO,
            local_sram_bytes: 0x10_0000,
            remote_sram_lo: SRAM_BASE_LO + 0x20_0000,
            remote_sram_bytes: 0x10_0000,
            reserved: [0; 15],
        };
        assert!(lease.validate(&owner).is_ok());
        (owner, lease)
    }

    #[test]
    fn crc32c_matches_standard_check_value() {
        // Standard Castagnoli CRC-32C of ASCII "123456789" (little-endian byte stream).
        let bytes = b"123456789";
        let mut crc = 0xffff_ffffu32;
        for &b in bytes {
            let n0 = ((crc ^ u32::from(b)) & 0xf) as usize;
            crc = CRC32C_TAB[n0] ^ (crc >> 4);
            let n1 = ((crc ^ (u32::from(b) >> 4)) & 0xf) as usize;
            crc = CRC32C_TAB[n1] ^ (crc >> 4);
        }
        assert_eq!(crc ^ 0xffff_ffff, 0xe306_9283);
        assert_eq!(crc32c_descs(&[]), 0);
    }

    #[test]
    fn seq_and_marker_wrap_cleanly() {
        assert_eq!(next_seq(0), 1);
        assert_eq!(next_seq(u32::MAX - 1), u32::MAX);
        assert_eq!(next_seq(u32::MAX), 1);

        assert_eq!(next_marker(0), 1);
        assert_eq!(next_marker(0x7fff_ffff), 1);
        assert_eq!(next_marker(WTD_PROBE - 1), WTD_PROBE + 1);
        assert!(!marker_valid(0));
        assert!(!marker_valid(WTD_PROBE));
        assert!(!marker_valid(super::super::sm2::SOB_ADD_ONE));
        assert!(marker_valid(1));
        assert!(marker_valid(0x7fff_ffff));
    }

    #[test]
    fn slot_programs_exact_lengths_and_validation() {
        let (owner, lease) = sample_owner_lease();
        let mon_row = NET_MON_BASE + owner.slot;
        let local_hbm = 0x1001_6000_0000_0000 | u64::from(HBM_SAFE_MIN_LO + 0x1000);
        let remote_hbm = 0x1001_6000_1000_2000;

        // Fenced wire WRITE -> exact 32 words = 128 B
        let d_wire = WtdDesc::write_linear(
            0,
            local_hbm,
            remote_hbm,
            4096,
            WTD_FLAG_ACKREQ | WTD_FLAG_LOCAL_SOB | WTD_FLAG_REMOTE_SOB | WTD_FLAG_WAIT_FENCE,
            PROG_ARR0_LBW,
            super::super::sm2::SOB_ADD_ONE,
            0,
            1,
            0,
        );
        let (q, n) = d_wire
            .slot_program(
                &owner,
                &lease,
                mon_row,
                PROG_TRIG_LANE0_LBW,
                55,
                7,
                3,
                42,
            )
            .unwrap();
        assert_eq!(n, PROG_FENCED_WRITE_WORDS);
        assert_eq!(q[2], SM2_MON_ARM_BASE_LBW + mon_row * 4);
        assert_eq!(q[4], 0xc001_0001);
        assert_eq!(q[28], 42);
        assert_eq!(q[30], 0xfca0_0000 + PROG_MARKERS + 3 * 4);

        // Fenced LOCAL_SIGNAL -> exact 14 words = 56 B, zero QPC writes
        let d_local = WtdDesc::local_signal(
            1,
            PROG_ARR1_LBW,
            super::super::sm2::SOB_ADD_ONE,
            true,
            1,
            1,
        );
        let (ql, nl) = d_local
            .slot_program(
                &owner,
                &lease,
                mon_row,
                PROG_TRIG_LANE0_LBW,
                55,
                0,
                5,
                99,
            )
            .unwrap();
        assert_eq!(nl, PROG_FENCED_LOCAL_WORDS);
        assert_eq!(ql[6], super::super::sm2::SOB_ADD_ONE);
        assert_eq!(ql[8], PROG_ARR1_LBW);
        assert_eq!(ql[10], 99);
        assert_eq!(ql[12], 0xfca0_0000 + PROG_MARKERS + 5 * 4);

        // Refusals: non-MME0 waiter, wrong monitor row, non-monotonic exchange_idx, SRAM+reduction
        let bad_waiter = ProgCmd::register(
            1,
            0,
            PROG_HBM_SHARED_BASE,
            1,
            crc32c_descs(&[d_wire]),
            mon_row,
            PROG_TRIG_LANE0_LBW,
            pack_waiter(WAITER_TPC as u8, 0),
        );
        assert_eq!(
            bad_waiter.validate(&owner, &lease, 55, 1),
            Err(Fault::Unsupported)
        );
        let bad_mon = ProgCmd::register(
            1,
            0,
            PROG_HBM_SHARED_BASE,
            1,
            crc32c_descs(&[d_wire]),
            mon_row - 1,
            PROG_TRIG_LANE0_LBW,
            0,
        );
        assert_eq!(bad_mon.validate(&owner, &lease, 55, 1), Err(Fault::Sob));
        assert_eq!(
            d_wire.validate(&owner, &lease, PROG_TRIG_LANE0_LBW, Some(0)),
            Err(Fault::Packet)
        );
        let sram_va = (u64::from(SRAM_HI) << 32) | u64::from(SRAM_BASE_LO + 0x1000);
        let bad_sram_red = WtdDesc::write_linear(
            0,
            sram_va,
            remote_hbm,
            64,
            WTD_FLAG_REMOTE_SOB,
            PROG_ARR0_LBW,
            super::super::sm2::SOB_ADD_ONE,
            0,
            0,
            RED_BF16_ADD,
        );
        assert_eq!(
            bad_sram_red.validate(&owner, &lease, PROG_TRIG_LANE0_LBW, None),
            Err(Fault::Unsupported)
        );
    }

    #[test]
    fn ackreq_cadence_local_sob_cap_and_fault_marker_drain_checks() {
        let (owner, mut lease) = sample_owner_lease();
        lease.wq_size = 16; // max_gap = 8
        let local_hbm = 0x1001_6000_0000_0000 | u64::from(HBM_SAFE_MIN_LO + 0x1000);
        let remote_hbm = 0x1001_6000_1000_2000;
        let mk_wire = |idx: u32, flags: u32| {
            WtdDesc::write_linear(
                idx,
                local_hbm,
                remote_hbm,
                64,
                flags | WTD_FLAG_REMOTE_SOB,
                if idx & 1 == 0 {
                    PROG_ARR0_LBW
                } else {
                    PROG_ARR1_LBW
                },
                super::super::sm2::SOB_ADD_ONE,
                0,
                0,
                0,
            )
        };

        // Exact boundary: 8 non-ACKREQ + 1 final ACKREQ PASSES.
        let mut ok_gap = [mk_wire(0, 0); 9];
        for (i, d) in ok_gap.iter_mut().enumerate() {
            *d = mk_wire(i as u32, if i == 8 { WTD_FLAG_ACKREQ } else { 0 });
        }
        validate_desc_table(&owner, &lease, PROG_TRIG_LANE0_LBW, &ok_gap).unwrap();

        // 9 non-ACKREQ + 1 ACKREQ FAILS Fault::Packet.
        let mut bad_gap = [mk_wire(0, 0); 10];
        for (i, d) in bad_gap.iter_mut().enumerate() {
            *d = mk_wire(i as u32, if i == 9 { WTD_FLAG_ACKREQ } else { 0 });
        }
        assert_eq!(
            validate_desc_table(&owner, &lease, PROG_TRIG_LANE0_LBW, &bad_gap),
            Err(Fault::Packet)
        );

        // Missing ACKREQ on final wire send FAILS Fault::Packet.
        let no_last_ack = [mk_wire(0, WTD_FLAG_ACKREQ), mk_wire(1, 0)];
        assert_eq!(
            validate_desc_table(&owner, &lease, PROG_TRIG_LANE0_LBW, &no_last_ack),
            Err(Fault::Packet)
        );

        // LOCAL_SIGNAL entries are exempt from ACKREQ cadence.
        let local_10: [WtdDesc; 10] = core::array::from_fn(|i| {
            WtdDesc::local_signal(
                i as u32,
                PROG_ARR0_LBW,
                super::super::sm2::SOB_ADD_ONE,
                true,
                (i % 3) as u32,
                1,
            )
        });
        validate_desc_table(&owner, &lease, PROG_TRIG_LANE0_LBW, &local_10).unwrap();

        // LOCAL_SOB cap: 64 PASSES, 65 FAILS Fault::Sob.
        let ok_64: [WtdDesc; 64] = core::array::from_fn(|i| {
            mk_wire(i as u32, WTD_FLAG_ACKREQ | WTD_FLAG_LOCAL_SOB)
        });
        validate_desc_table(&owner, &lease, PROG_TRIG_LANE0_LBW, &ok_64).unwrap();
        let bad_65: [WtdDesc; 65] = core::array::from_fn(|i| {
            mk_wire(i as u32, WTD_FLAG_ACKREQ | WTD_FLAG_LOCAL_SOB)
        });
        assert_eq!(
            validate_desc_table(&owner, &lease, PROG_TRIG_LANE0_LBW, &bad_65),
            Err(Fault::Sob)
        );

        // Point C exact post-fault marker drain verification (including wrap across 0x7fffffff -> 1).
        let mon_row = NET_MON_BASE + owner.slot;
        let last_m = 0x7fff_fffe;
        let tok0 = next_marker(last_m); // 0x7fff_ffff
        let tok1 = next_marker(tok0); // 1 (wrapped!)
        let mut ring = [[0u32; PROG_FENCED_WRITE_WORDS]; 8];
        let d0 = WtdDesc::local_signal(0, PROG_ARR0_LBW, super::super::sm2::SOB_ADD_ONE, true, 0, 1);
        let d1 = WtdDesc::local_signal(1, PROG_ARR1_LBW, super::super::sm2::SOB_ADD_ONE, true, 1, 1);
        ring[0] = d0
            .slot_program(&owner, &lease, mon_row, PROG_TRIG_LANE0_LBW, 55, 0, 0, tok0)
            .unwrap()
            .0;
        ring[1] = d1
            .slot_program(&owner, &lease, mon_row, PROG_TRIG_LANE0_LBW, 55, 0, 1, tok1)
            .unwrap()
            .0;
        // Old retired token in slot 2 (not newer than last_m) must not be required.
        ring[2] = d0
            .slot_program(&owner, &lease, mon_row, PROG_TRIG_LANE0_LBW, 55, 0, 2, last_m)
            .unwrap()
            .0;

        // Only slot 0 drained (slot 1 missing) -> NOT drained!
        assert!(!verify_fault_markers_drained(&ring, &[tok0, 0, 0, 0, 0, 0, 0, 0], last_m));
        // Wrong token in slot 1 -> NOT drained!
        assert!(!verify_fault_markers_drained(&ring, &[tok0, tok0, 0, 0, 0, 0, 0, 0], last_m));
        // Both newer slots have exact tokens -> DRAINED!
        assert!(verify_fault_markers_drained(&ring, &[tok0, tok1, 0, 0, 0, 0, 0, 0], last_m));
    }
}
