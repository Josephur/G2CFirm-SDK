//! `#![no_std]` mirror of the Gaudi 2 scale-up NIC WTD transport ABI.
//!
//! Covers linear RDMA WRITE (HBM or optional 48 MiB on-die SRAM), optional
//! in-flight NIC hardware reduction (BF16/FP32/INT8/FP16), local ACK SOB,
//! remote SM SOB completion, optional mid-step `CP_FENCE3` pre-wait, and
//! in-session `REBIND_QPN` error recovery.

use super::{ABI, Ctrl, MAX_PORTS, MAX_PULSES, NIC_UP, Owner, READY, is_sob};
use crate::ProtoError;
use core::mem::{offset_of, size_of};

pub const CAP_WTD: u32 = 0x40;
pub const CAP_WTD_QPROBE: u32 = 0x80;
pub const WTD_CTRL: u32 = 0x3080;
pub const WTD_CMD: u32 = 0x30c0;
pub const WTD_LEASE: u32 = 0x3180;
pub const WTD_QMAN: u32 = 0x3e00;
pub const WTD_LOCAL_SLOT: u32 = 0x3e80;
pub const WTD_QPROBE_QMAN: u32 = 0x4000;
pub const WTD_MAGIC: u32 = 0x3144_5457;
pub const WTD_PROBE: u32 = 0x3150_5457;
pub const WTD_MAX_TIMEOUT: u32 = 0x4000_0000;
/// Exclude the first 128 MiB of user HBM VA space on both cards.
pub const HBM_SAFE_MIN_LO: u32 = 0x0800_0000;
pub const SRAM_HI: u32 = 0x1000_ffff;
pub const SRAM_BASE_LO: u32 = 0xfd00_0000;
pub const SRAM_END_LO: u32 = 0xffff_f800;

pub const WTD_OP_WRITE: u32 = 1;
pub const WTD_OP_REBIND_QPN: u32 = 2;
pub const WTD_OP_QPROBE_DCCM: u32 = 3;
pub const WTD_OP_QPROBE_HBM: u32 = 4;

pub const WTD_QPROBE_MAX_STEPS: u32 = 64;
pub const WTD_QPROBE_MAX_HBM_BYTES: u32 = 262_144;
pub const WTD_QPROBE_MON_BASE: u32 = 640;
pub const WTD_QPROBE_MON_COUNT: u32 = 24;
pub const WTD_QPROBE_SM2_BASE: u32 = 0xfc50_0000;
pub const WTD_QPROBE_SM2_MON_ARM: u32 = 0xfc50_e000;
pub const WTD_QPROBE_MAX_DCCM_WORDS: usize = WTD_QPROBE_MAX_STEPS as usize * 10 + 4;

pub const WTD_FLAG_ACKREQ: u32 = 0x01;
pub const WTD_FLAG_LOCAL_SOB: u32 = 0x02;
pub const WTD_FLAG_REMOTE_SOB: u32 = 0x04;
pub const WTD_FLAG_WAIT_FENCE: u32 = 0x08;

/// Gaudi 2 NIC in-flight reduction opcodes (Tier B `hl-thunk-open` `gaudi2_nic.h`).
pub const RED_ENABLE: u32 = 0x001;
pub const RED_DT_BF16: u32 = 0x6 << 1;
pub const RED_DT_FP32: u32 = 0x7 << 1;
pub const RED_OP_ADD: u32 = 0x0 << 5;
pub const RED_BF16_ADD: u32 = RED_ENABLE | RED_DT_BF16 | RED_OP_ADD;
pub const RED_FP32_ADD: u32 = RED_ENABLE | RED_DT_FP32 | RED_OP_ADD;

pub const WTD_PROBE_WORDS: usize = 8;
pub const WTD_WRITE_WORDS: usize = 26;
pub const WTD_FENCED_WORDS: usize = 28;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Default)]
#[repr(C)]
pub struct WtdLease {
    pub magic: u32,
    pub abi: u32,
    pub cookie: u32,
    pub local_ack_sob: u32,
    pub remote_pool_lo: u32,
    pub remote_pool_hi: u32,
    pub remote_pool_bytes: u32,
    pub remote_sob_lbw: u32,
    pub remote_sob_count: u32,
    pub peer_module: u32,
    pub peer_port: u32,
    pub wq_size: u32,
    pub timeout_polls: u32,
    pub local_sram_lo: u32,
    pub local_sram_bytes: u32,
    pub remote_sram_lo: u32,
    pub remote_sram_bytes: u32,
    pub reserved: [u32; 15],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Default)]
#[repr(C)]
pub struct WtdCmd {
    pub seq: u32,
    pub op: u32,
    pub flags: u32,
    pub qpn: u32,
    pub bytes: u32,
    pub local_lo: u32,
    pub local_hi: u32,
    pub remote_lo: u32,
    pub remote_hi: u32,
    pub remote_sob_lbw: u32,
    pub remote_sob_data: u32,
    pub tag: u32,
    pub reduction: u32,
    pub reserved: [u32; 3],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Default)]
#[repr(C)]
pub struct WtdCtrl {
    pub arm: u32,
    pub issued: u32,
    pub complete: u32,
    pub active_qpn: u32,
    pub wqe_index: u32,
    pub pulses: u32,
    pub rebinds: u32,
    pub last_marker: u32,
    pub local_ack_sob: u32,
    pub wait_polls: u32,
    pub reserved: [u32; 6],
}

const _: () = {
    assert!(size_of::<WtdLease>() == 128);
    assert!(offset_of!(WtdLease, local_ack_sob) == 12);
    assert!(offset_of!(WtdLease, remote_pool_lo) == 16);
    assert!(offset_of!(WtdLease, remote_sob_lbw) == 28);
    assert!(offset_of!(WtdLease, timeout_polls) == 48);
    assert!(offset_of!(WtdLease, local_sram_lo) == 52);
    assert!(offset_of!(WtdLease, remote_sram_lo) == 60);
    assert!(size_of::<WtdCmd>() == 64);
    assert!(offset_of!(WtdCmd, bytes) == 16);
    assert!(offset_of!(WtdCmd, remote_sob_lbw) == 36);
    assert!(offset_of!(WtdCmd, reduction) == 48);
    assert!(size_of::<WtdCtrl>() == 64);
    assert!(offset_of!(WtdCtrl, arm) == 0);
    assert!(offset_of!(WtdCtrl, complete) == 8);
    assert!(offset_of!(WtdCtrl, active_qpn) == 12);
    assert!(offset_of!(WtdCtrl, pulses) == 20);
};

/// Hardware `WQE.wqe_index` wrap mask for a power-of-2 `wq_size` (`16..=32768`).
///
/// Tier B `gaudi2_cn.c:2948` (`REQ_QPC_SET_LAST_IDX(in->wq_size - 1)`) and
/// `gaudi2_en.c:474-485` (`pi = (pi + 1) & (count - 1); CFG_SQ_WQE_INDEX(wqe, pi & 0xff)`):
/// hardware `execution_index` wraps modulo `wq_size`, and its low 8 bits are compared
/// against the 8-bit `WQE.wqe_index` field (`min(wq_size, 256) - 1`).
pub const fn wqe_index_mask(wq_size: u32) -> u32 {
    if wq_size < 256 {
        wq_size.saturating_sub(1)
    } else {
        255
    }
}

pub fn safe_hbm_pool(lo: u32, hi: u32, bytes: u32) -> bool {
    if bytes == 0 || (lo | bytes) & 15 != 0 {
        return false;
    }
    let (end_lo, carry) = lo.overflowing_add(bytes - 1);
    let end_hi = hi.wrapping_add(u32::from(carry));
    let _ = end_lo;
    if hi >> 8 != 0x100160 || end_hi >> 8 != 0x100160 {
        return false;
    }
    !(hi == 0x10016000 && lo < HBM_SAFE_MIN_LO)
}

pub fn safe_sram_pool(lo: u32, bytes: u32) -> bool {
    if lo == 0 && bytes == 0 {
        return true;
    }
    bytes != 0
        && (lo | bytes) & 15 == 0
        && (SRAM_BASE_LO..=SRAM_END_LO).contains(&lo)
        && bytes <= SRAM_END_LO - lo
}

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

pub fn reduction_ok(red: u32, lo: u32, rlo: u32, bytes: u32) -> bool {
    if red == 0 {
        return true;
    }
    if red & !0x1ff != 0 || red & RED_ENABLE == 0 {
        return false;
    }
    let align = match (red >> 1) & 15 {
        0 | 3 => 0u32,
        1 | 4 | 6 | 8 | 12 | 13 => 1u32,
        2 | 5 | 7 => 3u32,
        _ => return false,
    };
    (lo | rlo | bytes) & align == 0
}

impl WtdLease {
    pub fn validate(&self, owner: &Owner) -> Result<(), ProtoError> {
        owner.validate()?;
        let valid = self.magic == WTD_MAGIC
            && self.abi == ABI
            && self.cookie == owner.cookie
            && owner.role == NIC_UP
            && self.reserved == [0; 15]
            && safe_hbm_pool(owner.pool_lo, owner.pool_hi, owner.pool_bytes)
            && safe_hbm_pool(
                self.remote_pool_lo,
                self.remote_pool_hi,
                self.remote_pool_bytes,
            )
            && safe_sram_pool(self.local_sram_lo, self.local_sram_bytes)
            && safe_sram_pool(self.remote_sram_lo, self.remote_sram_bytes)
            && is_sob(self.local_ack_sob)
            && !owner.contains_sob(self.local_ack_sob)
            && is_sob(self.remote_sob_lbw)
            && self.remote_sob_count != 0
            && self.remote_sob_count <= 8192 - ((self.remote_sob_lbw >> 2) & 8191)
            && self.peer_module == owner.peer
            && (self.peer_port as usize) < MAX_PORTS
            && self.wq_size.is_power_of_two()
            && (16..=32768).contains(&self.wq_size)
            && (1..=WTD_MAX_TIMEOUT).contains(&self.timeout_polls);
        valid.then_some(()).ok_or(ProtoError::OutOfRange)
    }

    pub fn probe_program(&self, owner: &Owner) -> Result<[u32; WTD_PROBE_WORDS], ProtoError> {
        self.validate(owner)?;
        Ok([
            super::sm2::SOB_ADD_ONE,
            0xa300_0000,
            self.local_ack_sob,
            0x1000_007f,
            WTD_PROBE,
            0xa300_0000,
            0xfca0_0000 + WTD_LOCAL_SLOT,
            0x1000_007f,
        ])
    }
}

impl WtdCmd {
    #[allow(clippy::too_many_arguments)]
    pub fn write_linear(
        seq: u32,
        qpn: u32,
        local_addr: u64,
        remote_addr: u64,
        bytes: u32,
        flags: u32,
        remote_sob_lbw: u32,
        remote_sob_data: u32,
        reduction: u32,
    ) -> Self {
        Self {
            seq,
            op: WTD_OP_WRITE,
            flags,
            qpn,
            bytes,
            local_lo: local_addr as u32,
            local_hi: (local_addr >> 32) as u32,
            remote_lo: remote_addr as u32,
            remote_hi: (remote_addr >> 32) as u32,
            remote_sob_lbw,
            remote_sob_data,
            tag: 0,
            reduction,
            reserved: [0; 3],
        }
    }

    pub fn rebind_qpn(seq: u32, new_qpn: u32) -> Self {
        Self {
            seq,
            op: WTD_OP_REBIND_QPN,
            qpn: new_qpn,
            ..Self::default()
        }
    }

    /// Zero-wire-traffic Q1 DCCM self-arming monitor + fence + SOB chain command.
    pub fn qprobe_dccm(
        seq: u32,
        qpn: u32,
        steps: u32,
        wait_sob_lbw: u32,
        mon_row: u32,
        out_sob_lbw: u32,
    ) -> Self {
        Self {
            seq,
            op: WTD_OP_QPROBE_DCCM,
            qpn,
            bytes: steps,
            remote_lo: wait_sob_lbw,
            remote_hi: mon_row,
            remote_sob_lbw: out_sob_lbw,
            ..Self::default()
        }
    }

    /// Zero-wire-traffic Q2 `CQ4` HBM program fetch command.
    pub fn qprobe_hbm(seq: u32, qpn: u32, hbm_va: u64, bytes: u32) -> Self {
        Self {
            seq,
            op: WTD_OP_QPROBE_HBM,
            qpn,
            bytes,
            local_lo: hbm_va as u32,
            local_hi: (hbm_va >> 32) as u32,
            ..Self::default()
        }
    }

    /// Validate a `G2CF_NET_WTD_QPROBE=1` command (`WRITE`, `REBIND_QPN`,
    /// `QPROBE_DCCM`, or `QPROBE_HBM`).
    pub fn validate_qprobe(
        &self,
        owner: &Owner,
        lease: &WtdLease,
        active_qpn: u32,
        expected_seq: u32,
    ) -> Result<(), ProtoError> {
        lease.validate(owner)?;
        if expected_seq == 0
            || expected_seq > MAX_PULSES
            || self.seq != expected_seq
            || !(1..=65535).contains(&active_qpn)
            || self.reserved != [0; 3]
        {
            return Err(ProtoError::OutOfRange);
        }
        if self.op == WTD_OP_QPROBE_DCCM {
            let wait_sob = self.remote_lo;
            let mon_row = self.remote_hi;
            let out_sob = self.remote_sob_lbw;
            let ok = self.flags == 0
                && self.qpn == active_qpn
                && (1..=WTD_QPROBE_MAX_STEPS).contains(&self.bytes)
                && self.local_lo == 0
                && self.local_hi == 0
                && self.remote_sob_data == 0
                && self.tag == 0
                && self.reduction == 0
                && wait_sob != out_sob
                && has_sob(owner.sob_lbw, owner.sob_count, wait_sob)
                && has_sob(owner.sob_lbw, owner.sob_count, out_sob)
                && wait_sob >= WTD_QPROBE_SM2_BASE
                && wait_sob - WTD_QPROBE_SM2_BASE < 2048 * 4
                && out_sob >= WTD_QPROBE_SM2_BASE
                && out_sob - WTD_QPROBE_SM2_BASE < 2048 * 4
                && (WTD_QPROBE_MON_BASE..WTD_QPROBE_MON_BASE + WTD_QPROBE_MON_COUNT)
                    .contains(&mon_row);
            return ok.then_some(()).ok_or(ProtoError::OutOfRange);
        }
        if self.op == WTD_OP_QPROBE_HBM {
            let ok = self.flags == 0
                && self.qpn == active_qpn
                && (32..=WTD_QPROBE_MAX_HBM_BYTES).contains(&self.bytes)
                && (self.bytes | self.local_lo) & 7 == 0
                && span_ok(
                    owner.pool_lo,
                    owner.pool_hi,
                    owner.pool_bytes,
                    self.local_lo,
                    self.local_hi,
                    self.bytes,
                )
                && self.remote_lo == 0
                && self.remote_hi == 0
                && self.remote_sob_lbw == 0
                && self.remote_sob_data == 0
                && self.tag == 0
                && self.reduction == 0;
            return ok.then_some(()).ok_or(ProtoError::OutOfRange);
        }
        self.validate(owner, lease, active_qpn, expected_seq)
    }

    /// Encode the exact audited NIC QMAN DCCM program for `WTD_OP_QPROBE_DCCM`
    /// (`steps * 10 + 4` dwords).
    pub fn qprobe_dccm_program(
        &self,
        owner: &Owner,
        lease: &WtdLease,
        active_qpn: u32,
        marker: u32,
        out: &mut [u32],
    ) -> Result<usize, ProtoError> {
        self.validate_qprobe(owner, lease, active_qpn, self.seq)?;
        if self.op != WTD_OP_QPROBE_DCCM || marker == 0 || marker > MAX_PULSES {
            return Err(ProtoError::OutOfRange);
        }
        let steps = self.bytes as usize;
        let need = steps * 10 + 4;
        if out.len() < need {
            return Err(ProtoError::OutOfRange);
        }
        let wait_sob = self.remote_lo;
        let mon_row = self.remote_hi;
        let out_sob = self.remote_sob_lbw;
        let wait_id = (wait_sob - WTD_QPROBE_SM2_BASE) >> 2;
        let mask = 0xff ^ (1u32 << (wait_id & 7));
        let arm_base = ((wait_id >> 3) & 0xff) | (mask << 8);
        let mon_arm_lo = WTD_QPROBE_SM2_MON_ARM + (mon_row << 2);

        let mut at = 0usize;
        for s in 0..steps {
            out[at] = arm_base | (((s as u32) + 1) << 17);
            out[at + 1] = 0x8300_0000;
            out[at + 2] = mon_arm_lo;
            out[at + 3] = 0x1000_007f;
            out[at + 4] = 0xc001_0001;
            out[at + 5] = 0x8800_0000;
            out[at + 6] = super::sm2::SOB_ADD_ONE;
            out[at + 7] = 0xa300_0000;
            out[at + 8] = out_sob;
            out[at + 9] = 0x1000_007f;
            at += 10;
        }
        out[at] = marker;
        out[at + 1] = 0xa300_0000;
        out[at + 2] = 0xfca0_0000 + WTD_LOCAL_SLOT;
        out[at + 3] = 0x1000_007f;
        Ok(at + 4)
    }

    pub fn validate(
        &self,
        owner: &Owner,
        lease: &WtdLease,
        active_qpn: u32,
        expected_seq: u32,
    ) -> Result<(), ProtoError> {
        lease.validate(owner)?;
        if expected_seq == 0
            || expected_seq > MAX_PULSES
            || self.seq != expected_seq
            || !(1..=65535).contains(&active_qpn)
            || self.reserved != [0; 3]
        {
            return Err(ProtoError::OutOfRange);
        }
        if self.op == WTD_OP_REBIND_QPN {
            let ok = self.flags == 0
                && (1..=65535).contains(&self.qpn)
                && self.bytes == 0
                && self.local_lo == 0
                && self.local_hi == 0
                && self.remote_lo == 0
                && self.remote_hi == 0
                && self.remote_sob_lbw == 0
                && self.remote_sob_data == 0
                && self.tag == 0
                && self.reduction == 0;
            return ok.then_some(()).ok_or(ProtoError::OutOfRange);
        }
        if self.op != WTD_OP_WRITE
            || self.flags & !0x0f != 0
            || self.qpn != active_qpn
            || self.bytes == 0
        {
            return Err(ProtoError::OutOfRange);
        }
        if self.flags & WTD_FLAG_LOCAL_SOB != 0 && self.flags & WTD_FLAG_ACKREQ == 0 {
            return Err(ProtoError::OutOfRange);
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
        ) || !reduction_ok(self.reduction, self.local_lo, self.remote_lo, self.bytes)
        {
            return Err(ProtoError::OutOfRange);
        }
        if self.flags & WTD_FLAG_REMOTE_SOB != 0 {
            if !has_sob(
                lease.remote_sob_lbw,
                lease.remote_sob_count,
                self.remote_sob_lbw,
            ) || (self.remote_sob_data & 0x7fff) == 0
                || (self.remote_sob_data & 0x7fff_8000) != 0
                || self.tag != 0
            {
                return Err(ProtoError::OutOfRange);
            }
        } else if self.remote_sob_lbw != 0 || self.remote_sob_data != 0 {
            return Err(ProtoError::OutOfRange);
        }
        Ok(())
    }

    /// Encode the exact audited NIC QMAN ARC_CQ linear WTD program (26 or 28 dwords).
    pub fn write_program(
        &self,
        owner: &Owner,
        lease: &WtdLease,
        active_qpn: u32,
        wqe_idx: u32,
        marker: u32,
    ) -> Result<([u32; WTD_FENCED_WORDS], usize), ProtoError> {
        self.validate(owner, lease, active_qpn, self.seq)?;
        if self.op != WTD_OP_WRITE || wqe_idx > 255 || marker == 0 || marker > MAX_PULSES {
            return Err(ProtoError::OutOfRange);
        }
        let mut q = [0u32; WTD_FENCED_WORDS];
        let mut at = 0usize;
        if self.flags & WTD_FLAG_WAIT_FENCE != 0 {
            q[at] = 0xc001_0001;
            at += 1;
            q[at] = 0x8800_0000;
            at += 1;
        }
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

        q[at] = marker;
        at += 1;
        q[at] = 0xa300_0000;
        at += 1;
        q[at] = 0xfca0_0000 + WTD_LOCAL_SLOT;
        at += 1;
        q[at] = 0x1000_007f;
        at += 1;
        Ok((q, at))
    }
}

impl Ctrl {
    /// Verify `nic-up` `G2CF_NET_WTD=1` READY control header after bind.
    pub fn wtd_ready(&self, owner: &Owner, mode: u32, ack: u32) -> bool {
        let mut expected = *self;
        expected.caps &= !CAP_WTD;
        self.caps == super::caps(NIC_UP) | CAP_WTD
            && self.state == READY
            && expected.ready(owner, mode, ack)
    }
}
