// SPDX-License-Identifier: MIT OR Apache-2.0
//! V5 opt-in multi-operation autonomous scheduling, H6 LUT installation,
//! private SM2 sync configuration/clearing, and generation-protected
//! concurrent host ring streaming.
use super::{CiPolicy, GRAPH_CAPS};
use crate::{ProtoError, sched};

pub const CAP_PROGRAM: u32 = 64;
pub const PROGRAM_CAPS: u32 = GRAPH_CAPS | CAP_PROGRAM;

pub const PROGRAM: u32 = 0x3550_4f4c;
pub const H6_INSTALL: u32 = 0x3536_484c;
pub const SYNC_CONFIG: u32 = 0x3543_5953;
pub const SYNC_CLEAR: u32 = 0x3552_5953;

pub const HOST_STOP: u32 = 5;

pub const STREAM_OFFSET: usize = 5376;
pub const STREAM_SLOTS_OFFSET: usize = 5440;
pub const STREAM_MAGIC: u32 = 0x3552_5453;
pub const V5_TRACE_OFFSET: usize = 12288;
pub const PROG_MAGIC: u32 = 0x3550_4732;

pub const PROG_FLAG_STREAM: u32 = 1;
pub const PROG_FLAG_NO_EDMA: u32 = 2;
pub const PROG_MAX_STREAM_LIMIT: u32 = 1024;

pub const V5_MAX_MME_DESCS: usize = 64;
pub const V5_MAX_OPS: usize = 32;
pub const V5_MAX_TABLES: usize = 4;

pub const OP_MME: u32 = 1;
pub const OP_TPC: u32 = 2;
pub const OP_EDMA: u32 = 3;

pub const OP_FLAG_WAIT_TPC: u32 = 1;
pub const OP_FLAG_WAIT_MME: u32 = 2;
pub const OP_FLAG_WAIT_EDMA: u32 = 4;
pub const OP_FLAG_ROUTE_FENCE: u32 = 8;
pub const OP_FLAG_ROUTE_PUB: u32 = 8;
pub const OP_FLAG_PAGE_LINEAR: u32 = 16;
pub const OP_FLAG_PAGE_TABLE: u32 = 32;

pub const V5_ADMIT_FAULT: u32 = 32;
pub const V5_STREAM_FAULT: u32 = 33;
pub const V5_OP_WAIT_FAULT: u32 = 34;
pub const V5_ROUTE_FAULT: u32 = 35;
pub const V5_H6_FAULT: u32 = 36;

pub const H6_BYTES: u64 = 819_200;
pub const H6_READBACK_WORDS: usize = 24 * 8;
pub const H6_READBACK_BYTES: usize = H6_READBACK_WORDS * 4;

pub const V5_TRACE_WORDS: usize = 176;
pub const V5_TRACE_BYTES: usize = V5_TRACE_WORDS * 4;
pub const STREAM_HDR_WORDS: usize = 16;
pub const STREAM_SLOT_WORDS: usize = 4;
pub const PROG_PAGE_WORDS: usize = 1024;

const _: () = {
    assert!(PROGRAM_CAPS == 127);
    assert!(STREAM_OFFSET + STREAM_HDR_WORDS * 4 == STREAM_SLOTS_OFFSET);
    assert!(
        STREAM_SLOTS_OFFSET + sched::SLOTS as usize * STREAM_SLOT_WORDS * 4 <= super::STAGE_OFFSET
    );
    assert!(super::STAGE_OFFSET + 4096 <= V5_TRACE_OFFSET);
    assert!(V5_TRACE_OFFSET + V5_TRACE_BYTES <= sched::CCB_BYTES as usize);
    assert!(V5_TRACE_BYTES == 704);
    assert!(core::mem::size_of::<StreamHdr>() == 64);
    assert!(core::mem::size_of::<StreamSlot>() == 16);
    assert!(core::mem::size_of::<V5Trace>() == 704);
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V5SyncPool {
    pub sob_first: u32,
    pub sob_count: u32,
    pub mon_first: u32,
    pub mon_count: u32,
    pub monitor: u32,
    pub mme_sob: u32,
    pub tpc_sob: u32,
    pub edma_gate: u32,
    pub edma_comp: u32,
    pub tpc_receipt: u32,
    pub mme_receipt: u32,
    pub route_sob: u32,
}

impl V5SyncPool {
    pub fn sob_ids(self) -> [u32; 7] {
        [
            self.mme_sob,
            self.tpc_sob,
            self.edma_gate,
            self.edma_comp,
            self.tpc_receipt,
            self.mme_receipt,
            self.route_sob,
        ]
    }

    pub fn validate(self) -> Result<(), ProtoError> {
        if self.sob_first >= 32768
            || self.sob_count < 7
            || self.sob_count > 8192 - (self.sob_first & 8191)
            || self.mon_first >= 2048
            || self.mon_count < 3
            || self.mon_count > 2048 - self.mon_first
            || self.monitor < self.mon_first
            || self.monitor > self.mon_first + self.mon_count - 3
        {
            return Err(ProtoError::OutOfRange);
        }
        let ids = self.sob_ids();
        for (i, &id) in ids.iter().enumerate() {
            if id < self.sob_first || id - self.sob_first >= self.sob_count {
                return Err(ProtoError::OutOfRange);
            }
            if ids[..i].contains(&id) {
                return Err(ProtoError::OutOfRange);
            }
        }
        Ok(())
    }
}

/// 256-byte `LOOP_H6_INSTALL` command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct H6InstallCmd {
    pub h6_base: u64,
}

impl H6InstallCmd {
    pub fn encode(self, seq: u32) -> Result<[u32; 64], ProtoError> {
        let end = self
            .h6_base
            .checked_add(H6_BYTES)
            .ok_or(ProtoError::OutOfRange)?;
        if seq == 0
            || self.h6_base & 4095 != 0
            || self.h6_base < 0x1001_6000_0000_0000
            || end > 0x1001_6100_0000_0000
        {
            return Err(ProtoError::OutOfRange);
        }
        let mut w = [0u32; 64];
        w[0] = H6_INSTALL;
        w[1] = seq;
        w[2] = self.h6_base as u32;
        w[3] = (self.h6_base >> 32) as u32;
        w[63] = seq;
        Ok(w)
    }
}

/// 256-byte `LOOP_SYNC_CONFIG` or `LOOP_SYNC_CLEAR` command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SyncCmd {
    pub sync: V5SyncPool,
    pub expected: [u32; 7],
}

impl SyncCmd {
    pub fn encode_config(sync: V5SyncPool, seq: u32) -> Result<[u32; 64], ProtoError> {
        if seq == 0 {
            return Err(ProtoError::OutOfRange);
        }
        sync.validate()?;
        let mut w = [0u32; 64];
        w[0] = SYNC_CONFIG;
        w[1] = seq;
        Self::write_pool(&mut w, sync);
        w[63] = seq;
        Ok(w)
    }

    pub fn encode_clear(self, seq: u32) -> Result<[u32; 64], ProtoError> {
        if seq == 0 || self.expected.iter().any(|&v| v > 32767) {
            return Err(ProtoError::OutOfRange);
        }
        self.sync.validate()?;
        let mut w = [0u32; 64];
        w[0] = SYNC_CLEAR;
        w[1] = seq;
        Self::write_pool(&mut w, self.sync);
        w[14..21].copy_from_slice(&self.expected);
        w[63] = seq;
        Ok(w)
    }

    fn write_pool(w: &mut [u32; 64], s: V5SyncPool) {
        w[2..14].copy_from_slice(&[
            s.sob_first,
            s.sob_count,
            s.mon_first,
            s.mon_count,
            s.monitor,
            s.mme_sob,
            s.tpc_sob,
            s.edma_gate,
            s.edma_comp,
            s.tpc_receipt,
            s.mme_receipt,
            s.route_sob,
        ]);
    }
}

/// 32-byte MME descriptor table entry inside `ProgramPage`.
///
/// Stock and Compact recipes use a 736-byte template per engine and a
/// 24-byte update per additional WD per engine, plus one 36-byte context.
/// `ecb_offsets` packs the dynamic and per-engine static lengths (low and
/// high halves, in 256-byte chunks). Bits 15 and 14 of `ecb_flags` identify
/// single-chunk dynamic and static lists respectively. The caller must keep
/// the checked ECB and QMAN packets immutable throughout execution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MmeDesc {
    pub prog_lo: u32,
    pub ctx_lo: u32,
    pub dyn_lo: u32,
    pub ecb_offsets: u32,
    pub ecb_flags: u32,
    pub so_set_id: u32,
    pub wd_count: u32,
}

impl MmeDesc {
    /// Stock single-page 1-WD MME descriptor matching V3/V4's `push_mme`.
    pub const fn single_page(page_lo: u32) -> Self {
        Self {
            prog_lo: page_lo,
            ctx_lo: page_lo + 2048,
            dyn_lo: page_lo + 2304,
            ecb_offsets: 0x0001_0001,
            ecb_flags: 0xc000,
            so_set_id: 0,
            wd_count: 1,
        }
    }

    fn validate(self, cmd: ProgramCmd, flag: u32) -> Result<(), ProtoError> {
        let wds = self.wd_count;
        if self.so_set_id >= 16 || !(1..=sched::SLOTS).contains(&wds) {
            return Err(ProtoError::OutOfRange);
        }
        // Train::routed has four dynamic header words, one word per WD,
        // and two static words per WD plus LIST_SIZE, padding and SWITCH.
        let dynamic = self.ecb_offsets & 0xffff;
        let per_engine = self.ecb_offsets >> 16;
        let min_static = 1 + u32::from(wds > 31) + u32::from(wds > 62);
        let flags = (u32::from(dynamic == 1) << 15) | (u32::from(per_engine == 1) << 14);
        if dynamic < (4 + wds).div_ceil(64) || per_engine < min_static || self.ecb_flags != flags {
            return Err(ProtoError::OutOfRange);
        }
        // Both counts are 16 bits. Even padded lists fit in u32.
        let prog = cmd.span(self.prog_lo, 2 * (736 + (wds - 1) * 24), flag)?;
        let ctx = cmd.span(self.ctx_lo, 36, flag)?;
        let ecb = cmd.span(self.dyn_lo, (dynamic + 2 * per_engine) * 256, flag)?;
        if (prog.start < ctx.end && ctx.start < prog.end)
            || (prog.start < ecb.end && ecb.start < prog.end)
            || (ctx.start < ecb.end && ecb.start < ctx.end)
        {
            return Err(ProtoError::OutOfRange);
        }
        Ok(())
    }
}

/// 16-byte step operation entry inside `ProgramPage`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepOp {
    pub kind: u32,
    pub flags: u32,
    pub desc_idx: u32,
    pub arg: u32,
}

impl StepOp {
    pub const fn mme(desc_idx: u32, flags: u32) -> Self {
        Self {
            kind: OP_MME,
            flags,
            desc_idx,
            arg: 0,
        }
    }

    pub const fn mme_table(table_idx: u32, period: u32, flags: u32) -> Self {
        Self {
            kind: OP_MME,
            flags: flags | OP_FLAG_PAGE_TABLE,
            desc_idx: table_idx,
            arg: period,
        }
    }

    pub const fn tpc(ecb_lo: u32, flags: u32) -> Self {
        Self {
            kind: OP_TPC,
            flags,
            desc_idx: ecb_lo,
            arg: 0,
        }
    }

    pub const fn edma(flags: u32) -> Self {
        Self {
            kind: OP_EDMA,
            flags,
            desc_idx: 0,
            arg: 0,
        }
    }
}

/// 256-byte `LOOP_PROGRAM` command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgramCmd {
    pub prog_page: u32,
    pub limit: u32,
    pub quota: u32,
    pub head: u32,
    pub flags: u32,
    pub ci_policy: CiPolicy,
    pub eos: u32,
    pub stop_off: u32,
    pub payload_off: u32,
    pub payload_stride: u32,
    pub shared_base: u64,
    pub shared_bytes: u32,
    pub sync: V5SyncPool,
    pub edma_initial: u32,
    pub edma_delta: u32,
}

impl ProgramCmd {
    pub fn shared_lo(self) -> u32 {
        self.shared_base as u32
    }

    pub fn mme_hi(self) -> u32 {
        (self.shared_base >> 32) as u32
    }

    // Called after encode() has checked region 5 and both control pages.
    fn span(self, addr: u32, bytes: u32, flag: u32) -> Result<core::ops::Range<u32>, ProtoError> {
        let end = addr.checked_add(bytes).ok_or(ProtoError::OutOfRange)?;
        let pages = (addr & !4095)..end;
        if addr & 255 != 0
            || addr < self.shared_lo()
            || end > self.shared_lo() + self.shared_bytes
            || pages.contains(&flag)
            || pages.contains(&self.prog_page)
        {
            return Err(ProtoError::OutOfRange);
        }
        Ok(addr..end)
    }

    pub fn encode(self, seq: u32, flag: u32, cursor: u32) -> Result<[u32; 64], ProtoError> {
        let stream = self.flags & PROG_FLAG_STREAM != 0;
        let max_lim = if stream {
            PROG_MAX_STREAM_LIMIT
        } else {
            sched::SLOTS
        };
        if seq == 0
            || self.flags & !(PROG_FLAG_STREAM | PROG_FLAG_NO_EDMA) != 0
            || self.limit == 0
            || self.limit > max_lim
            || self.quota == 0
            || self.quota > self.limit
            || self.head >= sched::SLOTS
            || cursor >= self.limit
            || self.stop_off > 4092
            || self.payload_off > 4092
            || self.payload_stride > 4092
            || (self.stop_off | self.payload_off | self.payload_stride) & 3 != 0
            || self.edma_initial > 32767
            || self.edma_delta == 0
            || self.edma_delta > 32767
        {
            return Err(ProtoError::OutOfRange);
        }
        if self.payload_stride != 0 {
            let span = (self.limit - 1)
                .checked_mul(self.payload_stride)
                .and_then(|v| self.payload_off.checked_add(v))
                .ok_or(ProtoError::OutOfRange)?;
            if span > 4092 {
                return Err(ProtoError::OutOfRange);
            }
            for i in 0..self.limit {
                if self.stop_off == self.payload_off + i * self.payload_stride {
                    return Err(ProtoError::OutOfRange);
                }
            }
        } else if self.stop_off == self.payload_off {
            return Err(ProtoError::OutOfRange);
        }

        let slo = self.shared_lo();
        let mhi = self.mme_hi();
        if slo & 0xf000_0fff != 0x5000_0000
            || mhi & 0xffff_ff00 != 0x1001_6000
            || (self.shared_bytes | flag | self.prog_page) & 4095 != 0
            || self.shared_bytes == 0
            || self.shared_bytes > 0x6000_0000 - slo
            || self.prog_page == flag
        {
            return Err(ProtoError::OutOfRange);
        }
        let last = slo + self.shared_bytes - 4096;
        if flag < slo || flag > last || self.prog_page < slo || self.prog_page > last {
            return Err(ProtoError::OutOfRange);
        }
        self.sync.validate()?;

        let mut w = [0u32; 64];
        w[..30].copy_from_slice(&[
            PROGRAM,
            seq,
            self.prog_page,
            self.limit,
            self.quota,
            self.head,
            cursor,
            self.flags,
            self.ci_policy as u32,
            self.eos,
            self.stop_off,
            self.payload_off,
            self.payload_stride,
            slo,
            self.shared_bytes,
            mhi,
            self.sync.sob_first,
            self.sync.sob_count,
            self.sync.mon_first,
            self.sync.mon_count,
            self.sync.mme_sob,
            self.sync.tpc_sob,
            self.sync.edma_gate,
            self.sync.edma_comp,
            self.sync.tpc_receipt,
            self.sync.mme_receipt,
            self.sync.route_sob,
            self.sync.monitor,
            self.edma_initial,
            self.edma_delta,
        ]);
        w[63] = seq;
        Ok(w)
    }
}

/// 4 KiB immutable `loop_program_page` staged in shared region-5 HBM.
#[derive(Clone, Copy, Debug)]
pub struct ProgramPage<'a> {
    pub mme: &'a [MmeDesc],
    pub ops: &'a [StepOp],
    pub tables: &'a [[u8; sched::SLOTS as usize]],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgramCounts {
    pub mme_per_step: u32,
    pub tpc_per_step: u32,
    pub edma_per_step: u32,
    pub max_wds_per_step: u32,
}

impl ProgramPage<'_> {
    pub fn validate(self, cmd: ProgramCmd, flag: u32) -> Result<ProgramCounts, ProtoError> {
        self.validate_for_seq(cmd, 1, flag)
    }

    fn validate_for_seq(
        self,
        cmd: ProgramCmd,
        seq: u32,
        flag: u32,
    ) -> Result<ProgramCounts, ProtoError> {
        cmd.encode(seq, flag, 0)?;
        if self.mme.len() > V5_MAX_MME_DESCS
            || self.ops.is_empty()
            || self.ops.len() > V5_MAX_OPS
            || self.tables.len() > V5_MAX_TABLES
        {
            return Err(ProtoError::OutOfRange);
        }
        let mut max_wd_all = 0u32;
        for d in self.mme {
            d.validate(cmd, flag)?;
            max_wd_all = max_wd_all.max(d.wd_count);
        }
        for table in self.tables {
            for &idx in table {
                if usize::from(idx) >= self.mme.len() {
                    return Err(ProtoError::OutOfRange);
                }
            }
        }

        let mut mme_n = 0u32;
        let mut tpc_n = 0u32;
        let mut edma_n = 0u32;
        let mut max_wds = 0u32;
        let mut mme_live = false;
        let mut tpc_live = false;
        let mut edma_live = false;
        let mut route_pend = false;
        let mut route_busy = false;
        let mut mme_holds_route = false;

        for op in self.ops {
            let w_tpc = op.flags & OP_FLAG_WAIT_TPC != 0;
            let w_mme = op.flags & OP_FLAG_WAIT_MME != 0;
            let w_edma = op.flags & OP_FLAG_WAIT_EDMA != 0;
            if (w_tpc && !tpc_live) || (w_mme && !mme_live) || (w_edma && !edma_live) {
                return Err(ProtoError::OutOfRange);
            }
            if w_tpc {
                tpc_live = false;
            }
            if w_mme {
                mme_live = false;
                if mme_holds_route {
                    mme_holds_route = false;
                    route_busy = false;
                }
            }
            if w_edma {
                edma_live = false;
            }

            match op.kind {
                OP_MME => {
                    if mme_live || self.mme.is_empty() || op.flags & !0x3f != 0 {
                        return Err(ProtoError::OutOfRange);
                    }
                    let lin = op.flags & OP_FLAG_PAGE_LINEAR != 0;
                    let tbl = op.flags & OP_FLAG_PAGE_TABLE != 0;
                    if lin && tbl {
                        return Err(ProtoError::OutOfRange);
                    }
                    if op.flags & OP_FLAG_ROUTE_FENCE != 0 {
                        if !route_pend {
                            return Err(ProtoError::OutOfRange);
                        }
                        route_pend = false;
                        mme_holds_route = true;
                    }
                    if tbl {
                        if op.desc_idx as usize >= self.tables.len()
                            || op.arg == 0
                            || op.arg > sched::SLOTS
                        {
                            return Err(ProtoError::OutOfRange);
                        }
                        max_wds += max_wd_all;
                    } else {
                        if op.desc_idx as usize >= self.mme.len() || op.arg != 0 {
                            return Err(ProtoError::OutOfRange);
                        }
                        max_wds += if lin {
                            max_wd_all
                        } else {
                            self.mme[op.desc_idx as usize].wd_count
                        };
                    }
                    mme_live = true;
                    mme_n += 1;
                }
                OP_TPC => {
                    if tpc_live || op.flags & !0x0f != 0 || op.arg != 0 {
                        return Err(ProtoError::OutOfRange);
                    }
                    // Mode 5 trigger uses tpc_ecb's dynamic/static pair.
                    cmd.span(op.desc_idx, 512, flag)?;
                    if op.flags & OP_FLAG_ROUTE_PUB != 0 {
                        if route_busy {
                            return Err(ProtoError::OutOfRange);
                        }
                        route_pend = true;
                        route_busy = true;
                    }
                    tpc_live = true;
                    tpc_n += 1;
                }
                OP_EDMA => {
                    if edma_live
                        || op.flags & !0x07 != 0
                        || op.desc_idx != 0
                        || op.arg != 0
                        || cmd.flags & PROG_FLAG_NO_EDMA != 0
                    {
                        return Err(ProtoError::OutOfRange);
                    }
                    edma_live = true;
                    edma_n += 1;
                }
                _ => return Err(ProtoError::OutOfRange),
            }
        }
        if route_pend || (mme_n | tpc_n | edma_n) == 0 {
            return Err(ProtoError::OutOfRange);
        }

        let lim = cmd.limit;
        if lim
            .checked_mul(max_wds)
            .is_none_or(|v| v > super::SESSION_STEPS)
            || lim
                .checked_mul(mme_n)
                .and_then(|v| v.checked_mul(4))
                .is_none_or(|v| v > 32767)
            || lim
                .checked_mul(tpc_n)
                .and_then(|v| v.checked_mul(24))
                .is_none_or(|v| v > 32767)
        {
            return Err(ProtoError::OutOfRange);
        }
        let total_edma = lim.checked_mul(edma_n).ok_or(ProtoError::OutOfRange)?;
        let edma_end = total_edma
            .checked_mul(cmd.edma_delta)
            .and_then(|v| cmd.edma_initial.checked_add(v))
            .ok_or(ProtoError::OutOfRange)?;
        if total_edma > crate::edma::STREAM_MAX_REPEAT || edma_end > 32767 {
            return Err(ProtoError::OutOfRange);
        }

        Ok(ProgramCounts {
            mme_per_step: mme_n,
            tpc_per_step: tpc_n,
            edma_per_step: edma_n,
            max_wds_per_step: max_wds,
        })
    }

    pub fn encode(
        self,
        cmd: ProgramCmd,
        seq: u32,
        flag: u32,
    ) -> Result<[u32; PROG_PAGE_WORDS], ProtoError> {
        self.validate_for_seq(cmd, seq, flag)?;
        let mut w = [0u32; PROG_PAGE_WORDS];
        w[0] = PROG_MAGIC;
        w[1] = seq;
        w[2] = self.mme.len() as u32;
        w[3] = self.ops.len() as u32;
        w[4] = self.tables.len() as u32;
        for (i, d) in self.mme.iter().enumerate() {
            let base = 16 + i * 8;
            w[base..base + 8].copy_from_slice(&[
                d.prog_lo,
                d.ctx_lo,
                d.dyn_lo,
                d.ecb_offsets,
                d.ecb_flags,
                d.so_set_id,
                d.wd_count,
                0,
            ]);
        }
        for (i, op) in self.ops.iter().enumerate() {
            let base = 528 + i * 4;
            w[base..base + 4].copy_from_slice(&[op.kind, op.flags, op.desc_idx, op.arg]);
        }
        for (t, table) in self.tables.iter().enumerate() {
            let base = 656 + t * 16;
            for (k, chunk) in table.chunks_exact(4).enumerate() {
                w[base + k] = u32::from_le_bytes(chunk.try_into().unwrap());
            }
        }
        w[1023] = seq;
        Ok(w)
    }
}

/// 64-byte concurrent streaming ring header at `host + STREAM_OFFSET`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct StreamHdr {
    pub magic: u32,
    pub seq: u32,
    pub capacity: u32,
    pub prod: u32,
    pub prod_seq: u32,
    pub cons: u32,
    pub cons_seq: u32,
    pub host_stop: u32,
    pub reserved: [u32; 8],
}

impl StreamHdr {
    pub const fn init(seq: u32) -> Self {
        Self {
            magic: STREAM_MAGIC,
            seq,
            capacity: sched::SLOTS,
            prod: 0,
            prod_seq: 0,
            cons: 0,
            cons_seq: seq,
            host_stop: 0,
            reserved: [0; 8],
        }
    }

    pub const fn to_words(self) -> [u32; STREAM_HDR_WORDS] {
        [
            self.magic,
            self.seq,
            self.capacity,
            self.prod,
            self.prod_seq,
            self.cons,
            self.cons_seq,
            self.host_stop,
            self.reserved[0],
            self.reserved[1],
            self.reserved[2],
            self.reserved[3],
            self.reserved[4],
            self.reserved[5],
            self.reserved[6],
            self.reserved[7],
        ]
    }
}

/// 16-byte generation-protected streaming slot at `host + STREAM_SLOTS_OFFSET`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct StreamSlot {
    pub token: u32,
    pub step: u32,
    pub seq: u32,
    pub tag: u32,
}

impl StreamSlot {
    pub const fn expected_tag(token: u32, step: u32, seq: u32) -> u32 {
        token ^ step ^ seq ^ STREAM_MAGIC
    }

    pub const fn is_valid(self, step: u32, seq: u32) -> bool {
        self.step == step
            && self.seq == seq
            && self.tag == Self::expected_tag(self.token, step, seq)
    }
}

/// 704-byte V5 trace record published to `host + V5_TRACE_OFFSET`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct V5Trace {
    pub begin: [u32; sched::SLOTS as usize],
    pub end: [u32; sched::SLOTS as usize],
    pub ci: [u32; super::WORKERS],
    pub total_steps: u32,
    pub total_mme: u32,
    pub total_tpc: u32,
    pub total_edma: u32,
    pub total_mme_wds: u32,
    pub mme_credits: u32,
    pub tpc_credits: u32,
    pub credit_ci: u32,
    pub steps: u32,
    pub mme_ops: u32,
    pub tpc_ops: u32,
    pub edma_ops: u32,
    pub mme_wds: u32,
    pub stream_prod: u32,
    pub stream_cons: u32,
    pub fault_op: u32,
    pub seq: u32,
    pub reserved: [u32; 5],
}

impl V5Trace {
    pub fn from_words(w: &[u32; V5_TRACE_WORDS]) -> Self {
        let mut begin = [0u32; 64];
        let mut end = [0u32; 64];
        let mut ci = [0u32; super::WORKERS];
        let mut reserved = [0u32; 5];
        begin.copy_from_slice(&w[0..64]);
        end.copy_from_slice(&w[64..128]);
        ci.copy_from_slice(&w[128..154]);
        reserved.copy_from_slice(&w[171..176]);
        Self {
            begin,
            end,
            ci,
            total_steps: w[154],
            total_mme: w[155],
            total_tpc: w[156],
            total_edma: w[157],
            total_mme_wds: w[158],
            mme_credits: w[159],
            tpc_credits: w[160],
            credit_ci: w[161],
            steps: w[162],
            mme_ops: w[163],
            tpc_ops: w[164],
            edma_ops: w[165],
            mme_wds: w[166],
            stream_prod: w[167],
            stream_cons: w[168],
            fault_op: w[169],
            seq: w[170],
            reserved,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u64 = 0x1001_6001_5000_0000;
    const FLAG: u32 = BASE as u32;
    const PROG_PAGE: u32 = FLAG + 4096;
    const TPC_ECB: u32 = FLAG + 8192;
    const MME_PAGE: u32 = FLAG + 12288;

    fn pool() -> V5SyncPool {
        V5SyncPool {
            sob_first: 16896,
            sob_count: 8,
            mon_first: 640,
            mon_count: 24,
            monitor: 640,
            mme_sob: 16896,
            tpc_sob: 16897,
            edma_gate: 16898,
            edma_comp: 16899,
            tpc_receipt: 16900,
            mme_receipt: 16901,
            route_sob: 16902,
        }
    }

    fn cmd() -> ProgramCmd {
        ProgramCmd {
            prog_page: PROG_PAGE,
            limit: 16,
            quota: 4,
            head: 3,
            flags: PROG_FLAG_STREAM,
            ci_policy: CiPolicy::Drain,
            eos: u32::MAX,
            stop_off: 0,
            payload_off: 128,
            payload_stride: 4,
            shared_base: BASE,
            shared_bytes: 8 * 4096,
            sync: pool(),
            edma_initial: 0,
            edma_delta: 1,
        }
    }

    #[test]
    fn gated_transfer_budget_counts_every_ticket() {
        let page = ProgramPage {
            mme: &[],
            ops: &[StepOp::edma(0), StepOp::edma(OP_FLAG_WAIT_EDMA)],
            tables: &[],
        };
        let c = ProgramCmd {
            limit: 512,
            payload_stride: 0,
            ..cmd()
        };
        assert_eq!(page.validate(c, FLAG).unwrap().edma_per_step, 2);
        assert!(page.validate(ProgramCmd { limit: 513, ..c }, FLAG).is_err());
    }

    fn admits(c: ProgramCmd, flag: u32, d: MmeDesc, tpc: u32) -> bool {
        let page = ProgramPage {
            mme: &[d],
            ops: &[StepOp::mme(0, 0), StepOp::tpc(tpc, 0)],
            tables: &[],
        };
        let ok = page.validate(c, flag).is_ok();
        assert_eq!(ok, page.encode(c, 2, flag).is_ok());
        ok
    }

    #[test]
    fn compact_wd_boundaries_and_exact_mme1_tail() {
        let c = cmd();
        let end = FLAG + c.shared_bytes;
        for wds in 1..=64u32 {
            // Follow Train::routed word packing independently of the validator.
            let dynamic = (4 + wds).div_ceil(64);
            let mut words = 1u32;
            for _ in 0..wds {
                if words % 64 == 63 {
                    words += 1;
                }
                words += 2;
            }
            let per_engine = (words + 1).div_ceil(64);
            let pair = 2 * (736 + 24 * (wds - 1));
            let mut d = MmeDesc {
                prog_lo: MME_PAGE,
                ctx_lo: MME_PAGE + pair.next_multiple_of(256),
                dyn_lo: end - (dynamic + 2 * per_engine) * 256,
                ecb_offsets: (per_engine << 16) | dynamic,
                ecb_flags: (if dynamic == 1 { 0x8000 } else { 0 })
                    | (if per_engine == 1 { 0x4000 } else { 0 }),
                so_set_id: 0,
                wd_count: wds,
            };
            let fits = |d| admits(c, FLAG, d, TPC_ECB);
            assert!(fits(d), "WD {wds}");
            for flag_bit in [1, 0x4000, 0x8000, 0x10000] {
                let mut bad = d;
                bad.ecb_flags ^= flag_bit;
                assert!(!fits(bad));
            }
            for (dyn_len, eng_len) in [(dynamic - 1, per_engine), (dynamic, per_engine - 1)] {
                let mut short = d;
                short.ecb_offsets = (eng_len << 16) | dyn_len;
                short.ecb_flags = (if dyn_len == 1 { 0x8000 } else { 0 })
                    | (if eng_len == 1 { 0x4000 } else { 0 });
                assert!(!fits(short), "undersized lists, WD {wds}");
            }
            d.ctx_lo -= 256;
            assert!(!fits(d), "context overlaps second program, WD {wds}");
            d.ctx_lo += 256;
            d.dyn_lo += 256;
            assert!(!fits(d), "MME1 tail outside allocation, WD {wds}");
        }
    }

    #[test]
    fn every_page_of_a_descriptor_is_owned_and_disjoint_from_controls() {
        let c = ProgramCmd {
            shared_bytes: 65536,
            ..cmd()
        };
        let end = FLAG + c.shared_bytes;
        let control = FLAG + 0xc000;
        let moved = ProgramCmd {
            prog_page: control,
            ..c
        };
        let d = MmeDesc::single_page(MME_PAGE);
        let mut padded = d;
        padded.dyn_lo = control - 4096;
        padded.ecb_offsets = 0x0001_0020;
        padded.ecb_flags = 0x4000;
        assert!(admits(c, FLAG, padded, TPC_ECB));
        assert!(!admits(c, control, padded, TPC_ECB));
        assert!(!admits(moved, FLAG, padded, TPC_ECB));
        let near = |prog_lo| MmeDesc { prog_lo, ..d };
        assert!(admits(c, FLAG, near(end - 1536), TPC_ECB));
        assert!(!admits(c, FLAG, near(end - 1280), TPC_ECB));
        assert!(!admits(moved, FLAG, near(control - 1280), TPC_ECB));
        assert!(!admits(c, FLAG, near(0xffff_ff00), TPC_ECB));
        assert!(!admits(c, FLAG, near(d.dyn_lo), TPC_ECB));
        assert!(!admits(
            c,
            FLAG,
            MmeDesc {
                ctx_lo: d.dyn_lo,
                ..d
            },
            TPC_ECB
        ));
        assert!(admits(c, FLAG, d, end - 512));
        assert!(!admits(c, FLAG, d, end - 256));
        assert!(!admits(moved, FLAG, d, control - 256));
        assert!(!admits(c, control, d, control - 256));
        for shared_bytes in [0, 1, 255, u32::MAX] {
            assert!(!admits(ProgramCmd { shared_bytes, ..c }, FLAG, d, TPC_ECB));
        }
    }

    #[test]
    fn encode_h6_sync_and_program_page_with_route_fence() {
        let h6 = H6InstallCmd {
            h6_base: 0x1001_6000_fffc_0000,
        }
        .encode(1)
        .unwrap();
        assert_eq!(
            (h6[0], h6[1], h6[2], h6[3], h6[63]),
            (H6_INSTALL, 1, 0xfffc_0000, 0x1001_6000, 1)
        );
        assert!(
            H6InstallCmd {
                h6_base: 0x1001_6000_0000_0080
            }
            .encode(1)
            .is_err()
        );

        let cfg = SyncCmd::encode_config(pool(), 2).unwrap();
        assert_eq!(
            (cfg[0], cfg[1], cfg[13], cfg[63]),
            (SYNC_CONFIG, 2, 16902, 2)
        );
        let clr = SyncCmd {
            sync: pool(),
            expected: [4, 24, 1, 1, 1, 1, 0],
        }
        .encode_clear(3)
        .unwrap();
        assert_eq!((clr[0], clr[14], clr[20], clr[63]), (SYNC_CLEAR, 4, 0, 3));

        let c = cmd();
        let cw = c.encode(4, FLAG, 0).unwrap();
        assert_eq!(
            (cw[0], cw[1], cw[2], cw[26], cw[63]),
            (PROGRAM, 4, PROG_PAGE, 16902, 4)
        );
        assert_eq!(cw[30..63], [0; 33]);

        let mme = [
            MmeDesc::single_page(MME_PAGE),
            MmeDesc {
                prog_lo: MME_PAGE + 4096,
                ctx_lo: MME_PAGE + 4096 + 2048,
                dyn_lo: MME_PAGE + 4096 + 2304,
                ecb_offsets: 0x0002_0002,
                ecb_flags: 0x0000,
                so_set_id: 1,
                wd_count: 4,
            },
        ];
        let ops = [
            StepOp::tpc(TPC_ECB, OP_FLAG_ROUTE_PUB),
            StepOp::mme(1, OP_FLAG_ROUTE_FENCE),
            StepOp::tpc(TPC_ECB + 256, OP_FLAG_WAIT_TPC | OP_FLAG_WAIT_MME),
            StepOp::edma(OP_FLAG_WAIT_TPC),
        ];
        let page = ProgramPage {
            mme: &mme,
            ops: &ops,
            tables: &[],
        };
        let counts = page.validate(c, FLAG).unwrap();
        assert_eq!(
            counts,
            ProgramCounts {
                mme_per_step: 1,
                tpc_per_step: 2,
                edma_per_step: 1,
                max_wds_per_step: 4,
            }
        );
        let pw = page.encode(c, 4, FLAG).unwrap();
        assert_eq!(
            (pw[0], pw[1], pw[2], pw[3], pw[4], pw[1023]),
            (PROG_MAGIC, 4, 2, 4, 0, 4)
        );
    }

    #[test]
    fn reject_route_races_unmatched_waits_and_budget_overflow() {
        let c = cmd();
        let mme = [MmeDesc::single_page(MME_PAGE)];
        // Route pub without fence
        assert!(
            ProgramPage {
                mme: &mme,
                ops: &[StepOp::tpc(TPC_ECB, OP_FLAG_ROUTE_PUB)],
                tables: &[],
            }
            .validate(c, FLAG)
            .is_err()
        );
        // Route fence without pub
        assert!(
            ProgramPage {
                mme: &mme,
                ops: &[StepOp::mme(0, OP_FLAG_ROUTE_FENCE)],
                tables: &[],
            }
            .validate(c, FLAG)
            .is_err()
        );
        // Second route pub while first fenced MME still holds route_sob
        assert!(
            ProgramPage {
                mme: &mme,
                ops: &[
                    StepOp::tpc(TPC_ECB, OP_FLAG_ROUTE_PUB),
                    StepOp::mme(0, OP_FLAG_ROUTE_FENCE),
                    StepOp::tpc(TPC_ECB, OP_FLAG_WAIT_TPC | OP_FLAG_ROUTE_PUB),
                    StepOp::mme(0, OP_FLAG_WAIT_MME | OP_FLAG_ROUTE_FENCE),
                ],
                tables: &[],
            }
            .validate(c, FLAG)
            .is_err()
        );
        // Wait on idle group
        assert!(
            ProgramPage {
                mme: &mme,
                ops: &[StepOp::mme(0, OP_FLAG_WAIT_TPC)],
                tables: &[],
            }
            .validate(c, FLAG)
            .is_err()
        );
        // Overlapping two MMEs without WAIT_MME
        assert!(
            ProgramPage {
                mme: &mme,
                ops: &[StepOp::mme(0, 0), StepOp::mme(0, 0)],
                tables: &[],
            }
            .validate(c, FLAG)
            .is_err()
        );
        // EDMA when NO_EDMA set
        let no_edma = ProgramCmd {
            flags: PROG_FLAG_STREAM | PROG_FLAG_NO_EDMA,
            ..c
        };
        assert!(
            ProgramPage {
                mme: &mme,
                ops: &[StepOp::edma(0)],
                tables: &[],
            }
            .validate(no_edma, FLAG)
            .is_err()
        );
        // 8191 WD session budget overflow (1024 steps * 10 WDs > 8191)
        let big = ProgramCmd {
            limit: 1024,
            quota: 1024,
            payload_stride: 0,
            flags: PROG_FLAG_STREAM | PROG_FLAG_NO_EDMA,
            ..c
        };
        let big_mme = [MmeDesc {
            wd_count: 10,
            ..MmeDesc::single_page(MME_PAGE)
        }];
        assert!(
            ProgramPage {
                mme: &big_mme,
                ops: &[StepOp::mme(0, 0)],
                tables: &[],
            }
            .validate(big, FLAG)
            .is_err()
        );
    }

    #[test]
    fn stream_slot_tags_track_generation_and_step() {
        let slot = StreamSlot {
            token: 0xdead_beef,
            step: 77,
            seq: 9,
            tag: StreamSlot::expected_tag(0xdead_beef, 77, 9),
        };
        assert!(slot.is_valid(77, 9));
        assert!(!slot.is_valid(78, 9));
        assert!(!slot.is_valid(77, 10));
    }
}
