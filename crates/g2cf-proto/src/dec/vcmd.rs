// SPDX-License-Identifier: MIT OR Apache-2.0
//! `#![no_std]` Gaudi 2 VCMD (`VSI_CMD`) register map, 7-opcode wire encoder,
//! canonical decoder, and fail-closed command buffer validator.
//!
//! Matches `upstream dec_abi.h` and `upstream vcmd.c` bit-for-bit.

use crate::dec::{CB_ALIGN, LBW_ALIGN, PACKET_ALIGN, SUB_BRDG_CTRL, SUB_VSI_DEC, SUB_VSI_L2C};
use crate::mem_map::CFG_BASE;
use crate::{ProtoError, read_u32_le, write_u32_le};

// VCMD register offsets from DECx_CMD_BASE (Tier B: dcore0_dec0_cmd_regs.h, tc.c).
pub const REG_HW_VERSION: u16 = 0x00; // SWREG0  (RO)
pub const REG_HW_BUILDDATE: u16 = 0x04; // SWREG1  (RO)
pub const REG_EXT_INTR_SRC: u16 = 0x08; // SWREG2  (RO)
pub const REG_EXE_CMDBUF_COUNT: u16 = 0x0C; // SWREG3
pub const REG_CMD_EXE_LSB: u16 = 0x10; // SWREG4  (RO)
pub const REG_CMD_EXE_MSB: u16 = 0x14; // SWREG5  (RO)
pub const REG_AXI_TOTAL_AR_LEN: u16 = 0x18; // SWREG6  (RO)
pub const REG_AXI_TOTAL_R: u16 = 0x1C; // SWREG7  (RO)
pub const REG_AXI_TOTAL_AR: u16 = 0x20; // SWREG8  (RO)
pub const REG_AXI_TOTAL_R_LAST: u16 = 0x24; // SWREG9  (RO)
pub const REG_AXI_TOTAL_AW_LEN: u16 = 0x28; // SWREG10 (RO)
pub const REG_AXI_TOTAL_W: u16 = 0x2C; // SWREG11 (RO)
pub const REG_AXI_TOTAL_AW: u16 = 0x30; // SWREG12 (RO)
pub const REG_AXI_TOTAL_W_LAST: u16 = 0x34; // SWREG13 (RO)
pub const REG_AXI_TOTAL_B: u16 = 0x38; // SWREG14 (RO)
pub const REG_AXI_STATUS: u16 = 0x3C; // SWREG15 (RO) work_state[2:0]
pub const REG_CONTROL: u16 = 0x40; // SWREG16
pub const REG_IRQ_STATUS: u16 = 0x44; // SWREG17
pub const REG_IRQ_CONTROL: u16 = 0x48; // SWREG18
pub const REG_TIMEOUT_CONTROL: u16 = 0x4C; // SWREG19
pub const REG_CMDBUF_ADDR_LSB: u16 = 0x50; // SWREG20
pub const REG_CMDBUF_ADDR_MSB: u16 = 0x54; // SWREG21
pub const REG_CMDBUF_LENGTH: u16 = 0x58; // SWREG22 (64-bit QWORDs)
pub const REG_AXI_CONTROL: u16 = 0x5C; // SWREG23
pub const REG_RDY_CMDBUF_COUNT: u16 = 0x60; // SWREG24
pub const REG_EXT_INTR_GATE: u16 = 0x64; // SWREG25
pub const REG_CMDBUF_EXE_ID: u16 = 0x68; // SWREG26
pub const OPERATIONAL_REGS: u32 = 27;
pub const REG_DUMMY0: u16 = 0x100; // SWREG64
pub const REG_DUMMY1: u16 = 0x104; // SWREG65
pub const REG_DUMMY2: u16 = 0x108; // SWREG66
pub const REG_DUMMY3: u16 = 0x10C; // SWREG67

// SWREG16 control bits (Tier B: dcore0_dec0_cmd_masks.h).
pub const CTRL_START_TRIGGER: u32 = 1 << 0;
pub const CTRL_RESET_ALL: u32 = 1 << 1;
pub const CTRL_RESET_CORE: u32 = 1 << 2;
pub const CTRL_ABORT_MODE: u32 = 1 << 3;
pub const CTRL_CORE_CLK_GATE_DIS: u32 = 1 << 4;
pub const CTRL_MASTER_CLK_GATE_DIS: u32 = 1 << 5;
pub const CTRL_AXI_CLK_GATE_DIS: u32 = 1 << 6;
pub const CTRL_VALID_MASK: u32 = 0x7F;

// SWREG17 / SWREG18 IRQ bits (Tier B: decoder.c, dcore0_dec0_cmd_masks.h).
pub const IRQ_ENDCMD: u32 = 1 << 0;
pub const IRQ_BUSERR: u32 = 1 << 1;
pub const IRQ_TIMEOUT: u32 = 1 << 2;
pub const IRQ_CMDERR: u32 = 1 << 3;
pub const IRQ_ABORT: u32 = 1 << 4;
pub const IRQ_RESET: u32 = 1 << 5;
pub const IRQ_JMP: u32 = 1 << 6;
pub const IRQ_VALID_MASK: u32 = 0x7F;
pub const IRQ_ABNORMAL_MASK: u32 = IRQ_ENDCMD | IRQ_BUSERR | IRQ_TIMEOUT | IRQ_CMDERR | IRQ_ABORT;

// SWREG19 timeout control.
pub const TIMEOUT_CYCLES_MASK: u32 = 0x7FFF_FFFF;
pub const TIMEOUT_ENABLE_BIT: u32 = 1 << 31;

// Header shifts & masks (Tier B: fs_decoder.h, tc.c, codec_general.h).
pub const OPCODE_SHIFT: u32 = 27;
pub const OPCODE_MASK: u32 = 0xF800_0000;
pub const REG_ADDR_MASK: u32 = 0x0000_FFFF;
pub const LENGTH_SHIFT: u32 = 16;
pub const LENGTH_MASK: u32 = 0x03FF_0000;
pub const FIX_BIT: u32 = 1 << 26;
pub const STALL_MASK_MASK: u32 = 0x0000_FFFF;
pub const STALL_IM_BIT: u32 = 1 << 26;
/// VCMD external normal interrupt bit for `VSI_DEC` completion (`SWREG2[8]`, Tier B + C).
pub const STALL_MASK_VSI_DEC: u16 = 0x0100;
/// VCMD external normal interrupt bit for `VSI_L2C` (`SWREG2[10]`, Tier B).
pub const STALL_MASK_VSI_L2C: u16 = 0x0400;
pub const JMP_LEN_MASK: u32 = 0x0000_FFFF;
pub const JMP_IE_BIT: u32 = 1 << 25;
pub const JMP_RDY_BIT: u32 = 1 << 26;
pub const CLRINT_ADDR_MASK: u32 = 0x0000_FFFF;
pub const CLRINT_OP_SHIFT: u32 = 25;
pub const CLRINT_OP_MASK: u32 = 0x0600_0000;

/// VCMD 5-bit command opcodes (`fs_decoder.h`, `tests/common/tc.c`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Opcode {
    Wreg = 0x01,
    End = 0x02,
    Nop = 0x03,
    Stall = 0x09,
    Rreg = 0x16,
    Jmp = 0x19,
    ClrInt = 0x1A,
}

impl Opcode {
    pub const fn from_u32(v: u32) -> Result<Self, ProtoError> {
        match v {
            0x01 => Ok(Self::Wreg),
            0x02 => Ok(Self::End),
            0x03 => Ok(Self::Nop),
            0x09 => Ok(Self::Stall),
            0x16 => Ok(Self::Rreg),
            0x19 => Ok(Self::Jmp),
            0x1A => Ok(Self::ClrInt),
            _ => Err(ProtoError::UnknownVariant(v)),
        }
    }
}

/// Canonical VCMD command buffer validation error codes (matching `dec_abi.h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum CbError {
    UnknownOpcode = 3,
    ReservedBits = 4,
    Alignment = 5,
    RegAperture = 6,
    ReadOnlyReg = 7,
    Bounds = 8,
    Truncated = 10,
    EndInLinked = 11,
    MissingTerminal = 12,
}

/// Summary produced by [`validate_cb`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CbSummary {
    pub packet_count: u32,
    pub wreg_count: u32,
    pub rreg_count: u32,
    pub stall_count: u32,
    pub clrint_count: u32,
    pub jmp_count: u32,
    pub nop_count: u32,
    pub end_count: u32,
    pub last_opcode: u8,
    pub terminal_jmp_rdy: bool,
    pub terminal_jmp_ie: bool,
    pub terminal_jmp_id: u32,
    pub terminal_jmp_addr: u64,
    pub terminal_jmp_qwords: u16,
}

#[must_use]
pub const fn is_cfg_lbw_addr(va: u64) -> bool {
    va >= CFG_BASE && va < CFG_BASE + 0x0800_0000
}

// Reject crossing into CFG from ordinary memory as well as a wrapping
// exclusive end. Only the documented four-word NIC-400 SM0 form is
// meaningful here (hl-thunk tests/common/tc.c, test_tc_rreg_to_sob).
fn validate_rreg_dst(dst: u64, count: u32, fix: bool) -> Result<(), CbError> {
    if dst == 0 || !dst.is_multiple_of(4) {
        return Err(CbError::Alignment);
    }
    let end = dst
        .checked_add(u64::from(count) * 4)
        .ok_or(CbError::Bounds)?;
    if dst < CFG_BASE + 0x0800_0000 && end > CFG_BASE {
        if !dst.is_multiple_of(LBW_ALIGN) {
            return Err(CbError::Alignment);
        }
        let sob = CFG_BASE + u64::from(super::SM0_SOB_BASE_OFF);
        if dst < sob || end > sob + 8192 * 4 || !fix || count != 4 {
            return Err(CbError::Bounds);
        }
    }
    Ok(())
}

fn validate_link(addr: u64, qwords: u16, ready: bool) -> Result<(), CbError> {
    if !ready {
        return if addr == 0 && qwords == 0 {
            Ok(())
        } else {
            Err(CbError::Bounds)
        };
    }
    if addr == 0 || !addr.is_multiple_of(CB_ALIGN) {
        return Err(CbError::Alignment);
    }
    let end = addr
        .checked_add(8 * u64::from(qwords))
        .ok_or(CbError::Bounds)?;
    if qwords == 0 || (addr < CFG_BASE + 0x0800_0000 && end > CFG_BASE) {
        return Err(CbError::Bounds);
    }
    Ok(())
}

#[must_use]
pub const fn wreg_packet_bytes(count: u32) -> Option<usize> {
    if count == 0 || count > 1024 {
        return None;
    }
    let dwords = ((count as usize + 2) >> 1) << 1;
    Some(dwords * 4)
}

#[must_use]
pub const fn reg_is_readonly(addr: u16) -> bool {
    if addr < SUB_VSI_DEC {
        return addr <= REG_EXT_INTR_SRC || (addr >= REG_CMD_EXE_LSB && addr <= REG_AXI_STATUS);
    }
    if addr < SUB_VSI_L2C {
        let off = addr - SUB_VSI_DEC;
        return matches!(
            off,
            0x000 // SWREG0 ID
                | 0x0C8 // SWREG50 SYNTH0
                | 0x0D8 // SWREG54 SYNTH1
                | 0x0E0 // SWREG56 SYNTH2
                | 0x0E4 // SWREG57 FUSE
                | 0x0F4 // SWREG61 PP_FUSE
                | 0x0F8 // SWREG62 MB_LOC
                | 0x0FC // SWREG63 PERF_CYCLES
                | 0x410 // SWREG260 PP_SYNTH3
                | 0x414 // SWREG261 ERR_INFO
                | 0x4D4 // SWREG309 BUILD_ID
                | 0x4E4 // SWREG313 SYNTH7
                | 0x4EC // SWREG315 STRM_END_OFF
        );
    }
    false
}

const fn single_reg_in_aperture(addr: u16, sub_block: u8) -> bool {
    if (addr & 3) != 0 {
        return false;
    }
    match sub_block {
        0 => addr <= REG_CMDBUF_EXE_ID || (addr >= REG_DUMMY0 && addr <= REG_DUMMY3),
        1 => addr >= SUB_VSI_DEC && addr <= SUB_VSI_DEC + 0x6F8,
        2 => addr >= SUB_VSI_L2C && addr < SUB_BRDG_CTRL,
        _ => false,
    }
}

/// Fail-closed register aperture and writability check for `WREG`/`RREG`/`CLRINT`.
pub const fn validate_reg_range(
    start_reg_addr: u16,
    count: u32,
    fix: bool,
    is_write: bool,
) -> Result<(), CbError> {
    if (start_reg_addr & 3) != 0 {
        return Err(CbError::Alignment);
    }
    if count == 0 || count > 1024 {
        return Err(CbError::Bounds);
    }
    let sub_block = if start_reg_addr < SUB_VSI_DEC {
        0u8
    } else if start_reg_addr < SUB_VSI_L2C {
        1u8
    } else if start_reg_addr < SUB_BRDG_CTRL {
        2u8
    } else {
        return Err(CbError::RegAperture);
    };

    if fix {
        if !single_reg_in_aperture(start_reg_addr, sub_block) {
            return Err(CbError::RegAperture);
        }
        if is_write && reg_is_readonly(start_reg_addr) {
            return Err(CbError::ReadOnlyReg);
        }
        return Ok(());
    }

    if (start_reg_addr as u32) + (count - 1) * 4 >= SUB_BRDG_CTRL as u32 {
        return Err(CbError::RegAperture);
    }

    let mut i = 0u32;
    while i < count {
        let addr = (start_reg_addr as u32 + i * 4) as u16;
        if !single_reg_in_aperture(addr, sub_block) {
            return Err(CbError::RegAperture);
        }
        if is_write && reg_is_readonly(addr) {
            return Err(CbError::ReadOnlyReg);
        }
        i += 1;
    }
    Ok(())
}

/// `#![no_std]` fixed-buffer VCMD command buffer builder.
pub struct CbWriter<'a> {
    buf: &'a mut [u8],
    len: usize,
}

impl<'a> CbWriter<'a> {
    pub fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, len: 0 }
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }

    fn reserve(&self, need: usize) -> Result<(), CbError> {
        if need > self.buf.len() - self.len {
            Err(CbError::Bounds)
        } else {
            Ok(())
        }
    }

    pub fn nop(&mut self) -> Result<(), CbError> {
        self.reserve(8)?;
        write_u32_le(self.buf, self.len, (Opcode::Nop as u32) << OPCODE_SHIFT);
        write_u32_le(self.buf, self.len + 4, 0);
        self.len += 8;
        Ok(())
    }

    pub fn end(&mut self) -> Result<(), CbError> {
        self.reserve(8)?;
        write_u32_le(self.buf, self.len, (Opcode::End as u32) << OPCODE_SHIFT);
        write_u32_le(self.buf, self.len + 4, 0);
        self.len += 8;
        Ok(())
    }

    pub fn stall(&mut self, intr_mask: u16, immediate: bool) -> Result<(), CbError> {
        self.reserve(8)?;
        let hdr = ((Opcode::Stall as u32) << OPCODE_SHIFT)
            | if immediate { STALL_IM_BIT } else { 0 }
            | (intr_mask as u32);
        write_u32_le(self.buf, self.len, hdr);
        write_u32_le(self.buf, self.len + 4, 0);
        self.len += 8;
        Ok(())
    }

    pub fn wreg(&mut self, start_reg_addr: u16, values: &[u32], fix: bool) -> Result<(), CbError> {
        let count = u32::try_from(values.len()).map_err(|_| CbError::Bounds)?;
        validate_reg_range(start_reg_addr, count, fix, true)?;
        let bytes = wreg_packet_bytes(count).ok_or(CbError::Bounds)?;
        self.reserve(bytes)?;
        let enc_len = if count == 1024 { 0 } else { count };
        let hdr = ((Opcode::Wreg as u32) << OPCODE_SHIFT)
            | if fix { FIX_BIT } else { 0 }
            | ((enc_len & 0x3FF) << LENGTH_SHIFT)
            | (start_reg_addr as u32);
        write_u32_le(self.buf, self.len, hdr);
        for (i, &v) in values.iter().enumerate() {
            write_u32_le(self.buf, self.len + (i + 1) * 4, v);
        }
        if count.is_multiple_of(2) {
            write_u32_le(self.buf, self.len + (count as usize + 1) * 4, 0);
        }
        self.len += bytes;
        Ok(())
    }

    pub fn rreg(
        &mut self,
        start_reg_addr: u16,
        count: u32,
        fix: bool,
        dst_va: u64,
    ) -> Result<(), CbError> {
        validate_rreg_dst(dst_va, count, fix)?;
        validate_reg_range(start_reg_addr, count, fix, false)?;
        self.reserve(16)?;
        let enc_len = if count == 1024 { 0 } else { count };
        let hdr = ((Opcode::Rreg as u32) << OPCODE_SHIFT)
            | if fix { FIX_BIT } else { 0 }
            | ((enc_len & 0x3FF) << LENGTH_SHIFT)
            | (start_reg_addr as u32);
        write_u32_le(self.buf, self.len, hdr);
        write_u32_le(self.buf, self.len + 4, dst_va as u32);
        write_u32_le(self.buf, self.len + 8, (dst_va >> 32) as u32);
        write_u32_le(self.buf, self.len + 12, 0);
        self.len += 16;
        Ok(())
    }

    pub fn jmp(
        &mut self,
        next_cb_va: u64,
        next_cb_qwords: u16,
        next_cb_id: u32,
        ie: bool,
        rdy: bool,
    ) -> Result<(), CbError> {
        validate_link(next_cb_va, next_cb_qwords, rdy)?;
        self.reserve(16)?;
        let hdr = ((Opcode::Jmp as u32) << OPCODE_SHIFT)
            | if rdy { JMP_RDY_BIT } else { 0 }
            | if ie { JMP_IE_BIT } else { 0 }
            | (next_cb_qwords as u32);
        write_u32_le(self.buf, self.len, hdr);
        write_u32_le(self.buf, self.len + 4, next_cb_va as u32);
        write_u32_le(self.buf, self.len + 8, (next_cb_va >> 32) as u32);
        write_u32_le(self.buf, self.len + 12, next_cb_id);
        self.len += 16;
        Ok(())
    }

    pub fn clrint(&mut self, intr_reg_addr: u16, op_type: u8, bitmask: u32) -> Result<(), CbError> {
        if op_type > 3 {
            return Err(CbError::ReservedBits);
        }
        validate_reg_range(intr_reg_addr, 1, true, true)?;
        self.reserve(8)?;
        let hdr = ((Opcode::ClrInt as u32) << OPCODE_SHIFT)
            | ((op_type as u32) << CLRINT_OP_SHIFT)
            | (intr_reg_addr as u32);
        write_u32_le(self.buf, self.len, hdr);
        write_u32_le(self.buf, self.len + 4, bitmask);
        self.len += 8;
        Ok(())
    }
}

/// Canonical fail-closed VCMD command buffer verifier.
pub fn validate_cb(buf: &[u8], allow_end: bool) -> Result<CbSummary, CbError> {
    if buf.is_empty()
        || !buf.len().is_multiple_of(PACKET_ALIGN)
        || buf.len() > (u16::MAX as usize) * 8
    {
        return Err(CbError::Alignment);
    }

    let mut sum = CbSummary::default();
    let mut off = 0usize;

    while off < buf.len() {
        let hdr = read_u32_le(buf, off);
        let op_raw = (hdr & OPCODE_MASK) >> OPCODE_SHIFT;
        let op = Opcode::from_u32(op_raw).map_err(|_| CbError::UnknownOpcode)?;
        sum.packet_count += 1;
        sum.last_opcode = op as u8;

        match op {
            Opcode::Wreg => {
                let reg = (hdr & REG_ADDR_MASK) as u16;
                let raw_len = (hdr & LENGTH_MASK) >> LENGTH_SHIFT;
                let count = if raw_len == 0 { 1024 } else { raw_len };
                let fix = (hdr & FIX_BIT) != 0;
                let pkt_bytes = wreg_packet_bytes(count).ok_or(CbError::Bounds)?;
                if pkt_bytes > buf.len() - off {
                    return Err(CbError::Truncated);
                }
                validate_reg_range(reg, count, fix, true)?;
                if count.is_multiple_of(2) && read_u32_le(buf, off + (count as usize + 1) * 4) != 0
                {
                    return Err(CbError::ReservedBits);
                }
                sum.wreg_count += 1;
                off += pkt_bytes;
            }
            Opcode::End => {
                if !allow_end {
                    return Err(CbError::EndInLinked);
                }
                if (hdr & !OPCODE_MASK) != 0 || read_u32_le(buf, off + 4) != 0 {
                    return Err(CbError::ReservedBits);
                }
                sum.end_count += 1;
                off += 8;
                if off != buf.len() {
                    return Err(CbError::Bounds);
                }
            }
            Opcode::Nop => {
                if (hdr & !OPCODE_MASK) != 0 || read_u32_le(buf, off + 4) != 0 {
                    return Err(CbError::ReservedBits);
                }
                sum.nop_count += 1;
                off += 8;
            }
            Opcode::Stall => {
                if (hdr & 0x03FF_0000) != 0 || read_u32_le(buf, off + 4) != 0 {
                    return Err(CbError::ReservedBits);
                }
                sum.stall_count += 1;
                off += 8;
            }
            Opcode::Rreg => {
                if 16 > buf.len() - off {
                    return Err(CbError::Truncated);
                }
                if read_u32_le(buf, off + 12) != 0 {
                    return Err(CbError::ReservedBits);
                }
                let reg = (hdr & REG_ADDR_MASK) as u16;
                let raw_len = (hdr & LENGTH_MASK) >> LENGTH_SHIFT;
                let count = if raw_len == 0 { 1024 } else { raw_len };
                let fix = (hdr & FIX_BIT) != 0;
                let dst =
                    (read_u32_le(buf, off + 4) as u64) | ((read_u32_le(buf, off + 8) as u64) << 32);
                validate_rreg_dst(dst, count, fix)?;
                validate_reg_range(reg, count, fix, false)?;
                sum.rreg_count += 1;
                off += 16;
            }
            Opcode::Jmp => {
                if 16 > buf.len() - off {
                    return Err(CbError::Truncated);
                }
                if (hdr & 0x01FF_0000) != 0 {
                    return Err(CbError::ReservedBits);
                }
                let next_qwords = (hdr & JMP_LEN_MASK) as u16;
                let ie = (hdr & JMP_IE_BIT) != 0;
                let rdy = (hdr & JMP_RDY_BIT) != 0;
                let next_va =
                    (read_u32_le(buf, off + 4) as u64) | ((read_u32_le(buf, off + 8) as u64) << 32);
                let next_id = read_u32_le(buf, off + 12);
                validate_link(next_va, next_qwords, rdy)?;
                sum.jmp_count += 1;
                sum.terminal_jmp_rdy = rdy;
                sum.terminal_jmp_ie = ie;
                sum.terminal_jmp_id = next_id;
                sum.terminal_jmp_addr = next_va;
                sum.terminal_jmp_qwords = next_qwords;
                off += 16;
                if off != buf.len() {
                    return Err(CbError::Bounds);
                }
            }
            Opcode::ClrInt => {
                if (hdr & 0x01FF_0000) != 0 {
                    return Err(CbError::ReservedBits);
                }
                let reg = (hdr & CLRINT_ADDR_MASK) as u16;
                validate_reg_range(reg, 1, true, true)?;
                sum.clrint_count += 1;
                off += 8;
            }
        }
    }

    if !allow_end && sum.last_opcode != Opcode::Jmp as u8 {
        return Err(CbError::MissingTerminal);
    }
    if allow_end && sum.last_opcode != Opcode::Jmp as u8 && sum.last_opcode != Opcode::End as u8 {
        return Err(CbError::MissingTerminal);
    }

    Ok(sum)
}
