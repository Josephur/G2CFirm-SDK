// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room `#![no_std]` Gaudi 2 QMAN packet encoders, register offsets, and
//! `QMAN_WR64_BASE_ADDR0..15` dynamic base helpers.
//!
//! # Hardware Provenance (Tier B / Tier C)
//!
//! - **QMAN packet opcodes & bitfields (Tier B):**
//!   - `drivers/accel/habanalabs/include/gaudi2/gaudi2_packets.h`:
//!     `PACKET_WREG_32 = 0x01`, `PACKET_WREG_BULK = 0x02`, `PACKET_FENCE = 0x08`,
//!     `PACKET_NOP = 0x0a`, `PACKET_WREG_64_SHORT = 0x12`, `PACKET_WREG_64_LONG = 0x13`;
//!     control flags `OPCODE[28:24]`, `EB[29]`, `RB/SWTC[30]`, `MB[31]`.
//!   - `hl-thunk-open/include/specs/gaudi2/gaudi2_packets.h:382-424`:
//!     `struct packet_wreg64_short` (`offset[31:0]`, `pred[4:0]`, `base[8:5]`,
//!     `reg[9]`, `dreg_offset[23:10]`, `opcode[28:24]`, `eb[29]`, `swtc[30]`, `mb[31]`)
//!     and `struct packet_wreg64_long` (`dw_enable[1:0]`, `pred[4:0]`, `base[8:5]`,
//!     `rel[9]`, `dreg_offset[23:10]`, ..., `offset[63:0]`).
//!   - `synapse/src/platform/gaudi2/graph_compiler/queue_command.cpp:1625-1640` &
//!     `synapse/src/platform/common/queue_command.cpp:890-926`:
//!     `PACKET_WREG_64_SHORT` sign-extends bit 31 of `offset` in hardware, so
//!     non-negative offsets `> 0x7fff_ffff` or partial dword writes MUST use
//!     `PACKET_WREG_64_LONG` (`rel = 1`, `dw_enable = 1..=3`).
//! - **`QMAN_WR64_BASE_ADDR0..15` registers & slot availability (Tier B / Tier C):**
//!   - `specs/gaudi2/asic_reg_structs/qman_regs.h` (`block_qman::qman_wr64_base_addr0..15`
//!     at block offset `0x900 + slot * 8`, `QMAN_BLOCK_BASE = 0xa000` -> `0xa900 + slot * 8`,
//!     `LSB` at `+0`, `MSB` at `+4`), identical across MME, TPC, and eDMA QMANs.
//!   - `synapse/src/hal_reader/include/hal_reader/gaudi2/hal.h:95`:
//!     `baseRegistersCacheSize = 16`.
//!   - Tier C `libSynapse-1.24.1` `gaudi2::QueueCommandFactory::getRegForBaseAddress(idx)
//!     = idx * 8 + 0xa900`.
//!   - `drivers/accel/habanalabs/gaudi2/gaudi2_security.c`:
//!     all 16 pairs `QMAN_WR64_BASE_ADDR0..15` (`_BASE` and `_BASE + 4`) are listed in
//!     `gaudi2_pb_dcr0_edma0_unsecured_regs`, `gaudi2_pb_dcr0_mme_unsecured_regs`, and
//!     `gaudi2_pb_dcr0_tpc0_unsecured_regs`.
//!   - Stock SCAL (`scal_init_gaudi2.cpp`, `scal_rt_gaudi2.cpp`) and stock Stage-5 engine
//!     ARC firmware (`engines-arc`) do NOT read or write `QMAN_WR64_BASE_ADDR0..15`:
//!     `MSG_SHORT` uses separate `CP_MSG_BASE0..3` (`0xa1f0..`), and
//!     `UPDATE_RECIPE_BASE_V2` updates ARC DCCM recipe base tables, not QMAN WR64 bases.
//!     Therefore all 16 slots (`0..16`) are unsecured and free for caller dynamic bases.
//! - **Hardware Erratum H6-3262 workaround (Tier B + Tier A):**
//!   - `synapse/src/graph_compiler/command_queue.cpp:581-585` &
//!     `synapse/src/platform/gaudi2/graph_compiler/queue_command.cpp:2104-2115`:
//!     writing `QMAN_WR64_BASE_ADDR*` and immediately executing `WREG64_SHORT`/`LONG`
//!     races in Gaudi 2 QMAN hardware (observed on HL-225 as a mixed old-MSB/new-LSB
//!     RAZWI read in `docs/DIRECT_SCAL_CHAIN.md`).
//!   - Official vendor workaround (`gaudi2::QmanDelay`): emit
//!     `WREG_32(CP_FENCE2_RDATA_4 = 0xa2c8, 1, MB=1)` followed by
//!     `PACKET_FENCE(ID_2, dec_val=1, target_val=1)` after every `QMAN_WR64_BASE_ADDR*`
//!     update before any `WREG64` read.
//! - **Engine 64-bit tensor base address register offsets (Tier B):**
//!   - MME (`dcore0_mme_ctrl_lo_arch_base_addr_regs.h`):
//!     `COUT1 = 0xb008`, `COUT0 = 0xb010`, `A = 0xb018`, `B = 0xb020` (consecutive `[lo, hi]`).
//!   - TPC (`dcore0_tpc0_cfg_qm_tensor_*_regs.h`):
//!     `TENSOR_i = 0xb5dc + i * 0x50` for `i in 0..16` (consecutive `[lo, hi]`).
//!   - eDMA (`dcore0_edma0_core_ctx_regs.h`, `gaudi2_security.c`, `dma_core_ctx_regs.h`):
//!     `CTRL = 0xb874`, `SRC_TSIZE_0 = 0xb878`, `SRC_BASE_LO = 0xb8d8`,
//!     `DST_BASE_LO = 0xb8e0`, `DST_TSIZE_0 = 0xb8e8`, `COMMIT = 0xb8ec` (`LIN = 1 << 31`).

use crate::ProtoError;

/// Local QMAN block base in 16-bit QMAN CFG register space.
pub const QMAN_BLOCK_BASE: u16 = 0xa000;

/// Number of `QMAN_WR64_BASE_ADDR0..15` 64-bit base register slots per engine QMAN.
/// All 16 slots are unsecured and unused by SCAL and stock Stage-5 engine ARC firmware.
pub const QMAN_WR64_BASE_ADDR_COUNT: usize = 16;

/// Local QMAN CFG offset of `QMAN_WR64_BASE_ADDR0_LSB` (identical on MME, TPC, eDMA).
pub const QMAN_WR64_BASE_ADDR0_LSB: u16 = 0xa900;

/// Local QMAN CFG offset of `CP_FENCE2_RDATA_4` used by the Gaudi 2 H6-3262 `QmanDelay`
/// barrier after updating `QMAN_WR64_BASE_ADDR*` registers.
pub const QMAN_CP_FENCE2_RDATA_4: u16 = 0xa2c8;

/// QMAN packet opcodes (`gaudi2_packets.h`).
pub const PACKET_WREG_32: u32 = 0x01;
pub const PACKET_WREG_BULK: u32 = 0x02;
pub const PACKET_FENCE: u32 = 0x08;
pub const PACKET_LIN_DMA: u32 = 0x09;
pub const PACKET_NOP: u32 = 0x0a;
pub const PACKET_WREG_64_SHORT: u32 = 0x12;
pub const PACKET_WREG_64_LONG: u32 = 0x13;

/// Control-word bit positions (`gaudi2_packets.h`).
pub const PKT_CTL_OPCODE_SHIFT: u32 = 24;
pub const PKT_CTL_OPCODE_MASK: u32 = 0x1f << PKT_CTL_OPCODE_SHIFT;
pub const PKT_CTL_EB: u32 = 1 << 29;
pub const PKT_CTL_SWTC: u32 = 1 << 30;
pub const PKT_CTL_MB: u32 = 1 << 31;

/// Maximum non-negative byte offset encodable in `PACKET_WREG_64_SHORT`.
/// Hardware sign-extends bit 31 of the 32-bit offset field, so offsets `>= 2 GiB`
/// must use `PACKET_WREG_64_LONG` with `rel = true`.
pub const WREG64_SHORT_MAX_OFFSET: u64 = 0x7fff_ffff;

/// `PACKET_WREG_64_LONG.dw_enable` bitmasks (`gaudi2_packets.h`).
pub const WREG64_DW_LO: u8 = 0x01;
pub const WREG64_DW_HI: u8 = 0x02;
pub const WREG64_DW_BOTH: u8 = 0x03;

/// MME architectural 64-bit base-address register offsets (`dcore0_mme_ctrl_lo_arch_base_addr_regs.h`).
pub const MME_ARCH_BASE_ADDR_COUT1: u16 = 0xb008;
pub const MME_ARCH_BASE_ADDR_COUT0: u16 = 0xb010;
pub const MME_ARCH_BASE_ADDR_A: u16 = 0xb018;
pub const MME_ARCH_BASE_ADDR_B: u16 = 0xb020;

/// TPC tensor 0 base-address register offset and per-tensor stride (`dcore0_tpc0_cfg_qm_tensor_*`).
pub const TPC_TENSOR_BASE_ADDR_0: u16 = 0xb5dc;
pub const TPC_TENSOR_STRIDE: u16 = 0x50;
pub const TPC_MAX_TENSORS: usize = 16;

/// eDMA `CORE_CTX` register offsets (`dcore0_edma0_core_ctx_regs.h`).
pub const EDMA_CORE_CTX_CTRL: u16 = 0xb874;
pub const EDMA_CORE_CTX_SRC_TSIZE_0: u16 = 0xb878;
pub const EDMA_CORE_CTX_SRC_BASE_LO: u16 = 0xb8d8;
pub const EDMA_CORE_CTX_DST_BASE_LO: u16 = 0xb8e0;
pub const EDMA_CORE_CTX_DST_TSIZE_0: u16 = 0xb8e8;
pub const EDMA_CORE_CTX_COMMIT: u16 = 0xb8ec;

/// `DMA_CORE_CTX_COMMIT.LIN` bit 31 (`dma_core_ctx_regs.h`): 1D linear transfer,
/// no write-completion message (completion is fenced by the trailing `EB=1` signal).
pub const EDMA_COMMIT_LIN: u32 = 1 << 31;

/// Number of dwords in `QMAN_WR64_BASE_ADDR` update prefix (`WREG_BULK` + H6-3262 `QmanDelay`).
#[inline]
pub const fn wr64_base_update_words(slot_count: usize) -> usize {
    6 + 2 * slot_count
}

/// Local QMAN CFG offset of `QMAN_WR64_BASE_ADDR{slot}_LSB` (`0xa900 + slot * 8`).
#[inline]
pub const fn qman_wr64_base_addr_lsb(slot: u8) -> Result<u16, ProtoError> {
    if (slot as usize) >= QMAN_WR64_BASE_ADDR_COUNT {
        return Err(ProtoError::OutOfRange);
    }
    Ok(QMAN_WR64_BASE_ADDR0_LSB + (slot as u16) * 8)
}

/// Local QMAN CFG offset of `QMAN_WR64_BASE_ADDR{slot}_MSB` (`0xa904 + slot * 8`).
#[inline]
pub const fn qman_wr64_base_addr_msb(slot: u8) -> Result<u16, ProtoError> {
    match qman_wr64_base_addr_lsb(slot) {
        Ok(lsb) => Ok(lsb + 4),
        Err(e) => Err(e),
    }
}

/// Local QMAN CFG offset of TPC queued tensor `index` (`0..16`) `BASE_ADDR_LOW`.
#[inline]
pub const fn tpc_tensor_base_addr(index: usize) -> Result<u16, ProtoError> {
    if index >= TPC_MAX_TENSORS {
        return Err(ProtoError::OutOfRange);
    }
    Ok(TPC_TENSOR_BASE_ADDR_0 + (index as u16) * TPC_TENSOR_STRIDE)
}

#[inline]
const fn ctl_flags(eb: bool, swtc: bool, mb: bool) -> u32 {
    (if eb { PKT_CTL_EB } else { 0 })
        | (if swtc { PKT_CTL_SWTC } else { 0 })
        | (if mb { PKT_CTL_MB } else { 0 })
}

/// Encode `PACKET_WREG_32` (`opcode = 0x01`, 2 dwords / 8 bytes).
#[inline]
pub const fn encode_wreg32(
    reg_offset: u16,
    value: u32,
    eb: bool,
    swtc: bool,
    mb: bool,
) -> Result<[u32; 2], ProtoError> {
    if reg_offset & 3 != 0 {
        return Err(ProtoError::InvalidAlignment);
    }
    let ctl = ctl_flags(eb, swtc, mb)
        | (PACKET_WREG_32 << PKT_CTL_OPCODE_SHIFT)
        | ((reg_offset as u32) << 8);
    Ok([value, ctl])
}

/// Encode the 2-dword header of `PACKET_WREG_BULK` (`opcode = 0x02`).
/// Caller appends `size64 * 2` data dwords immediately after the header.
#[inline]
pub const fn encode_wreg_bulk_header(
    reg_offset: u16,
    size64: u32,
    eb: bool,
    swtc: bool,
    mb: bool,
) -> Result<[u32; 2], ProtoError> {
    if reg_offset & 7 != 0 {
        return Err(ProtoError::InvalidAlignment);
    }
    if size64 == 0 || size64 > 0xffff {
        return Err(ProtoError::OutOfRange);
    }
    let ctl = ctl_flags(eb, swtc, mb)
        | (PACKET_WREG_BULK << PKT_CTL_OPCODE_SHIFT)
        | ((reg_offset as u32) << 8);
    Ok([size64, ctl])
}

/// Encode `PACKET_WREG_64_SHORT` (`opcode = 0x12`, 2 dwords / 8 bytes).
///
/// Writes `QMAN_WR64_BASE_ADDR[base_slot] + offset` as `[lo, hi]` to `reg_offset`
/// and `reg_offset + 4`. Refuses `offset > 0x7fff_ffff` because Gaudi 2 hardware
/// sign-extends bit 31 of the 32-bit immediate offset.
#[inline]
pub const fn encode_wreg64_short(
    reg_offset: u16,
    base_slot: u8,
    offset: u32,
    eb: bool,
    swtc: bool,
    mb: bool,
) -> Result<[u32; 2], ProtoError> {
    if reg_offset & 3 != 0 {
        return Err(ProtoError::InvalidAlignment);
    }
    if (base_slot as usize) >= QMAN_WR64_BASE_ADDR_COUNT || (offset as u64) > WREG64_SHORT_MAX_OFFSET
    {
        return Err(ProtoError::OutOfRange);
    }
    let dreg_offset = (reg_offset as u32) >> 2;
    let ctl = ctl_flags(eb, swtc, mb)
        | (PACKET_WREG_64_SHORT << PKT_CTL_OPCODE_SHIFT)
        | (dreg_offset << 10)
        | ((base_slot as u32) << 5);
    Ok([offset, ctl])
}

/// Encode `PACKET_WREG_64_LONG` (`opcode = 0x13`, 4 dwords / 16 bytes).
///
/// When `rel` is `true`, computes `QMAN_WR64_BASE_ADDR[base_slot] + offset` and
/// writes the low (`dw_enable & 1`) and/or high (`dw_enable & 2`) dwords to
/// `reg_offset` and `reg_offset + 4`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub const fn encode_wreg64_long(
    reg_offset: u16,
    base_slot: u8,
    offset: u64,
    dw_enable: u8,
    rel: bool,
    eb: bool,
    swtc: bool,
    mb: bool,
) -> Result<[u32; 4], ProtoError> {
    if reg_offset & 3 != 0 {
        return Err(ProtoError::InvalidAlignment);
    }
    if (base_slot as usize) >= QMAN_WR64_BASE_ADDR_COUNT || dw_enable == 0 || dw_enable > 3 {
        return Err(ProtoError::OutOfRange);
    }
    let dreg_offset = (reg_offset as u32) >> 2;
    let ctl = ctl_flags(eb, swtc, mb)
        | (PACKET_WREG_64_LONG << PKT_CTL_OPCODE_SHIFT)
        | (dreg_offset << 10)
        | (if rel { 1 << 9 } else { 0 })
        | ((base_slot as u32) << 5);
    Ok([dw_enable as u32, ctl, offset as u32, (offset >> 32) as u32])
}

/// Either a 2-dword `PACKET_WREG_64_SHORT` or a 4-dword `PACKET_WREG_64_LONG`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wreg64Packet {
    Short([u32; 2]),
    Long([u32; 4]),
}

impl Wreg64Packet {
    #[inline]
    pub fn as_slice(&self) -> &[u32] {
        match self {
            Self::Short(w) => w,
            Self::Long(w) => w,
        }
    }

    #[inline]
    pub const fn words(&self) -> usize {
        match self {
            Self::Short(_) => 2,
            Self::Long(_) => 4,
        }
    }

    #[inline]
    pub const fn bytes(&self) -> usize {
        self.words() * 4
    }
}

/// Encode a full 64-bit base-relative register write, automatically choosing
/// `PACKET_WREG_64_SHORT` for `offset <= 0x7fff_ffff` and `PACKET_WREG_64_LONG`
/// (`rel = true`, `dw_enable = 0b11`) for larger 64-bit offsets.
#[inline]
pub const fn encode_wreg64_auto(
    reg_offset: u16,
    base_slot: u8,
    offset: u64,
    eb: bool,
    swtc: bool,
    mb: bool,
) -> Result<Wreg64Packet, ProtoError> {
    if offset <= WREG64_SHORT_MAX_OFFSET {
        match encode_wreg64_short(reg_offset, base_slot, offset as u32, eb, swtc, mb) {
            Ok(pkt) => Ok(Wreg64Packet::Short(pkt)),
            Err(e) => Err(e),
        }
    } else {
        match encode_wreg64_long(
            reg_offset,
            base_slot,
            offset,
            WREG64_DW_BOTH,
            true,
            eb,
            swtc,
            mb,
        ) {
            Ok(pkt) => Ok(Wreg64Packet::Long(pkt)),
            Err(e) => Err(e),
        }
    }
}

/// Encode the Gaudi 2 **H6-3262** `QmanDelay` barrier (`4` dwords / `16` bytes):
/// `WREG_32(CP_FENCE2_RDATA_4 = 0xa2c8, 1, MB=1)` followed by
/// `PACKET_FENCE(ID_2, dec_val=1, target_val=1)`.
///
/// Must follow every `QMAN_WR64_BASE_ADDR*` update on a QMAN CP before any
/// subsequent `WREG_64_SHORT` / `WREG_64_LONG` reads that base slot.
#[inline]
pub const fn encode_qman_delay_h6_3262() -> [u32; 4] {
    let wreg_ctl = PKT_CTL_MB
        | (PACKET_WREG_32 << PKT_CTL_OPCODE_SHIFT)
        | ((QMAN_CP_FENCE2_RDATA_4 as u32) << 8);
    let fence_cfg = (2 << 30) | (1 << 16) | 1;
    let fence_ctl = PACKET_FENCE << PKT_CTL_OPCODE_SHIFT;
    [1, wreg_ctl, fence_cfg, fence_ctl]
}

/// Encode a contiguous `QMAN_WR64_BASE_ADDR[first_slot..first_slot+addrs.len()]`
/// bulk update (`MB=1`, `SWTC=0`, `EB=0`) followed by the mandatory H6-3262
/// `QmanDelay` barrier into `out`, returning the number of dwords written.
pub fn encode_wr64_base_update(
    first_slot: u8,
    addrs: &[u64],
    out: &mut [u32],
) -> Result<usize, ProtoError> {
    if addrs.is_empty() || usize::from(first_slot) + addrs.len() > QMAN_WR64_BASE_ADDR_COUNT {
        return Err(ProtoError::OutOfRange);
    }
    let need = wr64_base_update_words(addrs.len());
    if out.len() < need {
        return Err(ProtoError::BufferTooSmall {
            expected: need * 4,
            actual: out.len() * 4,
        });
    }
    let reg = qman_wr64_base_addr_lsb(first_slot)?;
    let hdr = encode_wreg_bulk_header(reg, addrs.len() as u32, false, false, true)?;
    out[0] = hdr[0];
    out[1] = hdr[1];
    let mut at = 2;
    for &addr in addrs {
        out[at] = addr as u32;
        out[at + 1] = (addr >> 32) as u32;
        at += 2;
    }
    let delay = encode_qman_delay_h6_3262();
    out[at..at + 4].copy_from_slice(&delay);
    Ok(need)
}

/// Decoded `PACKET_WREG_64_SHORT` or `PACKET_WREG_64_LONG` packet for offline
/// auditing and register-write replay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodedWreg64 {
    pub is_long: bool,
    pub reg_offset: u16,
    pub base_slot: u8,
    pub offset: u64,
    pub dw_enable: u8,
    pub rel: bool,
    pub pred: u8,
    pub eb: bool,
    pub swtc: bool,
    pub mb: bool,
    pub words: usize,
}

/// Decode a `PACKET_WREG_64_SHORT` or `PACKET_WREG_64_LONG` starting at `words[0]`.
pub fn decode_wreg64(words: &[u32]) -> Result<DecodedWreg64, ProtoError> {
    if words.len() < 2 {
        return Err(ProtoError::BufferTooSmall {
            expected: 8,
            actual: words.len() * 4,
        });
    }
    let w0 = words[0];
    let ctl = words[1];
    let opcode = (ctl & PKT_CTL_OPCODE_MASK) >> PKT_CTL_OPCODE_SHIFT;
    let pred = (ctl & 0x1f) as u8;
    let base_slot = ((ctl >> 5) & 0x0f) as u8;
    let flag9 = ((ctl >> 9) & 1) != 0;
    let dreg_offset = (ctl >> 10) & 0x3fff;
    let reg_offset = (dreg_offset << 2) as u16;
    let eb = (ctl & PKT_CTL_EB) != 0;
    let swtc = (ctl & PKT_CTL_SWTC) != 0;
    let mb = (ctl & PKT_CTL_MB) != 0;

    match opcode {
        PACKET_WREG_64_SHORT => {
            if flag9 {
                // Register-indirect short mode (`reg = 1`) is not emitted here.
                return Err(ProtoError::UnknownVariant(ctl));
            }
            // Match Gaudi 2 hardware sign-extension of bit 31.
            let signed_offset = (w0 as i32) as i64 as u64;
            Ok(DecodedWreg64 {
                is_long: false,
                reg_offset,
                base_slot,
                offset: signed_offset,
                dw_enable: WREG64_DW_BOTH,
                rel: true,
                pred,
                eb,
                swtc,
                mb,
                words: 2,
            })
        }
        PACKET_WREG_64_LONG => {
            if words.len() < 4 {
                return Err(ProtoError::BufferTooSmall {
                    expected: 16,
                    actual: words.len() * 4,
                });
            }
            if w0 & !0x3 != 0 || w0 == 0 {
                return Err(ProtoError::OutOfRange);
            }
            let offset = u64::from(words[2]) | (u64::from(words[3]) << 32);
            Ok(DecodedWreg64 {
                is_long: true,
                reg_offset,
                base_slot,
                offset,
                dw_enable: (w0 & 0x3) as u8,
                rel: flag9,
                pred,
                eb,
                swtc,
                mb,
                words: 4,
            })
        }
        other => Err(ProtoError::UnknownVariant(other)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wr64_base_addr_register_map() {
        assert_eq!(qman_wr64_base_addr_lsb(0), Ok(0xa900));
        assert_eq!(qman_wr64_base_addr_msb(0), Ok(0xa904));
        assert_eq!(qman_wr64_base_addr_lsb(15), Ok(0xa978));
        assert_eq!(qman_wr64_base_addr_msb(15), Ok(0xa97c));
        assert_eq!(qman_wr64_base_addr_lsb(16), Err(ProtoError::OutOfRange));
        assert_eq!(qman_wr64_base_addr_msb(16), Err(ProtoError::OutOfRange));
    }

    #[test]
    fn tpc_tensor_register_map() {
        assert_eq!(tpc_tensor_base_addr(0), Ok(0xb5dc));
        assert_eq!(tpc_tensor_base_addr(1), Ok(0xb62c));
        assert_eq!(tpc_tensor_base_addr(15), Ok(0xba8c));
        assert_eq!(tpc_tensor_base_addr(16), Err(ProtoError::OutOfRange));
    }

    #[test]
    fn wreg64_short_matches_tier_b_layout_and_refuses_sign_bit() {
        // Matches audited tpc.rs `pointer`: slot 1 -> 0xb5dc, offset 0, MB=1.
        let pkt = encode_wreg64_short(0xb5dc, 1, 0, false, false, true).unwrap();
        assert_eq!(pkt, [0, PKT_CTL_MB | (0x12 << 24) | (0xb5dc << 8) | (1 << 5)]);
        let dec = decode_wreg64(&pkt).unwrap();
        assert!(!dec.is_long);
        assert_eq!(dec.reg_offset, 0xb5dc);
        assert_eq!(dec.base_slot, 1);
        assert_eq!(dec.offset, 0);
        assert_eq!(dec.dw_enable, WREG64_DW_BOTH);
        assert!(dec.rel && dec.mb && !dec.swtc && !dec.eb);

        // Max non-negative 31-bit offset succeeds.
        let max_short = encode_wreg64_short(0xb018, 15, 0x7fff_ff80, false, true, true).unwrap();
        let dec_max = decode_wreg64(&max_short).unwrap();
        assert_eq!(dec_max.reg_offset, 0xb018);
        assert_eq!(dec_max.base_slot, 15);
        assert_eq!(dec_max.offset, 0x7fff_ff80);
        assert!(dec_max.swtc);

        // Bit 31 set must fail closed on short encoding.
        assert_eq!(
            encode_wreg64_short(0xb018, 0, 0x8000_0000, false, false, true),
            Err(ProtoError::OutOfRange)
        );
        // Out-of-range base slot and unaligned register offset must fail closed.
        assert_eq!(
            encode_wreg64_short(0xb018, 16, 0, false, false, true),
            Err(ProtoError::OutOfRange)
        );
        assert_eq!(
            encode_wreg64_short(0xb01a, 0, 0, false, false, true),
            Err(ProtoError::InvalidAlignment)
        );
    }

    #[test]
    fn wreg64_long_and_auto_handle_over_2gib_offsets() {
        let big = 0x0000_0001_8000_0100u64;
        let auto = encode_wreg64_auto(MME_ARCH_BASE_ADDR_A, 7, big, false, false, true).unwrap();
        let Wreg64Packet::Long(words) = auto else {
            panic!("expected WREG_64_LONG for >= 2 GiB offset");
        };
        assert_eq!(words[0], WREG64_DW_BOTH as u32);
        assert_eq!(
            words[1],
            PKT_CTL_MB | (0x13 << 24) | ((MME_ARCH_BASE_ADDR_A as u32) << 8) | (1 << 9) | (7 << 5)
        );
        assert_eq!(words[2], big as u32);
        assert_eq!(words[3], (big >> 32) as u32);

        let dec = decode_wreg64(&words).unwrap();
        assert!(dec.is_long);
        assert_eq!(dec.reg_offset, MME_ARCH_BASE_ADDR_A);
        assert_eq!(dec.base_slot, 7);
        assert_eq!(dec.offset, big);
        assert_eq!(dec.dw_enable, WREG64_DW_BOTH);
        assert!(dec.rel && dec.mb);

        // Offset == 0x7fff_ffff uses Short; 0x8000_0000 uses Long.
        assert!(matches!(
            encode_wreg64_auto(0xb8d8, 0, 0x7fff_ffff, false, false, true).unwrap(),
            Wreg64Packet::Short(_)
        ));
        assert!(matches!(
            encode_wreg64_auto(0xb8d8, 0, 0x8000_0000, false, false, true).unwrap(),
            Wreg64Packet::Long(_)
        ));

        // Partial dw_enable validation.
        assert_eq!(
            encode_wreg64_long(0xb010, 0, 0, 0, true, false, false, true),
            Err(ProtoError::OutOfRange)
        );
        assert_eq!(
            encode_wreg64_long(0xb010, 0, 0, 4, true, false, false, true),
            Err(ProtoError::OutOfRange)
        );
    }

    #[test]
    fn wr64_base_update_emits_bulk_plus_h6_3262_delay() {
        let addrs = [0x1001_6000_0100_0000u64, 0x1001_6000_0200_0000u64];
        let mut buf = [0u32; 16];
        let n = encode_wr64_base_update(0, &addrs, &mut buf).unwrap();
        assert_eq!(n, wr64_base_update_words(2));
        assert_eq!(n, 10);
        // WREG_BULK 0xa900, size64=2, MB=1
        assert_eq!(buf[0], 2);
        assert_eq!(buf[1], PKT_CTL_MB | (PACKET_WREG_BULK << 24) | (0xa900 << 8));
        assert_eq!(buf[2], addrs[0] as u32);
        assert_eq!(buf[3], (addrs[0] >> 32) as u32);
        assert_eq!(buf[4], addrs[1] as u32);
        assert_eq!(buf[5], (addrs[1] >> 32) as u32);
        // H6-3262 QmanDelay: WREG32(0xa2c8, 1, MB=1) + FENCE(ID_2, dec=1, target=1)
        assert_eq!(&buf[6..10], &encode_qman_delay_h6_3262());

        // Reject empty or overflowing slot range.
        assert_eq!(
            encode_wr64_base_update(0, &[], &mut buf),
            Err(ProtoError::OutOfRange)
        );
        assert_eq!(
            encode_wr64_base_update(15, &addrs, &mut buf),
            Err(ProtoError::OutOfRange)
        );
    }
}
