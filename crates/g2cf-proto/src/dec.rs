// SPDX-License-Identifier: MIT OR Apache-2.0
//! Gaudi 2 fixed-function Video/Image Decoder (`DEC` / `VCMD` / `VC8000D`) ABI.
//!
//! `DEC` is driver-mediated fixed-function hardware (10 VDEC instances: 2 per
//! DCORE across DCORE0..3 plus 2 PCIe shared decoders), **not** a Stage-5 ARC.
//! All multi-byte fields match `upstream dec_abi.h` in little-endian
//! layout.
//!
//! Provenance (Tier B public vendor headers & Linux `habanalabs` driver):
//! - `drivers/accel/habanalabs/common/decoder.c`
//! - `drivers/accel/habanalabs/gaudi2/gaudi2.c`, `gaudi2P.h`
//! - `drivers/accel/habanalabs/include/gaudi2/gaudi2.h`, `gaudi2_async_events.h`
//! - `drivers/accel/habanalabs/include/gaudi2/asic_reg/dcore0_dec0_cmd_{regs,masks}.h`
//! - `drivers/accel/habanalabs/include/gaudi2/asic_reg/dcore0_vdec0_brdg_ctrl_{regs,masks}.h`
//! - `drivers/accel/habanalabs/include/gaudi2/asic_reg/pcie_dec0_cmd_regs.h`
//! - `include/uapi/drm/habanalabs_accel.h`
//! - `coral-sim/header/gaudi2/fs_core/fs_decoder.h`
//! - `specs/gaudi2/asic_reg_structs/vsi_dec_regs.h`
//! - `hl-thunk-open/tests/common/tc.c`

pub mod codec;
pub mod fault;
pub mod vcmd;
pub mod vsi;

#[cfg(test)]
mod tests;

use crate::{ProtoError, mem_map::CFG_BASE};

pub const MAGIC: u32 = 0x3144_3247; // "G2D1"
pub const ABI: u32 = 1;

// Explicit capability bits separating silicon-evidenced paths from simulated codec paths.
pub const CAP_VCMD_WIRE: u32 = 1 << 0;
pub const CAP_DRIVER_MMIO: u32 = 1 << 1;
pub const CAP_LOSSFREE_IRQ: u32 = 1 << 2;
pub const CAP_RREG_SOB_SYNC: u32 = 1 << 3;
pub const CAP_JPEG_SIM: u32 = 1 << 4;
pub const CAP_PP_SIM: u32 = 1 << 5;
pub const CAP_VIDEO_HDR_PLAN: u32 = 1 << 6;
pub const CAP_JPEG_HW_VERIFIED: u32 = 1 << 8;
pub const CAP_PP_HW_VERIFIED: u32 = 1 << 9;
pub const CAP_H264_HW_VERIFIED: u32 = 1 << 10;
pub const CAP_HEVC_HW_VERIFIED: u32 = 1 << 11;
pub const CAP_VP9_HW_VERIFIED: u32 = 1 << 12;

pub const CAPS_DEFAULT: u32 = CAP_VCMD_WIRE
    | CAP_DRIVER_MMIO
    | CAP_LOSSFREE_IRQ
    | CAP_RREG_SOB_SYNC
    | CAP_JPEG_SIM
    | CAP_PP_SIM
    | CAP_VIDEO_HDR_PLAN;

// Hardware topology constants (Tier B).
pub const DEC_COUNT: u32 = 10;
pub const DEC_DCORE_COUNT: u32 = 8;
pub const DEC_PER_DCORE: u32 = 2;
pub const DEC_PCIE_COUNT: u32 = 2;
pub const DEC_PCIE_SHIFT: u32 = 8;
pub const DEC_FULL_MASK: u32 = 0x3FF;
pub const DEC_PCIE_MASK: u32 = 0x300;
pub const DEC_MAX_FAULTY: u32 = 1;
pub const DEC_BINNED_DISABLED_CORE: u32 = 9;

pub const DCORE0_CMD_BASE: u32 = 0x041E_0000;
pub const DCORE_STRIDE: u32 = 0x0020_0000;
pub const VDEC_STRIDE: u32 = 0x0001_0000;
pub const PCIE0_CMD_BASE: u32 = 0x04F0_0000;
pub const PCIE_STRIDE: u32 = 0x0001_0000;
pub const BLOCK_SIZE: u32 = 0x1000;

// Sub-block offsets from each decoder's CMD_BASE.
pub const SUB_VCMD: u16 = 0x0000;
pub const SUB_VSI_DEC: u16 = 0x1000;
pub const SUB_VSI_L2C: u16 = 0x2000;
pub const SUB_BRDG_CTRL: u16 = 0x3000; // privileged
pub const SUB_CTRL: u16 = 0x4000; // privileged
pub const SUB_MSTR_IF: u16 = 0x5000; // privileged

// Alignment & hardware constraints (Tier B: tc.c, gaudi2.c, fs_decoder.h).
pub const CB_ALIGN: u64 = 64;
pub const PACKET_ALIGN: usize = 8;
pub const LBW_ALIGN: u64 = 16; // NIC-400 ECO: LSB nibble must be 0
pub const QTABLE_ALIGN: u64 = 4; // SWREG175 sw_qtable_base_lsb[31:2]
pub const CBX_SIZE: u32 = 8;
pub const JPEG_PROG_TABLE_BYTES: u32 = 888;
pub const JPEG_QTABLE_1COMP_BYTES: usize = 412;
pub const JPEG_QTABLE_3COMP_BYTES: usize = 540;
pub const JPEG_QTABLE_ALIGNED_BYTES: usize = 544;
pub const JPEG_AC_SYM_SLOTS: usize = 162;
pub const JPEG_DC_SYM_SLOTS: usize = 12;
pub const VC8000D_HW_PRODUCT_ID: u16 = 0x8001;
pub const LANCZOS_TABLE_BYTES: u32 = 1280 * 1024;
pub const RESET_TIMEOUT_US: u32 = 10_000;
pub const DEFAULT_TIMEOUT_CYCLES: u32 = 500_000_000;

// Interrupt & Sync Manager 0 reservations (Tier B: gaudi2P.h, gaudi2.c).
pub const MSIX_BASE: u32 = 1; // GAUDI2_IRQ_NUM_DCORE0_DEC0_NRM
pub const MSIX_STRIDE: u32 = 2; // +0 normal, +1 abnormal
pub const MSIX_ENTRIES: u32 = 20;
pub const COMMON_DEC_IRQ_ID: u32 = 0xFFE; // HL_COMMON_DEC_INTERRUPT_ID
pub const SM0_SOB_NRM_FIRST: u32 = 65;
pub const SM0_SOB_ABNRM_FIRST: u32 = 75;
pub const SM0_MON_NRM_FIRST: u32 = 65; // 3 monitors per core
pub const SM0_MON_ABNRM_FIRST: u32 = 95; // 3 monitors per core
pub const SM0_SOB_BASE_OFF: u32 = 0x0410_0000; // mmDCORE0_SYNC_MNGR_OBJS_SOB_OBJ_0

// Async event bases (Tier B: gaudi2_async_events.h).
pub const EVENT_VCD_ECC_SERR_BASE: u16 = 295;
pub const EVENT_L2C_ECC_SERR_BASE: u16 = 305;
pub const EVENT_VCD_ECC_DERR_BASE: u16 = 315;
pub const EVENT_L2C_ECC_DERR_BASE: u16 = 325;
pub const EVENT_AXI_ERR_RESP_BASE: u16 = 572;
pub const EVENT_SPI_BASE: u16 = 896; // stride 2: +0 SPI, +1 BMON_SPMU

/// Explicit maturity/evidence gate for every DEC capability.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum CapabilityLevel {
    /// Command shape from Tier B public driver and hl-thunk sources for
    /// opt-in driver-mediated live silicon execution via `HL_MEM_OP_MAP_BLOCK`.
    RegisterProbe = 1,
    /// Evidenced VCMD/VSI_DEC register map + executable reference simulation;
    /// blocked from live silicon until codec-internal table/enum layout is
    /// independently verified from Hantro/VeriSilicon VC8000D DWL sources.
    SimulatedWithUnverifiedTableLayout = 2,
    /// Bounded header/geometry/surface planning only; neither simulated nor
    /// hardware frame execution is supported.
    MetadataAndRegisterMapOnly = 3,
}

/// Hardware location of one Gaudi 2 decoder core.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecLocation {
    Dcore { dcore: u8, instance: u8 },
    PcieShared { instance: u8 },
}

/// Validated Gaudi 2 fixed-function DEC core identity (`0..=9`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct DecCore(u8);

impl DecCore {
    pub const fn new(id: u32) -> Result<Self, ProtoError> {
        if id >= DEC_COUNT {
            Err(ProtoError::OutOfRange)
        } else {
            Ok(Self(id as u8))
        }
    }

    #[must_use]
    pub const fn id(self) -> u32 {
        self.0 as u32
    }

    #[must_use]
    pub const fn bit(self) -> u32 {
        1u32 << self.0
    }

    #[must_use]
    pub const fn location(self) -> DecLocation {
        if (self.0 as u32) < DEC_DCORE_COUNT {
            DecLocation::Dcore {
                dcore: self.0 / (DEC_PER_DCORE as u8),
                instance: self.0 % (DEC_PER_DCORE as u8),
            }
        } else {
            DecLocation::PcieShared {
                instance: self.0 - (DEC_DCORE_COUNT as u8),
            }
        }
    }

    /// Offset of this core's `VSI_CMD` (VCMD) block from `CFG_BASE`.
    #[must_use]
    pub const fn cmd_base_offset(self) -> u32 {
        let id = self.0 as u32;
        if id < DEC_DCORE_COUNT {
            let dcore = id / DEC_PER_DCORE;
            let inst = id % DEC_PER_DCORE;
            DCORE0_CMD_BASE + dcore * DCORE_STRIDE + inst * VDEC_STRIDE
        } else {
            let pcie_idx = id - DEC_DCORE_COUNT;
            PCIE0_CMD_BASE + pcie_idx * PCIE_STRIDE
        }
    }

    /// Full configuration-space address passed to `HL_MEM_OP_MAP_BLOCK`.
    #[must_use]
    pub const fn cmd_block_addr(self) -> u64 {
        CFG_BASE + self.cmd_base_offset() as u64
    }

    /// Offset of `VSI_DEC` (VC8000D) register block from `CFG_BASE`.
    #[must_use]
    pub const fn vsi_base_offset(self) -> u32 {
        self.cmd_base_offset() + SUB_VSI_DEC as u32
    }

    /// Offset of `VSI_L2C` block from `CFG_BASE`.
    #[must_use]
    pub const fn l2c_base_offset(self) -> u32 {
        self.cmd_base_offset() + SUB_VSI_L2C as u32
    }

    /// Offset of privileged `VDEC_BRDG_CTRL` block from `CFG_BASE`.
    #[must_use]
    pub const fn brdg_ctrl_base_offset(self) -> u32 {
        self.cmd_base_offset() + SUB_BRDG_CTRL as u32
    }

    /// User-space wait interrupt ID for `HL_WAIT_CS_FLAGS_INTERRUPT` (`0..=9`).
    #[must_use]
    pub const fn user_irq_id(self) -> u32 {
        self.0 as u32
    }

    /// PCIe MSI-X vector index for normal completion interrupt.
    #[must_use]
    pub const fn msix_normal(self) -> u32 {
        MSIX_BASE + MSIX_STRIDE * (self.0 as u32)
    }

    /// PCIe MSI-X vector index for abnormal error interrupt.
    #[must_use]
    pub const fn msix_abnormal(self) -> u32 {
        self.msix_normal() + 1
    }

    /// Reserved DCORE0 Sync Manager SOB index for normal / abnormal IRQ routing.
    #[must_use]
    pub const fn reserved_sob_normal(self) -> u32 {
        SM0_SOB_NRM_FIRST + (self.0 as u32)
    }

    #[must_use]
    pub const fn reserved_sob_abnormal(self) -> u32 {
        SM0_SOB_ABNRM_FIRST + (self.0 as u32)
    }

    /// First reserved DCORE0 Sync Manager monitor (3 consecutive monitors per core).
    #[must_use]
    pub const fn reserved_mon_normal_first(self) -> u32 {
        SM0_MON_NRM_FIRST + 3 * (self.0 as u32)
    }

    #[must_use]
    pub const fn reserved_mon_abnormal_first(self) -> u32 {
        SM0_MON_ABNRM_FIRST + 3 * (self.0 as u32)
    }

    /// HBW / LBW RAZWI initiator router index (`0..31` = `dcore * 8 + rtr`).
    /// Tier B: `gaudi2.c:2369-2377`.
    #[must_use]
    pub const fn hbw_router_id(self) -> u8 {
        const TABLE: [u8; 10] = [0, 0, 15, 15, 16, 16, 31, 31, 0, 0];
        TABLE[self.0 as usize]
    }

    #[must_use]
    pub const fn lbw_router_id(self) -> u8 {
        const TABLE: [u8; 10] = [1, 1, 14, 14, 17, 17, 30, 30, 0, 0];
        TABLE[self.0 as usize]
    }

    /// RAZWI initiator `(x_low, y_low, x_high)` coordinates (`gaudi2.c:186-206`).
    #[must_use]
    pub const fn razwi_coords(self) -> (u8, u8, u8) {
        const TABLE: [(u8, u8, u8); 10] = [
            (2, 4, 0),
            (2, 4, 4),
            (17, 4, 18),
            (17, 4, 14),
            (2, 11, 0),
            (2, 11, 4),
            (17, 11, 18),
            (17, 11, 14),
            (2, 4, 6),
            (2, 4, 7),
        ];
        TABLE[self.0 as usize]
    }

    /// Async event IDs (`gaudi2_async_events.h`).
    #[must_use]
    pub const fn event_vcd_ecc_serr(self) -> u16 {
        EVENT_VCD_ECC_SERR_BASE + self.0 as u16
    }

    #[must_use]
    pub const fn event_l2c_ecc_serr(self) -> u16 {
        EVENT_L2C_ECC_SERR_BASE + self.0 as u16
    }

    #[must_use]
    pub const fn event_vcd_ecc_derr(self) -> u16 {
        EVENT_VCD_ECC_DERR_BASE + self.0 as u16
    }

    #[must_use]
    pub const fn event_l2c_ecc_derr(self) -> u16 {
        EVENT_L2C_ECC_DERR_BASE + self.0 as u16
    }

    #[must_use]
    pub const fn event_axi_err_resp(self) -> u16 {
        EVENT_AXI_ERR_RESP_BASE + self.0 as u16
    }

    #[must_use]
    pub const fn event_spi(self) -> u16 {
        EVENT_SPI_BASE + 2 * self.0 as u16
    }

    /// Check whether this core is enabled under a validated `decoder_enabled_mask`.
    pub const fn is_enabled_in(self, enabled_mask: u32) -> Result<bool, ProtoError> {
        if enabled_mask & !DEC_FULL_MASK != 0 {
            Err(ProtoError::OutOfRange)
        } else {
            Ok((enabled_mask & self.bit()) != 0)
        }
    }
}

/// Validate `decoder_mask` and `binning_mask` per `gaudi2_set_dec_binning_masks`
/// (`gaudi2.c:3197-3238`), failing closed on any out-of-range bits, coexisting
/// partial mask + binning mask, or `> 1` faulty binned core.
pub const fn validate_decoder_masks(
    decoder_mask: u32,
    binning_mask: u32,
) -> Result<u32, ProtoError> {
    if (decoder_mask & !DEC_FULL_MASK) != 0 || (binning_mask & !DEC_FULL_MASK) != 0 {
        return Err(ProtoError::OutOfRange);
    }
    if decoder_mask != DEC_FULL_MASK {
        if binning_mask != 0 {
            return Err(ProtoError::OutOfRange);
        }
        return Ok(decoder_mask);
    }
    if binning_mask.count_ones() > DEC_MAX_FAULTY {
        return Err(ProtoError::OutOfRange);
    }
    if binning_mask != 0 {
        Ok(DEC_FULL_MASK & !(1u32 << DEC_BINNED_DISABLED_CORE))
    } else {
        Ok(DEC_FULL_MASK)
    }
}

/// DCORE0 Sync Manager SOB physical/CFG address (`mmDCORE0_SYNC_MNGR_OBJS_SOB_OBJ_0 + 4*sob`).
pub const fn sm0_sob_cfg_addr(sob_id: u32) -> Result<u64, ProtoError> {
    if sob_id >= 8192 {
        Err(ProtoError::OutOfRange)
    } else {
        Ok(CFG_BASE + SM0_SOB_BASE_OFF as u64 + (sob_id as u64) * 4)
    }
}
