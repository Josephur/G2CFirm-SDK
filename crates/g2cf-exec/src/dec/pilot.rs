// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline-only, fixed, fully preflighted VC8000D baseline JPEG grayscale
//! diagnostic command plan, independent wire disassembler, reference decoder,
//! and zero-trust output/retirement verifier for Gaudi 2 (`HL-225` / `HL-205`).
//!
//! # Strict Safety & Scope Guarantees
//!
//! - **Offline only:** This module never opens `/dev/accel`, never executes
//!   `ioctl`/`mmap`, contains zero `unsafe` code, and never weakens or bypasses
//!   the live [`CapabilityLevel::RegisterProbe`] gate in [`crate::dec::driver`].
//! - **Bounded geometry proof:** Tier C `libhvldec.so` (1.24.1-482,
//!   `JpegDecInit` / `DAT_001fb018` / `JpegDecGetImageInfo`) enforces
//!   `min_width = 48, min_height = 48` on VC8000D (`build_id = 0x1f84`).
//!   Therefore **16x16 is rejected fail-closed** as unproved on silicon, and
//!   **48x48 YUV400 grayscale** (3x3 16px macroblocks = 6x6 8x8 blocks) is
//!   implemented as the smallest proved bounded diagnostic geometry.
//! - **Explicit promotion blockers:** [`UNRESOLVED_PROMOTION_ASSUMPTIONS`]
//!   enumerates every assumption that still requires Tier A silicon
//!   qualification before any live hardware promotion.

use crate::dec::{Error, GUARD_BYTE, PinnedSpan, STATUS_POISON_U32};
use g2cf_proto::dec::codec::{
    JPEG_ZIGZAG_TO_NATURAL, pack_jpeg_swreg5, pack_jpeg_swreg7, pack_jpeg_swreg8_dri,
    pack_jpeg_swreg12_sync, pack_jpeg_swreg15_slice, pack_jpeg_vlc_regs,
    pack_vc8000d_jpeg_qtable_blob, unpack_vc8000d_jpeg_qtable_words,
};
use g2cf_proto::dec::fault::WorkState;
use g2cf_proto::dec::vcmd::{
    self, CbSummary, CbWriter, OPERATIONAL_REGS, Opcode, REG_HW_VERSION, validate_cb,
};
use g2cf_proto::dec::vsi::{
    self, DecMode, JpegSampling, pack_crop_xy, pack_stride_reg, pack_swreg2_dev_cfg, pack_swreg3,
    pack_swreg4, pack_wh, vcmd_addr,
};
use g2cf_proto::dec::{
    CB_ALIGN, CapabilityLevel, DEC_FULL_MASK, DecCore, JPEG_QTABLE_1COMP_BYTES, SUB_VSI_DEC,
    VC8000D_HW_PRODUCT_ID,
};
use g2cf_proto::mem_map::{CFG_BASE, DRAM_PHYS_BASE};
use g2cf_proto::read_u32_le;
use std::fmt;

#[cfg(test)]
mod tests;

// =========================================================================
// Tier A / Tier B / Tier C Hardware & Protocol Constants
// =========================================================================

/// Exact Tier A HL-225 DEC0 VCMD hardware version (`SWREG0`).
pub const EXPECTED_VCMD_VERSION: u32 = 0x4342_1103;

/// Exact Tier A HL-225 DEC0 VC8000D build ID (`VSI_DEC SWREG309`).
/// Matches `libhvldec.so` `feature_list` entry #5 (`0x1f84`, `pp_version = 4`,
/// 128-bit stream alignment, 64-bit AXI master address width).
pub const REQUIRED_VSI_BUILD_ID: u32 = 0x0000_1F84;

/// Exact Tier A HL-225 DEC0 synthesis census (`SWREG` `[0, 2, 50, 54, 56, 57,
/// 61, 260, 309, 313]`) matching Tier B `block_vsi_dec_defaults[]` bit-for-bit.
pub const HL225_DEC0_TIER_A_SYNTHESIS: [u32; 10] = [
    0x8001_8000, // SWREG0  : VC8000D product 0x8001, rev 0x8000
    0x0000_0454, // SWREG2  : reset snapshot (clk_gate_e=1, rsvd0/drm_e/rsvd1=1, swaps=0)
    0x0052_1E00, // SWREG50 : max_owidth=7680, HJPEG_PROF[17]=1, H264_H10P[20]=1, PJPEG[22]=1
    0x000A_0400, // SWREG54 : legacy ADDR64[5]=0, ASYNC_AXI[10]=1, RFC[18:17]=1, WEBP[19]=1
    0x4890_10E0, // SWREG56 : max_oheight=4320, ADDR_M_W[20]=1, AXI[24:23]=1, HEVC=2, VP9=2
    0xFFFF_FFFF, // SWREG57 : decoder fuses all enabled
    0xFFFF_FFFF, // SWREG61 : PP fuses all enabled
    0xC800_0000, // SWREG260: PP_EXIST[31]=1, DOWN_LEVEL=2, CROP_EXIST[27]=1, P010[25]=0
    0x0000_1F84, // SWREG309: build ID 0x1f84
    0x0000_0000, // SWREG313: SYNTH7 reserved
];

/// Minimum JPEG width enforced by Tier C `libhvldec.so` (`DAT_001fb018` in
/// `JpegDecInit`, checked in `JpegDecGetImageInfo`). 16x16 is below this floor.
pub const VC8000D_JPEG_MIN_WIDTH: u32 = 48;

/// Minimum JPEG height enforced by Tier C `libhvldec.so` (`DAT_001fb018`).
pub const VC8000D_JPEG_MIN_HEIGHT: u32 = 48;

/// Smallest proved bounded diagnostic pilot width (3x 16px MBs = 6x 8px CBs).
pub const PILOT_WIDTH: u32 = 48;

/// Smallest proved bounded diagnostic pilot height (3x 16px MBs = 6x 8px CBs).
pub const PILOT_HEIGHT: u32 = 48;

/// Diagnostic Y output stride (bytes/row). 128B satisfies 16B (128-bit AXI bus),
/// 64B, and 128B cacheline alignment while preserving an 80-byte inter-row
/// guard zone (`[48..128)`) on every scanline to detect stride/width faults.
pub const PILOT_Y_STRIDE: u32 = 128;

/// Active Y surface span (`PILOT_HEIGHT * PILOT_Y_STRIDE = 6144` bytes).
pub const PILOT_Y_SURFACE_BYTES: usize = (PILOT_HEIGHT as usize) * (PILOT_Y_STRIDE as usize);

/// Total page-aligned Y buffer span (`2 * 4096 = 8192` bytes: 6144B surface +
/// 2048B trailing page guard, preceded by a dedicated 4096B leading guard page
/// when allocated in a guarded 3-page region).
pub const PILOT_Y_BUFFER_BYTES: u64 = 8192;

/// Maximum bounded offline JPEG file size accepted by the 48x48 diagnostic pilot
/// (`64 KiB`, ~28x the 2,304-byte uncompressed Y plane, leaving ample headroom for
/// APP/EXIF/COM metadata while keeping offline buffers strictly bounded).
pub const PILOT_MAX_JPEG_BYTES: usize = 64 * 1024;

/// Minimum 16-byte (128-bit) stream base alignment for `build_id = 0x1f84`
/// (Tier C `feature_list[0x1f84].word[55] == 1` / `FUN_0019cff0`).
pub const PILOT_STREAM_ALIGN: u64 = 16;

/// Strict 64-byte alignment enforced on `qtable_base` (`SWREG174/175`),
/// strictly stronger than the 16-byte bus minimum.
pub const PILOT_QTABLE_ALIGN: u64 = 64;

/// Minimum qtable/Huffman DMA buffer allocation (`0x220 = 544` bytes per Tier C
/// `JpegDecAllocateResidual`, 64-byte aligned, holding 412B packed YUV400 table
/// + 132B zero-padded tail).
pub const PILOT_QTABLE_BUFFER_BYTES: u64 = 544;

/// Size of the guarded VSI status readback region (8 `u32` words = 32B payload
/// + 32B trailing guard = 64B).
pub const PILOT_VSI_STATUS_BYTES: u64 = 64;

/// VSI status readback word count captured by CB0 `RREG` packets.
pub const PILOT_VSI_STATUS_WORDS: usize = 8;

/// Fixed 2-CB command buffer allocation size (one 4 KiB page).
pub const PILOT_CB_BUFFER_BYTES: u64 = 4096;

/// Fixed VCMD status dump allocation size (one 4 KiB page).
pub const PILOT_VCMD_STATUS_BYTES: u64 = 4096;

/// Tier B + C `DWLEnableCmdBuf` / `CWLCollectStallData` interrupt mask for
/// `VSI_DEC` normal completion (`bit 8`, NOT `0x0001`).
pub const VCMD_STALL_MASK_VSI_DEC: u16 = vcmd::STALL_MASK_VSI_DEC;

/// Tier C `libhvldec.so` `.data` default `dec_tab_swap = 3` (8+16-bit = 32-bit
/// word byte-swap), mandatory whenever `qtable_base` words are packed big-endian
/// per `FUN_00199070` / `pack_vc8000d_jpeg_qtable_blob`.
pub const PILOT_TAB_SWAP: u8 = 3;

/// Tier C `SetCommonConfigRegs` / `DWLEnableCmdBuf` defaults for `SWREG58`:
/// `sw_dec_max_burst = 16`, `sw_dec_buswidth = 2` (128-bit).
pub const PILOT_SWREG58_DEFAULT: u32 = (2u32 << 8) | 16u32;

/// Tier C `SetCommonConfigRegs` `SWREG265` default: `rd_ostd = 0x40`,
/// `wr_ostd = 0x40`, `axi_wr_4k_dis = 0`, `arqos = 0`, `awqos = 0`.
pub const PILOT_SWREG265_DEFAULT: u32 = (0x40u32 << 18) | (0x40u32 << 8);

/// Tier B `vsi_dec_regs.h` `SWREG266` with `sw_wr_shaper_bypass = 1` (`bit 10`)
/// matching `SWREG3.sw_l2_shaper_e = 0`.
pub const PILOT_SWREG266_BYPASS_SHAPER: u32 = 1u32 << 10;

/// Tier C `libhvldec.so` `.data` `dec_timeout_cycles = 0x0050_0000` with
/// override enable (`bit 31`) for `SWREG318` and `SWREG319`.
pub const PILOT_TIMEOUT_OVERRIDE_WORD: u32 = 0x8050_0000;

/// Tier C `PpUnitSetIntConfig` monochrome 8-bit unpacked `sw_pp_out_format = 4`
/// encoded in `SWREG322[22:18]` (see [`UNRESOLVED_PROMOTION_ASSUMPTIONS`]).
pub const PILOT_PP0_FMT_MONOCHROME_8B: u8 = 4;

// Additional Tier B VSI_DEC register offsets (`specs/gaudi2/asic_reg_structs/vsi_dec_regs.h`)
// not yet re-exported by `g2cf-proto`.
pub const SWREG60_AXI_ID_BASE: u16 = 0x0F0;
pub const SWREG265_AXI4_MISC: u16 = 0x424;
pub const SWREG266_CFG_MISC: u16 = 0x428;
pub const SWREG319_TIMEOUT: u16 = 0x4FC;

// Tier B `SWREG3` control bits (`vsi_dec_regs.h`).
const SWREG3_SLICE_DEC_DIS: u32 = 1 << 6;

// Tier B `SWREG1` error / abnormal interrupt bits (any set bit fails verification).
pub const VSI_SWREG1_FAULT_MASK: u32 = vsi::IRQ_STRM_CORRUPTED
    | vsi::IRQ_ABORT_INT
    | vsi::IRQ_BUS_INT
    | vsi::IRQ_BUFFER_INT
    | vsi::IRQ_ASO_INT
    | vsi::IRQ_ERROR_INT
    | vsi::IRQ_TIMEOUT
    | vsi::IRQ_EXT_TIMEOUT_INT;

/// Explicit catalog of unresolved Tier B/C assumptions that currently block
/// promoting this diagnostic pilot to live silicon execution without a
/// dedicated, hardware-owner-approved live qualification step.
pub const UNRESOLVED_PROMOTION_ASSUMPTIONS: &[(&str, &str)] = &[
    (
        "PP0_MONOCHROME_OUT_FORMAT_ENCODING",
        "Tier C PpUnitSetIntConfig sets internal format=4 for monochrome 8-bit and DWLEnableCmdBuf 0x1f84 always uses PP0 (SWREG3.sw_dec_out_dis=1), omitting SWREG64/65/314. Exact silicon acceptance of SWREG322.sw_pp_out_format=4 with SWREG320=0x1 (tile_e=0) and SWREG321=0 has not yet been confirmed by a Tier A pixel readback on HL-225.",
    ),
    (
        "VSI_DEC_HOST_PMMU_VS_HBM",
        "Tier B gaudi2_mmu_vdec_*_prepare programs all 5 VDEC AXUSER ports with user ASID and mmu_bp=0, and Tier A live-probe/live-synth proved VCMD CB/RREG DMA on host PMMU USERPTR pages (0xFFF0_...). However, libhvldec.so defaults media buffers (stream/qtable/output) to HBM (synDeviceMalloc, 0x1001_...). VSI_DEC HBW burst DMA to host USERPTR vs HBM requires explicit Tier A verification; preflight therefore defaults to requiring HBM VAs for media buffers unless explicitly relaxed for offline tests.",
    ),
    (
        "SWREG2_RESERVED_RESET_BITS",
        "Tier A HL-225 DEC0 reads SWREG2=0x0000_0454 at reset (SW_RSVD0[2]=1, SW_DRM_E[4]=1, SW_RSVD1[6]=1, SW_DEC_CLK_GATE_E[10]=1). Tier C JpegDecResetRegs zeroes the shadow array before SetCommonConfigRegs, writing 0x0000_3400 (clearing bits 2/4/6 and setting tab_swap=3, clk_gate_e=1). That bits 2/4/6 are safely zeroable via VCMD WREG on HL-225 is Tier C evidenced, not yet Tier A observed.",
    ),
    (
        "SWREG1_POST_RREG_CLEAR_AND_STALL_WIRING",
        "Tier C DWLEnableCmdBuf uses STALL(0x0100) for VSI_DEC normal completion and omits an explicit SWREG1 clear because the next job overwrites SWREG1. This pilot emits WREG SWREG1=0 after RREG status capture to leave the core quiescent; both STALL(0x0100) wakeup and clean SWREG1=0 W0-clear need Tier A confirmation on HL-225.",
    ),
    (
        "DRIVER_DROP_QUIESCE_ON_VSI_HANG",
        "The register probe retains mappings on uncertain VCMD retirement. A live codec additionally needs a verified recovery protocol that quiesces VSI_DEC and its output DMA on faults.",
    ),
    (
        "MIN_GEOMETRY_16X16_UNPROVED",
        "Tier C libhvldec.so (DAT_001fb018) enforces min_width=48, min_height=48 for VC8000D JPEG. Whether HL-225 RTL accepts 16x16 below software limits is unproved; 16x16 is rejected fail-closed and 48x48 is the smallest proved bounded geometry.",
    ),
];

// =========================================================================
// Pilot Errors & Diagnostics
// =========================================================================

/// Detailed fail-closed errors returned by the offline JPEG pilot planner,
/// preflight auditor, reference decoder, and zero-trust output verifier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PilotError {
    /// Core ID is invalid or disabled in the supplied `decoder_enabled_mask`.
    DisabledCore { core_id: u32, enabled_mask: u32 },
    /// Synthesis census failed a mandatory VC8000D `0x1f84` JPEG/PP0 check.
    SynthesisMismatch(&'static str),
    /// Requested dimensions are below the proved VC8000D floor (`48x48`) or
    /// violate fixed pilot geometry bounds.
    BelowMinGeometry {
        width: u32,
        height: u32,
        min_width: u32,
        min_height: u32,
    },
    /// Geometry is not a valid multiple of 16px or exceeds fixed pilot bounds.
    UnsupportedGeometry { width: u32, height: u32 },
    /// JPEG bitstream failed ITU-T T.81 Baseline SOF0 grayscale validation.
    InvalidBitstream(&'static str),
    /// Buffer VA, length, alignment, address-space policy, or non-aliasing failed.
    BufferLayout(&'static str),
    /// Wire command buffer encoding, validation, or packet-level audit failed.
    WireAudit(&'static str),
    /// Retirement status, VSI status, or VCMD AXI accounting failed verification.
    Retirement(&'static str),
    /// A guard byte (leading, trailing, CB tail, status tail, or row tail) was modified.
    GuardCorrupted { region: &'static str, offset: usize },
    /// Decoded pixel mismatched the independent baseline JPEG reference beyond tolerance.
    PixelMismatch {
        x: u32,
        y: u32,
        expected: u8,
        observed: u8,
        max_abs_diff: u8,
    },
    /// Underlying `dec::Error` propagation.
    Dec(Error),
}

impl fmt::Display for PilotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DisabledCore {
                core_id,
                enabled_mask,
            } => write!(
                f,
                "DEC core {core_id} is not enabled in mask {enabled_mask:#05x}"
            ),
            Self::SynthesisMismatch(msg) => write!(f, "VC8000D synthesis check failed: {msg}"),
            Self::BelowMinGeometry {
                width,
                height,
                min_width,
                min_height,
            } => write!(
                f,
                "geometry {width}x{height} is below proved VC8000D JPEG floor {min_width}x{min_height}"
            ),
            Self::UnsupportedGeometry { width, height } => {
                write!(f, "unsupported pilot JPEG geometry {width}x{height}")
            }
            Self::InvalidBitstream(msg) => write!(f, "invalid baseline grayscale JPEG: {msg}"),
            Self::BufferLayout(msg) => write!(f, "buffer layout/alignment error: {msg}"),
            Self::WireAudit(msg) => write!(f, "VCMD wire audit failed: {msg}"),
            Self::Retirement(msg) => write!(f, "retirement/status check failed: {msg}"),
            Self::GuardCorrupted { region, offset } => {
                write!(f, "guard byte corrupted in {region} at offset {offset}")
            }
            Self::PixelMismatch {
                x,
                y,
                expected,
                observed,
                max_abs_diff,
            } => write!(
                f,
                "pixel mismatch at ({x},{y}): expected {expected}, got {observed} (limit {max_abs_diff})"
            ),
            Self::Dec(e) => write!(f, "dec error: {e}"),
        }
    }
}

impl std::error::Error for PilotError {}

impl From<Error> for PilotError {
    fn from(value: Error) -> Self {
        Self::Dec(value)
    }
}

pub type PilotResult<T> = std::result::Result<T, PilotError>;

// =========================================================================
// Synthesis Verification (Reconciling Legacy G1/G2 vs VC8000D 0x1f84 Bits)
// =========================================================================

/// Complete VC8000D synthesis & fuse verification decoded directly from the
/// 10-word Tier A census (`SWREG` `[0, 2, 50, 54, 56, 57, 61, 260, 309, 313]`).
///
/// Unlike `g2cf_proto::dec::vsi::SynthCaps::from_regs` (which only checks
/// legacy G1/G2 `SWREG50[28]` and `SWREG54[5]`), this decoder verifies both
/// legacy bits AND the authoritative VC8000D fields (`SWREG50[17] HJPEG_PROF`,
/// `SWREG56[20] ADDR_M_W`, `SWREG57` / `SWREG61` fuses, and `SWREG309 = 0x1f84`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PilotSynthesis {
    pub raw: [u32; 10],
    pub product_id: u16,
    pub hw_rev: u16,
    pub swreg2_clk_gate_e: bool,
    pub swreg2_reset_swaps_zero: bool,
    pub max_width: u16,
    pub max_height: u16,
    pub legacy_jpeg_prof: bool,
    pub hjpeg_prof: bool,
    pub pjpeg_exist: bool,
    pub h264_high10p_prof: bool,
    pub legacy_addr64: bool,
    pub addr_m_w_64: bool,
    pub async_axi_master: bool,
    pub master_bus_axi: bool,
    pub fuse_hjpeg: bool,
    pub fuse_jpeg: bool,
    pub fuse_pp: bool,
    pub pp_exist: bool,
    pub pp_crop_exist: bool,
    pub pp_down_level: u8,
    pub pp_p010_exist: bool,
    pub build_id: u32,
    pub synth7: u32,
}

impl PilotSynthesis {
    /// Decode all 10 Tier A/B synthesis words.
    #[must_use]
    pub const fn decode(raw: [u32; 10]) -> Self {
        let sw0 = raw[0];
        let sw2 = raw[1];
        let sw50 = raw[2];
        let sw54 = raw[3];
        let sw56 = raw[4];
        let sw57 = raw[5];
        let sw61 = raw[6];
        let sw260 = raw[7];
        let sw309 = raw[8];
        let sw313 = raw[9];
        Self {
            raw,
            product_id: (sw0 >> 16) as u16,
            hw_rev: (sw0 & 0xFFFF) as u16,
            swreg2_clk_gate_e: ((sw2 >> 10) & 1) != 0,
            swreg2_reset_swaps_zero: (sw2 & 0xFFF0_F000) == 0,
            max_width: (sw50 & 0xFFFF) as u16,
            max_height: (sw56 & 0x7FFF) as u16,
            legacy_jpeg_prof: ((sw50 >> 28) & 1) != 0,
            hjpeg_prof: ((sw50 >> 17) & 1) != 0,
            pjpeg_exist: ((sw50 >> 22) & 1) != 0,
            h264_high10p_prof: ((sw50 >> 20) & 1) != 0,
            legacy_addr64: ((sw54 >> 5) & 1) != 0,
            addr_m_w_64: ((sw56 >> 20) & 1) != 0,
            async_axi_master: ((sw54 >> 10) & 1) != 0,
            master_bus_axi: ((sw56 >> 23) & 3) == 1,
            fuse_hjpeg: ((sw57 >> 7) & 1) != 0,
            fuse_jpeg: ((sw57 >> 27) & 1) != 0,
            fuse_pp: ((sw61 >> 31) & 1) != 0,
            pp_exist: ((sw260 >> 31) & 1) != 0,
            pp_crop_exist: ((sw260 >> 27) & 1) != 0,
            pp_down_level: ((sw260 >> 29) & 3) as u8,
            pp_p010_exist: ((sw260 >> 25) & 1) != 0,
            build_id: sw309,
            synth7: sw313,
        }
    }

    /// True when VC8000D JPEG decoding is supported (`HJPEG_PROF` or legacy `JPEG_PROF`).
    #[must_use]
    pub const fn jpeg_supported(&self) -> bool {
        self.hjpeg_prof || self.legacy_jpeg_prof
    }

    /// True when 64-bit AXI master addressing is supported (`ADDR_M_W` or legacy `ADDR64`).
    #[must_use]
    pub const fn addr64_supported(&self) -> bool {
        self.addr_m_w_64 || self.legacy_addr64
    }

    /// Fail-closed check that the synthesis snapshot matches a Gaudi 2 VC8000D
    /// `0x1f84` decoder capable of executing the PP0 JPEG grayscale pilot.
    pub fn validate_for_pilot(&self) -> PilotResult<()> {
        if self.product_id != VC8000D_HW_PRODUCT_ID {
            return Err(PilotError::SynthesisMismatch(
                "SWREG0 product_id is not VC8000D (0x8001)",
            ));
        }
        if self.build_id != REQUIRED_VSI_BUILD_ID {
            return Err(PilotError::SynthesisMismatch(
                "SWREG309 build_id is not 0x0000_1f84",
            ));
        }
        if !self.hjpeg_prof {
            return Err(PilotError::SynthesisMismatch(
                "SWREG50[17] SW_DEC_HJPEG_PROF is 0",
            ));
        }
        if !self.fuse_hjpeg {
            return Err(PilotError::SynthesisMismatch(
                "SWREG57[7] FUSE_DEC_HJPEG is 0",
            ));
        }
        if !self.addr_m_w_64 {
            return Err(PilotError::SynthesisMismatch(
                "SWREG56[20] SW_DEC_ADDR_M_W (64-bit master addressing) is 0",
            ));
        }
        if !self.master_bus_axi {
            return Err(PilotError::SynthesisMismatch(
                "SWREG56[24:23] SW_DEC_MASTER_BUS is not AXI (1)",
            ));
        }
        if !self.pp_exist || !self.fuse_pp {
            return Err(PilotError::SynthesisMismatch(
                "PP0 required on build 0x1f84 (SWREG260[31] & SWREG61[31] must be 1)",
            ));
        }
        if u32::from(self.max_width) < PILOT_WIDTH || u32::from(self.max_height) < PILOT_HEIGHT {
            return Err(PilotError::SynthesisMismatch(
                "synthesized max output dimensions are below pilot 48x48",
            ));
        }
        if self.synth7 != 0 {
            return Err(PilotError::SynthesisMismatch(
                "SWREG313 SYNTH7 reserved word is non-zero",
            ));
        }
        Ok(())
    }
}

// =========================================================================
// Memory Address Space Classification & Layout
// =========================================================================

/// Gaudi 2 virtual address space classification for preflight verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryRegionClass {
    /// Device HBM (`0x1001_0000_0000_0000..`, `synDeviceMalloc` / DRAM MMU).
    HbmDram,
    /// Host RAM mapped via PMMU `HL_MEM_OP_MAP(HL_MEM_USERPTR)` (`0xFFF0_0000_0000_0000..`).
    HostPmmuUserptr,
    /// Invalid, zero, unmapped, or CFG LBW aperture (`0x0000_007F_F800_0000..`).
    Invalid,
}

/// Gaudi 2 PMMU host VA range start (`VA_HOST_SPACE_START` in `gaudi2P.h`).
pub const PMMU_HOST_VA_BASE: u64 = 0xFFF0_0000_0000_0000;

/// Classify a `[va, va + bytes)` span against Gaudi 2's virtual address map.
#[must_use]
pub const fn classify_dev_va(va: u64, bytes: u64) -> MemoryRegionClass {
    if va == 0 || bytes == 0 {
        return MemoryRegionClass::Invalid;
    }
    let Some(end) = va.checked_add(bytes) else {
        return MemoryRegionClass::Invalid;
    };
    if va < CFG_BASE + 0x0800_0000 && end > CFG_BASE {
        return MemoryRegionClass::Invalid;
    }
    if va >= PMMU_HOST_VA_BASE {
        MemoryRegionClass::HostPmmuUserptr
    } else if va >= DRAM_PHYS_BASE && end <= PMMU_HOST_VA_BASE {
        MemoryRegionClass::HbmDram
    } else {
        MemoryRegionClass::Invalid
    }
}

/// Caller-supplied pinned buffer addresses for the diagnostic JPEG pilot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PilotBuffers {
    /// 4 KiB page-aligned VCMD linked command buffer (read-only by VCMD).
    pub cb_span: PinnedSpan,
    /// 4 KiB page-aligned VCMD `SWREG0..26` status dump buffer (writable).
    pub vcmd_status_span: PinnedSpan,
    /// 64-byte aligned VSI status dump buffer (`>= 64` bytes, writable).
    pub vsi_status_span: PinnedSpan,
    /// 16-byte (or page) aligned JPEG bitstream buffer (read-only).
    pub stream_span: PinnedSpan,
    /// 64-byte aligned VC8000D qtable/Huffman DMA blob buffer (`>= 544` bytes, read-only).
    pub qtable_span: PinnedSpan,
    /// 4 KiB page-aligned Y output buffer (`>= 8192` bytes, writable; active
    /// 48x128 = 6144B surface + 2048B trailing page guard).
    pub out_y_span: PinnedSpan,
}

/// Preflight memory-placement policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PilotPolicy {
    /// When `true` (default for hardware-readiness preflight), require `stream`,
    /// `qtable`, and `out_y` to live in HBM (`0x1001_...`) matching `libhvldec.so`'s
    /// default `DWLMallocLinear` path while permitting CB/status buffers in either
    /// HBM or host PMMU `USERPTR` (`0xFFF0_...`).
    pub require_hbm_for_media: bool,
}

impl Default for PilotPolicy {
    fn default() -> Self {
        Self {
            require_hbm_for_media: true,
        }
    }
}

/// Geometry guard proving why `16x16` cannot be promoted and validating the
/// bounded `48x48` grayscale pilot geometry.
pub const fn validate_pilot_geometry(width: u32, height: u32) -> PilotResult<()> {
    if width < VC8000D_JPEG_MIN_WIDTH || height < VC8000D_JPEG_MIN_HEIGHT {
        return Err(PilotError::BelowMinGeometry {
            width,
            height,
            min_width: VC8000D_JPEG_MIN_WIDTH,
            min_height: VC8000D_JPEG_MIN_HEIGHT,
        });
    }
    if width != PILOT_WIDTH || height != PILOT_HEIGHT {
        return Err(PilotError::UnsupportedGeometry { width, height });
    }
    Ok(())
}

// =========================================================================
// Independent Clean-Room ITU-T T.81 Baseline Grayscale JPEG Fixture & Decoder
// =========================================================================

// ITU-T T.81 Annex K standard luminance Huffman tables (public standard).
const ANNEX_K_DC_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const ANNEX_K_DC_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const ANNEX_K_AC_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125];
const ANNEX_K_AC_VALS: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
    0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5,
    0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
    0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA,
];

/// Non-trivial asymmetric quantization table (zigzag order, all entries `>= 2`)
/// chosen so transposition/zigzag/tab-swap errors immediately fail pixel checks.
pub const PILOT_QTABLE_ZIGZAG: [u8; 64] = [
    4, 5, 6, 7, 6, 5, 8, 7, 9, 10, 12, 10, 8, 9, 11, 14, 12, 11, 10, 12, 15, 16, 14, 13, 12, 14,
    17, 19, 16, 15, 14, 15, 18, 20, 22, 24, 21, 18, 17, 19, 23, 25, 27, 24, 21, 20, 22, 26, 28, 30,
    27, 24, 26, 29, 32, 34, 31, 29, 33, 36, 38, 35, 37, 40,
];

/// Parsed metadata from an independent baseline grayscale JPEG header walk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedGrayscaleJpeg {
    pub width: u32,
    pub height: u32,
    pub qtable_zigzag: [u8; 64],
    pub dc_bits: [u8; 16],
    pub dc_vals: Vec<u8>,
    pub ac_bits: [u8; 16],
    pub ac_vals: Vec<u8>,
    pub restart_interval: u16,
    /// Byte offset of the first entropy-coded scan byte immediately after SOS.
    pub scan_data_offset: usize,
    /// Byte offset of the `0xFF 0xD9` EOI marker.
    pub eoi_offset: usize,
    /// Number of `0xFF 0x00` byte-stuffing sequences observed in the scan.
    pub stuffed_ff_count: usize,
}

/// Deterministic diagnostic 48x48 YUV400 grayscale JPEG fixture + independent
/// reference pixel plane.
#[derive(Clone, Debug)]
pub struct PilotFixture {
    pub width: u32,
    pub height: u32,
    pub jpeg_bytes: Vec<u8>,
    pub parsed: ParsedGrayscaleJpeg,
    /// Reference decoded 48x48 tight raster Y plane (`48 * 48 = 2304` bytes).
    pub reference_y: Vec<u8>,
    /// VC8000D `qtable_base` DMA buffer (`544` bytes: 412B BE-in-LE-word table + 132B zero tail).
    pub qtable_dma: Vec<u8>,
}

/// Generate a deterministic 48x48 grayscale diagnostic source image whose 36
/// 8x8 blocks exercise DC gradients, horizontal/vertical/diagonal AC frequency
/// content, sharp transitions (forcing `0xFF 0x00` byte stuffing in entropy
/// coding), and distinct per-block signatures so block/row/tile/swap corruption
/// cannot escape detection.
#[must_use]
pub fn diagnostic_source_48x48() -> Vec<u8> {
    let w = PILOT_WIDTH as usize;
    let h = PILOT_HEIGHT as usize;
    let mut y = vec![0u8; w * h];
    for row in 0..h {
        for col in 0..w {
            let bx = col / 8;
            let by = row / 8;
            let lx = col % 8;
            let ly = row % 8;
            let block_id = by * 6 + bx;
            let val: i32 = match block_id % 6 {
                0 => 24 + (bx as i32) * 19 + (by as i32) * 11 + (lx as i32) * 9 - (ly as i32) * 5,
                1 => {
                    if (lx + ly) % 2 == 0 {
                        228 - (by as i32) * 12
                    } else {
                        28 + (bx as i32) * 10
                    }
                }
                2 => 40 + (ly as i32) * 26 + (bx as i32) * 7,
                3 => 220 - (lx as i32) * 24 + (by as i32) * 6,
                4 => 128 + ((lx as i32 - 3) * (ly as i32 - 4)) * 9,
                _ => {
                    if lx < 4 && ly < 4 {
                        244
                    } else if lx >= 4 && ly >= 4 {
                        16
                    } else {
                        112 + (block_id as i32) * 3
                    }
                }
            };
            y[row * w + col] = val.clamp(0, 255) as u8;
        }
    }
    y
}

impl PilotFixture {
    /// Build the canonical fixed 48x48 YUV400 baseline JPEG diagnostic fixture.
    /// Cross-checks its independent reference decoder against `dec::jpeg`!
    pub fn canonical_48x48_grayscale() -> PilotResult<Self> {
        let src_y = diagnostic_source_48x48();
        let jpeg_bytes = encode_grayscale_baseline_jpeg(
            PILOT_WIDTH,
            PILOT_HEIGHT,
            &PILOT_QTABLE_ZIGZAG,
            &src_y,
        )?;
        Self::from_jpeg_bytes(jpeg_bytes)
    }

    /// Parse, validate, reference-decode, and pack DMA tables for a baseline
    /// grayscale JPEG matching the fixed bounded `48x48` pilot geometry.
    pub fn from_jpeg_bytes(jpeg_bytes: Vec<u8>) -> PilotResult<Self> {
        if jpeg_bytes.is_empty() || jpeg_bytes.len() > PILOT_MAX_JPEG_BYTES {
            return Err(PilotError::InvalidBitstream(
                "JPEG size out of bounded 64 KiB pilot limit",
            ));
        }
        let parsed = parse_grayscale_jpeg(&jpeg_bytes)?;
        validate_pilot_geometry(parsed.width, parsed.height)?;
        if parsed.restart_interval != 0 {
            return Err(PilotError::InvalidBitstream(
                "pilot requires DRI=0 grayscale JPEG",
            ));
        }
        let reference_y = reference_decode_grayscale_jpeg(&jpeg_bytes, &parsed)?;

        // Cross-check against the independent `dec::jpeg` baseline decoder so
        // `PilotFixture` can never be constructed when the two oracles disagree.
        let oracle2 = crate::dec::jpeg::decode_baseline_jpeg(&jpeg_bytes)
            .map_err(|_| PilotError::InvalidBitstream("secondary baseline JPEG oracle failed"))?;
        if oracle2.consumed_bytes != jpeg_bytes.len()
            || oracle2.width != PILOT_WIDTH
            || oracle2.height != PILOT_HEIGHT
            || oracle2.sampling != JpegSampling::Yuv400
            || oracle2.y != reference_y
        {
            return Err(PilotError::InvalidBitstream(
                "independent baseline JPEG reference decoders disagree",
            ));
        }

        let qtable_dma = pack_pilot_qtable_dma(&parsed)?;

        Ok(Self {
            width: parsed.width,
            height: parsed.height,
            jpeg_bytes,
            parsed,
            reference_y,
            qtable_dma,
        })
    }
}

fn pack_pilot_qtable_dma(parsed: &ParsedGrayscaleJpeg) -> PilotResult<Vec<u8>> {
    // Pack 412B BE-in-LE-word VC8000D qtable/Huffman blob into a 544B (0x220) buffer.
    let mut qtable_dma = vec![0u8; PILOT_QTABLE_BUFFER_BYTES as usize];
    let written = pack_vc8000d_jpeg_qtable_blob(
        1,
        &parsed.qtable_zigzag,
        None,
        None,
        &parsed.ac_vals,
        &[],
        &parsed.dc_vals,
        &[],
        &mut qtable_dma[..JPEG_QTABLE_1COMP_BYTES],
    )
    .map_err(|_| PilotError::InvalidBitstream("qtable/Huffman blob packing failed"))?;
    if written != JPEG_QTABLE_1COMP_BYTES {
        return Err(PilotError::InvalidBitstream("unexpected qtable blob size"));
    }
    Ok(qtable_dma)
}

// =========================================================================
// Independent Baseline Grayscale JPEG Encoder & Reference Decoder
// =========================================================================

fn cos_lut_8x8() -> [[f64; 8]; 8] {
    let mut lut = [[0.0f64; 8]; 8];
    for (u, row) in lut.iter_mut().enumerate() {
        for (x, slot) in row.iter_mut().enumerate() {
            *slot = (((2 * x + 1) * u) as f64 * std::f64::consts::PI / 16.0).cos();
        }
    }
    lut
}

fn fdct_8x8_exact(block: &[u8; 64], cos_lut: &[[f64; 8]; 8]) -> [i32; 64] {
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    let mut tmp = [0.0f64; 64];
    for y in 0..8 {
        for u in 0..8 {
            let cu = if u == 0 { inv_sqrt2 } else { 1.0 };
            let mut sum = 0.0;
            for x in 0..8 {
                sum += (f64::from(block[y * 8 + x]) - 128.0) * cos_lut[u][x];
            }
            tmp[y * 8 + u] = 0.5 * cu * sum;
        }
    }
    let mut out = [0i32; 64];
    for v in 0..8 {
        let cv = if v == 0 { inv_sqrt2 } else { 1.0 };
        for u in 0..8 {
            let mut sum = 0.0;
            for y in 0..8 {
                sum += tmp[y * 8 + u] * cos_lut[v][y];
            }
            out[v * 8 + u] = (0.5 * cv * sum).round() as i32;
        }
    }
    out
}

fn idct_8x8_exact(coeff_natural: &[i32; 64], cos_lut: &[[f64; 8]; 8]) -> [u8; 64] {
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    let mut tmp = [0.0f64; 64];
    for v in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for u in 0..8 {
                let cu = if u == 0 { inv_sqrt2 } else { 1.0 };
                sum += cu * f64::from(coeff_natural[v * 8 + u]) * cos_lut[u][x];
            }
            tmp[v * 8 + x] = 0.5 * sum;
        }
    }
    let mut out = [0u8; 64];
    for y in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for v in 0..8 {
                let cv = if v == 0 { inv_sqrt2 } else { 1.0 };
                sum += cv * tmp[v * 8 + x] * cos_lut[v][y];
            }
            let px = (0.5 * sum + 128.0).round() as i32;
            out[y * 8 + x] = px.clamp(0, 255) as u8;
        }
    }
    out
}

struct JpegBitWriter {
    out: Vec<u8>,
    acc: u32,
    nbits: u32,
}

impl JpegBitWriter {
    fn put(&mut self, bits: u32, count: u32) {
        if count == 0 {
            return;
        }
        self.acc = (self.acc << count) | (bits & ((1u32 << count) - 1));
        self.nbits += count;
        while self.nbits >= 8 {
            self.nbits -= 8;
            let byte = ((self.acc >> self.nbits) & 0xFF) as u8;
            self.out.push(byte);
            if byte == 0xFF {
                self.out.push(0x00);
            }
        }
    }

    fn flush_ones(&mut self) {
        if self.nbits > 0 {
            let rem = 8 - self.nbits;
            self.put((1u32 << rem) - 1, rem);
        }
    }
}

fn build_huff_enc(bits: &[u8; 16], vals: &[u8]) -> [(u16, u8); 256] {
    let mut lut = [(0u16, 0u8); 256];
    let mut code = 0u16;
    let mut idx = 0usize;
    for (i, &cnt) in bits.iter().enumerate() {
        let len = (i + 1) as u8;
        for _ in 0..cnt {
            lut[usize::from(vals[idx])] = (code, len);
            code = code.wrapping_add(1);
            idx += 1;
        }
        code <<= 1;
    }
    lut
}

fn magnitude_bits(v: i32) -> (u32, u32) {
    if v == 0 {
        return (0, 0);
    }
    let abs = v.unsigned_abs();
    let cat = 32 - abs.leading_zeros();
    let code = if v > 0 { abs } else { (1u32 << cat) - 1 - abs };
    (cat, code)
}

/// Clean-room ITU-T T.81 Baseline DCT (SOF0) YUV400 grayscale encoder.
pub fn encode_grayscale_baseline_jpeg(
    width: u32,
    height: u32,
    qtable_zigzag: &[u8; 64],
    y_plane: &[u8],
) -> PilotResult<Vec<u8>> {
    if width == 0
        || height == 0
        || width > 4096
        || height > 4096
        || !width.is_multiple_of(8)
        || !height.is_multiple_of(8)
        || y_plane.len() != (width as usize) * (height as usize)
    {
        return Err(PilotError::UnsupportedGeometry { width, height });
    }
    if qtable_zigzag.contains(&0) {
        return Err(PilotError::InvalidBitstream("zero quantization entry"));
    }

    let cos_lut = cos_lut_8x8();
    let dc_lut = build_huff_enc(&ANNEX_K_DC_BITS, &ANNEX_K_DC_VALS);
    let ac_lut = build_huff_enc(&ANNEX_K_AC_BITS, &ANNEX_K_AC_VALS);

    let mut out = Vec::with_capacity(y_plane.len() + 512);
    // SOI
    out.extend_from_slice(&[0xFF, 0xD8]);
    // APP0 JFIF 1.01
    out.extend_from_slice(&[
        0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00,
        0x01, 0x00, 0x00,
    ]);
    // DQT (Pq=0 8-bit, Tq=0)
    out.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
    out.extend_from_slice(qtable_zigzag);
    // SOF0 (8-bit, 1 component, H=1, V=1, Tq=0)
    out.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x0B, 0x08]);
    out.extend_from_slice(&(height as u16).to_be_bytes());
    out.extend_from_slice(&(width as u16).to_be_bytes());
    out.extend_from_slice(&[0x01, 0x01, 0x11, 0x00]);
    // DHT DC 0
    out.extend_from_slice(&[0xFF, 0xC4]);
    out.extend_from_slice(&((2 + 1 + 16 + ANNEX_K_DC_VALS.len()) as u16).to_be_bytes());
    out.push(0x00);
    out.extend_from_slice(&ANNEX_K_DC_BITS);
    out.extend_from_slice(&ANNEX_K_DC_VALS);
    // DHT AC 0
    out.extend_from_slice(&[0xFF, 0xC4]);
    out.extend_from_slice(&((2 + 1 + 16 + ANNEX_K_AC_VALS.len()) as u16).to_be_bytes());
    out.push(0x10);
    out.extend_from_slice(&ANNEX_K_AC_BITS);
    out.extend_from_slice(&ANNEX_K_AC_VALS);
    // SOS (1 component: id=1, Td=0, Ta=0, Ss=0, Se=63, Ah/Al=0)
    out.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00]);

    let mut bw = JpegBitWriter {
        out,
        acc: 0,
        nbits: 0,
    };
    let mut prev_dc = 0i32;
    let bx_cnt = (width / 8) as usize;
    let by_cnt = (height / 8) as usize;

    for by in 0..by_cnt {
        for bx in 0..bx_cnt {
            let mut blk = [0u8; 64];
            for ly in 0..8 {
                let src_row = (by * 8 + ly) * (width as usize) + bx * 8;
                blk[ly * 8..ly * 8 + 8].copy_from_slice(&y_plane[src_row..src_row + 8]);
            }
            let dct = fdct_8x8_exact(&blk, &cos_lut);
            let mut qz = [0i32; 64];
            for k in 0..64 {
                let q = i32::from(qtable_zigzag[k]);
                let coeff = dct[usize::from(JPEG_ZIGZAG_TO_NATURAL[k])];
                qz[k] = if coeff >= 0 {
                    (coeff + q / 2) / q
                } else {
                    (coeff - q / 2) / q
                };
            }
            // DC differential coding
            let diff = qz[0] - prev_dc;
            prev_dc = qz[0];
            let (dc_cat, dc_bits) = magnitude_bits(diff);
            if dc_cat > 11 {
                return Err(PilotError::InvalidBitstream(
                    "DC magnitude exceeds baseline category 11",
                ));
            }
            let (dc_code, dc_len) = dc_lut[dc_cat as usize];
            if dc_len == 0 {
                return Err(PilotError::InvalidBitstream("unmapped DC Huffman symbol"));
            }
            bw.put(u32::from(dc_code), u32::from(dc_len));
            bw.put(dc_bits, dc_cat);

            // AC run-length coding
            let mut zeros = 0u32;
            for &ac in &qz[1..64] {
                if ac == 0 {
                    zeros += 1;
                    continue;
                }
                while zeros >= 16 {
                    let (zrl_code, zrl_len) = ac_lut[0xF0];
                    bw.put(u32::from(zrl_code), u32::from(zrl_len));
                    zeros -= 16;
                }
                let (cat, bits) = magnitude_bits(ac);
                if cat == 0 || cat > 10 {
                    return Err(PilotError::InvalidBitstream(
                        "AC magnitude exceeds baseline category 10",
                    ));
                }
                let sym = ((zeros << 4) | cat) as usize;
                let (code, len) = ac_lut[sym];
                if len == 0 {
                    return Err(PilotError::InvalidBitstream("unmapped AC Huffman symbol"));
                }
                bw.put(u32::from(code), u32::from(len));
                bw.put(bits, cat);
                zeros = 0;
            }
            if zeros > 0 {
                let (eob_code, eob_len) = ac_lut[0x00];
                bw.put(u32::from(eob_code), u32::from(eob_len));
            }
        }
    }
    bw.flush_ones();
    // EOI
    bw.out.extend_from_slice(&[0xFF, 0xD9]);
    Ok(bw.out)
}

/// Independent strict parser for baseline SOF0 YUV400 grayscale JPEG streams.
///
/// Supports standard ITU-T T.81 Baseline DCT 8-bit DQT slots (`Tq` in `0..=3`)
/// and Baseline Huffman table slots (`Th` in `0..=1`, including streams that
/// emit unused secondary tables or select slot 1 for luma, which VC8000D
/// normalizes into hardware slot 0 `DC1`/`AC1` per Tier C `FUN_0019b6e0`).
pub fn parse_grayscale_jpeg(data: &[u8]) -> PilotResult<ParsedGrayscaleJpeg> {
    if data.len() < 4 || data[0] != 0xFF || data[1] != 0xD8 {
        return Err(PilotError::InvalidBitstream("missing SOI marker"));
    }
    let mut pos = 2usize;
    let mut qtables = [[0u8; 64]; 4];
    let mut qdefined = [false; 4];
    let mut dc_bits_slots = [[0u8; 16]; 2];
    let mut dc_vals_slots: [Vec<u8>; 2] = [Vec::new(), Vec::new()];
    let mut dc_defined = [false; 2];
    let mut ac_bits_slots = [[0u8; 16]; 2];
    let mut ac_vals_slots: [Vec<u8>; 2] = [Vec::new(), Vec::new()];
    let mut ac_defined = [false; 2];
    let mut width = 0u32;
    let mut height = 0u32;
    let mut comp_id = 0u8;
    let mut comp_tq = 0usize;
    let mut have_sof = false;
    let mut restart_interval = 0u16;
    let mut scan_td = 0usize;
    let mut scan_ta = 0usize;
    let mut scan_data_offset = None;

    while pos + 2 <= data.len() && scan_data_offset.is_none() {
        if data[pos] != 0xFF {
            return Err(PilotError::InvalidBitstream("expected marker prefix 0xFF"));
        }
        while pos < data.len() && data[pos] == 0xFF {
            pos += 1;
        }
        if pos >= data.len() {
            return Err(PilotError::InvalidBitstream("truncated marker"));
        }
        let marker = data[pos];
        pos += 1;
        if matches!(marker, 0x00 | 0x01 | 0xD0..=0xD9) {
            return Err(PilotError::InvalidBitstream(
                "unexpected standalone marker before SOS",
            ));
        }
        if pos + 2 > data.len() {
            return Err(PilotError::InvalidBitstream("truncated segment length"));
        }
        let seg_len = usize::from(u16::from_be_bytes([data[pos], data[pos + 1]]));
        if seg_len < 2 || pos + seg_len > data.len() {
            return Err(PilotError::InvalidBitstream("segment extends past EOF"));
        }
        let seg_end = pos + seg_len;
        pos += 2;
        match marker {
            0xE0..=0xEF | 0xFE => {
                pos = seg_end;
            }
            0xDB => {
                if seg_len == 2 {
                    return Err(PilotError::InvalidBitstream("empty DQT segment"));
                }
                while pos < seg_end {
                    let pq_tq = data[pos];
                    pos += 1;
                    let pq = pq_tq >> 4;
                    let tq = usize::from(pq_tq & 0x0F);
                    if pq != 0 || tq >= 4 || pos + 64 > seg_end {
                        return Err(PilotError::InvalidBitstream(
                            "pilot requires 8-bit DQT table (Pq=0, Tq=0..=3)",
                        ));
                    }
                    let qslice = &data[pos..pos + 64];
                    if qslice.contains(&0) {
                        return Err(PilotError::InvalidBitstream("DQT contains zero entry"));
                    }
                    qtables[tq].copy_from_slice(qslice);
                    qdefined[tq] = true;
                    pos += 64;
                }
            }
            0xC4 => {
                if seg_len == 2 {
                    return Err(PilotError::InvalidBitstream("empty DHT segment"));
                }
                while pos < seg_end {
                    let tc_th = data[pos];
                    pos += 1;
                    let tc = tc_th >> 4;
                    let th = usize::from(tc_th & 0x0F);
                    if tc > 1 || th > 1 || pos + 16 > seg_end {
                        return Err(PilotError::InvalidBitstream(
                            "pilot requires baseline DHT table ID 0 or 1",
                        ));
                    }
                    let mut bits = [0u8; 16];
                    bits.copy_from_slice(&data[pos..pos + 16]);
                    pos += 16;
                    let sum: usize = bits.iter().map(|&b| usize::from(b)).sum();
                    let max_syms = if tc == 0 { 12 } else { 162 };
                    if sum == 0 || sum > max_syms || pos + sum > seg_end {
                        return Err(PilotError::InvalidBitstream("invalid DHT symbol count"));
                    }
                    let vals = data[pos..pos + sum].to_vec();
                    pos += sum;
                    for &sym in &vals {
                        if tc == 0 {
                            if sym > 11 {
                                return Err(PilotError::InvalidBitstream(
                                    "baseline DC Huffman symbol > 11",
                                ));
                            }
                        } else if !matches!(sym, 0x00 | 0xF0) && !(1..=10).contains(&(sym & 0x0F)) {
                            return Err(PilotError::InvalidBitstream(
                                "invalid baseline AC Huffman symbol",
                            ));
                        }
                    }
                    // Eagerly validate canonical Huffman tree at parse time.
                    let _ = RefHuffDecoder::build(&bits, &vals)?;
                    if tc == 0 {
                        dc_bits_slots[th] = bits;
                        dc_vals_slots[th] = vals;
                        dc_defined[th] = true;
                    } else {
                        ac_bits_slots[th] = bits;
                        ac_vals_slots[th] = vals;
                        ac_defined[th] = true;
                    }
                }
            }
            0xC0 => {
                if have_sof || seg_end - pos != 9 {
                    return Err(PilotError::InvalidBitstream(
                        "SOF0 must have exactly 1 grayscale component",
                    ));
                }
                let prec = data[pos];
                height = u32::from(u16::from_be_bytes([data[pos + 1], data[pos + 2]]));
                width = u32::from(u16::from_be_bytes([data[pos + 3], data[pos + 4]]));
                let nf = data[pos + 5];
                comp_id = data[pos + 6];
                let hv = data[pos + 7];
                let tq = data[pos + 8];
                if width == 0 || height == 0 || width > 4096 || height > 4096 {
                    return Err(PilotError::InvalidBitstream(
                        "SOF0 dimensions out of baseline bounds (1..=4096)",
                    ));
                }
                if prec != 8 || nf != 1 || hv != 0x11 || tq >= 4 {
                    return Err(PilotError::InvalidBitstream(
                        "pilot requires 8-bit 1-component H=1 V=1 Tq=0..=3 SOF0",
                    ));
                }
                comp_tq = usize::from(tq);
                have_sof = true;
                pos = seg_end;
            }
            0xDD => {
                if seg_end - pos != 2 {
                    return Err(PilotError::InvalidBitstream("invalid DRI segment"));
                }
                restart_interval = u16::from_be_bytes([data[pos], data[pos + 1]]);
                pos = seg_end;
            }
            0xDA => {
                if !have_sof || seg_end - pos != 6 {
                    return Err(PilotError::InvalidBitstream(
                        "SOS must have exactly 1 component after SOF0",
                    ));
                }
                let ns = data[pos];
                let cs = data[pos + 1];
                let td_ta = data[pos + 2];
                let td = usize::from(td_ta >> 4);
                let ta = usize::from(td_ta & 0x0F);
                let ss = data[pos + 3];
                let se = data[pos + 4];
                let ah_al = data[pos + 5];
                if ns != 1 || cs != comp_id || td > 1 || ta > 1 || ss != 0 || se != 63 || ah_al != 0
                {
                    return Err(PilotError::InvalidBitstream(
                        "SOS parameters do not match baseline grayscale slot 0..=1",
                    ));
                }
                scan_td = td;
                scan_ta = ta;
                scan_data_offset = Some(seg_end);
                pos = seg_end;
            }
            _ => {
                return Err(PilotError::InvalidBitstream(
                    "unsupported or non-baseline JPEG marker",
                ));
            }
        }
    }

    let scan_off = scan_data_offset.ok_or(PilotError::InvalidBitstream("missing SOS marker"))?;
    if !qdefined[comp_tq] || !dc_defined[scan_td] || !ac_defined[scan_ta] {
        return Err(PilotError::InvalidBitstream(
            "missing DQT or DC/AC DHT table",
        ));
    }
    let qtable = qtables[comp_tq];
    let dc_bits = dc_bits_slots[scan_td];
    let dc_vals = dc_vals_slots[scan_td].clone();
    let ac_bits = ac_bits_slots[scan_ta];
    let ac_vals = ac_vals_slots[scan_ta].clone();

    // Locate EOI (`0xFF 0xD9`) strictly, counting stuffed `0xFF 0x00` bytes and
    // rejecting trailing garbage, illegal 0xFF fill before 0x00, or bad markers.
    let mut scan_pos = scan_off;
    let mut stuffed_ff_count = 0usize;
    let mut eoi_offset = None;
    let mut eoi_end = 0usize;
    while scan_pos < data.len() {
        if data[scan_pos] != 0xFF {
            scan_pos += 1;
            continue;
        }
        if scan_pos + 1 >= data.len() {
            return Err(PilotError::InvalidBitstream("truncated 0xFF at EOF"));
        }
        if data[scan_pos + 1] == 0x00 {
            stuffed_ff_count += 1;
            scan_pos += 2;
            continue;
        }
        // ITU-T T.81 B.1.1.2: optional 0xFF fill bytes may precede a marker
        // (0x01..=0xFE), never a byte-stuffed 0x00.
        let first_ff = scan_pos;
        while scan_pos < data.len() && data[scan_pos] == 0xFF {
            scan_pos += 1;
        }
        if scan_pos >= data.len() {
            return Err(PilotError::InvalidBitstream("truncated 0xFF fill at EOF"));
        }
        let marker = data[scan_pos];
        if marker == 0x00 {
            return Err(PilotError::InvalidBitstream(
                "illegal 0xFF fill byte before 0x00 byte-stuffing",
            ));
        } else if marker == 0xD9 {
            eoi_offset = Some(first_ff);
            eoi_end = scan_pos + 1;
            break;
        } else if (0xD0..=0xD7).contains(&marker) {
            if restart_interval == 0 {
                return Err(PilotError::InvalidBitstream(
                    "RST marker present with DRI=0",
                ));
            }
            scan_pos += 1;
        } else {
            return Err(PilotError::InvalidBitstream(
                "unexpected marker inside entropy-coded scan",
            ));
        }
    }

    let eoi = eoi_offset.ok_or(PilotError::InvalidBitstream("missing EOI marker"))?;
    if eoi_end != data.len() {
        return Err(PilotError::InvalidBitstream(
            "trailing bytes after EOI marker",
        ));
    }

    Ok(ParsedGrayscaleJpeg {
        width,
        height,
        qtable_zigzag: qtable,
        dc_bits,
        dc_vals,
        ac_bits,
        ac_vals,
        restart_interval,
        scan_data_offset: scan_off,
        eoi_offset: eoi,
        stuffed_ff_count,
    })
}

struct RefHuffDecoder {
    maxcode: [i32; 17],
    valoffset: [i32; 17],
    vals: Vec<u8>,
}

impl RefHuffDecoder {
    fn build(bits: &[u8; 16], vals: &[u8]) -> PilotResult<Self> {
        let mut maxcode = [-1i32; 17];
        let mut valoffset = [0i32; 17];
        let mut code = 0i32;
        let mut idx = 0i32;
        for len in 1..=16 {
            let cnt = i32::from(bits[len - 1]);
            if cnt > 0 {
                valoffset[len] = idx - code;
                code += cnt;
                if code >= (1i32 << len) {
                    return Err(PilotError::InvalidBitstream(
                        "oversubscribed Huffman code tree",
                    ));
                }
                maxcode[len] = code - 1;
                idx += cnt;
            }
            code <<= 1;
        }
        if idx as usize != vals.len() {
            return Err(PilotError::InvalidBitstream(
                "Huffman counts do not match symbol table length",
            ));
        }
        Ok(Self {
            maxcode,
            valoffset,
            vals: vals.to_vec(),
        })
    }
}

struct RefBitReader<'a> {
    scan: &'a [u8],
    pos: usize,
    buf: u32,
    nbits: u32,
}

impl<'a> RefBitReader<'a> {
    fn new(scan: &'a [u8]) -> Self {
        Self {
            scan,
            pos: 0,
            buf: 0,
            nbits: 0,
        }
    }

    fn next_bit(&mut self) -> PilotResult<u32> {
        if self.nbits == 0 {
            if self.pos >= self.scan.len() {
                return Err(PilotError::InvalidBitstream(
                    "unexpected end of entropy scan",
                ));
            }
            let b = self.scan[self.pos];
            self.pos += 1;
            if b == 0xFF {
                if self.pos >= self.scan.len() || self.scan[self.pos] != 0x00 {
                    return Err(PilotError::InvalidBitstream(
                        "unstuffed 0xFF inside entropy scan",
                    ));
                }
                self.pos += 1;
            }
            self.buf = u32::from(b);
            self.nbits = 8;
        }
        self.nbits -= 1;
        Ok((self.buf >> self.nbits) & 1)
    }

    fn read_bits(&mut self, n: u32) -> PilotResult<u32> {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.next_bit()?;
        }
        Ok(v)
    }

    fn decode_huff(&mut self, tbl: &RefHuffDecoder) -> PilotResult<u8> {
        let mut code = 0i32;
        for len in 1..=16 {
            code = (code << 1) | (self.next_bit()? as i32);
            if tbl.maxcode[len] >= 0 && code <= tbl.maxcode[len] {
                let idx = (code + tbl.valoffset[len]) as usize;
                return tbl
                    .vals
                    .get(idx)
                    .copied()
                    .ok_or(PilotError::InvalidBitstream("Huffman index out of bounds"));
            }
        }
        Err(PilotError::InvalidBitstream("invalid Huffman code"))
    }
}

fn extend_sign(val: u32, bits: u32) -> i32 {
    if bits == 0 {
        return 0;
    }
    let half = 1u32 << (bits - 1);
    if val < half {
        (val as i32) - ((1i32 << bits) - 1)
    } else {
        val as i32
    }
}

/// Independent clean-room reference decoder for baseline YUV400 grayscale JPEG.
/// Separate from `crate::dec::jpeg` so every pilot pixel check has dual-oracle
/// verification.
pub fn reference_decode_grayscale_jpeg(
    jpeg_bytes: &[u8],
    parsed: &ParsedGrayscaleJpeg,
) -> PilotResult<Vec<u8>> {
    if parsed.restart_interval != 0 {
        return Err(PilotError::InvalidBitstream(
            "reference decoder expects canonical DRI=0 scan",
        ));
    }
    if parsed.width == 0
        || parsed.height == 0
        || parsed.width > 4096
        || parsed.height > 4096
        || !parsed.width.is_multiple_of(8)
        || !parsed.height.is_multiple_of(8)
    {
        return Err(PilotError::UnsupportedGeometry {
            width: parsed.width,
            height: parsed.height,
        });
    }
    if parsed.qtable_zigzag.contains(&0) {
        return Err(PilotError::InvalidBitstream("DQT contains zero entry"));
    }
    if parsed.scan_data_offset >= parsed.eoi_offset
        || parsed
            .eoi_offset
            .checked_add(2)
            .is_none_or(|e| e > jpeg_bytes.len())
    {
        return Err(PilotError::InvalidBitstream(
            "parsed scan/EOI offsets out of bounds",
        ));
    }
    let dc_dec = RefHuffDecoder::build(&parsed.dc_bits, &parsed.dc_vals)?;
    let ac_dec = RefHuffDecoder::build(&parsed.ac_bits, &parsed.ac_vals)?;
    let scan = &jpeg_bytes[parsed.scan_data_offset..parsed.eoi_offset];
    let mut br = RefBitReader::new(scan);
    let cos_lut = cos_lut_8x8();

    let w = parsed.width as usize;
    let h = parsed.height as usize;
    let bx_cnt = w / 8;
    let by_cnt = h / 8;
    let mut out = vec![0u8; w * h];
    let mut dc_pred = 0i32;

    for by in 0..by_cnt {
        for bx in 0..bx_cnt {
            let mut natural = [0i32; 64];
            let dc_cat = u32::from(br.decode_huff(&dc_dec)?);
            if dc_cat > 11 {
                return Err(PilotError::InvalidBitstream("DC category > 11"));
            }
            let dc_diff = extend_sign(br.read_bits(dc_cat)?, dc_cat);
            let next_dc = i64::from(dc_pred) + i64::from(dc_diff);
            if !(-32_768..=32_767).contains(&next_dc) {
                return Err(PilotError::InvalidBitstream(
                    "DC predictor out of baseline 16-bit range",
                ));
            }
            dc_pred = next_dc as i32;
            natural[0] = dc_pred * i32::from(parsed.qtable_zigzag[0]);

            let mut k = 1usize;
            while k < 64 {
                let sym = br.decode_huff(&ac_dec)?;
                if sym == 0x00 {
                    break;
                }
                let run = usize::from(sym >> 4);
                let cat = u32::from(sym & 0x0F);
                if sym == 0xF0 {
                    k += 16;
                    if k > 64 {
                        return Err(PilotError::InvalidBitstream("ZRL past block end"));
                    }
                    continue;
                }
                if cat == 0 || cat > 10 {
                    return Err(PilotError::InvalidBitstream("invalid AC category"));
                }
                k += run;
                if k >= 64 {
                    return Err(PilotError::InvalidBitstream("AC run past block end"));
                }
                let ac = extend_sign(br.read_bits(cat)?, cat);
                let nat_idx = usize::from(JPEG_ZIGZAG_TO_NATURAL[k]);
                natural[nat_idx] = ac * i32::from(parsed.qtable_zigzag[k]);
                k += 1;
            }

            let pixels = idct_8x8_exact(&natural, &cos_lut);
            for ly in 0..8 {
                let dst_row = (by * 8 + ly) * w + bx * 8;
                out[dst_row..dst_row + 8].copy_from_slice(&pixels[ly * 8..ly * 8 + 8]);
            }
        }
    }

    // Verify all remaining bits before EOI are legal 1-pad bits (<= 7 bits).
    while br.nbits > 0 {
        if br.next_bit()? != 1 {
            return Err(PilotError::InvalidBitstream(
                "non-1 pad bit in final scan byte",
            ));
        }
    }
    if br.pos != scan.len() {
        return Err(PilotError::InvalidBitstream(
            "unconsumed trailing bytes before EOI",
        ));
    }

    Ok(out)
}

// =========================================================================
// Exact Hardware-Faithful Register Plan (VC8000D 0x1f84 PP0 Grayscale)
// =========================================================================

/// Complete VC8000D `0x1f84` register image programmed by CB0 for the fixed
/// 48x48 YUV400 grayscale diagnostic pilot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PilotJpegRegs {
    pub swreg2_dev_cfg: u32,
    pub swreg3_dec_ctrl0: u32,
    pub swreg4_pic_params: u32,
    pub swreg5_strm_ctrl: u32,
    pub swreg6_stream_len: u32,
    pub swreg7_ctrl4: u32,
    pub swreg8_dri: u32,
    pub swreg12_sync: u32,
    pub swreg15_slice_h: u32,
    pub vlc: [u32; 11],
    pub swreg58_dev_cfg2: u32,
    pub swreg60_axi_id: u32,
    pub swreg168_strm_msb: u32,
    pub swreg169_strm_lsb: u32,
    pub swreg174_qtable_msb: u32,
    pub swreg175_qtable_lsb: u32,
    pub swreg258_strm_buf_len: u32,
    pub swreg259_strm_start_off: u32,
    pub swreg265_axi4_misc: u32,
    pub swreg266_cfg_misc: u32,
    pub swreg318_ext_timeout: u32,
    pub swreg319_timeout: u32,
    pub swreg320_pp0_cfg: u32,
    pub swreg321_pp0_swap: u32,
    pub swreg322_pp0_scale0: u32,
    pub swreg323_pp0_scale1: u32,
    pub swreg324_pp0_scale2: u32,
    pub swreg325_pp0_lu_msb: u32,
    pub swreg326_pp0_lu_lsb: u32,
    pub swreg327_pp0_ch_msb: u32,
    pub swreg328_pp0_ch_lsb: u32,
    pub swreg329_pp0_stride: u32,
    pub swreg330_pp0_crop_xy: u32,
    pub swreg331_pp0_in_wh: u32,
    pub swreg332_pp0_out_wh: u32,
    pub swreg333_pp0_bot_msb: u32,
    pub swreg334_pp0_bot_lsb: u32,
    pub swreg342_pp1_cfg: u32,
    /// Derived 16-byte aligned scan base VA (`(stream_va + scan_data_offset) & !0xF`).
    pub aligned_scan_base_va: u64,
    /// Bit offset from `aligned_scan_base_va` to the first scan byte (`0..=120`).
    pub strm_start_bit: u32,
    /// Remaining bytes from `aligned_scan_base_va` to stream end (inclusive of EOI).
    pub aligned_stream_len: u32,
}

/// Fully preflighted offline-only VCMD command plan for the 48x48 grayscale
/// baseline JPEG diagnostic pilot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PilotPlan {
    pub core: DecCore,
    pub capability: CapabilityLevel,
    pub synthesis: PilotSynthesis,
    pub buffers: PilotBuffers,
    pub policy: PilotPolicy,
    pub regs: PilotJpegRegs,
    pub cb_bytes: Vec<u8>,
    pub first_cb_bytes: u32,
    pub second_cb_offset: u32,
    pub second_cb_bytes: u32,
    pub rdy_cmdbuf_count: u32,
    pub expected_cb_id: u32,
    pub cb0_summary: CbSummary,
    pub cb1_summary: CbSummary,
}

impl PilotPlan {
    /// Offline-only capability marker: cannot pass `driver.rs`'s live
    /// `CapabilityLevel::RegisterProbe` gate.
    pub const CAPABILITY: CapabilityLevel = CapabilityLevel::SimulatedWithUnverifiedTableLayout;

    /// Build and fully preflight the fixed 48x48 grayscale VC8000D `0x1f84`
    /// diagnostic command plan.
    pub fn build(
        core: DecCore,
        enabled_mask: u32,
        synthesis_raw: [u32; 10],
        fixture: &PilotFixture,
        buffers: PilotBuffers,
        policy: PilotPolicy,
    ) -> PilotResult<Self> {
        if (enabled_mask & !DEC_FULL_MASK) != 0
            || !core.is_enabled_in(enabled_mask).unwrap_or(false)
        {
            return Err(PilotError::DisabledCore {
                core_id: core.id(),
                enabled_mask,
            });
        }

        let synthesis = PilotSynthesis::decode(synthesis_raw);
        synthesis.validate_for_pilot()?;
        validate_pilot_fixture(fixture)?;

        // Validate every buffer span, alignment, writable flag, address space,
        // and pairwise non-aliasing before emitting a single wire byte.
        validate_pilot_buffers(&buffers, fixture.jpeg_bytes.len() as u64, policy)?;

        // Compute exact 16-byte aligned scan base & bit offset per Tier C FUN_0019cff0.
        let scan_va = buffers
            .stream_span
            .dev_va
            .checked_add(fixture.parsed.scan_data_offset as u64)
            .ok_or(PilotError::BufferLayout("stream scan VA overflow"))?;
        let aligned_scan_base_va = scan_va & !(PILOT_STREAM_ALIGN - 1);
        let align_delta = scan_va - aligned_scan_base_va;
        let strm_start_bit = (align_delta * 8) as u32;
        if strm_start_bit > 120 || aligned_scan_base_va <= buffers.stream_span.dev_va {
            return Err(PilotError::BufferLayout(
                "aligned scan base must lie strictly past SOI inside stream buffer",
            ));
        }
        let stream_end_va = buffers
            .stream_span
            .dev_va
            .checked_add(fixture.jpeg_bytes.len() as u64)
            .ok_or(PilotError::BufferLayout("stream end VA overflow"))?;
        let aligned_stream_len = u32::try_from(stream_end_va - aligned_scan_base_va)
            .map_err(|_| PilotError::BufferLayout("aligned stream length exceeds u32"))?;

        // Pack all hardware-faithful registers for VC8000D 0x1f84 PP0 grayscale.
        let swreg2_dev_cfg = pack_swreg2_dev_cfg(0, 0, 0, PILOT_TAB_SWAP, true, false)
            .map_err(|_| PilotError::WireAudit("SWREG2 packing failed"))?;
        let swreg3_dec_ctrl0 =
            pack_swreg3(DecMode::Jpeg, false, false, true, true) | SWREG3_SLICE_DEC_DIS;
        let swreg4_pic_params = pack_swreg4(fixture.width, fixture.height)
            .map_err(|_| PilotError::WireAudit("SWREG4 packing failed"))?;
        let swreg5_strm_ctrl = pack_jpeg_swreg5(
            strm_start_bit,
            1,
            JpegSampling::Yuv400,
            false,
            true,
            false,
            false,
            false,
            false,
        )
        .map_err(|_| PilotError::WireAudit("SWREG5 packing failed"))?;
        let swreg7_ctrl4 = pack_jpeg_swreg7(false, 0, 0, 0, 63)
            .map_err(|_| PilotError::WireAudit("SWREG7 packing failed"))?;
        let swreg8_dri = pack_jpeg_swreg8_dri(fixture.parsed.restart_interval);
        let swreg12_sync = pack_jpeg_swreg12_sync(fixture.parsed.restart_interval > 0);
        let swreg15_slice_h = pack_jpeg_swreg15_slice(0);
        let zero_bits = [0u8; 16];
        let vlc = pack_jpeg_vlc_regs(
            &fixture.parsed.ac_bits,
            &zero_bits,
            &fixture.parsed.dc_bits,
            &zero_bits,
        )
        .map_err(|_| PilotError::WireAudit("SWREG16..26 VLC packing failed"))?;

        let swreg320_pp0_cfg = 0x0000_0001u32; // sw_pp_out_e=1, tile_e=0 (overrides reset 0x8)
        let swreg321_pp0_swap = 0u32;
        let swreg322_pp0_scale0 = u32::from(PILOT_PP0_FMT_MONOCHROME_8B) << 18;
        let swreg329_pp0_stride = pack_stride_reg(PILOT_Y_STRIDE, 0)
            .map_err(|_| PilotError::WireAudit("SWREG329 stride packing failed"))?;
        let swreg330_pp0_crop_xy = pack_crop_xy(0, 0)
            .map_err(|_| PilotError::WireAudit("SWREG330 crop packing failed"))?;
        let swreg331_pp0_in_wh = pack_wh(fixture.width, fixture.height)
            .map_err(|_| PilotError::WireAudit("SWREG331 in_wh packing failed"))?;
        let swreg332_pp0_out_wh = pack_wh(fixture.width, fixture.height)
            .map_err(|_| PilotError::WireAudit("SWREG332 out_wh packing failed"))?;

        let regs = PilotJpegRegs {
            swreg2_dev_cfg,
            swreg3_dec_ctrl0,
            swreg4_pic_params,
            swreg5_strm_ctrl,
            swreg6_stream_len: aligned_stream_len,
            swreg7_ctrl4,
            swreg8_dri,
            swreg12_sync,
            swreg15_slice_h,
            vlc,
            swreg58_dev_cfg2: PILOT_SWREG58_DEFAULT,
            swreg60_axi_id: 0,
            swreg168_strm_msb: (aligned_scan_base_va >> 32) as u32,
            swreg169_strm_lsb: aligned_scan_base_va as u32,
            swreg174_qtable_msb: (buffers.qtable_span.dev_va >> 32) as u32,
            swreg175_qtable_lsb: buffers.qtable_span.dev_va as u32,
            swreg258_strm_buf_len: aligned_stream_len,
            swreg259_strm_start_off: 0,
            swreg265_axi4_misc: PILOT_SWREG265_DEFAULT,
            swreg266_cfg_misc: PILOT_SWREG266_BYPASS_SHAPER,
            swreg318_ext_timeout: PILOT_TIMEOUT_OVERRIDE_WORD,
            swreg319_timeout: PILOT_TIMEOUT_OVERRIDE_WORD,
            swreg320_pp0_cfg,
            swreg321_pp0_swap,
            swreg322_pp0_scale0,
            swreg323_pp0_scale1: 0,
            swreg324_pp0_scale2: 0,
            swreg325_pp0_lu_msb: (buffers.out_y_span.dev_va >> 32) as u32,
            swreg326_pp0_lu_lsb: buffers.out_y_span.dev_va as u32,
            swreg327_pp0_ch_msb: 0,
            swreg328_pp0_ch_lsb: 0,
            swreg329_pp0_stride,
            swreg330_pp0_crop_xy,
            swreg331_pp0_in_wh,
            swreg332_pp0_out_wh,
            swreg333_pp0_bot_msb: 0,
            swreg334_pp0_bot_lsb: 0,
            swreg342_pp1_cfg: 0,
            aligned_scan_base_va,
            strm_start_bit,
            aligned_stream_len,
        };

        // Emit CB0 + 64B-aligned CB1.
        let mut buf = vec![0u8; 1024];
        let first_len: usize;
        let second_off: usize;
        let second_len: usize;
        let total_len: usize;

        {
            let mut w0 = CbWriter::new(&mut buf);

            // 1. SWREG2..8 (device cfg, dec mode/PP0-only, size in CBs, stream ctrl/len, DRI)
            w0.wreg(
                vcmd_addr(vsi::SWREG2_DEV_CFG),
                &[
                    regs.swreg2_dev_cfg,
                    regs.swreg3_dec_ctrl0,
                    regs.swreg4_pic_params,
                    regs.swreg5_strm_ctrl,
                    regs.swreg6_stream_len,
                    regs.swreg7_ctrl4,
                    regs.swreg8_dri,
                ],
                false,
            )
            .map_err(|_| PilotError::WireAudit("WREG SWREG2..8 failed"))?;

            // 2. SWREG12 (sync marker enable)
            w0.wreg(
                vcmd_addr(vsi::SWREG12_HEVC_VP9_CTRL),
                &[regs.swreg12_sync],
                false,
            )
            .map_err(|_| PilotError::WireAudit("WREG SWREG12 failed"))?;

            // 3. SWREG15..26 (slice_h + all 11 VLC code-length count regs)
            let mut slice_and_vlc = [0u32; 12];
            slice_and_vlc[0] = regs.swreg15_slice_h;
            slice_and_vlc[1..12].copy_from_slice(&regs.vlc);
            w0.wreg(vcmd_addr(vsi::SWREG15_JPEG_CTRL), &slice_and_vlc, false)
                .map_err(|_| PilotError::WireAudit("WREG SWREG15..26 failed"))?;

            // 4. SWREG58 (burst=16, buswidth=128b) & SWREG60 (AXI ID base = 0)
            w0.wreg(
                vcmd_addr(vsi::SWREG58_DEV_CFG2),
                &[regs.swreg58_dev_cfg2],
                false,
            )
            .map_err(|_| PilotError::WireAudit("WREG SWREG58 failed"))?;
            w0.wreg(
                vcmd_addr(SWREG60_AXI_ID_BASE),
                &[regs.swreg60_axi_id],
                false,
            )
            .map_err(|_| PilotError::WireAudit("WREG SWREG60 failed"))?;

            // 5. SWREG168..169 (16B-aligned scan base VA) & SWREG174..175 (64B-aligned qtable VA)
            w0.wreg(
                vcmd_addr(vsi::SWREG168_STRM_MSB),
                &[regs.swreg168_strm_msb, regs.swreg169_strm_lsb],
                false,
            )
            .map_err(|_| PilotError::WireAudit("WREG SWREG168..169 failed"))?;
            w0.wreg(
                vcmd_addr(vsi::SWREG174_QTABLE_MSB),
                &[regs.swreg174_qtable_msb, regs.swreg175_qtable_lsb],
                false,
            )
            .map_err(|_| PilotError::WireAudit("WREG SWREG174..175 failed"))?;

            // 6. SWREG258..259 (strm_buf_len == stream_len, strm_start_off == 0)
            w0.wreg(
                vcmd_addr(vsi::SWREG258_STRM_BUF_LEN),
                &[regs.swreg258_strm_buf_len, regs.swreg259_strm_start_off],
                false,
            )
            .map_err(|_| PilotError::WireAudit("WREG SWREG258..259 failed"))?;

            // 7. SWREG265..266 (AXI4 OSTD thresholds = 0x40, wr_shaper_bypass = 1)
            w0.wreg(
                vcmd_addr(SWREG265_AXI4_MISC),
                &[regs.swreg265_axi4_misc, regs.swreg266_cfg_misc],
                false,
            )
            .map_err(|_| PilotError::WireAudit("WREG SWREG265..266 failed"))?;

            // 8. SWREG318..334 (timeout overrides + full PP0 grayscale raster config)
            w0.wreg(
                vcmd_addr(vsi::SWREG318_EXT_TIMEOUT),
                &[
                    regs.swreg318_ext_timeout,
                    regs.swreg319_timeout,
                    regs.swreg320_pp0_cfg,
                    regs.swreg321_pp0_swap,
                    regs.swreg322_pp0_scale0,
                    regs.swreg323_pp0_scale1,
                    regs.swreg324_pp0_scale2,
                    regs.swreg325_pp0_lu_msb,
                    regs.swreg326_pp0_lu_lsb,
                    regs.swreg327_pp0_ch_msb,
                    regs.swreg328_pp0_ch_lsb,
                    regs.swreg329_pp0_stride,
                    regs.swreg330_pp0_crop_xy,
                    regs.swreg331_pp0_in_wh,
                    regs.swreg332_pp0_out_wh,
                    regs.swreg333_pp0_bot_msb,
                    regs.swreg334_pp0_bot_lsb,
                ],
                false,
            )
            .map_err(|_| PilotError::WireAudit("WREG SWREG318..334 failed"))?;

            // 9. Explicitly disable PP1 so stale state cannot DMA.
            w0.wreg(
                vcmd_addr(vsi::SWREG342_PP1_CFG),
                &[regs.swreg342_pp1_cfg],
                false,
            )
            .map_err(|_| PilotError::WireAudit("WREG SWREG342 failed"))?;

            // 10. Trigger decode (`SWREG1 = IRQ_DEC_E`) and STALL on bit 8 (`0x0100`).
            w0.wreg(vcmd_addr(vsi::SWREG1_IRQ), &[vsi::IRQ_DEC_E], false)
                .map_err(|_| PilotError::WireAudit("WREG SWREG1 start failed"))?;
            w0.stall(VCMD_STALL_MASK_VSI_DEC, false)
                .map_err(|_| PilotError::WireAudit("STALL(0x0100) failed"))?;

            // 11. Capture 8-word VSI status block into guarded `vsi_status_span`:
            //     [0]=SWREG0 (ID), [1]=SWREG1 (IRQ), [2..3]=SWREG168..169 (stream end ptr),
            //     [4..5]=SWREG62..63 (MB loc & cycles), [6]=SWREG315 (end offset),
            //     [7]=SWREG320 (PP0 status).
            let vsi_va = buffers.vsi_status_span.dev_va;
            w0.rreg(vcmd_addr(vsi::SWREG0_ID), 1, false, vsi_va)
                .map_err(|_| PilotError::WireAudit("RREG SWREG0 failed"))?;
            w0.rreg(vcmd_addr(vsi::SWREG1_IRQ), 1, false, vsi_va + 4)
                .map_err(|_| PilotError::WireAudit("RREG SWREG1 failed"))?;
            w0.rreg(vcmd_addr(vsi::SWREG168_STRM_MSB), 2, false, vsi_va + 8)
                .map_err(|_| PilotError::WireAudit("RREG SWREG168..169 failed"))?;
            w0.rreg(vcmd_addr(vsi::SWREG62_MB_LOC), 2, false, vsi_va + 16)
                .map_err(|_| PilotError::WireAudit("RREG SWREG62..63 failed"))?;
            w0.rreg(vcmd_addr(vsi::SWREG315_STRM_END_OFF), 1, false, vsi_va + 24)
                .map_err(|_| PilotError::WireAudit("RREG SWREG315 failed"))?;
            w0.rreg(vcmd_addr(vsi::SWREG320_PP0_CFG), 1, false, vsi_va + 28)
                .map_err(|_| PilotError::WireAudit("RREG SWREG320 failed"))?;

            // 12. Clear VSI SWREG1 (`sw_dec_e=0, sw_dec_irq=0`) so decoder retires quiescent.
            w0.wreg(vcmd_addr(vsi::SWREG1_IRQ), &[0], false)
                .map_err(|_| PilotError::WireAudit("WREG SWREG1 clear failed"))?;

            // 13. Link to 64B-aligned CB1 (4 QWORDs = 32B: 16B RREG + 16B terminal JMP).
            let after_jmp = w0.len() + 16;
            second_off = (after_jmp + (CB_ALIGN as usize - 1)) & !(CB_ALIGN as usize - 1);
            w0.jmp(
                buffers.cb_span.dev_va + second_off as u64,
                4,
                1,
                false,
                true,
            )
            .map_err(|_| PilotError::WireAudit("CB0 JMP failed"))?;
            first_len = w0.len();
        }

        let cb0_summary = validate_cb(&buf[..first_len], false)
            .map_err(|_| PilotError::WireAudit("CB0 failed canonical validate_cb"))?;

        let cb1_summary = {
            let mut w1 = CbWriter::new(&mut buf[second_off..]);
            w1.rreg(
                REG_HW_VERSION,
                OPERATIONAL_REGS,
                false,
                buffers.vcmd_status_span.dev_va,
            )
            .map_err(|_| PilotError::WireAudit("CB1 RREG SWREG0..26 failed"))?;
            w1.jmp(0, 0, 2, true, false)
                .map_err(|_| PilotError::WireAudit("CB1 terminal JMP failed"))?;
            second_len = w1.len();
            total_len = second_off + second_len;
            validate_cb(w1.as_bytes(), false)
                .map_err(|_| PilotError::WireAudit("CB1 failed canonical validate_cb"))?
        };
        buf.truncate(total_len);

        if (total_len as u64) > buffers.cb_span.bytes {
            return Err(PilotError::BufferLayout(
                "encoded CB exceeds cb_span length",
            ));
        }

        let plan = Self {
            core,
            capability: Self::CAPABILITY,
            synthesis,
            buffers,
            policy,
            regs,
            cb_bytes: buf,
            first_cb_bytes: first_len as u32,
            second_cb_offset: second_off as u32,
            second_cb_bytes: second_len as u32,
            rdy_cmdbuf_count: 2,
            expected_cb_id: 1,
            cb0_summary,
            cb1_summary,
        };

        // Run independent wire-level preflight audit before returning the plan!
        // The fixture was validated before encoding and is still borrowed.
        audit_plan_against_fixture(&plan, fixture)?;
        Ok(plan)
    }
}

fn validate_pilot_fixture(fixture: &PilotFixture) -> PilotResult<()> {
    validate_pilot_geometry(fixture.width, fixture.height)?;
    if fixture.jpeg_bytes.is_empty() || fixture.jpeg_bytes.len() > PILOT_MAX_JPEG_BYTES {
        return Err(PilotError::InvalidBitstream(
            "fixture JPEG size out of bounded 64 KiB pilot limit",
        ));
    }
    if fixture.qtable_dma.len() != PILOT_QTABLE_BUFFER_BYTES as usize {
        return Err(PilotError::InvalidBitstream("wrong qtable_dma buffer size"));
    }
    // Re-derive parsed metadata, reference pixels, and packed DMA tables
    // directly from `jpeg_bytes` so post-construction mutation of any public
    // `PilotFixture` field fails closed.
    let reparsed = parse_grayscale_jpeg(&fixture.jpeg_bytes)?;
    validate_pilot_geometry(reparsed.width, reparsed.height)?;
    if reparsed.restart_interval != 0 {
        return Err(PilotError::InvalidBitstream(
            "pilot requires DRI=0 grayscale JPEG",
        ));
    }
    if fixture.width != reparsed.width
        || fixture.height != reparsed.height
        || fixture.parsed != reparsed
    {
        return Err(PilotError::InvalidBitstream(
            "fixture parsed metadata does not match JPEG bitstream",
        ));
    }
    let expected_y = reference_decode_grayscale_jpeg(&fixture.jpeg_bytes, &reparsed)?;
    if fixture.reference_y != expected_y {
        return Err(PilotError::InvalidBitstream(
            "fixture reference_y does not match decoded JPEG bitstream",
        ));
    }
    let expected_qtable = pack_pilot_qtable_dma(&reparsed)?;
    if fixture.qtable_dma != expected_qtable {
        return Err(PilotError::InvalidBitstream(
            "fixture qtable_dma does not match packed JPEG tables",
        ));
    }
    Ok(())
}

fn validate_pilot_buffers(b: &PilotBuffers, jpeg_len: u64, policy: PilotPolicy) -> PilotResult<()> {
    let check_align_min =
        |span: PinnedSpan, min_bytes: u64, align: u64, want_w: bool, name: &'static str| {
            if span.bytes < min_bytes {
                return Err(PilotError::BufferLayout(name));
            }
            if !span.dev_va.is_multiple_of(align) {
                return Err(PilotError::BufferLayout(name));
            }
            if want_w && !span.writable {
                return Err(PilotError::BufferLayout(name));
            }
            if !want_w && span.writable {
                return Err(PilotError::BufferLayout(name));
            }
            Ok(())
        };

    check_align_min(b.cb_span, PILOT_CB_BUFFER_BYTES, 4096, false, "cb_span")?;
    check_align_min(
        b.vcmd_status_span,
        PILOT_VCMD_STATUS_BYTES,
        4096,
        true,
        "vcmd_status_span",
    )?;
    check_align_min(
        b.vsi_status_span,
        PILOT_VSI_STATUS_BYTES,
        CB_ALIGN,
        true,
        "vsi_status_span",
    )?;
    check_align_min(
        b.stream_span,
        jpeg_len,
        PILOT_STREAM_ALIGN,
        false,
        "stream_span",
    )?;
    check_align_min(
        b.qtable_span,
        PILOT_QTABLE_BUFFER_BYTES,
        PILOT_QTABLE_ALIGN,
        false,
        "qtable_span",
    )?;
    check_align_min(b.out_y_span, PILOT_Y_BUFFER_BYTES, 4096, true, "out_y_span")?;

    let spans = [
        ("cb_span", b.cb_span, false),
        ("vcmd_status_span", b.vcmd_status_span, false),
        ("vsi_status_span", b.vsi_status_span, false),
        ("stream_span", b.stream_span, true),
        ("qtable_span", b.qtable_span, true),
        ("out_y_span", b.out_y_span, true),
    ];

    for &(name, span, is_media) in &spans {
        let cls = classify_dev_va(span.dev_va, span.bytes);
        if cls == MemoryRegionClass::Invalid {
            return Err(PilotError::BufferLayout(name));
        }
        if policy.require_hbm_for_media && is_media && cls != MemoryRegionClass::HbmDram {
            return Err(PilotError::BufferLayout(
                "media buffer must reside in HBM under strict pilot policy",
            ));
        }
    }

    // Strict pairwise non-aliasing check.
    for i in 0..spans.len() {
        let a = spans[i].1;
        for &(_, c, _) in &spans[i + 1..] {
            if a.overlaps(c) {
                return Err(PilotError::BufferLayout("overlapping DMA spans"));
            }
        }
    }

    Ok(())
}

// =========================================================================
// Independent Wire Disassembler & Preflight Audit
// =========================================================================

/// Decoded VCMD packet emitted by the independent pilot disassembler.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecodedPacket {
    Wreg {
        start_reg: u16,
        fix: bool,
        values: Vec<u32>,
    },
    Rreg {
        start_reg: u16,
        count: u32,
        fix: bool,
        dst_va: u64,
    },
    Stall {
        intr_mask: u16,
        immediate: bool,
    },
    Jmp {
        next_cb_va: u64,
        qwords: u16,
        cb_id: u32,
        ie: bool,
        rdy: bool,
    },
    ClrInt {
        reg: u16,
        op_type: u8,
        bitmask: u32,
    },
    Nop,
    End,
}

/// Independent VCMD wire packet disassembler (separate from `g2cf-proto`'s
/// `validate_cb`) used to audit exact programmed register sequences and DMA
/// addresses in CB0 and CB1.
pub fn disassemble_cb(cb: &[u8]) -> PilotResult<Vec<DecodedPacket>> {
    if cb.is_empty() || !cb.len().is_multiple_of(8) {
        return Err(PilotError::WireAudit(
            "CB length must be non-empty 8B-aligned",
        ));
    }
    let mut off = 0usize;
    let mut out = Vec::new();
    while off < cb.len() {
        let w0 = read_u32_le(cb, off);
        let op = Opcode::from_u32((w0 & vcmd::OPCODE_MASK) >> vcmd::OPCODE_SHIFT)
            .map_err(|_| PilotError::WireAudit("unknown VCMD opcode"))?;
        match op {
            Opcode::Wreg => {
                let fix = (w0 & vcmd::FIX_BIT) != 0;
                let raw_len = (w0 & vcmd::LENGTH_MASK) >> vcmd::LENGTH_SHIFT;
                let count = if raw_len == 0 { 1024 } else { raw_len };
                let start_reg = (w0 & vcmd::REG_ADDR_MASK) as u16;
                let pkt_bytes = vcmd::wreg_packet_bytes(count)
                    .ok_or(PilotError::WireAudit("invalid WREG count"))?;
                if off + pkt_bytes > cb.len() {
                    return Err(PilotError::WireAudit("truncated WREG packet"));
                }
                let mut values = Vec::with_capacity(count as usize);
                for i in 0..count as usize {
                    values.push(read_u32_le(cb, off + 4 + i * 4));
                }
                // Trailing alignment pad word (for even `count`) must be zero.
                if count.is_multiple_of(2) && read_u32_le(cb, off + 4 + (count as usize) * 4) != 0 {
                    return Err(PilotError::WireAudit("non-zero WREG padding word"));
                }
                out.push(DecodedPacket::Wreg {
                    start_reg,
                    fix,
                    values,
                });
                off += pkt_bytes;
            }
            Opcode::Rreg => {
                if off + 16 > cb.len() {
                    return Err(PilotError::WireAudit("truncated RREG packet"));
                }
                let fix = (w0 & vcmd::FIX_BIT) != 0;
                let raw_len = (w0 & vcmd::LENGTH_MASK) >> vcmd::LENGTH_SHIFT;
                let count = if raw_len == 0 { 1024 } else { raw_len };
                let start_reg = (w0 & vcmd::REG_ADDR_MASK) as u16;
                let lsb = read_u32_le(cb, off + 4);
                let msb = read_u32_le(cb, off + 8);
                let pad = read_u32_le(cb, off + 12);
                if pad != 0 {
                    return Err(PilotError::WireAudit("non-zero RREG reserved word3"));
                }
                let dst_va = (u64::from(msb) << 32) | u64::from(lsb);
                out.push(DecodedPacket::Rreg {
                    start_reg,
                    count,
                    fix,
                    dst_va,
                });
                off += 16;
            }
            Opcode::Stall => {
                if off + 8 > cb.len() {
                    return Err(PilotError::WireAudit("truncated STALL packet"));
                }
                if (w0 & 0x03FF_0000) != 0 {
                    return Err(PilotError::WireAudit("non-zero STALL reserved bits"));
                }
                let immediate = (w0 & vcmd::STALL_IM_BIT) != 0;
                let intr_mask = (w0 & vcmd::STALL_MASK_MASK) as u16;
                if read_u32_le(cb, off + 4) != 0 {
                    return Err(PilotError::WireAudit("non-zero STALL word1"));
                }
                out.push(DecodedPacket::Stall {
                    intr_mask,
                    immediate,
                });
                off += 8;
            }
            Opcode::Jmp => {
                if off + 16 > cb.len() {
                    return Err(PilotError::WireAudit("truncated JMP packet"));
                }
                if (w0 & 0x01FF_0000) != 0 {
                    return Err(PilotError::WireAudit("non-zero JMP reserved bits"));
                }
                let rdy = (w0 & vcmd::JMP_RDY_BIT) != 0;
                let ie = (w0 & vcmd::JMP_IE_BIT) != 0;
                let qwords = (w0 & vcmd::JMP_LEN_MASK) as u16;
                let lsb = read_u32_le(cb, off + 4);
                let msb = read_u32_le(cb, off + 8);
                let cb_id = read_u32_le(cb, off + 12);
                let next_cb_va = (u64::from(msb) << 32) | u64::from(lsb);
                out.push(DecodedPacket::Jmp {
                    next_cb_va,
                    qwords,
                    cb_id,
                    ie,
                    rdy,
                });
                off += 16;
            }
            Opcode::ClrInt => {
                if off + 8 > cb.len() {
                    return Err(PilotError::WireAudit("truncated CLRINT packet"));
                }
                if (w0 & 0x01FF_0000) != 0 {
                    return Err(PilotError::WireAudit("non-zero CLRINT reserved bits"));
                }
                let op_type = ((w0 & vcmd::CLRINT_OP_MASK) >> vcmd::CLRINT_OP_SHIFT) as u8;
                let reg = (w0 & vcmd::CLRINT_ADDR_MASK) as u16;
                let bitmask = read_u32_le(cb, off + 4);
                out.push(DecodedPacket::ClrInt {
                    reg,
                    op_type,
                    bitmask,
                });
                off += 8;
            }
            Opcode::Nop => {
                if off + 8 > cb.len()
                    || (w0 & !vcmd::OPCODE_MASK) != 0
                    || read_u32_le(cb, off + 4) != 0
                {
                    return Err(PilotError::WireAudit("malformed NOP packet"));
                }
                out.push(DecodedPacket::Nop);
                off += 8;
            }
            Opcode::End => {
                if off + 8 > cb.len()
                    || (w0 & !vcmd::OPCODE_MASK) != 0
                    || read_u32_le(cb, off + 4) != 0
                {
                    return Err(PilotError::WireAudit("malformed END packet"));
                }
                out.push(DecodedPacket::End);
                off += 8;
            }
        }
    }
    Ok(out)
}

/// Independent end-to-end preflight auditor verifying every wire packet,
/// register ordering, alignment, swap/table coupling, PP0-only output discipline,
/// and linked termination invariant of a [`PilotPlan`].
pub fn preflight_audit_plan(plan: &PilotPlan, fixture: &PilotFixture) -> PilotResult<()> {
    validate_pilot_fixture(fixture)?;
    audit_plan_against_fixture(plan, fixture)
}

fn audit_plan_against_fixture(plan: &PilotPlan, fixture: &PilotFixture) -> PilotResult<()> {
    if plan.capability != PilotPlan::CAPABILITY {
        return Err(PilotError::WireAudit(
            "unexpected capability level on offline pilot plan",
        ));
    }
    plan.synthesis.validate_for_pilot()?;
    validate_pilot_buffers(&plan.buffers, fixture.jpeg_bytes.len() as u64, plan.policy)?;

    // Verify qtable DMA blob round-trips cleanly back to natural 8x8 DQT +
    // exact AC1/DC1 Huffman symbols + zero AC2/DC2 slots + zero tail padding.
    if fixture.qtable_dma[JPEG_QTABLE_1COMP_BYTES..]
        .iter()
        .any(|&b| b != 0)
    {
        return Err(PilotError::InvalidBitstream(
            "non-zero tail padding in qtable_dma",
        ));
    }
    let mut linear_tbl = [0u8; JPEG_QTABLE_1COMP_BYTES];
    unpack_vc8000d_jpeg_qtable_words(
        &fixture.qtable_dma[..JPEG_QTABLE_1COMP_BYTES],
        &mut linear_tbl,
    )
    .map_err(|_| PilotError::InvalidBitstream("qtable word unpack failed"))?;
    for k in 0..64 {
        let nat = usize::from(JPEG_ZIGZAG_TO_NATURAL[k]);
        if linear_tbl[nat] != fixture.parsed.qtable_zigzag[k] {
            return Err(PilotError::InvalidBitstream(
                "qtable_dma natural-order DQT mismatch",
            ));
        }
    }
    let ac1_len = fixture.parsed.ac_vals.len();
    let dc1_len = fixture.parsed.dc_vals.len();
    if ac1_len > 162
        || dc1_len > 12
        || linear_tbl[64..64 + ac1_len] != fixture.parsed.ac_vals[..]
        || linear_tbl[64 + ac1_len..226].iter().any(|&b| b != 0)
        || linear_tbl[226..388].iter().any(|&b| b != 0)
        || linear_tbl[388..388 + dc1_len] != fixture.parsed.dc_vals[..]
        || linear_tbl[388 + dc1_len..412].iter().any(|&b| b != 0)
    {
        return Err(PilotError::InvalidBitstream(
            "qtable_dma Huffman symbol table mismatch",
        ));
    }

    let cb0_end = plan.first_cb_bytes as usize;
    let cb1_start = plan.second_cb_offset as usize;
    let cb1_end = cb1_start
        .checked_add(plan.second_cb_bytes as usize)
        .ok_or(PilotError::WireAudit("CB1 length overflow"))?;
    if cb0_end == 0
        || cb0_end > cb1_start
        || cb1_end != plan.cb_bytes.len()
        || plan.cb_bytes.len() > PILOT_CB_BUFFER_BYTES as usize
        || !cb1_start.is_multiple_of(CB_ALIGN as usize)
    {
        return Err(PilotError::WireAudit("invalid CB0/CB1 slice offsets"));
    }
    if plan.cb_bytes[cb0_end..cb1_start].iter().any(|&b| b != 0) {
        return Err(PilotError::WireAudit("non-zero inter-CB alignment padding"));
    }

    let cb0_sum = validate_cb(&plan.cb_bytes[..cb0_end], false)
        .map_err(|_| PilotError::WireAudit("CB0 failed canonical validate_cb"))?;
    let cb1_sum = validate_cb(&plan.cb_bytes[cb1_start..cb1_end], false)
        .map_err(|_| PilotError::WireAudit("CB1 failed canonical validate_cb"))?;
    if plan.rdy_cmdbuf_count != 2
        || plan.expected_cb_id != 1
        || plan.cb0_summary != cb0_sum
        || plan.cb1_summary != cb1_sum
    {
        return Err(PilotError::WireAudit(
            "PilotPlan summary/count metadata does not match CB0/CB1 bytes",
        ));
    }

    let pkts0 = disassemble_cb(&plan.cb_bytes[..cb0_end])?;
    let pkts1 = disassemble_cb(&plan.cb_bytes[cb1_start..cb1_end])?;

    // Independently recompute every expected VSI_DEC setup register from
    // `fixture` + `plan.buffers` so ANY tampered wire register or mutated
    // `plan.regs` field fails closed.
    let scan_va = plan
        .buffers
        .stream_span
        .dev_va
        .checked_add(fixture.parsed.scan_data_offset as u64)
        .ok_or(PilotError::BufferLayout("stream scan VA overflow"))?;
    let aligned_scan_base_va = scan_va & !(PILOT_STREAM_ALIGN - 1);
    let strm_start_bit = ((scan_va - aligned_scan_base_va) * 8) as u32;
    if strm_start_bit > 120 || aligned_scan_base_va <= plan.buffers.stream_span.dev_va {
        return Err(PilotError::BufferLayout(
            "aligned scan base must lie strictly past SOI inside stream buffer",
        ));
    }
    let stream_end_va = plan
        .buffers
        .stream_span
        .dev_va
        .checked_add(fixture.jpeg_bytes.len() as u64)
        .ok_or(PilotError::BufferLayout("stream end VA overflow"))?;
    let aligned_stream_len = u32::try_from(stream_end_va - aligned_scan_base_va)
        .map_err(|_| PilotError::BufferLayout("aligned stream length exceeds u32"))?;

    let exp_sw2 = pack_swreg2_dev_cfg(0, 0, 0, PILOT_TAB_SWAP, true, false)
        .map_err(|_| PilotError::WireAudit("SWREG2 recompute failed"))?;
    let exp_sw3 = pack_swreg3(DecMode::Jpeg, false, false, true, true) | SWREG3_SLICE_DEC_DIS;
    let exp_sw4 = pack_swreg4(fixture.width, fixture.height)
        .map_err(|_| PilotError::WireAudit("SWREG4 recompute failed"))?;
    let exp_sw5 = pack_jpeg_swreg5(
        strm_start_bit,
        1,
        JpegSampling::Yuv400,
        false,
        true,
        false,
        false,
        false,
        false,
    )
    .map_err(|_| PilotError::WireAudit("SWREG5 recompute failed"))?;
    let exp_sw7 = pack_jpeg_swreg7(false, 0, 0, 0, 63)
        .map_err(|_| PilotError::WireAudit("SWREG7 recompute failed"))?;
    let exp_sw8 = pack_jpeg_swreg8_dri(0);
    let exp_sw12 = pack_jpeg_swreg12_sync(false);
    let exp_sw15 = pack_jpeg_swreg15_slice(0);
    let zero_bits = [0u8; 16];
    let exp_vlc = pack_jpeg_vlc_regs(
        &fixture.parsed.ac_bits,
        &zero_bits,
        &fixture.parsed.dc_bits,
        &zero_bits,
    )
    .map_err(|_| PilotError::WireAudit("VLC recompute failed"))?;
    let exp_sw329 = pack_stride_reg(PILOT_Y_STRIDE, 0)
        .map_err(|_| PilotError::WireAudit("SWREG329 recompute failed"))?;
    let exp_sw330 =
        pack_crop_xy(0, 0).map_err(|_| PilotError::WireAudit("SWREG330 recompute failed"))?;
    let exp_sw331 = pack_wh(fixture.width, fixture.height)
        .map_err(|_| PilotError::WireAudit("SWREG331 recompute failed"))?;
    let exp_sw332 = pack_wh(fixture.width, fixture.height)
        .map_err(|_| PilotError::WireAudit("SWREG332 recompute failed"))?;

    let expected_pilot_regs = PilotJpegRegs {
        swreg2_dev_cfg: exp_sw2,
        swreg3_dec_ctrl0: exp_sw3,
        swreg4_pic_params: exp_sw4,
        swreg5_strm_ctrl: exp_sw5,
        swreg6_stream_len: aligned_stream_len,
        swreg7_ctrl4: exp_sw7,
        swreg8_dri: exp_sw8,
        swreg12_sync: exp_sw12,
        swreg15_slice_h: exp_sw15,
        vlc: exp_vlc,
        swreg58_dev_cfg2: PILOT_SWREG58_DEFAULT,
        swreg60_axi_id: 0,
        swreg168_strm_msb: (aligned_scan_base_va >> 32) as u32,
        swreg169_strm_lsb: aligned_scan_base_va as u32,
        swreg174_qtable_msb: (plan.buffers.qtable_span.dev_va >> 32) as u32,
        swreg175_qtable_lsb: plan.buffers.qtable_span.dev_va as u32,
        swreg258_strm_buf_len: aligned_stream_len,
        swreg259_strm_start_off: 0,
        swreg265_axi4_misc: PILOT_SWREG265_DEFAULT,
        swreg266_cfg_misc: PILOT_SWREG266_BYPASS_SHAPER,
        swreg318_ext_timeout: PILOT_TIMEOUT_OVERRIDE_WORD,
        swreg319_timeout: PILOT_TIMEOUT_OVERRIDE_WORD,
        swreg320_pp0_cfg: 0x0000_0001,
        swreg321_pp0_swap: 0,
        swreg322_pp0_scale0: u32::from(PILOT_PP0_FMT_MONOCHROME_8B) << 18,
        swreg323_pp0_scale1: 0,
        swreg324_pp0_scale2: 0,
        swreg325_pp0_lu_msb: (plan.buffers.out_y_span.dev_va >> 32) as u32,
        swreg326_pp0_lu_lsb: plan.buffers.out_y_span.dev_va as u32,
        swreg327_pp0_ch_msb: 0,
        swreg328_pp0_ch_lsb: 0,
        swreg329_pp0_stride: exp_sw329,
        swreg330_pp0_crop_xy: exp_sw330,
        swreg331_pp0_in_wh: exp_sw331,
        swreg332_pp0_out_wh: exp_sw332,
        swreg333_pp0_bot_msb: 0,
        swreg334_pp0_bot_lsb: 0,
        swreg342_pp1_cfg: 0,
        aligned_scan_base_va,
        strm_start_bit,
        aligned_stream_len,
    };
    if plan.regs != expected_pilot_regs {
        return Err(PilotError::WireAudit(
            "PilotPlan::regs metadata does not match audited hardware registers",
        ));
    }

    let mut expected_regs: [(u16, u32, bool); 48] = [
        (vsi::SWREG2_DEV_CFG, exp_sw2, false),
        (vsi::SWREG3_DEC_CTRL0, exp_sw3, false),
        (vsi::SWREG4_PIC_PARAMS, exp_sw4, false),
        (vsi::SWREG5_STRM_CTRL, exp_sw5, false),
        (vsi::SWREG6_STREAM_LEN, aligned_stream_len, false),
        (vsi::SWREG7_CTRL4, exp_sw7, false),
        (vsi::SWREG8_CTRL5, exp_sw8, false),
        (vsi::SWREG12_HEVC_VP9_CTRL, exp_sw12, false),
        (vsi::SWREG15_JPEG_CTRL, exp_sw15, false),
        (vsi::SWREG16_AC1_1_6, exp_vlc[0], false),
        (vsi::SWREG17_AC1_7_10, exp_vlc[1], false),
        (vsi::SWREG18_AC1_11_14, exp_vlc[2], false),
        (vsi::SWREG19_AC1_15_AC2_4, exp_vlc[3], false),
        (vsi::SWREG20_AC2_5_8, exp_vlc[4], false),
        (vsi::SWREG21_AC2_9_10, exp_vlc[5], false),
        (vsi::SWREG22_AC2_13_16, exp_vlc[6], false),
        (vsi::SWREG23_DC1_1_8, exp_vlc[7], false),
        (vsi::SWREG24_DC1_9_16, exp_vlc[8], false),
        (vsi::SWREG25_DC2_1_8, exp_vlc[9], false),
        (vsi::SWREG26_DC2_9_16, exp_vlc[10], false),
        (vsi::SWREG58_DEV_CFG2, PILOT_SWREG58_DEFAULT, false),
        (SWREG60_AXI_ID_BASE, 0, false),
        (
            vsi::SWREG168_STRM_MSB,
            (aligned_scan_base_va >> 32) as u32,
            false,
        ),
        (vsi::SWREG169_STRM_LSB, aligned_scan_base_va as u32, false),
        (
            vsi::SWREG174_QTABLE_MSB,
            (plan.buffers.qtable_span.dev_va >> 32) as u32,
            false,
        ),
        (
            vsi::SWREG175_QTABLE_LSB,
            plan.buffers.qtable_span.dev_va as u32,
            false,
        ),
        (vsi::SWREG258_STRM_BUF_LEN, aligned_stream_len, false),
        (vsi::SWREG259_STRM_START_OFF, 0, false),
        (SWREG265_AXI4_MISC, PILOT_SWREG265_DEFAULT, false),
        (SWREG266_CFG_MISC, PILOT_SWREG266_BYPASS_SHAPER, false),
        (
            vsi::SWREG318_EXT_TIMEOUT,
            PILOT_TIMEOUT_OVERRIDE_WORD,
            false,
        ),
        (SWREG319_TIMEOUT, PILOT_TIMEOUT_OVERRIDE_WORD, false),
        (vsi::SWREG320_PP0_CFG, 0x0000_0001, false),
        (vsi::SWREG321_PP0_SWAP, 0, false),
        (
            vsi::SWREG322_PP0_SCALE0,
            u32::from(PILOT_PP0_FMT_MONOCHROME_8B) << 18,
            false,
        ),
        (vsi::SWREG323_PP0_SCALE1, 0, false),
        (vsi::SWREG324_PP0_SCALE2, 0, false),
        (
            vsi::SWREG325_PP0_LU_MSB,
            (plan.buffers.out_y_span.dev_va >> 32) as u32,
            false,
        ),
        (
            vsi::SWREG326_PP0_LU_LSB,
            plan.buffers.out_y_span.dev_va as u32,
            false,
        ),
        (vsi::SWREG327_PP0_CH_MSB, 0, false),
        (vsi::SWREG328_PP0_CH_LSB, 0, false),
        (vsi::SWREG329_PP0_STRIDE, exp_sw329, false),
        (vsi::SWREG330_PP0_CROP_XY, exp_sw330, false),
        (vsi::SWREG331_PP0_IN_WH, exp_sw331, false),
        (vsi::SWREG332_PP0_OUT_WH, exp_sw332, false),
        (vsi::SWREG333_PP0_B_MSB, 0, false),
        (vsi::SWREG334_PP0_B_LSB, 0, false),
        (vsi::SWREG342_PP1_CFG, 0, false),
    ];

    let vsi_va = plan.buffers.vsi_status_span.dev_va;
    let expected_rregs: [(u16, u32, u64); 6] = [
        (vcmd_addr(vsi::SWREG0_ID), 1, vsi_va),
        (vcmd_addr(vsi::SWREG1_IRQ), 1, vsi_va + 4),
        (vcmd_addr(vsi::SWREG168_STRM_MSB), 2, vsi_va + 8),
        (vcmd_addr(vsi::SWREG62_MB_LOC), 2, vsi_va + 16),
        (vcmd_addr(vsi::SWREG315_STRM_END_OFF), 1, vsi_va + 24),
        (vcmd_addr(vsi::SWREG320_PP0_CFG), 1, vsi_va + 28),
    ];

    // Audit CB0 ordering:
    // phase 0: setup WREGs -> phase 1: SWREG1=IRQ_DEC_E -> phase 2: STALL(0x0100)
    // -> phase 3: 6 exact VSI RREGs -> phase 4: SWREG1=0 -> phase 5: JMP(rdy=1, id=1)
    let mut phase = 0u8;
    let mut rreg_count = 0usize;

    for pkt in &pkts0 {
        match pkt {
            DecodedPacket::Wreg {
                start_reg,
                fix,
                values,
            } => {
                if *fix {
                    return Err(PilotError::WireAudit("unexpected FIX WREG in CB0"));
                }
                for (i, &val) in values.iter().enumerate() {
                    let reg = start_reg
                        .checked_add((i as u16) * 4)
                        .ok_or(PilotError::WireAudit("register offset overflow"))?;
                    if reg < SUB_VSI_DEC {
                        return Err(PilotError::WireAudit("CB0 wrote outside VSI_DEC"));
                    }
                    let vsi_off = reg - SUB_VSI_DEC;
                    // Forbid direct-output registers on build 0x1f84 (PP0-only!).
                    if matches!(
                        vsi_off,
                        vsi::SWREG64_OUT_Y_MSB
                            | vsi::SWREG65_OUT_Y_LSB
                            | vsi::SWREG98_OUT_C_MSB
                            | vsi::SWREG99_OUT_C_LSB
                            | vsi::SWREG314_OUT_STRIDE
                    ) {
                        return Err(PilotError::WireAudit(
                            "direct output SWREG64/65/98/99/314 forbidden on 0x1f84 PP0 pilot",
                        ));
                    }
                    if vsi_off == vsi::SWREG1_IRQ {
                        if phase == 0 && val == vsi::IRQ_DEC_E {
                            phase = 1;
                        } else if phase == 3 && rreg_count == expected_rregs.len() && val == 0 {
                            phase = 4;
                        } else {
                            return Err(PilotError::WireAudit(
                                "SWREG1 written in wrong phase or value",
                            ));
                        }
                        continue;
                    }
                    if phase != 0 {
                        return Err(PilotError::WireAudit(
                            "setup WREG appeared after SWREG1 start",
                        ));
                    }
                    let Some(slot) = expected_regs.iter_mut().find(|(off, _, _)| *off == vsi_off)
                    else {
                        return Err(PilotError::WireAudit(
                            "unexpected VSI_DEC register written in CB0",
                        ));
                    };
                    if slot.2 {
                        return Err(PilotError::WireAudit(
                            "duplicate VSI_DEC setup register write in CB0",
                        ));
                    }
                    if slot.1 != val {
                        return Err(PilotError::WireAudit(
                            "CB0 VSI_DEC setup register value mismatch",
                        ));
                    }
                    slot.2 = true;
                }
            }
            DecodedPacket::Stall {
                intr_mask,
                immediate,
            } => {
                if phase != 1 || *immediate || *intr_mask != VCMD_STALL_MASK_VSI_DEC {
                    return Err(PilotError::WireAudit(
                        "STALL must immediately follow SWREG1=IRQ_DEC_E with mask 0x0100",
                    ));
                }
                phase = 2;
            }
            DecodedPacket::Rreg {
                start_reg,
                count,
                fix,
                dst_va,
            } => {
                if (phase != 2 && phase != 3) || *fix || rreg_count >= expected_rregs.len() {
                    return Err(PilotError::WireAudit("VSI RREG in wrong phase or count"));
                }
                let (exp_reg, exp_cnt, exp_dst) = expected_rregs[rreg_count];
                if *start_reg != exp_reg || *count != exp_cnt || *dst_va != exp_dst {
                    return Err(PilotError::WireAudit(
                        "VSI RREG register, count, or destination VA mismatch",
                    ));
                }
                rreg_count += 1;
                phase = 3;
            }
            DecodedPacket::Jmp {
                next_cb_va,
                qwords,
                cb_id,
                ie,
                rdy,
            } => {
                let want_va = plan.buffers.cb_span.dev_va + u64::from(plan.second_cb_offset);
                if phase != 4
                    || !*rdy
                    || *ie
                    || *cb_id != 1
                    || *next_cb_va != want_va
                    || u32::from(*qwords) * 8 != plan.second_cb_bytes
                {
                    return Err(PilotError::WireAudit("CB0 linking JMP mismatch"));
                }
                phase = 5;
            }
            DecodedPacket::ClrInt { .. } | DecodedPacket::Nop | DecodedPacket::End => {
                return Err(PilotError::WireAudit(
                    "unexpected CLRINT/NOP/END packet in CB0",
                ));
            }
        }
    }

    if phase != 5
        || rreg_count != expected_rregs.len()
        || expected_regs.iter().any(|(_, _, seen)| !*seen)
    {
        return Err(PilotError::WireAudit(
            "CB0 missing one or more mandatory setup/sync/termination packets",
        ));
    }

    // Audit CB1: exact 2 packets: RREG VCMD SWREG0..26 -> vcmd_status_span, JMP(rdy=0, ie=1, id=2).
    if pkts1.len() != 2 {
        return Err(PilotError::WireAudit(
            "CB1 must contain exactly RREG + terminal JMP",
        ));
    }
    if pkts1[0]
        != (DecodedPacket::Rreg {
            start_reg: REG_HW_VERSION,
            count: OPERATIONAL_REGS,
            fix: false,
            dst_va: plan.buffers.vcmd_status_span.dev_va,
        })
    {
        return Err(PilotError::WireAudit(
            "CB1 RREG must dump VCMD SWREG0..26 to vcmd_status_span",
        ));
    }
    if pkts1[1]
        != (DecodedPacket::Jmp {
            next_cb_va: 0,
            qwords: 0,
            cb_id: 2,
            ie: true,
            rdy: false,
        })
    {
        return Err(PilotError::WireAudit(
            "CB1 terminal JMP must be rdy=0, ie=1, id=2",
        ));
    }

    Ok(())
}

// =========================================================================
// Zero-Trust Output, Guard, and Retirement Verification
// =========================================================================

/// Observed VCMD MMIO retirement registers read twice after interrupt wakeup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PilotVcmdRetirement {
    pub swreg0_version: u32,
    pub swreg3_exe_count: u32,
    pub swreg6_ar_len: u32,
    pub swreg7_r_beats: u32,
    pub swreg8_ar: u32,
    pub swreg9_rlast: u32,
    pub swreg10_aw_len: u32,
    pub swreg11_w_beats: u32,
    pub swreg12_aw: u32,
    pub swreg13_wlast: u32,
    pub swreg14_b: u32,
    pub swreg15_axi_status: u32,
    pub swreg16_control: u32,
    pub swreg17_irq_status: u32,
    pub swreg24_rdy_count: u32,
    pub swreg26_exe_id: u32,
}

impl PilotVcmdRetirement {
    /// True when all VCMD AXI read and write beat/burst counters are non-zero
    /// and balanced (ensuring actual CB fetches and RREG writes completed).
    #[must_use]
    pub const fn axi_balanced(&self) -> bool {
        self.swreg6_ar_len > 0
            && self.swreg8_ar > 0
            && self.swreg10_aw_len > 0
            && self.swreg12_aw > 0
            && self.swreg6_ar_len == self.swreg7_r_beats
            && self.swreg8_ar == self.swreg9_rlast
            && self.swreg10_aw_len == self.swreg11_w_beats
            && self.swreg12_aw == self.swreg13_wlast
            && self.swreg12_aw == self.swreg14_b
    }

    /// Construct a clean Tier A-faithful retirement snapshot (e.g., for offline
    /// verification tests). Note `swreg17_irq_status` may be `0` (auto-cleared
    /// by `VDEC_BRDG_CTRL` normal MSI-X FSM on HL-225) or `vcmd::IRQ_JMP`.
    #[must_use]
    pub const fn clean_hl225(swreg17_irq_status: u32) -> Self {
        Self {
            swreg0_version: EXPECTED_VCMD_VERSION,
            swreg3_exe_count: 2,
            swreg6_ar_len: 32,
            swreg7_r_beats: 32,
            swreg8_ar: 4,
            swreg9_rlast: 4,
            swreg10_aw_len: 22,
            swreg11_w_beats: 22,
            swreg12_aw: 7,
            swreg13_wlast: 7,
            swreg14_b: 7,
            swreg15_axi_status: WorkState::Pend.as_u32(),
            swreg16_control: 0,
            swreg17_irq_status,
            swreg24_rdy_count: 2,
            swreg26_exe_id: 1,
        }
    }
}

/// Decoded 8-word VSI status dump captured by CB0 `RREG`s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PilotVsiStatus {
    pub swreg0_id: u32,
    pub swreg1_irq: u32,
    pub strm_end_va: u64,
    pub swreg62_mb_loc: u32,
    pub swreg63_perf_cycles: u32,
    pub swreg315_strm_end_off: u32,
    pub swreg320_pp0_status: u32,
}

/// Summary produced by [`verify_pilot_execution`] when every guard, register,
/// retirement counter, and pixel check passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PilotVerifyReport {
    pub vsi_status: PilotVsiStatus,
    pub max_abs_pixel_diff: u8,
    pub exact_pixel_matches: usize,
    pub guard_bytes_verified: usize,
}

/// Pre-poison buffers with `STATUS_POISON_U32` and `GUARD_BYTE` prior to a
/// simulated or guarded execution so stale host memory can never fake success.
pub fn prepare_guarded_pilot_buffers(
    plan: &PilotPlan,
    cb_host: &mut [u8],
    vcmd_status_host: &mut [u8],
    vsi_status_host: &mut [u8],
    out_y_host: &mut [u8],
) -> PilotResult<()> {
    if cb_host.len() != PILOT_CB_BUFFER_BYTES as usize
        || vcmd_status_host.len() != PILOT_VCMD_STATUS_BYTES as usize
        || vsi_status_host.len() != PILOT_VSI_STATUS_BYTES as usize
        || out_y_host.len() != PILOT_Y_BUFFER_BYTES as usize
        || plan.cb_bytes.len() > PILOT_CB_BUFFER_BYTES as usize
    {
        return Err(PilotError::BufferLayout(
            "host buffer slice length mismatch",
        ));
    }

    // CB buffer: exact CB bytes + GUARD_BYTE tail.
    cb_host.fill(GUARD_BYTE);
    cb_host[..plan.cb_bytes.len()].copy_from_slice(&plan.cb_bytes);

    // VCMD status dump: pre-poison SWREG0..26 (108B), zero wait target [0x68..0x70),
    // and GUARD_BYTE across the remainder of the 4 KiB page.
    vcmd_status_host.fill(GUARD_BYTE);
    for chunk in vcmd_status_host[..108].chunks_exact_mut(4) {
        chunk.copy_from_slice(&STATUS_POISON_U32.to_le_bytes());
    }
    vcmd_status_host[0x68..0x70].fill(0);

    // VSI status dump: pre-poison 8 words (32B) + 32B GUARD_BYTE tail.
    vsi_status_host.fill(GUARD_BYTE);
    for chunk in vsi_status_host[..PILOT_VSI_STATUS_WORDS * 4].chunks_exact_mut(4) {
        chunk.copy_from_slice(&STATUS_POISON_U32.to_le_bytes());
    }

    // Output Y buffer: GUARD_BYTE across the entire 8 KiB page pair (including
    // every row-tail `[row * 128 + 48 .. row * 128 + 128)` and trailing 2048B!).
    out_y_host.fill(GUARD_BYTE);

    Ok(())
}

/// Zero-trust verifier checking CB immutability, VCMD retirement + AXI balance,
/// VCMD status dump, VSI status dump, every guard byte (including all 48
/// inter-row tails), and every decoded grayscale pixel against `fixture.reference_y`.
#[allow(clippy::too_many_arguments)]
pub fn verify_pilot_execution(
    plan: &PilotPlan,
    fixture: &PilotFixture,
    retirement: PilotVcmdRetirement,
    cb_host: &[u8],
    vcmd_status_host: &[u8],
    vsi_status_host: &[u8],
    out_y_host: &[u8],
    max_abs_pixel_diff: u8,
) -> PilotResult<PilotVerifyReport> {
    verify_audited_pilot(
        AuditedPilot::new(plan, fixture)?,
        retirement,
        cb_host,
        vcmd_status_host,
        vsi_status_host,
        out_y_host,
        max_abs_pixel_diff,
    )
}

// Public plans and fixtures can be edited between calls. Keep both borrowed
// from preflight through readback so the simulator can use the same audit.
pub(super) struct AuditedPilot<'a> {
    plan: &'a PilotPlan,
    fixture: &'a PilotFixture,
}

impl<'a> AuditedPilot<'a> {
    pub(super) fn new(plan: &'a PilotPlan, fixture: &'a PilotFixture) -> PilotResult<Self> {
        preflight_audit_plan(plan, fixture)?;
        Ok(Self { plan, fixture })
    }
}

pub(super) fn verify_audited_pilot(
    AuditedPilot { plan, fixture }: AuditedPilot<'_>,
    retirement: PilotVcmdRetirement,
    cb_host: &[u8],
    vcmd_status_host: &[u8],
    vsi_status_host: &[u8],
    out_y_host: &[u8],
    max_abs_pixel_diff: u8,
) -> PilotResult<PilotVerifyReport> {
    if cb_host.len() != PILOT_CB_BUFFER_BYTES as usize
        || vcmd_status_host.len() != PILOT_VCMD_STATUS_BYTES as usize
        || vsi_status_host.len() != PILOT_VSI_STATUS_BYTES as usize
        || out_y_host.len() != PILOT_Y_BUFFER_BYTES as usize
        || plan.cb_bytes.len() > PILOT_CB_BUFFER_BYTES as usize
    {
        return Err(PilotError::BufferLayout(
            "host buffer slice length mismatch",
        ));
    }
    let mut guard_bytes_verified = 0usize;

    // 1. Verify CB immutability and trailing CB guard bytes.
    if cb_host[..plan.cb_bytes.len()] != plan.cb_bytes[..] {
        return Err(PilotError::GuardCorrupted {
            region: "cb_payload",
            offset: 0,
        });
    }
    for (idx, &b) in cb_host[plan.cb_bytes.len()..].iter().enumerate() {
        if b != GUARD_BYTE {
            return Err(PilotError::GuardCorrupted {
                region: "cb_tail",
                offset: plan.cb_bytes.len() + idx,
            });
        }
        guard_bytes_verified += 1;
    }

    // 2. Verify VCMD MMIO retirement (handling HL-225 VDEC_BRDG_CTRL auto-clear of SWREG17).
    if retirement.swreg0_version != EXPECTED_VCMD_VERSION {
        return Err(PilotError::Retirement(
            "VCMD SWREG0 version does not match 0x4342_1103",
        ));
    }
    if retirement.swreg16_control & vcmd::CTRL_START_TRIGGER != 0 {
        return Err(PilotError::Retirement("VCMD start trigger still asserted"));
    }
    if WorkState::from_swreg15(retirement.swreg15_axi_status) != WorkState::Pend {
        return Err(PilotError::Retirement(
            "VCMD did not retire in WorkState::Pend (3)",
        ));
    }
    if retirement.swreg3_exe_count != 2
        || retirement.swreg24_rdy_count != 2
        || retirement.swreg26_exe_id != 1
    {
        return Err(PilotError::Retirement(
            "VCMD retirement counts/id do not match exe=2 ready=2 id=1",
        ));
    }
    if !retirement.axi_balanced() {
        return Err(PilotError::Retirement("VCMD AXI counters are unbalanced"));
    }
    if !matches!(retirement.swreg17_irq_status, 0 | vcmd::IRQ_JMP) {
        return Err(PilotError::Retirement(
            "VCMD SWREG17 contains abnormal/unexpected IRQ bits",
        ));
    }

    // 3. Verify VCMD status dump (SWREG0..26 at [+0x00..+0x6C], zero pad [0x6C..0x70],
    //    exact GUARD_BYTE from +0x70..+0x1000).
    let dump_ver = read_u32_le(vcmd_status_host, 0);
    let dump_exe = read_u32_le(vcmd_status_host, vcmd::REG_EXE_CMDBUF_COUNT as usize);
    let dump_sw17 = read_u32_le(vcmd_status_host, vcmd::REG_IRQ_STATUS as usize);
    let dump_rdy = read_u32_le(vcmd_status_host, vcmd::REG_RDY_CMDBUF_COUNT as usize);
    let dump_id = read_u32_le(vcmd_status_host, vcmd::REG_CMDBUF_EXE_ID as usize);
    let dump_id_hi = read_u32_le(vcmd_status_host, 0x6C);
    if dump_ver != EXPECTED_VCMD_VERSION
        || dump_exe != 1
        || dump_rdy != 2
        || dump_id != 1
        || dump_id_hi != 0
        || (dump_sw17 & vcmd::IRQ_ABNORMAL_MASK) != 0
        || (dump_sw17 & !vcmd::IRQ_VALID_MASK) != 0
    {
        return Err(PilotError::Retirement(
            "VCMD status dump words failed completion invariants",
        ));
    }
    for word_idx in 0..OPERATIONAL_REGS as usize {
        if read_u32_le(vcmd_status_host, word_idx * 4) == STATUS_POISON_U32 {
            return Err(PilotError::Retirement(
                "VCMD status dump still contains STATUS_POISON_U32",
            ));
        }
    }
    for (idx, &b) in vcmd_status_host[0x70..].iter().enumerate() {
        if b != GUARD_BYTE {
            return Err(PilotError::GuardCorrupted {
                region: "vcmd_status_tail",
                offset: 0x70 + idx,
            });
        }
        guard_bytes_verified += 1;
    }

    // 4. Verify VSI status dump (8 words + 32B guard tail).
    let mut vsi_words = [0u32; PILOT_VSI_STATUS_WORDS];
    for (i, slot) in vsi_words.iter_mut().enumerate() {
        let w = read_u32_le(vsi_status_host, i * 4);
        if w == STATUS_POISON_U32 {
            return Err(PilotError::Retirement(
                "VSI status dump still contains STATUS_POISON_U32",
            ));
        }
        *slot = w;
    }
    for (idx, &b) in vsi_status_host[PILOT_VSI_STATUS_WORDS * 4..]
        .iter()
        .enumerate()
    {
        if b != GUARD_BYTE {
            return Err(PilotError::GuardCorrupted {
                region: "vsi_status_tail",
                offset: PILOT_VSI_STATUS_WORDS * 4 + idx,
            });
        }
        guard_bytes_verified += 1;
    }

    let vsi_status = PilotVsiStatus {
        swreg0_id: vsi_words[0],
        swreg1_irq: vsi_words[1],
        strm_end_va: (u64::from(vsi_words[2]) << 32) | u64::from(vsi_words[3]),
        swreg62_mb_loc: vsi_words[4],
        swreg63_perf_cycles: vsi_words[5],
        swreg315_strm_end_off: vsi_words[6],
        swreg320_pp0_status: vsi_words[7],
    };

    if (vsi_status.swreg0_id >> 16) != u32::from(VC8000D_HW_PRODUCT_ID) {
        return Err(PilotError::Retirement(
            "VSI status SWREG0 product ID is not 0x8001",
        ));
    }
    if (vsi_status.swreg1_irq & vsi::IRQ_RDY_INT) == 0 {
        return Err(PilotError::Retirement(
            "VSI status SWREG1 missing IRQ_RDY_INT",
        ));
    }
    if (vsi_status.swreg1_irq & VSI_SWREG1_FAULT_MASK) != 0 {
        return Err(PilotError::Retirement(
            "VSI status SWREG1 reported decoder fault/error/timeout/abort",
        ));
    }
    let min_end = plan.regs.aligned_scan_base_va;
    let max_end = plan
        .regs
        .aligned_scan_base_va
        .saturating_add(u64::from(plan.regs.aligned_stream_len) + 16);
    if vsi_status.strm_end_va <= min_end || vsi_status.strm_end_va > max_end {
        return Err(PilotError::Retirement(
            "VSI SWREG168/169 stream end VA out of bounds",
        ));
    }
    if vsi_status.swreg62_mb_loc == 0 {
        return Err(PilotError::Retirement(
            "VSI SWREG62 macroblock location is zero",
        ));
    }
    if vsi_status.swreg63_perf_cycles == 0 {
        return Err(PilotError::Retirement(
            "VSI SWREG63 perf cycle count is zero",
        ));
    }
    let max_off = plan.regs.aligned_stream_len.saturating_add(16);
    if vsi_status.swreg315_strm_end_off == 0 || vsi_status.swreg315_strm_end_off > max_off {
        return Err(PilotError::Retirement(
            "VSI SWREG315 stream end offset out of bounds",
        ));
    }
    if (vsi_status.swreg320_pp0_status & 0xF) != 1 {
        return Err(PilotError::Retirement(
            "VSI SWREG320 PP0 status must have pp_out_e=1 and tile_e=0",
        ));
    }

    // 5. Verify Y surface: every active pixel vs reference, every row-tail guard,
    //    and the entire trailing 2048B page guard.
    let w = PILOT_WIDTH as usize;
    let h = PILOT_HEIGHT as usize;
    let stride = PILOT_Y_STRIDE as usize;
    let mut worst_diff = 0u8;
    let mut exact_matches = 0usize;

    for y in 0..h {
        let row_base = y * stride;
        for x in 0..w {
            let expected = fixture.reference_y[y * w + x];
            let observed = out_y_host[row_base + x];
            let diff = expected.abs_diff(observed);
            if diff == 0 {
                exact_matches += 1;
            }
            if diff > worst_diff {
                worst_diff = diff;
            }
            if diff > max_abs_pixel_diff {
                return Err(PilotError::PixelMismatch {
                    x: x as u32,
                    y: y as u32,
                    expected,
                    observed,
                    max_abs_diff: max_abs_pixel_diff,
                });
            }
        }
        // Check 80-byte inter-row guard tail `[w .. stride)`.
        for x in w..stride {
            if out_y_host[row_base + x] != GUARD_BYTE {
                return Err(PilotError::GuardCorrupted {
                    region: "out_y_row_tail",
                    offset: row_base + x,
                });
            }
            guard_bytes_verified += 1;
        }
    }
    for (idx, &b) in out_y_host[PILOT_Y_SURFACE_BYTES..].iter().enumerate() {
        if b != GUARD_BYTE {
            return Err(PilotError::GuardCorrupted {
                region: "out_y_page_tail",
                offset: PILOT_Y_SURFACE_BYTES + idx,
            });
        }
        guard_bytes_verified += 1;
    }

    Ok(PilotVerifyReport {
        vsi_status,
        max_abs_pixel_diff: worst_diff,
        exact_pixel_matches: exact_matches,
        guard_bytes_verified,
    })
}
