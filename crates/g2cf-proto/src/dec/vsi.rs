// SPDX-License-Identifier: MIT OR Apache-2.0
//! `#![no_std]` Tier B Gaudi 2 `VSI_DEC` (VeriSilicon VC8000D + PP0/PP1)
//! register offsets, codec mode enums, synthesis register decoders, and
//! fail-closed surface/crop/stride geometry descriptors.
//!
//! Provenance: `specs/gaudi2/asic_reg_structs/vsi_dec_regs.h` and
//! `coral-sim/header/gaudi2/fs_core/fs_decoder.h`.

use crate::ProtoError;
use crate::dec::{CBX_SIZE, CapabilityLevel, SUB_VSI_DEC};

// VSI_DEC register offsets relative to VSI_DEC base (+0x1000 in VCMD space).
pub const SWREG0_ID: u16 = 0x000;
pub const SWREG1_IRQ: u16 = 0x004;
pub const SWREG2_DEV_CFG: u16 = 0x008;
pub const SWREG3_DEC_CTRL0: u16 = 0x00C;
pub const SWREG4_PIC_PARAMS: u16 = 0x010;
pub const SWREG5_STRM_CTRL: u16 = 0x014;
pub const SWREG6_STREAM_LEN: u16 = 0x018;
pub const SWREG7_CTRL4: u16 = 0x01C;
pub const SWREG8_CTRL5: u16 = 0x020;
pub const SWREG9_CTRL6: u16 = 0x024;
pub const SWREG10_RLIST0: u16 = 0x028;
pub const SWREG11_I4X4_OR_VP9: u16 = 0x02C;
pub const SWREG12_HEVC_VP9_CTRL: u16 = 0x030;
pub const SWREG13_HEVC_QP: u16 = 0x034;
pub const SWREG14_RLIST1: u16 = 0x038;
pub const SWREG15_JPEG_CTRL: u16 = 0x03C;
pub const SWREG16_AC1_1_6: u16 = 0x040;
pub const SWREG17_AC1_7_10: u16 = 0x044;
pub const SWREG18_AC1_11_14: u16 = 0x048;
pub const SWREG19_AC1_15_AC2_4: u16 = 0x04C;
pub const SWREG20_AC2_5_8: u16 = 0x050;
pub const SWREG21_AC2_9_10: u16 = 0x054;
pub const SWREG22_AC2_13_16: u16 = 0x058;
pub const SWREG23_DC1_1_8: u16 = 0x05C;
pub const SWREG24_DC1_9_16: u16 = 0x060;
pub const SWREG25_DC2_1_8: u16 = 0x064;
pub const SWREG26_DC2_9_16: u16 = 0x068;
pub const SWREG27_DC3_1_8: u16 = 0x06C;
pub const SWREG30_REF0_1_NBR: u16 = 0x078;
pub const SWREG38_REF_LTERM: u16 = 0x098;
pub const SWREG39_REF_VALID: u16 = 0x09C;
pub const SWREG50_SYNTH0: u16 = 0x0C8;
pub const SWREG54_SYNTH1: u16 = 0x0D8;
pub const SWREG56_SYNTH2: u16 = 0x0E0;
pub const SWREG57_FUSE: u16 = 0x0E4;
pub const SWREG58_DEV_CFG2: u16 = 0x0E8;
pub const SWREG61_PP_FUSE: u16 = 0x0F4;
pub const SWREG62_MB_LOC: u16 = 0x0F8;
pub const SWREG63_PERF_CYCLES: u16 = 0x0FC;
pub const SWREG64_OUT_Y_MSB: u16 = 0x100;
pub const SWREG65_OUT_Y_LSB: u16 = 0x104;
pub const SWREG66_REF0_Y_MSB: u16 = 0x108;
pub const SWREG98_OUT_C_MSB: u16 = 0x188;
pub const SWREG99_OUT_C_LSB: u16 = 0x18C;
pub const SWREG100_REF0_C_MSB: u16 = 0x190;
pub const SWREG132_OUT_DMV_MSB: u16 = 0x210;
pub const SWREG133_OUT_DMV_LSB: u16 = 0x214;
pub const SWREG134_REF0_DMV_MSB: u16 = 0x218;
pub const SWREG166_TILE_MSB: u16 = 0x298;
pub const SWREG167_TILE_LSB: u16 = 0x29C;
pub const SWREG168_STRM_MSB: u16 = 0x2A0;
pub const SWREG169_STRM_LSB: u16 = 0x2A4;
pub const SWREG170_SCALE_MSB: u16 = 0x2A8;
pub const SWREG171_SCALE_LSB: u16 = 0x2AC;
pub const SWREG172_PROB_MSB: u16 = 0x2B0;
pub const SWREG173_PROB_LSB: u16 = 0x2B4;
pub const SWREG174_QTABLE_MSB: u16 = 0x2B8;
pub const SWREG175_QTABLE_LSB: u16 = 0x2BC;
pub const SWREG176_I4X4_DC_MSB: u16 = 0x2C0;
pub const SWREG177_I4X4_DC_LSB: u16 = 0x2C4;
pub const SWREG178_VFILT_MSB: u16 = 0x2C8;
pub const SWREG179_VFILT_LSB: u16 = 0x2CC;
pub const SWREG180_VSAO_MSB: u16 = 0x2D0;
pub const SWREG181_VSAO_LSB: u16 = 0x2D4;
pub const SWREG182_BSD_CTRL_MSB: u16 = 0x2D8;
pub const SWREG183_BSD_CTRL_LSB: u16 = 0x2DC;
pub const SWREG258_STRM_BUF_LEN: u16 = 0x408;
pub const SWREG259_STRM_START_OFF: u16 = 0x40C;
pub const SWREG260_PP_SYNTH3: u16 = 0x410;
pub const SWREG261_ERR_INFO: u16 = 0x414;
pub const SWREG309_BUILD_ID: u16 = 0x4D4;
pub const SWREG313_SYNTH7: u16 = 0x4E4;
pub const SWREG314_OUT_STRIDE: u16 = 0x4E8;
pub const SWREG315_STRM_END_OFF: u16 = 0x4EC;
pub const SWREG318_EXT_TIMEOUT: u16 = 0x4F8;
// PP0 registers (SWREG320..341).
pub const SWREG320_PP0_CFG: u16 = 0x500;
pub const SWREG321_PP0_SWAP: u16 = 0x504;
pub const SWREG322_PP0_SCALE0: u16 = 0x508;
pub const SWREG323_PP0_SCALE1: u16 = 0x50C;
pub const SWREG324_PP0_SCALE2: u16 = 0x510;
pub const SWREG325_PP0_LU_MSB: u16 = 0x514;
pub const SWREG326_PP0_LU_LSB: u16 = 0x518;
pub const SWREG327_PP0_CH_MSB: u16 = 0x51C;
pub const SWREG328_PP0_CH_LSB: u16 = 0x520;
pub const SWREG329_PP0_STRIDE: u16 = 0x524;
pub const SWREG330_PP0_CROP_XY: u16 = 0x528;
pub const SWREG331_PP0_IN_WH: u16 = 0x52C;
pub const SWREG332_PP0_OUT_WH: u16 = 0x530;
pub const SWREG333_PP0_B_MSB: u16 = 0x534;
pub const SWREG334_PP0_B_LSB: u16 = 0x538;
pub const SWREG337_PP0_IN_STRIDE: u16 = 0x544;
pub const SWREG338_PP0_IN_LU_MSB: u16 = 0x548;
pub const SWREG339_PP0_IN_LU_LSB: u16 = 0x54C;
pub const SWREG340_PP0_IN_CH_MSB: u16 = 0x550;
pub const SWREG341_PP0_IN_CH_LSB: u16 = 0x554;
// PP1 registers (SWREG342..358).
pub const SWREG342_PP1_CFG: u16 = 0x558;
pub const SWREG347_PP1_LU_MSB: u16 = 0x56C;
pub const SWREG348_PP1_LU_LSB: u16 = 0x570;
pub const SWREG349_PP1_CH_MSB: u16 = 0x574;
pub const SWREG350_PP1_CH_LSB: u16 = 0x578;
pub const SWREG351_PP1_STRIDE: u16 = 0x57C;
pub const SWREG352_PP1_CROP_XY: u16 = 0x580;
pub const SWREG353_PP1_IN_WH: u16 = 0x584;
pub const SWREG354_PP1_OUT_WH: u16 = 0x588;
pub const SWREG355_PP1_B_MSB: u16 = 0x58C;
pub const SWREG356_PP1_B_LSB: u16 = 0x590;
// Color conversion & Lanczos (SWREG410..414, 437..446).
pub const SWREG410_PP0_DITHER: u16 = 0x668;
pub const SWREG411_PP0_CSC0: u16 = 0x66C;
pub const SWREG412_PP0_CSC1: u16 = 0x670;
pub const SWREG413_PP0_CSC2: u16 = 0x674;
pub const SWREG414_PP0_CSC3: u16 = 0x678;
pub const SWREG437_LANCZOS_EXT: u16 = 0x6D4;
pub const SWREG438_PP0_LANC_MSB: u16 = 0x6D8;
pub const SWREG439_PP0_LANC_LSB: u16 = 0x6DC;
pub const SWREG446_MAX_OFF: u16 = 0x6F8;

/// Convert a `VSI_DEC`-relative register offset into its VCMD `StartRegAddr`.
#[must_use]
pub const fn vcmd_addr(vsi_off: u16) -> u16 {
    SUB_VSI_DEC + vsi_off
}

// SWREG1 interrupt & trigger bits (`vsi_dec_regs.h`).
pub const IRQ_DEC_E: u32 = 1 << 0;
pub const IRQ_STRM_CORRUPTED: u32 = 1 << 1;
pub const IRQ_BUS_INT_DIS: u32 = 1 << 2;
pub const IRQ_IRQ_DIS: u32 = 1 << 4;
pub const IRQ_ABORT_E: u32 = 1 << 5;
pub const IRQ_IRQ: u32 = 1 << 8;
pub const IRQ_ABORT_INT: u32 = 1 << 11;
pub const IRQ_RDY_INT: u32 = 1 << 12;
pub const IRQ_BUS_INT: u32 = 1 << 13;
pub const IRQ_BUFFER_INT: u32 = 1 << 14;
pub const IRQ_ASO_INT: u32 = 1 << 15;
pub const IRQ_ERROR_INT: u32 = 1 << 16;
pub const IRQ_SLICE_INT: u32 = 1 << 17;
pub const IRQ_TIMEOUT: u32 = 1 << 18;
pub const IRQ_LAST_SLICE_INT: u32 = 1 << 19;
pub const IRQ_NO_SLICE_INT: u32 = 1 << 20;
pub const IRQ_EXT_TIMEOUT_INT: u32 = 1 << 21;
pub const IRQ_LINE_CNT_INT: u32 = 1 << 22;
pub const IRQ_TILE_INT: u32 = 1 << 23;
pub const IRQ_PIC_INF: u32 = 1 << 24;
pub const IRQ_SCAN_RDY: u32 = 1 << 25;

/// Evidenced `SWREG3.sw_dec_mode` values (`fs_decoder.h::EDecMode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum DecMode {
    Jpeg = 3,
    Hevc = 12,
    Vp9 = 13,
    RawPp = 14,
    H264H10p = 15,
}

impl DecMode {
    pub const fn from_u32(v: u32) -> Result<Self, ProtoError> {
        match v {
            3 => Ok(Self::Jpeg),
            12 => Ok(Self::Hevc),
            13 => Ok(Self::Vp9),
            14 => Ok(Self::RawPp),
            15 => Ok(Self::H264H10p),
            _ => Err(ProtoError::UnknownVariant(v)),
        }
    }

    #[must_use]
    pub const fn client_type(self) -> u32 {
        match self {
            Self::H264H10p => 1,
            Self::Jpeg => 3,
            Self::Vp9 => 11,
            Self::Hevc => 12,
            Self::RawPp => 14,
        }
    }

    /// Explicit evidence/execution gate for each codec mode.
    #[must_use]
    pub const fn capability_level(self) -> CapabilityLevel {
        match self {
            Self::Jpeg | Self::RawPp => CapabilityLevel::SimulatedWithUnverifiedTableLayout,
            Self::H264H10p | Self::Hevc | Self::Vp9 => CapabilityLevel::MetadataAndRegisterMapOnly,
        }
    }
}

/// Evidenced JPEG chroma subsampling modes (`fs_decoder.h::EJpegMode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum JpegSampling {
    Yuv400 = 0,
    Yuv420 = 2,
    Yuv422 = 3,
    Yuv444 = 4,
    Yuv440 = 5,
    Yuv411 = 6,
}

impl JpegSampling {
    pub const fn from_u32(v: u32) -> Result<Self, ProtoError> {
        match v {
            0 => Ok(Self::Yuv400),
            2 => Ok(Self::Yuv420),
            3 => Ok(Self::Yuv422),
            4 => Ok(Self::Yuv444),
            5 => Ok(Self::Yuv440),
            6 => Ok(Self::Yuv411),
            _ => Err(ProtoError::UnknownVariant(v)),
        }
    }
}

/// Software-plan surface pixel format (kept distinct from unverified HW PP enum codes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum PixelFormat {
    Nv12 = 1,
    Yuv420p = 2,
    Yuv422p = 3,
    Yuv444p = 4,
    Gray8 = 5,
    Rgb24Packed = 6,
    Rgb24Planar = 7,
}

impl PixelFormat {
    pub const fn from_u32(v: u32) -> Result<Self, ProtoError> {
        match v {
            1 => Ok(Self::Nv12),
            2 => Ok(Self::Yuv420p),
            3 => Ok(Self::Yuv422p),
            4 => Ok(Self::Yuv444p),
            5 => Ok(Self::Gray8),
            6 => Ok(Self::Rgb24Packed),
            7 => Ok(Self::Rgb24Planar),
            _ => Err(ProtoError::UnknownVariant(v)),
        }
    }
}

/// Compute the VSI_DEC register offset for DPB reference slot `idx` (`0..=15`) luma MSB.
pub const fn swreg_ref_y_msb(idx: usize) -> Result<u16, ProtoError> {
    if idx >= 16 {
        Err(ProtoError::OutOfRange)
    } else {
        Ok(SWREG66_REF0_Y_MSB + (idx as u16) * 8)
    }
}

/// Compute the VSI_DEC register offset for DPB reference slot `idx` (`0..=15`) chroma MSB.
pub const fn swreg_ref_c_msb(idx: usize) -> Result<u16, ProtoError> {
    if idx >= 16 {
        Err(ProtoError::OutOfRange)
    } else {
        Ok(SWREG100_REF0_C_MSB + (idx as u16) * 8)
    }
}

/// Compute the VSI_DEC register offset for DPB reference slot `idx` (`0..=15`) dir-MV MSB.
pub const fn swreg_ref_dmv_msb(idx: usize) -> Result<u16, ProtoError> {
    if idx >= 16 {
        Err(ProtoError::OutOfRange)
    } else {
        Ok(SWREG134_REF0_DMV_MSB + (idx as u16) * 8)
    }
}

/// Pack `SWREG2` device/endianness/clock-gating config (`vsi_dec_regs.h` Tier B,
/// `SetCommonConfigRegs` Tier C).
pub const fn pack_swreg2_dev_cfg(
    strm_swap: u8,
    pic_swap: u8,
    dirmv_swap: u8,
    tab_swap: u8,
    clk_gate_e: bool,
    tiled_mode_lsb: bool,
) -> Result<u32, ProtoError> {
    if strm_swap > 0xF || pic_swap > 0xF || dirmv_swap > 0xF || tab_swap > 0xF {
        return Err(ProtoError::OutOfRange);
    }
    Ok(((strm_swap as u32) << 28)
        | ((pic_swap as u32) << 24)
        | ((dirmv_swap as u32) << 20)
        | ((tab_swap as u32) << 12)
        | if clk_gate_e { 1 << 10 } else { 0 }
        | if tiled_mode_lsb { 1 << 7 } else { 0 })
}

/// Pack `SWREG3` (`sw_dec_mode[31:27]`, `sw_pjpeg_e[24]`, `sw_jpeg_interleaved_e[22]`,
/// `sw_dec_out_dis[15]`, `sw_last_buffer_e[0]`).
#[must_use]
pub const fn pack_swreg3(
    mode: DecMode,
    pjpeg: bool,
    jpeg_interleaved: bool,
    dec_out_dis: bool,
    last_buffer: bool,
) -> u32 {
    ((mode as u32) << 27)
        | if pjpeg { 1 << 24 } else { 0 }
        | if jpeg_interleaved { 1 << 22 } else { 0 }
        | if dec_out_dis { 1 << 15 } else { 0 }
        | if last_buffer { 1 << 0 } else { 0 }
}

/// Pack `SWREG4` picture dimensions in 8-pixel CBs (`width_cbs[31:19]`, `height_cbs[18:6]`).
pub const fn pack_swreg4(width_px: u32, height_px: u32) -> Result<u32, ProtoError> {
    if width_px == 0 || height_px == 0 {
        return Err(ProtoError::OutOfRange);
    }
    let w_cbs = width_px.div_ceil(CBX_SIZE);
    let h_cbs = height_px.div_ceil(CBX_SIZE);
    if w_cbs > 0x1FFF || h_cbs > 0x1FFF {
        return Err(ProtoError::OutOfRange);
    }
    Ok((w_cbs << 19) | (h_cbs << 6))
}

/// Pack `SWREG314` / `SWREG329` / `SWREG337` / `SWREG351` stride pair (`y[31:16]`, `c[15:0]`).
pub const fn pack_stride_reg(y_stride: u32, c_stride: u32) -> Result<u32, ProtoError> {
    if y_stride > 0xFFFF || c_stride > 0xFFFF {
        return Err(ProtoError::OutOfRange);
    }
    Ok((y_stride << 16) | c_stride)
}

/// Pack `SWREG330` / `SWREG352` crop start (`start_x[28:16]`, `start_y[12:0]`).
pub const fn pack_crop_xy(start_x: u32, start_y: u32) -> Result<u32, ProtoError> {
    if start_x > 0x1FFF || start_y > 0x1FFF {
        return Err(ProtoError::OutOfRange);
    }
    Ok((start_x << 16) | start_y)
}

/// Pack `SWREG331` / `SWREG332` / `SWREG353` / `SWREG354` (`width[31:16]`, `height[15:0]`).
pub const fn pack_wh(width: u32, height: u32) -> Result<u32, ProtoError> {
    if width == 0 || height == 0 || width > 0xFFFF || height > 0xFFFF {
        return Err(ProtoError::OutOfRange);
    }
    Ok((width << 16) | height)
}

/// PP0 YCbCr-to-RGB color space conversion standards (Tier C `libhvldec.so`
/// `DAT_001fb900` / `PPSetRegs`, Q14 fixed-point `1.0 == 0x4000`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum CscStandard {
    Bt601Full = 0,
    Bt601Limited = 1,
    Bt709Full = 2,
    Bt709Limited = 3,
    Bt2020Full = 4,
    Bt2020Limited = 5,
}

impl CscStandard {
    pub const fn from_u32(v: u32) -> Result<Self, ProtoError> {
        match v {
            0 => Ok(Self::Bt601Full),
            1 => Ok(Self::Bt601Limited),
            2 => Ok(Self::Bt709Full),
            3 => Ok(Self::Bt709Limited),
            4 => Ok(Self::Bt2020Full),
            5 => Ok(Self::Bt2020Limited),
            _ => Err(ProtoError::UnknownVariant(v)),
        }
    }

    #[must_use]
    pub const fn is_full_range(self) -> bool {
        matches!(self, Self::Bt601Full | Self::Bt709Full | Self::Bt2020Full)
    }

    /// Q14 `(Y_mult, R_Cr, G_Cr, G_Cb, B_Cb)` coefficients matching `DAT_001fb900`.
    #[must_use]
    pub const fn q14_coeffs(self) -> [u16; 5] {
        match self {
            Self::Bt601Full => [0x4000, 0x59BA, 0x2DB4, 0x1606, 0x7168],
            Self::Bt601Limited => [0x4A85, 0x6625, 0x3408, 0x1913, 0x811A],
            Self::Bt709Full => [0x4000, 0x64CA, 0x1DF6, 0x0BFD, 0x76C2],
            Self::Bt709Limited => [0x4A85, 0x72BC, 0x221B, 0x0DA6, 0x8732],
            Self::Bt2020Full => [0x4000, 0x5E60, 0x2491, 0x0A88, 0x7869],
            Self::Bt2020Limited => [0x4A85, 0x6B70, 0x2996, 0x0BFD, 0x8913],
        }
    }

    /// Pack `SWREG411..SWREG414` (`vsi_dec_regs.h` Tier B + `PPSetRegs` Tier C).
    #[must_use]
    pub const fn pack_regs(self) -> CscRegs {
        let [y, r_cr, g_cr, g_cb, b_cb] = self.q14_coeffs();
        // Limited-range Y black offset = 16 in SWREG411.sw_color_coefff[9:0]; full = 0.
        let coeff_f = if self.is_full_range() { 0u32 } else { 16u32 };
        CscRegs {
            swreg411_csc0: coeff_f,
            swreg412_csc1: ((y as u32) << 16) | (y as u32),
            swreg413_csc2: ((g_cr as u32) << 16) | (r_cr as u32),
            swreg414_csc3: ((b_cb as u32) << 16) | (g_cb as u32),
        }
    }
}

/// Cross-wire `SWREG411..SWREG414` CSC register quartet (`struct g2cf_dec_csc_regs`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CscRegs {
    pub swreg411_csc0: u32,
    pub swreg412_csc1: u32,
    pub swreg413_csc2: u32,
    pub swreg414_csc3: u32,
}

/// Verified subset of `SWREG320.sw_pp_out_rgb_fmt` (Tier C `PPSetRegs`/`CheckPpUnitConfig`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum PpRgbFormat {
    Rgb888 = 0,
    Bgr888 = 1,
}

/// Pack `SWREG322..SWREG324` PP0 scaling ratios (`vsi_dec_regs.h` Tier B + `PPSetRegs`
/// / `CheckPpUnitConfig` Tier C). Enforces non-zero dims and <= 3x upscale bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PpScaleRegs {
    pub hor_scale_mode: u8,
    pub ver_scale_mode: u8,
    pub swreg322_scale0: u32,
    pub swreg323_scale1: u32,
    pub swreg324_scale2: u32,
}

pub const fn pack_pp_scale_regs(
    in_w: u32,
    in_h: u32,
    out_w: u32,
    out_h: u32,
    pp_in_format: u8,
    pp_out_format: u8,
    full_range_ycbcr: bool,
) -> Result<PpScaleRegs, ProtoError> {
    if in_w == 0
        || in_h == 0
        || out_w == 0
        || out_h == 0
        || pp_in_format > 0x1F
        || pp_out_format > 0x1F
    {
        return Err(ProtoError::OutOfRange);
    }
    if (out_w as u64) > (in_w as u64) * 3 || (out_h as u64) > (in_h as u64) * 3 {
        return Err(ProtoError::OutOfRange);
    }
    let (h_mode, wratio, inv_w) = if out_w == in_w {
        (0u8, 0u32, 0u32)
    } else if out_w > in_w {
        if out_w < 2 || in_w < 2 {
            return Err(ProtoError::OutOfRange);
        }
        let r = (((in_w as u64 - 1) << 16) / (out_w as u64 - 1)) as u32;
        let inv = (((out_w as u64 - 1) << 16) / (in_w as u64 - 1)) as u32;
        (1u8, r & 0x3_FFFF, inv & 0xFFFF)
    } else {
        let r = (((out_w as u64) << 16) / (in_w as u64)) as u32;
        let inv = (((in_w as u64) << 16) / (out_w as u64)) as u32;
        (2u8, r & 0x3_FFFF, inv & 0xFFFF)
    };
    let (v_mode, hratio, inv_h) = if out_h == in_h {
        (0u8, 0u32, 0u32)
    } else if out_h > in_h {
        if out_h < 2 || in_h < 2 {
            return Err(ProtoError::OutOfRange);
        }
        let r = (((in_h as u64 - 1) << 16) / (out_h as u64 - 1)) as u32;
        let inv = (((out_h as u64 - 1) << 16) / (in_h as u64 - 1)) as u32;
        (1u8, r & 0x3_FFFF, inv & 0xFFFF)
    } else {
        let r = (((out_h as u64) << 16) / (in_h as u64)) as u32;
        let inv = (((in_h as u64) << 16) / (out_h as u64)) as u32;
        (2u8, r & 0x3_FFFF, inv & 0xFFFF)
    };
    let swreg322_scale0 = ((pp_in_format as u32) << 27)
        | ((h_mode as u32) << 25)
        | ((v_mode as u32) << 23)
        | ((pp_out_format as u32) << 18)
        | hratio;
    let swreg323_scale1 = (if full_range_ycbcr { 1u32 << 29 } else { 0 }) | wratio;
    let swreg324_scale2 = (inv_w << 16) | inv_h;
    Ok(PpScaleRegs {
        hor_scale_mode: h_mode,
        ver_scale_mode: v_mode,
        swreg322_scale0,
        swreg323_scale1,
        swreg324_scale2,
    })
}

/// Decoded hardware synthesis capabilities from `SWREG50`, `SWREG54`, `SWREG56`, `SWREG260`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SynthCaps {
    pub max_width: u16,
    pub max_height: u16,
    pub jpeg_supported: bool,
    pub pjpeg_supported: bool,
    pub h264_prof: u8,
    pub h264_high10p: bool,
    pub hevc_prof: u8,
    pub vp9_prof: u8,
    pub addr64_supported: bool,
    pub pp_exist: bool,
    pub pp_crop_exist: bool,
    pub pp_p010_supported: bool,
}

impl SynthCaps {
    /// Literal legacy JPEG_PROF and ADDR64_SUPPORTED bits. Use
    /// [Self::from_vc8000d] for a VC8000D synthesis report.
    #[must_use]
    pub const fn from_regs(swreg50: u32, swreg54: u32, swreg56: u32, swreg260: u32) -> Self {
        Self {
            max_width: (swreg50 & 0xFFFF) as u16,
            max_height: (swreg56 & 0x7FFF) as u16,
            jpeg_supported: ((swreg50 >> 28) & 1) != 0,
            pjpeg_supported: ((swreg50 >> 22) & 1) != 0,
            h264_prof: ((swreg50 >> 24) & 3) as u8,
            h264_high10p: ((swreg50 >> 20) & 1) != 0,
            hevc_prof: ((swreg56 >> 26) & 7) as u8,
            vp9_prof: ((swreg56 >> 29) & 7) as u8,
            addr64_supported: ((swreg54 >> 5) & 1) != 0,
            pp_exist: ((swreg260 >> 31) & 1) != 0,
            pp_crop_exist: ((swreg260 >> 27) & 1) != 0,
            pp_p010_supported: ((swreg260 >> 25) & 1) != 0,
        }
    }

    /// Tier B Gaudi 2 DCORE0_DEC0_VSI masks. The newer JPEG profile
    /// (SWREG50.HJPEG_PROF) and 64-bit master address width
    /// (SWREG56.ADDR_M_W) can be set while the legacy bits are clear.
    /// These are synthesis features, independent of fuse and driver policy.
    #[must_use]
    pub const fn from_vc8000d(swreg50: u32, swreg54: u32, swreg56: u32, swreg260: u32) -> Self {
        let mut caps = Self::from_regs(swreg50, swreg54, swreg56, swreg260);
        caps.jpeg_supported |= swreg50 & (1 << 17) != 0;
        caps.addr64_supported |= swreg56 & (1 << 20) != 0;
        caps
    }
}

/// Cross-wire crop rectangle matching `struct g2cf_dec_crop` in `dec_abi.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CropRect {
    pub start_x: u32,
    pub start_y: u32,
    pub width: u32,
    pub height: u32,
}

impl CropRect {
    pub const fn validate_within(self, src_width: u32, src_height: u32) -> Result<(), ProtoError> {
        if self.width == 0 || self.height == 0 {
            return Err(ProtoError::OutOfRange);
        }
        if (self.start_x as u64) + (self.width as u64) > (src_width as u64)
            || (self.start_y as u64) + (self.height as u64) > (src_height as u64)
        {
            return Err(ProtoError::OutOfRange);
        }
        Ok(())
    }
}

/// Cross-wire surface descriptor matching `struct g2cf_dec_surface` in `dec_abi.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SurfaceDesc {
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub y_stride: u32,
    pub c_stride: u32,
    pub reserved: u32,
    pub plane0_va: u64,
    pub plane1_va: u64,
    pub plane2_va: u64,
    pub plane0_bytes: u64,
    pub plane1_bytes: u64,
    pub plane2_bytes: u64,
}

impl SurfaceDesc {
    /// Fail-closed validation of format, dimensions, strides, 64-bit buffer
    /// bounds, overflow, and pairwise plane non-aliasing.
    pub fn validate(&self, crop: Option<CropRect>) -> Result<PixelFormat, ProtoError> {
        if self.reserved != 0 {
            return Err(ProtoError::OutOfRange);
        }
        if self.width == 0 || self.height == 0 || self.width > 16_384 || self.height > 16_384 {
            return Err(ProtoError::OutOfRange);
        }
        if let Some(c) = crop {
            c.validate_within(self.width, self.height)?;
        }
        let fmt = PixelFormat::from_u32(self.format)?;
        let (min_y_stride, min_c_stride, c_height, plane_count) = match fmt {
            PixelFormat::Gray8 => (self.width, 0, 0, 1usize),
            PixelFormat::Nv12 => {
                if !self.width.is_multiple_of(2) || !self.height.is_multiple_of(2) {
                    return Err(ProtoError::OutOfRange);
                }
                (self.width, self.width, self.height / 2, 2)
            }
            PixelFormat::Yuv420p => {
                if !self.width.is_multiple_of(2) || !self.height.is_multiple_of(2) {
                    return Err(ProtoError::OutOfRange);
                }
                (self.width, self.width / 2, self.height / 2, 3)
            }
            PixelFormat::Yuv422p => {
                if !self.width.is_multiple_of(2) {
                    return Err(ProtoError::OutOfRange);
                }
                (self.width, self.width / 2, self.height, 3)
            }
            PixelFormat::Yuv444p | PixelFormat::Rgb24Planar => {
                (self.width, self.width, self.height, 3)
            }
            PixelFormat::Rgb24Packed => (
                self.width.checked_mul(3).ok_or(ProtoError::OutOfRange)?,
                0,
                0,
                1,
            ),
        };

        if self.y_stride < min_y_stride || self.y_stride > 0xFFFF {
            return Err(ProtoError::OutOfRange);
        }
        if c_height > 0 {
            if self.c_stride < min_c_stride || self.c_stride > 0xFFFF {
                return Err(ProtoError::OutOfRange);
            }
        } else if self.c_stride != 0 {
            return Err(ProtoError::OutOfRange);
        }

        let req0 = (self.y_stride as u64) * (self.height as u64);
        let req1 = if plane_count >= 2 {
            (self.c_stride as u64) * (c_height as u64)
        } else {
            0
        };
        let req2 = if plane_count >= 3 { req1 } else { 0 };

        let planes = [
            (self.plane0_va, self.plane0_bytes, req0),
            (self.plane1_va, self.plane1_bytes, req1),
            (self.plane2_va, self.plane2_bytes, req2),
        ];
        for (idx, &(va, bytes, req)) in planes.iter().enumerate() {
            if idx < plane_count {
                if va == 0 || bytes < req || va.checked_add(bytes).is_none() {
                    return Err(ProtoError::OutOfRange);
                }
            } else if va != 0 || bytes != 0 {
                return Err(ProtoError::OutOfRange);
            }
        }

        for i in 0..plane_count {
            let (a0, alen, _) = planes[i];
            let a1 = a0 + alen;
            for &(b0, blen, _) in &planes[(i + 1)..plane_count] {
                let b1 = b0 + blen;
                if a0 < b1 && b0 < a1 {
                    return Err(ProtoError::OutOfRange);
                }
            }
        }

        Ok(fmt)
    }
}
