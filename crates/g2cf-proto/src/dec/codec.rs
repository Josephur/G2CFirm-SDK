// SPDX-License-Identifier: MIT OR Apache-2.0
//! `#![no_std]` clean-room VC8000D codec register & hardware table packers for
//! Gaudi 2 `VSI_DEC` (JPEG, H.264 High10P, HEVC, VP9).
//!
//! Provenance:
//! - Tier B: `specs/gaudi2/asic_reg_structs/vsi_dec_regs.h` (register offsets
//!   and named bitfield positions for `SWREG2..39`, `SWREG64..183`, `SWREG314`).
//! - Tier B: `coral-sim/header/gaudi2/fs_core/fs_decoder.h` (`EDecMode`,
//!   `EJpegMode`).
//! - Tier C: `libhvldec.so` (1.24.1-482, SHA-256 `927c86d62b56...`) `hwDecRegSpec`
//!   (`0x8001` VC8000D table), `FUN_00199070` (`qtable_base` quant + Huffman
//!   symbol word-packing), `FUN_0019b6e0` (`SWREG16..26` VLC code-length counts),
//!   `FUN_0019cd70` / `JpegDecInitHW` (`SWREG5`/`SWREG7`/`SWREG8`/`SWREG12`/`SWREG15`),
//!   `H264RunAsic`, `HevcSetRegs`, and `Vp9AsicInitPicture`.
//!
//! All video codec plans remain gated at [`super::CapabilityLevel::MetadataAndRegisterMapOnly`]
//! and JPEG/PP plans remain gated at [`super::CapabilityLevel::SimulatedWithUnverifiedTableLayout`]
//! until Tier A live silicon qualification succeeds.

use crate::ProtoError;
use crate::dec::vsi::{
    DecMode, JpegSampling, pack_stride_reg, pack_swreg2_dev_cfg, pack_swreg3, pack_swreg4,
};
use crate::dec::{
    JPEG_AC_SYM_SLOTS, JPEG_DC_SYM_SLOTS, JPEG_QTABLE_1COMP_BYTES, JPEG_QTABLE_3COMP_BYTES,
};

/// ITU-T T.81 zigzag index -> 8x8 natural raster index (`raster[ZIGZAG[i]] = dqt_zigzag[i]`).
/// Cross-checked against Tier C `libhvldec.so` `DAT_001fb560`.
pub const JPEG_ZIGZAG_TO_NATURAL: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Pack all 64 JPEG Huffman code-length counts into `SWREG16..SWREG26` (11 `u32`s).
///
/// Matches Tier C `libhvldec.so` `FUN_0019b6e0` / `DAT_0020c860` bit positions
/// and Tier B `vsi_dec_regs.h` (`SWREG17`, `SWREG21..26`).
pub fn pack_jpeg_vlc_regs(
    ac1: &[u8; 16],
    ac2: &[u8; 16],
    dc1: &[u8; 16],
    dc2: &[u8; 16],
) -> Result<[u32; 11], ProtoError> {
    validate_ac_counts(ac1)?;
    validate_ac_counts(ac2)?;
    validate_dc_counts(dc1)?;
    validate_dc_counts(dc2)?;

    let sw16 = u32::from(ac1[0])
        | (u32::from(ac1[1]) << 3)
        | (u32::from(ac1[2]) << 7)
        | (u32::from(ac1[3]) << 11)
        | (u32::from(ac1[4]) << 16)
        | (u32::from(ac1[5]) << 24);
    let sw17 = u32::from(ac1[6])
        | (u32::from(ac1[7]) << 8)
        | (u32::from(ac1[8]) << 16)
        | (u32::from(ac1[9]) << 24);
    let sw18 = u32::from(ac1[10])
        | (u32::from(ac1[11]) << 8)
        | (u32::from(ac1[12]) << 16)
        | (u32::from(ac1[13]) << 24);
    let sw19 = u32::from(ac1[14])
        | (u32::from(ac1[15]) << 8)
        | (u32::from(ac2[0]) << 16)
        | (u32::from(ac2[1]) << 19)
        | (u32::from(ac2[2]) << 23)
        | (u32::from(ac2[3]) << 27);
    let sw20 = u32::from(ac2[4])
        | (u32::from(ac2[5]) << 8)
        | (u32::from(ac2[6]) << 16)
        | (u32::from(ac2[7]) << 24);
    let sw21 = u32::from(ac2[8])
        | (u32::from(ac2[9]) << 8)
        | (u32::from(ac2[10]) << 16)
        | (u32::from(ac2[11]) << 24);
    let sw22 = u32::from(ac2[12])
        | (u32::from(ac2[13]) << 8)
        | (u32::from(ac2[14]) << 16)
        | (u32::from(ac2[15]) << 24);
    let sw23 = pack_dc_lo(dc1);
    let sw24 = pack_dc_hi(dc1);
    let sw25 = pack_dc_lo(dc2);
    let sw26 = pack_dc_hi(dc2);

    Ok([
        sw16, sw17, sw18, sw19, sw20, sw21, sw22, sw23, sw24, sw25, sw26,
    ])
}

/// Unpack `SWREG16..SWREG26` back into `(ac1, ac2, dc1, dc2)` code-length counts.
#[must_use]
pub fn unpack_jpeg_vlc_regs(vlc: &[u32; 11]) -> ([u8; 16], [u8; 16], [u8; 16], [u8; 16]) {
    let ac1 = [
        (vlc[0] & 0x03) as u8,
        ((vlc[0] >> 3) & 0x07) as u8,
        ((vlc[0] >> 7) & 0x0F) as u8,
        ((vlc[0] >> 11) & 0x1F) as u8,
        ((vlc[0] >> 16) & 0x3F) as u8,
        ((vlc[0] >> 24) & 0x7F) as u8,
        (vlc[1] & 0xFF) as u8,
        ((vlc[1] >> 8) & 0xFF) as u8,
        ((vlc[1] >> 16) & 0xFF) as u8,
        ((vlc[1] >> 24) & 0xFF) as u8,
        (vlc[2] & 0xFF) as u8,
        ((vlc[2] >> 8) & 0xFF) as u8,
        ((vlc[2] >> 16) & 0xFF) as u8,
        ((vlc[2] >> 24) & 0xFF) as u8,
        (vlc[3] & 0xFF) as u8,
        ((vlc[3] >> 8) & 0xFF) as u8,
    ];
    let ac2 = [
        ((vlc[3] >> 16) & 0x03) as u8,
        ((vlc[3] >> 19) & 0x07) as u8,
        ((vlc[3] >> 23) & 0x0F) as u8,
        ((vlc[3] >> 27) & 0x1F) as u8,
        (vlc[4] & 0x3F) as u8,
        ((vlc[4] >> 8) & 0x7F) as u8,
        ((vlc[4] >> 16) & 0xFF) as u8,
        ((vlc[4] >> 24) & 0xFF) as u8,
        (vlc[5] & 0xFF) as u8,
        ((vlc[5] >> 8) & 0xFF) as u8,
        ((vlc[5] >> 16) & 0xFF) as u8,
        ((vlc[5] >> 24) & 0xFF) as u8,
        (vlc[6] & 0xFF) as u8,
        ((vlc[6] >> 8) & 0xFF) as u8,
        ((vlc[6] >> 16) & 0xFF) as u8,
        ((vlc[6] >> 24) & 0xFF) as u8,
    ];
    let dc1 = unpack_dc_pair(vlc[7], vlc[8]);
    let dc2 = unpack_dc_pair(vlc[9], vlc[10]);
    (ac1, ac2, dc1, dc2)
}

fn validate_ac_counts(c: &[u8; 16]) -> Result<(), ProtoError> {
    // Field widths in SWREG16/19/20: L1=2b, L2=3b, L3=4b, L4=5b, L5=6b, L6=7b.
    const MAX_W: [u8; 6] = [3, 7, 15, 31, 63, 127];
    let mut i = 0;
    while i < 6 {
        if c[i] > MAX_W[i] {
            return Err(ProtoError::OutOfRange);
        }
        i += 1;
    }
    let mut sum = 0usize;
    let mut j = 0;
    while j < 16 {
        sum += usize::from(c[j]);
        j += 1;
    }
    if sum > JPEG_AC_SYM_SLOTS {
        return Err(ProtoError::OutOfRange);
    }
    Ok(())
}

fn validate_dc_counts(c: &[u8; 16]) -> Result<(), ProtoError> {
    if c[0] > 3 || c[1] > 7 {
        return Err(ProtoError::OutOfRange);
    }
    let mut sum = 0usize;
    let mut i = 0;
    while i < 16 {
        if i >= 2 && c[i] > 15 {
            return Err(ProtoError::OutOfRange);
        }
        sum += usize::from(c[i]);
        i += 1;
    }
    if sum > JPEG_DC_SYM_SLOTS {
        return Err(ProtoError::OutOfRange);
    }
    Ok(())
}

const fn pack_dc_lo(c: &[u8; 16]) -> u32 {
    (c[0] as u32)
        | ((c[1] as u32) << 4)
        | ((c[2] as u32) << 8)
        | ((c[3] as u32) << 12)
        | ((c[4] as u32) << 16)
        | ((c[5] as u32) << 20)
        | ((c[6] as u32) << 24)
        | ((c[7] as u32) << 28)
}

const fn pack_dc_hi(c: &[u8; 16]) -> u32 {
    (c[8] as u32)
        | ((c[9] as u32) << 4)
        | ((c[10] as u32) << 8)
        | ((c[11] as u32) << 12)
        | ((c[12] as u32) << 16)
        | ((c[13] as u32) << 20)
        | ((c[14] as u32) << 24)
        | ((c[15] as u32) << 28)
}

const fn unpack_dc_pair(lo: u32, hi: u32) -> [u8; 16] {
    [
        (lo & 0x03) as u8,
        ((lo >> 4) & 0x07) as u8,
        ((lo >> 8) & 0x0F) as u8,
        ((lo >> 12) & 0x0F) as u8,
        ((lo >> 16) & 0x0F) as u8,
        ((lo >> 20) & 0x0F) as u8,
        ((lo >> 24) & 0x0F) as u8,
        ((lo >> 28) & 0x0F) as u8,
        (hi & 0x0F) as u8,
        ((hi >> 4) & 0x0F) as u8,
        ((hi >> 8) & 0x0F) as u8,
        ((hi >> 12) & 0x0F) as u8,
        ((hi >> 16) & 0x0F) as u8,
        ((hi >> 20) & 0x0F) as u8,
        ((hi >> 24) & 0x0F) as u8,
        ((hi >> 28) & 0x0F) as u8,
    ]
}

/// Pack VC8000D JPEG `SWREG5` control register (Tier C `DAT_0020c860` / `JpegDecInitHW`).
///
/// - `[31:25]`: `sw_strm_start_bit` (`0..=127`, bit offset from aligned stream base)
/// - `[12:11]`: `sw_jpeg_qtables` (`1` for YUV400, `3` for 3-component)
/// - `[10:8]`: `sw_jpeg_mode` ([`JpegSampling`])
/// - `[7]`: `sw_jpeg_filright_e` (odd right-edge 8px MCU fill for YUV400/440/444)
/// - `[6]`: `sw_jpeg_stream_all` (`1` for full-frame baseline)
/// - `[5]`: `sw_cr_ac_vlctable`, `[4]`: `sw_cb_ac_vlctable`
/// - `[3]`: `sw_cr_dc_vlctable`, `[2]`: `sw_cb_dc_vlctable`
#[allow(clippy::too_many_arguments)]
pub const fn pack_jpeg_swreg5(
    strm_start_bit: u32,
    num_qtables: u32,
    sampling: JpegSampling,
    filright_e: bool,
    stream_all: bool,
    cr_ac_sel: bool,
    cb_ac_sel: bool,
    cr_dc_sel: bool,
    cb_dc_sel: bool,
) -> Result<u32, ProtoError> {
    if strm_start_bit > 0x7F || (num_qtables != 1 && num_qtables != 3) {
        return Err(ProtoError::OutOfRange);
    }
    if matches!(sampling, JpegSampling::Yuv400) && num_qtables != 1 {
        return Err(ProtoError::OutOfRange);
    }
    if !matches!(sampling, JpegSampling::Yuv400) && num_qtables != 3 {
        return Err(ProtoError::OutOfRange);
    }
    Ok((strm_start_bit << 25)
        | (num_qtables << 11)
        | ((sampling as u32) << 8)
        | if filright_e { 1 << 7 } else { 0 }
        | if stream_all { 1 << 6 } else { 0 }
        | if cr_ac_sel { 1 << 5 } else { 0 }
        | if cb_ac_sel { 1 << 4 } else { 0 }
        | if cr_dc_sel { 1 << 3 } else { 0 }
        | if cb_dc_sel { 1 << 2 } else { 0 })
}

/// Decode `sw_jpeg_mode` (`SWREG5[10:8]`) from a JPEG `SWREG5` value.
pub const fn unpack_jpeg_swreg5_mode(swreg5: u32) -> Result<JpegSampling, ProtoError> {
    JpegSampling::from_u32((swreg5 >> 8) & 0x7)
}

/// Compute VC8000D JPEG edge-fill flags (`filright_e` in `SWREG5[7]`, `filbottom_e` in
/// `SWREG7[26]`) per Tier C `JpegDecInitHW`.
#[must_use]
pub const fn jpeg_edge_fill_flags(width: u32, height: u32, sampling: JpegSampling) -> (bool, bool) {
    let rem_w = width & 0xF;
    let rem_h = height & 0xF;
    let odd_right = rem_w >= 1 && rem_w <= 8;
    let odd_bottom = rem_h >= 1 && rem_h <= 8;
    let filright = odd_right
        && matches!(
            sampling,
            JpegSampling::Yuv400 | JpegSampling::Yuv440 | JpegSampling::Yuv444
        );
    let filbottom = odd_bottom
        && matches!(
            sampling,
            JpegSampling::Yuv400
                | JpegSampling::Yuv422
                | JpegSampling::Yuv444
                | JpegSampling::Yuv411
        );
    (filright, filbottom)
}

/// Pack VC8000D JPEG `SWREG7` (`sw_jpeg_filbottom_e[26]`, progressive `ah/al/ss/se`).
pub const fn pack_jpeg_swreg7(
    filbottom_e: bool,
    ah: u8,
    al: u8,
    ss: u8,
    se: u8,
) -> Result<u32, ProtoError> {
    if ah > 0xF || al > 0xF {
        return Err(ProtoError::OutOfRange);
    }
    Ok(if filbottom_e { 1 << 26 } else { 0 }
        | ((ah as u32) << 20)
        | ((al as u32) << 16)
        | ((ss as u32) << 8)
        | (se as u32))
}

/// Pack VC8000D JPEG DRI restart interval into `SWREG8[15:0]` (Tier C `0x0fc`).
#[must_use]
pub const fn pack_jpeg_swreg8_dri(restart_interval: u16) -> u32 {
    restart_interval as u32
}

/// Pack VC8000D JPEG `SWREG12[31]` (`sw_sync_marker_e`, 1 when DRI restart interval > 0).
#[must_use]
pub const fn pack_jpeg_swreg12_sync(sync_marker_e: bool) -> u32 {
    if sync_marker_e { 1 << 31 } else { 0 }
}

/// Pack VC8000D JPEG `SWREG15[7:0]` (`sw_jpeg_slice_h`).
#[must_use]
pub const fn pack_jpeg_swreg15_slice(slice_h: u8) -> u32 {
    slice_h as u32
}

/// Pack the hardware VC8000D `qtable_base` (`SWREG174/175`) binary DMA blob
/// (Tier C `libhvldec.so` `FUN_00199070`).
///
/// Layout (big-endian 32-bit words stored in little-endian host memory):
/// - `num_qtables` (`1` or `3`) x 64-byte quantization tables, each reordered from
///   ITU-T T.81 zigzag scan order into 8x8 natural raster order via
///   [`JPEG_ZIGZAG_TO_NATURAL`]. Every quantization entry must be in `1..=255`.
/// - `162` bytes of AC1 symbols (zero-padded to 162 bytes)
/// - `162` bytes of AC2 symbols (zero-padded to 162 bytes)
/// - `12` bytes of DC1 symbols (zero-padded to 12 bytes)
/// - `12` bytes of DC2 symbols (zero-padded to 12 bytes)
///
/// Returns exact byte count written (`412` for 1-component, `540` for 3-component).
#[allow(clippy::too_many_arguments)]
pub fn pack_vc8000d_jpeg_qtable_blob(
    num_qtables: u32,
    q0_zigzag: &[u8; 64],
    q1_zigzag: Option<&[u8; 64]>,
    q2_zigzag: Option<&[u8; 64]>,
    ac1_vals: &[u8],
    ac2_vals: &[u8],
    dc1_vals: &[u8],
    dc2_vals: &[u8],
    out: &mut [u8],
) -> Result<usize, ProtoError> {
    let total = match num_qtables {
        1 => JPEG_QTABLE_1COMP_BYTES,
        3 => JPEG_QTABLE_3COMP_BYTES,
        _ => return Err(ProtoError::OutOfRange),
    };
    if out.len() < total
        || ac1_vals.len() > JPEG_AC_SYM_SLOTS
        || ac2_vals.len() > JPEG_AC_SYM_SLOTS
        || dc1_vals.len() > JPEG_DC_SYM_SLOTS
        || dc2_vals.len() > JPEG_DC_SYM_SLOTS
    {
        return Err(ProtoError::OutOfRange);
    }

    let mut raw = [0u8; JPEG_QTABLE_3COMP_BYTES];
    let mut pos = 0usize;

    write_qtable_raster(q0_zigzag, &mut raw[pos..pos + 64])?;
    pos += 64;
    if num_qtables == 3 {
        let q1 = q1_zigzag.ok_or(ProtoError::OutOfRange)?;
        let q2 = q2_zigzag.ok_or(ProtoError::OutOfRange)?;
        write_qtable_raster(q1, &mut raw[pos..pos + 64])?;
        pos += 64;
        write_qtable_raster(q2, &mut raw[pos..pos + 64])?;
        pos += 64;
    }

    raw[pos..pos + ac1_vals.len()].copy_from_slice(ac1_vals);
    pos += JPEG_AC_SYM_SLOTS;
    raw[pos..pos + ac2_vals.len()].copy_from_slice(ac2_vals);
    pos += JPEG_AC_SYM_SLOTS;
    raw[pos..pos + dc1_vals.len()].copy_from_slice(dc1_vals);
    pos += JPEG_DC_SYM_SLOTS;
    raw[pos..pos + dc2_vals.len()].copy_from_slice(dc2_vals);
    pos += JPEG_DC_SYM_SLOTS;
    debug_assert_eq!(pos, total);

    // Pack every 4 consecutive bytes big-endian into a u32, written LE to DMA memory
    // (matches Tier C FUN_00199070: uVar4 = b0<<24 | b1<<16 | b2<<8 | b3; *puVar11 = uVar4).
    let mut w = 0usize;
    while w < total {
        let word = u32::from_be_bytes([raw[w], raw[w + 1], raw[w + 2], raw[w + 3]]);
        out[w..w + 4].copy_from_slice(&word.to_le_bytes());
        w += 4;
    }
    Ok(total)
}

/// Unpack a VC8000D `qtable_base` blob back into linear byte stream order
/// (inverse of the big-endian-in-LE-word packing in [`pack_vc8000d_jpeg_qtable_blob`]).
pub fn unpack_vc8000d_jpeg_qtable_words(blob: &[u8], out: &mut [u8]) -> Result<usize, ProtoError> {
    if blob.is_empty() || !blob.len().is_multiple_of(4) || out.len() < blob.len() {
        return Err(ProtoError::OutOfRange);
    }
    let mut w = 0usize;
    while w < blob.len() {
        let word = u32::from_le_bytes([blob[w], blob[w + 1], blob[w + 2], blob[w + 3]]);
        out[w..w + 4].copy_from_slice(&word.to_be_bytes());
        w += 4;
    }
    Ok(blob.len())
}

fn write_qtable_raster(zigzag: &[u8; 64], dst: &mut [u8]) -> Result<(), ProtoError> {
    let mut i = 0usize;
    while i < 64 {
        let q = zigzag[i];
        if q == 0 {
            return Err(ProtoError::OutOfRange);
        }
        dst[usize::from(JPEG_ZIGZAG_TO_NATURAL[i])] = q;
        i += 1;
    }
    Ok(())
}

/// Cross-wire VC8000D JPEG register set (`struct g2cf_dec_jpeg_hw_regs`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JpegHwRegs {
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
}

/// Cross-wire VC8000D H.264 High10P (`DEC_MODE_H264_H10P = 15`) register set
/// (`struct g2cf_dec_h264_hw_regs`, Tier B `vsi_dec_regs.h` + Tier C `H264RunAsic`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct H264HwRegs {
    pub swreg2_dev_cfg: u32,
    pub swreg3_dec_ctrl0: u32,
    pub swreg4_pic_params: u32,
    pub swreg5_strm_ctrl: u32,
    pub swreg6_stream_len: u32,
    pub swreg7_ctrl4: u32,
    pub swreg8_ctrl5: u32,
    pub swreg9_ctrl6: u32,
    pub swreg13_qp: u32,
    pub swreg38_ref_lterm: u32,
    pub swreg39_ref_valid: u32,
    pub swreg314_out_stride: u32,
}

/// Validated H.264 picture/SPS/PPS parameters for VC8000D register packing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct H264PicParams {
    pub width_px: u32,
    pub height_px: u32,
    pub stream_len: u32,
    pub strm_start_bit: u8,
    pub bit_depth_luma: u8,
    pub bit_depth_chroma: u8,
    pub monochrome: bool,
    pub mbaff: bool,
    pub write_mvs: bool,
    pub cabac: bool,
    pub direct_8x8_inference: bool,
    pub transform_8x8_mode: bool,
    pub constrained_intra_pred: bool,
    pub deblocking_filter_ctrl: bool,
    pub scaling_matrix_present: bool,
    pub weighted_pred: bool,
    pub weighted_bipred_idc: u8,
    pub idr_pic: bool,
    pub frame_num: u16,
    pub frame_num_len: u8,
    pub pps_id: u8,
    pub ref_idx0_active: u8,
    pub ref_idx1_active: u8,
    pub pic_init_qp: u8,
    pub chroma_qp_index_offset: i8,
    pub second_chroma_qp_index_offset: i8,
    pub refer_lterm_mask: u32,
    pub refer_valid_mask: u32,
    pub y_stride: u32,
    pub c_stride: u32,
}

impl H264PicParams {
    /// Pack Tier B `vsi_dec_regs.h` + Tier C `H264RunAsic` registers.
    pub fn pack_regs(&self) -> Result<H264HwRegs, ProtoError> {
        if self.strm_start_bit > 0x7F
            || self.stream_len == 0
            || self.bit_depth_luma < 8
            || self.bit_depth_luma > 10
            || self.bit_depth_chroma < 8
            || self.bit_depth_chroma > 10
            || self.weighted_bipred_idc > 2
            || self.frame_num_len < 4
            || self.frame_num_len > 16
            || self.ref_idx0_active > 31
            || self.ref_idx1_active > 31
            || self.pic_init_qp > 63
            || self.chroma_qp_index_offset < -12
            || self.chroma_qp_index_offset > 12
            || self.second_chroma_qp_index_offset < -12
            || self.second_chroma_qp_index_offset > 12
        {
            return Err(ProtoError::OutOfRange);
        }
        // Align to 16-pixel macroblock grid for SWREG4 (in 8-pixel CBs).
        let mb_w_px = self
            .width_px
            .div_ceil(16)
            .checked_mul(16)
            .ok_or(ProtoError::OutOfRange)?;
        let mb_h_px = self
            .height_px
            .div_ceil(16)
            .checked_mul(16)
            .ok_or(ProtoError::OutOfRange)?;
        let swreg2 = pack_swreg2_dev_cfg(0, 0, 0, 0, true, false)?;
        let swreg3 = pack_swreg3(DecMode::H264H10p, false, false, false, true)
            | if self.write_mvs { 1 << 12 } else { 0 }
            | if self.mbaff { 1 << 10 } else { 0 };
        let swreg4 = pack_swreg4(mb_w_px, mb_h_px)?;
        let ch_qp1 = (self.chroma_qp_index_offset as i32 & 0x1F) as u32;
        let ch_qp2 = (self.second_chroma_qp_index_offset as i32 & 0x1F) as u32;
        let swreg5 = (u32::from(self.strm_start_bit) << 25)
            | if self.scaling_matrix_present {
                1 << 24
            } else {
                0
            }
            | (ch_qp1 << 19)
            | (ch_qp2 << 14);
        let swreg7 = if self.cabac { 1 << 31 } else { 0 }
            | if self.monochrome { 1 << 30 } else { 0 }
            | if self.direct_8x8_inference {
                1 << 29
            } else {
                0
            }
            | if self.weighted_pred { 1 << 28 } else { 0 }
            | (u32::from(self.weighted_bipred_idc) << 26)
            | (u32::from(self.frame_num_len) << 16)
            | u32::from(self.frame_num);
        let swreg8 = if self.constrained_intra_pred {
            1 << 31
        } else {
            0
        } | if self.deblocking_filter_ctrl {
            1 << 30
        } else {
            0
        } | if self.transform_8x8_mode { 1 << 28 } else { 0 }
            | if self.idr_pic { 1 << 16 } else { 0 }
            | (u32::from(self.bit_depth_luma - 8) << 6)
            | (u32::from(self.bit_depth_chroma - 8) << 4);
        let swreg9 = (u32::from(self.pps_id) << 24)
            | (u32::from(self.ref_idx1_active) << 19)
            | (u32::from(self.ref_idx0_active) << 14);
        let swreg13 = (1u32 << 31) | (u32::from(self.pic_init_qp) << 24);
        let swreg314 = pack_stride_reg(self.y_stride, self.c_stride)?;

        Ok(H264HwRegs {
            swreg2_dev_cfg: swreg2,
            swreg3_dec_ctrl0: swreg3,
            swreg4_pic_params: swreg4,
            swreg5_strm_ctrl: swreg5,
            swreg6_stream_len: self.stream_len,
            swreg7_ctrl4: swreg7,
            swreg8_ctrl5: swreg8,
            swreg9_ctrl6: swreg9,
            swreg13_qp: swreg13,
            swreg38_ref_lterm: self.refer_lterm_mask,
            swreg39_ref_valid: self.refer_valid_mask,
            swreg314_out_stride: swreg314,
        })
    }
}

/// Cross-wire VC8000D HEVC (`DEC_MODE_HEVC = 12`) register set
/// (`struct g2cf_dec_hevc_hw_regs`, Tier B `vsi_dec_regs.h` + Tier C `HevcSetRegs`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HevcHwRegs {
    pub swreg2_dev_cfg: u32,
    pub swreg3_dec_ctrl0: u32,
    pub swreg4_pic_params: u32,
    pub swreg5_strm_ctrl: u32,
    pub swreg6_stream_len: u32,
    pub swreg7_ctrl4: u32,
    pub swreg8_ctrl5: u32,
    pub swreg9_ctrl6: u32,
    pub swreg12_cb_cfg: u32,
    pub swreg13_trb_qp: u32,
    pub swreg314_out_stride: u32,
    pub reserved: u32,
}

/// Validated HEVC SPS/PPS parameters for VC8000D register packing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HevcPicParams {
    pub width_px: u32,
    pub height_px: u32,
    pub stream_len: u32,
    pub bit_depth_luma: u8,
    pub bit_depth_chroma: u8,
    pub monochrome: bool,
    pub min_cb_log2: u8,
    pub max_cb_log2: u8,
    pub min_trb_log2: u8,
    pub max_trb_log2: u8,
    pub max_intra_hierdepth: u8,
    pub max_inter_hierdepth: u8,
    pub amp_enabled: bool,
    pub sao_enabled: bool,
    pub pcm_enabled: bool,
    pub pcm_loop_filter_disabled: bool,
    pub pcm_bit_depth_luma: u8,
    pub pcm_bit_depth_chroma: u8,
    pub scaling_list_enabled: bool,
    pub temporal_mvp_enabled: bool,
    pub sign_data_hiding: bool,
    pub cu_qp_delta_enabled: bool,
    pub diff_cu_qp_delta_depth: u8,
    pub transquant_bypass_enabled: bool,
    pub constrained_intra_pred: bool,
    pub deblocking_filter_ctrl: bool,
    pub weighted_pred: bool,
    pub weighted_bipred: bool,
    pub parallel_merge_level: u8,
    pub init_qp: u8,
    pub cb_qp_offset: i8,
    pub cr_qp_offset: i8,
    pub num_ref_idx_l0_active: u8,
    pub num_ref_idx_l1_active: u8,
    pub y_stride: u32,
    pub c_stride: u32,
}

impl HevcPicParams {
    /// Pack Tier B `vsi_dec_regs.h` + Tier C `HevcSetRegs` registers.
    /// Per Tier C `SetCommonConfigRegs`, `sw_dec_tab_swap` is forced to `0` for HEVC.
    pub fn pack_regs(&self) -> Result<HevcHwRegs, ProtoError> {
        if self.stream_len == 0
            || self.bit_depth_luma < 8
            || self.bit_depth_luma > 10
            || self.bit_depth_chroma < 8
            || self.bit_depth_chroma > 10
            || self.min_cb_log2 < 3
            || self.min_cb_log2 > 6
            || self.max_cb_log2 < self.min_cb_log2
            || self.max_cb_log2 > 6
            || self.min_trb_log2 < 2
            || self.min_trb_log2 > 5
            || self.max_trb_log2 < self.min_trb_log2
            || self.max_trb_log2 > 5
            || self.max_intra_hierdepth > 4
            || self.max_inter_hierdepth > 4
            || self.diff_cu_qp_delta_depth > 3
            || self.parallel_merge_level > 6
            || self.init_qp > 63
            || self.cb_qp_offset < -12
            || self.cb_qp_offset > 12
            || self.cr_qp_offset < -12
            || self.cr_qp_offset > 12
            || self.num_ref_idx_l0_active > 15
            || self.num_ref_idx_l1_active > 15
        {
            return Err(ProtoError::OutOfRange);
        }
        let swreg2 = pack_swreg2_dev_cfg(0, 0, 0, 0, true, false)?;
        let swreg3 = pack_swreg3(DecMode::Hevc, false, false, false, true) | (1 << 12);
        let swreg4 = pack_swreg4(self.width_px, self.height_px)?;
        let cb_off = (self.cb_qp_offset as i32 & 0x1F) as u32;
        let cr_off = (self.cr_qp_offset as i32 & 0x1F) as u32;
        let swreg5 = if self.scaling_list_enabled {
            1 << 24
        } else {
            0
        } | (cb_off << 19)
            | (cr_off << 14)
            | if self.sign_data_hiding { 1 << 12 } else { 0 }
            | if self.temporal_mvp_enabled {
                1 << 11
            } else {
                0
            }
            | (u32::from(self.diff_cu_qp_delta_depth) << 5)
            | if self.cu_qp_delta_enabled { 1 << 4 } else { 0 };
        let swreg7 = if self.monochrome { 1 << 30 } else { 0 }
            | if self.weighted_pred { 1 << 28 } else { 0 }
            | if self.weighted_bipred { 1 << 26 } else { 0 }
            | if self.amp_enabled { 1 << 23 } else { 0 }
            | if self.sao_enabled { 1 << 22 } else { 0 }
            | if self.pcm_loop_filter_disabled {
                1 << 21
            } else {
                0
            };
        let pcm_y = if self.pcm_enabled {
            u32::from(self.pcm_bit_depth_luma & 0xF)
        } else {
            0
        };
        let pcm_c = if self.pcm_enabled {
            u32::from(self.pcm_bit_depth_chroma & 0xF)
        } else {
            0
        };
        let swreg8 = if self.constrained_intra_pred {
            1 << 31
        } else {
            0
        } | if self.deblocking_filter_ctrl {
            1 << 30
        } else {
            0
        } | (pcm_y << 12)
            | (pcm_c << 8)
            | (u32::from(self.bit_depth_luma - 8) << 6)
            | (u32::from(self.bit_depth_chroma - 8) << 4);
        let swreg9 = (u32::from(self.num_ref_idx_l1_active) << 19)
            | (u32::from(self.num_ref_idx_l0_active) << 14);
        let swreg12 = (u32::from(self.min_cb_log2) << 13)
            | (u32::from(self.max_cb_log2) << 10)
            | if self.transquant_bypass_enabled {
                1 << 1
            } else {
                0
            };
        let swreg13 = (1u32 << 31)
            | (u32::from(self.init_qp) << 24)
            | (u32::from(self.min_trb_log2) << 13)
            | (u32::from(self.max_trb_log2) << 10)
            | (u32::from(self.max_intra_hierdepth) << 7)
            | (u32::from(self.max_inter_hierdepth) << 4)
            | u32::from(self.parallel_merge_level);
        let swreg314 = pack_stride_reg(self.y_stride, self.c_stride)?;

        Ok(HevcHwRegs {
            swreg2_dev_cfg: swreg2,
            swreg3_dec_ctrl0: swreg3,
            swreg4_pic_params: swreg4,
            swreg5_strm_ctrl: swreg5,
            swreg6_stream_len: self.stream_len,
            swreg7_ctrl4: swreg7,
            swreg8_ctrl5: swreg8,
            swreg9_ctrl6: swreg9,
            swreg12_cb_cfg: swreg12,
            swreg13_trb_qp: swreg13,
            swreg314_out_stride: swreg314,
            reserved: 0,
        })
    }
}

/// Cross-wire VC8000D VP9 (`DEC_MODE_VP9 = 13`) register set
/// (`struct g2cf_dec_vp9_hw_regs`, Tier B `vsi_dec_regs.h` + Tier C `Vp9AsicInitPicture`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Vp9HwRegs {
    pub swreg2_dev_cfg: u32,
    pub swreg3_dec_ctrl0: u32,
    pub swreg4_pic_params: u32,
    pub swreg6_stream_len: u32,
    pub swreg8_bitdepth: u32,
    pub swreg11_tile_lf: u32,
    pub swreg13_quant: u32,
    pub swreg14_lf: u32,
    pub swreg20_pic_wh: u32,
    pub swreg30_color_ref: u32,
    pub swreg314_out_stride: u32,
    pub reserved: u32,
}

/// Validated VP9 uncompressed frame parameters for VC8000D register packing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Vp9PicParams {
    pub width_px: u32,
    pub height_px: u32,
    pub stream_len: u32,
    pub bit_depth: u8,
    pub keyframe_or_intra_only: bool,
    pub loop_filter_level: u8,
    pub loop_filter_sharpness: u8,
    pub base_q_idx: u8,
    pub tile_cols_log2: u8,
    pub tile_rows_log2: u8,
    pub interp_filter: u8,
    pub tx_mode: u8,
    pub ref_mode: u8,
    pub allow_high_precision_mv: bool,
    pub use_prev_frame_mvs: bool,
    pub y_stride: u32,
    pub c_stride: u32,
}

impl Vp9PicParams {
    /// Pack Tier B `vsi_dec_regs.h` + Tier C `Vp9AsicInitPicture` registers.
    /// Per Tier C `SetCommonConfigRegs`, `sw_dec_tab_swap` is forced to `0` for VP9.
    pub fn pack_regs(&self) -> Result<Vp9HwRegs, ProtoError> {
        if self.stream_len == 0
            || self.width_px == 0
            || self.height_px == 0
            || (self.bit_depth != 8 && self.bit_depth != 10)
            || self.loop_filter_level > 63
            || self.loop_filter_sharpness > 7
            || self.tile_cols_log2 > 6
            || self.tile_rows_log2 > 2
            || self.interp_filter > 4
            || self.tx_mode > 4
            || self.ref_mode > 2
        {
            return Err(ProtoError::OutOfRange);
        }
        // Tier C Vp9AsicInitPicture: 0x206/0x207 = ((dim + 7) >> 2) & ~1, fits in 12 bits.
        let vp9_w = (self.width_px.checked_add(7).ok_or(ProtoError::OutOfRange)? >> 2) & !1u32;
        let vp9_h = (self
            .height_px
            .checked_add(7)
            .ok_or(ProtoError::OutOfRange)?
            >> 2)
            & !1u32;
        if vp9_w > 0xFFF || vp9_h > 0xFFF {
            return Err(ProtoError::OutOfRange);
        }
        let swreg2 = pack_swreg2_dev_cfg(0, 0, 0, 0, true, false)?;
        let swreg3 = pack_swreg3(DecMode::Vp9, false, false, false, true)
            | if self.loop_filter_level == 0 {
                1 << 14
            } else {
                0
            }
            | if !self.keyframe_or_intra_only {
                1 << 12
            } else {
                0
            };
        let swreg4 = pack_swreg4(self.width_px, self.height_px)?;
        let bd = u32::from(self.bit_depth - 8);
        let swreg8 = if self.keyframe_or_intra_only {
            1 << 16
        } else {
            0
        } | (bd << 6)
            | (bd << 4);
        // Tier C Vp9AsicInitPicture: 0x13b -> SWREG11[29:27], 0x148 -> [10:8], 0x149 -> [7], 0x14a -> [5:4].
        let swreg11 = (u32::from(self.interp_filter) << 27)
            | (u32::from(self.tx_mode) << 8)
            | if self.allow_high_precision_mv {
                1 << 7
            } else {
                0
            }
            | (u32::from(self.ref_mode) << 4);
        // Tier C Vp9AsicInitPicture: 0x166..0x172 in SWREG13.
        let swreg13 = (u32::from(self.tile_cols_log2) << 23)
            | (u32::from(self.tile_rows_log2) << 17)
            | if self.use_prev_frame_mvs { 1 << 9 } else { 0 };
        // Tier C Vp9AsicInitPicture: 0x182 -> SWREG14[13:8] (lf_level), 0x183 -> SWREG14[7:0] (base_q_idx).
        let swreg14 = (u32::from(self.loop_filter_level) << 8) | u32::from(self.base_q_idx);
        let swreg20 = (vp9_w << 16) | vp9_h;
        // Tier C Vp9AsicInitPicture: 0x2b4 -> SWREG30[30:28] (lf_sharpness).
        let swreg30 = u32::from(self.loop_filter_sharpness) << 28;
        let swreg314 = pack_stride_reg(self.y_stride, self.c_stride)?;

        Ok(Vp9HwRegs {
            swreg2_dev_cfg: swreg2,
            swreg3_dec_ctrl0: swreg3,
            swreg4_pic_params: swreg4,
            swreg6_stream_len: self.stream_len,
            swreg8_bitdepth: swreg8,
            swreg11_tile_lf: swreg11,
            swreg13_quant: swreg13,
            swreg14_lf: swreg14,
            swreg20_pic_wh: swreg20,
            swreg30_color_ref: swreg30,
            swreg314_out_stride: swreg314,
            reserved: 0,
        })
    }
}
