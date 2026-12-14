// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bounded, fail-closed video bitstream parsers, DPB/auxiliary buffer planners,
//! and VC8000D register-map generators for evidenced Gaudi 2 hardware modes
//! (`H.264 High10P`, `HEVC`, `VP9`).
//!
//! All results use [`CapabilityLevel::MetadataAndRegisterMapOnly`].
//! They preview header fields and estimate storage for the first picture.
//! H.264 leaves reference masks empty. HEVC stops before the SPS reference
//! picture sets, leaving temporal MVP disabled. VP9 omits the compressed
//! header and uses default transform and interpolation settings. No plan
//! authorizes a DMA allocation or a frame submission. Slices, reference
//! lifetimes, probability tables and pixel reconstruction are outside scope.

use crate::dec::{Error, Result};
use g2cf_proto::dec::CapabilityLevel;
use g2cf_proto::dec::codec::{
    H264HwRegs, H264PicParams, HevcHwRegs, HevcPicParams, Vp9HwRegs, Vp9PicParams,
};
use g2cf_proto::dec::vsi::DecMode;

/// Hard cap on RBSP bytes copied from a single SPS/PPS NAL unit to bound host memory.
const MAX_PARAM_SET_BYTES: usize = 64 * 1024;
/// Hard cap on Annex-B NAL units scanned in one inspection call.
const MAX_ANNEXB_NALS_SCANNED: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoHeaderPlan {
    pub mode: DecMode,
    pub capability: CapabilityLevel,
    /// Visible picture after the conformance crop. Buffer sizes and
    /// SWREG4 must still cover the entire coded picture below.
    pub width: u32,
    pub height: u32,
    pub coded_width: u32,
    pub coded_height: u32,
    pub bit_depth: u8,
    pub profile_idc: u8,
    pub aligned_y_stride: u32,
    pub aligned_c_stride: u32,
    pub min_frame_bytes: u64,
}

impl VideoHeaderPlan {
    /// Video frame execution is explicitly blocked until live silicon qualification.
    pub fn ensure_executable(&self) -> Result<()> {
        Err(Error::UnsupportedCodec)
    }
}

/// Estimated storage for the Tier B `SWREG64..183` addresses. Sizes
/// are unqualified model assumptions. The DPB total excludes auxiliary
/// tables and includes the current output and per-slot motion vectors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoDpbPlan {
    pub dpb_slots: u32,
    pub frame_y_bytes: u64,
    pub frame_c_bytes: u64,
    pub dir_mv_bytes: u64,
    pub tile_table_bytes: u64,
    pub scale_list_bytes: u64,
    pub prob_table_bytes: u64,
    pub i4x4_or_dc_bytes: u64,
    pub vert_filt_bytes: u64,
    pub vert_sao_bytes: u64,
    pub bsd_ctrl_bytes: u64,
    pub total_dpb_bytes: u64,
}

/// H.264 Annex-B register preview and DPB estimate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct H264RegisterPlan {
    pub header: VideoHeaderPlan,
    pub dpb: VideoDpbPlan,
    pub regs: H264HwRegs,
    pub has_pps: bool,
    pub has_idr_slice: bool,
    pub max_num_ref_frames: u32,
    pub chroma_format_idc: u8,
    pub cabac: bool,
}

/// HEVC Annex-B register preview and DPB estimate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HevcRegisterPlan {
    pub header: VideoHeaderPlan,
    pub dpb: VideoDpbPlan,
    pub regs: HevcHwRegs,
    pub has_pps: bool,
    pub max_dec_pic_buffering: u32,
    pub chroma_format_idc: u8,
    pub ctb_size: u32,
}

/// VP9 IVF keyframe register preview and DPB estimate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Vp9RegisterPlan {
    pub header: VideoHeaderPlan,
    pub dpb: VideoDpbPlan,
    pub regs: Vp9HwRegs,
    pub is_keyframe: bool,
    pub color_space: u8,
    pub full_range: bool,
    pub tile_cols_log2: u8,
    pub tile_rows_log2: u8,
    pub base_q_idx: u8,
    pub loop_filter_level: u8,
}

fn align_up(v: u32, align: u32) -> Result<u32> {
    v.checked_add(align - 1)
        .map(|x| x & !(align - 1))
        .ok_or(Error::Surface)
}

fn align_up_u64(v: u64, align: u64) -> Result<u64> {
    v.checked_add(align - 1)
        .map(|x| x & !(align - 1))
        .ok_or(Error::Surface)
}

fn build_plan(
    mode: DecMode,
    (width, height): (u32, u32),
    (coded_width, coded_height): (u32, u32),
    bit_depth: u8,
    profile_idc: u8,
    monochrome: bool,
) -> Result<VideoHeaderPlan> {
    if width == 0
        || height == 0
        || width > coded_width
        || height > coded_height
        || coded_width > 8192
        || coded_height > 8192
        || (bit_depth != 8 && bit_depth != 10)
    {
        return Err(Error::Bitstream);
    }
    let bytes_per_sample = if bit_depth == 10 { 2u32 } else { 1u32 };
    let row_bytes = coded_width
        .checked_mul(bytes_per_sample)
        .ok_or(Error::Surface)?;
    let y_stride = align_up(row_bytes, 64)?;
    let c_stride = if monochrome { 0 } else { y_stride };
    let h_aligned = align_up(coded_height, 16)?;
    let y_bytes = u64::from(y_stride)
        .checked_mul(u64::from(h_aligned))
        .ok_or(Error::Surface)?;
    let c_bytes = u64::from(c_stride)
        .checked_mul(u64::from(h_aligned / 2))
        .ok_or(Error::Surface)?;
    let min_frame_bytes = y_bytes.checked_add(c_bytes).ok_or(Error::Surface)?;
    Ok(VideoHeaderPlan {
        mode,
        capability: CapabilityLevel::MetadataAndRegisterMapOnly,
        width,
        height,
        coded_width,
        coded_height,
        bit_depth,
        profile_idc,
        aligned_y_stride: y_stride,
        aligned_c_stride: c_stride,
        min_frame_bytes,
    })
}

/// Remove Annex-B emulation prevention bytes (`00 00 03` -> `00 00`), bounded.
fn strip_epb(nal: &[u8]) -> Result<Vec<u8>> {
    if nal.len() > MAX_PARAM_SET_BYTES {
        return Err(Error::Bitstream);
    }
    let mut out = Vec::with_capacity(nal.len());
    let mut zeros = 0usize;
    for (i, &b) in nal.iter().enumerate() {
        if zeros >= 2 && b == 0x03 {
            if !matches!(nal.get(i + 1), Some(0..=3)) {
                return Err(Error::Bitstream);
            }
            zeros = 0;
            continue;
        }
        out.push(b);
        if b == 0 {
            zeros += 1;
        } else {
            zeros = 0;
        }
    }
    Ok(out)
}

/// Zero-allocation streaming Annex-B start-code scanner.
/// Visits each NAL payload slice `(payload)` in order up to `MAX_ANNEXB_NALS_SCANNED`.
fn find_next_start_code(data: &[u8], from: usize) -> Option<(usize, usize)> {
    let mut i = from;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 {
            if data[i + 2] == 1 {
                return Some((i, i + 3));
            }
            if i + 4 <= data.len() && data[i + 2] == 0 && data[i + 3] == 1 {
                return Some((i, i + 4));
            }
        }
        i += 1;
    }
    None
}

/// Locate the first Annex-B NAL unit matching `pred(first_header_byte)` without
/// allocating an offset vector (bounded against start-code flooding DoS).
fn find_annexb_nal(data: &[u8], pred: impl Fn(u8) -> bool) -> Option<&[u8]> {
    let mut cur = find_next_start_code(data, 0)?;
    let mut scanned = 0usize;
    loop {
        scanned += 1;
        if scanned > MAX_ANNEXB_NALS_SCANNED {
            return None;
        }
        let payload_start = cur.1;
        let next = find_next_start_code(data, payload_start);
        let payload_end = match next {
            Some((next_sc, _)) => next_sc,
            None => data.len(),
        };
        if payload_start < payload_end && pred(data[payload_start]) {
            return Some(&data[payload_start..payload_end]);
        }
        cur = next?;
    }
}

struct RbspReader<'a> {
    buf: &'a [u8],
    bit_pos: usize,
    bit_len: usize,
}

impl<'a> RbspReader<'a> {
    fn new(buf: &'a [u8]) -> Result<Self> {
        let bit_len = buf.len().checked_mul(8).ok_or(Error::Bitstream)?;
        Ok(Self {
            buf,
            bit_pos: 0,
            bit_len,
        })
    }

    fn read_bits(&mut self, n: usize) -> Result<u32> {
        if n > 32 {
            return Err(Error::Bitstream);
        }
        let end = self.bit_pos.checked_add(n).ok_or(Error::Bitstream)?;
        if end > self.bit_len {
            return Err(Error::Bitstream);
        }
        let mut v = 0u32;
        for _ in 0..n {
            let byte = self.buf[self.bit_pos / 8];
            let bit = (byte >> (7 - (self.bit_pos % 8))) & 1;
            v = (v << 1) | u32::from(bit);
            self.bit_pos += 1;
        }
        Ok(v)
    }

    fn tail_has_one(&self) -> bool {
        (self.bit_pos..self.bit_len).any(|bit| self.buf[bit / 8] & (0x80 >> (bit % 8)) != 0)
    }

    fn more_rbsp_data(&self) -> bool {
        self.bit_pos < self.bit_len
            && ((self.buf[self.bit_pos / 8] & (0x80 >> (self.bit_pos % 8))) == 0
                || ((self.bit_pos + 1)..self.bit_len)
                    .any(|bit| self.buf[bit / 8] & (0x80 >> (bit % 8)) != 0))
    }

    fn read_ue(&mut self) -> Result<u32> {
        let mut zeros = 0usize;
        while self.read_bits(1)? == 0 {
            zeros += 1;
            if zeros > 31 {
                return Err(Error::Bitstream);
            }
        }
        if zeros == 0 {
            return Ok(0);
        }
        let rem = u64::from(self.read_bits(zeros)?);
        let val = ((1u64 << zeros) - 1) + rem;
        u32::try_from(val).map_err(|_| Error::Bitstream)
    }

    fn read_se(&mut self) -> Result<i32> {
        let ue = self.read_ue()?;
        let mag = (u64::from(ue) + 1) >> 1;
        if (ue & 1) == 1 {
            i32::try_from(mag).map_err(|_| Error::Bitstream)
        } else {
            let neg = -(mag as i64);
            i32::try_from(neg).map_err(|_| Error::Bitstream)
        }
    }
}

/// Skip one ITU-T H.264 7.3.2.1.1.1 scaling list (`size` = 16 or 64).
fn skip_h264_scaling_list(r: &mut RbspReader<'_>, size: usize) -> Result<()> {
    let mut last_scale = 8i32;
    let mut next_scale = 8i32;
    for _ in 0..size {
        if next_scale != 0 {
            let delta = r.read_se()?;
            if !(-128..=127).contains(&delta) {
                return Err(Error::Bitstream);
            }
            next_scale = (last_scale.wrapping_add(delta).wrapping_add(256)) & 0xFF;
        }
        if next_scale != 0 {
            last_scale = next_scale;
        }
    }
    Ok(())
}

/// Inspect a bounded H.264 Annex-B SPS NAL unit (NAL type 7) and compute
/// aligned NV12/P010 surface bounds.
pub fn inspect_h264_annexb(data: &[u8]) -> Result<VideoHeaderPlan> {
    Ok(plan_h264_annexb(data)?.header)
}

/// Parse H.264 Annex-B SPS (NAL 7), optional PPS (NAL 8), and an optional IDR prefix
/// for the VC8000D `DEC_MODE_H264_H10P (15)` preview.
pub fn plan_h264_annexb(data: &[u8]) -> Result<H264RegisterPlan> {
    let sps_nal = find_annexb_nal(data, |hdr| hdr & 0x1F == 7).ok_or(Error::Bitstream)?;
    if sps_nal.len() < 5 || sps_nal[0] & 0x80 != 0 || sps_nal[0] & 0x60 == 0 {
        return Err(Error::Bitstream);
    }
    let rbsp = strip_epb(&sps_nal[1..])?;
    let mut r = RbspReader::new(&rbsp)?;
    let profile_idc = r.read_bits(8)? as u8;
    if !matches!(
        profile_idc,
        66 | 77 | 88 | 100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135
    ) {
        return Err(Error::UnsupportedCodec);
    }
    if r.read_bits(8)? & 3 != 0 {
        return Err(Error::Bitstream);
    }
    let _level_idc = r.read_bits(8)?;
    let sps_id = r.read_ue()?;
    if sps_id > 31 {
        return Err(Error::Bitstream);
    }

    let mut chroma_format_idc = 1u32;
    let mut separate_colour_plane = 0u32;
    let mut bit_depth_luma = 8u8;
    let mut bit_depth_chroma = 8u8;
    let mut scaling_matrix_present = false;

    if matches!(
        profile_idc,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135
    ) {
        chroma_format_idc = r.read_ue()?;
        if chroma_format_idc > 3 {
            return Err(Error::Bitstream);
        }
        if chroma_format_idc == 3 {
            separate_colour_plane = r.read_bits(1)?;
        }
        let bd_luma = r.read_ue()?;
        let bd_chroma = r.read_ue()?;
        if bd_luma > 2 || bd_chroma > 2 {
            return Err(Error::UnsupportedCodec);
        }
        bit_depth_luma = (8 + bd_luma) as u8;
        bit_depth_chroma = (8 + bd_chroma) as u8;
        let _qpprime_y_zero = r.read_bits(1)?;
        let seq_scaling_matrix_present = r.read_bits(1)?;
        if seq_scaling_matrix_present != 0 {
            scaling_matrix_present = true;
            let list_count = if chroma_format_idc != 3 { 8 } else { 12 };
            for i in 0..list_count {
                if r.read_bits(1)? != 0 {
                    skip_h264_scaling_list(&mut r, if i < 6 { 16 } else { 64 })?;
                }
            }
        }
    }

    let log2_max_frame_num_minus4 = r.read_ue()?;
    if log2_max_frame_num_minus4 > 12 {
        return Err(Error::Bitstream);
    }
    let poc_type = r.read_ue()?;
    match poc_type {
        0 => {
            let log2_max_poc_lsb_minus4 = r.read_ue()?;
            if log2_max_poc_lsb_minus4 > 12 {
                return Err(Error::Bitstream);
            }
        }
        1 => {
            let _ = r.read_bits(1)?;
            let _ = r.read_se()?;
            let _ = r.read_se()?;
            let n = r.read_ue()?;
            if n > 255 {
                return Err(Error::Bitstream);
            }
            for _ in 0..n {
                let _ = r.read_se()?;
            }
        }
        2 => {}
        _ => return Err(Error::Bitstream),
    }
    let max_num_ref_frames = r.read_ue()?;
    if max_num_ref_frames > 16 {
        return Err(Error::Bitstream);
    }
    let _gaps = r.read_bits(1)?;
    let pic_width_in_mbs_minus1 = r.read_ue()?;
    let pic_height_in_map_units_minus1 = r.read_ue()?;
    let frame_mbs_only = r.read_bits(1)?;
    let mbaff = if frame_mbs_only == 0 {
        r.read_bits(1)? != 0
    } else {
        false
    };
    let direct_8x8_inference = r.read_bits(1)? != 0;
    let frame_cropping = r.read_bits(1)?;
    let (crop_l, crop_r, crop_t, crop_b) = if frame_cropping != 0 {
        (r.read_ue()?, r.read_ue()?, r.read_ue()?, r.read_ue()?)
    } else {
        (0, 0, 0, 0)
    };

    let raw_w = pic_width_in_mbs_minus1
        .checked_add(1)
        .and_then(|v| v.checked_mul(16))
        .ok_or(Error::Bitstream)?;
    let raw_h = pic_height_in_map_units_minus1
        .checked_add(1)
        .and_then(|v| v.checked_mul(16))
        .and_then(|v| v.checked_mul(2 - frame_mbs_only))
        .ok_or(Error::Bitstream)?;

    // ITU-T H.264 Table 6-1 CropUnitX / CropUnitY.
    let (crop_unit_x, crop_unit_y) = if chroma_format_idc == 0 || separate_colour_plane != 0 {
        (1u32, 2 - frame_mbs_only)
    } else {
        let sub_w = if chroma_format_idc == 3 { 1u32 } else { 2u32 };
        let sub_h = if chroma_format_idc == 1 { 2u32 } else { 1u32 };
        (sub_w, sub_h * (2 - frame_mbs_only))
    };

    let sub_w = crop_l
        .checked_add(crop_r)
        .and_then(|v| v.checked_mul(crop_unit_x))
        .ok_or(Error::Bitstream)?;
    let sub_h = crop_t
        .checked_add(crop_b)
        .and_then(|v| v.checked_mul(crop_unit_y))
        .ok_or(Error::Bitstream)?;
    let width = raw_w.checked_sub(sub_w).ok_or(Error::Bitstream)?;
    let height = raw_h.checked_sub(sub_h).ok_or(Error::Bitstream)?;
    // This planner models monochrome and 4:2:0 only. Treating 4:2:2
    // or 4:4:4 as NV12 would understate the chroma allocation.
    if chroma_format_idc > 1 || bit_depth_luma != bit_depth_chroma {
        return Err(Error::UnsupportedCodec);
    }
    let header = build_plan(
        DecMode::H264H10p,
        (width, height),
        (raw_w, raw_h),
        bit_depth_luma,
        profile_idc,
        chroma_format_idc == 0,
    )?;

    // Parse optional PPS (NAL type 8) if present in the same Annex-B stream.
    let mut has_pps = false;
    let mut pps_id = 0u8;
    let mut cabac = false;
    let mut ref_idx0_active = 0u8;
    let mut ref_idx1_active = 0u8;
    let mut weighted_pred = false;
    let mut weighted_bipred_idc = 0u8;
    let mut pic_init_qp = 26u8;
    let mut chroma_qp_offset = 0i8;
    let mut second_chroma_qp_offset = 0i8;
    let mut deblocking_filter_ctrl = false;
    let mut constrained_intra_pred = false;
    let mut transform_8x8_mode = false;

    if let Some(pps_nal) = find_annexb_nal(data, |hdr| hdr & 0x1F == 8) {
        if pps_nal.len() < 2 || pps_nal[0] & 0x80 != 0 || pps_nal[0] & 0x60 == 0 {
            return Err(Error::Bitstream);
        }
        let pps_rbsp = strip_epb(&pps_nal[1..])?;
        let mut pr = RbspReader::new(&pps_rbsp)?;
        let pid = pr.read_ue()?;
        let p_sps_id = pr.read_ue()?;
        if pid > 255 || p_sps_id != sps_id {
            return Err(Error::Bitstream);
        }
        pps_id = pid as u8;
        cabac = pr.read_bits(1)? != 0;
        let _bottom_field_poc = pr.read_bits(1)?;
        let num_slice_groups_minus1 = pr.read_ue()?;
        if num_slice_groups_minus1 != 0 {
            return Err(Error::UnsupportedCodec);
        }
        let l0 = pr.read_ue()?;
        let l1 = pr.read_ue()?;
        if l0 > 31 || l1 > 31 {
            return Err(Error::Bitstream);
        }
        ref_idx0_active = l0 as u8;
        ref_idx1_active = l1 as u8;
        weighted_pred = pr.read_bits(1)? != 0;
        weighted_bipred_idc = pr.read_bits(2)? as u8;
        if weighted_bipred_idc > 2 {
            return Err(Error::Bitstream);
        }
        let qp_minus26 = pr.read_se()?;
        let qp = 26i32.checked_add(qp_minus26).ok_or(Error::Bitstream)?;
        if !(0..=63).contains(&qp) {
            return Err(Error::Bitstream);
        }
        pic_init_qp = qp as u8;
        let _pic_init_qs_minus26 = pr.read_se()?;
        let cqp = pr.read_se()?;
        if !(-12..=12).contains(&cqp) {
            return Err(Error::Bitstream);
        }
        chroma_qp_offset = cqp as i8;
        second_chroma_qp_offset = chroma_qp_offset;
        deblocking_filter_ctrl = pr.read_bits(1)? != 0;
        constrained_intra_pred = pr.read_bits(1)? != 0;
        let _redundant_pic_cnt = pr.read_bits(1)?;
        // more_rbsp_data(): a trailing stop bit and alignment
        // zeros are not an optional high-profile PPS extension.
        if pr.more_rbsp_data() {
            transform_8x8_mode = pr.read_bits(1)? != 0;
            if pr.read_bits(1)? != 0 {
                scaling_matrix_present = true;
                let count = if transform_8x8_mode { 8 } else { 6 };
                for i in 0..count {
                    if pr.read_bits(1)? != 0 {
                        skip_h264_scaling_list(&mut pr, if i < 6 { 16 } else { 64 })?;
                    }
                }
            }
            let offset = pr.read_se()?;
            if !(-12..=12).contains(&offset) {
                return Err(Error::Bitstream);
            }
            second_chroma_qp_offset = offset as i8;
        }
        if pr.read_bits(1)? != 1 || pr.tail_has_one() {
            return Err(Error::Bitstream);
        }
        has_pps = true;
    }

    let idr = find_annexb_nal(data, |hdr| hdr & 0x1F == 5);
    if let Some(nal) = idr {
        if !has_pps || nal.len() < 2 || nal[0] & 0x80 != 0 || nal[0] & 0x60 == 0 {
            return Err(Error::Bitstream);
        }
        // Validate the IDR prefix through frame_num. Even a full-width
        // Exp-Golomb value has at most 63 bits here. Avoid allocating or
        // de-escaping a potentially multi-megabyte slice body.
        let mut end = nal.len().min(65);
        if end < nal.len() && nal[1..end].ends_with(&[0, 0, 3]) {
            end += 1;
        }
        let prefix = strip_epb(&nal[1..end])?;
        let mut slice = RbspReader::new(&prefix)?;
        if slice.read_ue()? >= (raw_w / 16) * (raw_h / 16)
            || !matches!(slice.read_ue()?, 2 | 4 | 7 | 9)
            || slice.read_ue()? != u32::from(pps_id)
            || slice.read_bits((log2_max_frame_num_minus4 + 4) as usize)? != 0
        {
            return Err(Error::Bitstream);
        }
    }
    let has_idr_slice = idr.is_some();

    let mb_w = u64::from(header.coded_width.div_ceil(16));
    let mb_h = u64::from(header.coded_height.div_ceil(16));
    let dpb_slots = max_num_ref_frames.max(1) + 1;
    let frame_y_bytes =
        u64::from(header.aligned_y_stride) * u64::from(align_up(header.coded_height, 16)?);
    let frame_c_bytes =
        u64::from(header.aligned_c_stride) * u64::from(align_up(header.coded_height, 16)? / 2);
    // Dir-MV buffer: 64 bytes per 16x16 macroblock (VC8000D H.264 motion vector storage).
    let dir_mv_bytes = align_up_u64(mb_w * mb_h * 64, 64)?;
    let per_slot = align_up_u64(frame_y_bytes + frame_c_bytes + dir_mv_bytes, 4096)?;
    let dpb = VideoDpbPlan {
        dpb_slots,
        frame_y_bytes,
        frame_c_bytes,
        dir_mv_bytes,
        tile_table_bytes: 0,
        scale_list_bytes: if scaling_matrix_present { 1024 } else { 0 },
        prob_table_bytes: 0,
        i4x4_or_dc_bytes: align_up_u64(mb_w * 64, 64)?,
        vert_filt_bytes: align_up_u64(mb_w * 256, 64)?,
        vert_sao_bytes: 0,
        bsd_ctrl_bytes: align_up_u64(mb_w * 64, 64)?,
        total_dpb_bytes: per_slot
            .checked_mul(u64::from(dpb_slots))
            .ok_or(Error::Surface)?,
    };

    let stream_len = u32::try_from(data.len()).map_err(|_| Error::Bitstream)?;
    let regs = H264PicParams {
        width_px: header.coded_width,
        height_px: header.coded_height,
        stream_len,
        strm_start_bit: 0,
        bit_depth_luma,
        bit_depth_chroma,
        monochrome: chroma_format_idc == 0,
        mbaff,
        write_mvs: true,
        cabac,
        direct_8x8_inference,
        transform_8x8_mode,
        constrained_intra_pred,
        deblocking_filter_ctrl,
        scaling_matrix_present,
        weighted_pred,
        weighted_bipred_idc,
        idr_pic: has_idr_slice,
        frame_num: 0,
        frame_num_len: (log2_max_frame_num_minus4 + 4) as u8,
        pps_id,
        ref_idx0_active,
        ref_idx1_active,
        pic_init_qp,
        chroma_qp_index_offset: chroma_qp_offset,
        second_chroma_qp_index_offset: second_chroma_qp_offset,
        refer_lterm_mask: 0,
        refer_valid_mask: 0,
        y_stride: header.aligned_y_stride,
        c_stride: header.aligned_c_stride,
    }
    .pack_regs()
    .map_err(|_| Error::Bitstream)?;

    Ok(H264RegisterPlan {
        header,
        dpb,
        regs,
        has_pps,
        has_idr_slice,
        max_num_ref_frames,
        chroma_format_idc: chroma_format_idc as u8,
        cabac,
    })
}

/// Inspect a bounded HEVC Annex-B SPS NAL unit (NAL type 33, Main / Main10).
pub fn inspect_hevc_annexb(data: &[u8]) -> Result<VideoHeaderPlan> {
    Ok(plan_hevc_annexb(data)?.header)
}

/// Parse HEVC Annex-B SPS (NAL 33) and optional PPS (NAL 34) for the
/// VC8000D `DEC_MODE_HEVC (12)` preview.
pub fn plan_hevc_annexb(data: &[u8]) -> Result<HevcRegisterPlan> {
    let sps_nal = find_annexb_nal(data, |hdr| ((hdr >> 1) & 0x3F) == 33).ok_or(Error::Bitstream)?;
    if sps_nal.len() < 16 || sps_nal[0] & 0x81 != 0 || sps_nal[1] != 1 {
        return Err(Error::Bitstream);
    }
    let rbsp = strip_epb(&sps_nal[2..])?;
    let mut r = RbspReader::new(&rbsp)?;
    let _vps_id = r.read_bits(4)?;
    let max_sub_layers_minus1 = r.read_bits(3)?;
    if max_sub_layers_minus1 > 6 {
        return Err(Error::Bitstream);
    }
    if r.read_bits(1)? == 0 && max_sub_layers_minus1 == 0 {
        return Err(Error::Bitstream);
    }

    // ITU-T H.265 7.3.3 profile_tier_level(1, max_sub_layers_minus1).
    let _profile_space = r.read_bits(2)?;
    let _tier_flag = r.read_bits(1)?;
    let profile_idc = r.read_bits(5)? as u8;
    let _compat = r.read_bits(32)?;
    let _constraint_hi = r.read_bits(24)?;
    let _constraint_lo = r.read_bits(24)?;
    let _level_idc = r.read_bits(8)?;
    let mut sub_prof = [false; 7];
    let mut sub_lvl = [false; 7];
    for i in 0..(max_sub_layers_minus1 as usize) {
        sub_prof[i] = r.read_bits(1)? != 0;
        sub_lvl[i] = r.read_bits(1)? != 0;
    }
    if max_sub_layers_minus1 > 0 {
        for _ in (max_sub_layers_minus1 as usize)..8 {
            if r.read_bits(2)? != 0 {
                return Err(Error::Bitstream);
            }
        }
    }
    for i in 0..(max_sub_layers_minus1 as usize) {
        if sub_prof[i] {
            let _ = r.read_bits(32)?;
            let _ = r.read_bits(32)?;
            let _ = r.read_bits(24)?;
        }
        if sub_lvl[i] {
            let _ = r.read_bits(8)?;
        }
    }

    let sps_id = r.read_ue()?;
    if sps_id > 15 {
        return Err(Error::Bitstream);
    }
    let chroma_format_idc = r.read_ue()?;
    if chroma_format_idc > 3 {
        return Err(Error::Bitstream);
    }
    let mut separate_colour_plane = 0u32;
    if chroma_format_idc == 3 {
        separate_colour_plane = r.read_bits(1)?;
    }
    let raw_w = r.read_ue()?;
    let raw_h = r.read_ue()?;
    let conf_win = r.read_bits(1)?;
    let (wl, wr, wt, wb) = if conf_win != 0 {
        (r.read_ue()?, r.read_ue()?, r.read_ue()?, r.read_ue()?)
    } else {
        (0, 0, 0, 0)
    };
    let bd_luma = r.read_ue()?;
    let bd_chroma = r.read_ue()?;
    if bd_luma > 2 || bd_chroma > 2 {
        return Err(Error::UnsupportedCodec);
    }

    // ITU-T H.265 Table 6-1 SubWidthC / SubHeightC.
    let (sub_w_c, sub_h_c) =
        if separate_colour_plane != 0 || chroma_format_idc == 0 || chroma_format_idc == 3 {
            (1u32, 1u32)
        } else if chroma_format_idc == 1 {
            (2u32, 2u32)
        } else {
            (2u32, 1u32) // 4:2:2
        };
    let width = raw_w
        .checked_sub(
            wl.checked_add(wr)
                .and_then(|v| v.checked_mul(sub_w_c))
                .ok_or(Error::Bitstream)?,
        )
        .ok_or(Error::Bitstream)?;
    let height = raw_h
        .checked_sub(
            wt.checked_add(wb)
                .and_then(|v| v.checked_mul(sub_h_c))
                .ok_or(Error::Bitstream)?,
        )
        .ok_or(Error::Bitstream)?;

    let bit_depth_luma = (8 + bd_luma) as u8;
    let bit_depth_chroma = (8 + bd_chroma) as u8;
    // This planner models monochrome and 4:2:0 only. Treating 4:2:2
    // or 4:4:4 as NV12 would understate the chroma allocation.
    if chroma_format_idc > 1 || bit_depth_luma != bit_depth_chroma {
        return Err(Error::UnsupportedCodec);
    }
    let header = build_plan(
        DecMode::Hevc,
        (width, height),
        (raw_w, raw_h),
        bit_depth_luma,
        profile_idc,
        chroma_format_idc == 0,
    )?;

    // The following SPS fields determine the geometry and auxiliary
    // storage. Never replace a missing or malformed field with a default.
    if r.read_ue()? > 12 {
        return Err(Error::Bitstream);
    }
    let sub_layer_ordering = r.read_bits(1)? != 0;
    let start = if sub_layer_ordering {
        0
    } else {
        max_sub_layers_minus1
    };
    let mut max_dec_pic_buffering = 0;
    for _ in start..=max_sub_layers_minus1 {
        let dpb_m1 = r.read_ue()?;
        let reorder = r.read_ue()?;
        let _latency_increase_plus1 = r.read_ue()?;
        if dpb_m1 > 15 || reorder > dpb_m1 || dpb_m1 + 1 < max_dec_pic_buffering {
            return Err(Error::Bitstream);
        }
        max_dec_pic_buffering = dpb_m1 + 1;
    }
    let min_cb_m3 = r.read_ue()?;
    let diff_cb = r.read_ue()?;
    let min_tb_m2 = r.read_ue()?;
    let diff_tb = r.read_ue()?;
    let hi_inter = r.read_ue()?;
    let hi_intra = r.read_ue()?;
    if min_cb_m3 > 3
        || diff_cb > 3 - min_cb_m3
        || min_tb_m2 > 3
        || diff_tb > 3 - min_tb_m2
        || hi_inter > 4
        || hi_intra > 4
    {
        return Err(Error::Bitstream);
    }
    let min_cb_log2 = (min_cb_m3 + 3) as u8;
    let max_cb_log2 = (min_cb_m3 + diff_cb + 3) as u8;
    let min_trb_log2 = (min_tb_m2 + 2) as u8;
    let max_trb_log2 = (min_tb_m2 + diff_tb + 2) as u8;
    if max_cb_log2 < 4 || min_trb_log2 >= min_cb_log2 || max_trb_log2 > max_cb_log2 {
        return Err(Error::Bitstream);
    }
    let max_inter_hierdepth = hi_inter as u8;
    let max_intra_hierdepth = hi_intra as u8;
    let scaling_list_enabled = r.read_bits(1)? != 0;
    if scaling_list_enabled && r.read_bits(1)? != 0 {
        // No custom scaling-list parser. Do not misread its bytes as
        // filter flags or silently advertise an undersized scratch plan.
        return Err(Error::UnsupportedCodec);
    }
    let amp_enabled = r.read_bits(1)? != 0;
    let sao_enabled = r.read_bits(1)? != 0;
    let pcm_enabled = r.read_bits(1)? != 0;
    let (pcm_bit_depth_luma, pcm_bit_depth_chroma, pcm_loop_filter_disabled) = if pcm_enabled {
        let y = r.read_bits(4)? as u8 + 1;
        let c = r.read_bits(4)? as u8 + 1;
        let min_pcm_minus3 = r.read_ue()?;
        let diff_pcm = r.read_ue()?;
        if y > bit_depth_luma
            || c > bit_depth_chroma
            || min_pcm_minus3 > 2
            || diff_pcm > 2 - min_pcm_minus3
        {
            return Err(Error::Bitstream);
        }
        (y, c, r.read_bits(1)? != 0)
    } else {
        (0, 0, false)
    };
    // The register preview stops here, before reference picture sets.
    let temporal_mvp_enabled = false;

    let ctb_size = 1u32 << max_cb_log2;
    let ctb_w = header.coded_width.div_ceil(ctb_size);
    let ctb_h = header.coded_height.div_ceil(ctb_size);

    // Parse optional PPS (NAL type 34).
    let mut has_pps = false;
    let mut sign_data_hiding = false;
    let mut cu_qp_delta_enabled = false;
    let mut diff_cu_qp_delta_depth = 0u8;
    let mut init_qp = 26u8;
    let mut cb_qp_offset = 0i8;
    let mut cr_qp_offset = 0i8;
    let mut weighted_pred = false;
    let mut weighted_bipred = false;
    let mut transquant_bypass_enabled = false;
    let mut tiles_enabled = false;
    let mut constrained_intra_pred = false;
    let mut deblocking_filter_ctrl = false;
    let mut parallel_merge_level = 0u8;
    let mut num_ref_l0 = 0u8;
    let mut num_ref_l1 = 0u8;

    if let Some(pps_nal) = find_annexb_nal(data, |hdr| ((hdr >> 1) & 0x3F) == 34) {
        if pps_nal.len() < 4 || pps_nal[0] & 0x81 != 0 || pps_nal[1] != 1 {
            return Err(Error::Bitstream);
        }
        let pps_rbsp = strip_epb(&pps_nal[2..])?;
        let mut pr = RbspReader::new(&pps_rbsp)?;
        let pid = pr.read_ue()?;
        let psps = pr.read_ue()?;
        if pid > 63 || psps != sps_id {
            return Err(Error::Bitstream);
        }
        let _dep_slice = pr.read_bits(1)?;
        let _out_flag_present = pr.read_bits(1)?;
        let _num_extra_slice_hdr_bits = pr.read_bits(3)?;
        sign_data_hiding = pr.read_bits(1)? != 0;
        let _cabac_init_present = pr.read_bits(1)?;
        let l0 = pr.read_ue()?;
        let l1 = pr.read_ue()?;
        if l0 > 14 || l1 > 14 {
            return Err(Error::Bitstream);
        }
        num_ref_l0 = (l0 + 1) as u8;
        num_ref_l1 = (l1 + 1) as u8;
        let qp_m26 = pr.read_se()?;
        let qp = 26i32.checked_add(qp_m26).ok_or(Error::Bitstream)?;
        if !(0..=63).contains(&qp) {
            return Err(Error::Bitstream);
        }
        init_qp = qp as u8;
        constrained_intra_pred = pr.read_bits(1)? != 0;
        let _transform_skip = pr.read_bits(1)?;
        cu_qp_delta_enabled = pr.read_bits(1)? != 0;
        if cu_qp_delta_enabled {
            let d = pr.read_ue()?;
            if d > diff_cb {
                return Err(Error::Bitstream);
            }
            diff_cu_qp_delta_depth = d as u8;
        }
        let cb = pr.read_se()?;
        let cr = pr.read_se()?;
        if !(-12..=12).contains(&cb) || !(-12..=12).contains(&cr) {
            return Err(Error::Bitstream);
        }
        cb_qp_offset = cb as i8;
        cr_qp_offset = cr as i8;
        let _slice_chroma_qp_offsets = pr.read_bits(1)?;
        weighted_pred = pr.read_bits(1)? != 0;
        weighted_bipred = pr.read_bits(1)? != 0;
        transquant_bypass_enabled = pr.read_bits(1)? != 0;
        tiles_enabled = pr.read_bits(1)? != 0;
        let _entropy_sync = pr.read_bits(1)?;
        if tiles_enabled {
            let cols_minus1 = pr.read_ue()?;
            let rows_minus1 = pr.read_ue()?;
            if cols_minus1 >= ctb_w || rows_minus1 >= ctb_h || cols_minus1 == 0 && rows_minus1 == 0
            {
                return Err(Error::Bitstream);
            }
            if pr.read_bits(1)? == 0 {
                // All explicit tiles must leave space for a final tile.
                for (count, mut remaining) in [(cols_minus1, ctb_w), (rows_minus1, ctb_h)] {
                    for _ in 0..count {
                        let size_minus1 = pr.read_ue()?;
                        if size_minus1 >= remaining - 1 {
                            return Err(Error::Bitstream);
                        }
                        remaining -= size_minus1 + 1;
                    }
                }
            }
            let _loop_filter_across_tiles = pr.read_bits(1)?;
        }
        let _loop_filter_across_slices = pr.read_bits(1)?;
        deblocking_filter_ctrl = pr.read_bits(1)? != 0;
        if deblocking_filter_ctrl {
            let _deblocking_override = pr.read_bits(1)?;
            if pr.read_bits(1)? == 0
                && (!(-6..=6).contains(&pr.read_se()?) || !(-6..=6).contains(&pr.read_se()?))
            {
                return Err(Error::Bitstream);
            }
        }
        if pr.read_bits(1)? != 0 {
            // Custom PPS scaling lists are outside this preview.
            return Err(Error::UnsupportedCodec);
        }
        let _lists_modification_present = pr.read_bits(1)?;
        let merge_minus2 = pr.read_ue()?;
        if merge_minus2 > u32::from(max_cb_log2 - 2) {
            return Err(Error::Bitstream);
        }
        parallel_merge_level = merge_minus2 as u8;
        let _slice_segment_header_extension_present = pr.read_bits(1)?;
        if pr.read_bits(1)? != 0 {
            return Err(Error::UnsupportedCodec);
        }
        if pr.read_bits(1)? != 1 || pr.tail_has_one() {
            return Err(Error::Bitstream);
        }
        has_pps = true;
    }

    let ctb_w = u64::from(ctb_w);
    let ctb_h = u64::from(ctb_h);
    let dpb_slots = max_dec_pic_buffering.max(1) + 1;
    let frame_y_bytes =
        u64::from(header.aligned_y_stride) * u64::from(align_up(header.coded_height, 16)?);
    let frame_c_bytes =
        u64::from(header.aligned_c_stride) * u64::from(align_up(header.coded_height, 16)? / 2);
    let dir_mv_bytes = align_up_u64(ctb_w * ctb_h * 256, 64)?;
    let per_slot = align_up_u64(frame_y_bytes + frame_c_bytes + dir_mv_bytes, 4096)?;
    let dpb = VideoDpbPlan {
        dpb_slots,
        frame_y_bytes,
        frame_c_bytes,
        dir_mv_bytes,
        tile_table_bytes: if tiles_enabled { 4096 } else { 0 },
        scale_list_bytes: if scaling_list_enabled { 4096 } else { 0 },
        prob_table_bytes: 0,
        i4x4_or_dc_bytes: 0,
        vert_filt_bytes: align_up_u64(ctb_w * 512, 64)?,
        vert_sao_bytes: if sao_enabled {
            align_up_u64(ctb_w * 512, 64)?
        } else {
            0
        },
        bsd_ctrl_bytes: align_up_u64(ctb_w * 64, 64)?,
        total_dpb_bytes: per_slot
            .checked_mul(u64::from(dpb_slots))
            .ok_or(Error::Surface)?,
    };

    let stream_len = u32::try_from(data.len()).map_err(|_| Error::Bitstream)?;
    let regs = HevcPicParams {
        width_px: header.coded_width,
        height_px: header.coded_height,
        stream_len,
        bit_depth_luma,
        bit_depth_chroma,
        monochrome: chroma_format_idc == 0,
        min_cb_log2,
        max_cb_log2,
        min_trb_log2,
        max_trb_log2,
        max_intra_hierdepth,
        max_inter_hierdepth,
        amp_enabled,
        sao_enabled,
        pcm_enabled,
        pcm_loop_filter_disabled,
        pcm_bit_depth_luma,
        pcm_bit_depth_chroma,
        scaling_list_enabled,
        temporal_mvp_enabled,
        sign_data_hiding,
        cu_qp_delta_enabled,
        diff_cu_qp_delta_depth,
        transquant_bypass_enabled,
        constrained_intra_pred,
        deblocking_filter_ctrl,
        weighted_pred,
        weighted_bipred,
        parallel_merge_level,
        init_qp,
        cb_qp_offset,
        cr_qp_offset,
        num_ref_idx_l0_active: num_ref_l0,
        num_ref_idx_l1_active: num_ref_l1,
        y_stride: header.aligned_y_stride,
        c_stride: header.aligned_c_stride,
    }
    .pack_regs()
    .map_err(|_| Error::Bitstream)?;

    Ok(HevcRegisterPlan {
        header,
        dpb,
        regs,
        has_pps,
        max_dec_pic_buffering,
        chroma_format_idc: chroma_format_idc as u8,
        ctb_size,
    })
}

/// Inspect a bounded VP9 IVF container (`DKIF` + `VP90`).
/// If frame payload follows the 32-byte IVF header, also validates the VP9
/// uncompressed frame header (marker `0b10`, profile, bit depth, sync code,
/// and cross-checks frame dimensions against the IVF header).
pub fn inspect_vp9_ivf(data: &[u8]) -> Result<VideoHeaderPlan> {
    if data.len() < 32 || &data[0..4] != b"DKIF" || &data[8..12] != b"VP90" {
        return Err(Error::Bitstream);
    }
    let version = u16::from_le_bytes([data[4], data[5]]);
    let hdr_len = u16::from_le_bytes([data[6], data[7]]);
    if version != 0 || hdr_len < 32 || usize::from(hdr_len) > data.len() {
        return Err(Error::Bitstream);
    }
    let ivf_w = u32::from(u16::from_le_bytes([data[12], data[13]]));
    let ivf_h = u32::from(u16::from_le_bytes([data[14], data[15]]));
    let hdr_end = usize::from(hdr_len);
    if data.len() == hdr_end {
        // Header-only 32-byte IVF probe (legacy compatibility).
        return build_plan(DecMode::Vp9, (ivf_w, ivf_h), (ivf_w, ivf_h), 8, 0, false);
    }
    Ok(plan_vp9_ivf(data)?.header)
}

/// Parse a VP9 IVF container + first VP9 uncompressed frame header (VP9 Bitstream
/// Spec Section 6.2) for the VC8000D `DEC_MODE_VP9 (13)` preview.
pub fn plan_vp9_ivf(data: &[u8]) -> Result<Vp9RegisterPlan> {
    if data.len() < 32 + 12 || &data[0..4] != b"DKIF" || &data[8..12] != b"VP90" {
        return Err(Error::Bitstream);
    }
    let version = u16::from_le_bytes([data[4], data[5]]);
    let hdr_len = usize::from(u16::from_le_bytes([data[6], data[7]]));
    if version != 0 || hdr_len < 32 || hdr_len + 12 > data.len() {
        return Err(Error::Bitstream);
    }
    let ivf_w = u32::from(u16::from_le_bytes([data[12], data[13]]));
    let ivf_h = u32::from(u16::from_le_bytes([data[14], data[15]]));
    let frame_size = u32::from_le_bytes([
        data[hdr_len],
        data[hdr_len + 1],
        data[hdr_len + 2],
        data[hdr_len + 3],
    ]) as usize;
    let frame_off = hdr_len + 12;
    if frame_size == 0
        || frame_off
            .checked_add(frame_size)
            .is_none_or(|e| e > data.len())
    {
        return Err(Error::Bitstream);
    }
    let frame = &data[frame_off..frame_off + frame_size];
    let mut r = RbspReader::new(frame)?;

    let frame_marker = r.read_bits(2)?;
    if frame_marker != 0b10 {
        return Err(Error::Bitstream);
    }
    let profile_low = r.read_bits(1)?;
    let profile_high = r.read_bits(1)?;
    let profile = ((profile_high << 1) | profile_low) as u8;
    if profile == 3 {
        let reserved_zero = r.read_bits(1)?;
        if reserved_zero != 0 {
            return Err(Error::Bitstream);
        }
    }
    // Profiles 1 and 3 can use 4:2:2 / 4:4:4, outside our DPB model.
    if profile == 1 || profile == 3 {
        return Err(Error::UnsupportedCodec);
    }
    let show_existing_frame = r.read_bits(1)? != 0;
    if show_existing_frame {
        return Err(Error::Bitstream);
    }
    let frame_type = r.read_bits(1)?; // 0 = KEY_FRAME, 1 = NON_KEY_FRAME
    let _show_frame = r.read_bits(1)?;
    let error_resilient_mode = r.read_bits(1)?;
    let is_keyframe = frame_type == 0;
    if !is_keyframe {
        // First frame in IVF must be a keyframe to establish geometry/color config.
        return Err(Error::Bitstream);
    }

    // Keyframe sync code: 0x49, 0x83, 0x42.
    if r.read_bits(8)? != 0x49 || r.read_bits(8)? != 0x83 || r.read_bits(8)? != 0x42 {
        return Err(Error::Bitstream);
    }

    // color_config()
    let bit_depth = if profile >= 2 {
        let ten_or_twelve = r.read_bits(1)?;
        if ten_or_twelve != 0 {
            return Err(Error::UnsupportedCodec); // 12-bit unsupported on VC8000D 10-bit HW
        }
        10u8
    } else {
        8u8
    };
    let color_space = r.read_bits(3)? as u8;
    if color_space == 7 {
        return Err(Error::Bitstream);
    }
    let full_range = r.read_bits(1)? != 0;

    // frame_size()
    let width = r.read_bits(16)? + 1;
    let height = r.read_bits(16)? + 1;
    if width != ivf_w || height != ivf_h {
        return Err(Error::Bitstream);
    }
    // render_size()
    if r.read_bits(1)? != 0 {
        let _render_w = r.read_bits(16)?;
        let _render_h = r.read_bits(16)?;
    }

    // VP9 uncompressed_header() section 6.2.1. These bits also occur in
    // keyframes. The two context flags are absent in resilient mode.
    if error_resilient_mode == 0 {
        let _refresh_frame_context = r.read_bits(1)?;
        let _frame_parallel_decoding_mode = r.read_bits(1)?;
    }
    let _frame_context_idx = r.read_bits(2)?;

    // loop_filter_params()
    let loop_filter_level = r.read_bits(6)? as u8;
    let loop_filter_sharpness = r.read_bits(3)? as u8;
    let lf_delta_enabled = r.read_bits(1)? != 0;
    if lf_delta_enabled {
        let lf_delta_update = r.read_bits(1)? != 0;
        if lf_delta_update {
            for _ in 0..4 {
                if r.read_bits(1)? != 0 {
                    let _ = r.read_bits(7)?;
                }
            }
            for _ in 0..2 {
                if r.read_bits(1)? != 0 {
                    let _ = r.read_bits(7)?;
                }
            }
        }
    }

    // quantization_params()
    let base_q_idx = r.read_bits(8)? as u8;
    for _ in 0..3 {
        if r.read_bits(1)? != 0 {
            let _ = r.read_bits(5)?;
        }
    }

    // segmentation_params()
    let seg_enabled = r.read_bits(1)? != 0;
    if seg_enabled {
        let update_map = r.read_bits(1)? != 0;
        if update_map {
            for _ in 0..7 {
                if r.read_bits(1)? != 0 {
                    let _ = r.read_bits(8)?;
                }
            }
            let temporal_update = r.read_bits(1)? != 0;
            if temporal_update {
                for _ in 0..3 {
                    if r.read_bits(1)? != 0 {
                        let _ = r.read_bits(8)?;
                    }
                }
            }
        }
        let update_data = r.read_bits(1)? != 0;
        if update_data {
            let _abs_or_delta = r.read_bits(1)?;
            const FEAT_BITS: [(usize, bool); 4] = [(8, true), (6, true), (2, false), (0, false)];
            for _ in 0..8 {
                for &(bits, signed) in &FEAT_BITS {
                    if r.read_bits(1)? != 0 {
                        if bits > 0 {
                            let _ = r.read_bits(bits)?;
                        }
                        if signed {
                            let _ = r.read_bits(1)?;
                        }
                    }
                }
            }
        }
    }

    // tile_info() (VP9 spec 6.2.15)
    let sb64_cols = width.div_ceil(64);
    let mut min_log2_tile_cols = 0u8;
    while (64u32 << min_log2_tile_cols) < sb64_cols && min_log2_tile_cols < 6 {
        min_log2_tile_cols += 1;
    }
    let mut max_log2_tile_cols = 0u8;
    while (sb64_cols >> (max_log2_tile_cols + 1)) >= 4 && max_log2_tile_cols < 6 {
        max_log2_tile_cols += 1;
    }
    let mut tile_cols_log2 = min_log2_tile_cols;
    while tile_cols_log2 < max_log2_tile_cols {
        if r.read_bits(1)? != 0 {
            tile_cols_log2 += 1;
        } else {
            break;
        }
    }
    let mut tile_rows_log2 = r.read_bits(1)? as u8;
    if tile_rows_log2 != 0 {
        tile_rows_log2 += r.read_bits(1)? as u8;
    }
    // Verify that the compressed header fits and a tile payload remains.
    let header_bytes = r.read_bits(16)? as usize;
    let payload_offset = r.bit_pos.div_ceil(8);
    if header_bytes == 0
        || payload_offset
            .checked_add(header_bytes)
            .is_none_or(|end| end >= frame_size)
    {
        return Err(Error::Bitstream);
    }
    if !r.bit_pos.is_multiple_of(8) && r.read_bits(8 - r.bit_pos % 8)? != 0 {
        return Err(Error::Bitstream);
    }

    let header = build_plan(
        DecMode::Vp9,
        (width, height),
        (width, height),
        bit_depth,
        profile,
        false,
    )?;
    let sb_w = u64::from(sb64_cols);
    let sb_h = u64::from(height.div_ceil(64));
    // VP9 uses 8 fixed reference frame buffer slots (+1 current output = 9).
    let dpb_slots = 9u32;
    let frame_y_bytes =
        u64::from(header.aligned_y_stride) * u64::from(align_up(header.coded_height, 16)?);
    let frame_c_bytes =
        u64::from(header.aligned_c_stride) * u64::from(align_up(header.coded_height, 16)? / 2);
    let dir_mv_bytes = align_up_u64(sb_w * sb_h * 256, 64)?;
    let per_slot = align_up_u64(frame_y_bytes + frame_c_bytes + dir_mv_bytes, 4096)?;
    let dpb = VideoDpbPlan {
        dpb_slots,
        frame_y_bytes,
        frame_c_bytes,
        dir_mv_bytes,
        tile_table_bytes: 2048,
        scale_list_bytes: 0,
        prob_table_bytes: 4096, // VC8000D VP9 probability table buffer (SWREG172/173)
        i4x4_or_dc_bytes: 0,
        vert_filt_bytes: align_up_u64(sb_w * 512, 64)?,
        vert_sao_bytes: 0,
        bsd_ctrl_bytes: align_up_u64(sb_w * 64, 64)?,
        total_dpb_bytes: per_slot
            .checked_mul(u64::from(dpb_slots))
            .ok_or(Error::Surface)?,
    };

    let regs = Vp9PicParams {
        width_px: width,
        height_px: height,
        stream_len: u32::try_from(frame_size).map_err(|_| Error::Bitstream)?,
        bit_depth,
        keyframe_or_intra_only: true,
        loop_filter_level,
        loop_filter_sharpness,
        base_q_idx,
        tile_cols_log2,
        tile_rows_log2,
        interp_filter: 0,
        tx_mode: 4,
        ref_mode: 0,
        allow_high_precision_mv: false,
        use_prev_frame_mvs: false,
        y_stride: header.aligned_y_stride,
        c_stride: header.aligned_c_stride,
    }
    .pack_regs()
    .map_err(|_| Error::Bitstream)?;

    Ok(Vp9RegisterPlan {
        header,
        dpb,
        regs,
        is_keyframe,
        color_space,
        full_range,
        tile_cols_log2,
        tile_rows_log2,
        base_q_idx,
        loop_filter_level,
    })
}
