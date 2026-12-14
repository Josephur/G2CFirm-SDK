// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room, zero-dependency ITU-T T.81 Baseline DCT (SOF0) JPEG parser,
//! reference decoder, surface formatter, and deterministic synthetic encoder.
//!
//! Used as an independent software oracle and to drive executable VCMD
//! simulation on concrete real Baseline JPEG bitstreams.

use crate::dec::{Error, Result};
use g2cf_proto::dec::codec::{
    JpegHwRegs, jpeg_edge_fill_flags, pack_jpeg_swreg5, pack_jpeg_swreg7, pack_jpeg_swreg8_dri,
    pack_jpeg_swreg12_sync, pack_jpeg_swreg15_slice, pack_jpeg_vlc_regs,
    pack_vc8000d_jpeg_qtable_blob, unpack_jpeg_swreg5_mode, unpack_jpeg_vlc_regs,
    unpack_vc8000d_jpeg_qtable_words,
};
use g2cf_proto::dec::vsi::{
    CropRect, DecMode, JpegSampling, PixelFormat, pack_swreg2_dev_cfg, pack_swreg3, pack_swreg4,
};
use g2cf_proto::dec::{
    JPEG_AC_SYM_SLOTS, JPEG_DC_SYM_SLOTS, JPEG_QTABLE_1COMP_BYTES, JPEG_QTABLE_3COMP_BYTES,
};
use std::sync::OnceLock;

/// Maximum decoded pixel count (4096 * 4096 = 16 MiB per plane) to bound host memory.
pub const MAX_JPEG_PIXELS: usize = 4096 * 4096;

/// Precomputed 8x8 DCT/IDCT cosine matrix (`cos((2*x + 1) * u * pi / 16)`).
fn dct_cos_table() -> &'static [[f64; 8]; 8] {
    static TBL: OnceLock<[[f64; 8]; 8]> = OnceLock::new();
    TBL.get_or_init(|| {
        let mut t = [[0.0f64; 8]; 8];
        for (u, row) in t.iter_mut().enumerate() {
            for (x, slot) in row.iter_mut().enumerate() {
                *slot = (((2 * x + 1) * u) as f64 * std::f64::consts::PI / 16.0).cos();
            }
        }
        t
    })
}

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JpegComponent {
    pub id: u8,
    pub h_samp: u8,
    pub v_samp: u8,
    pub qtable_id: u8,
    pub dc_tbl: u8,
    pub ac_tbl: u8,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HuffTable {
    pub defined: bool,
    pub bits: [u8; 16],
    pub vals: Vec<u8>,
    maxcode: [u32; 17],
    valoffset: [i32; 17],
}

impl HuffTable {
    fn validate_symbols(&self, ac: bool) -> Result<()> {
        if self.vals.is_empty()
            || self.vals.len() > if ac { 162 } else { 12 }
            || self.vals.iter().any(|&v| {
                if ac {
                    !matches!(v, 0 | 0xf0) && !(1..=10).contains(&(v & 15))
                } else {
                    v > 11
                }
            })
        {
            return Err(Error::Bitstream);
        }
        Ok(())
    }

    fn build(&mut self) -> Result<()> {
        let mut code = 0u32;
        let mut idx = 0u32;
        for len in 1..=16 {
            let cnt = u32::from(self.bits[len - 1]);
            if idx + cnt > 256 {
                return Err(Error::Bitstream);
            }
            if cnt == 0 {
                self.maxcode[len] = 0;
                self.valoffset[len] = 0;
            } else {
                self.valoffset[len] = (idx as i32) - (code as i32);
                code += cnt;
                // T.81 Annex C reserves the all-ones code for fill bits.
                if code >= (1u32 << len) {
                    return Err(Error::Bitstream);
                }
                self.maxcode[len] = code;
                idx += cnt;
            }
            code <<= 1;
        }
        if idx as usize != self.vals.len() {
            return Err(Error::Bitstream);
        }
        self.defined = true;
        Ok(())
    }
}

/// Resolved VC8000D baseline Huffman table slots and Cb/Cr selector bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JpegHuffSlotMap {
    pub ac1_idx: usize,
    pub ac2_idx: usize,
    pub dc1_idx: usize,
    pub dc2_idx: usize,
    pub cb_ac_sel: bool,
    pub cr_ac_sel: bool,
    pub cb_dc_sel: bool,
    pub cr_dc_sel: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JpegInfo {
    pub width: u32,
    pub height: u32,
    pub num_components: u8,
    pub sampling: JpegSampling,
    pub restart_interval: u16,
    pub components: Vec<JpegComponent>,
    pub qtables: [[u8; 64]; 4],
    pub qdefined: [bool; 4],
    pub dc_huff: [HuffTable; 4],
    pub ac_huff: [HuffTable; 4],
    pub scan_data_offset: usize,
}

impl JpegInfo {
    /// Pack Huffman code-length counts into Tier B `VSI_DEC` SWREG16/17/23/24
    /// (for table index `tbl_idx` = 0 or 1).
    #[must_use]
    pub fn pack_huff_count_regs(&self, tbl_idx: usize) -> (u32, u32, u32, u32) {
        let ac = &self.ac_huff[tbl_idx.min(3)].bits;
        let dc = &self.dc_huff[tbl_idx.min(3)].bits;
        let ac_1_6 = (u32::from(ac[0]) & 0x3)
            | ((u32::from(ac[1]) & 0x7) << 3)
            | ((u32::from(ac[2]) & 0xF) << 7)
            | ((u32::from(ac[3]) & 0x1F) << 11)
            | ((u32::from(ac[4]) & 0x3F) << 16)
            | ((u32::from(ac[5]) & 0x7F) << 24);
        let ac_7_10 = u32::from(ac[6])
            | (u32::from(ac[7]) << 8)
            | (u32::from(ac[8]) << 16)
            | (u32::from(ac[9]) << 24);
        let dc_1_8 = (u32::from(dc[0]) & 0x3)
            | ((u32::from(dc[1]) & 0x7) << 4)
            | ((u32::from(dc[2]) & 0xF) << 8)
            | ((u32::from(dc[3]) & 0xF) << 12)
            | ((u32::from(dc[4]) & 0xF) << 16)
            | ((u32::from(dc[5]) & 0xF) << 20)
            | ((u32::from(dc[6]) & 0xF) << 24)
            | ((u32::from(dc[7]) & 0xF) << 28);
        let dc_9_16 = (u32::from(dc[8]) & 0xF)
            | ((u32::from(dc[9]) & 0xF) << 4)
            | ((u32::from(dc[10]) & 0xF) << 8)
            | ((u32::from(dc[11]) & 0xF) << 12)
            | ((u32::from(dc[12]) & 0xF) << 16)
            | ((u32::from(dc[13]) & 0xF) << 20)
            | ((u32::from(dc[14]) & 0xF) << 24)
            | ((u32::from(dc[15]) & 0xF) << 28);
        (ac_1_6, ac_7_10, dc_1_8, dc_9_16)
    }

    /// Resolve VC8000D baseline Huffman table slots `(ac1_idx, ac2_idx, dc1_idx, dc2_idx)`
    /// and normalized component selectors `(cb_ac_sel, cr_ac_sel, cb_dc_sel, cr_dc_sel)`.
    ///
    /// Per Tier C `libhvldec.so` (`FUN_0019b6e0`, `FUN_0019cd70`, `FUN_00199070`),
    /// VC8000D baseline JPEG always decodes component 0 (Y) using hardware slot 0
    /// (`AC1`/`DC1`); if component 0 selects Huffman table ID 1, slots 0 and 1 are
    /// swapped in both `SWREG16..26` and `qtable_base` and Cb/Cr selector bits are
    /// flipped accordingly. Table IDs `>= 2` are rejected (baseline hardware has 2 slots).
    pub fn vc8000d_huff_slot_mapping(&self) -> Result<JpegHuffSlotMap> {
        if !(1..=4096).contains(&self.width)
            || !(1..=4096).contains(&self.height)
            || !matches!(self.num_components, 1 | 3)
            || self.components.len() != usize::from(self.num_components)
            || classify_sampling(&self.components)? != self.sampling
        {
            return Err(Error::Bitstream);
        }
        for c in &self.components {
            if c.qtable_id >= 4
                || !self.qdefined[usize::from(c.qtable_id)]
                || self.qtables[usize::from(c.qtable_id)].contains(&0)
            {
                return Err(Error::Bitstream);
            }
            if c.dc_tbl > 1 || c.ac_tbl > 1 {
                return Err(Error::UnsupportedCodec);
            }
            if !self.ac_huff[usize::from(c.ac_tbl)].defined
                || !self.dc_huff[usize::from(c.dc_tbl)].defined
            {
                return Err(Error::Bitstream);
            }
        }
        // Components and tables are public and may have changed since
        // parsing. Revalidate both DMA slots and the canonical code tree.
        for (ac, tables) in [(true, &self.ac_huff), (false, &self.dc_huff)] {
            for table in &tables[..2] {
                if table.defined {
                    table.validate_symbols(ac)?;
                    table.clone().build()?;
                } else if !table.vals.is_empty() || table.bits != [0; 16] {
                    return Err(Error::Bitstream);
                }
            }
        }
        let y_ac = usize::from(self.components[0].ac_tbl);
        let y_dc = usize::from(self.components[0].dc_tbl);
        let (ac1_idx, ac2_idx) = if y_ac == 0 { (0, 1) } else { (1, 0) };
        let (dc1_idx, dc2_idx) = if y_dc == 0 { (0, 1) } else { (1, 0) };
        let (cb_ac_sel, cr_ac_sel, cb_dc_sel, cr_dc_sel) = if self.components.len() == 3 {
            (
                usize::from(self.components[1].ac_tbl) != y_ac,
                usize::from(self.components[2].ac_tbl) != y_ac,
                usize::from(self.components[1].dc_tbl) != y_dc,
                usize::from(self.components[2].dc_tbl) != y_dc,
            )
        } else {
            (false, false, false, false)
        };
        Ok(JpegHuffSlotMap {
            ac1_idx,
            ac2_idx,
            dc1_idx,
            dc2_idx,
            cb_ac_sel,
            cr_ac_sel,
            cb_dc_sel,
            cr_dc_sel,
        })
    }

    /// Pack the hardware-accurate VC8000D JPEG register set (`SWREG2..8`,
    /// `SWREG12`, `SWREG15`, and all 11 `SWREG16..26` VLC count registers).
    pub fn pack_vc8000d_hw_regs(
        &self,
        stream_len: u32,
        strm_start_bit: u32,
        dec_out_dis: bool,
    ) -> Result<JpegHwRegs> {
        let slots = self.vc8000d_huff_slot_mapping()?;
        let num_qtables = if self.num_components == 1 { 1u32 } else { 3u32 };
        let (filright_e, filbottom_e) =
            jpeg_edge_fill_flags(self.width, self.height, self.sampling);
        // Tier C libhvldec.so: `pack_vc8000d_jpeg_qtable_blob` packs 4 bytes per
        // big-endian u32 word in little-endian memory, so `sw_dec_tab_swap` MUST
        // be 3 (8+16-bit = 32-bit word swap) alongside `sw_dec_clk_gate_e = 1`.
        let swreg2 = pack_swreg2_dev_cfg(0, 0, 0, 3, true, false).map_err(|_| Error::Surface)?;
        let swreg3 = pack_swreg3(
            DecMode::Jpeg,
            false,
            self.num_components > 1,
            dec_out_dis,
            true,
        );
        let swreg4 = pack_swreg4(self.width, self.height).map_err(|_| Error::Surface)?;
        let swreg5 = pack_jpeg_swreg5(
            strm_start_bit,
            num_qtables,
            self.sampling,
            filright_e,
            true,
            slots.cr_ac_sel,
            slots.cb_ac_sel,
            slots.cr_dc_sel,
            slots.cb_dc_sel,
        )
        .map_err(|_| Error::Bitstream)?;
        let swreg7 = pack_jpeg_swreg7(filbottom_e, 0, 0, 0, 63).map_err(|_| Error::Bitstream)?;
        let swreg8 = pack_jpeg_swreg8_dri(self.restart_interval);
        let swreg12 = pack_jpeg_swreg12_sync(self.restart_interval > 0);
        let swreg15 = pack_jpeg_swreg15_slice(0);
        let zero_bits = [0u8; 16];
        let ac2_bits = if self.num_components == 1 {
            &zero_bits
        } else {
            &self.ac_huff[slots.ac2_idx].bits
        };
        let dc2_bits = if self.num_components == 1 {
            &zero_bits
        } else {
            &self.dc_huff[slots.dc2_idx].bits
        };
        let vlc = pack_jpeg_vlc_regs(
            &self.ac_huff[slots.ac1_idx].bits,
            ac2_bits,
            &self.dc_huff[slots.dc1_idx].bits,
            dc2_bits,
        )
        .map_err(|_| Error::Bitstream)?;

        Ok(JpegHwRegs {
            swreg2_dev_cfg: swreg2,
            swreg3_dec_ctrl0: swreg3,
            swreg4_pic_params: swreg4,
            swreg5_strm_ctrl: swreg5,
            swreg6_stream_len: stream_len,
            swreg7_ctrl4: swreg7,
            swreg8_dri: swreg8,
            swreg12_sync: swreg12,
            swreg15_slice_h: swreg15,
            vlc,
        })
    }

    /// Pack the exact Tier C VC8000D `qtable_base` (`SWREG174/175`) DMA table blob
    /// (`412` bytes for 1-component YUV400, `540` bytes for 3-component JPEG).
    pub fn pack_vc8000d_qtable_blob(&self) -> Result<Vec<u8>> {
        let slots = self.vc8000d_huff_slot_mapping()?;
        let num_qtables = if self.num_components == 1 { 1u32 } else { 3u32 };
        let total = if num_qtables == 1 {
            JPEG_QTABLE_1COMP_BYTES
        } else {
            JPEG_QTABLE_3COMP_BYTES
        };
        let mut out = vec![0u8; total];
        let q0 = &self.qtables[usize::from(self.components[0].qtable_id)];
        let (q1, q2, ac2_vals, dc2_vals) = if num_qtables == 3 {
            (
                Some(&self.qtables[usize::from(self.components[1].qtable_id)]),
                Some(&self.qtables[usize::from(self.components[2].qtable_id)]),
                self.ac_huff[slots.ac2_idx].vals.as_slice(),
                self.dc_huff[slots.dc2_idx].vals.as_slice(),
            )
        } else {
            (None, None, &[][..], &[][..])
        };
        pack_vc8000d_jpeg_qtable_blob(
            num_qtables,
            q0,
            q1,
            q2,
            &self.ac_huff[slots.ac1_idx].vals,
            ac2_vals,
            &self.dc_huff[slots.dc1_idx].vals,
            dc2_vals,
            &mut out,
        )
        .map_err(|_| Error::Bitstream)?;
        Ok(out)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedYuv444 {
    pub width: u32,
    pub height: u32,
    pub sampling: JpegSampling,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    pub consumed_bytes: usize,
}

fn rd_be16(data: &[u8], off: usize) -> u16 {
    u16::from_be_bytes([data[off], data[off + 1]])
}

fn clamp_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// Exact BT.601 full-range JPEG YCbCr -> RGB matching `upstream sim.c`.
#[must_use]
pub fn ycbcr_to_rgb(yv: u8, cbv: u8, crv: u8) -> (u8, u8, u8) {
    let y = i32::from(yv);
    let cb = i32::from(cbv) - 128;
    let cr = i32::from(crv) - 128;
    let r = y + ((91_881 * cr + 32_768) >> 16);
    let g = y - ((22_554 * cb + 46_802 * cr + 32_768) >> 16);
    let b = y + ((116_130 * cb + 32_768) >> 16);
    (clamp_u8(r), clamp_u8(g), clamp_u8(b))
}

fn classify_sampling(comps: &[JpegComponent]) -> Result<JpegSampling> {
    if comps.len() == 1 {
        if comps[0].h_samp != 1 || comps[0].v_samp != 1 {
            return Err(Error::UnsupportedCodec);
        }
        return Ok(JpegSampling::Yuv400);
    }
    if comps.len() != 3
        || comps[1].h_samp != 1
        || comps[1].v_samp != 1
        || comps[2].h_samp != 1
        || comps[2].v_samp != 1
    {
        return Err(Error::UnsupportedCodec);
    }
    match (comps[0].h_samp, comps[0].v_samp) {
        (2, 2) => Ok(JpegSampling::Yuv420),
        (2, 1) => Ok(JpegSampling::Yuv422),
        (1, 1) => Ok(JpegSampling::Yuv444),
        (1, 2) => Ok(JpegSampling::Yuv440),
        (4, 1) => Ok(JpegSampling::Yuv411),
        _ => Err(Error::UnsupportedCodec),
    }
}

/// Fail-closed ITU-T T.81 Baseline DCT (SOF0) header parser.
pub fn parse_header(data: &[u8]) -> Result<JpegInfo> {
    if data.len() < 4 || data[0] != 0xFF || data[1] != 0xD8 {
        return Err(Error::Bitstream);
    }
    let mut pos = 2usize;
    let mut qtables = [[0u8; 64]; 4];
    let mut qdefined = [false; 4];
    let mut dc_huff: [HuffTable; 4] = std::array::from_fn(|_| HuffTable::default());
    let mut ac_huff: [HuffTable; 4] = std::array::from_fn(|_| HuffTable::default());
    let mut components: Vec<JpegComponent> = Vec::new();
    let mut width = 0u32;
    let mut height = 0u32;
    let mut restart_interval = 0u16;
    let mut got_sof = false;
    let mut got_sos = false;

    while pos + 2 <= data.len() && !got_sos {
        if data[pos] != 0xFF {
            return Err(Error::Bitstream);
        }
        while pos < data.len() && data[pos] == 0xFF {
            pos += 1;
        }
        if pos >= data.len() {
            break;
        }
        let marker = data[pos];
        pos += 1;
        if marker == 0xD9 {
            return Err(Error::Bitstream);
        }
        if matches!(marker, 0x00 | 0x01 | 0xD0..=0xD8) {
            return Err(Error::Bitstream);
        }
        if pos + 2 > data.len() {
            return Err(Error::Bitstream);
        }
        let seg_len = usize::from(rd_be16(data, pos));
        if seg_len < 2 || pos + seg_len > data.len() {
            return Err(Error::Bitstream);
        }
        if matches!(marker, 0xdb | 0xc4) && seg_len == 2 {
            return Err(Error::Bitstream);
        }
        let seg_end = pos + seg_len;
        pos += 2;

        match marker {
            0xDB => {
                // DQT
                while pos < seg_end {
                    let pq_tq = data[pos];
                    pos += 1;
                    let pq = pq_tq >> 4;
                    let tq = usize::from(pq_tq & 0x0F);
                    if pq != 0 || tq >= 4 || pos + 64 > seg_end {
                        return Err(Error::Bitstream);
                    }
                    let qslice = &data[pos..pos + 64];
                    if qslice.contains(&0) {
                        return Err(Error::Bitstream);
                    }
                    qtables[tq].copy_from_slice(qslice);
                    qdefined[tq] = true;
                    pos += 64;
                }
            }
            0xC4 => {
                // DHT
                while pos < seg_end {
                    let tc_th = data[pos];
                    pos += 1;
                    let tc = tc_th >> 4;
                    let th = usize::from(tc_th & 0x0F);
                    if tc > 1 || th >= 4 || pos + 16 > seg_end {
                        return Err(Error::Bitstream);
                    }
                    let tbl = if tc == 0 {
                        &mut dc_huff[th]
                    } else {
                        &mut ac_huff[th]
                    };
                    *tbl = HuffTable::default();
                    tbl.bits.copy_from_slice(&data[pos..pos + 16]);
                    pos += 16;
                    let sum: usize = tbl.bits.iter().map(|&b| usize::from(b)).sum();
                    if sum == 0 || sum > if tc == 0 { 12 } else { 162 } || pos + sum > seg_end {
                        return Err(Error::Bitstream);
                    }
                    tbl.vals = data[pos..pos + sum].to_vec();
                    tbl.validate_symbols(tc == 1)?;
                    pos += sum;
                    tbl.build()?;
                }
            }
            0xC0 => {
                // SOF0 Baseline DCT
                if got_sof || pos + 6 > seg_end {
                    return Err(Error::Bitstream);
                }
                let prec = data[pos];
                height = u32::from(rd_be16(data, pos + 1));
                width = u32::from(rd_be16(data, pos + 3));
                let nf = data[pos + 5];
                pos += 6;
                if prec != 8
                    || width == 0
                    || height == 0
                    || width > 4096
                    || height > 4096
                    || (nf != 1 && nf != 3)
                    || pos + usize::from(nf) * 3 != seg_end
                {
                    return Err(Error::Bitstream);
                }
                components.clear();
                for _ in 0..nf {
                    let id = data[pos];
                    let hv = data[pos + 1];
                    let tq = data[pos + 2];
                    pos += 3;
                    let h_samp = hv >> 4;
                    let v_samp = hv & 0x0F;
                    if h_samp == 0 || h_samp > 4 || v_samp == 0 || v_samp > 2 || tq >= 4 {
                        return Err(Error::Bitstream);
                    }
                    if components.iter().any(|c| c.id == id) {
                        return Err(Error::Bitstream);
                    }
                    components.push(JpegComponent {
                        id,
                        h_samp,
                        v_samp,
                        qtable_id: tq,
                        dc_tbl: 0,
                        ac_tbl: 0,
                    });
                }
                got_sof = true;
            }
            0xC1..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
                // Extended sequential / progressive / lossless SOF not supported by baseline oracle.
                return Err(Error::UnsupportedCodec);
            }
            0xDD => {
                // DRI
                if pos + 2 != seg_end {
                    return Err(Error::Bitstream);
                }
                restart_interval = rd_be16(data, pos);
                pos = seg_end;
            }
            0xDA => {
                // SOS
                if !got_sof || pos + 1 > seg_end {
                    return Err(Error::Bitstream);
                }
                let ns = data[pos];
                pos += 1;
                if usize::from(ns) != components.len() || pos + usize::from(ns) * 2 + 3 != seg_end {
                    return Err(Error::Bitstream);
                }
                for scan_index in 0..ns {
                    let cs = data[pos];
                    let td_ta = data[pos + 1];
                    pos += 2;
                    let td = td_ta >> 4;
                    let ta = td_ta & 0x0F;
                    if td >= 4 || ta >= 4 {
                        return Err(Error::Bitstream);
                    }
                    let idx = components
                        .iter()
                        .position(|c| c.id == cs)
                        .ok_or(Error::Bitstream)?;
                    // This decoder walks entropy in SOF component order.
                    if idx != usize::from(scan_index) {
                        return Err(Error::Bitstream);
                    }
                    components[idx].dc_tbl = td;
                    components[idx].ac_tbl = ta;
                }
                let ss = data[pos];
                let se = data[pos + 1];
                let ah_al = data[pos + 2];
                pos += 3;
                if ss != 0 || se != 63 || ah_al != 0 {
                    return Err(Error::Bitstream);
                }
                got_sos = true;
            }
            0xe0..=0xef | 0xfe => pos = seg_end, // APPn / COM
            _ => return Err(Error::UnsupportedCodec),
        }
    }

    if !got_sof || !got_sos {
        return Err(Error::Bitstream);
    }
    for c in &components {
        if !qdefined[usize::from(c.qtable_id)]
            || !dc_huff[usize::from(c.dc_tbl)].defined
            || !ac_huff[usize::from(c.ac_tbl)].defined
        {
            return Err(Error::Bitstream);
        }
    }
    let sampling = classify_sampling(&components)?;
    let num_components = components.len() as u8;
    Ok(JpegInfo {
        width,
        height,
        num_components,
        sampling,
        restart_interval,
        components,
        qtables,
        qdefined,
        dc_huff,
        ac_huff,
        scan_data_offset: pos,
    })
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bitbuf: u32,
    bitcnt: u32,
}

impl<'a> BitReader<'a> {
    fn next_byte(&mut self) -> Result<u8> {
        if self.pos >= self.data.len() {
            return Err(Error::Bitstream);
        }
        let b = self.data[self.pos];
        self.pos += 1;
        if b == 0xFF {
            if self.pos >= self.data.len() {
                return Err(Error::Bitstream);
            }
            if self.data[self.pos] == 0x00 {
                self.pos += 1;
                return Ok(0xFF);
            }
            self.pos -= 1;
            return Err(Error::Bitstream);
        }
        Ok(b)
    }

    fn get_bits(&mut self, n: u32) -> Result<i32> {
        if n == 0 {
            return Ok(0);
        }
        while self.bitcnt < n {
            let b = self.next_byte()?;
            self.bitbuf = (self.bitbuf << 8) | u32::from(b);
            self.bitcnt += 8;
        }
        self.bitcnt -= n;
        Ok(((self.bitbuf >> self.bitcnt) & ((1u32 << n) - 1)) as i32)
    }

    fn decode_huff(&mut self, h: &HuffTable) -> Result<u8> {
        if !h.defined {
            return Err(Error::Bitstream);
        }
        let mut code = 0u32;
        for len in 1..=16 {
            let bit = self.get_bits(1)? as u32;
            code = (code << 1) | bit;
            if h.bits[len - 1] > 0 && code < h.maxcode[len] {
                let idx = (code as i32) + h.valoffset[len];
                if idx < 0 || (idx as usize) >= h.vals.len() {
                    return Err(Error::Bitstream);
                }
                return Ok(h.vals[idx as usize]);
            }
        }
        Err(Error::Bitstream)
    }
}

fn extend(v: i32, bits: u32) -> i32 {
    if bits == 0 {
        return 0;
    }
    if v < (1 << (bits - 1)) {
        v - ((1 << bits) - 1)
    } else {
        v
    }
}

fn idct_8x8(coeff: &[i32; 64]) -> [u8; 64] {
    let cos_tbl = dct_cos_table();
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    let mut tmp = [0.0f64; 64];
    for y in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0f64;
            for u in 0..8 {
                let cu = if u == 0 { inv_sqrt2 } else { 1.0 };
                sum += cu * f64::from(coeff[y * 8 + u]) * cos_tbl[u][x];
            }
            tmp[y * 8 + x] = sum * 0.5;
        }
    }
    let mut out = [0u8; 64];
    for y in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0f64;
            for v in 0..8 {
                let cv = if v == 0 { inv_sqrt2 } else { 1.0 };
                sum += cv * tmp[v * 8 + x] * cos_tbl[v][y];
            }
            let sample = (sum * 0.5 + 128.0).round() as i32;
            out[y * 8 + x] = clamp_u8(sample);
        }
    }
    out
}

/// Decode an entropy-coded baseline JPEG scan starting at `scan_offset` within
/// `data` using explicitly supplied component geometry, quantization tables,
/// and canonical Huffman tables.
#[allow(clippy::too_many_arguments)]
fn decode_entropy_scan(
    width: u32,
    height: u32,
    sampling: JpegSampling,
    restart_interval: u16,
    components: &[JpegComponent],
    qtables: &[[u8; 64]; 4],
    dc_huff: &[HuffTable; 4],
    ac_huff: &[HuffTable; 4],
    data: &[u8],
    scan_offset: usize,
) -> Result<DecodedYuv444> {
    if scan_offset >= data.len() {
        return Err(Error::Bitstream);
    }
    let max_h = components
        .iter()
        .map(|c| u32::from(c.h_samp))
        .max()
        .unwrap_or(1);
    let max_v = components
        .iter()
        .map(|c| u32::from(c.v_samp))
        .max()
        .unwrap_or(1);
    let mcu_w = max_h * 8;
    let mcu_h = max_v * 8;
    let mcus_x = width.div_ceil(mcu_w);
    let mcus_y = height.div_ceil(mcu_h);

    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or(Error::Surface)?;
    if pixels == 0 || pixels > MAX_JPEG_PIXELS {
        return Err(Error::Surface);
    }
    let mut y_full = vec![0u8; pixels];
    let mut u_full = vec![128u8; pixels];
    let mut v_full = vec![128u8; pixels];
    let mut dc_pred = [0i32; 3];
    let mut mcu_count = 0u32;
    let mut next_rst = 0u8;

    let mut br = BitReader {
        data,
        pos: scan_offset,
        bitbuf: 0,
        bitcnt: 0,
    };

    for my in 0..mcus_y {
        for mx in 0..mcus_x {
            if restart_interval > 0
                && mcu_count > 0
                && mcu_count.is_multiple_of(u32::from(restart_interval))
            {
                br.bitbuf = 0;
                br.bitcnt = 0;
                if br.pos >= br.data.len() || br.data[br.pos] != 0xFF {
                    return Err(Error::Bitstream);
                }
                while br.pos < br.data.len() && br.data[br.pos] == 0xFF {
                    br.pos += 1;
                }
                if br.pos >= br.data.len() || br.data[br.pos] != 0xD0 + next_rst {
                    return Err(Error::Bitstream);
                }
                br.pos += 1;
                next_rst = (next_rst + 1) & 7;
                dc_pred = [0; 3];
            }

            for (ci, comp) in components.iter().enumerate() {
                let scale_x = max_h / u32::from(comp.h_samp);
                let scale_y = max_v / u32::from(comp.v_samp);
                let qt = &qtables[usize::from(comp.qtable_id)];
                let dc_h = &dc_huff[usize::from(comp.dc_tbl)];
                let ac_h = &ac_huff[usize::from(comp.ac_tbl)];

                for bv in 0..u32::from(comp.v_samp) {
                    for bh in 0..u32::from(comp.h_samp) {
                        let mut coeff = [0i32; 64];
                        let s = u32::from(br.decode_huff(dc_h)?);
                        if s > 11 {
                            return Err(Error::Bitstream);
                        }
                        let diff = br.get_bits(s)?;
                        let next_dc = dc_pred[ci]
                            .checked_add(extend(diff, s))
                            .ok_or(Error::Bitstream)?;
                        if !(-32_768..=32_767).contains(&next_dc) {
                            return Err(Error::Bitstream);
                        }
                        dc_pred[ci] = next_dc;
                        coeff[0] = next_dc * i32::from(qt[0]);

                        let mut k = 1usize;
                        while k < 64 {
                            let rs = br.decode_huff(ac_h)?;
                            if rs == 0x00 {
                                break;
                            }
                            if rs == 0xF0 {
                                k += 16;
                                if k > 64 {
                                    return Err(Error::Bitstream);
                                }
                                continue;
                            }
                            let r = usize::from(rs >> 4);
                            let sz = u32::from(rs & 0x0F);
                            if sz == 0 || sz > 10 {
                                return Err(Error::Bitstream);
                            }
                            k += r;
                            if k >= 64 {
                                return Err(Error::Bitstream);
                            }
                            let v = br.get_bits(sz)?;
                            coeff[ZIGZAG[k]] = extend(v, sz) * i32::from(qt[k]);
                            k += 1;
                        }

                        let block = idct_8x8(&coeff);
                        let plane = match ci {
                            0 => &mut y_full,
                            1 => &mut u_full,
                            _ => &mut v_full,
                        };
                        for by in 0..8u32 {
                            for bx in 0..8u32 {
                                let px = block[(by * 8 + bx) as usize];
                                for dy in 0..scale_y {
                                    let py = my * mcu_h + (bv * 8 + by) * scale_y + dy;
                                    if py >= height {
                                        continue;
                                    }
                                    for dx in 0..scale_x {
                                        let pxx = mx * mcu_w + (bh * 8 + bx) * scale_x + dx;
                                        if pxx >= width {
                                            continue;
                                        }
                                        plane[(py * width + pxx) as usize] = px;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            mcu_count += 1;
        }
    }

    br.bitbuf = 0;
    br.bitcnt = 0;
    if br.pos >= br.data.len() || br.data[br.pos] != 0xFF {
        return Err(Error::Bitstream);
    }
    while br.pos < br.data.len() && br.data[br.pos] == 0xFF {
        br.pos += 1;
    }
    if br.pos >= br.data.len() || br.data[br.pos] != 0xD9 {
        return Err(Error::Bitstream);
    }
    br.pos += 1;

    Ok(DecodedYuv444 {
        width,
        height,
        sampling,
        y: y_full,
        u: u_full,
        v: v_full,
        consumed_bytes: br.pos,
    })
}

/// Full ITU-T T.81 Baseline DCT (SOF0) reference decoder matching `sim.c`.
pub fn decode_baseline_jpeg(data: &[u8]) -> Result<DecodedYuv444> {
    let info = parse_header(data)?;
    decode_entropy_scan(
        info.width,
        info.height,
        info.sampling,
        info.restart_interval,
        &info.components,
        &info.qtables,
        &info.dc_huff,
        &info.ac_huff,
        data,
        info.scan_data_offset,
    )
}

/// Independent VC8000D hardware-register + packed `qtable_base` + scan-pointer
/// Baseline JPEG decoder.
///
/// Decodes entropy-coded scan bytes strictly from programmed `VSI_DEC` registers
/// (`SWREG2..8`, `SWREG12`, `SWREG15`, `SWREG16..26`), the 32-bit big-endian
/// packed `qtable_base` DMA memory (`SWREG174/175`), and the aligned scan window
/// (`SWREG168/169 + SWREG259`, starting at byte `SWREG5.strm_start_bit / 8`).
/// Reads **zero** JPEG header markers (`SOI`/`DQT`/`DHT`/`SOF0`/`SOS`).
pub fn decode_from_vc8000d_hw(
    regs: &[u32; 448],
    qtable_blob: &[u8],
    scan_window: &[u8],
    visible_dims: Option<(u32, u32)>,
    expect_slice_dec_dis: bool,
) -> Result<DecodedYuv444> {
    // SWREG2 must select tab_swap=3 + clk_gate_e=1 (`0x0000_3400`) to match BE-word qtable_base.
    if regs[2] != 0x0000_3400 {
        return Err(Error::Bitstream);
    }
    let sampling = unpack_jpeg_swreg5_mode(regs[5]).map_err(|_| Error::Bitstream)?;
    let num_qtables = (regs[5] >> 11) & 0x3;
    let is_3comp = sampling != JpegSampling::Yuv400;
    if (is_3comp && num_qtables != 3) || (!is_3comp && num_qtables != 1) {
        return Err(Error::Bitstream);
    }

    // Validate SWREG3 (mode=JPEG, 3-comp flag, dec_out_dis allowed, slice_dec_dis exact, l2_shaper=0).
    let expected_sw3_base = ((DecMode::Jpeg as u32) << 27)
        | (u32::from(is_3comp) << 22)
        | (regs[3] & (1 << 15))
        | (u32::from(expect_slice_dec_dis) << 6)
        | 1;
    if regs[3] != expected_sw3_base {
        return Err(Error::Bitstream);
    }

    // Validate SWREG4 (coded dimensions in 8px CBs, low 6 bits reserved zero).
    if (regs[4] & 0x3F) != 0 {
        return Err(Error::Bitstream);
    }
    let coded_w = ((regs[4] >> 19) & 0x1FFF) * 8;
    let coded_h = ((regs[4] >> 6) & 0x1FFF) * 8;
    if coded_w == 0 || coded_h == 0 || coded_w > 4096 || coded_h > 4096 {
        return Err(Error::Bitstream);
    }
    let (width, height) = if let Some((vw, vh)) = visible_dims {
        if vw == 0
            || vh == 0
            || vw > 4096
            || vh > 4096
            || vw.div_ceil(8) * 8 != coded_w
            || vh.div_ceil(8) * 8 != coded_h
        {
            return Err(Error::Bitstream);
        }
        (vw, vh)
    } else {
        (coded_w, coded_h)
    };

    // Validate SWREG5 bitfields & scan-start alignment.
    let strm_start_bit = (regs[5] >> 25) & 0x7F;
    if strm_start_bit > 120 || !strm_start_bit.is_multiple_of(8) {
        return Err(Error::Bitstream);
    }
    if (regs[5] & 0x01FF_E003) != 0 || ((regs[5] >> 6) & 1) == 0 {
        return Err(Error::Bitstream);
    }
    let filright_e = ((regs[5] >> 7) & 1) != 0;
    let cr_ac_sel = ((regs[5] >> 5) & 1) as u8;
    let cb_ac_sel = ((regs[5] >> 4) & 1) as u8;
    let cr_dc_sel = ((regs[5] >> 3) & 1) as u8;
    let cb_dc_sel = ((regs[5] >> 2) & 1) as u8;
    if !is_3comp && (cr_ac_sel != 0 || cb_ac_sel != 0 || cr_dc_sel != 0 || cb_dc_sel != 0) {
        return Err(Error::Bitstream);
    }

    // Validate SWREG7, SWREG8 (DRI), SWREG12 (sync), SWREG15 (slice_h == 0).
    let filbottom_e = ((regs[7] >> 26) & 1) != 0;
    if (regs[7] & !(1u32 << 26)) != 63 {
        return Err(Error::Bitstream);
    }
    let (exp_right, exp_bottom) = jpeg_edge_fill_flags(width, height, sampling);
    if filright_e != exp_right || filbottom_e != exp_bottom {
        return Err(Error::Bitstream);
    }
    if (regs[8] >> 16) != 0 {
        return Err(Error::Bitstream);
    }
    let restart_interval = (regs[8] & 0xFFFF) as u16;
    let exp_sw12 = if restart_interval > 0 { 1u32 << 31 } else { 0 };
    if regs[12] != exp_sw12 || regs[15] != 0 {
        return Err(Error::Bitstream);
    }

    // Unpack & verify SWREG16..26 VLC counts (round-trip check catches any reserved bits).
    let mut vlc = [0u32; 11];
    vlc.copy_from_slice(&regs[16..27]);
    let (ac1_bits, ac2_bits, dc1_bits, dc2_bits) = unpack_jpeg_vlc_regs(&vlc);
    let repacked = pack_jpeg_vlc_regs(&ac1_bits, &ac2_bits, &dc1_bits, &dc2_bits)
        .map_err(|_| Error::Bitstream)?;
    if repacked != vlc {
        return Err(Error::Bitstream);
    }
    if !is_3comp && (ac2_bits != [0u8; 16] || dc2_bits != [0u8; 16]) {
        return Err(Error::Bitstream);
    }

    // Unpack qtable_base BE-word blob into linear quant + Huffman symbol bytes.
    let expected_blob_len = if is_3comp {
        JPEG_QTABLE_3COMP_BYTES
    } else {
        JPEG_QTABLE_1COMP_BYTES
    };
    if qtable_blob.len() < expected_blob_len {
        return Err(Error::Bitstream);
    }
    let mut linear = [0u8; JPEG_QTABLE_3COMP_BYTES];
    unpack_vc8000d_jpeg_qtable_words(
        &qtable_blob[..expected_blob_len],
        &mut linear[..expected_blob_len],
    )
    .map_err(|_| Error::Bitstream)?;

    let mut qtables = [[0u8; 64]; 4];
    for (q, qtable) in qtables.iter_mut().enumerate().take(num_qtables as usize) {
        let base = q * 64;
        for (dst, &zz) in qtable.iter_mut().zip(&ZIGZAG) {
            let v = linear[base + zz];
            if v == 0 {
                return Err(Error::Bitstream);
            }
            *dst = v;
        }
    }

    let mut pos = (num_qtables as usize) * 64;
    let build_hw_huff =
        |bits: [u8; 16], slot: &[u8], ac: bool, required: bool| -> Result<HuffTable> {
            let sum: usize = bits.iter().map(|&b| usize::from(b)).sum();
            if sum > slot.len() {
                return Err(Error::Bitstream);
            }
            // Unused trailing symbol slots in qtable_base must be zero.
            if slot[sum..].iter().any(|&b| b != 0) {
                return Err(Error::Bitstream);
            }
            if sum == 0 {
                if required {
                    return Err(Error::Bitstream);
                }
                return Ok(HuffTable::default());
            }
            let mut tbl = HuffTable {
                defined: false,
                bits,
                vals: slot[..sum].to_vec(),
                maxcode: [0; 17],
                valoffset: [0; 17],
            };
            tbl.validate_symbols(ac)?;
            tbl.build()?;
            Ok(tbl)
        };

    let ac1_slot = &linear[pos..pos + JPEG_AC_SYM_SLOTS];
    pos += JPEG_AC_SYM_SLOTS;
    let ac2_slot = &linear[pos..pos + JPEG_AC_SYM_SLOTS];
    pos += JPEG_AC_SYM_SLOTS;
    let dc1_slot = &linear[pos..pos + JPEG_DC_SYM_SLOTS];
    pos += JPEG_DC_SYM_SLOTS;
    let dc2_slot = &linear[pos..pos + JPEG_DC_SYM_SLOTS];

    let need_ac2 = is_3comp && (cb_ac_sel != 0 || cr_ac_sel != 0);
    let need_dc2 = is_3comp && (cb_dc_sel != 0 || cr_dc_sel != 0);
    let mut ac_huff: [HuffTable; 4] = Default::default();
    let mut dc_huff: [HuffTable; 4] = Default::default();
    ac_huff[0] = build_hw_huff(ac1_bits, ac1_slot, true, true)?;
    ac_huff[1] = build_hw_huff(ac2_bits, ac2_slot, true, need_ac2)?;
    dc_huff[0] = build_hw_huff(dc1_bits, dc1_slot, false, true)?;
    dc_huff[1] = build_hw_huff(dc2_bits, dc2_slot, false, need_dc2)?;

    let (h0, v0) = match sampling {
        JpegSampling::Yuv400 => (1u8, 1u8),
        JpegSampling::Yuv420 => (2, 2),
        JpegSampling::Yuv422 => (2, 1),
        JpegSampling::Yuv444 => (1, 1),
        JpegSampling::Yuv440 => (1, 2),
        JpegSampling::Yuv411 => (4, 1),
    };
    let components = if is_3comp {
        vec![
            JpegComponent {
                id: 1,
                h_samp: h0,
                v_samp: v0,
                qtable_id: 0,
                dc_tbl: 0,
                ac_tbl: 0,
            },
            JpegComponent {
                id: 2,
                h_samp: 1,
                v_samp: 1,
                qtable_id: 1,
                dc_tbl: cb_dc_sel,
                ac_tbl: cb_ac_sel,
            },
            JpegComponent {
                id: 3,
                h_samp: 1,
                v_samp: 1,
                qtable_id: 2,
                dc_tbl: cr_dc_sel,
                ac_tbl: cr_ac_sel,
            },
        ]
    } else {
        vec![JpegComponent {
            id: 1,
            h_samp: 1,
            v_samp: 1,
            qtable_id: 0,
            dc_tbl: 0,
            ac_tbl: 0,
        }]
    };

    let start_byte = (strm_start_bit / 8) as usize;
    decode_entropy_scan(
        width,
        height,
        sampling,
        restart_interval,
        &components,
        &qtables,
        &dc_huff,
        &ac_huff,
        scan_window,
        start_byte,
    )
}

/// Format cropped full-resolution YUV444 planes into the exact requested
/// destination planes/strides (matching `upstream sim.c` byte-for-byte).
pub fn format_planes(
    src: &DecodedYuv444,
    crop: CropRect,
    format: PixelFormat,
    y_stride: u32,
    c_stride: u32,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    crop.validate_within(src.width, src.height)
        .map_err(|_| Error::Surface)?;
    if y_stride > u32::from(u16::MAX) || c_stride > u32::from(u16::MAX) {
        return Err(Error::Surface);
    }
    let ow = crop.width as usize;
    let oh = crop.height as usize;
    let ys = y_stride as usize;
    let cs = c_stride as usize;
    let sw = src.width as usize;
    let cx = crop.start_x as usize;
    let cy = crop.start_y as usize;
    let src_expected = sw.checked_mul(src.height as usize).ok_or(Error::Surface)?;
    if src.y.len() != src_expected || src.u.len() != src_expected || src.v.len() != src_expected {
        return Err(Error::Surface);
    }
    let y_plane_bytes = ys.checked_mul(oh).ok_or(Error::Surface)?;
    let c_full_bytes = cs.checked_mul(oh).ok_or(Error::Surface)?;
    let c_half_bytes = cs.checked_mul(oh / 2).ok_or(Error::Surface)?;

    match format {
        PixelFormat::Gray8 => {
            if ys < ow {
                return Err(Error::Surface);
            }
            let mut p0 = vec![0u8; y_plane_bytes];
            for y in 0..oh {
                let srow = (cy + y) * sw + cx;
                p0[y * ys..y * ys + ow].copy_from_slice(&src.y[srow..srow + ow]);
            }
            Ok((p0, Vec::new(), Vec::new()))
        }
        PixelFormat::Nv12 => {
            if !ow.is_multiple_of(2) || !oh.is_multiple_of(2) || ys < ow || cs < ow {
                return Err(Error::Surface);
            }
            let mut p0 = vec![0u8; y_plane_bytes];
            let mut p1 = vec![0u8; c_half_bytes];
            for y in 0..oh {
                let srow = (cy + y) * sw + cx;
                p0[y * ys..y * ys + ow].copy_from_slice(&src.y[srow..srow + ow]);
            }
            for y in 0..(oh / 2) {
                let sy = cy + y * 2;
                for x in 0..(ow / 2) {
                    let sx = cx + x * 2;
                    p1[y * cs + x * 2] = src.u[sy * sw + sx];
                    p1[y * cs + x * 2 + 1] = src.v[sy * sw + sx];
                }
            }
            Ok((p0, p1, Vec::new()))
        }
        PixelFormat::Yuv420p => {
            if !ow.is_multiple_of(2) || !oh.is_multiple_of(2) || ys < ow || cs < ow / 2 {
                return Err(Error::Surface);
            }
            let mut p0 = vec![0u8; y_plane_bytes];
            let mut p1 = vec![0u8; c_half_bytes];
            let mut p2 = vec![0u8; c_half_bytes];
            for y in 0..oh {
                let srow = (cy + y) * sw + cx;
                p0[y * ys..y * ys + ow].copy_from_slice(&src.y[srow..srow + ow]);
            }
            for y in 0..(oh / 2) {
                let sy = cy + y * 2;
                for x in 0..(ow / 2) {
                    let sx = cx + x * 2;
                    p1[y * cs + x] = src.u[sy * sw + sx];
                    p2[y * cs + x] = src.v[sy * sw + sx];
                }
            }
            Ok((p0, p1, p2))
        }
        PixelFormat::Yuv422p => {
            if !ow.is_multiple_of(2) || ys < ow || cs < ow / 2 {
                return Err(Error::Surface);
            }
            let mut p0 = vec![0u8; y_plane_bytes];
            let mut p1 = vec![0u8; c_full_bytes];
            let mut p2 = vec![0u8; c_full_bytes];
            for y in 0..oh {
                let sy = cy + y;
                let srow = sy * sw + cx;
                p0[y * ys..y * ys + ow].copy_from_slice(&src.y[srow..srow + ow]);
                for x in 0..(ow / 2) {
                    let sx = cx + x * 2;
                    p1[y * cs + x] = src.u[sy * sw + sx];
                    p2[y * cs + x] = src.v[sy * sw + sx];
                }
            }
            Ok((p0, p1, p2))
        }
        PixelFormat::Yuv444p => {
            if ys < ow || cs < ow {
                return Err(Error::Surface);
            }
            let mut p0 = vec![0u8; y_plane_bytes];
            let mut p1 = vec![0u8; c_full_bytes];
            let mut p2 = vec![0u8; c_full_bytes];
            for y in 0..oh {
                let srow = (cy + y) * sw + cx;
                p0[y * ys..y * ys + ow].copy_from_slice(&src.y[srow..srow + ow]);
                p1[y * cs..y * cs + ow].copy_from_slice(&src.u[srow..srow + ow]);
                p2[y * cs..y * cs + ow].copy_from_slice(&src.v[srow..srow + ow]);
            }
            Ok((p0, p1, p2))
        }
        PixelFormat::Rgb24Packed => {
            let min_rgb_stride = ow.checked_mul(3).ok_or(Error::Surface)?;
            if ys < min_rgb_stride {
                return Err(Error::Surface);
            }
            let mut p0 = vec![0u8; y_plane_bytes];
            for y in 0..oh {
                let sy = cy + y;
                for x in 0..ow {
                    let si = sy * sw + cx + x;
                    let (r, g, b) = ycbcr_to_rgb(src.y[si], src.u[si], src.v[si]);
                    p0[y * ys + x * 3] = r;
                    p0[y * ys + x * 3 + 1] = g;
                    p0[y * ys + x * 3 + 2] = b;
                }
            }
            Ok((p0, Vec::new(), Vec::new()))
        }
        PixelFormat::Rgb24Planar => {
            if ys < ow || cs < ow {
                return Err(Error::Surface);
            }
            let mut p0 = vec![0u8; y_plane_bytes];
            let mut p1 = vec![0u8; c_full_bytes];
            let mut p2 = vec![0u8; c_full_bytes];
            for y in 0..oh {
                let sy = cy + y;
                for x in 0..ow {
                    let si = sy * sw + cx + x;
                    let (r, g, b) = ycbcr_to_rgb(src.y[si], src.u[si], src.v[si]);
                    p0[y * ys + x] = r;
                    p1[y * cs + x] = g;
                    p2[y * cs + x] = b;
                }
            }
            Ok((p0, p1, p2))
        }
    }
}

// =========================================================================
// Deterministic ITU-T T.81 Baseline DCT (SOF0) JPEG encoder for test vectors
// =========================================================================

// Standard ITU-T T.81 Annex K luminance DC & AC Huffman tables (public spec).
const STD_DC_LUMA_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const STD_DC_LUMA_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const STD_AC_LUMA_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125];
const STD_AC_LUMA_VALS: [u8; 162] = [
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

fn build_enc_lut(bits: &[u8; 16], vals: &[u8]) -> [(u16, u8); 256] {
    let mut lut = [(0u16, 0u8); 256];
    let mut code = 0u16;
    let mut idx = 0usize;
    for (i, &cnt) in bits.iter().enumerate() {
        let len = (i + 1) as u8;
        for _ in 0..cnt {
            lut[usize::from(vals[idx])] = (code, len);
            code += 1;
            idx += 1;
        }
        code <<= 1;
    }
    lut
}

fn fdct_8x8(block: &[u8; 64]) -> [i32; 64] {
    let cos_tbl = dct_cos_table();
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    let mut tmp = [0.0f64; 64];
    for y in 0..8 {
        for u in 0..8 {
            let cu = if u == 0 { inv_sqrt2 } else { 1.0 };
            let mut sum = 0.0f64;
            for x in 0..8 {
                sum += (f64::from(block[y * 8 + x]) - 128.0) * cos_tbl[u][x];
            }
            tmp[y * 8 + u] = 0.5 * cu * sum;
        }
    }
    let mut out = [0i32; 64];
    for v in 0..8 {
        let cv = if v == 0 { inv_sqrt2 } else { 1.0 };
        for u in 0..8 {
            let mut sum = 0.0f64;
            for y in 0..8 {
                sum += tmp[y * 8 + u] * cos_tbl[v][y];
            }
            out[v * 8 + u] = (0.5 * cv * sum).round() as i32;
        }
    }
    out
}

struct BitWriter {
    out: Vec<u8>,
    bitbuf: u32,
    bitcnt: u32,
}

impl BitWriter {
    fn put_bits(&mut self, val: u32, n: u32) {
        if n == 0 {
            return;
        }
        self.bitbuf = (self.bitbuf << n) | (val & ((1u32 << n) - 1));
        self.bitcnt += n;
        while self.bitcnt >= 8 {
            self.bitcnt -= 8;
            let b = ((self.bitbuf >> self.bitcnt) & 0xFF) as u8;
            self.out.push(b);
            if b == 0xFF {
                self.out.push(0x00); // byte stuffing
            }
        }
    }

    fn flush_ones(&mut self) {
        if self.bitcnt > 0 {
            let pad = 8 - self.bitcnt;
            self.put_bits((1u32 << pad) - 1, pad);
        }
    }
}

fn bit_cat(v: i32) -> (u32, u32) {
    if v == 0 {
        return (0, 0);
    }
    let abs = v.unsigned_abs();
    let bits = 32 - abs.leading_zeros();
    let code = if v > 0 { abs } else { (1u32 << bits) - 1 - abs };
    (bits, code)
}

/// Encode full-resolution Y/U/V buffers into a valid ITU-T T.81 Baseline DCT
/// (SOF0) JFIF JPEG bitstream (`YUV400`, `YUV420`, `YUV422`, or `YUV444`, with
/// optional DRI restart interval).
pub fn encode_baseline_jpeg(
    width: u32,
    height: u32,
    sampling: JpegSampling,
    restart_interval: u16,
    y_plane: &[u8],
    u_plane: &[u8],
    v_plane: &[u8],
) -> Result<Vec<u8>> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .ok_or(Error::Surface)?;
    if width == 0 || height == 0 || width > 4096 || height > 4096 || y_plane.len() != expected {
        return Err(Error::Surface);
    }
    let (nf, h0, v0): (u8, u32, u32) = match sampling {
        JpegSampling::Yuv400 => (1, 1, 1),
        JpegSampling::Yuv420 => (3, 2, 2),
        JpegSampling::Yuv422 => (3, 2, 1),
        JpegSampling::Yuv444 => (3, 1, 1),
        JpegSampling::Yuv440 => (3, 1, 2),
        JpegSampling::Yuv411 => (3, 4, 1),
    };
    if nf == 3 && (u_plane.len() != expected || v_plane.len() != expected) {
        return Err(Error::Surface);
    }

    // Mild quantization matrix (valid, non-zero, deterministic).
    let qtable: [u8; 64] = [
        4, 4, 4, 5, 6, 8, 10, 12, 4, 4, 5, 6, 8, 10, 12, 12, 4, 5, 6, 8, 10, 12, 12, 12, 5, 6, 8,
        10, 12, 12, 12, 14, 6, 8, 10, 12, 12, 14, 14, 14, 8, 10, 12, 12, 14, 14, 16, 16, 10, 12,
        12, 14, 14, 16, 16, 16, 12, 12, 12, 14, 14, 16, 16, 16,
    ];
    let dc_lut = build_enc_lut(&STD_DC_LUMA_BITS, &STD_DC_LUMA_VALS);
    let ac_lut = build_enc_lut(&STD_AC_LUMA_BITS, &STD_AC_LUMA_VALS);

    let mut out = Vec::with_capacity(expected + 1024);
    // SOI
    out.extend_from_slice(&[0xFF, 0xD8]);
    // APP0 JFIF
    out.extend_from_slice(&[
        0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00,
        0x01, 0x00, 0x00,
    ]);
    // DQT (table 0)
    out.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
    out.extend_from_slice(&qtable);
    // SOF0
    let sof_len = 8u16 + u16::from(nf) * 3;
    out.extend_from_slice(&[0xFF, 0xC0]);
    out.extend_from_slice(&sof_len.to_be_bytes());
    out.push(8);
    out.extend_from_slice(&(height as u16).to_be_bytes());
    out.extend_from_slice(&(width as u16).to_be_bytes());
    out.push(nf);
    out.extend_from_slice(&[1, ((h0 as u8) << 4) | (v0 as u8), 0]);
    if nf == 3 {
        out.extend_from_slice(&[2, 0x11, 0]);
        out.extend_from_slice(&[3, 0x11, 0]);
    }
    // DHT DC 0
    out.extend_from_slice(&[0xFF, 0xC4]);
    out.extend_from_slice(&((2 + 1 + 16 + STD_DC_LUMA_VALS.len()) as u16).to_be_bytes());
    out.push(0x00);
    out.extend_from_slice(&STD_DC_LUMA_BITS);
    out.extend_from_slice(&STD_DC_LUMA_VALS);
    // DHT AC 0
    out.extend_from_slice(&[0xFF, 0xC4]);
    out.extend_from_slice(&((2 + 1 + 16 + STD_AC_LUMA_VALS.len()) as u16).to_be_bytes());
    out.push(0x10);
    out.extend_from_slice(&STD_AC_LUMA_BITS);
    out.extend_from_slice(&STD_AC_LUMA_VALS);
    // Optional DRI
    if restart_interval > 0 {
        out.extend_from_slice(&[0xFF, 0xDD, 0x00, 0x04]);
        out.extend_from_slice(&restart_interval.to_be_bytes());
    }
    // SOS
    let sos_len = 6u16 + u16::from(nf) * 2;
    out.extend_from_slice(&[0xFF, 0xDA]);
    out.extend_from_slice(&sos_len.to_be_bytes());
    out.push(nf);
    for cid in 1..=nf {
        out.extend_from_slice(&[cid, 0x00]);
    }
    out.extend_from_slice(&[0x00, 0x3F, 0x00]);

    let mcu_w = h0 * 8;
    let mcu_h = v0 * 8;
    let mcus_x = width.div_ceil(mcu_w);
    let mcus_y = height.div_ceil(mcu_h);
    let mut bw = BitWriter {
        out,
        bitbuf: 0,
        bitcnt: 0,
    };
    let mut dc_pred = [0i32; 3];
    let mut mcu_count = 0u32;
    let mut rst_idx = 0u8;

    let encode_block = |bw: &mut BitWriter, blk: &[u8; 64], prev_dc: &mut i32| {
        let dct = fdct_8x8(blk);
        let mut qz = [0i32; 64];
        for k in 0..64 {
            let q = i32::from(qtable[k]);
            let v = dct[ZIGZAG[k]];
            qz[k] = if v >= 0 {
                (v + q / 2) / q
            } else {
                (v - q / 2) / q
            };
        }
        let diff = qz[0] - *prev_dc;
        *prev_dc = qz[0];
        let (dc_bits, dc_code) = bit_cat(diff);
        let (hc, hl) = dc_lut[dc_bits as usize];
        bw.put_bits(u32::from(hc), u32::from(hl));
        bw.put_bits(dc_code, dc_bits);

        let mut run = 0u8;
        for &val in &qz[1..] {
            if val == 0 {
                run += 1;
            } else {
                while run >= 16 {
                    let (zc, zl) = ac_lut[0xF0];
                    bw.put_bits(u32::from(zc), u32::from(zl));
                    run -= 16;
                }
                let (ab, ac) = bit_cat(val);
                let sym = (run << 4) | (ab as u8);
                let (hc, hl) = ac_lut[usize::from(sym)];
                bw.put_bits(u32::from(hc), u32::from(hl));
                bw.put_bits(ac, ab);
                run = 0;
            }
        }
        if run > 0 {
            let (ec, el) = ac_lut[0x00];
            bw.put_bits(u32::from(ec), u32::from(el));
        }
    };

    for my in 0..mcus_y {
        for mx in 0..mcus_x {
            if restart_interval > 0
                && mcu_count > 0
                && mcu_count.is_multiple_of(u32::from(restart_interval))
            {
                bw.flush_ones();
                bw.out.push(0xFF);
                bw.out.push(0xD0 + rst_idx);
                rst_idx = (rst_idx + 1) & 7;
                dc_pred = [0; 3];
            }
            // Y blocks
            for bv in 0..v0 {
                for bh in 0..h0 {
                    let mut blk = [0u8; 64];
                    for by in 0..8u32 {
                        let py = (my * mcu_h + bv * 8 + by).min(height - 1);
                        for bx in 0..8u32 {
                            let px = (mx * mcu_w + bh * 8 + bx).min(width - 1);
                            blk[(by * 8 + bx) as usize] = y_plane[(py * width + px) as usize];
                        }
                    }
                    encode_block(&mut bw, &blk, &mut dc_pred[0]);
                }
            }
            if nf == 3 {
                for (ci, plane) in [(1usize, u_plane), (2usize, v_plane)] {
                    let mut blk = [0u8; 64];
                    for by in 0..8u32 {
                        let py = (my * mcu_h + by * v0).min(height - 1);
                        for bx in 0..8u32 {
                            let px = (mx * mcu_w + bx * h0).min(width - 1);
                            blk[(by * 8 + bx) as usize] = plane[(py * width + px) as usize];
                        }
                    }
                    encode_block(&mut bw, &blk, &mut dc_pred[ci]);
                }
            }
            mcu_count += 1;
        }
    }

    bw.flush_ones();
    bw.out.extend_from_slice(&[0xFF, 0xD9]); // EOI
    Ok(bw.out)
}
