// SPDX-License-Identifier: MIT OR Apache-2.0
//! Independent Rust executable VCMD + VC8000D (ITU-T T.81 Baseline JPEG + PP0)
//! simulator with guard-band memory enforcement and fault injection.

use crate::dec::jpeg::{
    DecodedYuv444, decode_baseline_jpeg, decode_from_vc8000d_hw, format_planes, parse_header,
};
use crate::dec::pilot::{
    AuditedPilot, EXPECTED_VCMD_VERSION, HL225_DEC0_TIER_A_SYNTHESIS, PILOT_CB_BUFFER_BYTES,
    PILOT_PP0_FMT_MONOCHROME_8B, PILOT_QTABLE_ALIGN, PILOT_QTABLE_BUFFER_BYTES, PILOT_STREAM_ALIGN,
    PILOT_SWREG58_DEFAULT, PILOT_SWREG265_DEFAULT, PILOT_SWREG266_BYPASS_SHAPER,
    PILOT_TIMEOUT_OVERRIDE_WORD, PILOT_VCMD_STATUS_BYTES, PILOT_VSI_STATUS_BYTES,
    PILOT_Y_BUFFER_BYTES, PilotError, PilotFixture, PilotPlan, PilotVcmdRetirement,
    PilotVerifyReport, VC8000D_JPEG_MIN_HEIGHT, VC8000D_JPEG_MIN_WIDTH,
    prepare_guarded_pilot_buffers, verify_audited_pilot,
};
use crate::dec::{Error, GUARD_BYTE, Result, STATUS_POISON_U32, VcmdPlan};
use g2cf_proto::dec::fault::{CompletionReport, IrqClassification, WorkState};
use g2cf_proto::dec::vcmd::{self, Opcode, STALL_MASK_VSI_DEC};
use g2cf_proto::dec::vsi::{self, CropRect, DecMode, PixelFormat};
use g2cf_proto::dec::{
    CB_ALIGN, DecCore, JPEG_QTABLE_1COMP_BYTES, JPEG_QTABLE_ALIGNED_BYTES, LBW_ALIGN,
    SUB_BRDG_CTRL, SUB_VSI_DEC, SUB_VSI_L2C, VC8000D_HW_PRODUCT_ID,
};
use g2cf_proto::{read_u32_le, write_u32_le};

/// Guarded host-backed simulated DMA buffer (`[guard | payload | guard]`).
#[derive(Clone, Debug)]
pub struct GuardedRegion {
    pub dev_va: u64,
    pub writable: bool,
    pub guard_bytes: usize,
    raw: Vec<u8>,
}

impl GuardedRegion {
    #[must_use]
    pub fn new(dev_va: u64, payload_len: usize, guard_bytes: usize, writable: bool) -> Self {
        let mut raw = vec![GUARD_BYTE; payload_len + 2 * guard_bytes];
        raw[guard_bytes..guard_bytes + payload_len].fill(0);
        Self {
            dev_va,
            writable,
            guard_bytes,
            raw,
        }
    }

    #[must_use]
    pub fn payload_len(&self) -> usize {
        self.raw.len() - 2 * self.guard_bytes
    }

    #[must_use]
    pub fn payload(&self) -> &[u8] {
        &self.raw[self.guard_bytes..self.raw.len() - self.guard_bytes]
    }

    pub fn payload_mut(&mut self) -> &mut [u8] {
        let end = self.raw.len() - self.guard_bytes;
        &mut self.raw[self.guard_bytes..end]
    }

    /// Fill payload with `STATUS_POISON_U32` words to prevent stale-output passes.
    pub fn poison_u32(&mut self) {
        let p = self.payload_mut();
        for chunk in p.chunks_exact_mut(4) {
            chunk.copy_from_slice(&STATUS_POISON_U32.to_le_bytes());
        }
    }

    /// Verify leading and trailing guard bands are completely untouched.
    pub fn verify_guards(&self) -> Result<()> {
        let g = self.guard_bytes;
        if self.raw[..g].iter().all(|&b| b == GUARD_BYTE)
            && self.raw[self.raw.len() - g..]
                .iter()
                .all(|&b| b == GUARD_BYTE)
        {
            Ok(())
        } else {
            Err(Error::GuardCorrupted)
        }
    }
}

/// Optional software-side surface metadata used by the simulator's codec/PP0 stage.
#[derive(Clone, Copy, Debug, Default)]
pub struct SimCodecCfg {
    pub dec_out_fmt: Option<PixelFormat>,
    pub dec_out_plane2_va: u64,
    pub pp0_in_fmt: Option<PixelFormat>,
    pub pp0_in_plane2_va: u64,
    pub pp0_out_fmt: Option<PixelFormat>,
    pub pp0_out_plane2_va: u64,
}

/// Fault-injection hooks for verifying fail-closed IRQ/error handling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InjectFault {
    None,
    VcmdBusErr,
    VcmdTimeout,
    VcmdAbort,
    BrdgHbwWrViol,
    SkipStatusDump,
}

/// Explicit simulator hardware profile.
///
/// Kept strictly distinct so generic simulated VCMD plans and hardware-faithful
/// HL-225 build `0x1f84` plans can never silently accept each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimProfile {
    /// Generic software-configured VC8000D + PP0 simulation model.
    GenericSimulated,
    /// Hardware-faithful Gaudi 2 HL-225 build `0x1f84` PP0-only JPEG model
    /// with Tier A/B reset defaults (including `SWREG320 = 0x8` tiled reset),
    /// strict scan-only stream pointer (`SWREG259 == 0`, zero JPEG header reads),
    /// forbidden direct-output registers, and balanced VCMD AXI counters.
    Vc8000d1f84,
}

/// Independent Rust executable VCMD + VC8000D simulator.
pub struct SimDevice {
    pub core: DecCore,
    pub profile: SimProfile,
    pub vcmd_regs: [u32; 68],
    pub vsi_regs: [u32; 448],
    pub l2c_regs: [u32; 64],
    pub brdg_cause_intr: u32,
    pub regions: Vec<GuardedRegion>,
    pub sob_base_va: u64,
    pub sobs: [u32; 32],
    pub codec_cfg: SimCodecCfg,
    pub step_budget: u32,
    pub steps_executed: u32,
    pub normal_irq_count: u32,
    pub abnormal_irq_count: u32,
    pub inject_fault: InjectFault,
    /// Only for the original simplified JPEG fixture, which used a
    /// dedicated zeroed 256-byte region instead of packed DMA tables.
    pub legacy_jpeg_256: bool,
    /// When true, simulates HL-225 `VDEC_BRDG_CTRL` `NRM_MSIX_FLOW_MASK = 0x2`
    /// hardware APB W1C auto-clearing `SWREG17[6]` (`IRQ_JMP`) upon normal IRQ.
    pub auto_clear_normal_irq: bool,
    /// Tracks forbidden direct-output register writes (`SWREG64/65/98/99/314`)
    /// under [`SimProfile::Vc8000d1f84`].
    touched_direct_out: bool,
}

impl SimDevice {
    #[must_use]
    pub fn new(core: DecCore) -> Self {
        let mut vcmd_regs = [0u32; 68];
        let mut vsi_regs = [0u32; 448];
        vcmd_regs[0] = 0x4342_0102;
        vcmd_regs[1] = 0x2020_1001;
        vcmd_regs[15] = WorkState::Idle.as_u32();
        vsi_regs[0] = (u32::from(VC8000D_HW_PRODUCT_ID) << 16) | 0x6000;
        vsi_regs[50] = 8192 | (1 << 28) | (1 << 22) | (1 << 20) | (2 << 24);
        vsi_regs[54] = 1 << 5;
        vsi_regs[56] = 8192 | (2 << 26) | (2 << 29);
        vsi_regs[260] = (1 << 31) | (1 << 27);
        Self {
            core,
            profile: SimProfile::GenericSimulated,
            vcmd_regs,
            vsi_regs,
            l2c_regs: [0; 64],
            brdg_cause_intr: 0,
            regions: Vec::new(),
            sob_base_va: 0,
            sobs: [0; 32],
            codec_cfg: SimCodecCfg::default(),
            step_budget: 100_000,
            steps_executed: 0,
            normal_irq_count: 0,
            abnormal_irq_count: 0,
            inject_fault: InjectFault::None,
            legacy_jpeg_256: false,
            auto_clear_normal_irq: false,
            touched_direct_out: false,
        }
    }

    /// Construct a simulator seeded with exact Tier A/B HL-225 build `0x1f84`
    /// reset defaults (`SWREG0..313` synthesis census, `SWREG2 = 0x454`,
    /// `SWREG58 = 0x10`, `SWREG320 = 0x8` tiled reset, `VCMD SWREG0 = 0x4342_1103`).
    #[must_use]
    pub fn new_vc8000d_1f84(core: DecCore) -> Self {
        let mut sim = Self::new(core);
        sim.profile = SimProfile::Vc8000d1f84;
        sim.apply_1f84_reset_defaults();
        sim
    }

    fn apply_1f84_reset_defaults(&mut self) {
        self.vcmd_regs[0] = EXPECTED_VCMD_VERSION;
        self.vcmd_regs[1] = 0x2019_1224;
        self.vcmd_regs[6..15].fill(0);
        // Tier B vdec_cmd_regs.h reset default: SW_AXI_BREADY[22] = 1, WORK_STATE = IDLE (0).
        self.vcmd_regs[15] = 0x0040_0000 | WorkState::Idle.as_u32();
        // Tier B vdec_cmd_regs.h reset default: SW_MAX_BURST_LEN[23:16] = 16.
        self.vcmd_regs[23] = 0x0010_0000;

        self.vsi_regs.fill(0);
        // Tier A HL-225 DEC0 / Tier B block_vsi_dec_defaults[] exact reset values.
        self.vsi_regs[0] = HL225_DEC0_TIER_A_SYNTHESIS[0];
        self.vsi_regs[2] = HL225_DEC0_TIER_A_SYNTHESIS[1];
        self.vsi_regs[50] = HL225_DEC0_TIER_A_SYNTHESIS[2];
        self.vsi_regs[54] = HL225_DEC0_TIER_A_SYNTHESIS[3];
        self.vsi_regs[56] = HL225_DEC0_TIER_A_SYNTHESIS[4];
        self.vsi_regs[57] = HL225_DEC0_TIER_A_SYNTHESIS[5];
        self.vsi_regs[58] = 0x0000_0010;
        self.vsi_regs[61] = HL225_DEC0_TIER_A_SYNTHESIS[6];
        self.vsi_regs[260] = HL225_DEC0_TIER_A_SYNTHESIS[7];
        self.vsi_regs[309] = HL225_DEC0_TIER_A_SYNTHESIS[8];
        self.vsi_regs[313] = HL225_DEC0_TIER_A_SYNTHESIS[9];
        // Critical Tier A/B reset state: SWREG320.SW_PP_OUT_TILE_E[3] = 1.
        self.vsi_regs[320] = 0x0000_0008;
        self.touched_direct_out = false;
    }

    pub fn add_region(&mut self, region: GuardedRegion) -> Result<usize> {
        let b0 = region.dev_va;
        let b1 = b0
            .checked_add(region.payload_len() as u64)
            .ok_or(Error::BufferOwnership)?;
        if b0 == 0 || region.payload_len() == 0 {
            return Err(Error::BufferOwnership);
        }
        for existing in &self.regions {
            let a0 = existing.dev_va;
            let a1 = a0
                .checked_add(existing.payload_len() as u64)
                .ok_or(Error::BufferOwnership)?;
            if a0 < b1 && b0 < a1 {
                return Err(Error::Aliasing);
            }
        }
        let idx = self.regions.len();
        self.regions.push(region);
        Ok(idx)
    }

    pub fn verify_all_guards(&self) -> Result<()> {
        for r in &self.regions {
            r.verify_guards()?;
        }
        Ok(())
    }

    pub fn basic_setup(&mut self, timeout_cycles: u32) {
        self.vcmd_regs[17] &= !vcmd::IRQ_RESET;
        self.vcmd_regs[18] = vcmd::IRQ_VALID_MASK;
        self.vcmd_regs[19] =
            (timeout_cycles & vcmd::TIMEOUT_CYCLES_MASK) | vcmd::TIMEOUT_ENABLE_BIT;
        self.vcmd_regs[25] = 0xFFFF_FFFF;
    }

    pub fn reset_core(&mut self) {
        self.vcmd_regs[16] = 0;
        self.vcmd_regs[17] = vcmd::IRQ_RESET;
        self.vsi_regs[1] = 0;
        self.vsi_regs[315] = 0;
        if self.profile == SimProfile::Vc8000d1f84 {
            self.apply_1f84_reset_defaults();
            self.vcmd_regs[17] = vcmd::IRQ_RESET;
        } else {
            self.vcmd_regs[15] = WorkState::Idle.as_u32();
            self.touched_direct_out = false;
        }
    }

    fn set_work_state(&mut self, state: WorkState) {
        let hi_bits = if self.profile == SimProfile::Vc8000d1f84 {
            0x0040_0000
        } else {
            0
        };
        self.vcmd_regs[15] = hi_bits | state.as_u32();
    }

    fn dma_source(&self, va: u64, len: usize, immutable: bool) -> Option<&[u8]> {
        let end = va.checked_add(len as u64)?;
        for r in &self.regions {
            if va >= r.dev_va && end <= r.dev_va.checked_add(r.payload_len() as u64)? {
                if immutable && r.writable {
                    return None;
                }
                let off = (va - r.dev_va) as usize;
                return Some(&r.payload()[off..off + len]);
            }
        }
        None
    }

    fn dma_read(&self, va: u64, len: usize) -> Option<&[u8]> {
        self.dma_source(va, len, false)
    }

    fn dma_immutable(&self, va: u64, len: usize) -> Option<&[u8]> {
        self.dma_source(va, len, true)
    }

    fn dma_write_slice(&mut self, va: u64, src: &[u8]) -> bool {
        let Some(end) = va.checked_add(src.len() as u64) else {
            return false;
        };
        for r in &mut self.regions {
            let Some(r_end) = r.dev_va.checked_add(r.payload_len() as u64) else {
                return false;
            };
            if va >= r.dev_va && end <= r_end {
                if !r.writable {
                    return false;
                }
                let off = (va - r.dev_va) as usize;
                r.payload_mut()[off..off + src.len()].copy_from_slice(src);
                return true;
            }
        }
        false
    }

    fn read_reg(&self, addr: u16) -> Result<u32> {
        if !addr.is_multiple_of(4) {
            return Err(Error::CommandBuffer(vcmd::CbError::Alignment));
        }
        if addr < SUB_VSI_DEC {
            let idx = (addr / 4) as usize;
            return self
                .vcmd_regs
                .get(idx)
                .copied()
                .ok_or(Error::CommandBuffer(vcmd::CbError::RegAperture));
        }
        if addr < SUB_VSI_L2C {
            let idx = ((addr - SUB_VSI_DEC) / 4) as usize;
            return self
                .vsi_regs
                .get(idx)
                .copied()
                .ok_or(Error::CommandBuffer(vcmd::CbError::RegAperture));
        }
        if addr < SUB_BRDG_CTRL {
            let idx = ((addr - SUB_VSI_L2C) / 4) as usize;
            return self
                .l2c_regs
                .get(idx)
                .copied()
                .ok_or(Error::CommandBuffer(vcmd::CbError::RegAperture));
        }
        Err(Error::CommandBuffer(vcmd::CbError::RegAperture))
    }

    fn write_reg(&mut self, addr: u16, val: u32) -> Result<()> {
        if !addr.is_multiple_of(4) {
            return Err(Error::CommandBuffer(vcmd::CbError::Alignment));
        }
        if vcmd::reg_is_readonly(addr) {
            return Err(Error::CommandBuffer(vcmd::CbError::ReadOnlyReg));
        }
        if addr < SUB_VSI_DEC {
            let idx = (addr / 4) as usize;
            if idx >= self.vcmd_regs.len() {
                return Err(Error::CommandBuffer(vcmd::CbError::RegAperture));
            }
            if idx == 17 {
                self.vcmd_regs[17] &= !val;
            } else {
                self.vcmd_regs[idx] = val;
            }
            return Ok(());
        }
        if addr < SUB_VSI_L2C {
            let idx = ((addr - SUB_VSI_DEC) / 4) as usize;
            if idx >= self.vsi_regs.len() {
                return Err(Error::CommandBuffer(vcmd::CbError::RegAperture));
            }
            if matches!(idx, 64 | 65 | 98 | 99 | 314) {
                self.touched_direct_out = true;
            }
            self.vsi_regs[idx] = val;
            if idx == 1 && (val & vsi::IRQ_DEC_E) != 0 {
                let mode_raw = (self.vsi_regs[3] >> 27) & 0x1F;
                match DecMode::from_u32(mode_raw) {
                    Ok(DecMode::Jpeg) => {
                        return match self.profile {
                            SimProfile::GenericSimulated => self.exec_jpeg(),
                            SimProfile::Vc8000d1f84 => self.exec_jpeg_1f84(),
                        };
                    }
                    Ok(DecMode::RawPp) => {
                        if self.profile == SimProfile::Vc8000d1f84 {
                            self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_ERROR_INT;
                            return Err(Error::UnsupportedCodec);
                        }
                        return self.exec_raw_pp();
                    }
                    _ => {
                        self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_ERROR_INT;
                        return Err(Error::UnsupportedCodec);
                    }
                }
            }
            return Ok(());
        }
        if addr < SUB_BRDG_CTRL {
            let idx = ((addr - SUB_VSI_L2C) / 4) as usize;
            if idx >= self.l2c_regs.len() {
                return Err(Error::CommandBuffer(vcmd::CbError::RegAperture));
            }
            self.l2c_regs[idx] = val;
            return Ok(());
        }
        Err(Error::CommandBuffer(vcmd::CbError::RegAperture))
    }

    #[allow(clippy::too_many_arguments)]
    fn write_formatted_surface(
        &mut self,
        src: &DecodedYuv444,
        crop: CropRect,
        fmt: PixelFormat,
        y_stride: u32,
        c_stride: u32,
        p0_va: u64,
        p1_va: u64,
        p2_va: u64,
    ) -> Result<()> {
        let (p0, p1, p2) = format_planes(src, crop, fmt, y_stride, c_stride)?;
        if !p0.is_empty() && !self.dma_write_slice(p0_va, &p0) {
            return Err(Error::BufferOwnership);
        }
        if !p1.is_empty() && !self.dma_write_slice(p1_va, &p1) {
            return Err(Error::BufferOwnership);
        }
        if !p2.is_empty() && !self.dma_write_slice(p2_va, &p2) {
            return Err(Error::BufferOwnership);
        }
        Ok(())
    }

    // The reference converter is BT.601 full range, 1:1, without
    // swapping or scaling. Reject other matrices instead of silently
    // returning BT.601 pixels for a different requested color space.
    fn pp0_supported(&self) -> bool {
        let Some(fmt) = self.codec_cfg.pp0_out_fmt else {
            return false;
        };
        let regs = &self.vsi_regs;
        let cfg = 1 | (u32::from(fmt == PixelFormat::Rgb24Planar) << 30);
        if regs[320] != cfg || regs[321..325] != [0; 4] || regs[330] & 0xe000_e000 != 0 {
            return false;
        }
        if matches!(fmt, PixelFormat::Rgb24Packed | PixelFormat::Rgb24Planar) {
            let csc = vsi::CscStandard::Bt601Full.pack_regs();
            return regs[411..415]
                == [
                    csc.swreg411_csc0,
                    csc.swreg412_csc1,
                    csc.swreg413_csc2,
                    csc.swreg414_csc3,
                ];
        }
        true
    }

    fn check_jpeg_program(
        &self,
        info: &crate::dec::jpeg::JpegInfo,
        len: u32,
        strm_start_bit: u32,
    ) -> Result<()> {
        let regs = &self.vsi_regs;
        // Reject build-0x1f84-specific registers under GenericSimulated so the
        // two profiles stay strictly distinct.
        if regs[58] != 0 || regs[265] != 0 || regs[266] != 0 || regs[318] != 0 || regs[319] != 0 {
            return Err(Error::Bitstream);
        }
        let no_direct = regs[3] & (1 << 15) != 0;
        let hw = info.pack_vc8000d_hw_regs(len, strm_start_bit, no_direct)?;
        if no_direct && regs[320] & 1 == 0
            || regs[320] != 0 && !self.pp0_supported()
            || regs[2..9]
                != [
                    hw.swreg2_dev_cfg,
                    hw.swreg3_dec_ctrl0,
                    hw.swreg4_pic_params,
                    hw.swreg5_strm_ctrl,
                    hw.swreg6_stream_len,
                    hw.swreg7_ctrl4,
                    hw.swreg8_dri,
                ]
            || regs[12] != hw.swreg12_sync
            || regs[15] != hw.swreg15_slice_h
            || regs[16..27] != hw.vlc
        {
            return Err(Error::Bitstream);
        }
        let addr = (u64::from(regs[174]) << 32) | u64::from(regs[175]);
        if addr == 0 || addr & 3 != 0 {
            return Err(Error::BufferOwnership);
        }
        if self.legacy_jpeg_256 {
            let matches = self
                .regions
                .iter()
                .any(|r| r.dev_va == addr && !r.writable && r.payload() == [0; 256]);
            return if matches {
                Ok(())
            } else {
                Err(Error::Bitstream)
            };
        }
        let table = self
            .dma_immutable(addr, JPEG_QTABLE_ALIGNED_BYTES)
            .ok_or(Error::BufferOwnership)?;
        let expected = info.pack_vc8000d_qtable_blob()?;
        if table[..expected.len()] != expected {
            return Err(Error::Bitstream);
        }
        Ok(())
    }

    fn exec_jpeg(&mut self) -> Result<()> {
        let strm_base = (u64::from(self.vsi_regs[168]) << 32) | u64::from(self.vsi_regs[169]);
        let strm_len = self.vsi_regs[6];
        let strm_buf_len = self.vsi_regs[258];
        let strm_off = self.vsi_regs[259];
        let strm_start_bit = (self.vsi_regs[5] >> 25) & 0x7F;
        if strm_len == 0
            || strm_buf_len == 0
            || u64::from(strm_off) + u64::from(strm_len) > u64::from(strm_buf_len)
            || strm_start_bit > 120
            || !strm_start_bit.is_multiple_of(8)
        {
            self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_ERROR_INT;
            return Err(Error::Bitstream);
        }
        let Some(aligned_scan_va) = strm_base.checked_add(u64::from(strm_off)) else {
            self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_BUS_INT;
            return Err(Error::BufferOwnership);
        };
        if !aligned_scan_va.is_multiple_of(PILOT_STREAM_ALIGN) {
            self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_ERROR_INT;
            return Err(Error::Bitstream);
        }
        let Some(scan_slice) = self.dma_immutable(aligned_scan_va, strm_len as usize) else {
            self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_BUS_INT;
            return Err(Error::BufferOwnership);
        };
        let scan_window = scan_slice.to_vec();

        // GenericSimulated maps the full JFIF buffer at `strm_base` with
        // `SWREG259 = aligned_scan_off` and `SWREG5.strm_start_bit = (scan_off & 0xF) * 8`.
        // Verify header/register/pointer parity, then decode entropy independently
        // from the programmed hardware registers + packed qtable_base + scan pointer.
        let Some(full_slice) = self.dma_immutable(strm_base, strm_buf_len as usize) else {
            self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_BUS_INT;
            return Err(Error::BufferOwnership);
        };
        let full_bytes = full_slice.to_vec();
        let info = match parse_header(&full_bytes) {
            Ok(i) => i,
            Err(e) => {
                self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_ERROR_INT;
                return Err(e);
            }
        };
        let expected_aligned_off = (info.scan_data_offset as u32) & !0xFu32;
        let expected_start_bit = ((info.scan_data_offset as u32) & 0xFu32) * 8;
        if strm_off != expected_aligned_off
            || strm_start_bit != expected_start_bit
            || strm_off.checked_add(strm_len) != Some(strm_buf_len)
        {
            self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_ERROR_INT;
            return Err(Error::Bitstream);
        }

        // Verify hardware registers and qtable_base DMA mapping. Missing table
        // memory must never silently fall back to the legacy 256B mode.
        if let Err(e) = self.check_jpeg_program(&info, strm_len, strm_start_bit) {
            self.vsi_regs[1] = vsi::IRQ_IRQ
                | if e == Error::BufferOwnership {
                    vsi::IRQ_BUS_INT
                } else {
                    vsi::IRQ_ERROR_INT
                };
            return Err(e);
        }

        let decoded = if self.legacy_jpeg_256 {
            match decode_baseline_jpeg(&full_bytes) {
                Ok(mut d) => {
                    // Report consumed bytes relative to `aligned_scan_va` for uniform SWREG315.
                    d.consumed_bytes = d
                        .consumed_bytes
                        .checked_sub(strm_off as usize)
                        .ok_or(Error::Bitstream)?;
                    d
                }
                Err(e) => {
                    self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_ERROR_INT;
                    return Err(e);
                }
            }
        } else {
            let qtable_va = (u64::from(self.vsi_regs[174]) << 32) | u64::from(self.vsi_regs[175]);
            let Some(qtable_slice) = self.dma_immutable(qtable_va, JPEG_QTABLE_ALIGNED_BYTES)
            else {
                self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_BUS_INT;
                return Err(Error::BufferOwnership);
            };
            let qtable_bytes = qtable_slice.to_vec();
            match decode_from_vc8000d_hw(
                &self.vsi_regs,
                &qtable_bytes,
                &scan_window,
                Some((info.width, info.height)),
                false,
            ) {
                Ok(d) => d,
                Err(e) => {
                    self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_ERROR_INT;
                    return Err(e);
                }
            }
        };

        self.vsi_regs[315] = strm_off + decoded.consumed_bytes as u32;

        // Direct output if sw_dec_out_dis == 0.
        if (self.vsi_regs[3] & (1 << 15)) == 0 {
            let y_va = (u64::from(self.vsi_regs[64]) << 32) | u64::from(self.vsi_regs[65]);
            let c_va = (u64::from(self.vsi_regs[98]) << 32) | u64::from(self.vsi_regs[99]);
            let p2_va = self.codec_cfg.dec_out_plane2_va;
            let y_stride = (self.vsi_regs[314] >> 16) & 0xFFFF;
            let c_stride = self.vsi_regs[314] & 0xFFFF;
            let fmt = self.codec_cfg.dec_out_fmt.unwrap_or(
                if decoded.sampling == vsi::JpegSampling::Yuv400 {
                    PixelFormat::Gray8
                } else {
                    PixelFormat::Nv12
                },
            );
            let crop = CropRect {
                start_x: 0,
                start_y: 0,
                width: decoded.width,
                height: decoded.height,
            };
            if let Err(e) = self
                .write_formatted_surface(&decoded, crop, fmt, y_stride, c_stride, y_va, c_va, p2_va)
            {
                self.vsi_regs[1] = vsi::IRQ_IRQ
                    | if e == Error::BufferOwnership {
                        vsi::IRQ_BUS_INT
                    } else {
                        vsi::IRQ_ERROR_INT
                    };
                return Err(e);
            }
        }

        // PP0 output if SWREG320.sw_pp_out_e == 1.
        if (self.vsi_regs[320] & 1) != 0 {
            let crop = CropRect {
                start_x: (self.vsi_regs[330] >> 16) & 0x1FFF,
                start_y: self.vsi_regs[330] & 0x1FFF,
                width: (self.vsi_regs[331] >> 16) & 0xFFFF,
                height: self.vsi_regs[331] & 0xFFFF,
            };
            let out_w = (self.vsi_regs[332] >> 16) & 0xFFFF;
            let out_h = self.vsi_regs[332] & 0xFFFF;
            let Some(fmt) = self.codec_cfg.pp0_out_fmt else {
                self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_ERROR_INT;
                return Err(Error::Surface);
            };
            if crop.width != out_w || crop.height != out_h {
                self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_ERROR_INT;
                return Err(Error::Surface);
            }
            let y_stride = (self.vsi_regs[329] >> 16) & 0xFFFF;
            let c_stride = self.vsi_regs[329] & 0xFFFF;
            let p0_va = (u64::from(self.vsi_regs[325]) << 32) | u64::from(self.vsi_regs[326]);
            let p1_va = (u64::from(self.vsi_regs[327]) << 32) | u64::from(self.vsi_regs[328]);
            let mut p2_va = (u64::from(self.vsi_regs[333]) << 32) | u64::from(self.vsi_regs[334]);
            if p2_va == 0 {
                p2_va = self.codec_cfg.pp0_out_plane2_va;
            }
            if let Err(e) = self.write_formatted_surface(
                &decoded, crop, fmt, y_stride, c_stride, p0_va, p1_va, p2_va,
            ) {
                self.vsi_regs[1] = vsi::IRQ_IRQ
                    | if e == Error::BufferOwnership {
                        vsi::IRQ_BUS_INT
                    } else {
                        vsi::IRQ_ERROR_INT
                    };
                return Err(e);
            }
        }

        self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_RDY_INT;
        Ok(())
    }

    /// Hardware-faithful VC8000D build `0x1f84` PP0-only monochrome JPEG decode.
    ///
    /// Reads **zero** JPEG header bytes: decodes exclusively from `SWREG2..26`,
    /// `qtable_base` (`SWREG174/175`), and the 16B-aligned scan pointer
    /// (`SWREG168/169`, `SWREG259 == 0`, `SWREG5.strm_start_bit`).
    fn exec_jpeg_1f84(&mut self) -> Result<()> {
        let regs = &self.vsi_regs;
        // Direct output registers are forbidden on build 0x1f84 PP0-only mode.
        if self.touched_direct_out || (regs[3] & (1 << 15)) == 0 {
            self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_ERROR_INT;
            return Err(Error::Bitstream);
        }
        // Validate build-0x1f84 AXI/timeout/PP0/PP1 control registers strictly.
        let exp_pp0_fmt = u32::from(PILOT_PP0_FMT_MONOCHROME_8B) << 18;
        if regs[58] != PILOT_SWREG58_DEFAULT
            || regs[60] != 0
            || regs[265] != PILOT_SWREG265_DEFAULT
            || regs[266] != PILOT_SWREG266_BYPASS_SHAPER
            || regs[318] != PILOT_TIMEOUT_OVERRIDE_WORD
            || regs[319] != PILOT_TIMEOUT_OVERRIDE_WORD
            || regs[320] != 0x0000_0001
            || regs[321] != 0
            || regs[322] != exp_pp0_fmt
            || regs[323] != 0
            || regs[324] != 0
            || regs[327] != 0
            || regs[328] != 0
            || regs[333] != 0
            || regs[334] != 0
            || regs[342] != 0
            || (regs[330] & 0xE000_E000) != 0
        {
            self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_ERROR_INT;
            return Err(Error::Bitstream);
        }
        // Build 0x1f84 JPEG minimum geometry floor (48x48).
        let coded_w = ((regs[4] >> 19) & 0x1FFF) * 8;
        let coded_h = ((regs[4] >> 6) & 0x1FFF) * 8;
        if coded_w < VC8000D_JPEG_MIN_WIDTH || coded_h < VC8000D_JPEG_MIN_HEIGHT {
            self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_ERROR_INT;
            return Err(Error::Bitstream);
        }
        // Strict scan-only pointer contract: SWREG259 == 0, SWREG6 == SWREG258,
        // SWREG168/169 16-byte aligned.
        let strm_base = (u64::from(regs[168]) << 32) | u64::from(regs[169]);
        let strm_len = regs[6];
        let strm_buf_len = regs[258];
        let strm_off = regs[259];
        if strm_len == 0
            || strm_buf_len != strm_len
            || strm_off != 0
            || strm_base == 0
            || !strm_base.is_multiple_of(PILOT_STREAM_ALIGN)
        {
            self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_ERROR_INT;
            return Err(Error::Bitstream);
        }
        // 64-byte aligned, immutable qtable_base DMA buffer (544B with zero tail [412..544)).
        let qtable_va = (u64::from(regs[174]) << 32) | u64::from(regs[175]);
        if qtable_va == 0 || !qtable_va.is_multiple_of(PILOT_QTABLE_ALIGN) {
            self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_BUS_INT;
            return Err(Error::BufferOwnership);
        }
        let Some(qtable_slice) = self.dma_immutable(qtable_va, PILOT_QTABLE_BUFFER_BYTES as usize)
        else {
            self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_BUS_INT;
            return Err(Error::BufferOwnership);
        };
        if qtable_slice[JPEG_QTABLE_1COMP_BYTES..]
            .iter()
            .any(|&b| b != 0)
        {
            self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_ERROR_INT;
            return Err(Error::Bitstream);
        }
        let qtable_bytes = qtable_slice.to_vec();

        let Some(scan_slice) = self.dma_immutable(strm_base, strm_len as usize) else {
            self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_BUS_INT;
            return Err(Error::BufferOwnership);
        };
        let scan_window = scan_slice.to_vec();

        let decoded =
            match decode_from_vc8000d_hw(&self.vsi_regs, &qtable_bytes, &scan_window, None, true) {
                Ok(d) => d,
                Err(e) => {
                    self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_ERROR_INT;
                    return Err(e);
                }
            };
        if decoded.sampling != vsi::JpegSampling::Yuv400 {
            self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_ERROR_INT;
            return Err(Error::UnsupportedCodec);
        }

        // PP0 monochrome 8-bit raster output (`SWREG320 = 0x1`, `SWREG322 = 4<<18`, `c_stride == 0`).
        let crop = CropRect {
            start_x: (self.vsi_regs[330] >> 16) & 0x1FFF,
            start_y: self.vsi_regs[330] & 0x1FFF,
            width: (self.vsi_regs[331] >> 16) & 0xFFFF,
            height: self.vsi_regs[331] & 0xFFFF,
        };
        let out_w = (self.vsi_regs[332] >> 16) & 0xFFFF;
        let out_h = self.vsi_regs[332] & 0xFFFF;
        let y_stride = (self.vsi_regs[329] >> 16) & 0xFFFF;
        let c_stride = self.vsi_regs[329] & 0xFFFF;
        let out_y_va = (u64::from(self.vsi_regs[325]) << 32) | u64::from(self.vsi_regs[326]);
        if crop.width != out_w
            || crop.height != out_h
            || c_stride != 0
            || y_stride < out_w
            || !y_stride.is_multiple_of(16)
            || out_y_va == 0
            || !out_y_va.is_multiple_of(16)
        {
            self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_ERROR_INT;
            return Err(Error::Surface);
        }
        if let Err(e) = crop.validate_within(decoded.width, decoded.height) {
            let _ = e;
            self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_ERROR_INT;
            return Err(Error::Surface);
        }
        // Write active Y rows `[0..out_w)` without touching inter-row guard tails `[out_w..y_stride)`.
        let sw = decoded.width as usize;
        let cx = crop.start_x as usize;
        let cy = crop.start_y as usize;
        let ow = out_w as usize;
        let oh = out_h as usize;
        let ys = y_stride as usize;
        for row in 0..oh {
            let Some(row_va) = out_y_va.checked_add((row * ys) as u64) else {
                self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_BUS_INT;
                return Err(Error::BufferOwnership);
            };
            let src_start = (cy + row) * sw + cx;
            if !self.dma_write_slice(row_va, &decoded.y[src_start..src_start + ow]) {
                self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_BUS_INT;
                return Err(Error::BufferOwnership);
            }
        }

        // Update hardware post-decode status registers matching VC8000D 0x1f84.
        let end_va = strm_base.wrapping_add(decoded.consumed_bytes as u64);
        self.vsi_regs[168] = (end_va >> 32) as u32;
        self.vsi_regs[169] = end_va as u32;
        self.vsi_regs[62] = ((coded_h / 8) << 16) | (coded_w / 8);
        self.vsi_regs[63] = 0x0000_1200;
        self.vsi_regs[315] = decoded.consumed_bytes as u32;
        self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_RDY_INT;
        Ok(())
    }

    fn exec_raw_pp(&mut self) -> Result<()> {
        if !self.pp0_supported()
            || self.vsi_regs[3] != vsi::pack_swreg3(DecMode::RawPp, false, false, true, true)
            || self.vsi_regs[4] & 0x3f != 0
        {
            self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_ERROR_INT;
            return Err(Error::Surface);
        }
        let src_w = ((self.vsi_regs[4] >> 19) & 0x1FFF) * 8;
        let src_h = ((self.vsi_regs[4] >> 6) & 0x1FFF) * 8;
        let in_y_stride = (self.vsi_regs[337] >> 16) & 0xFFFF;
        let in_c_stride = self.vsi_regs[337] & 0xFFFF;
        let in_p0_va = (u64::from(self.vsi_regs[338]) << 32) | u64::from(self.vsi_regs[339]);
        let in_p1_va = (u64::from(self.vsi_regs[340]) << 32) | u64::from(self.vsi_regs[341]);
        let in_p2_va = self.codec_cfg.pp0_in_plane2_va;
        let Some(in_fmt) = self.codec_cfg.pp0_in_fmt else {
            return Err(Error::Surface);
        };
        let Some(out_fmt) = self.codec_cfg.pp0_out_fmt else {
            return Err(Error::Surface);
        };

        if src_w == 0 || src_h == 0 || src_w > 4096 || src_h > 4096 {
            self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_ERROR_INT;
            return Err(Error::Surface);
        }
        let pixels = (src_w as usize)
            .checked_mul(src_h as usize)
            .ok_or(Error::Surface)?;
        let mut y_full = vec![0u8; pixels];
        let mut u_full = vec![128u8; pixels];
        let mut v_full = vec![128u8; pixels];

        match in_fmt {
            PixelFormat::Nv12 => {
                if in_y_stride < src_w || in_c_stride < src_w {
                    self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_ERROR_INT;
                    return Err(Error::Surface);
                }
                let y_len = (in_y_stride as usize)
                    .checked_mul(src_h as usize)
                    .ok_or(Error::Surface)?;
                let uv_len = (in_c_stride as usize)
                    .checked_mul(src_h as usize / 2)
                    .ok_or(Error::Surface)?;
                let sy = self
                    .dma_read(in_p0_va, y_len)
                    .ok_or(Error::BufferOwnership)?
                    .to_vec();
                let suv = self
                    .dma_read(in_p1_va, uv_len)
                    .ok_or(Error::BufferOwnership)?
                    .to_vec();
                for y in 0..src_h as usize {
                    y_full[y * src_w as usize..(y + 1) * src_w as usize].copy_from_slice(
                        &sy[y * in_y_stride as usize..y * in_y_stride as usize + src_w as usize],
                    );
                    for x in 0..src_w as usize {
                        u_full[y * src_w as usize + x] =
                            suv[(y / 2) * in_c_stride as usize + (x & !1)];
                        v_full[y * src_w as usize + x] =
                            suv[(y / 2) * in_c_stride as usize + (x & !1) + 1];
                    }
                }
            }
            PixelFormat::Yuv444p => {
                if in_y_stride < src_w || in_c_stride < src_w {
                    self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_ERROR_INT;
                    return Err(Error::Surface);
                }
                let y_len = (in_y_stride as usize)
                    .checked_mul(src_h as usize)
                    .ok_or(Error::Surface)?;
                let c_len = (in_c_stride as usize)
                    .checked_mul(src_h as usize)
                    .ok_or(Error::Surface)?;
                let sy = self
                    .dma_read(in_p0_va, y_len)
                    .ok_or(Error::BufferOwnership)?
                    .to_vec();
                let su = self
                    .dma_read(in_p1_va, c_len)
                    .ok_or(Error::BufferOwnership)?
                    .to_vec();
                let sv = self
                    .dma_read(in_p2_va, c_len)
                    .ok_or(Error::BufferOwnership)?
                    .to_vec();
                for y in 0..src_h as usize {
                    let dst = y * src_w as usize;
                    y_full[dst..dst + src_w as usize].copy_from_slice(
                        &sy[y * in_y_stride as usize..y * in_y_stride as usize + src_w as usize],
                    );
                    u_full[dst..dst + src_w as usize].copy_from_slice(
                        &su[y * in_c_stride as usize..y * in_c_stride as usize + src_w as usize],
                    );
                    v_full[dst..dst + src_w as usize].copy_from_slice(
                        &sv[y * in_c_stride as usize..y * in_c_stride as usize + src_w as usize],
                    );
                }
            }
            PixelFormat::Gray8 => {
                if in_y_stride < src_w {
                    self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_ERROR_INT;
                    return Err(Error::Surface);
                }
                let y_len = (in_y_stride as usize)
                    .checked_mul(src_h as usize)
                    .ok_or(Error::Surface)?;
                let sy = self
                    .dma_read(in_p0_va, y_len)
                    .ok_or(Error::BufferOwnership)?
                    .to_vec();
                for y in 0..src_h as usize {
                    y_full[y * src_w as usize..(y + 1) * src_w as usize].copy_from_slice(
                        &sy[y * in_y_stride as usize..y * in_y_stride as usize + src_w as usize],
                    );
                }
            }
            _ => return Err(Error::UnsupportedCodec),
        }

        let src = DecodedYuv444 {
            width: src_w,
            height: src_h,
            sampling: vsi::JpegSampling::Yuv444,
            y: y_full,
            u: u_full,
            v: v_full,
            consumed_bytes: 0,
        };
        let crop = CropRect {
            start_x: (self.vsi_regs[330] >> 16) & 0x1FFF,
            start_y: self.vsi_regs[330] & 0x1FFF,
            width: (self.vsi_regs[331] >> 16) & 0xFFFF,
            height: self.vsi_regs[331] & 0xFFFF,
        };
        let out_w = (self.vsi_regs[332] >> 16) & 0xFFFF;
        let out_h = self.vsi_regs[332] & 0xFFFF;
        if crop.width != out_w || crop.height != out_h {
            self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_ERROR_INT;
            return Err(Error::Surface);
        }
        let y_stride = (self.vsi_regs[329] >> 16) & 0xFFFF;
        let c_stride = self.vsi_regs[329] & 0xFFFF;
        let p0_va = (u64::from(self.vsi_regs[325]) << 32) | u64::from(self.vsi_regs[326]);
        let p1_va = (u64::from(self.vsi_regs[327]) << 32) | u64::from(self.vsi_regs[328]);
        let mut p2_va = (u64::from(self.vsi_regs[333]) << 32) | u64::from(self.vsi_regs[334]);
        if p2_va == 0 {
            p2_va = self.codec_cfg.pp0_out_plane2_va;
        }
        self.write_formatted_surface(&src, crop, out_fmt, y_stride, c_stride, p0_va, p1_va, p2_va)?;
        self.vsi_regs[1] = vsi::IRQ_IRQ | vsi::IRQ_RDY_INT;
        Ok(())
    }

    // All VcmdPlan builders emit exactly two adjacent CBs, with the
    // second aligned and the first JMP being the only link. Validate
    // both before issuing any simulated write, including the SOB echo.
    fn check_linked_pair(plan: &VcmdPlan) -> Result<()> {
        let first = plan.first_cb_bytes as usize;
        if first == 0
            || first > u16::MAX as usize * 8
            || first > plan.cb_bytes.len()
            || plan.rdy_cmdbuf_count != 2
            || plan.expected_cb_id != 1
            || !plan.cb_dev_va.is_multiple_of(CB_ALIGN)
        {
            return Err(Error::Completion);
        }
        let offset = first.next_multiple_of(CB_ALIGN as usize);
        let tail = plan.cb_bytes.get(offset..).ok_or(Error::BufferOwnership)?;
        let head =
            vcmd::validate_cb(&plan.cb_bytes[..first], false).map_err(Error::CommandBuffer)?;
        let last = vcmd::validate_cb(tail, false).map_err(Error::CommandBuffer)?;
        if !head.terminal_jmp_rdy
            || head.terminal_jmp_ie
            || head.terminal_jmp_id != 1
            || plan.cb_dev_va.checked_add(offset as u64) != Some(head.terminal_jmp_addr)
            || usize::from(head.terminal_jmp_qwords) * 8 != tail.len()
            || plan.cb_bytes[first..offset].iter().any(|&b| b != 0)
            || last.terminal_jmp_rdy
            || !last.terminal_jmp_ie
            || last.terminal_jmp_id != 2
        {
            return Err(Error::Completion);
        }
        Ok(())
    }

    /// Execute a validated [`VcmdPlan`] end-to-end and run loss-free completion
    /// plus guard-band checks.
    pub fn execute_plan(&mut self, plan: &VcmdPlan) -> Result<CompletionReport> {
        if plan.core != self.core {
            return Err(Error::Topology);
        }
        // Tie the supplied plan to the mapped bytes and invalidate both
        // DMA receipts on every run, including a replay after success.
        Self::check_linked_pair(plan)?;
        if plan.status_dump_bytes != VcmdPlan::MIN_STATUS_DUMP_BYTES
            || plan.vsi_status_dump_va.is_some() != plan.expect_vsi_ready
            || self.dma_immutable(plan.cb_dev_va, plan.cb_bytes.len()) != Some(&plan.cb_bytes)
            || !self.dma_write_slice(
                plan.status_dump_va,
                &STATUS_POISON_U32
                    .to_le_bytes()
                    .repeat(vcmd::OPERATIONAL_REGS as usize),
            )
            || plan
                .vsi_status_dump_va
                .is_some_and(|va| !self.dma_write_slice(va, &[0; 8]))
        {
            return Err(Error::BufferOwnership);
        }
        self.basic_setup(g2cf_proto::dec::DEFAULT_TIMEOUT_CYCLES);
        self.reset_core();
        self.basic_setup(g2cf_proto::dec::DEFAULT_TIMEOUT_CYCLES);

        // Launch registers (`hltests_start_tc`).
        self.vcmd_regs[20] = plan.cb_dev_va as u32;
        self.vcmd_regs[21] = (plan.cb_dev_va >> 32) as u32;
        self.vcmd_regs[22] = plan.first_cb_bytes / 8;
        self.vcmd_regs[26] = 0;
        self.vcmd_regs[24] = plan.rdy_cmdbuf_count;
        self.vcmd_regs[3] = 0;
        self.vcmd_regs[16] = vcmd::CTRL_START_TRIGGER;

        let result = self.run_engine();
        self.verify_all_guards()?;
        result?;
        if self.vcmd_regs[3] != plan.rdy_cmdbuf_count
            || self.vcmd_regs[24] != plan.rdy_cmdbuf_count
            || self.vcmd_regs[26] != plan.expected_cb_id
            || self.vcmd_regs[17] != vcmd::IRQ_JMP
        {
            return Err(Error::Completion);
        }

        let status_dump = self
            .dma_read(plan.status_dump_va, plan.status_dump_bytes as usize)
            .ok_or(Error::BufferOwnership)?
            .to_vec();
        let vsi_dump = match plan.vsi_status_dump_va {
            Some(va) => Some(self.dma_read(va, 8).ok_or(Error::BufferOwnership)?.to_vec()),
            None => None,
        };
        if read_u32_le(&status_dump, 0) != self.vcmd_regs[0]
            || vsi_dump.as_ref().is_some_and(|dump| {
                read_u32_le(dump, 0) != (vsi::IRQ_IRQ | vsi::IRQ_RDY_INT)
                    || read_u32_le(dump, 4) != self.vsi_regs[315]
            })
        {
            return Err(Error::Completion);
        }
        plan.verify_completion(
            &status_dump,
            vsi_dump.as_deref(),
            self.vcmd_regs[15],
            self.vcmd_regs[17],
            self.brdg_cause_intr,
        )
    }

    /// Snapshot the VCMD retirement register set (`SWREG0/3/6..17/24/26`) for
    /// [`verify_pilot_execution`](crate::dec::pilot::verify_pilot_execution).
    #[must_use]
    pub const fn pilot_retirement(&self) -> PilotVcmdRetirement {
        PilotVcmdRetirement {
            swreg0_version: self.vcmd_regs[0],
            swreg3_exe_count: self.vcmd_regs[3],
            swreg6_ar_len: self.vcmd_regs[6],
            swreg7_r_beats: self.vcmd_regs[7],
            swreg8_ar: self.vcmd_regs[8],
            swreg9_rlast: self.vcmd_regs[9],
            swreg10_aw_len: self.vcmd_regs[10],
            swreg11_w_beats: self.vcmd_regs[11],
            swreg12_aw: self.vcmd_regs[12],
            swreg13_wlast: self.vcmd_regs[13],
            swreg14_b: self.vcmd_regs[14],
            swreg15_axi_status: self.vcmd_regs[15],
            swreg16_control: self.vcmd_regs[16],
            swreg17_irq_status: self.vcmd_regs[17],
            swreg24_rdy_count: self.vcmd_regs[24],
            swreg26_exe_id: self.vcmd_regs[26],
        }
    }

    /// Execute a validated [`PilotPlan`] end-to-end on a [`SimProfile::Vc8000d1f84`]
    /// simulator. Only the entropy-coded scan and EOI are copied from the
    /// JPEG. Poison replaces any header bytes before the scan in the first
    /// aligned fetch. Both IRQ modes use the same checks as
    /// [`verify_pilot_execution`](crate::dec::pilot::verify_pilot_execution).
    pub fn execute_pilot_plan(
        &mut self,
        plan: &PilotPlan,
        fixture: &PilotFixture,
        auto_clear_normal_irq: bool,
    ) -> std::result::Result<PilotVerifyReport, PilotError> {
        if self.profile != SimProfile::Vc8000d1f84 {
            return Err(PilotError::WireAudit(
                "PilotPlan requires SimProfile::Vc8000d1f84",
            ));
        }
        if plan.core != self.core {
            return Err(PilotError::Dec(Error::Topology));
        }
        let audited = AuditedPilot::new(plan, fixture)?;

        let mut cb_host = vec![0u8; PILOT_CB_BUFFER_BYTES as usize];
        let mut vcmd_status_host = vec![0u8; PILOT_VCMD_STATUS_BYTES as usize];
        let mut vsi_status_host = vec![0u8; PILOT_VSI_STATUS_BYTES as usize];
        let mut out_y_host = vec![0u8; PILOT_Y_BUFFER_BYTES as usize];
        prepare_guarded_pilot_buffers(
            plan,
            &mut cb_host,
            &mut vcmd_status_host,
            &mut vsi_status_host,
            &mut out_y_host,
        )?;

        // The audit independently derived the aligned base, byte offset and
        // stream length from the JPEG. Do not copy the tail of the SOS header.
        let skip = (plan.regs.strm_start_bit / 8) as usize;
        let scan = &fixture.jpeg_bytes[fixture.parsed.scan_data_offset..];
        let length = plan.regs.aligned_stream_len as usize;
        if length.checked_sub(skip) != Some(scan.len()) {
            return Err(PilotError::BufferLayout(
                "aligned scan length mismatch against fixture JPEG",
            ));
        }

        self.regions.clear();
        self.auto_clear_normal_irq = auto_clear_normal_irq;

        let mut cb_reg = GuardedRegion::new(plan.buffers.cb_span.dev_va, cb_host.len(), 64, false);
        cb_reg.payload_mut().copy_from_slice(&cb_host);
        let mut st_reg = GuardedRegion::new(
            plan.buffers.vcmd_status_span.dev_va,
            vcmd_status_host.len(),
            64,
            true,
        );
        st_reg.payload_mut().copy_from_slice(&vcmd_status_host);
        let mut vsi_reg = GuardedRegion::new(
            plan.buffers.vsi_status_span.dev_va,
            vsi_status_host.len(),
            64,
            true,
        );
        vsi_reg.payload_mut().copy_from_slice(&vsi_status_host);
        let mut scan_reg = GuardedRegion::new(plan.regs.aligned_scan_base_va, length, 64, false);
        let (prefix, encoded) = scan_reg.payload_mut().split_at_mut(skip);
        prefix.fill(0xa5);
        encoded.copy_from_slice(scan);
        let mut qtbl_reg = GuardedRegion::new(
            plan.buffers.qtable_span.dev_va,
            fixture.qtable_dma.len(),
            64,
            false,
        );
        qtbl_reg.payload_mut().copy_from_slice(&fixture.qtable_dma);
        let mut out_y_reg =
            GuardedRegion::new(plan.buffers.out_y_span.dev_va, out_y_host.len(), 64, true);
        out_y_reg.payload_mut().copy_from_slice(&out_y_host);

        let cb_idx = self.add_region(cb_reg)?;
        let st_idx = self.add_region(st_reg)?;
        let vsi_idx = self.add_region(vsi_reg)?;
        self.add_region(scan_reg)?;
        self.add_region(qtbl_reg)?;
        let out_y_idx = self.add_region(out_y_reg)?;

        self.basic_setup(g2cf_proto::dec::DEFAULT_TIMEOUT_CYCLES);
        self.reset_core();
        self.basic_setup(g2cf_proto::dec::DEFAULT_TIMEOUT_CYCLES);

        self.vcmd_regs[20] = plan.buffers.cb_span.dev_va as u32;
        self.vcmd_regs[21] = (plan.buffers.cb_span.dev_va >> 32) as u32;
        self.vcmd_regs[22] = plan.first_cb_bytes / 8;
        self.vcmd_regs[26] = 0;
        self.vcmd_regs[24] = plan.rdy_cmdbuf_count;
        self.vcmd_regs[3] = 0;
        self.vcmd_regs[16] = vcmd::CTRL_START_TRIGGER;

        self.run_engine()?;
        self.verify_all_guards()?;

        // VSI SWREG1 must have been cleared back to 0 by the post-RREG WREG.
        if self.vsi_regs[1] != 0 {
            return Err(PilotError::Retirement(
                "VSI SWREG1 was not cleared to 0 before retirement",
            ));
        }

        let retirement = self.pilot_retirement();
        verify_audited_pilot(
            audited,
            retirement,
            self.regions[cb_idx].payload(),
            self.regions[st_idx].payload(),
            self.regions[vsi_idx].payload(),
            self.regions[out_y_idx].payload(),
            0,
        )
    }

    /// Run VCMD fetch/execute loop starting from programmed `SWREG20..26` & `SWREG16`.
    pub fn run_engine(&mut self) -> Result<()> {
        if (self.vcmd_regs[16] & vcmd::CTRL_START_TRIGGER) == 0 {
            return Err(Error::Completion);
        }
        self.steps_executed = 0;
        self.set_work_state(WorkState::Work);
        self.vcmd_regs[17] = 0;

        match self.inject_fault {
            InjectFault::VcmdBusErr => {
                self.vcmd_regs[17] |= vcmd::IRQ_BUSERR;
                self.abnormal_irq_count += 1;
                return Err(Error::Fault(vcmd::IRQ_BUSERR));
            }
            InjectFault::VcmdTimeout => {
                self.vcmd_regs[17] |= vcmd::IRQ_TIMEOUT;
                self.abnormal_irq_count += 1;
                return Err(Error::Fault(vcmd::IRQ_TIMEOUT));
            }
            InjectFault::VcmdAbort => {
                self.vcmd_regs[17] |= vcmd::IRQ_ABORT;
                self.abnormal_irq_count += 1;
                return Err(Error::Fault(vcmd::IRQ_ABORT));
            }
            InjectFault::BrdgHbwWrViol => {
                self.brdg_cause_intr |= 1 << 17; // hbw_axi_wr_viol_sei
                self.vcmd_regs[17] |= vcmd::IRQ_BUSERR;
                self.abnormal_irq_count += 1;
                return Err(Error::Fault(vcmd::IRQ_BUSERR));
            }
            InjectFault::None | InjectFault::SkipStatusDump => {}
        }

        let mut cur_va = (u64::from(self.vcmd_regs[21]) << 32) | u64::from(self.vcmd_regs[20]);
        let mut cur_bytes = ((self.vcmd_regs[22] & 0xFFFF) as usize) * 8;
        let mut hops = 0u32;

        loop {
            hops += 1;
            if hops > 64 {
                self.vcmd_regs[17] |= vcmd::IRQ_TIMEOUT;
                self.abnormal_irq_count += 1;
                return Err(Error::Fault(vcmd::IRQ_TIMEOUT));
            }
            if !cur_va.is_multiple_of(CB_ALIGN) || cur_bytes == 0 {
                self.vcmd_regs[17] |= vcmd::IRQ_BUSERR;
                self.abnormal_irq_count += 1;
                return Err(Error::BufferOwnership);
            }
            let Some(cb) = self.dma_immutable(cur_va, cur_bytes).map(<[u8]>::to_vec) else {
                self.vcmd_regs[17] |= vcmd::IRQ_BUSERR;
                self.abnormal_irq_count += 1;
                return Err(Error::BufferOwnership);
            };
            // Account balanced VCMD AXI read beats/burst for CB fetch.
            let ar_beats = (cur_bytes / 8) as u32;
            self.vcmd_regs[6] = self.vcmd_regs[6].wrapping_add(ar_beats);
            self.vcmd_regs[7] = self.vcmd_regs[7].wrapping_add(ar_beats);
            self.vcmd_regs[8] = self.vcmd_regs[8].wrapping_add(1);
            self.vcmd_regs[9] = self.vcmd_regs[9].wrapping_add(1);

            let summary = vcmd::validate_cb(&cb, false).map_err(|e| {
                self.vcmd_regs[17] |= vcmd::IRQ_CMDERR;
                self.abnormal_irq_count += 1;
                Error::CommandBuffer(e)
            })?;
            if hops > self.vcmd_regs[24] || summary.terminal_jmp_rdy != (hops < self.vcmd_regs[24])
            {
                self.vcmd_regs[17] |= vcmd::IRQ_CMDERR;
                self.abnormal_irq_count += 1;
                return Err(Error::Completion);
            }
            let mut off = 0usize;
            let mut jumped = false;

            while off < cur_bytes {
                self.steps_executed += 1;
                if self.steps_executed > self.step_budget {
                    self.vcmd_regs[17] |= vcmd::IRQ_TIMEOUT;
                    self.abnormal_irq_count += 1;
                    return Err(Error::Fault(vcmd::IRQ_TIMEOUT));
                }
                let hdr = read_u32_le(&cb, off);
                let op_raw = (hdr & vcmd::OPCODE_MASK) >> vcmd::OPCODE_SHIFT;
                self.vcmd_regs[4] = hdr;
                self.vcmd_regs[5] = if off + 4 < cur_bytes {
                    read_u32_le(&cb, off + 4)
                } else {
                    0
                };
                let Ok(op) = Opcode::from_u32(op_raw) else {
                    self.vcmd_regs[17] |= vcmd::IRQ_CMDERR;
                    self.abnormal_irq_count += 1;
                    return Err(Error::CommandBuffer(vcmd::CbError::UnknownOpcode));
                };

                match op {
                    Opcode::Nop => {
                        if (hdr & !vcmd::OPCODE_MASK) != 0 || read_u32_le(&cb, off + 4) != 0 {
                            self.vcmd_regs[17] |= vcmd::IRQ_CMDERR;
                            return Err(Error::CommandBuffer(vcmd::CbError::ReservedBits));
                        }
                        off += 8;
                    }
                    Opcode::End => {
                        self.vcmd_regs[15] = WorkState::Idle.as_u32();
                        self.vcmd_regs[17] |= vcmd::IRQ_ENDCMD;
                        self.abnormal_irq_count += 1;
                        return Err(Error::CommandBuffer(vcmd::CbError::EndInLinked));
                    }
                    Opcode::Wreg => {
                        let reg = (hdr & vcmd::REG_ADDR_MASK) as u16;
                        let raw_len = (hdr & vcmd::LENGTH_MASK) >> vcmd::LENGTH_SHIFT;
                        let count = if raw_len == 0 { 1024 } else { raw_len };
                        let fix = (hdr & vcmd::FIX_BIT) != 0;
                        let pkt_bytes = vcmd::wreg_packet_bytes(count)
                            .ok_or(Error::CommandBuffer(vcmd::CbError::Bounds))?;
                        if pkt_bytes > cur_bytes - off {
                            self.vcmd_regs[17] |= vcmd::IRQ_CMDERR;
                            return Err(Error::CommandBuffer(vcmd::CbError::Truncated));
                        }
                        if count.is_multiple_of(2)
                            && read_u32_le(&cb, off + (count as usize + 1) * 4) != 0
                        {
                            self.vcmd_regs[17] |= vcmd::IRQ_CMDERR;
                            return Err(Error::CommandBuffer(vcmd::CbError::ReservedBits));
                        }
                        if let Err(e) = vcmd::validate_reg_range(reg, count, fix, true) {
                            self.vcmd_regs[17] |= vcmd::IRQ_CMDERR;
                            self.abnormal_irq_count += 1;
                            return Err(Error::CommandBuffer(e));
                        }
                        for i in 0..count {
                            let dst_reg = if fix {
                                reg
                            } else {
                                reg.wrapping_add((i * 4) as u16)
                            };
                            let val = read_u32_le(&cb, off + (i as usize + 1) * 4);
                            if let Err(e) = self.write_reg(dst_reg, val) {
                                if e == Error::BufferOwnership {
                                    self.vcmd_regs[17] |= vcmd::IRQ_BUSERR;
                                } else if matches!(e, Error::CommandBuffer(_)) {
                                    self.vcmd_regs[17] |= vcmd::IRQ_CMDERR;
                                }
                                self.abnormal_irq_count += 1;
                                return Err(e);
                            }
                        }
                        off += pkt_bytes;
                    }
                    Opcode::Rreg => {
                        if 16 > cur_bytes - off {
                            self.vcmd_regs[17] |= vcmd::IRQ_CMDERR;
                            return Err(Error::CommandBuffer(vcmd::CbError::Truncated));
                        }
                        if read_u32_le(&cb, off + 12) != 0 {
                            self.vcmd_regs[17] |= vcmd::IRQ_CMDERR;
                            return Err(Error::CommandBuffer(vcmd::CbError::ReservedBits));
                        }
                        let reg = (hdr & vcmd::REG_ADDR_MASK) as u16;
                        let raw_len = (hdr & vcmd::LENGTH_MASK) >> vcmd::LENGTH_SHIFT;
                        let count = if raw_len == 0 { 1024 } else { raw_len };
                        let fix = (hdr & vcmd::FIX_BIT) != 0;
                        let dst_va = u64::from(read_u32_le(&cb, off + 4))
                            | (u64::from(read_u32_le(&cb, off + 8)) << 32);

                        if let Err(e) = vcmd::validate_reg_range(reg, count, fix, false) {
                            self.vcmd_regs[17] |= vcmd::IRQ_CMDERR;
                            self.abnormal_irq_count += 1;
                            return Err(Error::CommandBuffer(e));
                        }

                        if self.inject_fault == InjectFault::SkipStatusDump && reg == 0 {
                            off += 16;
                            continue;
                        }

                        if self.sob_base_va != 0
                            && dst_va >= self.sob_base_va
                            && dst_va - self.sob_base_va < (self.sobs.len() as u64) * 4
                        {
                            if count != 4
                                || !fix
                                || !dst_va.is_multiple_of(LBW_ALIGN)
                                || !self.sob_base_va.is_multiple_of(LBW_ALIGN)
                            {
                                self.vcmd_regs[17] |= vcmd::IRQ_BUSERR;
                                self.abnormal_irq_count += 1;
                                return Err(Error::CommandBuffer(vcmd::CbError::Alignment));
                            }
                            let slot = ((dst_va - self.sob_base_va) / 4) as usize;
                            self.sobs[slot] = self.read_reg(reg)?;
                        } else {
                            let mut tmp = vec![0u8; (count as usize) * 4];
                            for i in 0..count {
                                let src_reg = if fix {
                                    reg
                                } else {
                                    reg.wrapping_add((i * 4) as u16)
                                };
                                let v = self.read_reg(src_reg)?;
                                write_u32_le(&mut tmp, (i as usize) * 4, v);
                            }
                            if !self.dma_write_slice(dst_va, &tmp) {
                                self.vcmd_regs[17] |= vcmd::IRQ_BUSERR;
                                self.abnormal_irq_count += 1;
                                return Err(Error::BufferOwnership);
                            }
                            let aw_beats = count.div_ceil(2);
                            self.vcmd_regs[10] = self.vcmd_regs[10].wrapping_add(aw_beats);
                            self.vcmd_regs[11] = self.vcmd_regs[11].wrapping_add(aw_beats);
                            self.vcmd_regs[12] = self.vcmd_regs[12].wrapping_add(1);
                            self.vcmd_regs[13] = self.vcmd_regs[13].wrapping_add(1);
                            self.vcmd_regs[14] = self.vcmd_regs[14].wrapping_add(1);
                        }
                        off += 16;
                    }
                    Opcode::Stall => {
                        if (hdr & 0x03FF_0000) != 0 || read_u32_le(&cb, off + 4) != 0 {
                            self.vcmd_regs[17] |= vcmd::IRQ_CMDERR;
                            return Err(Error::CommandBuffer(vcmd::CbError::ReservedBits));
                        }
                        self.set_work_state(WorkState::Stall);
                        let intr_mask = (hdr & vcmd::STALL_MASK_MASK) as u16;
                        if (hdr & vcmd::STALL_IM_BIT) == 0 && intr_mask != 0 {
                            // Tier B + C: VSI_DEC normal IRQ is routed exclusively to
                            // external interrupt bit 8 (`0x0100`). Any other mask (e.g.,
                            // broken legacy `0x0001`) can never wake VCMD on Gaudi 2.
                            if intr_mask != STALL_MASK_VSI_DEC
                                || (self.vsi_regs[1] & vsi::IRQ_IRQ) == 0
                            {
                                self.vcmd_regs[17] |= vcmd::IRQ_TIMEOUT;
                                self.abnormal_irq_count += 1;
                                return Err(Error::Fault(vcmd::IRQ_TIMEOUT));
                            }
                        }
                        self.set_work_state(WorkState::Work);
                        off += 8;
                    }
                    Opcode::ClrInt => {
                        if (hdr & 0x01FF_0000) != 0 {
                            self.vcmd_regs[17] |= vcmd::IRQ_CMDERR;
                            return Err(Error::CommandBuffer(vcmd::CbError::ReservedBits));
                        }
                        let reg = (hdr & vcmd::CLRINT_ADDR_MASK) as u16;
                        let op_type = (hdr & vcmd::CLRINT_OP_MASK) >> vcmd::CLRINT_OP_SHIFT;
                        let mask = read_u32_le(&cb, off + 4);
                        let cur = self.read_reg(reg)?;
                        let next = match op_type {
                            0 | 1 => cur & !mask,
                            2 => cur & mask,
                            _ => mask,
                        };
                        if (SUB_VSI_DEC..SUB_VSI_L2C).contains(&reg) {
                            self.vsi_regs[((reg - SUB_VSI_DEC) / 4) as usize] = next;
                        } else if reg < SUB_VSI_DEC {
                            self.vcmd_regs[(reg / 4) as usize] = next;
                        }
                        off += 8;
                    }
                    Opcode::Jmp => {
                        if 16 > cur_bytes - off {
                            self.vcmd_regs[17] |= vcmd::IRQ_CMDERR;
                            return Err(Error::CommandBuffer(vcmd::CbError::Truncated));
                        }
                        if (hdr & 0x01FF_0000) != 0 {
                            self.vcmd_regs[17] |= vcmd::IRQ_CMDERR;
                            return Err(Error::CommandBuffer(vcmd::CbError::ReservedBits));
                        }
                        let next_qwords = (hdr & vcmd::JMP_LEN_MASK) as usize;
                        let ie = (hdr & vcmd::JMP_IE_BIT) != 0;
                        let rdy = (hdr & vcmd::JMP_RDY_BIT) != 0;
                        let next_va = u64::from(read_u32_le(&cb, off + 4))
                            | (u64::from(read_u32_le(&cb, off + 8)) << 32);
                        let next_id = read_u32_le(&cb, off + 12);
                        self.vcmd_regs[3] = self.vcmd_regs[3].wrapping_add(1);
                        // Tier A HL-225: a non-ready terminal JMP leaves
                        // SWREG26 pointing at the current CB (executed=2,
                        // ready=2, ID=1). Its unused next ID is not retired.
                        if rdy {
                            self.vcmd_regs[26] = next_id;
                        }
                        if ie && (self.vcmd_regs[18] & vcmd::IRQ_JMP) != 0 {
                            self.normal_irq_count += 1;
                            if !self.auto_clear_normal_irq {
                                self.vcmd_regs[17] |= vcmd::IRQ_JMP;
                            }
                        }
                        if !rdy {
                            self.set_work_state(WorkState::Pend);
                            self.vcmd_regs[16] &= !vcmd::CTRL_START_TRIGGER;
                            return Ok(());
                        }
                        cur_va = next_va;
                        cur_bytes = next_qwords * 8;
                        self.vcmd_regs[20] = cur_va as u32;
                        self.vcmd_regs[21] = (cur_va >> 32) as u32;
                        self.vcmd_regs[22] = next_qwords as u32;
                        jumped = true;
                        break;
                    }
                }
            }
            if !jumped {
                self.vcmd_regs[17] |= vcmd::IRQ_CMDERR;
                self.abnormal_irq_count += 1;
                return Err(Error::CommandBuffer(vcmd::CbError::MissingTerminal));
            }
        }
    }

    #[must_use]
    pub fn classify_irq(&self) -> IrqClassification {
        IrqClassification::classify(
            self.vcmd_regs[17],
            self.vcmd_regs[15],
            self.vsi_regs[1],
            self.brdg_cause_intr,
        )
    }
}
