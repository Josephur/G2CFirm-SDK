// SPDX-License-Identifier: MIT OR Apache-2.0
//! CPU-safe, driver-bound Gaudi 2 DEC VCMD planning, encoding, bounded codec
//! simulation, and opt-in Linux `habanalabs` driver integration.
//!
//! Importing this module never opens `/dev/accel` or touches hardware. Live
//! driver execution requires an explicit [`driver::linux::LinuxHabanalabsDriver::open`]
//! call AND is fail-closed gated to [`CapabilityLevel::RegisterProbe`] plans.

pub mod driver;
pub mod jpeg;
pub mod pilot;
pub mod sim;
pub mod video_hdr;

#[cfg(test)]
mod tests;

use g2cf_proto::dec::fault::{CompletionReport, IrqClassification, WorkState};
use g2cf_proto::dec::vcmd::{
    self, CbError, CbSummary, CbWriter, IRQ_JMP, OPERATIONAL_REGS, REG_CMDBUF_EXE_ID, REG_DUMMY0,
    REG_HW_VERSION, STALL_MASK_VSI_DEC, validate_cb,
};
use g2cf_proto::dec::vsi::{
    self, CropRect, CscStandard, DecMode, PixelFormat, SurfaceDesc, pack_crop_xy, pack_stride_reg,
    pack_swreg3, pack_swreg4, pack_wh, vcmd_addr,
};
use g2cf_proto::dec::{
    ABI, CB_ALIGN, CapabilityLevel, DecCore, JPEG_QTABLE_ALIGNED_BYTES, LBW_ALIGN, MAGIC,
    QTABLE_ALIGN, sm0_sob_cfg_addr,
};
use std::fmt;

/// Sentinel written into host status memory before submission so stale memory
/// can never satisfy loss-free completion verification.
pub const STATUS_POISON_U32: u32 = 0xDEAD_BEEF;

/// Guard-band fill byte placed before and after simulated DMA buffers.
pub const GUARD_BYTE: u8 = 0xA5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Topology,
    Lease,
    CapabilityGate(CapabilityLevel),
    CommandBuffer(CbError),
    BufferOwnership,
    Aliasing,
    Surface,
    Bitstream,
    UnsupportedCodec,
    Driver(i32),
    Completion,
    Fault(u32),
    GuardCorrupted,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lease => f.write_str("exclusive gaudi-card lease required"),
            Self::Topology => f.write_str("invalid DEC core identity, mask or enablement"),
            Self::CapabilityGate(lvl) => {
                write!(f, "DEC capability gate blocked live execution ({lvl:?})")
            }
            Self::CommandBuffer(e) => write!(f, "invalid VCMD command buffer ({e:?})"),
            Self::BufferOwnership => f.write_str("escaping, unaligned or read-only DMA buffer"),
            Self::Aliasing => f.write_str("overlapping/aliasing DEC DMA spans"),
            Self::Surface => f.write_str("invalid DEC surface, crop or stride geometry"),
            Self::Bitstream => f.write_str("malformed or truncated bitstream"),
            Self::UnsupportedCodec => f.write_str("codec profile unsupported by current backend"),
            Self::Driver(errno) => write!(f, "habanalabs driver ioctl/mmap error ({errno})"),
            Self::Completion => f.write_str("DEC completion mismatch, timeout or stale status"),
            Self::Fault(code) => write!(f, "DEC hardware/simulator fault code {code}"),
            Self::GuardCorrupted => f.write_str("DMA guard band corrupted outside output span"),
        }
    }
}

impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;

/// One caller-owned, pinned device-VA DMA span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinnedSpan {
    pub dev_va: u64,
    pub bytes: u64,
    pub writable: bool,
}

impl PinnedSpan {
    pub const fn new(dev_va: u64, bytes: u64, writable: bool) -> Result<Self> {
        if dev_va == 0 || bytes == 0 || dev_va.checked_add(bytes).is_none() {
            return Err(Error::BufferOwnership);
        }
        Ok(Self {
            dev_va,
            bytes,
            writable,
        })
    }

    #[must_use]
    pub const fn end(self) -> u64 {
        self.dev_va + self.bytes
    }

    #[must_use]
    pub const fn overlaps(self, other: Self) -> bool {
        self.dev_va < other.end() && other.dev_va < self.end()
    }

    #[must_use]
    pub const fn contains(self, va: u64, len: u64) -> bool {
        match va.checked_add(len) {
            Some(end) => va >= self.dev_va && end <= self.end(),
            None => false,
        }
    }
}

/// Pairwise-disjoint set of caller-pinned DMA spans for one DEC submission.
#[derive(Clone, Debug, Default)]
pub struct BufferRegistry {
    spans: Vec<PinnedSpan>,
}

impl BufferRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self { spans: Vec::new() }
    }

    /// Register a pinned span, rejecting zero/overflowing or aliasing spans.
    pub fn register(&mut self, span: PinnedSpan) -> Result<()> {
        if span.dev_va == 0 || span.bytes == 0 || span.dev_va.checked_add(span.bytes).is_none() {
            return Err(Error::BufferOwnership);
        }
        for existing in &self.spans {
            if existing.overlaps(span) {
                return Err(Error::Aliasing);
            }
        }
        self.spans.push(span);
        Ok(())
    }

    /// Verify `[va, va + len)` lies entirely within one registered span with
    /// required write permission and alignment.
    pub fn require(&self, va: u64, len: u64, align: u64, writable: bool) -> Result<()> {
        if va == 0 || len == 0 || (align > 1 && !va.is_multiple_of(align)) {
            return Err(Error::BufferOwnership);
        }
        for s in &self.spans {
            if s.contains(va, len) {
                if writable && !s.writable {
                    return Err(Error::BufferOwnership);
                }
                return Ok(());
            }
        }
        Err(Error::BufferOwnership)
    }

    #[must_use]
    pub fn spans(&self) -> &[PinnedSpan] {
        &self.spans
    }
}

/// One validated VCMD command-buffer submission plan (single or chained CB).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VcmdPlan {
    pub core: DecCore,
    pub capability: CapabilityLevel,
    pub cb_dev_va: u64,
    pub cb_bytes: Vec<u8>,
    pub first_cb_bytes: u32,
    pub rdy_cmdbuf_count: u32,
    pub status_dump_va: u64,
    pub status_dump_bytes: u32,
    pub expected_cb_id: u32,
    pub vsi_status_dump_va: Option<u64>,
    pub expect_vsi_ready: bool,
    pub summary: CbSummary,
}

impl VcmdPlan {
    /// Minimum bytes required in the host status dump buffer for VCMD SWREG0..26.
    pub const MIN_STATUS_DUMP_BYTES: u32 = OPERATIONAL_REGS * 4;
    /// Offset of `SWREG26 (cmdbuf_exe_id)` inside the VCMD status dump buffer.
    pub const TARGET_ID_OFFSET: usize = REG_CMDBUF_EXE_ID as usize;

    /// Build a Tier B `RegisterProbe` VCMD probe plan matching
    /// `hl-thunk-open/tests/common/tc.c` (`hltests_setup_tc_cb` + optional
    /// `test_tc_rreg_to_sob`).
    ///
    /// Layout inside one 64-byte-aligned CB allocation:
    /// - CB 0 at offset `0`: `4 * NOP`, optional `WREG DUMMY0` + NIC-400-safe
    ///   `RREG` to a 16B-aligned SM0 SOB, `JMP(rdy=1, id=1)` -> CB 1.
    /// - CB 1 at 64B-aligned offset: `RREG(SWREG0..26 -> status_dump_va)` +
    ///   terminal `JMP(rdy=0, ie=1, id=2)`.
    ///
    /// Note: `RREG` runs **after** CB 0's `JMP` sets `SWREG26 = 1`, so
    /// `status_dump[SWREG26]` receives `expected_cb_id = 1` before CB 1's
    /// terminal `JMP(rdy=0, ie=1)` requests the normal completion MSI-X.
    /// A successful user-address wait alone cannot prove the JMP retired.
    pub fn build_probe(
        core: DecCore,
        enabled_mask: u32,
        cb_span: PinnedSpan,
        status_span: PinnedSpan,
        sob_signal: Option<(u32, u32)>,
    ) -> Result<Self> {
        Self::register_probe(core, enabled_mask, cb_span, status_span, sob_signal, &[])
    }

    fn register_probe(
        core: DecCore,
        enabled_mask: u32,
        cb_span: PinnedSpan,
        status_span: PinnedSpan,
        sob_signal: Option<(u32, u32)>,
        extra_reads: &[u16],
    ) -> Result<Self> {
        if !extra_reads.is_empty() && (sob_signal.is_some() || extra_reads.len() > 10) {
            return Err(Error::BufferOwnership);
        }
        if !core
            .is_enabled_in(enabled_mask)
            .map_err(|_| Error::Topology)?
        {
            return Err(Error::Topology);
        }
        let mut reg = BufferRegistry::new();
        reg.register(cb_span)?;
        reg.register(status_span)?;
        reg.require(cb_span.dev_va, 256, CB_ALIGN, false)?;
        if !extra_reads.is_empty() {
            reg.require(status_span.dev_va, 4096, 4096, true)?;
        }
        reg.require(
            status_span.dev_va,
            u64::from(Self::MIN_STATUS_DUMP_BYTES),
            4,
            true,
        )?;

        let mut buf = vec![0u8; 256];
        let first_len: usize;
        let second_off: usize;
        let total_len: usize;

        {
            let mut w0 = CbWriter::new(&mut buf);
            for _ in 0..4 {
                w0.nop().map_err(Error::CommandBuffer)?;
            }
            if let Some((sob_id, sob_val)) = sob_signal {
                let sob_va = sm0_sob_cfg_addr(sob_id).map_err(|_| Error::Topology)?;
                if !sob_va.is_multiple_of(LBW_ALIGN) {
                    return Err(Error::CommandBuffer(CbError::Alignment));
                }
                w0.wreg(REG_DUMMY0, &[sob_val], false)
                    .map_err(Error::CommandBuffer)?;
                // Gaudi 2 NIC-400 ECO (`tc.c:805-814`): Length=4, Fix=1 for LBW SOB store.
                w0.rreg(REG_DUMMY0, 4, true, sob_va)
                    .map_err(Error::CommandBuffer)?;
            }
            let after_jmp = w0.len() + 16;
            second_off = (after_jmp + (CB_ALIGN as usize - 1)) & !(CB_ALIGN as usize - 1);
            // Each RREG adds two QWORDs to the four-QWORD controller tail.
            let qwords = 4 + 2 * extra_reads.len() as u16;
            w0.jmp(cb_span.dev_va + second_off as u64, qwords, 1, false, true)
                .map_err(Error::CommandBuffer)?;
            first_len = w0.len();
        }
        validate_cb(&buf[..first_len], false).map_err(Error::CommandBuffer)?;

        let sum1 = {
            let mut w1 = CbWriter::new(&mut buf[second_off..]);
            // Put the wait target last. Register reads have a private
            // 128-byte slot each and never touch the synchronization page.
            for (i, &off) in extra_reads.iter().enumerate() {
                w1.rreg(
                    vcmd_addr(off),
                    1,
                    false,
                    status_span.dev_va + 128 * (i as u64 + 1),
                )
                .map_err(Error::CommandBuffer)?;
            }
            w1.rreg(REG_HW_VERSION, OPERATIONAL_REGS, false, status_span.dev_va)
                .map_err(Error::CommandBuffer)?;
            w1.jmp(0, 0, 2, true, false).map_err(Error::CommandBuffer)?;
            total_len = second_off + w1.len();
            validate_cb(w1.as_bytes(), false).map_err(Error::CommandBuffer)?
        };
        buf.truncate(total_len);

        Ok(Self {
            core,
            capability: CapabilityLevel::RegisterProbe,
            cb_dev_va: cb_span.dev_va,
            cb_bytes: buf,
            first_cb_bytes: first_len as u32,
            rdy_cmdbuf_count: 2,
            status_dump_va: status_span.dev_va,
            status_dump_bytes: Self::MIN_STATUS_DUMP_BYTES,
            expected_cb_id: 1,
            vsi_status_dump_va: None,
            expect_vsi_ready: false,
            summary: sum1,
        })
    }

    /// Build a bounded Baseline JPEG (SOF0) VCMD command-buffer plan.
    ///
    /// Programs all Tier B + Tier C evidenced `VSI_DEC` VC8000D JPEG registers
    /// (`SWREG2..8` including `sw_jpeg_mode` and edge-fill flags, `SWREG12` sync
    /// marker enable, `SWREG15..26` slice height and all 64 AC1/AC2/DC1/DC2 VLC
    /// code-length counts, `SWREG64/65`, `SWREG98/99`, `SWREG168/169`,
    /// `SWREG174/175`, `SWREG258/259`, `SWREG314`, optional PP0 `SWREG320..334`
    /// and `SWREG411..414` Q14 CSC matrix, `SWREG1`), stalls for decoder
    /// completion, dumps `VSI_DEC SWREG1` + `SWREG315` and `VCMD SWREG0..26`,
    /// clears the decoder interrupt via `CLRINT`, and halts with terminal
    /// `JMP(rdy=0, ie=1)`.
    ///
    /// Tagged [`CapabilityLevel::SimulatedWithUnverifiedTableLayout`] until
    /// Tier A live silicon qualification succeeds.
    #[allow(clippy::too_many_arguments)]
    pub fn build_jpeg_decode(
        core: DecCore,
        enabled_mask: u32,
        bitstream: &[u8],
        cb_span: PinnedSpan,
        status_span: PinnedSpan,
        vsi_status_span: PinnedSpan,
        stream_span: PinnedSpan,
        qtable_span: PinnedSpan,
        direct_out: Option<SurfaceDesc>,
        pp0_out: Option<(SurfaceDesc, CropRect)>,
    ) -> Result<(Self, jpeg::JpegInfo)> {
        Self::build_jpeg_decode_inner(
            core,
            enabled_mask,
            bitstream,
            cb_span,
            status_span,
            vsi_status_span,
            stream_span,
            qtable_span,
            256,
            direct_out,
            pp0_out,
            CscStandard::Bt601Full,
        )
    }

    /// Build a hardware-table-verified VC8000D Baseline JPEG VCMD plan together
    /// with the exact Tier C `qtable_base` (`SWREG174/175`) DMA table blob
    /// (`412` bytes for 1-component YUV400, `540` bytes for 3-component JPEG).
    ///
    /// Enforces `qtable_span.bytes >= JPEG_QTABLE_ALIGNED_BYTES` (544 bytes).
    /// Remains gated at [`CapabilityLevel::SimulatedWithUnverifiedTableLayout`]
    /// until live silicon qualification succeeds.
    #[allow(clippy::too_many_arguments)]
    pub fn build_vc8000d_jpeg_decode(
        core: DecCore,
        enabled_mask: u32,
        bitstream: &[u8],
        cb_span: PinnedSpan,
        status_span: PinnedSpan,
        vsi_status_span: PinnedSpan,
        stream_span: PinnedSpan,
        qtable_span: PinnedSpan,
        direct_out: Option<SurfaceDesc>,
        pp0_out: Option<(SurfaceDesc, CropRect)>,
        csc: CscStandard,
    ) -> Result<(Self, jpeg::JpegInfo, Vec<u8>)> {
        let (plan, info) = Self::build_jpeg_decode_inner(
            core,
            enabled_mask,
            bitstream,
            cb_span,
            status_span,
            vsi_status_span,
            stream_span,
            qtable_span,
            JPEG_QTABLE_ALIGNED_BYTES as u64,
            direct_out,
            pp0_out,
            csc,
        )?;
        let qtable_blob = info.pack_vc8000d_qtable_blob()?;
        Ok((plan, info, qtable_blob))
    }

    #[allow(clippy::too_many_arguments)]
    fn build_jpeg_decode_inner(
        core: DecCore,
        enabled_mask: u32,
        bitstream: &[u8],
        cb_span: PinnedSpan,
        status_span: PinnedSpan,
        vsi_status_span: PinnedSpan,
        stream_span: PinnedSpan,
        qtable_span: PinnedSpan,
        min_qtable_bytes: u64,
        direct_out: Option<SurfaceDesc>,
        pp0_out: Option<(SurfaceDesc, CropRect)>,
        csc: CscStandard,
    ) -> Result<(Self, jpeg::JpegInfo)> {
        if !core
            .is_enabled_in(enabled_mask)
            .map_err(|_| Error::Topology)?
        {
            return Err(Error::Topology);
        }
        if direct_out.is_none() && pp0_out.is_none() {
            return Err(Error::Surface);
        }

        let info = jpeg::parse_header(bitstream)?;
        let strm_len = u32::try_from(bitstream.len()).map_err(|_| Error::Bitstream)?;
        let scan_off = u32::try_from(info.scan_data_offset).map_err(|_| Error::Bitstream)?;
        if scan_off >= strm_len {
            return Err(Error::Bitstream);
        }
        // Program an independent 16-byte-aligned entropy scan pointer:
        // SWREG259 = 16B-aligned scan offset, SWREG5.strm_start_bit = sub-16B delta * 8,
        // SWREG6 = remaining scan length from aligned offset, SWREG258 = full buffer len.
        let aligned_scan_off = scan_off & !0xFu32;
        let strm_start_bit = (scan_off & 0xFu32) * 8;
        let aligned_stream_len = strm_len - aligned_scan_off;
        let dec_out_dis = direct_out.is_none();
        let hw_regs = info.pack_vc8000d_hw_regs(aligned_stream_len, strm_start_bit, dec_out_dis)?;

        let mut reg = BufferRegistry::new();
        reg.register(cb_span)?;
        reg.register(status_span)?;
        reg.register(vsi_status_span)?;
        reg.register(stream_span)?;
        reg.register(qtable_span)?;

        reg.require(cb_span.dev_va, 512, CB_ALIGN, false)?;
        reg.require(
            status_span.dev_va,
            u64::from(Self::MIN_STATUS_DUMP_BYTES),
            4,
            true,
        )?;
        reg.require(vsi_status_span.dev_va, 8, 4, true)?;
        reg.require(stream_span.dev_va, u64::from(strm_len), 16, false)?;
        reg.require(qtable_span.dev_va, min_qtable_bytes, QTABLE_ALIGN, false)?;

        if let Some(surf) = direct_out {
            surf.validate(None).map_err(|_| Error::Surface)?;
            if surf.width != info.width || surf.height != info.height {
                return Err(Error::Surface);
            }
            register_surface_spans(&mut reg, &surf, true)?;
        }
        if let Some((surf, crop)) = pp0_out {
            surf.validate(None).map_err(|_| Error::Surface)?;
            crop.validate_within(info.width, info.height)
                .map_err(|_| Error::Surface)?;
            if surf.width != crop.width || surf.height != crop.height {
                return Err(Error::Surface);
            }
            register_surface_spans(&mut reg, &surf, true)?;
        }

        let mut buf = vec![0u8; 512];
        let first_len: usize;
        let second_off: usize;
        let total_len: usize;

        {
            let mut w0 = CbWriter::new(&mut buf);

            // Program VSI_DEC core control, JPEG mode/edge-fill, stream len & DRI (SWREG2..8).
            w0.wreg(
                vcmd_addr(vsi::SWREG2_DEV_CFG),
                &[
                    hw_regs.swreg2_dev_cfg,
                    hw_regs.swreg3_dec_ctrl0,
                    hw_regs.swreg4_pic_params,
                    hw_regs.swreg5_strm_ctrl,
                    hw_regs.swreg6_stream_len,
                    hw_regs.swreg7_ctrl4,
                    hw_regs.swreg8_dri,
                ],
                false,
            )
            .map_err(Error::CommandBuffer)?;
            w0.wreg(
                vcmd_addr(vsi::SWREG12_HEVC_VP9_CTRL),
                &[hw_regs.swreg12_sync],
                false,
            )
            .map_err(Error::CommandBuffer)?;

            // Program SWREG15 (slice_h) + ALL 11 Huffman VLC count regs (SWREG16..26) in one WREG.
            let mut slice_and_vlc = [0u32; 12];
            slice_and_vlc[0] = hw_regs.swreg15_slice_h;
            slice_and_vlc[1..12].copy_from_slice(&hw_regs.vlc);
            w0.wreg(vcmd_addr(vsi::SWREG15_JPEG_CTRL), &slice_and_vlc, false)
                .map_err(Error::CommandBuffer)?;

            // Program 64-bit bitstream & qtable addresses and bounded buffer length.
            w0.wreg(
                vcmd_addr(vsi::SWREG168_STRM_MSB),
                &[(stream_span.dev_va >> 32) as u32, stream_span.dev_va as u32],
                false,
            )
            .map_err(Error::CommandBuffer)?;
            w0.wreg(
                vcmd_addr(vsi::SWREG174_QTABLE_MSB),
                &[(qtable_span.dev_va >> 32) as u32, qtable_span.dev_va as u32],
                false,
            )
            .map_err(Error::CommandBuffer)?;
            w0.wreg(
                vcmd_addr(vsi::SWREG258_STRM_BUF_LEN),
                &[strm_len, aligned_scan_off],
                false,
            )
            .map_err(Error::CommandBuffer)?;

            // Direct decoder output surface (if enabled).
            if let Some(surf) = direct_out {
                let stride_reg =
                    pack_stride_reg(surf.y_stride, surf.c_stride).map_err(|_| Error::Surface)?;
                w0.wreg(
                    vcmd_addr(vsi::SWREG64_OUT_Y_MSB),
                    &[(surf.plane0_va >> 32) as u32, surf.plane0_va as u32],
                    false,
                )
                .map_err(Error::CommandBuffer)?;
                w0.wreg(
                    vcmd_addr(vsi::SWREG98_OUT_C_MSB),
                    &[(surf.plane1_va >> 32) as u32, surf.plane1_va as u32],
                    false,
                )
                .map_err(Error::CommandBuffer)?;
                w0.wreg(vcmd_addr(vsi::SWREG314_OUT_STRIDE), &[stride_reg], false)
                    .map_err(Error::CommandBuffer)?;
            }

            // PP0 output surface + crop + CSC matrix (if enabled).
            if let Some((surf, crop)) = pp0_out {
                emit_pp0_output_wregs(&mut w0, &surf, crop, csc)?;
            } else {
                w0.wreg(vcmd_addr(vsi::SWREG320_PP0_CFG), &[0], false)
                    .map_err(Error::CommandBuffer)?;
            }

            // Trigger VC8000D decode, stall for VSI_DEC normal IRQ (bit 8 = 0x0100),
            // capture VSI status + end offset, clear IRQ.
            w0.wreg(vcmd_addr(vsi::SWREG1_IRQ), &[vsi::IRQ_DEC_E], false)
                .map_err(Error::CommandBuffer)?;
            w0.stall(STALL_MASK_VSI_DEC, false)
                .map_err(Error::CommandBuffer)?;
            w0.rreg(vcmd_addr(vsi::SWREG1_IRQ), 1, false, vsi_status_span.dev_va)
                .map_err(Error::CommandBuffer)?;
            w0.rreg(
                vcmd_addr(vsi::SWREG315_STRM_END_OFF),
                1,
                false,
                vsi_status_span.dev_va + 4,
            )
            .map_err(Error::CommandBuffer)?;
            w0.clrint(
                vcmd_addr(vsi::SWREG1_IRQ),
                0,
                vsi::IRQ_IRQ | vsi::IRQ_RDY_INT,
            )
            .map_err(Error::CommandBuffer)?;

            // Chain to 64B-aligned CB 1 so SWREG26 == 1 is dumped loss-free before terminal IRQ.
            let after_jmp = w0.len() + 16;
            second_off = (after_jmp + (CB_ALIGN as usize - 1)) & !(CB_ALIGN as usize - 1);
            w0.jmp(cb_span.dev_va + second_off as u64, 4, 1, false, true)
                .map_err(Error::CommandBuffer)?;
            first_len = w0.len();
        }
        validate_cb(&buf[..first_len], false).map_err(Error::CommandBuffer)?;

        let sum1 = {
            let mut w1 = CbWriter::new(&mut buf[second_off..]);
            w1.rreg(REG_HW_VERSION, OPERATIONAL_REGS, false, status_span.dev_va)
                .map_err(Error::CommandBuffer)?;
            w1.jmp(0, 0, 2, true, false).map_err(Error::CommandBuffer)?;
            total_len = second_off + w1.len();
            validate_cb(w1.as_bytes(), false).map_err(Error::CommandBuffer)?
        };
        buf.truncate(total_len);

        Ok((
            Self {
                core,
                capability: CapabilityLevel::SimulatedWithUnverifiedTableLayout,
                cb_dev_va: cb_span.dev_va,
                cb_bytes: buf,
                first_cb_bytes: first_len as u32,
                rdy_cmdbuf_count: 2,
                status_dump_va: status_span.dev_va,
                status_dump_bytes: Self::MIN_STATUS_DUMP_BYTES,
                expected_cb_id: 1,
                vsi_status_dump_va: Some(vsi_status_span.dev_va),
                expect_vsi_ready: true,
                summary: sum1,
            },
            info,
        ))
    }

    /// Build a standalone `DEC_MODE_RAW_PP (14)` post-processor plan (crop,
    /// stride re-packing, YUV->RGB24/RGB-planar conversion).
    #[allow(clippy::too_many_arguments)]
    pub fn build_raw_pp(
        core: DecCore,
        enabled_mask: u32,
        cb_span: PinnedSpan,
        status_span: PinnedSpan,
        vsi_status_span: PinnedSpan,
        input: SurfaceDesc,
        crop: CropRect,
        output: SurfaceDesc,
    ) -> Result<Self> {
        if !core
            .is_enabled_in(enabled_mask)
            .map_err(|_| Error::Topology)?
        {
            return Err(Error::Topology);
        }
        if !input.width.is_multiple_of(8) || !input.height.is_multiple_of(8) {
            return Err(Error::Surface);
        }
        let input_format = input.validate(Some(crop)).map_err(|_| Error::Surface)?;
        if !matches!(
            input_format,
            PixelFormat::Nv12 | PixelFormat::Yuv444p | PixelFormat::Gray8
        ) {
            return Err(Error::UnsupportedCodec);
        }
        if input.width > 4096 || input.height > 4096 {
            return Err(Error::Surface);
        }
        output.validate(None).map_err(|_| Error::Surface)?;
        if output.width != crop.width || output.height != crop.height {
            return Err(Error::Surface);
        }

        let mut reg = BufferRegistry::new();
        reg.register(cb_span)?;
        reg.register(status_span)?;
        reg.register(vsi_status_span)?;
        reg.require(cb_span.dev_va, 512, CB_ALIGN, false)?;
        reg.require(
            status_span.dev_va,
            u64::from(Self::MIN_STATUS_DUMP_BYTES),
            4,
            true,
        )?;
        reg.require(vsi_status_span.dev_va, 8, 4, true)?;
        register_surface_spans(&mut reg, &input, false)?;
        register_surface_spans(&mut reg, &output, true)?;

        let mut buf = vec![0u8; 512];
        let first_len: usize;
        let second_off: usize;
        let total_len: usize;

        {
            let mut w0 = CbWriter::new(&mut buf);
            let swreg3 = pack_swreg3(DecMode::RawPp, false, false, true, true);
            let swreg4 = pack_swreg4(input.width, input.height).map_err(|_| Error::Surface)?;
            let in_stride =
                pack_stride_reg(input.y_stride, input.c_stride).map_err(|_| Error::Surface)?;

            w0.wreg(vcmd_addr(vsi::SWREG3_DEC_CTRL0), &[swreg3, swreg4], false)
                .map_err(Error::CommandBuffer)?;
            w0.wreg(
                vcmd_addr(vsi::SWREG337_PP0_IN_STRIDE),
                &[
                    in_stride,
                    (input.plane0_va >> 32) as u32,
                    input.plane0_va as u32,
                    (input.plane1_va >> 32) as u32,
                    input.plane1_va as u32,
                ],
                false,
            )
            .map_err(Error::CommandBuffer)?;

            emit_pp0_output_wregs(&mut w0, &output, crop, CscStandard::Bt601Full)?;

            w0.wreg(vcmd_addr(vsi::SWREG1_IRQ), &[vsi::IRQ_DEC_E], false)
                .map_err(Error::CommandBuffer)?;
            w0.stall(STALL_MASK_VSI_DEC, false)
                .map_err(Error::CommandBuffer)?;
            w0.rreg(vcmd_addr(vsi::SWREG1_IRQ), 1, false, vsi_status_span.dev_va)
                .map_err(Error::CommandBuffer)?;
            w0.clrint(
                vcmd_addr(vsi::SWREG1_IRQ),
                0,
                vsi::IRQ_IRQ | vsi::IRQ_RDY_INT,
            )
            .map_err(Error::CommandBuffer)?;

            let after_jmp = w0.len() + 16;
            second_off = (after_jmp + (CB_ALIGN as usize - 1)) & !(CB_ALIGN as usize - 1);
            w0.jmp(cb_span.dev_va + second_off as u64, 4, 1, false, true)
                .map_err(Error::CommandBuffer)?;
            first_len = w0.len();
        }
        validate_cb(&buf[..first_len], false).map_err(Error::CommandBuffer)?;

        let sum1 = {
            let mut w1 = CbWriter::new(&mut buf[second_off..]);
            w1.rreg(REG_HW_VERSION, OPERATIONAL_REGS, false, status_span.dev_va)
                .map_err(Error::CommandBuffer)?;
            w1.jmp(0, 0, 2, true, false).map_err(Error::CommandBuffer)?;
            total_len = second_off + w1.len();
            validate_cb(w1.as_bytes(), false).map_err(Error::CommandBuffer)?
        };
        buf.truncate(total_len);

        Ok(Self {
            core,
            capability: CapabilityLevel::SimulatedWithUnverifiedTableLayout,
            cb_dev_va: cb_span.dev_va,
            cb_bytes: buf,
            first_cb_bytes: first_len as u32,
            rdy_cmdbuf_count: 2,
            status_dump_va: status_span.dev_va,
            status_dump_bytes: Self::MIN_STATUS_DUMP_BYTES,
            expected_cb_id: 1,
            vsi_status_dump_va: Some(vsi_status_span.dev_va),
            expect_vsi_ready: true,
            summary: sum1,
        })
    }

    /// Loss-free completion verification against pre-poisoned status dump memory
    /// and live/simulated MMIO `SWREG15`/`SWREG17` readbacks.
    pub fn verify_completion(
        &self,
        status_dump: &[u8],
        vsi_status_dump: Option<&[u8]>,
        mmio_swreg15: u32,
        mmio_swreg17: u32,
        brdg_cause_intr: u32,
    ) -> Result<CompletionReport> {
        let report = self.completion_report(
            status_dump,
            vsi_status_dump,
            mmio_swreg15,
            mmio_swreg17,
            brdg_cause_intr,
        )?;
        if mmio_swreg17 != IRQ_JMP {
            return Err(Error::Completion);
        }
        Ok(report)
    }

    // Also used after the Linux register probe independently proves both
    // terminal command counts, the final ID and AXI retirement. Preserve
    // the observed IRQ word even on parts where JMP is no longer latched.
    fn completion_report(
        &self,
        status_dump: &[u8],
        vsi_status_dump: Option<&[u8]>,
        mmio_swreg15: u32,
        mmio_swreg17: u32,
        brdg_cause_intr: u32,
    ) -> Result<CompletionReport> {
        if status_dump.len() < Self::MIN_STATUS_DUMP_BYTES as usize {
            return Err(Error::Completion);
        }
        let dumped_id = g2cf_proto::read_u32_le(status_dump, Self::TARGET_ID_OFFSET);
        let dumped_exe_cnt =
            g2cf_proto::read_u32_le(status_dump, vcmd::REG_EXE_CMDBUF_COUNT as usize);
        let dumped_rdy_cnt =
            g2cf_proto::read_u32_le(status_dump, vcmd::REG_RDY_CMDBUF_COUNT as usize);
        if self.expected_cb_id != 1
            || self.rdy_cmdbuf_count != 2
            || dumped_id != self.expected_cb_id
            || dumped_exe_cnt != 1
            || dumped_rdy_cnt != 2
        {
            return Err(Error::Completion);
        }

        let (vsi_irq, strm_end_off) = if let Some(vbuf) = vsi_status_dump {
            if vbuf.len() < 8 {
                return Err(Error::Completion);
            }
            (
                g2cf_proto::read_u32_le(vbuf, 0),
                g2cf_proto::read_u32_le(vbuf, 4),
            )
        } else {
            (0, 0)
        };

        if self.expect_vsi_ready && (vsi_irq & vsi::IRQ_RDY_INT) == 0 {
            return Err(Error::Completion);
        }

        let cls = IrqClassification::classify(mmio_swreg17, mmio_swreg15, vsi_irq, brdg_cause_intr);
        if !cls.is_clean() {
            return Err(Error::Fault(cls.severity));
        }
        if !WorkState::from_swreg15(mmio_swreg15).is_idle() {
            return Err(Error::Completion);
        }
        Ok(CompletionReport {
            magic: MAGIC,
            abi: ABI,
            core_id: self.core.id(),
            expected_cb_id: self.expected_cb_id,
            observed_cb_id: dumped_id,
            exe_cmdbuf_count: dumped_exe_cnt,
            rdy_cmdbuf_count: dumped_rdy_cnt,
            work_state: mmio_swreg15 & 0x7,
            vcmd_irq_status: mmio_swreg17,
            vsi_irq_status: vsi_irq,
            strm_end_offset: strm_end_off,
            fault_code: 0,
            notifier_events: cls.notifier_events,
            reserved: [0; 2],
        })
    }
}

fn register_surface_spans(
    reg: &mut BufferRegistry,
    surf: &SurfaceDesc,
    writable: bool,
) -> Result<()> {
    for (va, bytes) in [
        (surf.plane0_va, surf.plane0_bytes),
        (surf.plane1_va, surf.plane1_bytes),
        (surf.plane2_va, surf.plane2_bytes),
    ] {
        if bytes > 0 {
            reg.register(PinnedSpan::new(va, bytes, writable)?)?;
        }
    }
    Ok(())
}

fn emit_pp0_output_wregs(
    w: &mut CbWriter<'_>,
    surf: &SurfaceDesc,
    crop: CropRect,
    csc: CscStandard,
) -> Result<()> {
    let fmt = PixelFormat::from_u32(surf.format).map_err(|_| Error::Surface)?;
    let rgb_planar_bit = if fmt == PixelFormat::Rgb24Planar {
        1u32 << 30
    } else {
        0
    };
    let pp0_cfg = 1u32 | rgb_planar_bit; // sw_pp_out_e = 1
    let stride = pack_stride_reg(surf.y_stride, surf.c_stride).map_err(|_| Error::Surface)?;
    let crop_xy = pack_crop_xy(crop.start_x, crop.start_y).map_err(|_| Error::Surface)?;
    let in_wh = pack_wh(crop.width, crop.height).map_err(|_| Error::Surface)?;
    let out_wh = pack_wh(surf.width, surf.height).map_err(|_| Error::Surface)?;

    w.wreg(vcmd_addr(vsi::SWREG320_PP0_CFG), &[pp0_cfg], false)
        .map_err(Error::CommandBuffer)?;
    w.wreg(
        vcmd_addr(vsi::SWREG325_PP0_LU_MSB),
        &[
            (surf.plane0_va >> 32) as u32,
            surf.plane0_va as u32,
            (surf.plane1_va >> 32) as u32,
            surf.plane1_va as u32,
            stride,
            crop_xy,
            in_wh,
            out_wh,
            (surf.plane2_va >> 32) as u32,
            surf.plane2_va as u32,
        ],
        false,
    )
    .map_err(Error::CommandBuffer)?;
    if matches!(fmt, PixelFormat::Rgb24Packed | PixelFormat::Rgb24Planar) {
        let csc_regs = csc.pack_regs();
        w.wreg(
            vcmd_addr(vsi::SWREG411_PP0_CSC0),
            &[
                csc_regs.swreg411_csc0,
                csc_regs.swreg412_csc1,
                csc_regs.swreg413_csc2,
                csc_regs.swreg414_csc3,
            ],
            false,
        )
        .map_err(Error::CommandBuffer)?;
    }
    Ok(())
}
