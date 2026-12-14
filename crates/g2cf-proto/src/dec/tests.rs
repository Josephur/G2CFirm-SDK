// SPDX-License-Identifier: MIT OR Apache-2.0
use super::codec::*;
use super::fault::*;
use super::vcmd::*;
use super::vsi::*;
use super::*;
use crate::mem_map::CFG_BASE;
use core::mem::{offset_of, size_of};

#[test]
fn abi_struct_layouts_match_c_header() {
    assert_eq!(size_of::<CropRect>(), 16);
    assert_eq!(offset_of!(CropRect, start_x), 0);
    assert_eq!(offset_of!(CropRect, start_y), 4);
    assert_eq!(offset_of!(CropRect, width), 8);
    assert_eq!(offset_of!(CropRect, height), 12);

    assert_eq!(size_of::<SurfaceDesc>(), 72);
    assert_eq!(offset_of!(SurfaceDesc, format), 0);
    assert_eq!(offset_of!(SurfaceDesc, width), 4);
    assert_eq!(offset_of!(SurfaceDesc, height), 8);
    assert_eq!(offset_of!(SurfaceDesc, y_stride), 12);
    assert_eq!(offset_of!(SurfaceDesc, c_stride), 16);
    assert_eq!(offset_of!(SurfaceDesc, reserved), 20);
    assert_eq!(offset_of!(SurfaceDesc, plane0_va), 24);
    assert_eq!(offset_of!(SurfaceDesc, plane1_va), 32);
    assert_eq!(offset_of!(SurfaceDesc, plane2_va), 40);
    assert_eq!(offset_of!(SurfaceDesc, plane0_bytes), 48);
    assert_eq!(offset_of!(SurfaceDesc, plane1_bytes), 56);
    assert_eq!(offset_of!(SurfaceDesc, plane2_bytes), 64);

    assert_eq!(size_of::<IrqClassification>(), 40);
    assert_eq!(offset_of!(IrqClassification, notifier_events), 32);

    assert_eq!(size_of::<CompletionReport>(), 64);
    assert_eq!(offset_of!(CompletionReport, notifier_events), 48);
    assert_eq!(offset_of!(CompletionReport, reserved), 56);
}

#[test]
fn topology_addresses_irqs_and_binning() {
    let expected_offsets = [
        0x041E_0000u32,
        0x041F_0000,
        0x043E_0000,
        0x043F_0000,
        0x045E_0000,
        0x045F_0000,
        0x047E_0000,
        0x047F_0000,
        0x04F0_0000,
        0x04F1_0000,
    ];
    for (i, &off) in expected_offsets.iter().enumerate() {
        let c = DecCore::new(i as u32).unwrap();
        assert_eq!(c.cmd_base_offset(), off);
        assert_eq!(c.cmd_block_addr(), CFG_BASE + off as u64);
        assert_eq!(c.vsi_base_offset(), off + 0x1000);
        assert_eq!(c.l2c_base_offset(), off + 0x2000);
        assert_eq!(c.brdg_ctrl_base_offset(), off + 0x3000);
        assert_eq!(c.msix_normal(), 1 + 2 * i as u32);
        assert_eq!(c.msix_abnormal(), 2 + 2 * i as u32);
        assert_eq!(c.reserved_sob_normal(), 65 + i as u32);
        assert_eq!(c.reserved_sob_abnormal(), 75 + i as u32);
    }
    assert!(DecCore::new(10).is_err());
    assert!(DecCore::new(u32::MAX).is_err());

    // Binning rules (gaudi2.c:3197-3238)
    assert_eq!(validate_decoder_masks(0x3FF, 0).unwrap(), 0x3FF);
    assert_eq!(validate_decoder_masks(0x3FF, 1 << 3).unwrap(), 0x1FF);
    assert_eq!(validate_decoder_masks(0x0FF, 0).unwrap(), 0x0FF);
    assert!(validate_decoder_masks(0x0FF, 1).is_err()); // partial + binning forbidden
    assert!(validate_decoder_masks(0x3FF, 0b11).is_err()); // >1 faulty forbidden
    assert!(validate_decoder_masks(0x400, 0).is_err()); // unknown bit forbidden
    assert!(validate_decoder_masks(0x3FF, 0x400).is_err()); // unknown bit forbidden
}

#[test]
fn vcmd_encode_validate_and_fail_closed_guards() {
    let mut buf = [0u8; 256];
    let mut w = CbWriter::new(&mut buf);
    w.nop().unwrap();
    // Even count (2) -> header + 2 words + 1 pad word = 16 bytes
    w.wreg(REG_DUMMY0, &[0x1122_3344, 0x5566_7788], false)
        .unwrap();
    // Odd count (1) -> header + 1 word = 8 bytes
    w.wreg(vcmd_addr(SWREG6_STREAM_LEN), &[4096], false)
        .unwrap();
    assert_eq!(STALL_MASK_VSI_DEC, 0x0100);
    assert_eq!(STALL_MASK_VSI_L2C, 0x0400);
    w.stall(STALL_MASK_VSI_DEC, false).unwrap();
    w.clrint(vcmd_addr(SWREG1_IRQ), 0, IRQ_RDY_INT).unwrap();
    w.rreg(
        REG_HW_VERSION,
        OPERATIONAL_REGS,
        false,
        0xFFF0_0000_0000_1000,
    )
    .unwrap();
    // NIC-400 16B aligned LBW SOB address succeeds
    let sob16 = sm0_sob_cfg_addr(4).unwrap();
    assert_eq!(sob16 & 0xF, 0);
    w.rreg(REG_DUMMY0, 4, true, sob16).unwrap();
    w.jmp(0, 0, 1, true, false).unwrap();

    let sum = validate_cb(w.as_bytes(), false).unwrap();
    assert_eq!(sum.packet_count, 8);
    assert_eq!(sum.wreg_count, 2);
    assert_eq!(sum.rreg_count, 2);
    assert_eq!(sum.terminal_jmp_id, 1);
    assert!(!sum.terminal_jmp_rdy);
    assert!(sum.terminal_jmp_ie);

    // Reject unaligned LBW SOB address (NIC-400 ECO)
    let mut bad = [0u8; 64];
    let mut bw = CbWriter::new(&mut bad);
    assert_eq!(
        bw.rreg(REG_DUMMY0, 1, false, sm0_sob_cfg_addr(1).unwrap()),
        Err(CbError::Alignment)
    );
    // Reject write to read-only register
    assert_eq!(
        bw.wreg(REG_HW_VERSION, &[1], false),
        Err(CbError::ReadOnlyReg)
    );
    assert_eq!(
        bw.wreg(vcmd_addr(SWREG50_SYNTH0), &[1], false),
        Err(CbError::ReadOnlyReg)
    );
    // Reject escaping into privileged BRDG_CTRL (>= 0x3000)
    assert_eq!(
        bw.wreg(SUB_BRDG_CTRL, &[1], false),
        Err(CbError::RegAperture)
    );
    // Reject END in linked mode
    let mut end_cb = [0u8; 16];
    let mut ew = CbWriter::new(&mut end_cb);
    ew.end().unwrap();
    assert_eq!(validate_cb(ew.as_bytes(), false), Err(CbError::EndInLinked));
    assert!(validate_cb(ew.as_bytes(), true).is_ok());

    // Reject non-zero reserved pad word in even WREG
    let mut mutated = [0u8; 256];
    let len = w.len();
    mutated[..len].copy_from_slice(w.as_bytes());
    mutated[8 + 12] = 1; // pad word of first WREG
    assert_eq!(
        validate_cb(&mutated[..len], false),
        Err(CbError::ReservedBits)
    );
}

#[test]
fn surface_bounds_and_alias_rejection() {
    let mut s = SurfaceDesc {
        format: PixelFormat::Nv12 as u32,
        width: 32,
        height: 16,
        y_stride: 64,
        c_stride: 64,
        reserved: 0,
        plane0_va: 0x1000_0000,
        plane1_va: 0x1000_1000,
        plane2_va: 0,
        plane0_bytes: 64 * 16,
        plane1_bytes: 64 * 8,
        plane2_bytes: 0,
    };
    assert_eq!(
        s.validate(Some(CropRect {
            start_x: 4,
            start_y: 2,
            width: 16,
            height: 8
        })),
        Ok(PixelFormat::Nv12)
    );
    // Out-of-bounds crop fails closed
    assert!(
        s.validate(Some(CropRect {
            start_x: 20,
            start_y: 0,
            width: 16,
            height: 8
        }))
        .is_err()
    );
    // Overlapping plane1 aliases plane0 -> fail closed
    s.plane1_va = 0x1000_0200;
    assert!(s.validate(None).is_err());
    // Unknown format fails closed
    s.plane1_va = 0x1000_1000;
    s.format = 99;
    assert!(s.validate(None).is_err());
}

#[test]
fn irq_classification_matches_decoder_c() {
    let ok = IrqClassification::classify(IRQ_JMP, WorkState::Pend.as_u32(), vsi::IRQ_RDY_INT, 0);
    assert!(ok.is_clean());
    assert_eq!(ok.notifier_events, 0);

    let timeout = IrqClassification::classify(vcmd::IRQ_TIMEOUT, 1, 0, 0);
    assert_eq!(timeout.reset_required, 1);
    assert_eq!(timeout.severity, Severity::DeviceResetRequired as u32);
    assert_eq!(
        timeout.notifier_events,
        NOTIFIER_GENERAL_HW_ERR | NOTIFIER_DEVICE_RESET
    );

    let cmderr = IrqClassification::classify(IRQ_CMDERR, 1, 0, 0);
    assert_eq!(cmderr.reset_required, 0);
    assert_eq!(cmderr.notifier_events, NOTIFIER_UNDEFINED_OPCODE);

    let buserr = IrqClassification::classify(IRQ_BUSERR, 1, 0, 1 << 17);
    assert_eq!(
        buserr.notifier_events,
        NOTIFIER_USER_ENGINE_ERR | NOTIFIER_GENERAL_HW_ERR | NOTIFIER_RAZWI
    );

    // Unknown reserved bits fail closed
    let unk = IrqClassification::classify(1 << 31, 0, 0, 0);
    assert!(!unk.is_clean());
    assert_ne!(unk.unknown_bits, 0);
}

#[test]
fn vc8000d_codec_struct_layouts_match_c_header() {
    assert_eq!(size_of::<JpegHwRegs>(), 80);
    assert_eq!(offset_of!(JpegHwRegs, swreg2_dev_cfg), 0);
    assert_eq!(offset_of!(JpegHwRegs, swreg5_strm_ctrl), 12);
    assert_eq!(offset_of!(JpegHwRegs, swreg15_slice_h), 32);
    assert_eq!(offset_of!(JpegHwRegs, vlc), 36);

    assert_eq!(size_of::<CscRegs>(), 16);
    assert_eq!(offset_of!(CscRegs, swreg411_csc0), 0);
    assert_eq!(offset_of!(CscRegs, swreg414_csc3), 12);

    assert_eq!(size_of::<H264HwRegs>(), 48);
    assert_eq!(offset_of!(H264HwRegs, swreg7_ctrl4), 20);
    assert_eq!(offset_of!(H264HwRegs, swreg314_out_stride), 44);

    assert_eq!(size_of::<HevcHwRegs>(), 48);
    assert_eq!(offset_of!(HevcHwRegs, swreg12_cb_cfg), 32);
    assert_eq!(offset_of!(HevcHwRegs, swreg314_out_stride), 40);

    assert_eq!(size_of::<Vp9HwRegs>(), 48);
    assert_eq!(offset_of!(Vp9HwRegs, swreg20_pic_wh), 32);
    assert_eq!(offset_of!(Vp9HwRegs, swreg314_out_stride), 40);
}

#[test]
fn vc8000d_jpeg_vlc_and_qtable_roundtrip_and_bounds() {
    let ac1: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125];
    let ac2: [u8; 16] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119];
    let dc1: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
    let dc2: [u8; 16] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
    let vlc = pack_jpeg_vlc_regs(&ac1, &ac2, &dc1, &dc2).unwrap();
    let (u_ac1, u_ac2, u_dc1, u_dc2) = unpack_jpeg_vlc_regs(&vlc);
    assert_eq!(u_ac1, ac1);
    assert_eq!(u_ac2, ac2);
    assert_eq!(u_dc1, dc1);
    assert_eq!(u_dc2, dc2);

    // Reject out-of-range AC/DC bitfield counts and symbol sums
    let mut bad_ac = ac1;
    bad_ac[0] = 4; // L1 is 2 bits wide (0..=3)
    assert!(pack_jpeg_vlc_regs(&bad_ac, &ac2, &dc1, &dc2).is_err());
    let mut bad_ac_sum = ac1;
    bad_ac_sum[15] = 126; // sum = 163 > 162
    assert!(pack_jpeg_vlc_regs(&bad_ac_sum, &ac2, &dc1, &dc2).is_err());
    let mut bad_dc = dc1;
    bad_dc[2] = 6; // sum = 13 > 12
    assert!(pack_jpeg_vlc_regs(&ac1, &ac2, &bad_dc, &dc2).is_err());

    // SWREG5 / SWREG7 packing & edge fill logic
    let (fr, fb) = jpeg_edge_fill_flags(24, 24, JpegSampling::Yuv444);
    assert!(fr && fb);
    let (fr2, fb2) = jpeg_edge_fill_flags(24, 24, JpegSampling::Yuv420);
    assert!(!fr2 && !fb2);
    let sw5 = pack_jpeg_swreg5(
        24,
        3,
        JpegSampling::Yuv420,
        false,
        true,
        true,
        true,
        true,
        true,
    )
    .unwrap();
    assert_eq!(unpack_jpeg_swreg5_mode(sw5).unwrap(), JpegSampling::Yuv420);
    assert_eq!(sw5 >> 25, 24);
    assert_eq!((sw5 >> 11) & 3, 3);
    assert!(
        pack_jpeg_swreg5(
            0,
            1,
            JpegSampling::Yuv420,
            false,
            true,
            false,
            false,
            false,
            false
        )
        .is_err()
    );
    assert!(
        pack_jpeg_swreg5(
            128,
            3,
            JpegSampling::Yuv420,
            false,
            true,
            false,
            false,
            false,
            false
        )
        .is_err()
    );

    // Hardware qtable_base binary blob packing (412 B for 1-comp, 540 B for 3-comp)
    let mut q_zz = [0u8; 64];
    for (i, slot) in q_zz.iter_mut().enumerate() {
        *slot = (i as u8) + 1;
    }
    let ac1_vals = [0x01u8; 162];
    let ac2_vals = [0x02u8; 162];
    let dc1_vals = [0x03u8; 12];
    let dc2_vals = [0x04u8; 12];

    let mut blob1 = [0u8; JPEG_QTABLE_1COMP_BYTES];
    let n1 = pack_vc8000d_jpeg_qtable_blob(
        1,
        &q_zz,
        None,
        None,
        &ac1_vals,
        &[],
        &dc1_vals,
        &[],
        &mut blob1,
    )
    .unwrap();
    assert_eq!(n1, JPEG_QTABLE_1COMP_BYTES);

    let mut blob3 = [0u8; JPEG_QTABLE_3COMP_BYTES];
    let n3 = pack_vc8000d_jpeg_qtable_blob(
        3,
        &q_zz,
        Some(&q_zz),
        Some(&q_zz),
        &ac1_vals,
        &ac2_vals,
        &dc1_vals,
        &dc2_vals,
        &mut blob3,
    )
    .unwrap();
    assert_eq!(n3, JPEG_QTABLE_3COMP_BYTES);

    let mut unpacked = [0u8; JPEG_QTABLE_3COMP_BYTES];
    unpack_vc8000d_jpeg_qtable_words(&blob3, &mut unpacked).unwrap();
    // Zigzag index 2 -> raster index 8 (row 1, col 0), value = 3
    assert_eq!(unpacked[8], 3);
    assert_eq!(unpacked[192], 0x01);
    assert_eq!(unpacked[192 + 162], 0x02);
    assert_eq!(unpacked[192 + 324], 0x03);
    assert_eq!(unpacked[192 + 324 + 12], 0x04);

    // Zero quant entry must fail closed
    let mut zero_q = q_zz;
    zero_q[17] = 0;
    assert!(
        pack_vc8000d_jpeg_qtable_blob(1, &zero_q, None, None, &[], &[], &[], &[], &mut blob1)
            .is_err()
    );
}

#[test]
fn vc8000d_csc_scale_and_video_regs() {
    let csc601f = CscStandard::Bt601Full.pack_regs();
    assert_eq!(csc601f.swreg411_csc0, 0);
    assert_eq!(csc601f.swreg412_csc1, 0x4000_4000);
    assert_eq!(csc601f.swreg413_csc2, 0x2DB4_59BA);
    assert_eq!(csc601f.swreg414_csc3, 0x7168_1606);

    let csc709l = CscStandard::Bt709Limited.pack_regs();
    assert_eq!(csc709l.swreg411_csc0, 16);
    assert_eq!(csc709l.swreg412_csc1, 0x4A85_4A85);

    // PP scaling bounds (<= 3x upscale)
    let sc = pack_pp_scale_regs(320, 240, 160, 120, 1, 0, true).unwrap();
    assert_eq!(sc.hor_scale_mode, 2);
    assert_eq!(sc.ver_scale_mode, 2);
    assert!(pack_pp_scale_regs(100, 100, 301, 100, 1, 0, true).is_err());

    // H.264 / HEVC / VP9 register packers
    let h264 = H264PicParams {
        width_px: 1920,
        height_px: 1080,
        stream_len: 4096,
        strm_start_bit: 0,
        bit_depth_luma: 8,
        bit_depth_chroma: 8,
        monochrome: false,
        mbaff: false,
        write_mvs: true,
        cabac: true,
        direct_8x8_inference: true,
        transform_8x8_mode: true,
        constrained_intra_pred: false,
        deblocking_filter_ctrl: true,
        scaling_matrix_present: false,
        weighted_pred: true,
        weighted_bipred_idc: 2,
        idr_pic: true,
        frame_num: 0,
        frame_num_len: 4,
        pps_id: 0,
        ref_idx0_active: 3,
        ref_idx1_active: 1,
        pic_init_qp: 26,
        chroma_qp_index_offset: -2,
        second_chroma_qp_index_offset: -2,
        refer_lterm_mask: 0,
        refer_valid_mask: 0x0F,
        y_stride: 1920,
        c_stride: 1920,
    }
    .pack_regs()
    .unwrap();
    assert_eq!(h264.swreg3_dec_ctrl0 >> 27, DecMode::H264H10p as u32);
    assert_ne!(h264.swreg7_ctrl4 & (1 << 31), 0); // CABAC

    let hevc = HevcPicParams {
        width_px: 3840,
        height_px: 2160,
        stream_len: 8192,
        bit_depth_luma: 10,
        bit_depth_chroma: 10,
        monochrome: false,
        min_cb_log2: 3,
        max_cb_log2: 6,
        min_trb_log2: 2,
        max_trb_log2: 5,
        max_intra_hierdepth: 2,
        max_inter_hierdepth: 2,
        amp_enabled: true,
        sao_enabled: true,
        pcm_enabled: false,
        pcm_loop_filter_disabled: false,
        pcm_bit_depth_luma: 0,
        pcm_bit_depth_chroma: 0,
        scaling_list_enabled: false,
        temporal_mvp_enabled: true,
        sign_data_hiding: true,
        cu_qp_delta_enabled: true,
        diff_cu_qp_delta_depth: 1,
        transquant_bypass_enabled: false,
        constrained_intra_pred: false,
        deblocking_filter_ctrl: true,
        weighted_pred: false,
        weighted_bipred: false,
        parallel_merge_level: 2,
        init_qp: 26,
        cb_qp_offset: 0,
        cr_qp_offset: 0,
        num_ref_idx_l0_active: 4,
        num_ref_idx_l1_active: 2,
        y_stride: 7680,
        c_stride: 7680,
    }
    .pack_regs()
    .unwrap();
    assert_eq!(hevc.swreg3_dec_ctrl0 >> 27, DecMode::Hevc as u32);
    assert_eq!((hevc.swreg2_dev_cfg >> 12) & 0xF, 0); // HEVC tab_swap == 0
    assert_eq!((hevc.swreg8_ctrl5 >> 6) & 3, 2); // 10-bit luma

    let vp9 = Vp9PicParams {
        width_px: 1280,
        height_px: 720,
        stream_len: 2048,
        bit_depth: 8,
        keyframe_or_intra_only: true,
        loop_filter_level: 14,
        loop_filter_sharpness: 2,
        base_q_idx: 80,
        tile_cols_log2: 2,
        tile_rows_log2: 0,
        interp_filter: 0,
        tx_mode: 4,
        ref_mode: 0,
        allow_high_precision_mv: false,
        use_prev_frame_mvs: false,
        y_stride: 1280,
        c_stride: 1280,
    }
    .pack_regs()
    .unwrap();
    assert_eq!(vp9.swreg3_dec_ctrl0 >> 27, DecMode::Vp9 as u32);
    assert_eq!(vp9.swreg14_lf, (14 << 8) | 80);
    assert_eq!(vp9.swreg20_pic_wh, (320 << 16) | 180);
}

#[test]
fn rreg_and_jump_exclusive_ends_and_mmio_forms_are_checked_on_input_and_output() {
    let sob = sm0_sob_cfg_addr(0).unwrap();
    use CbError::{Alignment, Bounds};
    for (dst, count, fix, expected) in [
        (u64::MAX - 3, 2, false, Err(Bounds)),
        (u64::MAX - 4095, 1024, true, Err(Bounds)),
        (CFG_BASE - 16, 8, true, Err(Bounds)),
        (CFG_BASE - 16, 4, true, Ok(())),
        (CFG_BASE, 4, true, Err(Bounds)),
        (sob - 16, 4, true, Err(Bounds)),
        (sob, 4, true, Ok(())),
        (sob + 4, 4, true, Err(Alignment)),
        (sob, 4, false, Err(Bounds)),
        (sob, 1, true, Err(Bounds)),
        (sob + 32768 - 16, 4, true, Ok(())),
        (sob + 32768, 4, true, Err(Bounds)),
        (CFG_BASE + 0x0800_0000, 2, false, Ok(())),
    ] {
        let mut buf = [0; 32];
        let mut w = CbWriter::new(&mut buf);
        assert_eq!(w.rreg(REG_DUMMY0, count, fix, dst), expected);
        assert_eq!(w.len(), if expected.is_ok() { 16 } else { 0 });
        let mut w = CbWriter::new(&mut buf);
        w.rreg(REG_DUMMY0, count, fix, 0x1000).unwrap();
        w.jmp(0, 0, 1, true, false).unwrap();
        buf[4..12].copy_from_slice(&dst.to_le_bytes());
        assert_eq!(validate_cb(&buf, false).map(|_| ()), expected);
    }
    for (dst, qwords, expected) in [
        (u64::MAX - 63, 16, Err(Bounds)),
        (CFG_BASE, 8, Err(Bounds)),
        (CFG_BASE - 64, 8, Ok(())),
        (CFG_BASE - 64, 9, Err(Bounds)),
        (0x1000, 0, Err(Bounds)),
    ] {
        let mut buf = [0; 16];
        let mut w = CbWriter::new(&mut buf);
        assert_eq!(w.jmp(dst, qwords, 1, false, true), expected);
        assert_eq!(w.len(), if expected.is_ok() { 16 } else { 0 });
        CbWriter::new(&mut buf)
            .jmp(0x1000, 1, 1, false, true)
            .unwrap();
        buf[..2].copy_from_slice(&qwords.to_le_bytes());
        buf[4..12].copy_from_slice(&dst.to_le_bytes());
        assert_eq!(validate_cb(&buf, false).map(|_| ()), expected);
    }
}
