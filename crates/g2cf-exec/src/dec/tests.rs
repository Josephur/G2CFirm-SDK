// SPDX-License-Identifier: MIT OR Apache-2.0
use super::driver::{
    DeviceDecInfo, HL_WAIT_CS_STATUS_COMPLETED, HL_WAIT_CS_STATUS_TIMEDOUT, VcmdTransport,
    WaitOutcome, run_verified_plan,
};
use super::jpeg::{decode_baseline_jpeg, encode_baseline_jpeg, format_planes, parse_header};
use super::sim::{GuardedRegion, InjectFault, SimCodecCfg, SimDevice};
use super::video_hdr::{
    inspect_h264_annexb, inspect_hevc_annexb, inspect_vp9_ivf, plan_h264_annexb, plan_hevc_annexb,
    plan_vp9_ivf,
};
use super::*;
use g2cf_proto::dec::codec::unpack_jpeg_swreg5_mode;
use g2cf_proto::dec::vcmd;
use g2cf_proto::dec::vsi::{CropRect, CscStandard, JpegSampling, PixelFormat, SurfaceDesc};
use g2cf_proto::dec::{
    CapabilityLevel, DecCore, JPEG_QTABLE_1COMP_BYTES, JPEG_QTABLE_3COMP_BYTES,
    JPEG_QTABLE_ALIGNED_BYTES, VC8000D_HW_PRODUCT_ID, sm0_sob_cfg_addr,
};

fn synthetic_yuv_pattern(w: u32, h: u32) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let n = (w as usize) * (h as usize);
    let mut y = vec![0u8; n];
    let mut u = vec![128u8; n];
    let mut v = vec![128u8; n];
    for row in 0..h {
        for col in 0..w {
            let i = (row * w + col) as usize;
            y[i] = ((row * 7 + col * 5 + 32) & 0xFF) as u8;
            u[i] = (96 + ((col * 3) & 0x3F)) as u8;
            v[i] = (144 + ((row * 3) & 0x3F)) as u8;
        }
    }
    (y, u, v)
}

#[test]
fn probe_plan_and_rreg_to_sob_execute_cleanly() {
    let core = DecCore::new(0).unwrap();
    let cb_va = 0xFFF0_0000_0010_0000;
    let status_va = 0xFFF0_0000_0010_2000;
    let cb_span = PinnedSpan::new(cb_va, 4096, false).unwrap();
    let status_span = PinnedSpan::new(status_va, 4096, true).unwrap();

    // SOB 4 has 16-byte aligned address (NIC-400 compliant).
    let plan =
        VcmdPlan::build_probe(core, 0x3FF, cb_span, status_span, Some((4, 0x000C_0DE0))).unwrap();
    assert_eq!(plan.capability, CapabilityLevel::RegisterProbe);

    let mut sim = SimDevice::new(core);
    sim.sob_base_va = sm0_sob_cfg_addr(0).unwrap();

    let mut cb_reg = GuardedRegion::new(cb_va, 4096, 64, false);
    cb_reg.payload_mut()[..plan.cb_bytes.len()].copy_from_slice(&plan.cb_bytes);
    let mut st_reg = GuardedRegion::new(status_va, 4096, 64, true);
    st_reg.poison_u32();

    sim.add_region(cb_reg).unwrap();
    sim.add_region(st_reg).unwrap();

    let report = sim.execute_plan(&plan).unwrap();
    assert_eq!(report.observed_cb_id, 1);
    assert_eq!(report.exe_cmdbuf_count, 1); // RREG precedes the terminal JMP.
    assert_eq!(sim.vcmd_regs[3], 2);
    assert_eq!(sim.vcmd_regs[24], 2);
    assert_eq!(sim.vcmd_regs[26], 1); // Tier A HL-225 retains the active ID.
    assert_eq!(report.fault_code, 0);
    assert_eq!(sim.sobs[4], 0x000C_0DE0);
    assert_eq!(sim.normal_irq_count, 1);
    assert_eq!(sim.abnormal_irq_count, 0);

    // Non-16B-aligned SOB (SOB 1) fails closed per NIC-400 ECO.
    assert!(matches!(
        VcmdPlan::build_probe(core, 0x3FF, cb_span, status_span, Some((1, 1))),
        Err(Error::CommandBuffer(vcmd::CbError::Alignment))
    ));
}

#[test]
fn linked_probe_rejects_redirected_or_stale_commands_before_sob() {
    let core = DecCore::new(0).unwrap();
    let cb = 0xFFF0_0000_0010_0000;
    let status = cb + 8192;
    let plan = VcmdPlan::build_probe(
        core,
        0x3ff,
        PinnedSpan::new(cb, 4096, false).unwrap(),
        PinnedSpan::new(status, 4096, true).unwrap(),
        Some((4, 42)),
    )
    .unwrap();
    assert_eq!((plan.first_cb_bytes, plan.cb_bytes.len()), (72, 160));
    let mut sim = SimDevice::new(core);
    sim.sob_base_va = sm0_sob_cfg_addr(0).unwrap();
    sim.add_region(GuardedRegion::new(cb, 4096, 64, false))
        .unwrap();
    sim.add_region(GuardedRegion::new(status, 4096, 64, true))
        .unwrap();
    // Even changing both the staged bytes and the proposed plan must
    // reject bad links, a non-zero gap or a missing/early completion IRQ.
    for (offset, bit) in [
        (42, 5),  // SOB store length 4 -> 1
        (59, 2),  // early IRQ
        (60, 64), // redirected second CB
        (72, 1),  // non-zero alignment gap
        (140, 1), // second RREG reserved word
        (147, 2), // no terminal IRQ
        (156, 1), // unexpected terminal next ID
    ] {
        let mut bad = plan.clone();
        bad.cb_bytes[offset] ^= bit;
        sim.regions[0].payload_mut()[..160].copy_from_slice(&bad.cb_bytes);
        assert!(sim.execute_plan(&bad).is_err(), "offset {offset}");
        assert_eq!(sim.sobs[4], 0);
    }
    assert_eq!(sim.execute_plan(&plan), Err(Error::BufferOwnership));
    sim.regions[0].payload_mut()[..160].copy_from_slice(&plan.cb_bytes);
    sim.regions[0].writable = true;
    assert_eq!(sim.execute_plan(&plan), Err(Error::BufferOwnership));
    sim.regions[0].writable = false;
    sim.execute_plan(&plan).unwrap();
    sim.step_budget = sim.steps_executed;
    sim.execute_plan(&plan).unwrap();
    assert_eq!(sim.sobs[4], 42);
    // A bare (non-plan) CB can opt out of interrupts. It must not inherit
    // a stale JMP from the preceding pair or synthesize one at return.
    sim.regions[0].payload_mut()[147] ^= 2;
    sim.vcmd_regs[20] = cb as u32;
    sim.vcmd_regs[21] = (cb >> 32) as u32;
    sim.vcmd_regs[22] = plan.first_cb_bytes / 8;
    sim.vcmd_regs[16] = vcmd::CTRL_START_TRIGGER;
    sim.vcmd_regs[3] = 0;
    sim.run_engine().unwrap();
    assert_eq!(sim.vcmd_regs[17], 0);
    assert_eq!(sim.normal_irq_count, 2);
}

#[test]
fn baseline_jpeg_vcmd_sim_matches_oracle_across_samplings_crop_and_rgb() {
    let cases = [
        (
            24u32,
            16u32,
            JpegSampling::Yuv400,
            0u16,
            PixelFormat::Gray8,
            None,
        ),
        (
            32,
            24,
            JpegSampling::Yuv420,
            2,
            PixelFormat::Nv12,
            Some((
                CropRect {
                    start_x: 4,
                    start_y: 4,
                    width: 20,
                    height: 12,
                },
                PixelFormat::Rgb24Packed,
            )),
        ),
        (
            28,
            18, // non-MCU-aligned dimensions!
            JpegSampling::Yuv444,
            3,
            PixelFormat::Yuv444p,
            Some((
                CropRect {
                    start_x: 3,
                    start_y: 2,
                    width: 17,
                    height: 11,
                },
                PixelFormat::Rgb24Planar,
            )),
        ),
        (32, 16, JpegSampling::Yuv422, 0, PixelFormat::Yuv422p, None),
    ];

    for (idx, &(w, h, samp, dri, dec_fmt, pp_cfg)) in cases.iter().enumerate() {
        let (y, u, v) = synthetic_yuv_pattern(w, h);
        let jpg = encode_baseline_jpeg(w, h, samp, dri, &y, &u, &v).unwrap();
        let oracle = decode_baseline_jpeg(&jpg).unwrap();
        assert_eq!(oracle.width, w);
        assert_eq!(oracle.height, h);
        assert_eq!(oracle.sampling, samp);

        let core = DecCore::new((idx as u32) % 10).unwrap();
        let cb_va = 0xFFF0_0000_0020_0000;
        let st_va = 0xFFF0_0000_0020_2000;
        let vsi_va = 0xFFF0_0000_0020_4000;
        let strm_va = 0xFFF0_0000_0020_6000;
        let qtbl_va = 0xFFF0_0000_0020_A000;

        let y_stride = w + 16; // explicit non-dense custom stride!
        let c_stride = match dec_fmt {
            PixelFormat::Gray8 => 0,
            PixelFormat::Nv12 | PixelFormat::Yuv444p => w + 16,
            PixelFormat::Yuv420p | PixelFormat::Yuv422p => (w / 2) + 8,
            _ => unreachable!(),
        };
        let p0_bytes = u64::from(y_stride) * u64::from(h);
        let c_h = match dec_fmt {
            PixelFormat::Gray8 => 0,
            PixelFormat::Nv12 | PixelFormat::Yuv420p => h / 2,
            _ => h,
        };
        let p1_bytes = u64::from(c_stride) * u64::from(c_h);
        let p2_bytes = if matches!(
            dec_fmt,
            PixelFormat::Yuv420p | PixelFormat::Yuv422p | PixelFormat::Yuv444p
        ) {
            p1_bytes
        } else {
            0
        };

        let p0_va = 0xFFF0_0000_0021_0000;
        let p1_va = if p1_bytes > 0 {
            0xFFF0_0000_0022_0000
        } else {
            0
        };
        let p2_va = if p2_bytes > 0 {
            0xFFF0_0000_0023_0000
        } else {
            0
        };

        let direct_surf = SurfaceDesc {
            format: dec_fmt as u32,
            width: w,
            height: h,
            y_stride,
            c_stride,
            reserved: 0,
            plane0_va: p0_va,
            plane1_va: p1_va,
            plane2_va: p2_va,
            plane0_bytes: p0_bytes,
            plane1_bytes: p1_bytes,
            plane2_bytes: p2_bytes,
        };

        let pp0_tuple = pp_cfg.map(|(crop, pfmt)| {
            let py_s = if pfmt == PixelFormat::Rgb24Packed {
                crop.width * 3 + 12
            } else {
                crop.width + 8
            };
            let pc_s = if pfmt == PixelFormat::Rgb24Planar {
                crop.width + 8
            } else {
                0
            };
            let pp0_b = u64::from(py_s) * u64::from(crop.height);
            let pp1_b = if pc_s > 0 {
                u64::from(pc_s) * u64::from(crop.height)
            } else {
                0
            };
            (
                SurfaceDesc {
                    format: pfmt as u32,
                    width: crop.width,
                    height: crop.height,
                    y_stride: py_s,
                    c_stride: pc_s,
                    reserved: 0,
                    plane0_va: 0xFFF0_0000_0024_0000,
                    plane1_va: if pp1_b > 0 { 0xFFF0_0000_0025_0000 } else { 0 },
                    plane2_va: if pp1_b > 0 { 0xFFF0_0000_0026_0000 } else { 0 },
                    plane0_bytes: pp0_b,
                    plane1_bytes: pp1_b,
                    plane2_bytes: pp1_b,
                },
                crop,
            )
        });

        let (plan, info) = VcmdPlan::build_jpeg_decode(
            core,
            0x3FF,
            &jpg,
            PinnedSpan::new(cb_va, 4096, false).unwrap(),
            PinnedSpan::new(st_va, 4096, true).unwrap(),
            PinnedSpan::new(vsi_va, 64, true).unwrap(),
            PinnedSpan::new(strm_va, jpg.len() as u64, false).unwrap(),
            PinnedSpan::new(qtbl_va, 256, false).unwrap(),
            Some(direct_surf),
            pp0_tuple,
        )
        .unwrap();
        assert_eq!(info.sampling, samp);
        assert_eq!(
            plan.capability,
            CapabilityLevel::SimulatedWithUnverifiedTableLayout
        );

        let mut sim = SimDevice::new(core);
        // Exercise the original simplified JPEG plan explicitly.
        sim.legacy_jpeg_256 = true;
        sim.codec_cfg = SimCodecCfg {
            dec_out_fmt: Some(dec_fmt),
            dec_out_plane2_va: p2_va,
            pp0_in_fmt: None,
            pp0_in_plane2_va: 0,
            pp0_out_fmt: pp_cfg.map(|(_, f)| f),
            pp0_out_plane2_va: pp0_tuple.map_or(0, |(s, _)| s.plane2_va),
        };

        let mut cb_reg = GuardedRegion::new(cb_va, 4096, 64, false);
        cb_reg.payload_mut()[..plan.cb_bytes.len()].copy_from_slice(&plan.cb_bytes);
        let mut st_reg = GuardedRegion::new(st_va, 4096, 64, true);
        st_reg.poison_u32();
        let mut vsi_reg = GuardedRegion::new(vsi_va, 64, 64, true);
        vsi_reg.poison_u32();
        let mut strm_reg = GuardedRegion::new(strm_va, jpg.len(), 64, false);
        strm_reg.payload_mut().copy_from_slice(&jpg);
        let qtbl_reg = GuardedRegion::new(qtbl_va, 256, 64, false);

        sim.add_region(cb_reg).unwrap();
        sim.add_region(st_reg).unwrap();
        sim.add_region(vsi_reg).unwrap();
        sim.add_region(strm_reg).unwrap();
        sim.add_region(qtbl_reg).unwrap();

        let p0_idx = sim
            .add_region(GuardedRegion::new(p0_va, p0_bytes as usize, 64, true))
            .unwrap();
        let p1_idx = if p1_bytes > 0 {
            Some(
                sim.add_region(GuardedRegion::new(p1_va, p1_bytes as usize, 64, true))
                    .unwrap(),
            )
        } else {
            None
        };
        let p2_idx = if p2_bytes > 0 {
            Some(
                sim.add_region(GuardedRegion::new(p2_va, p2_bytes as usize, 64, true))
                    .unwrap(),
            )
        } else {
            None
        };

        let pp_indices = pp0_tuple.map(|(s, _)| {
            let i0 = sim
                .add_region(GuardedRegion::new(
                    s.plane0_va,
                    s.plane0_bytes as usize,
                    64,
                    true,
                ))
                .unwrap();
            let i1 = if s.plane1_bytes > 0 {
                Some(
                    sim.add_region(GuardedRegion::new(
                        s.plane1_va,
                        s.plane1_bytes as usize,
                        64,
                        true,
                    ))
                    .unwrap(),
                )
            } else {
                None
            };
            let i2 = if s.plane2_bytes > 0 {
                Some(
                    sim.add_region(GuardedRegion::new(
                        s.plane2_va,
                        s.plane2_bytes as usize,
                        64,
                        true,
                    ))
                    .unwrap(),
                )
            } else {
                None
            };
            (i0, i1, i2)
        });

        let report = sim.execute_plan(&plan).unwrap();
        assert_eq!(report.strm_end_offset as usize, jpg.len());

        let (exp0, exp1, exp2) = format_planes(
            &oracle,
            CropRect {
                start_x: 0,
                start_y: 0,
                width: w,
                height: h,
            },
            dec_fmt,
            y_stride,
            c_stride,
        )
        .unwrap();
        assert_eq!(sim.regions[p0_idx].payload(), exp0.as_slice());
        if let Some(i1) = p1_idx {
            assert_eq!(sim.regions[i1].payload(), exp1.as_slice());
        }
        if let Some(i2) = p2_idx {
            assert_eq!(sim.regions[i2].payload(), exp2.as_slice());
        }
        if let (Some((s, crop)), Some((i0, i1, i2))) = (pp0_tuple, pp_indices) {
            let (ep0, ep1, ep2) = format_planes(
                &oracle,
                crop,
                PixelFormat::from_u32(s.format).unwrap(),
                s.y_stride,
                s.c_stride,
            )
            .unwrap();
            assert_eq!(sim.regions[i0].payload(), ep0.as_slice());
            if let Some(ix) = i1 {
                assert_eq!(sim.regions[ix].payload(), ep1.as_slice());
            }
            if let Some(ix) = i2 {
                assert_eq!(sim.regions[ix].payload(), ep2.as_slice());
            }
        }
    }
}

#[test]
fn standalone_raw_pp_crop_stride_and_color_convert() {
    let core = DecCore::new(8).unwrap(); // PCIe shared DEC0
    let (y, u, v) = synthetic_yuv_pattern(32, 24);
    let src_full = super::jpeg::DecodedYuv444 {
        width: 32,
        height: 24,
        sampling: JpegSampling::Yuv444,
        y,
        u,
        v,
        consumed_bytes: 0,
    };
    let (in_p0, in_p1, _) = format_planes(
        &src_full,
        CropRect {
            start_x: 0,
            start_y: 0,
            width: 32,
            height: 24,
        },
        PixelFormat::Nv12,
        48,
        48,
    )
    .unwrap();
    let crop = CropRect {
        start_x: 6,
        start_y: 4,
        width: 18,
        height: 12,
    };
    let input = SurfaceDesc {
        format: PixelFormat::Nv12 as u32,
        width: 32,
        height: 24,
        y_stride: 48,
        c_stride: 48,
        reserved: 0,
        plane0_va: 0xFFF0_0000_0031_0000,
        plane1_va: 0xFFF0_0000_0032_0000,
        plane2_va: 0,
        plane0_bytes: in_p0.len() as u64,
        plane1_bytes: in_p1.len() as u64,
        plane2_bytes: 0,
    };
    let output = SurfaceDesc {
        format: PixelFormat::Rgb24Packed as u32,
        width: crop.width,
        height: crop.height,
        y_stride: crop.width * 3 + 10,
        c_stride: 0,
        reserved: 0,
        plane0_va: 0xFFF0_0000_0033_0000,
        plane1_va: 0,
        plane2_va: 0,
        plane0_bytes: u64::from(crop.width * 3 + 10) * u64::from(crop.height),
        plane1_bytes: 0,
        plane2_bytes: 0,
    };

    let cb_va = 0xFFF0_0000_0030_0000;
    let st_va = 0xFFF0_0000_0030_2000;
    let vsi_va = 0xFFF0_0000_0030_4000;
    let plan = VcmdPlan::build_raw_pp(
        core,
        0x3FF,
        PinnedSpan::new(cb_va, 4096, false).unwrap(),
        PinnedSpan::new(st_va, 4096, true).unwrap(),
        PinnedSpan::new(vsi_va, 64, true).unwrap(),
        input,
        crop,
        output,
    )
    .unwrap();

    let mut sim = SimDevice::new(core);
    sim.codec_cfg = SimCodecCfg {
        dec_out_fmt: None,
        dec_out_plane2_va: 0,
        pp0_in_fmt: Some(PixelFormat::Nv12),
        pp0_in_plane2_va: 0,
        pp0_out_fmt: Some(PixelFormat::Rgb24Packed),
        pp0_out_plane2_va: 0,
    };
    let mut cb_reg = GuardedRegion::new(cb_va, 4096, 64, false);
    cb_reg.payload_mut()[..plan.cb_bytes.len()].copy_from_slice(&plan.cb_bytes);
    let mut st_reg = GuardedRegion::new(st_va, 4096, 64, true);
    st_reg.poison_u32();
    let mut vsi_reg = GuardedRegion::new(vsi_va, 64, 64, true);
    vsi_reg.poison_u32();
    let mut r_in0 = GuardedRegion::new(input.plane0_va, in_p0.len(), 64, false);
    r_in0.payload_mut().copy_from_slice(&in_p0);
    let mut r_in1 = GuardedRegion::new(input.plane1_va, in_p1.len(), 64, false);
    r_in1.payload_mut().copy_from_slice(&in_p1);

    sim.add_region(cb_reg).unwrap();
    sim.add_region(st_reg).unwrap();
    sim.add_region(vsi_reg).unwrap();
    sim.add_region(r_in0).unwrap();
    sim.add_region(r_in1).unwrap();
    let out_idx = sim
        .add_region(GuardedRegion::new(
            output.plane0_va,
            output.plane0_bytes as usize,
            64,
            true,
        ))
        .unwrap();

    sim.execute_plan(&plan).unwrap();

    // Verify against independent NV12->YUV444->crop->RGB24 oracle.
    let mut nv_u = vec![0u8; 32 * 24];
    let mut nv_v = vec![0u8; 32 * 24];
    for row in 0..24usize {
        for col in 0..32usize {
            nv_u[row * 32 + col] = in_p1[(row / 2) * 48 + (col & !1)];
            nv_v[row * 32 + col] = in_p1[(row / 2) * 48 + (col & !1) + 1];
        }
    }
    let oracle_nv = super::jpeg::DecodedYuv444 {
        width: 32,
        height: 24,
        sampling: JpegSampling::Yuv420,
        y: src_full.y,
        u: nv_u,
        v: nv_v,
        consumed_bytes: 0,
    };
    let (exp_rgb, _, _) = format_planes(
        &oracle_nv,
        crop,
        PixelFormat::Rgb24Packed,
        output.y_stride,
        0,
    )
    .unwrap();
    assert_eq!(sim.regions[out_idx].payload(), exp_rgb.as_slice());
    let mut changed = plan.clone();
    let rgb = CscStandard::Bt601Full.pack_regs();
    let off = changed
        .cb_bytes
        .windows(4)
        .position(|w| w == rgb.swreg413_csc2.to_le_bytes())
        .unwrap();
    changed.cb_bytes[off] ^= 1;
    sim.regions[0].payload_mut()[off] ^= 1;
    sim.regions[out_idx].payload_mut().fill(0xa6);
    assert_eq!(sim.execute_plan(&changed), Err(Error::Surface));
    assert!(sim.regions[out_idx].payload().iter().all(|&b| b == 0xa6));
}

#[test]
fn video_headers_plan_metadata_and_fail_closed_on_execution() {
    // Minimal H.264 Baseline SPS (1920x1080 = 120x68 MBs with bottom crop 8px = 4 units)
    let h264_sps: &[u8] = &[
        0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0xC0, 0x28, 0xD9, 0x00, 0x78, 0x02, 0x27, 0xE5, 0xC0,
        0x44, 0x00, 0x00, 0x03, 0x00, 0x04, 0x00, 0x00, 0x03, 0x00, 0xF0, 0x3C, 0x60, 0xC6, 0x58,
    ];
    let h264 = inspect_h264_annexb(h264_sps).unwrap();
    assert_eq!(h264.width, 1920);
    assert_eq!(h264.height, 1080);
    assert_eq!(h264.bit_depth, 8);
    assert_eq!(h264.capability, CapabilityLevel::MetadataAndRegisterMapOnly);
    assert_eq!(h264.ensure_executable(), Err(Error::UnsupportedCodec));

    // Minimal VP9 IVF header (1280x720)
    let mut ivf = [0u8; 32];
    ivf[0..4].copy_from_slice(b"DKIF");
    ivf[6..8].copy_from_slice(&32u16.to_le_bytes());
    ivf[8..12].copy_from_slice(b"VP90");
    ivf[12..14].copy_from_slice(&1280u16.to_le_bytes());
    ivf[14..16].copy_from_slice(&720u16.to_le_bytes());
    let vp9 = inspect_vp9_ivf(&ivf).unwrap();
    assert_eq!(vp9.width, 1280);
    assert_eq!(vp9.height, 720);
    assert_eq!(vp9.ensure_executable(), Err(Error::UnsupportedCodec));

    // Truncated / bogus headers fail closed
    assert_eq!(inspect_h264_annexb(&[0, 0, 1, 0x67]), Err(Error::Bitstream));
    assert_eq!(inspect_hevc_annexb(&[0, 0, 1, 0x42]), Err(Error::Bitstream));
    assert_eq!(inspect_vp9_ivf(&[0; 16]), Err(Error::Bitstream));
}

#[test]
fn fault_injection_and_stale_status_fail_closed() {
    let core = DecCore::new(0).unwrap();
    let cb_va = 0xFFF0_0000_0040_0000;
    let st_va = 0xFFF0_0000_0040_2000;
    let plan = VcmdPlan::build_probe(
        core,
        0x3FF,
        PinnedSpan::new(cb_va, 4096, false).unwrap(),
        PinnedSpan::new(st_va, 4096, true).unwrap(),
        None,
    )
    .unwrap();

    for inj in [
        InjectFault::VcmdBusErr,
        InjectFault::VcmdTimeout,
        InjectFault::VcmdAbort,
        InjectFault::BrdgHbwWrViol,
        InjectFault::SkipStatusDump,
    ] {
        let mut sim = SimDevice::new(core);
        sim.inject_fault = inj;
        let mut cb_reg = GuardedRegion::new(cb_va, 4096, 64, false);
        cb_reg.payload_mut()[..plan.cb_bytes.len()].copy_from_slice(&plan.cb_bytes);
        let mut st_reg = GuardedRegion::new(st_va, 4096, 64, true);
        st_reg.poison_u32();
        sim.add_region(cb_reg).unwrap();
        sim.add_region(st_reg).unwrap();
        if inj == InjectFault::SkipStatusDump {
            sim.inject_fault = InjectFault::None;
            sim.execute_plan(&plan).unwrap();
            sim.inject_fault = inj;
        }

        assert!(
            sim.execute_plan(&plan).is_err(),
            "fault {inj:?} must fail closed"
        );
    }

    // Corrupted JPEG bitstream fails closed cleanly
    let (y, u, v) = synthetic_yuv_pattern(16, 16);
    let mut bad_jpg = encode_baseline_jpeg(16, 16, JpegSampling::Yuv420, 0, &y, &u, &v).unwrap();
    bad_jpg.truncate(bad_jpg.len() - 4); // drop EOI / entropy tail
    assert!(decode_baseline_jpeg(&bad_jpg).is_err());
}

struct MockDriverTransport {
    core: DecCore,
    regs: [u32; 68],
    reset_sticks: bool,
    wait_status: u32,
    write_status_id_on_wait: Option<u32>,
    swreg17_after_wait: u32,
}

impl MockDriverTransport {
    fn new(core: DecCore) -> Self {
        Self {
            core,
            regs: [0; 68],
            reset_sticks: false,
            wait_status: HL_WAIT_CS_STATUS_COMPLETED,
            write_status_id_on_wait: Some(1),
            swreg17_after_wait: vcmd::IRQ_JMP,
        }
    }
}

impl VcmdTransport for MockDriverTransport {
    fn core(&self) -> DecCore {
        self.core
    }
    fn read_vcmd(&self, reg_offset: u16) -> Result<u32> {
        Ok(self.regs[(reg_offset / 4) as usize])
    }
    fn write_vcmd(&mut self, reg_offset: u16, value: u32) -> Result<()> {
        let idx = (reg_offset / 4) as usize;
        if idx == 17 {
            self.regs[idx] &= !value;
        } else if idx == 16 && (value & vcmd::CTRL_RESET_CORE) != 0 && !self.reset_sticks {
            self.regs[16] = 0; // self-clearing reset bit
        } else {
            self.regs[idx] = value;
        }
        Ok(())
    }
    fn wait_interrupt(
        &mut self,
        user_target_va: u64,
        _expected_target: u64,
        _timeout_us: u64,
    ) -> Result<WaitOutcome> {
        self.regs[15] = g2cf_proto::dec::fault::WorkState::Pend.as_u32();
        self.regs[17] = self.swreg17_after_wait;
        // SAFETY: the preflighted target spans eight bytes and the preceding
        // register dump is owned by this mock for the duration of this call.
        let target = user_target_va as *mut u8;
        unsafe {
            assert_eq!(std::ptr::read_unaligned(target.cast::<u64>()), 0);
            if let Some(id) = self.write_status_id_on_wait {
                for (i, word) in [(0, self.regs[0]), (3, 1), (24, 2), (26, id)] {
                    let addr = target.sub(VcmdPlan::TARGET_ID_OFFSET).add(4 * i);
                    std::ptr::write_unaligned(addr.cast::<u32>(), word.to_le());
                }
            }
        }
        Ok(WaitOutcome {
            status: self.wait_status,
            flags: 0,
            timestamp_nsec: 12345,
        })
    }
}

#[test]
fn mock_driver_enforces_capability_gate_and_lossfree_wait() {
    assert!(
        (DeviceDecInfo {
            device_id: 0x1020,
            decoder_enabled_mask: 0x3FF,
        })
        .validate_gaudi2()
        .is_ok()
    );
    assert!(
        (DeviceDecInfo {
            device_id: 0x1000, // Goya/Gaudi1 rejected
            decoder_enabled_mask: 0x3FF,
        })
        .validate_gaudi2()
        .is_err()
    );

    let core = DecCore::new(2).unwrap();
    let probe = VcmdPlan::build_probe(
        core,
        0x3FF,
        PinnedSpan::new(0xFFF0_0000_0050_0000, 4096, false).unwrap(),
        PinnedSpan::new(0xFFF0_0000_0050_2000, 4096, true).unwrap(),
        None,
    )
    .unwrap();

    let mut status = vec![0u8; 256];
    let mut drv = MockDriverTransport::new(core);
    let rep = run_verified_plan(&mut drv, &probe, &mut status, 1_000_000, 10).unwrap();
    assert_eq!(rep.observed_cb_id, 1);
    assert_eq!(drv.regs[16], 0); // stopped cleanly after completion

    // Capability metadata cannot bless an arbitrary command stream.
    for i in 0..probe.cb_bytes.len() {
        let mut bad = probe.clone();
        bad.cb_bytes[i] ^= 1;
        let mut t = MockDriverTransport::new(core);
        assert_eq!(
            run_verified_plan(&mut t, &bad, &mut status, 10, 5),
            Err(Error::BufferOwnership)
        );
        assert_eq!(t.regs, [0; 68]);
    }
    let mut t = MockDriverTransport::new(core);
    for n in 0..112 {
        assert!(run_verified_plan(&mut t, &probe, &mut status[..n], 10, 5).is_err());
        assert_eq!(t.regs, [0; 68]);
    }
    let mut busy = MockDriverTransport::new(core);
    busy.regs[15] = 1;
    assert_eq!(
        run_verified_plan(&mut busy, &probe, &mut status, 10, 5),
        Err(Error::Completion)
    );
    assert_eq!(busy.regs[16], 0);
    let mut delayed = MockDriverTransport::new(core);
    delayed.swreg17_after_wait = 0;
    assert_eq!(
        run_verified_plan(&mut delayed, &probe, &mut status, 10, 5),
        Err(Error::Completion)
    );
    assert_eq!(delayed.regs[16], 0);

    // Stale status dump (target never updated) fails closed even if wait returns COMPLETED!
    let mut drv_stale = MockDriverTransport::new(core);
    drv_stale.write_status_id_on_wait = None;
    assert_eq!(
        run_verified_plan(&mut drv_stale, &probe, &mut status, 1_000_000, 10),
        Err(Error::Completion)
    );

    // Stuck reset bit fails closed with timeout!
    let mut drv_stuck = MockDriverTransport::new(core);
    drv_stuck.reset_sticks = true;
    assert_eq!(
        run_verified_plan(&mut drv_stuck, &probe, &mut status, 1_000_000, 5),
        Err(Error::Fault(vcmd::IRQ_TIMEOUT))
    );

    // Wait timeout with abnormal VCMD timeout IRQ surfaces DeviceResetRequired!
    let mut drv_to = MockDriverTransport::new(core);
    drv_to.wait_status = HL_WAIT_CS_STATUS_TIMEDOUT;
    drv_to.swreg17_after_wait = vcmd::IRQ_TIMEOUT;
    assert_eq!(
        run_verified_plan(&mut drv_to, &probe, &mut status, 1_000_000, 10),
        Err(Error::Fault(
            g2cf_proto::dec::fault::Severity::DeviceResetRequired as u32
        ))
    );

    // Capability gate MUST block JPEG plan from live driver submission!
    let (y, u, v) = synthetic_yuv_pattern(16, 16);
    let jpg = encode_baseline_jpeg(16, 16, JpegSampling::Yuv400, 0, &y, &u, &v).unwrap();
    let (jpg_plan, _) = VcmdPlan::build_jpeg_decode(
        core,
        0x3FF,
        &jpg,
        PinnedSpan::new(0xFFF0_0000_0060_0000, 4096, false).unwrap(),
        PinnedSpan::new(0xFFF0_0000_0060_2000, 4096, true).unwrap(),
        PinnedSpan::new(0xFFF0_0000_0060_4000, 64, true).unwrap(),
        PinnedSpan::new(0xFFF0_0000_0060_6000, jpg.len() as u64, false).unwrap(),
        PinnedSpan::new(0xFFF0_0000_0060_A000, 256, false).unwrap(),
        Some(SurfaceDesc {
            format: PixelFormat::Gray8 as u32,
            width: 16,
            height: 16,
            y_stride: 16,
            c_stride: 0,
            reserved: 0,
            plane0_va: 0xFFF0_0000_0061_0000,
            plane1_va: 0,
            plane2_va: 0,
            plane0_bytes: 256,
            plane1_bytes: 0,
            plane2_bytes: 0,
        }),
        None,
    )
    .unwrap();
    let mut drv_gate = MockDriverTransport::new(core);
    assert_eq!(
        run_verified_plan(&mut drv_gate, &jpg_plan, &mut status, 1_000_000, 10),
        Err(Error::CapabilityGate(
            CapabilityLevel::SimulatedWithUnverifiedTableLayout
        ))
    );
}

#[test]
fn vc8000d_jpeg_hw_table_plan_all_samplings_and_mismatch_rejection() {
    let cases = [
        (23u32, 19u32, JpegSampling::Yuv400, 0u16, PixelFormat::Gray8),
        (32, 24, JpegSampling::Yuv420, 2, PixelFormat::Nv12),
        (30, 17, JpegSampling::Yuv422, 1, PixelFormat::Yuv422p),
        (29, 21, JpegSampling::Yuv444, 3, PixelFormat::Yuv444p),
        (24, 24, JpegSampling::Yuv440, 0, PixelFormat::Yuv444p),
        (36, 16, JpegSampling::Yuv411, 2, PixelFormat::Yuv444p),
    ];

    for (idx, &(w, h, samp, dri, dec_fmt)) in cases.iter().enumerate() {
        let (y, u, v) = synthetic_yuv_pattern(w, h);
        let jpg = encode_baseline_jpeg(w, h, samp, dri, &y, &u, &v).unwrap();
        let oracle = decode_baseline_jpeg(&jpg).unwrap();

        let core = DecCore::new((idx as u32) % 10).unwrap();
        let cb_va = 0xFFF0_0000_0070_0000;
        let st_va = 0xFFF0_0000_0070_2000;
        let vsi_va = 0xFFF0_0000_0070_4000;
        let strm_va = 0xFFF0_0000_0070_6000;
        let qtbl_va = 0xFFF0_0000_0070_A000;

        let y_stride = w + 8;
        let c_stride = match dec_fmt {
            PixelFormat::Gray8 => 0,
            PixelFormat::Nv12 | PixelFormat::Yuv444p => w + 8,
            PixelFormat::Yuv422p => (w / 2) + 4,
            _ => unreachable!(),
        };
        let c_h = match dec_fmt {
            PixelFormat::Gray8 => 0,
            PixelFormat::Nv12 => h / 2,
            _ => h,
        };
        let p0_bytes = u64::from(y_stride) * u64::from(h);
        let p1_bytes = u64::from(c_stride) * u64::from(c_h);
        let p2_bytes = if matches!(dec_fmt, PixelFormat::Yuv422p | PixelFormat::Yuv444p) {
            p1_bytes
        } else {
            0
        };
        let p0_va = 0xFFF0_0000_0071_0000;
        let p1_va = if p1_bytes > 0 {
            0xFFF0_0000_0072_0000
        } else {
            0
        };
        let p2_va = if p2_bytes > 0 {
            0xFFF0_0000_0073_0000
        } else {
            0
        };

        let direct_surf = SurfaceDesc {
            format: dec_fmt as u32,
            width: w,
            height: h,
            y_stride,
            c_stride,
            reserved: 0,
            plane0_va: p0_va,
            plane1_va: p1_va,
            plane2_va: p2_va,
            plane0_bytes: p0_bytes,
            plane1_bytes: p1_bytes,
            plane2_bytes: p2_bytes,
        };

        let (plan, info, qblob) = VcmdPlan::build_vc8000d_jpeg_decode(
            core,
            0x3FF,
            &jpg,
            PinnedSpan::new(cb_va, 512, false).unwrap(),
            PinnedSpan::new(st_va, 4096, true).unwrap(),
            PinnedSpan::new(vsi_va, 64, true).unwrap(),
            PinnedSpan::new(strm_va, jpg.len() as u64, false).unwrap(),
            PinnedSpan::new(qtbl_va, JPEG_QTABLE_ALIGNED_BYTES as u64, false).unwrap(),
            Some(direct_surf),
            None,
            CscStandard::Bt601Full,
        )
        .unwrap();
        assert_eq!(
            qblob.len(),
            if samp == JpegSampling::Yuv400 {
                JPEG_QTABLE_1COMP_BYTES
            } else {
                JPEG_QTABLE_3COMP_BYTES
            }
        );
        assert_eq!(
            plan.capability,
            CapabilityLevel::SimulatedWithUnverifiedTableLayout
        );

        let mut sim = SimDevice::new(core);
        assert_eq!(sim.vsi_regs[0] >> 16, u32::from(VC8000D_HW_PRODUCT_ID));
        sim.codec_cfg = SimCodecCfg {
            dec_out_fmt: Some(dec_fmt),
            dec_out_plane2_va: p2_va,
            ..SimCodecCfg::default()
        };
        let mut cb_reg = GuardedRegion::new(cb_va, 512, 64, false);
        cb_reg.payload_mut()[..plan.cb_bytes.len()].copy_from_slice(&plan.cb_bytes);
        let mut st_reg = GuardedRegion::new(st_va, 4096, 64, true);
        st_reg.poison_u32();
        let mut vsi_reg = GuardedRegion::new(vsi_va, 64, 64, true);
        vsi_reg.poison_u32();
        let mut strm_reg = GuardedRegion::new(strm_va, jpg.len(), 64, false);
        strm_reg.payload_mut().copy_from_slice(&jpg);
        let mut qtbl_reg = GuardedRegion::new(qtbl_va, JPEG_QTABLE_ALIGNED_BYTES, 64, false);
        qtbl_reg.payload_mut()[..qblob.len()].copy_from_slice(&qblob);

        sim.add_region(cb_reg).unwrap();
        sim.add_region(st_reg).unwrap();
        sim.add_region(vsi_reg).unwrap();
        sim.add_region(strm_reg).unwrap();
        let qtbl_idx = sim.add_region(qtbl_reg).unwrap();
        let p0_idx = sim
            .add_region(GuardedRegion::new(p0_va, p0_bytes as usize, 64, true))
            .unwrap();
        if p1_bytes > 0 {
            sim.add_region(GuardedRegion::new(p1_va, p1_bytes as usize, 64, true))
                .unwrap();
        }
        if p2_bytes > 0 {
            sim.add_region(GuardedRegion::new(p2_va, p2_bytes as usize, 64, true))
                .unwrap();
        }

        let rep = sim.execute_plan(&plan).unwrap();
        assert_eq!(rep.strm_end_offset as usize, jpg.len());
        assert_eq!(unpack_jpeg_swreg5_mode(sim.vsi_regs[5]).unwrap(), samp);
        assert_eq!(sim.vsi_regs[8] & 0xFFFF, u32::from(dri));
        let (exp0, _, _) = format_planes(
            &oracle,
            CropRect {
                start_x: 0,
                start_y: 0,
                width: w,
                height: h,
            },
            dec_fmt,
            y_stride,
            c_stride,
        )
        .unwrap();
        assert_eq!(sim.regions[p0_idx].payload(), exp0.as_slice());

        // Mutate both wire copies so this reaches the register checks.
        // SWREG5 and the first VLC count.
        for offset in [0x10, 0x30] {
            let mut changed = plan.clone();
            changed.cb_bytes[offset] ^= 1;
            sim.regions[0].payload_mut()[offset] ^= 1;
            assert_eq!(sim.execute_plan(&changed), Err(Error::Bitstream));
            sim.regions[0].payload_mut()[offset] ^= 1;
        }
        // Redirect only the SWREG315 receipt to another writable word.
        // The preceding successful run cannot stand in for this receipt.
        let mut shifted = plan.clone();
        let end_reg = (g2cf_proto::dec::SUB_VSI_DEC + vsi::SWREG315_STRM_END_OFF).to_le_bytes();
        let word = shifted
            .cb_bytes
            .chunks_exact(4)
            .position(|w| w[..2] == end_reg)
            .unwrap();
        let at = word * 4 + 4;
        shifted.cb_bytes[at] ^= 12;
        sim.regions[0].payload_mut()[at] ^= 12;
        assert_eq!(sim.execute_plan(&shifted), Err(Error::Completion));
        sim.regions[0].payload_mut()[at] ^= 12;
        sim.regions[qtbl_idx].writable = true;
        assert_eq!(sim.execute_plan(&plan), Err(Error::BufferOwnership));
        sim.regions[qtbl_idx].writable = false;

        // Corrupt 1 byte of the hardware qtable_base blob -> simulator MUST fail closed!
        sim.regions[qtbl_idx].payload_mut()[0] ^= 0x01;
        assert_eq!(sim.execute_plan(&plan), Err(Error::Bitstream));
        assert_ne!(sim.vsi_regs[1] & g2cf_proto::dec::vsi::IRQ_ERROR_INT, 0);

        sim.regions[qtbl_idx].payload_mut().fill(0);
        assert_eq!(sim.execute_plan(&plan), Err(Error::Bitstream));
        sim.regions[qtbl_idx] = GuardedRegion::new(qtbl_va, 256, 64, false);
        assert_eq!(sim.execute_plan(&plan), Err(Error::BufferOwnership));
        sim.regions.remove(qtbl_idx);
        assert_eq!(sim.execute_plan(&plan), Err(Error::BufferOwnership));

        // Verify live driver gate still blocks VC8000D JPEG plan.
        let mut status = vec![0u8; 256];
        let mut drv = MockDriverTransport::new(core);
        assert_eq!(
            run_verified_plan(&mut drv, &plan, &mut status, 1000, 5),
            Err(Error::CapabilityGate(
                CapabilityLevel::SimulatedWithUnverifiedTableLayout
            ))
        );
        let _ = info;
    }
}

#[test]
fn jpeg_adversarial_malformed_and_oversized_inputs_fail_closed() {
    let (y, u, v) = synthetic_yuv_pattern(16, 16);
    let good = encode_baseline_jpeg(16, 16, JpegSampling::Yuv420, 0, &y, &u, &v).unwrap();

    // The public parsed metadata may be edited before register/table packing.
    let mut changed = parse_header(&good).unwrap();
    changed.components.clear();
    assert_eq!(changed.pack_vc8000d_qtable_blob(), Err(Error::Bitstream));
    let mut changed = parse_header(&good).unwrap();
    changed.dc_huff[0].vals.pop();
    assert_eq!(changed.pack_vc8000d_qtable_blob(), Err(Error::Bitstream));
    let mut changed = parse_header(&good).unwrap();
    changed.ac_huff[0].vals[0] = 0x10;
    assert_eq!(changed.pack_vc8000d_qtable_blob(), Err(Error::Bitstream));

    // 1. Zero DQT entry rejected.
    let mut zero_dqt = good.clone();
    let dqt_pos = zero_dqt.windows(2).position(|w| w == [0xFF, 0xDB]).unwrap();
    zero_dqt[dqt_pos + 5 + 10] = 0;
    assert_eq!(parse_header(&zero_dqt), Err(Error::Bitstream));

    // 2. Duplicate component ID in SOF0 rejected.
    let mut dup_sof = good.clone();
    let sof_pos = dup_sof.windows(2).position(|w| w == [0xFF, 0xC0]).unwrap();
    // Component 1 ID is at sof_pos+10, Component 2 ID is at sof_pos+13.
    dup_sof[sof_pos + 13] = dup_sof[sof_pos + 10];
    assert_eq!(parse_header(&dup_sof), Err(Error::Bitstream));

    // 3. Duplicate component ID in SOS rejected.
    let mut dup_sos = good.clone();
    let sos_pos = dup_sos.windows(2).position(|w| w == [0xFF, 0xDA]).unwrap();
    // SOS comp 0 ID at sos_pos+5, comp 1 ID at sos_pos+7.
    dup_sos[sos_pos + 7] = dup_sos[sos_pos + 5];
    assert_eq!(parse_header(&dup_sos), Err(Error::Bitstream));

    // 4. Missing 0xFF before EOI (0xD9) rejected.
    let mut bad_eoi = good.clone();
    let n = bad_eoi.len();
    bad_eoi[n - 2] = 0x00; // corrupt 0xFF before 0xD9
    assert_eq!(decode_baseline_jpeg(&bad_eoi), Err(Error::Bitstream));

    // 5. Missing 0xFF before RST0 rejected.
    let good_dri = encode_baseline_jpeg(
        32,
        16,
        JpegSampling::Yuv420,
        1,
        &y.repeat(2),
        &u.repeat(2),
        &v.repeat(2),
    )
    .unwrap();
    let mut bad_rst = good_dri.clone();
    let rst_pos = bad_rst.windows(2).position(|w| w == [0xFF, 0xD0]).unwrap();
    bad_rst[rst_pos] = 0x00;
    assert_eq!(decode_baseline_jpeg(&bad_rst), Err(Error::Bitstream));

    // 6. Oversized 4097x4097 and 65535x65535 SOF0 dimensions rejected with zero allocation.
    for dim in [4097u16, 65535u16] {
        let mut huge = good.clone();
        let sp = huge.windows(2).position(|w| w == [0xFF, 0xC0]).unwrap();
        huge[sp + 5..sp + 7].copy_from_slice(&dim.to_be_bytes());
        huge[sp + 7..sp + 9].copy_from_slice(&dim.to_be_bytes());
        assert_eq!(decode_baseline_jpeg(&huge), Err(Error::Bitstream));
    }

    // 7. Progressive (SOF2 = 0xC2) and Lossless (SOF3 = 0xC3) rejected cleanly.
    for sof_m in [0xC1u8, 0xC2, 0xC3] {
        let mut non_base = good.clone();
        let sp = non_base.windows(2).position(|w| w == [0xFF, 0xC0]).unwrap();
        non_base[sp + 1] = sof_m;
        assert_eq!(parse_header(&non_base), Err(Error::UnsupportedCodec));
    }

    // 8. Y-table-ID-1 swap normalization in VC8000D hardware table packer.
    let mut info = parse_header(&good).unwrap();
    info.dc_huff[1] = info.dc_huff[0].clone();
    info.ac_huff[1] = info.ac_huff[0].clone();
    info.components[0].dc_tbl = 1;
    info.components[0].ac_tbl = 1;
    info.components[1].dc_tbl = 0;
    info.components[1].ac_tbl = 0;
    info.components[2].dc_tbl = 1;
    info.components[2].ac_tbl = 1;
    let hw = info
        .pack_vc8000d_hw_regs(good.len() as u32, 0, false)
        .unwrap();
    // Cb differs from Y -> bit4 (cb_ac_sel)=1, bit2 (cb_dc_sel)=1; Cr matches Y -> bit5=0, bit3=0.
    assert_ne!(hw.swreg5_strm_ctrl & (1 << 4), 0);
    assert_ne!(hw.swreg5_strm_ctrl & (1 << 2), 0);
    assert_eq!(hw.swreg5_strm_ctrl & (1 << 5), 0);
    assert_eq!(hw.swreg5_strm_ctrl & (1 << 3), 0);
    // Table ID 2 rejected for VC8000D baseline hardware (only 2 table slots).
    info.components[1].ac_tbl = 2;
    assert_eq!(
        info.pack_vc8000d_hw_regs(good.len() as u32, 0, false),
        Err(Error::UnsupportedCodec)
    );
}

#[test]
fn video_codec_register_plans_and_adversarial_bitstreams() {
    // Helper bit-writer for clean-room synthetic H.264/HEVC/VP9 test vectors.
    struct BitBuf {
        bytes: Vec<u8>,
        cur: u8,
        used: u8,
    }
    impl BitBuf {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                cur: 0,
                used: 0,
            }
        }
        fn put(&mut self, val: u32, n: u8) {
            for i in (0..n).rev() {
                self.cur = (self.cur << 1) | (((val >> i) & 1) as u8);
                self.used += 1;
                if self.used == 8 {
                    self.bytes.push(self.cur);
                    self.cur = 0;
                    self.used = 0;
                }
            }
        }
        fn put_ue(&mut self, v: u32) {
            let code_num = u64::from(v) + 1;
            let bits = 64 - code_num.leading_zeros();
            let zeros = (bits - 1) as u8;
            for _ in 0..zeros {
                self.put(0, 1);
            }
            self.put(code_num as u32, bits as u8);
        }
        fn put_se(&mut self, v: i32) {
            let ue = if v > 0 {
                (v as u32) * 2 - 1
            } else {
                ((-v) as u32) * 2
            };
            self.put_ue(ue);
        }
        fn finish(mut self) -> Vec<u8> {
            if self.used > 0 {
                self.bytes.push(self.cur << (8 - self.used));
            }
            self.bytes
        }
    }

    // 1. H.264 High10 (profile_idc=110, 10-bit, 1280x720) SPS + CABAC PPS + IDR NAL.
    let mut sps = BitBuf::new();
    sps.put(110, 8); // High 10 profile
    sps.put(0, 8); // constraint flags
    sps.put(41, 8); // level 4.1
    sps.put_ue(0); // sps_id
    sps.put_ue(1); // chroma_format_idc = 4:2:0
    sps.put_ue(2); // bit_depth_luma_minus8 = 2 -> 10-bit
    sps.put_ue(2); // bit_depth_chroma_minus8 = 2 -> 10-bit
    sps.put(0, 1); // qpprime_y_zero_transform_bypass
    sps.put(0, 1); // seq_scaling_matrix_present = 0
    sps.put_ue(0); // log2_max_frame_num_minus4 = 0 -> len=4
    sps.put_ue(0); // poc_type = 0
    sps.put_ue(0); // log2_max_poc_lsb_minus4
    sps.put_ue(4); // max_num_ref_frames = 4
    sps.put(0, 1); // gaps
    sps.put_ue(79); // 80 MBs = 1280px
    sps.put_ue(44); // 45 MBs = 720px
    sps.put(1, 1); // frame_mbs_only = 1
    sps.put(1, 1); // direct_8x8_inference = 1
    sps.put(0, 1); // frame_cropping = 0

    let mut pps = BitBuf::new();
    pps.put_ue(0); // pps_id
    pps.put_ue(0); // sps_id
    pps.put(1, 1); // entropy_coding_mode_flag = CABAC
    pps.put(0, 1); // bottom_field_pic_order
    pps.put_ue(0); // num_slice_groups_minus1 = 0
    pps.put_ue(3); // num_ref_idx_l0_default_active_minus1
    pps.put_ue(1); // num_ref_idx_l1_default_active_minus1
    pps.put(1, 1); // weighted_pred_flag
    pps.put(2, 2); // weighted_bipred_idc = 2
    pps.put_se(-4); // pic_init_qp_minus26 -> qp = 22
    pps.put_se(0); // pic_init_qs_minus26
    pps.put_se(-2); // chroma_qp_index_offset = -2
    pps.put(1, 1); // deblocking_filter_control_present
    pps.put(0, 1); // constrained_intra_pred
    pps.put(0, 1); // redundant_pic_cnt
    pps.put(1, 1); // transform_8x8_mode
    pps.put(0, 1); // pic_scaling_matrix_present
    pps.put_se(-2); // second_chroma_qp_index_offset
    pps.put(1, 1); // rbsp_stop_one_bit

    let mut h264_stream = Vec::new();
    h264_stream.extend_from_slice(&[0, 0, 0, 1, 0x67]);
    h264_stream.extend_from_slice(&sps.finish());
    h264_stream.extend_from_slice(&[0, 0, 0, 1, 0x68]);
    h264_stream.extend_from_slice(&pps.finish());
    h264_stream.extend_from_slice(&[0, 0, 0, 1, 0x65, 0x88, 0x84, 0x00]);

    let h264_plan = plan_h264_annexb(&h264_stream).unwrap();
    assert_eq!(h264_plan.header.width, 1280);
    assert_eq!(h264_plan.header.height, 720);
    assert_eq!(h264_plan.header.bit_depth, 10);
    assert!(h264_plan.has_pps && h264_plan.has_idr_slice && h264_plan.cabac);
    assert_eq!(h264_plan.dpb.dpb_slots, 5);
    assert_eq!(h264_plan.regs.swreg3_dec_ctrl0 >> 27, 15);
    assert_eq!((h264_plan.regs.swreg8_ctrl5 >> 6) & 3, 2); // 10-bit
    assert_eq!(
        h264_plan.header.ensure_executable(),
        Err(Error::UnsupportedCodec)
    );

    // 2. HEVC Main10 with max_sub_layers_minus1 = 1 + PPS (tiles + SAO + AMP).
    let mut hsps = BitBuf::new();
    hsps.put(0, 4); // vps_id
    hsps.put(1, 3); // max_sub_layers_minus1 = 1 (multi-sublayer PTL test!)
    hsps.put(1, 1); // temporal_id_nesting
    hsps.put(0, 2); // profile_space
    hsps.put(0, 1); // tier
    hsps.put(2, 5); // Main10 profile_idc = 2
    hsps.put(0, 32); // compat
    hsps.put(0, 24); // constraint hi
    hsps.put(0, 24); // constraint lo
    hsps.put(120, 8); // level 4.0
    hsps.put(0, 1); // sub_layer_profile_present[0] = 0
    hsps.put(1, 1); // sub_layer_level_present[0] = 1
    for _ in 1..8 {
        hsps.put(0, 2); // reserved_zero_2bits[1..7]
    }
    hsps.put(93, 8); // sub_layer_level_idc[0]
    hsps.put_ue(0); // sps_id
    hsps.put_ue(1); // chroma_format_idc = 4:2:0
    hsps.put_ue(1920); // pic_width
    hsps.put_ue(1088); // pic_height
    hsps.put(1, 1); // conf_win = 1
    hsps.put_ue(0); // left
    hsps.put_ue(0); // right
    hsps.put_ue(0); // top
    hsps.put_ue(4); // bottom = 4 * 2 = 8px -> 1080
    hsps.put_ue(2); // bit_depth_luma_minus8 = 2 (10-bit)
    hsps.put_ue(2); // bit_depth_chroma_minus8 = 2
    hsps.put_ue(4); // log2_max_poc_lsb_minus4
    hsps.put(0, 1); // sub_layer_ordering = 0 (single entry for highest layer)
    hsps.put_ue(5); // max_dec_pic_buffering_minus1 = 5 -> 6
    hsps.put_ue(0);
    hsps.put_ue(0);
    hsps.put_ue(0); // min_cb = 8 (log2=3)
    hsps.put_ue(3); // max_cb = 64 (log2=6)
    hsps.put_ue(0); // min_tb = 4 (log2=2)
    hsps.put_ue(3); // max_tb = 32 (log2=5)
    hsps.put_ue(2); // max_inter_hierdepth
    hsps.put_ue(2); // max_intra_hierdepth
    hsps.put(0, 1); // scaling_list = 0
    hsps.put(1, 1); // amp = 1
    hsps.put(1, 1); // sao = 1
    hsps.put(0, 1); // pcm = 0

    let mut hevc_stream = Vec::new();
    hevc_stream.extend_from_slice(&[0, 0, 0, 1, 0x42, 0x01]);
    hevc_stream.extend_from_slice(&hsps.finish());

    let hevc_plan = plan_hevc_annexb(&hevc_stream).unwrap();
    assert_eq!(hevc_plan.header.width, 1920);
    assert_eq!(hevc_plan.header.height, 1080);
    assert_eq!(hevc_plan.header.bit_depth, 10);
    assert_eq!(hevc_plan.header.profile_idc, 2);
    assert_eq!(hevc_plan.ctb_size, 64);
    assert_eq!(hevc_plan.max_dec_pic_buffering, 6);
    assert_eq!(hevc_plan.dpb.dpb_slots, 7);
    assert_ne!(hevc_plan.dpb.vert_sao_bytes, 0);
    assert_eq!(hevc_plan.regs.swreg3_dec_ctrl0 >> 27, 12);
    assert_eq!((hevc_plan.regs.swreg2_dev_cfg >> 12) & 0xF, 0); // HEVC tab_swap == 0

    // 3. VP9 IVF + real uncompressed keyframe header (Profile 2 10-bit 640x360).
    let mut vp9_hdr = BitBuf::new();
    vp9_hdr.put(0b10, 2); // frame_marker
    vp9_hdr.put(0, 1); // profile_low = 0
    vp9_hdr.put(1, 1); // profile_high = 1 -> profile 2
    vp9_hdr.put(0, 1); // show_existing_frame
    vp9_hdr.put(0, 1); // KEY_FRAME
    vp9_hdr.put(1, 1); // show_frame
    vp9_hdr.put(0, 1); // error_resilient_mode
    vp9_hdr.put(0x49, 8);
    vp9_hdr.put(0x83, 8);
    vp9_hdr.put(0x42, 8);
    vp9_hdr.put(0, 1); // ten_or_twelve_bit = 0 -> 10-bit
    vp9_hdr.put(2, 3); // color_space = BT.709
    vp9_hdr.put(0, 1); // limited range
    vp9_hdr.put(639, 16); // width - 1
    vp9_hdr.put(359, 16); // height - 1
    vp9_hdr.put(0, 1); // render_and_frame_size_different = 0
    vp9_hdr.put(1, 1); // refresh_frame_context
    vp9_hdr.put(0, 1); // frame_parallel_decoding_mode
    vp9_hdr.put(3, 2); // frame_context_idx
    vp9_hdr.put(18, 6); // loop_filter_level = 18
    vp9_hdr.put(3, 3); // loop_filter_sharpness = 3
    vp9_hdr.put(0, 1); // lf_delta_enabled = 0
    vp9_hdr.put(96, 8); // base_q_idx = 96
    vp9_hdr.put(0, 3); // delta_q_y_dc/uv_dc/uv_ac = 0
    vp9_hdr.put(0, 1); // segmentation_enabled = 0
    vp9_hdr.put(1, 1); // tile_cols_log2 increment
    // 640px = 10 superblock columns, max_log2_tile_cols = 1. No stop bit.
    vp9_hdr.put(0, 1); // tile_rows_log2 = 0
    vp9_hdr.put(1, 16); // compressed header size
    let mut vp9_frame = vp9_hdr.finish();
    vp9_frame.extend_from_slice(&[0x42, 0x21]); // opaque compressed header and tile payload

    let mut ivf = vec![0u8; 32 + 12 + vp9_frame.len()];
    ivf[0..4].copy_from_slice(b"DKIF");
    ivf[6..8].copy_from_slice(&32u16.to_le_bytes());
    ivf[8..12].copy_from_slice(b"VP90");
    ivf[12..14].copy_from_slice(&640u16.to_le_bytes());
    ivf[14..16].copy_from_slice(&360u16.to_le_bytes());
    ivf[32..36].copy_from_slice(&(vp9_frame.len() as u32).to_le_bytes());
    ivf[44..].copy_from_slice(&vp9_frame);

    let vp9_plan = plan_vp9_ivf(&ivf).unwrap();
    assert_eq!(vp9_plan.header.width, 640);
    assert_eq!(vp9_plan.header.height, 360);
    assert_eq!(vp9_plan.header.bit_depth, 10);
    assert_eq!(vp9_plan.header.profile_idc, 2);
    assert_eq!(vp9_plan.loop_filter_level, 18);
    assert_eq!(vp9_plan.base_q_idx, 96);
    assert_eq!(vp9_plan.tile_cols_log2, 1);
    assert_eq!(vp9_plan.regs.swreg14_lf, 0x1260);
    assert_eq!(vp9_plan.regs.swreg30_color_ref, 3 << 28);
    assert_eq!(vp9_plan.dpb.dpb_slots, 9);
    assert_eq!(vp9_plan.dpb.prob_table_bytes, 4096);
    assert_eq!(vp9_plan.regs.swreg3_dec_ctrl0 >> 27, 13);

    // IVF vs VP9 frame dimension mismatch must fail closed!
    let mut bad_ivf = ivf.clone();
    bad_ivf[12..14].copy_from_slice(&320u16.to_le_bytes());
    assert_eq!(plan_vp9_ivf(&bad_ivf), Err(Error::Bitstream));

    // 4. Adversarial overflow & DoS checks (zero panics, zero OOM).
    // (a) 31-zero exp-golomb overflow (u32::MAX + 1) inside H.264 SPS.
    let mut ue_ovf = vec![0, 0, 0, 1, 0x67, 0x42, 0x00, 0x1E];
    ue_ovf.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, 0xFF, 0xFF, 0xFF, 0xFF]);
    assert!(plan_h264_annexb(&ue_ovf).is_err());

    // (b) Annex-B start-code flood (10,000 start codes) -> bounded scan, no unbounded alloc.
    let mut flood = Vec::with_capacity(30_000);
    for _ in 0..10_000 {
        flood.extend_from_slice(&[0x00, 0x00, 0x01]);
    }
    assert_eq!(inspect_h264_annexb(&flood), Err(Error::Bitstream));
    assert_eq!(inspect_hevc_annexb(&flood), Err(Error::Bitstream));

    // (c) Oversized >64 KiB SPS NAL rejected cleanly.
    let mut huge_nal = vec![0xAAu8; 70_000];
    huge_nal[0..5].copy_from_slice(&[0, 0, 0, 1, 0x67]);
    assert_eq!(inspect_h264_annexb(&huge_nal), Err(Error::Bitstream));
}

#[test]
fn real_pillow_jpeg_pixel_interop_and_ffmpeg_video_bitstreams() {
    use std::process::Command;

    // (A) Pixel-accuracy interop with Pillow / libjpeg-turbo (if python3 + PIL installed).
    let pil_check = Command::new("python3")
        .args(["-c", "import PIL.Image"])
        .status();
    if pil_check.is_ok_and(|s| s.success()) {
        let dir = std::env::temp_dir().join(format!("g2cf_dec_interop_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Encode a JPEG with our clean-room encoder and verify Pillow decodes matching pixels.
        let (y, u, v) = synthetic_yuv_pattern(40, 28);
        let our_jpg = encode_baseline_jpeg(40, 28, JpegSampling::Yuv444, 2, &y, &u, &v).unwrap();
        let our_dec = decode_baseline_jpeg(&our_jpg).unwrap();
        let (our_rgb, _, _) = format_planes(
            &our_dec,
            CropRect {
                start_x: 0,
                start_y: 0,
                width: 40,
                height: 28,
            },
            PixelFormat::Rgb24Packed,
            40 * 3,
            0,
        )
        .unwrap();
        let our_jpg_path = dir.join("ours.jpg");
        let pil_out_path = dir.join("pil_ours_rgb.bin");
        std::fs::write(&our_jpg_path, &our_jpg).unwrap();

        let py_script = r#"
import os, sys
from PIL import Image

d = sys.argv[1]
# Decode Rust-emitted JPEG via libjpeg-turbo -> raw RGB
im = Image.open(os.path.join(d, "ours.jpg")).convert("RGB")
open(os.path.join(d, "pil_ours_rgb.bin"), "wb").write(im.tobytes())

# Encode real libjpeg-turbo JPEGs (4:4:4, 4:2:0, Grayscale, odd dims) and save reference decoded RGB/L
cases = [
    ("pil_444", "RGB", 0, (37, 23)),
    ("pil_420", "RGB", 2, (48, 32)),
    ("pil_gray", "L", 0, (29, 19)),
]
for name, mode, subsamp, (w, h) in cases:
    img = Image.new(mode, (w, h))
    px = img.load()
    for y in range(h):
        for x in range(w):
            if mode == "L":
                px[x, y] = min(255, x * 5 + y * 4 + 16)
            else:
                px[x, y] = (min(255, x * 4 + 30), min(255, y * 5 + 40), min(255, (x + y) * 2 + 50))
    jp = os.path.join(d, name + ".jpg")
    img.save(jp, format="JPEG", quality=95, subsampling=subsamp, progressive=False)
    ref = Image.open(jp)
    ref.load()
    open(os.path.join(d, name + ".ref"), "wb").write(ref.tobytes())
"#;
        let status = Command::new("python3")
            .args(["-c", py_script, dir.to_str().unwrap()])
            .status()
            .unwrap();
        assert!(status.success());

        let pil_rgb = std::fs::read(&pil_out_path).unwrap();
        assert_eq!(pil_rgb.len(), our_rgb.len());
        let max_diff_ours = our_rgb
            .iter()
            .zip(&pil_rgb)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap();
        assert!(
            max_diff_ours <= 2,
            "our encoder -> Pillow RGB max diff {max_diff_ours} > 2"
        );

        // 2. Decode real libjpeg-turbo JPEGs through VC8000D plan + SimDevice and compare pixels!
        for (name, fmt, tol) in [
            ("pil_444", PixelFormat::Rgb24Packed, 2u8),
            ("pil_420", PixelFormat::Rgb24Packed, 6u8), // nearest vs libjpeg fancy upsample
            ("pil_gray", PixelFormat::Gray8, 2u8),
        ] {
            let jpg_bytes = std::fs::read(dir.join(format!("{name}.jpg"))).unwrap();
            let ref_bytes = std::fs::read(dir.join(format!("{name}.ref"))).unwrap();
            let dec = decode_baseline_jpeg(&jpg_bytes).unwrap();
            let stride = if fmt == PixelFormat::Rgb24Packed {
                dec.width * 3
            } else {
                dec.width
            };
            let (got, _, _) = format_planes(
                &dec,
                CropRect {
                    start_x: 0,
                    start_y: 0,
                    width: dec.width,
                    height: dec.height,
                },
                fmt,
                stride,
                0,
            )
            .unwrap();
            assert_eq!(got.len(), ref_bytes.len());
            let max_diff = got
                .iter()
                .zip(&ref_bytes)
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap();
            assert!(
                max_diff <= tol,
                "{name} pixel interop max_diff={max_diff} exceeds tol={tol}"
            );
            // Also confirm VC8000D hardware table packing succeeds on real libjpeg-turbo stream!
            let info = parse_header(&jpg_bytes).unwrap();
            let blob = info.pack_vc8000d_qtable_blob().unwrap();
            assert!(blob.len() == JPEG_QTABLE_1COMP_BYTES || blob.len() == JPEG_QTABLE_3COMP_BYTES);
        }

        // (B) Real ffmpeg H.264 / HEVC / VP9 bitstream interop (if ffmpeg is installed).
        if Command::new("ffmpeg")
            .arg("-version")
            .status()
            .is_ok_and(|s| s.success())
        {
            // H.264 Annex-B
            let h264_path = dir.join("test.h264");
            let st_h264 = Command::new("ffmpeg")
                .args([
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc=size=160x120:rate=1",
                    "-frames:v",
                    "1",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-f",
                    "h264",
                    h264_path.to_str().unwrap(),
                ])
                .status();
            if st_h264.is_ok_and(|s| s.success()) {
                let raw = std::fs::read(&h264_path).unwrap();
                let plan = plan_h264_annexb(&raw).unwrap();
                assert_eq!(plan.header.width, 160);
                assert_eq!(plan.header.height, 120);
                assert_eq!(plan.header.bit_depth, 8);
                assert!(plan.has_pps && plan.has_idr_slice);
            }

            // HEVC Annex-B
            let hevc_path = dir.join("test.hevc");
            let st_hevc = Command::new("ffmpeg")
                .args([
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc=size=160x120:rate=1",
                    "-frames:v",
                    "1",
                    "-c:v",
                    "libx265",
                    "-pix_fmt",
                    "yuv420p",
                    "-f",
                    "hevc",
                    hevc_path.to_str().unwrap(),
                ])
                .status();
            if st_hevc.is_ok_and(|s| s.success()) {
                let raw = std::fs::read(&hevc_path).unwrap();
                let plan = plan_hevc_annexb(&raw).unwrap();
                assert_eq!(plan.header.width, 160);
                assert_eq!(plan.header.height, 120);
                assert_eq!(plan.header.bit_depth, 8);
                assert!(plan.has_pps);
            }

            // VP9 IVF
            let vp9_path = dir.join("test.ivf");
            let st_vp9 = Command::new("ffmpeg")
                .args([
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc=size=160x120:rate=1",
                    "-frames:v",
                    "1",
                    "-c:v",
                    "libvpx-vp9",
                    "-pix_fmt",
                    "yuv420p",
                    "-f",
                    "ivf",
                    vp9_path.to_str().unwrap(),
                ])
                .status();
            if st_vp9.is_ok_and(|s| s.success()) {
                let raw = std::fs::read(&vp9_path).unwrap();
                let plan = plan_vp9_ivf(&raw).unwrap();
                assert_eq!(plan.header.width, 160);
                assert_eq!(plan.header.height, 120);
                assert_eq!(plan.header.bit_depth, 8);
                assert!(plan.is_keyframe);
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn generic_sim_rejects_legacy_stall_0x0001_tab_swap_0_and_bad_scan_pointer() {
    let core = DecCore::new(0).unwrap();
    let (y, u, v) = synthetic_yuv_pattern(32, 24);
    let jpg = encode_baseline_jpeg(32, 24, JpegSampling::Yuv420, 0, &y, &u, &v).unwrap();

    let cb_va = 0xFFF0_0000_0090_0000;
    let st_va = 0xFFF0_0000_0090_2000;
    let vsi_va = 0xFFF0_0000_0090_4000;
    let strm_va = 0xFFF0_0000_0090_6000;
    let qtbl_va = 0xFFF0_0000_0090_A000;
    let p0_va = 0xFFF0_0000_0091_0000;
    let p1_va = 0xFFF0_0000_0092_0000;

    let surf = SurfaceDesc {
        format: PixelFormat::Nv12 as u32,
        width: 32,
        height: 24,
        y_stride: 32,
        c_stride: 32,
        reserved: 0,
        plane0_va: p0_va,
        plane1_va: p1_va,
        plane2_va: 0,
        plane0_bytes: 32 * 24,
        plane1_bytes: 32 * 12,
        plane2_bytes: 0,
    };
    let (plan, info, qblob) = VcmdPlan::build_vc8000d_jpeg_decode(
        core,
        0x3FF,
        &jpg,
        PinnedSpan::new(cb_va, 512, false).unwrap(),
        PinnedSpan::new(st_va, 4096, true).unwrap(),
        PinnedSpan::new(vsi_va, 64, true).unwrap(),
        PinnedSpan::new(strm_va, jpg.len() as u64, false).unwrap(),
        PinnedSpan::new(qtbl_va, JPEG_QTABLE_ALIGNED_BYTES as u64, false).unwrap(),
        Some(surf),
        None,
        CscStandard::Bt601Full,
    )
    .unwrap();

    let mut sim = SimDevice::new(core);
    sim.codec_cfg.dec_out_fmt = Some(PixelFormat::Nv12);
    let mut cb_reg = GuardedRegion::new(cb_va, 512, 64, false);
    cb_reg.payload_mut()[..plan.cb_bytes.len()].copy_from_slice(&plan.cb_bytes);
    let mut strm_reg = GuardedRegion::new(strm_va, jpg.len(), 64, false);
    strm_reg.payload_mut().copy_from_slice(&jpg);
    let mut qtbl_reg = GuardedRegion::new(qtbl_va, JPEG_QTABLE_ALIGNED_BYTES, 64, false);
    qtbl_reg.payload_mut()[..qblob.len()].copy_from_slice(&qblob);
    sim.add_region(cb_reg).unwrap();
    sim.add_region(GuardedRegion::new(st_va, 4096, 64, true))
        .unwrap();
    sim.add_region(GuardedRegion::new(vsi_va, 64, 64, true))
        .unwrap();
    sim.add_region(strm_reg).unwrap();
    sim.add_region(qtbl_reg).unwrap();
    sim.add_region(GuardedRegion::new(p0_va, 32 * 24, 64, true))
        .unwrap();
    sim.add_region(GuardedRegion::new(p1_va, 32 * 12, 64, true))
        .unwrap();

    // Baseline executes cleanly and programs SWREG2=0x3400, STALL(0x0100), and aligned scan offset.
    let rep = sim.execute_plan(&plan).unwrap();
    assert_eq!(rep.strm_end_offset as usize, jpg.len());
    assert_eq!(sim.vsi_regs[2], 0x0000_3400);
    assert_eq!(sim.vsi_regs[259], (info.scan_data_offset as u32) & !0xFu32);
    assert_eq!(
        (sim.vsi_regs[5] >> 25) & 0x7F,
        ((info.scan_data_offset as u32) & 0xFu32) * 8
    );

    // 1. Mutate STALL(0x0100) -> legacy broken STALL(0x0001) => IRQ_TIMEOUT!
    let stall_good =
        ((vcmd::Opcode::Stall as u32) << vcmd::OPCODE_SHIFT) | u32::from(vcmd::STALL_MASK_VSI_DEC);
    let stall_bad = ((vcmd::Opcode::Stall as u32) << vcmd::OPCODE_SHIFT) | 0x0001u32;
    let stall_pos = plan.cb_bytes[..plan.first_cb_bytes as usize]
        .chunks_exact(4)
        .position(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) == stall_good)
        .unwrap();
    let mut bad_stall = plan.clone();
    bad_stall.cb_bytes[stall_pos * 4..stall_pos * 4 + 4].copy_from_slice(&stall_bad.to_le_bytes());
    sim.regions[0].payload_mut()[stall_pos * 4..stall_pos * 4 + 4]
        .copy_from_slice(&stall_bad.to_le_bytes());
    assert_eq!(
        sim.execute_plan(&bad_stall),
        Err(Error::Fault(vcmd::IRQ_TIMEOUT))
    );
    sim.regions[0].payload_mut()[stall_pos * 4..stall_pos * 4 + 4]
        .copy_from_slice(&stall_good.to_le_bytes());

    // 2. Mutate SWREG2 0x3400 (tab_swap=3) -> 0x0400 (tab_swap=0) => Error::Bitstream!
    let mut bad_swap = plan.clone();
    bad_swap.cb_bytes[4..8].copy_from_slice(&0x0000_0400u32.to_le_bytes());
    sim.regions[0].payload_mut()[4..8].copy_from_slice(&0x0000_0400u32.to_le_bytes());
    assert_eq!(sim.execute_plan(&bad_swap), Err(Error::Bitstream));
    sim.regions[0].payload_mut()[4..8].copy_from_slice(&0x0000_3400u32.to_le_bytes());

    // 3. Mutate SWREG5.strm_start_bit (+8 bits) => Error::Bitstream!
    let mut bad_bit = plan.clone();
    let sw5_word = u32::from_le_bytes(bad_bit.cb_bytes[0x10..0x14].try_into().unwrap());
    let sw5_bad = sw5_word.wrapping_add(8u32 << 25);
    bad_bit.cb_bytes[0x10..0x14].copy_from_slice(&sw5_bad.to_le_bytes());
    sim.regions[0].payload_mut()[0x10..0x14].copy_from_slice(&sw5_bad.to_le_bytes());
    assert_eq!(sim.execute_plan(&bad_bit), Err(Error::Bitstream));
    sim.regions[0].payload_mut()[0x10..0x14].copy_from_slice(&sw5_word.to_le_bytes());
}
