// SPDX-License-Identifier: MIT OR Apache-2.0
//! Independent validation, dual-oracle reference, synthesis bit-flip,
//! alignment/aliasing, and adversarial guard/tamper tests for `dec::pilot`.

use super::*;
use crate::dec::jpeg::{decode_baseline_jpeg, parse_header};
use g2cf_proto::dec::vsi::SynthCaps;

const HL225_DRIVER_MASK: u32 = 0x1FF; // Tier A HL-225: cores 0..=8 enabled, core 9 disabled.

fn default_hbm_and_host_buffers(jpeg_len: u64) -> PilotBuffers {
    PilotBuffers {
        cb_span: PinnedSpan::new(0xFFF0_0000_0010_0000, PILOT_CB_BUFFER_BYTES, false).unwrap(),
        vcmd_status_span: PinnedSpan::new(0xFFF0_0000_0010_2000, PILOT_VCMD_STATUS_BYTES, true)
            .unwrap(),
        vsi_status_span: PinnedSpan::new(0xFFF0_0000_0010_4000, PILOT_VSI_STATUS_BYTES, true)
            .unwrap(),
        stream_span: PinnedSpan::new(0x1001_0000_0010_0000, jpeg_len.max(4096), false).unwrap(),
        qtable_span: PinnedSpan::new(0x1001_0000_0011_0000, PILOT_QTABLE_BUFFER_BYTES, false)
            .unwrap(),
        out_y_span: PinnedSpan::new(0x1001_0000_0012_0000, PILOT_Y_BUFFER_BYTES, true).unwrap(),
    }
}

fn simulate_clean_pilot_execution(
    plan: &PilotPlan,
    fixture: &PilotFixture,
    cb_host: &mut [u8],
    vcmd_status_host: &mut [u8],
    vsi_status_host: &mut [u8],
    out_y_host: &mut [u8],
) {
    prepare_guarded_pilot_buffers(plan, cb_host, vcmd_status_host, vsi_status_host, out_y_host)
        .unwrap();

    // Populate VCMD status dump (SWREG0..26): 27 words.
    for i in 0..OPERATIONAL_REGS as usize {
        vcmd_status_host[i * 4..i * 4 + 4].copy_from_slice(&0u32.to_le_bytes());
    }
    vcmd_status_host[0..4].copy_from_slice(&EXPECTED_VCMD_VERSION.to_le_bytes());
    vcmd_status_host[vcmd::REG_EXE_CMDBUF_COUNT as usize..vcmd::REG_EXE_CMDBUF_COUNT as usize + 4]
        .copy_from_slice(&1u32.to_le_bytes());
    vcmd_status_host[vcmd::REG_RDY_CMDBUF_COUNT as usize..vcmd::REG_RDY_CMDBUF_COUNT as usize + 4]
        .copy_from_slice(&2u32.to_le_bytes());
    vcmd_status_host[vcmd::REG_CMDBUF_EXE_ID as usize..vcmd::REG_CMDBUF_EXE_ID as usize + 4]
        .copy_from_slice(&1u32.to_le_bytes());

    // Populate 8-word VSI status dump captured before SWREG1=0 clear.
    let end_va = plan.regs.aligned_scan_base_va + u64::from(plan.regs.aligned_stream_len);
    let vsi_words: [u32; PILOT_VSI_STATUS_WORDS] = [
        HL225_DEC0_TIER_A_SYNTHESIS[0],
        vsi::IRQ_IRQ | vsi::IRQ_RDY_INT,
        (end_va >> 32) as u32,
        end_va as u32,
        (3u32 << 16) | 3u32,
        1420,
        plan.regs.aligned_stream_len,
        plan.regs.swreg320_pp0_cfg,
    ];
    for (i, w) in vsi_words.iter().enumerate() {
        vsi_status_host[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }

    // Populate 48x128 strided raster Y plane, leaving every [48..128) row tail
    // and [6144..8192) page tail filled with GUARD_BYTE.
    for y in 0..PILOT_HEIGHT as usize {
        let dst = y * PILOT_Y_STRIDE as usize;
        let src = y * PILOT_WIDTH as usize;
        out_y_host[dst..dst + PILOT_WIDTH as usize]
            .copy_from_slice(&fixture.reference_y[src..src + PILOT_WIDTH as usize]);
    }
}

#[test]
fn tier_a_synthesis_exposes_legacy_synthcaps_bug_and_validates_0x1f84() {
    let s = HL225_DEC0_TIER_A_SYNTHESIS;
    // Demonstrate the legacy SynthCaps::from_regs blind spot on real HL-225 DEC0 words:
    let legacy = SynthCaps::from_regs(s[2], s[3], s[4], s[7]);
    assert!(
        !legacy.jpeg_supported,
        "legacy SynthCaps checks SWREG50[28] and falsely misses HJPEG_PROF[17]"
    );
    assert!(
        !legacy.addr64_supported,
        "legacy SynthCaps checks SWREG54[5] and falsely misses ADDR_M_W[20]"
    );

    // Independent PilotSynthesis reconciles both legacy and VC8000D 0x1f84 fields:
    let ps = PilotSynthesis::decode(s);
    assert_eq!(ps.product_id, 0x8001);
    assert_eq!(ps.hw_rev, 0x8000);
    assert!(ps.swreg2_clk_gate_e);
    assert!(ps.swreg2_reset_swaps_zero);
    assert_eq!(ps.max_width, 7680);
    assert_eq!(ps.max_height, 4320);
    assert!(!ps.legacy_jpeg_prof);
    assert!(ps.hjpeg_prof);
    assert!(ps.jpeg_supported());
    assert!(ps.pjpeg_exist);
    assert!(ps.h264_high10p_prof);
    assert!(!ps.legacy_addr64);
    assert!(ps.addr_m_w_64);
    assert!(ps.addr64_supported());
    assert!(ps.async_axi_master);
    assert!(ps.master_bus_axi);
    assert!(ps.fuse_hjpeg);
    assert!(ps.fuse_jpeg);
    assert!(ps.fuse_pp);
    assert!(ps.pp_exist);
    assert!(ps.pp_crop_exist);
    assert_eq!(ps.pp_down_level, 2);
    assert!(!ps.pp_p010_exist);
    assert_eq!(ps.build_id, 0x0000_1F84);
    assert_eq!(ps.synth7, 0);
    ps.validate_for_pilot().unwrap();
}

#[test]
fn synthesis_validation_rejects_every_critical_bit_flip() {
    let cases: &[(&str, usize, u32)] = &[
        ("wrong product id", 0, 0x0001_0000),
        ("HJPEG_PROF=0", 2, 1 << 17),
        ("max_width=0", 2, 0x0000_1E00),
        ("ADDR_M_W=0", 4, 1 << 20),
        ("MASTER_BUS!=AXI", 4, 1 << 23),
        ("max_height=0", 4, 0x0000_10E0),
        ("FUSE_DEC_HJPEG=0", 5, 1 << 7),
        ("FUSE_PP_PP=0", 6, 1 << 31),
        ("SW_PP_EXIST=0", 7, 1 << 31),
        ("wrong build_id", 8, 0x0000_00CF),
        ("non-zero SYNTH7", 9, 0x0000_0001),
    ];
    for &(label, idx, xor_mask) in cases {
        let mut raw = HL225_DEC0_TIER_A_SYNTHESIS;
        raw[idx] ^= xor_mask;
        let ps = PilotSynthesis::decode(raw);
        let res = ps.validate_for_pilot();
        assert!(
            matches!(res, Err(PilotError::SynthesisMismatch(_))),
            "case {label} must fail SynthesisMismatch, got {res:?}"
        );
    }
}

#[test]
fn geometry_16x16_is_rejected_below_vc8000d_floor_48x48() {
    // 16x16 encodes cleanly as a valid ITU-T T.81 JPEG, proving rejection is
    // strictly due to the VC8000D 48x48 floor (Tier C DAT_001fb018).
    let y16 = vec![120u8; 16 * 16];
    let jpg16 = encode_grayscale_baseline_jpeg(16, 16, &PILOT_QTABLE_ZIGZAG, &y16).unwrap();
    let parsed16 = parse_grayscale_jpeg(&jpg16).unwrap();
    assert_eq!((parsed16.width, parsed16.height), (16, 16));

    let err = PilotFixture::from_jpeg_bytes(jpg16).unwrap_err();
    assert_eq!(
        err,
        PilotError::BelowMinGeometry {
            width: 16,
            height: 16,
            min_width: 48,
            min_height: 48,
        }
    );

    assert!(matches!(
        validate_pilot_geometry(32, 32),
        Err(PilotError::BelowMinGeometry { .. })
    ));
    assert!(matches!(
        validate_pilot_geometry(48, 16),
        Err(PilotError::BelowMinGeometry { .. })
    ));
    assert!(matches!(
        validate_pilot_geometry(16, 48),
        Err(PilotError::BelowMinGeometry { .. })
    ));
    assert!(matches!(
        validate_pilot_geometry(64, 64),
        Err(PilotError::UnsupportedGeometry {
            width: 64,
            height: 64
        })
    ));
    validate_pilot_geometry(48, 48).unwrap();
}

#[test]
fn canonical_48x48_fixture_matches_dual_independent_decoders_and_exercises_stuffing() {
    let fixture = PilotFixture::canonical_48x48_grayscale().unwrap();
    assert_eq!(fixture.width, 48);
    assert_eq!(fixture.height, 48);
    assert_eq!(fixture.reference_y.len(), 48 * 48);
    assert_eq!(fixture.qtable_dma.len(), PILOT_QTABLE_BUFFER_BYTES as usize);
    assert!(
        fixture.parsed.stuffed_ff_count > 0,
        "diagnostic fixture should exercise 0xFF 0x00 byte stuffing in scan"
    );

    // Cross-check our independent pilot decoder against `dec::jpeg::decode_baseline_jpeg`.
    let info2 = parse_header(&fixture.jpeg_bytes).unwrap();
    let decoded2 = decode_baseline_jpeg(&fixture.jpeg_bytes).unwrap();
    assert_eq!(info2.width, 48);
    assert_eq!(info2.height, 48);
    assert_eq!(info2.sampling, JpegSampling::Yuv400);
    assert_eq!(info2.scan_data_offset, fixture.parsed.scan_data_offset);
    assert_eq!(
        decoded2.y, fixture.reference_y,
        "dual independent baseline JPEG decoders must agree bit-for-bit"
    );

    // Verify source vs quantized-reconstructed fidelity is realistic (not constant/trivial).
    let src = diagnostic_source_48x48();
    let max_err = src
        .iter()
        .zip(&fixture.reference_y)
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap();
    assert!(
        max_err > 0 && max_err <= 24,
        "expected non-zero bounded quantization error, got {max_err}"
    );
    let min_px = *fixture.reference_y.iter().min().unwrap();
    let max_px = *fixture.reference_y.iter().max().unwrap();
    assert!(
        max_px - min_px >= 180,
        "expected high dynamic range across blocks, got [{min_px}..={max_px}]"
    );
}

#[test]
fn plan_wires_exact_0x1f84_registers_and_stream_alignment_across_all_16_phases() {
    let fixture = PilotFixture::canonical_48x48_grayscale().unwrap();
    let core0 = DecCore::new(0).unwrap();
    let bufs = default_hbm_and_host_buffers(fixture.jpeg_bytes.len() as u64);
    let plan = PilotPlan::build(
        core0,
        HL225_DRIVER_MASK,
        HL225_DEC0_TIER_A_SYNTHESIS,
        &fixture,
        bufs,
        PilotPolicy::default(),
    )
    .unwrap();

    // Must remain strictly offline-gated (cannot pass live RegisterProbe gate).
    assert_eq!(
        plan.capability,
        CapabilityLevel::SimulatedWithUnverifiedTableLayout
    );
    assert_ne!(plan.capability, CapabilityLevel::RegisterProbe);

    // Exact hardware register spot checks:
    assert_eq!(plan.regs.swreg2_dev_cfg, 0x0000_3400); // tab_swap=3, clk_gate_e=1
    assert_eq!((plan.regs.swreg3_dec_ctrl0 >> 27), DecMode::Jpeg as u32);
    assert_eq!((plan.regs.swreg3_dec_ctrl0 >> 15) & 1, 1); // dec_out_dis=1 (PP0 only!)
    assert_eq!((plan.regs.swreg3_dec_ctrl0 >> 6) & 1, 1); // slice_dec_dis=1
    assert_eq!((plan.regs.swreg3_dec_ctrl0 >> 3) & 1, 0); // l2_shaper_e=0
    assert_eq!(plan.regs.swreg3_dec_ctrl0 & 1, 1); // last_buffer_e=1
    assert_eq!(plan.regs.swreg4_pic_params, (6u32 << 19) | (6u32 << 6)); // 48/8 = 6 CBs
    assert_eq!(plan.regs.swreg58_dev_cfg2, 0x0000_0210); // buswidth=2 (128b), burst=16
    assert_eq!(plan.regs.swreg60_axi_id, 0);
    assert_eq!(plan.regs.swreg258_strm_buf_len, plan.regs.swreg6_stream_len);
    assert_eq!(plan.regs.swreg259_strm_start_off, 0);
    assert_eq!(plan.regs.swreg265_axi4_misc, 0x0100_4000);
    assert_eq!(plan.regs.swreg266_cfg_misc, 0x0000_0400);
    assert_eq!(plan.regs.swreg318_ext_timeout, 0x8050_0000);
    assert_eq!(plan.regs.swreg319_timeout, 0x8050_0000);
    assert_eq!(plan.regs.swreg320_pp0_cfg, 0x0000_0001); // pp_out_e=1, tile_e=0
    assert_eq!(plan.regs.swreg321_pp0_swap, 0);
    assert_eq!(plan.regs.swreg322_pp0_scale0, 0x0010_0000); // out_fmt=4 (monochrome 8b)
    assert_eq!(plan.regs.swreg329_pp0_stride, 128u32 << 16);
    assert_eq!(plan.regs.swreg331_pp0_in_wh, (48u32 << 16) | 48u32);
    assert_eq!(plan.regs.swreg332_pp0_out_wh, (48u32 << 16) | 48u32);
    assert_eq!(plan.regs.swreg342_pp1_cfg, 0);

    // Stream alignment invariant: aligned_base + start_bit/8 == stream_va + scan_data_offset.
    assert_eq!(plan.regs.aligned_scan_base_va & 0xF, 0);
    assert_eq!(plan.regs.strm_start_bit % 8, 0);
    assert_eq!(
        plan.regs.aligned_scan_base_va + u64::from(plan.regs.strm_start_bit / 8),
        bufs.stream_span.dev_va + fixture.parsed.scan_data_offset as u64
    );

    // Sweep all 16 scan-offset alignment phases by injecting a valid COM (0xFF 0xFE)
    // comment segment right after SOI of varying payload length 0..16 bytes.
    for pad in 0..16usize {
        let mut shifted = Vec::with_capacity(fixture.jpeg_bytes.len() + 4 + pad);
        shifted.extend_from_slice(&fixture.jpeg_bytes[..2]); // SOI
        shifted.extend_from_slice(&[0xFF, 0xFE]);
        shifted.extend_from_slice(&((2 + pad) as u16).to_be_bytes());
        shifted.resize(shifted.len() + pad, 0x20);
        shifted.extend_from_slice(&fixture.jpeg_bytes[2..]);

        let f = PilotFixture::from_jpeg_bytes(shifted).unwrap();
        let b = default_hbm_and_host_buffers(f.jpeg_bytes.len() as u64);
        let p = PilotPlan::build(
            core0,
            HL225_DRIVER_MASK,
            HL225_DEC0_TIER_A_SYNTHESIS,
            &f,
            b,
            PilotPolicy::default(),
        )
        .unwrap();
        let expected_phase = (f.parsed.scan_data_offset as u64) & 0xF;
        assert_eq!(p.regs.aligned_scan_base_va & 0xF, 0);
        assert_eq!(u64::from(p.regs.strm_start_bit), expected_phase * 8);
        assert_eq!(p.regs.swreg5_strm_ctrl >> 25, (expected_phase * 8) as u32);
        assert_eq!(
            p.regs.aligned_scan_base_va + u64::from(p.regs.aligned_stream_len),
            b.stream_span.dev_va + f.jpeg_bytes.len() as u64
        );
        for clear in [false, true] {
            let mut sim = crate::dec::sim::SimDevice::new_vc8000d_1f84(core0);
            let report = sim.execute_pilot_plan(&p, &f, clear).unwrap();
            assert_eq!(report.exact_pixel_matches, 48 * 48);
            assert_scan_mapping(&sim, &p, &f);
        }
    }
}

fn assert_scan_mapping(sim: &crate::dec::sim::SimDevice, plan: &PilotPlan, fixture: &PilotFixture) {
    let span = plan.buffers.stream_span;
    let scan_offset = fixture.parsed.scan_data_offset;
    let base = span.dev_va + scan_offset as u64;
    let skip = (base & 15) as usize;
    let regions = sim
        .regions
        .iter()
        .filter(|r| {
            r.dev_va < span.dev_va + span.bytes && span.dev_va < r.dev_va + r.payload_len() as u64
        })
        .collect::<Vec<_>>();
    assert_eq!(regions.len(), 1);
    let r = regions[0];
    assert_eq!(r.dev_va, base & !15);
    assert!(!r.writable);
    let (prefix, scan) = r.payload().split_at(skip);
    assert_eq!(prefix, &([0xa5; 15])[..skip]);
    assert_eq!(scan, &fixture.jpeg_bytes[scan_offset..]);
}

#[test]
fn core_mask_enforces_hl225_0x1ff_topology() {
    let fixture = PilotFixture::canonical_48x48_grayscale().unwrap();
    let bufs = default_hbm_and_host_buffers(fixture.jpeg_bytes.len() as u64);

    // Cores 0..=8 enabled in 0x1ff -> PASS
    for id in 0..=8 {
        let core = DecCore::new(id).unwrap();
        PilotPlan::build(
            core,
            HL225_DRIVER_MASK,
            HL225_DEC0_TIER_A_SYNTHESIS,
            &fixture,
            bufs,
            PilotPolicy::default(),
        )
        .unwrap();
    }
    // Core 9 disabled in 0x1ff -> FAIL CLOSED
    let core9 = DecCore::new(9).unwrap();
    let err = PilotPlan::build(
        core9,
        HL225_DRIVER_MASK,
        HL225_DEC0_TIER_A_SYNTHESIS,
        &fixture,
        bufs,
        PilotPolicy::default(),
    )
    .unwrap_err();
    assert_eq!(
        err,
        PilotError::DisabledCore {
            core_id: 9,
            enabled_mask: HL225_DRIVER_MASK,
        }
    );
}

#[test]
fn buffer_policy_alignment_and_aliasing_checks_fail_closed() {
    let fixture = PilotFixture::canonical_48x48_grayscale().unwrap();
    let core0 = DecCore::new(0).unwrap();
    let base = default_hbm_and_host_buffers(fixture.jpeg_bytes.len() as u64);

    // Strict policy rejects Host PMMU USERPTR for media buffers.
    let mut host_media = base;
    host_media.out_y_span =
        PinnedSpan::new(0xFFF0_0000_0020_0000, PILOT_Y_BUFFER_BYTES, true).unwrap();
    assert!(matches!(
        PilotPlan::build(
            core0,
            HL225_DRIVER_MASK,
            HL225_DEC0_TIER_A_SYNTHESIS,
            &fixture,
            host_media,
            PilotPolicy {
                require_hbm_for_media: true
            }
        ),
        Err(PilotError::BufferLayout(_))
    ));
    // Relaxed offline policy accepts Host PMMU media buffers.
    PilotPlan::build(
        core0,
        HL225_DRIVER_MASK,
        HL225_DEC0_TIER_A_SYNTHESIS,
        &fixture,
        host_media,
        PilotPolicy {
            require_hbm_for_media: false,
        },
    )
    .unwrap();

    // CFG LBW aperture rejected.
    let mut cfg_va = base;
    cfg_va.vsi_status_span = PinnedSpan::new(CFG_BASE + 0x1000, 64, true).unwrap();
    assert!(matches!(
        PilotPlan::build(
            core0,
            HL225_DRIVER_MASK,
            HL225_DEC0_TIER_A_SYNTHESIS,
            &fixture,
            cfg_va,
            PilotPolicy::default()
        ),
        Err(PilotError::BufferLayout(_))
    ));

    // Misaligned stream (< 16B) and qtable (< 64B) rejected.
    let mut bad_strm = base;
    bad_strm.stream_span = PinnedSpan::new(0x1001_0000_0010_0008, 4096, false).unwrap();
    assert!(matches!(
        PilotPlan::build(
            core0,
            HL225_DRIVER_MASK,
            HL225_DEC0_TIER_A_SYNTHESIS,
            &fixture,
            bad_strm,
            PilotPolicy::default()
        ),
        Err(PilotError::BufferLayout(_))
    ));
    let mut bad_qtbl = base;
    bad_qtbl.qtable_span =
        PinnedSpan::new(0x1001_0000_0011_0020, PILOT_QTABLE_BUFFER_BYTES, false).unwrap();
    assert!(matches!(
        PilotPlan::build(
            core0,
            HL225_DRIVER_MASK,
            HL225_DEC0_TIER_A_SYNTHESIS,
            &fixture,
            bad_qtbl,
            PilotPolicy::default()
        ),
        Err(PilotError::BufferLayout(_))
    ));

    // Overlapping spans rejected.
    let mut overlap = base;
    overlap.qtable_span = PinnedSpan::new(
        base.stream_span.dev_va + 64,
        PILOT_QTABLE_BUFFER_BYTES,
        false,
    )
    .unwrap();
    assert!(matches!(
        PilotPlan::build(
            core0,
            HL225_DRIVER_MASK,
            HL225_DEC0_TIER_A_SYNTHESIS,
            &fixture,
            overlap,
            PilotPolicy::default()
        ),
        Err(PilotError::BufferLayout(_))
    ));
}

#[test]
fn zero_trust_verifier_passes_clean_and_catches_every_single_byte_tamper_and_fault() {
    let fixture = PilotFixture::canonical_48x48_grayscale().unwrap();
    let core0 = DecCore::new(0).unwrap();
    let bufs = default_hbm_and_host_buffers(fixture.jpeg_bytes.len() as u64);
    let plan = PilotPlan::build(
        core0,
        HL225_DRIVER_MASK,
        HL225_DEC0_TIER_A_SYNTHESIS,
        &fixture,
        bufs,
        PilotPolicy::default(),
    )
    .unwrap();

    let mut cb_host = vec![0u8; PILOT_CB_BUFFER_BYTES as usize];
    let mut vcmd_st = vec![0u8; PILOT_VCMD_STATUS_BYTES as usize];
    let mut vsi_st = vec![0u8; PILOT_VSI_STATUS_BYTES as usize];
    let mut out_y = vec![0u8; PILOT_Y_BUFFER_BYTES as usize];
    simulate_clean_pilot_execution(
        &plan,
        &fixture,
        &mut cb_host,
        &mut vcmd_st,
        &mut vsi_st,
        &mut out_y,
    );

    // 1. Clean HL-225 retirement with SWREG17=0 (VDEC_BRDG_CTRL auto-cleared) AND SWREG17=IRQ_JMP.
    for sw17 in [0u32, vcmd::IRQ_JMP] {
        let rep = verify_pilot_execution(
            &plan,
            &fixture,
            PilotVcmdRetirement::clean_hl225(sw17),
            &cb_host,
            &vcmd_st,
            &vsi_st,
            &out_y,
            0,
        )
        .unwrap();
        assert_eq!(rep.max_abs_pixel_diff, 0);
        assert_eq!(
            rep.exact_pixel_matches,
            (PILOT_WIDTH * PILOT_HEIGHT) as usize
        );
        assert!(rep.guard_bytes_verified > 10_000);
    }

    // 2. IEEE-1180 ±1 LSB tolerance behavior.
    let mut out_y_1lsb = out_y.clone();
    out_y_1lsb[3 * PILOT_Y_STRIDE as usize + 17] =
        out_y_1lsb[3 * PILOT_Y_STRIDE as usize + 17].wrapping_add(1);
    assert!(matches!(
        verify_pilot_execution(
            &plan,
            &fixture,
            PilotVcmdRetirement::clean_hl225(0),
            &cb_host,
            &vcmd_st,
            &vsi_st,
            &out_y_1lsb,
            0,
        ),
        Err(PilotError::PixelMismatch { x: 17, y: 3, .. })
    ));
    let rep1 = verify_pilot_execution(
        &plan,
        &fixture,
        PilotVcmdRetirement::clean_hl225(0),
        &cb_host,
        &vcmd_st,
        &vsi_st,
        &out_y_1lsb,
        1,
    )
    .unwrap();
    assert_eq!(rep1.max_abs_pixel_diff, 1);

    // 3. 1-byte guard tamper tests across EVERY guard region.
    {
        let mut bad_cb = cb_host.clone();
        bad_cb[4] ^= 0x01;
        assert!(matches!(
            verify_pilot_execution(
                &plan,
                &fixture,
                PilotVcmdRetirement::clean_hl225(0),
                &bad_cb,
                &vcmd_st,
                &vsi_st,
                &out_y,
                0,
            ),
            Err(PilotError::GuardCorrupted {
                region: "cb_payload",
                ..
            })
        ));
    }
    {
        let mut bad_cb_tail = cb_host.clone();
        bad_cb_tail[plan.cb_bytes.len()] ^= 0x80;
        assert!(matches!(
            verify_pilot_execution(
                &plan,
                &fixture,
                PilotVcmdRetirement::clean_hl225(0),
                &bad_cb_tail,
                &vcmd_st,
                &vsi_st,
                &out_y,
                0,
            ),
            Err(PilotError::GuardCorrupted {
                region: "cb_tail",
                ..
            })
        ));
    }
    {
        let mut bad_vcmd_tail = vcmd_st.clone();
        bad_vcmd_tail[0x70] ^= 0x01;
        assert!(matches!(
            verify_pilot_execution(
                &plan,
                &fixture,
                PilotVcmdRetirement::clean_hl225(0),
                &cb_host,
                &bad_vcmd_tail,
                &vsi_st,
                &out_y,
                0,
            ),
            Err(PilotError::GuardCorrupted {
                region: "vcmd_status_tail",
                ..
            })
        ));
    }
    {
        let mut bad_vsi_tail = vsi_st.clone();
        bad_vsi_tail[32] ^= 0x01;
        assert!(matches!(
            verify_pilot_execution(
                &plan,
                &fixture,
                PilotVcmdRetirement::clean_hl225(0),
                &cb_host,
                &vcmd_st,
                &bad_vsi_tail,
                &out_y,
                0,
            ),
            Err(PilotError::GuardCorrupted {
                region: "vsi_status_tail",
                ..
            })
        ));
    }
    {
        // Row-tail guard tamper on row 23, col 48 (first guard byte after active width!).
        let mut bad_row_tail = out_y.clone();
        bad_row_tail[23 * PILOT_Y_STRIDE as usize + PILOT_WIDTH as usize] ^= 0x01;
        assert!(matches!(
            verify_pilot_execution(
                &plan,
                &fixture,
                PilotVcmdRetirement::clean_hl225(0),
                &cb_host,
                &vcmd_st,
                &vsi_st,
                &bad_row_tail,
                0,
            ),
            Err(PilotError::GuardCorrupted {
                region: "out_y_row_tail",
                ..
            })
        ));
    }
    {
        // Page-tail guard tamper at byte 6144.
        let mut bad_page_tail = out_y.clone();
        bad_page_tail[PILOT_Y_SURFACE_BYTES] ^= 0x01;
        assert!(matches!(
            verify_pilot_execution(
                &plan,
                &fixture,
                PilotVcmdRetirement::clean_hl225(0),
                &cb_host,
                &vcmd_st,
                &vsi_st,
                &bad_page_tail,
                0,
            ),
            Err(PilotError::GuardCorrupted {
                region: "out_y_page_tail",
                ..
            })
        ));
    }

    // 4. Stale STATUS_POISON_U32 left in VCMD or VSI dump fails closed.
    {
        let mut poisoned = vcmd_st.clone();
        poisoned[4..8].copy_from_slice(&STATUS_POISON_U32.to_le_bytes());
        assert!(matches!(
            verify_pilot_execution(
                &plan,
                &fixture,
                PilotVcmdRetirement::clean_hl225(0),
                &cb_host,
                &poisoned,
                &vsi_st,
                &out_y,
                0,
            ),
            Err(PilotError::Retirement(_))
        ));
    }
    {
        let mut poisoned = vsi_st.clone();
        poisoned[20..24].copy_from_slice(&STATUS_POISON_U32.to_le_bytes());
        assert!(matches!(
            verify_pilot_execution(
                &plan,
                &fixture,
                PilotVcmdRetirement::clean_hl225(0),
                &cb_host,
                &vcmd_st,
                &poisoned,
                &out_y,
                0,
            ),
            Err(PilotError::Retirement(_))
        ));
    }

    // 5. Every VCMD retirement fault / unbalanced AXI / abnormal SWREG17 fails closed.
    let bad_retirements: Vec<(&str, PilotVcmdRetirement)> = vec![
        ("idle state", {
            let mut r = PilotVcmdRetirement::clean_hl225(0);
            r.swreg15_axi_status = WorkState::Idle.as_u32();
            r
        }),
        ("abort state", {
            let mut r = PilotVcmdRetirement::clean_hl225(0);
            r.swreg15_axi_status = WorkState::Abort.as_u32();
            r
        }),
        ("start trigger stuck", {
            let mut r = PilotVcmdRetirement::clean_hl225(0);
            r.swreg16_control = vcmd::CTRL_START_TRIGGER;
            r
        }),
        ("exe!=2", {
            let mut r = PilotVcmdRetirement::clean_hl225(0);
            r.swreg3_exe_count = 1;
            r
        }),
        ("unbalanced AR_LEN", {
            let mut r = PilotVcmdRetirement::clean_hl225(0);
            r.swreg7_r_beats -= 1;
            r
        }),
        ("unbalanced AW/B", {
            let mut r = PilotVcmdRetirement::clean_hl225(0);
            r.swreg14_b -= 1;
            r
        }),
        (
            "IRQ_BUSERR",
            PilotVcmdRetirement::clean_hl225(vcmd::IRQ_BUSERR),
        ),
        (
            "IRQ_TIMEOUT",
            PilotVcmdRetirement::clean_hl225(vcmd::IRQ_TIMEOUT),
        ),
        (
            "IRQ_CMDERR",
            PilotVcmdRetirement::clean_hl225(vcmd::IRQ_CMDERR),
        ),
        (
            "IRQ_ABORT",
            PilotVcmdRetirement::clean_hl225(vcmd::IRQ_ABORT),
        ),
        (
            "IRQ_RESET",
            PilotVcmdRetirement::clean_hl225(vcmd::IRQ_RESET),
        ),
        (
            "IRQ_ENDCMD",
            PilotVcmdRetirement::clean_hl225(vcmd::IRQ_ENDCMD),
        ),
    ];
    for (label, ret) in bad_retirements {
        assert!(
            matches!(
                verify_pilot_execution(
                    &plan, &fixture, ret, &cb_host, &vcmd_st, &vsi_st, &out_y, 0,
                ),
                Err(PilotError::Retirement(_))
            ),
            "VCMD retirement fault {label} must fail closed"
        );
    }

    // 6. Every VSI SWREG1 fault bit (and missing IRQ_RDY_INT) fails closed.
    for bit in [
        vsi::IRQ_STRM_CORRUPTED,
        vsi::IRQ_ABORT_INT,
        vsi::IRQ_BUS_INT,
        vsi::IRQ_BUFFER_INT,
        vsi::IRQ_ASO_INT,
        vsi::IRQ_ERROR_INT,
        vsi::IRQ_TIMEOUT,
        vsi::IRQ_EXT_TIMEOUT_INT,
    ] {
        let mut bad_vsi = vsi_st.clone();
        let faulty = vsi::IRQ_IRQ | vsi::IRQ_RDY_INT | bit;
        bad_vsi[4..8].copy_from_slice(&faulty.to_le_bytes());
        assert!(
            matches!(
                verify_pilot_execution(
                    &plan,
                    &fixture,
                    PilotVcmdRetirement::clean_hl225(0),
                    &cb_host,
                    &vcmd_st,
                    &bad_vsi,
                    &out_y,
                    0,
                ),
                Err(PilotError::Retirement(_))
            ),
            "VSI SWREG1 fault bit {bit:#x} must fail closed"
        );
    }
    {
        let mut no_rdy = vsi_st.clone();
        no_rdy[4..8].copy_from_slice(&vsi::IRQ_IRQ.to_le_bytes());
        assert!(matches!(
            verify_pilot_execution(
                &plan,
                &fixture,
                PilotVcmdRetirement::clean_hl225(0),
                &cb_host,
                &vcmd_st,
                &no_rdy,
                &out_y,
                0,
            ),
            Err(PilotError::Retirement(_))
        ));
    }
}

#[test]
fn preflight_auditor_catches_wire_mutations_for_stall_tab_swap_and_tile_mode() {
    let fixture = PilotFixture::canonical_48x48_grayscale().unwrap();
    let core0 = DecCore::new(0).unwrap();
    let bufs = default_hbm_and_host_buffers(fixture.jpeg_bytes.len() as u64);
    let plan = PilotPlan::build(
        core0,
        HL225_DRIVER_MASK,
        HL225_DEC0_TIER_A_SYNTHESIS,
        &fixture,
        bufs,
        PilotPolicy::default(),
    )
    .unwrap();

    // Mutate STALL(0x0100) -> legacy broken STALL(0x0001) in CB0 and confirm audit fails.
    let stall_good =
        ((Opcode::Stall as u32) << vcmd::OPCODE_SHIFT) | u32::from(VCMD_STALL_MASK_VSI_DEC);
    let stall_bad = ((Opcode::Stall as u32) << vcmd::OPCODE_SHIFT) | 0x0001u32;
    let mut bad_stall_plan = plan.clone();
    let pos = bad_stall_plan.cb_bytes[..plan.first_cb_bytes as usize]
        .chunks_exact(4)
        .position(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) == stall_good)
        .expect("STALL(0x0100) word present in CB0");
    bad_stall_plan.cb_bytes[pos * 4..pos * 4 + 4].copy_from_slice(&stall_bad.to_le_bytes());
    assert!(matches!(
        preflight_audit_plan(&bad_stall_plan, &fixture),
        Err(PilotError::WireAudit(_))
    ));

    // Mutate SWREG2 tab_swap=3 -> 0 in CB0 and confirm audit fails.
    let mut bad_swap_plan = plan.clone();
    let pos2 = bad_swap_plan.cb_bytes[..plan.first_cb_bytes as usize]
        .chunks_exact(4)
        .position(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) == 0x0000_3400)
        .expect("SWREG2 0x3400 word present in CB0");
    bad_swap_plan.cb_bytes[pos2 * 4..pos2 * 4 + 4].copy_from_slice(&0x0000_0400u32.to_le_bytes());
    assert!(matches!(
        preflight_audit_plan(&bad_swap_plan, &fixture),
        Err(PilotError::WireAudit(_))
    ));

    // Mutate SWREG320 tile_e=0 -> 1 (0x9) in CB0 and confirm audit fails.
    let mut bad_tile_plan = plan.clone();
    // SWREG318..334 payload starts with two 0x8050_0000 words followed by SWREG320=0x1.
    let pos318 = bad_tile_plan.cb_bytes[..plan.first_cb_bytes as usize]
        .chunks_exact(4)
        .position(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) == PILOT_TIMEOUT_OVERRIDE_WORD)
        .expect("SWREG318 timeout word present in CB0");
    let pos320 = pos318 + 2;
    assert_eq!(
        read_u32_le(&bad_tile_plan.cb_bytes, pos320 * 4),
        0x0000_0001
    );
    bad_tile_plan.cb_bytes[pos320 * 4..pos320 * 4 + 4]
        .copy_from_slice(&0x0000_0009u32.to_le_bytes());
    assert!(matches!(
        preflight_audit_plan(&bad_tile_plan, &fixture),
        Err(PilotError::WireAudit(_))
    ));

    // Promotion blockers must stay explicitly enumerated and non-empty.
    assert!(UNRESOLVED_PROMOTION_ASSUMPTIONS.len() >= 6);
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[test]
fn vc8000d_1f84_simulator_executes_pilot_plan_scan_only_and_proves_canonical_output() {
    use crate::dec::VcmdPlan;
    use crate::dec::sim::{GuardedRegion, SimDevice, SimProfile};
    use g2cf_proto::dec::vsi::{CscStandard, PixelFormat, SurfaceDesc};
    use g2cf_proto::dec::{JPEG_QTABLE_ALIGNED_BYTES, SUB_VSI_DEC};

    let core0 = DecCore::new(0).unwrap();
    let fixture = PilotFixture::canonical_48x48_grayscale().unwrap();
    let bufs = default_hbm_and_host_buffers(fixture.jpeg_bytes.len() as u64);
    let plan = PilotPlan::build(
        core0,
        HL225_DRIVER_MASK,
        HL225_DEC0_TIER_A_SYNTHESIS,
        &fixture,
        bufs,
        PilotPolicy::default(),
    )
    .unwrap();

    // Verify canonical diagnostic fixture determinism (stable across rebuilds).
    let fixture2 = PilotFixture::canonical_48x48_grayscale().unwrap();
    assert_eq!(fixture.jpeg_bytes, fixture2.jpeg_bytes);
    assert_eq!(fixture.qtable_dma, fixture2.qtable_dma);
    assert_eq!(fixture.reference_y, fixture2.reference_y);
    assert_eq!(fixture.reference_y.len(), 48 * 48);
    assert_ne!(fnv1a_64(&fixture.reference_y), 0);

    // 1. Execute the scan with poison in the alignment gap, testing both
    //    SWREG17=IRQ_JMP (auto_clear=false) and SWREG17=0 (HL-225 VDEC_BRDG_CTRL
    //    NRM_MSIX_FLOW_MASK=0x2 APB W1C auto-clear).
    for auto_clear in [false, true] {
        let mut sim = SimDevice::new_vc8000d_1f84(core0);
        assert_eq!(sim.profile, SimProfile::Vc8000d1f84);
        // Verify exact Tier A/B reset defaults including SWREG320 = 0x8 (tiled reset!).
        assert_eq!(sim.vcmd_regs[0], EXPECTED_VCMD_VERSION);
        assert_eq!(sim.vsi_regs[2], 0x0000_0454);
        assert_eq!(sim.vsi_regs[58], 0x0000_0010);
        assert_eq!(sim.vsi_regs[309], REQUIRED_VSI_BUILD_ID);
        assert_eq!(sim.vsi_regs[320], 0x0000_0008);

        let report = sim.execute_pilot_plan(&plan, &fixture, auto_clear).unwrap();
        assert_scan_mapping(&sim, &plan, &fixture);
        assert_eq!(report.exact_pixel_matches, 48 * 48);
        assert_eq!(report.max_abs_pixel_diff, 0);
        assert_eq!(
            report.vsi_status.swreg1_irq,
            vsi::IRQ_IRQ | vsi::IRQ_RDY_INT
        );
        assert_eq!(report.vsi_status.swreg320_pp0_status, 0x0000_0001);
        assert_eq!(
            report.vsi_status.swreg315_strm_end_off,
            plan.regs.aligned_stream_len
        );
        assert_eq!(
            report.vsi_status.strm_end_va,
            plan.regs.aligned_scan_base_va + u64::from(plan.regs.aligned_stream_len)
        );
        assert_eq!(
            sim.vsi_regs[1], 0,
            "post-RREG WREG SWREG1=0 must leave core quiescent"
        );
        assert_eq!(sim.normal_irq_count, 1);
        assert_eq!(sim.abnormal_irq_count, 0);
        assert_eq!(
            sim.vcmd_regs[17],
            if auto_clear { 0 } else { vcmd::IRQ_JMP }
        );
    }

    // 2. Cross-profile isolation: PilotPlan MUST fail on GenericSimulated!
    let mut generic_sim = SimDevice::new(core0);
    assert!(matches!(
        generic_sim.execute_pilot_plan(&plan, &fixture, false),
        Err(PilotError::WireAudit(_))
    ));
    // And a GenericSimulated VcmdPlan MUST fail on Vc8000d1f84!
    let (generic_plan, _, generic_qblob) = VcmdPlan::build_vc8000d_jpeg_decode(
        core0,
        HL225_DRIVER_MASK,
        &fixture.jpeg_bytes,
        PinnedSpan::new(0xFFF0_0000_0080_0000, 512, false).unwrap(),
        PinnedSpan::new(0xFFF0_0000_0080_2000, 4096, true).unwrap(),
        PinnedSpan::new(0xFFF0_0000_0080_4000, 64, true).unwrap(),
        PinnedSpan::new(
            0xFFF0_0000_0080_6000,
            fixture.jpeg_bytes.len() as u64,
            false,
        )
        .unwrap(),
        PinnedSpan::new(
            0xFFF0_0000_0080_A000,
            JPEG_QTABLE_ALIGNED_BYTES as u64,
            false,
        )
        .unwrap(),
        Some(SurfaceDesc {
            format: PixelFormat::Gray8 as u32,
            width: 48,
            height: 48,
            y_stride: 48,
            c_stride: 0,
            reserved: 0,
            plane0_va: 0xFFF0_0000_0081_0000,
            plane1_va: 0,
            plane2_va: 0,
            plane0_bytes: 48 * 48,
            plane1_bytes: 0,
            plane2_bytes: 0,
        }),
        None,
        CscStandard::Bt601Full,
    )
    .unwrap();
    let mut sim_1f84 = SimDevice::new_vc8000d_1f84(core0);
    let mut g_cb = GuardedRegion::new(0xFFF0_0000_0080_0000, 512, 64, false);
    g_cb.payload_mut()[..generic_plan.cb_bytes.len()].copy_from_slice(&generic_plan.cb_bytes);
    let mut g_strm = GuardedRegion::new(0xFFF0_0000_0080_6000, fixture.jpeg_bytes.len(), 64, false);
    g_strm.payload_mut().copy_from_slice(&fixture.jpeg_bytes);
    let mut g_qtbl =
        GuardedRegion::new(0xFFF0_0000_0080_A000, JPEG_QTABLE_ALIGNED_BYTES, 64, false);
    g_qtbl.payload_mut()[..generic_qblob.len()].copy_from_slice(&generic_qblob);
    sim_1f84.add_region(g_cb).unwrap();
    sim_1f84
        .add_region(GuardedRegion::new(0xFFF0_0000_0080_2000, 4096, 64, true))
        .unwrap();
    sim_1f84
        .add_region(GuardedRegion::new(0xFFF0_0000_0080_4000, 64, 64, true))
        .unwrap();
    sim_1f84.add_region(g_strm).unwrap();
    sim_1f84.add_region(g_qtbl).unwrap();
    sim_1f84
        .add_region(GuardedRegion::new(0xFFF0_0000_0081_0000, 48 * 48, 64, true))
        .unwrap();
    assert_eq!(sim_1f84.execute_plan(&generic_plan), Err(Error::Bitstream));

    // 3. Direct low-level Vc8000d1f84 simulator fault-rejection tests (bypassing
    //    preflight_audit_plan to prove the simulator itself fails closed on
    //    STALL(0x0001), tab_swap=0, tile_e=1, SWREG322=0, and direct-out writes).
    let run_raw_1f84 = |mut_cb: &dyn Fn(&mut [u8])| -> crate::dec::Result<()> {
        let mut s = SimDevice::new_vc8000d_1f84(core0);
        let scan_only = &fixture.jpeg_bytes[fixture.parsed.scan_data_offset..];
        let mut cb_bytes = plan.cb_bytes.clone();
        mut_cb(&mut cb_bytes);
        let mut cb_r = GuardedRegion::new(plan.buffers.cb_span.dev_va, cb_bytes.len(), 64, false);
        cb_r.payload_mut().copy_from_slice(&cb_bytes);
        let mut scan_r = GuardedRegion::new(
            plan.regs.aligned_scan_base_va,
            plan.regs.aligned_stream_len as usize,
            64,
            false,
        );
        let (gap, data) = scan_r
            .payload_mut()
            .split_at_mut((plan.regs.strm_start_bit / 8) as usize);
        gap.fill(0x5a);
        data.copy_from_slice(scan_only);
        let mut qt_r = GuardedRegion::new(
            plan.buffers.qtable_span.dev_va,
            fixture.qtable_dma.len(),
            64,
            false,
        );
        qt_r.payload_mut().copy_from_slice(&fixture.qtable_dma);
        s.add_region(cb_r).unwrap();
        s.add_region(GuardedRegion::new(
            plan.buffers.vcmd_status_span.dev_va,
            PILOT_VCMD_STATUS_BYTES as usize,
            64,
            true,
        ))
        .unwrap();
        s.add_region(GuardedRegion::new(
            plan.buffers.vsi_status_span.dev_va,
            PILOT_VSI_STATUS_BYTES as usize,
            64,
            true,
        ))
        .unwrap();
        s.add_region(scan_r).unwrap();
        s.add_region(qt_r).unwrap();
        s.add_region(GuardedRegion::new(
            plan.buffers.out_y_span.dev_va,
            PILOT_Y_BUFFER_BYTES as usize,
            64,
            true,
        ))
        .unwrap();
        s.basic_setup(g2cf_proto::dec::DEFAULT_TIMEOUT_CYCLES);
        s.reset_core();
        s.basic_setup(g2cf_proto::dec::DEFAULT_TIMEOUT_CYCLES);
        s.vcmd_regs[20] = plan.buffers.cb_span.dev_va as u32;
        s.vcmd_regs[21] = (plan.buffers.cb_span.dev_va >> 32) as u32;
        s.vcmd_regs[22] = plan.first_cb_bytes / 8;
        s.vcmd_regs[26] = 0;
        s.vcmd_regs[24] = plan.rdy_cmdbuf_count;
        s.vcmd_regs[3] = 0;
        s.vcmd_regs[16] = vcmd::CTRL_START_TRIGGER;
        s.run_engine()
    };

    // (a) STALL(0x0100) -> STALL(0x0001) fails with IRQ_TIMEOUT!
    let stall_good =
        ((Opcode::Stall as u32) << vcmd::OPCODE_SHIFT) | u32::from(VCMD_STALL_MASK_VSI_DEC);
    let stall_bad = ((Opcode::Stall as u32) << vcmd::OPCODE_SHIFT) | 0x0001u32;
    assert_eq!(
        run_raw_1f84(&|cb| {
            let p = cb[..plan.first_cb_bytes as usize]
                .chunks_exact(4)
                .position(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) == stall_good)
                .unwrap();
            cb[p * 4..p * 4 + 4].copy_from_slice(&stall_bad.to_le_bytes());
        }),
        Err(Error::Fault(vcmd::IRQ_TIMEOUT))
    );

    // (b) SWREG2 tab_swap=3 -> 0 fails with Error::Bitstream!
    assert_eq!(
        run_raw_1f84(&|cb| {
            let p = cb[..plan.first_cb_bytes as usize]
                .chunks_exact(4)
                .position(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) == 0x0000_3400)
                .unwrap();
            cb[p * 4..p * 4 + 4].copy_from_slice(&0x0000_0400u32.to_le_bytes());
        }),
        Err(Error::Bitstream)
    );

    // (c) SWREG320 tile_e=0 -> 1 fails with Error::Bitstream!
    assert_eq!(
        run_raw_1f84(&|cb| {
            let p = cb[..plan.first_cb_bytes as usize]
                .chunks_exact(4)
                .position(|c| {
                    u32::from_le_bytes([c[0], c[1], c[2], c[3]]) == PILOT_TIMEOUT_OVERRIDE_WORD
                })
                .unwrap()
                + 2;
            cb[p * 4..p * 4 + 4].copy_from_slice(&0x0000_0009u32.to_le_bytes());
        }),
        Err(Error::Bitstream)
    );

    // (d) SWREG322 monochrome format=4 -> 0 fails with Error::Bitstream!
    assert_eq!(
        run_raw_1f84(&|cb| {
            let p = cb[..plan.first_cb_bytes as usize]
                .chunks_exact(4)
                .position(|c| {
                    u32::from_le_bytes([c[0], c[1], c[2], c[3]]) == PILOT_TIMEOUT_OVERRIDE_WORD
                })
                .unwrap()
                + 4;
            cb[p * 4..p * 4 + 4].copy_from_slice(&0u32.to_le_bytes());
        }),
        Err(Error::Bitstream)
    );

    // (e) Writing SWREG64 direct-out before decode fails closed on 0x1f84!
    assert_eq!(
        run_raw_1f84(&|cb| {
            // Change the single-word WREG SWREG60 header to target SWREG64 instead.
            let hdr60 = ((Opcode::Wreg as u32) << vcmd::OPCODE_SHIFT)
                | (1u32 << vcmd::LENGTH_SHIFT)
                | u32::from(SUB_VSI_DEC + SWREG60_AXI_ID_BASE);
            let hdr64 = ((Opcode::Wreg as u32) << vcmd::OPCODE_SHIFT)
                | (1u32 << vcmd::LENGTH_SHIFT)
                | u32::from(SUB_VSI_DEC + vsi::SWREG64_OUT_Y_MSB);
            let p = cb[..plan.first_cb_bytes as usize]
                .chunks_exact(4)
                .position(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) == hdr60)
                .unwrap();
            cb[p * 4..p * 4 + 4].copy_from_slice(&hdr64.to_le_bytes());
        }),
        Err(Error::Bitstream)
    );
}

#[test]
fn pilot_soundness_and_validation_holes_fail_closed() {
    let fixture = PilotFixture::canonical_48x48_grayscale().unwrap();
    let core0 = DecCore::new(0).unwrap();
    let bufs = default_hbm_and_host_buffers(fixture.jpeg_bytes.len() as u64);
    let plan = PilotPlan::build(
        core0,
        HL225_DRIVER_MASK,
        HL225_DEC0_TIER_A_SYNTHESIS,
        &fixture,
        bufs,
        PilotPolicy::default(),
    )
    .unwrap();

    // 1. Empty DQT and empty DHT segments rejected by parse_grayscale_jpeg.
    let empty_dqt = [0xFFu8, 0xD8, 0xFF, 0xDB, 0x00, 0x02, 0xFF, 0xD9];
    assert!(matches!(
        parse_grayscale_jpeg(&empty_dqt),
        Err(PilotError::InvalidBitstream(_))
    ));
    let empty_dht = [0xFFu8, 0xD8, 0xFF, 0xC4, 0x00, 0x02, 0xFF, 0xD9];
    assert!(matches!(
        parse_grayscale_jpeg(&empty_dht),
        Err(PilotError::InvalidBitstream(_))
    ));

    // 2. Illegal 0xFF 0xFF 0x00 fill before byte stuffing rejected!
    let mut bad_ff = fixture.jpeg_bytes.clone();
    let stuff_pos = bad_ff[fixture.parsed.scan_data_offset..fixture.parsed.eoi_offset]
        .windows(2)
        .position(|w| w == [0xFF, 0x00])
        .unwrap()
        + fixture.parsed.scan_data_offset;
    bad_ff.insert(stuff_pos, 0xFF);
    assert!(matches!(
        parse_grayscale_jpeg(&bad_ff),
        Err(PilotError::InvalidBitstream(_))
    ));

    // 3. Invalid DHT symbol (DC > 11) rejected eagerly at parse time.
    let mut bad_dht = fixture.jpeg_bytes.clone();
    let dht_pos = bad_dht.windows(2).position(|w| w == [0xFF, 0xC4]).unwrap();
    // DHT layout: FF C4 len_hi len_lo tc_th(0x00) bits[16] vals[...]
    bad_dht[dht_pos + 5 + 16] = 12;
    assert!(matches!(
        parse_grayscale_jpeg(&bad_dht),
        Err(PilotError::InvalidBitstream(_))
    ));

    // 4. Mutated ParsedGrayscaleJpeg bounds never panic in reference_decode_grayscale_jpeg.
    let mut bad_parsed = fixture.parsed.clone();
    bad_parsed.eoi_offset = fixture.jpeg_bytes.len() + 100;
    assert!(matches!(
        reference_decode_grayscale_jpeg(&fixture.jpeg_bytes, &bad_parsed),
        Err(PilotError::InvalidBitstream(_))
    ));

    // 5. Encoder rejects oversized width > 4096 without u16 truncation.
    assert!(matches!(
        encode_grayscale_baseline_jpeg(65536, 8, &PILOT_QTABLE_ZIGZAG, &[]),
        Err(PilotError::UnsupportedGeometry { .. })
    ));

    // 6. disassemble_cb decodes raw_len=0 as 1024 and rejects reserved bits on STALL/JMP/NOP/END.
    let mut rreg_1024 = [0u8; 16];
    let hdr_rreg0 = (Opcode::Rreg as u32) << vcmd::OPCODE_SHIFT;
    rreg_1024[0..4].copy_from_slice(&hdr_rreg0.to_le_bytes());
    rreg_1024[4..8].copy_from_slice(&0x1000u32.to_le_bytes());
    let dec = disassemble_cb(&rreg_1024).unwrap();
    assert_eq!(
        dec[0],
        DecodedPacket::Rreg {
            start_reg: 0,
            count: 1024,
            fix: false,
            dst_va: 0x1000,
        }
    );
    let bad_stall_rsvd = [0x00u8, 0x01, 0x01, 0x48, 0, 0, 0, 0]; // Stall with bit 16 set
    assert!(matches!(
        disassemble_cb(&bad_stall_rsvd),
        Err(PilotError::WireAudit(_))
    ));
    let bad_nop_rsvd = [0x01u8, 0x00, 0x00, 0x18, 0, 0, 0, 0]; // Nop with bit 0 set
    assert!(matches!(
        disassemble_cb(&bad_nop_rsvd),
        Err(PilotError::WireAudit(_))
    ));

    // 7. preflight_audit_plan rejects tampered SWREG58, SWREG322, and qtable Huffman symbols!
    let mut bad_sw58 = plan.clone();
    let p58 = bad_sw58.cb_bytes[..plan.first_cb_bytes as usize]
        .chunks_exact(4)
        .position(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) == PILOT_SWREG58_DEFAULT)
        .unwrap();
    bad_sw58.cb_bytes[p58 * 4..p58 * 4 + 4].copy_from_slice(&0x0000_0010u32.to_le_bytes());
    assert!(matches!(
        preflight_audit_plan(&bad_sw58, &fixture),
        Err(PilotError::WireAudit(_))
    ));

    let mut bad_fix = fixture.clone();
    bad_fix.qtable_dma[64] ^= 0x01; // flip AC1 Huffman symbol byte
    assert!(matches!(
        preflight_audit_plan(&plan, &bad_fix),
        Err(PilotError::InvalidBitstream(_))
    ));

    // 8. verify_pilot_execution rejects all-zero AXI counters, tiled SWREG320, and abnormal dump SWREG17!
    let mut cb_host = vec![0u8; PILOT_CB_BUFFER_BYTES as usize];
    let mut vcmd_st = vec![0u8; PILOT_VCMD_STATUS_BYTES as usize];
    let mut vsi_st = vec![0u8; PILOT_VSI_STATUS_BYTES as usize];
    let mut out_y = vec![0u8; PILOT_Y_BUFFER_BYTES as usize];
    simulate_clean_pilot_execution(
        &plan,
        &fixture,
        &mut cb_host,
        &mut vcmd_st,
        &mut vsi_st,
        &mut out_y,
    );

    let mut zero_axi = PilotVcmdRetirement::clean_hl225(0);
    zero_axi.swreg6_ar_len = 0;
    zero_axi.swreg7_r_beats = 0;
    assert!(!zero_axi.axi_balanced());
    assert!(matches!(
        verify_pilot_execution(
            &plan, &fixture, zero_axi, &cb_host, &vcmd_st, &vsi_st, &out_y, 0
        ),
        Err(PilotError::Retirement(_))
    ));

    let mut tiled_vsi = vsi_st.clone();
    tiled_vsi[28..32].copy_from_slice(&0x0000_0009u32.to_le_bytes());
    assert!(matches!(
        verify_pilot_execution(
            &plan,
            &fixture,
            PilotVcmdRetirement::clean_hl225(0),
            &cb_host,
            &vcmd_st,
            &tiled_vsi,
            &out_y,
            0,
        ),
        Err(PilotError::Retirement(_))
    ));

    let mut bad_dump_irq = vcmd_st.clone();
    bad_dump_irq[vcmd::REG_IRQ_STATUS as usize..vcmd::REG_IRQ_STATUS as usize + 4]
        .copy_from_slice(&vcmd::IRQ_BUSERR.to_le_bytes());
    assert!(matches!(
        verify_pilot_execution(
            &plan,
            &fixture,
            PilotVcmdRetirement::clean_hl225(0),
            &cb_host,
            &bad_dump_irq,
            &vsi_st,
            &out_y,
            0,
        ),
        Err(PilotError::Retirement(_))
    ));

    // Zero SWREG62 MB location or non-advancing SWREG168/169 stream end VA fail closed.
    let mut zero_mb = vsi_st.clone();
    zero_mb[16..20].copy_from_slice(&0u32.to_le_bytes());
    assert!(matches!(
        verify_pilot_execution(
            &plan,
            &fixture,
            PilotVcmdRetirement::clean_hl225(0),
            &cb_host,
            &vcmd_st,
            &zero_mb,
            &out_y,
            0,
        ),
        Err(PilotError::Retirement(_))
    ));
    let mut stuck_end = vsi_st.clone();
    stuck_end[8..12]
        .copy_from_slice(&((plan.regs.aligned_scan_base_va >> 32) as u32).to_le_bytes());
    stuck_end[12..16].copy_from_slice(&(plan.regs.aligned_scan_base_va as u32).to_le_bytes());
    assert!(matches!(
        verify_pilot_execution(
            &plan,
            &fixture,
            PilotVcmdRetirement::clean_hl225(0),
            &cb_host,
            &vcmd_st,
            &stuck_end,
            &out_y,
            0,
        ),
        Err(PilotError::Retirement(_))
    ));
}

#[test]
fn fixture_metadata_reference_and_plan_regs_mutations_fail_closed() {
    let fixture = PilotFixture::canonical_48x48_grayscale().unwrap();
    let core0 = DecCore::new(0).unwrap();
    let bufs = default_hbm_and_host_buffers(fixture.jpeg_bytes.len() as u64);
    let plan = PilotPlan::build(
        core0,
        HL225_DRIVER_MASK,
        HL225_DEC0_TIER_A_SYNTHESIS,
        &fixture,
        bufs,
        PilotPolicy::default(),
    )
    .unwrap();

    let mut cb_host = vec![0u8; PILOT_CB_BUFFER_BYTES as usize];
    let mut vcmd_st = vec![0u8; PILOT_VCMD_STATUS_BYTES as usize];
    let mut vsi_st = vec![0u8; PILOT_VSI_STATUS_BYTES as usize];
    let mut out_y = vec![0u8; PILOT_Y_BUFFER_BYTES as usize];
    simulate_clean_pilot_execution(
        &plan,
        &fixture,
        &mut cb_host,
        &mut vcmd_st,
        &mut vsi_st,
        &mut out_y,
    );

    // 1. Mutate `fixture.parsed` fields (scan_data_offset, qtable, Huffman bits/vals, stuffed count).
    let mut mut_scan_off = fixture.clone();
    mut_scan_off.parsed.scan_data_offset += 1;
    let mut mut_qtable = fixture.clone();
    mut_qtable.parsed.qtable_zigzag[0] = mut_qtable.parsed.qtable_zigzag[0].wrapping_add(1);
    let mut mut_dc_val = fixture.clone();
    mut_dc_val.parsed.dc_vals.swap(0, 1);
    let mut mut_stuffed = fixture.clone();
    mut_stuffed.parsed.stuffed_ff_count += 1;

    // 2. Mutate `fixture.reference_y` (even 1 pixel bit flip must fail closed, never hide a diff).
    let mut mut_ref = fixture.clone();
    mut_ref.reference_y[17] ^= 0x01;

    // 3. Mutate `fixture.jpeg_bytes` (alter APP0 comment byte or scan byte after construction).
    let mut mut_jpg = fixture.clone();
    let scan_mid = fixture.parsed.scan_data_offset + 8;
    mut_jpg.jpeg_bytes[scan_mid] ^= 0x01;

    for (label, bad_fix) in [
        ("parsed.scan_data_offset", mut_scan_off),
        ("parsed.qtable_zigzag", mut_qtable),
        ("parsed.dc_vals", mut_dc_val),
        ("parsed.stuffed_ff_count", mut_stuffed),
        ("reference_y", mut_ref),
        ("jpeg_bytes", mut_jpg),
    ] {
        assert!(
            matches!(
                PilotPlan::build(
                    core0,
                    HL225_DRIVER_MASK,
                    HL225_DEC0_TIER_A_SYNTHESIS,
                    &bad_fix,
                    bufs,
                    PilotPolicy::default(),
                ),
                Err(PilotError::InvalidBitstream(_))
            ),
            "PilotPlan::build must reject mutated {label}"
        );
        assert!(
            matches!(
                preflight_audit_plan(&plan, &bad_fix),
                Err(PilotError::InvalidBitstream(_))
            ),
            "preflight_audit_plan must reject mutated {label}"
        );
        assert!(
            matches!(
                verify_pilot_execution(
                    &plan,
                    &bad_fix,
                    PilotVcmdRetirement::clean_hl225(0),
                    &cb_host,
                    &vcmd_st,
                    &vsi_st,
                    &out_y,
                    0,
                ),
                Err(PilotError::InvalidBitstream(_))
            ),
            "verify_pilot_execution must reject mutated {label}"
        );
    }

    // 4. Mutate `plan.regs` or `plan.rdy_cmdbuf_count` without touching `cb_bytes`.
    let mut bad_regs = plan.clone();
    bad_regs.regs.aligned_stream_len += 16;
    assert!(matches!(
        preflight_audit_plan(&bad_regs, &fixture),
        Err(PilotError::WireAudit(_))
    ));
    assert!(matches!(
        verify_pilot_execution(
            &bad_regs,
            &fixture,
            PilotVcmdRetirement::clean_hl225(0),
            &cb_host,
            &vcmd_st,
            &vsi_st,
            &out_y,
            0,
        ),
        Err(PilotError::WireAudit(_))
    ));

    let mut bad_rdy = plan.clone();
    bad_rdy.rdy_cmdbuf_count = 1;
    assert!(matches!(
        preflight_audit_plan(&bad_rdy, &fixture),
        Err(PilotError::WireAudit(_))
    ));
}

#[test]
fn vendor_and_optimized_huffman_slots_normalize_and_unproved_layouts_reject() {
    use crate::dec::sim::SimDevice;

    let base = PilotFixture::canonical_48x48_grayscale().unwrap();
    let core0 = DecCore::new(0).unwrap();

    // 1. Rewrite canonical JPEG to use DQT Tq=1 and DHT Th=1 (with an extra
    //    unused Th=0 table), matching encoders that emit secondary baseline slots.
    let mut slotted = base.jpeg_bytes.clone();
    let dqt_pos = slotted.windows(2).position(|w| w == [0xFF, 0xDB]).unwrap();
    let sof_pos = slotted.windows(2).position(|w| w == [0xFF, 0xC0]).unwrap();
    let dht_dc_pos = slotted.windows(2).position(|w| w == [0xFF, 0xC4]).unwrap();
    let dht_ac_pos = slotted[dht_dc_pos + 2..]
        .windows(2)
        .position(|w| w == [0xFF, 0xC4])
        .unwrap()
        + dht_dc_pos
        + 2;
    let sos_pos = slotted.windows(2).position(|w| w == [0xFF, 0xDA]).unwrap();
    slotted[dqt_pos + 4] = 0x01; // DQT Pq=0, Tq=1
    slotted[sof_pos + 12] = 0x01; // SOF0 component 0 Tq=1
    slotted[dht_dc_pos + 4] = 0x01; // DHT DC Th=1
    slotted[dht_ac_pos + 4] = 0x11; // DHT AC Th=1
    slotted[sos_pos + 6] = 0x11; // SOS Td=1, Ta=1
    // Also prepend an unused minimal valid Th=0 DC+AC DHT segment right before DHT DC Th=1.
    let mut unused_dht = vec![0xFF, 0xC4, 0x00, 0x26];
    unused_dht.push(0x00); // DC Th=0
    unused_dht.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    unused_dht.push(0x00);
    unused_dht.push(0x10); // AC Th=0
    unused_dht.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    unused_dht.push(0x00);
    let mut dual_slot = Vec::with_capacity(slotted.len() + unused_dht.len());
    dual_slot.extend_from_slice(&slotted[..dht_dc_pos]);
    dual_slot.extend_from_slice(&unused_dht);
    dual_slot.extend_from_slice(&slotted[dht_dc_pos..]);

    let fix_slot = PilotFixture::from_jpeg_bytes(dual_slot).unwrap();
    assert_eq!(fix_slot.reference_y, base.reference_y);
    assert_eq!(fix_slot.qtable_dma, base.qtable_dma);
    let bufs = default_hbm_and_host_buffers(fix_slot.jpeg_bytes.len() as u64);
    let plan = PilotPlan::build(
        core0,
        HL225_DRIVER_MASK,
        HL225_DEC0_TIER_A_SYNTHESIS,
        &fix_slot,
        bufs,
        PilotPolicy::default(),
    )
    .unwrap();
    let mut sim = SimDevice::new_vc8000d_1f84(core0);
    let rep = sim.execute_pilot_plan(&plan, &fix_slot, true).unwrap();
    assert_eq!(rep.exact_pixel_matches, 48 * 48);
    assert_eq!(rep.max_abs_pixel_diff, 0);

    // 2. Minimal 1-symbol optimized Huffman tables (constant 128 gray 48x48 frame).
    let mut minimal = Vec::new();
    minimal.extend_from_slice(&[0xFF, 0xD8]); // SOI
    minimal.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
    minimal.extend_from_slice(&PILOT_QTABLE_ZIGZAG);
    minimal.extend_from_slice(&[
        0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x30, 0x00, 0x30, 0x01, 0x01, 0x11, 0x00,
    ]);
    // 1-symbol DC table (sym 0 -> code 0, len 1) and 1-symbol AC table (sym 0x00 EOB -> code 0, len 1).
    minimal.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x00]);
    minimal.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    minimal.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x10]);
    minimal.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    minimal.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00]);
    // 36 blocks x (1-bit DC0 '0' + 1-bit EOB '0') = 72 zero bits = 9 zero bytes!
    minimal.extend_from_slice(&[0x00; 9]);
    minimal.extend_from_slice(&[0xFF, 0xD9]);

    let fix_min = PilotFixture::from_jpeg_bytes(minimal).unwrap();
    assert_eq!(fix_min.parsed.dc_vals, vec![0]);
    assert_eq!(fix_min.parsed.ac_vals, vec![0]);
    assert!(fix_min.reference_y.iter().all(|&p| p == 128));
    let plan_min = PilotPlan::build(
        core0,
        HL225_DRIVER_MASK,
        HL225_DEC0_TIER_A_SYNTHESIS,
        &fix_min,
        default_hbm_and_host_buffers(fix_min.jpeg_bytes.len() as u64),
        PilotPolicy::default(),
    )
    .unwrap();
    let mut sim_min = SimDevice::new_vc8000d_1f84(core0);
    let rep_min = sim_min
        .execute_pilot_plan(&plan_min, &fix_min, false)
        .unwrap();
    assert_eq!(rep_min.exact_pixel_matches, 48 * 48);

    // 3. Controlled rejections of non-baseline / unproved layouts:
    // (a) Non-baseline DHT Th=2
    let mut bad_th2 = base.jpeg_bytes.clone();
    bad_th2[dht_dc_pos + 4] = 0x02;
    assert!(matches!(
        PilotFixture::from_jpeg_bytes(bad_th2),
        Err(PilotError::InvalidBitstream(_))
    ));
    // (b) 16-bit DQT Pq=1
    let mut bad_pq1 = base.jpeg_bytes.clone();
    bad_pq1[dqt_pos + 4] = 0x10;
    assert!(matches!(
        PilotFixture::from_jpeg_bytes(bad_pq1),
        Err(PilotError::InvalidBitstream(_))
    ));
    // (c) Non-zero DRI restart interval (unproved in fixed DRI=0 pilot)
    let mut with_dri = Vec::with_capacity(base.jpeg_bytes.len() + 6);
    with_dri.extend_from_slice(&base.jpeg_bytes[..sos_pos]);
    with_dri.extend_from_slice(&[0xFF, 0xDD, 0x00, 0x04, 0x00, 0x06]);
    with_dri.extend_from_slice(&base.jpeg_bytes[sos_pos..]);
    assert!(matches!(
        PilotFixture::from_jpeg_bytes(with_dri),
        Err(PilotError::InvalidBitstream(_))
    ));
    // (d) SOF0 non-1x1 sampling factor (hv=0x22)
    let mut bad_hv = base.jpeg_bytes.clone();
    bad_hv[sof_pos + 11] = 0x22;
    assert!(matches!(
        PilotFixture::from_jpeg_bytes(bad_hv),
        Err(PilotError::InvalidBitstream(_))
    ));
    // (e) Progressive SOF2 marker
    let mut bad_sof2 = base.jpeg_bytes.clone();
    bad_sof2[sof_pos + 1] = 0xC2;
    assert!(matches!(
        PilotFixture::from_jpeg_bytes(bad_sof2),
        Err(PilotError::InvalidBitstream(_))
    ));
    // (f) Oversized > PILOT_MAX_JPEG_BYTES rejected fail-closed
    let oversized = vec![0xFFu8; PILOT_MAX_JPEG_BYTES + 1];
    assert!(matches!(
        PilotFixture::from_jpeg_bytes(oversized),
        Err(PilotError::InvalidBitstream(_))
    ));
}
