// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline-default CLI and wire-vector generator for Gaudi 2 DEC (`VCMD`/`VC8000D`).
//!
//! Subcommands:
//! - `info`: print Gaudi 2 10-core DEC topology, addresses, IRQs, SOBs, and capability matrix.
//! - `sim-probe`: execute a Tier B VCMD probe + RREG-to-SOB plan on the simulator.
//! - `sim-jpeg [file.jpg]`: decode a synthetic or user-supplied Baseline JPEG via VCMD sim.
//! - `sim-pilot`: verify the build 0x1f84 grayscale diagnostic and optional external Y8 results.
//! - `plan-h264`, `plan-hevc`, `plan-vp9`: inspect a stream and preview fields offline.
//! - `sim-pp`: execute a standalone `DEC_MODE_RAW_PP` crop + RGB24 conversion via VCMD sim.
//! - `inspect-cb <file.bin>`: parse and fail-closed validate a binary VCMD command buffer.
//! - `vectors <out_dir>`: emit deterministic binary cross-wire vectors for `upstream check_wire.sh`.
//! - `live-probe` and `live-synth` require `--device`, `--core K|all` and `--confirm-live`.

use g2cf_exec::dec::jpeg::{
    decode_baseline_jpeg, encode_baseline_jpeg, format_planes, ycbcr_to_rgb,
};
use g2cf_exec::dec::sim::{GuardedRegion, SimCodecCfg, SimDevice};
use g2cf_exec::dec::video_hdr::{self, VideoDpbPlan, VideoHeaderPlan};
use g2cf_exec::dec::{PinnedSpan, VcmdPlan};
use g2cf_proto::crc::ieee_crc32;
use g2cf_proto::dec::fault::{IrqClassification, WorkState};
use g2cf_proto::dec::vcmd::{self, validate_cb};
use g2cf_proto::dec::vsi::{
    CropRect, CscStandard, DecMode, JpegSampling, PixelFormat, SurfaceDesc,
};
use g2cf_proto::dec::{
    ABI, CAPS_DEFAULT, CapabilityLevel, DEC_COUNT, DecCore, JPEG_QTABLE_ALIGNED_BYTES, MAGIC,
    sm0_sob_cfg_addr,
};
use std::env;
use std::fs;
use std::io::Read;
use std::path::Path;
use std::process;

fn usage() -> ! {
    eprintln!(
        "usage: g2cf-dec <subcommand>\n\
         \n\
         Offline subcommands (default, zero device access):\n\
           info                         Show Gaudi 2 DEC topology and capability levels\n\
           sim-probe [core]             Run VCMD probe + RREG-to-SOB on software simulator\n\
           sim-jpeg [path.jpg]          Decode Baseline JPEG through VCMD+VC8000D simulator\n\
           sim-pilot [--input FILE.jpg] [--compare GRAY] | --export DIR\n\
                                        Verify the 48x48 build 0x1f84 grayscale pilot\n\
           plan-h264 <file.264>         Preview H.264 Annex-B headers, DPB and registers\n\
           plan-hevc <file.hevc>        Preview HEVC Annex-B headers, DPB and registers\n\
           plan-vp9 <file.ivf>          Preview first VP9 keyframe, DPB and registers\n\
           sim-pp                       Run standalone RAW_PP crop+RGB24 on simulator\n\
           inspect-cb <cb.bin>          Fail-closed validate a binary VCMD command buffer\n\
           vectors <out_dir>            Write C11/Rust cross-wire verification vectors\n\
         \n\
         Strictly opt-in live hardware subcommand:\n\
           live-probe|live-synth --device <path> --core <0..9|all> --confirm-live"
    );
    process::exit(2);
}

fn cmd_info() {
    println!("G2CFirm DEC ABI magic={MAGIC:#010x} abi={ABI} caps={CAPS_DEFAULT:#010x}");
    println!("Hardware: 10 fixed-function VDEC cores (NOT Stage-5 ARCs)");
    println!(
        "Core  Location       CMD_BASE    CFG_ADDR            MSIX(N/A)  SM0_SOB(N/A)  RAZWI(xl,yl,xh)"
    );
    for id in 0..DEC_COUNT {
        let c = DecCore::new(id).unwrap();
        let loc = match c.location() {
            g2cf_proto::dec::DecLocation::Dcore { dcore, instance } => {
                format!("DCORE{dcore}_DEC{instance}")
            }
            g2cf_proto::dec::DecLocation::PcieShared { instance } => {
                format!("PCIE_DEC{instance}  ")
            }
        };
        let (xl, yl, xh) = c.razwi_coords();
        println!(
            "{id:4}  {loc:13}  {:#010x}  {:#018x}  {:2}/{:<2}      {:2}/{:<2}         ({xl},{yl},{xh})",
            c.cmd_base_offset(),
            c.cmd_block_addr(),
            c.msix_normal(),
            c.msix_abnormal(),
            c.reserved_sob_normal(),
            c.reserved_sob_abnormal(),
        );
    }
    println!("\nExplicit capability levels:");
    println!(
        "  VCMD register probe                         : RegisterProbe (SOB loopback simulated only)"
    );
    println!(
        "  Baseline JPEG (mode {})                      : {:?}",
        DecMode::Jpeg as u32,
        DecMode::Jpeg.capability_level()
    );
    println!(
        "  Standalone RAW_PP (mode {})                  : {:?}",
        DecMode::RawPp as u32,
        DecMode::RawPp.capability_level()
    );
    println!(
        "  H.264 H10P (mode {}) / HEVC ({}) / VP9 ({}) : {:?}",
        DecMode::H264H10p as u32,
        DecMode::Hevc as u32,
        DecMode::Vp9 as u32,
        DecMode::H264H10p.capability_level()
    );
}

fn cmd_sim_probe(core_id: u32) -> Result<(), String> {
    let core = DecCore::new(core_id).map_err(|e| e.to_string())?;
    let cb_va = 0xFFF0_0000_0010_0000;
    let st_va = 0xFFF0_0000_0010_2000;
    let plan = VcmdPlan::build_probe(
        core,
        0x3FF,
        PinnedSpan::new(cb_va, 4096, false).map_err(|e| e.to_string())?,
        PinnedSpan::new(st_va, 4096, true).map_err(|e| e.to_string())?,
        Some((4, 0x000C_0DE0)),
    )
    .map_err(|e| e.to_string())?;

    let mut sim = SimDevice::new(core);
    sim.sob_base_va = sm0_sob_cfg_addr(0).map_err(|e| e.to_string())?;
    let mut cb_reg = GuardedRegion::new(cb_va, 4096, 64, false);
    cb_reg.payload_mut()[..plan.cb_bytes.len()].copy_from_slice(&plan.cb_bytes);
    let mut st_reg = GuardedRegion::new(st_va, 4096, 64, true);
    st_reg.poison_u32();
    sim.add_region(cb_reg).map_err(|e| e.to_string())?;
    sim.add_region(st_reg).map_err(|e| e.to_string())?;

    let rep = sim.execute_plan(&plan).map_err(|e| e.to_string())?;
    if sim.sobs[4] != 0x000C_0DE0 {
        return Err("simulated SOB mismatch".into());
    }
    println!(
        "PASS sim-probe core={} cb_bytes={} observed_cb_id={} sob[4]={:#x} irq={:#x} guards=OK",
        core.id(),
        plan.cb_bytes.len(),
        rep.observed_cb_id,
        sim.sobs[4],
        rep.vcmd_irq_status
    );
    Ok(())
}

fn synthetic_yuv(w: u32, h: u32) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let n = (w as usize) * (h as usize);
    let mut y = vec![0u8; n];
    let mut u = vec![128u8; n];
    let mut v = vec![128u8; n];
    for row in 0..h {
        for col in 0..w {
            let i = (row * w + col) as usize;
            y[i] = ((row * 9 + col * 7 + 16) & 0xFF) as u8;
            u[i] = (80 + ((col * 5) & 0x5F)) as u8;
            v[i] = (132 + ((row * 5) & 0x5F)) as u8;
        }
    }
    (y, u, v)
}

// Bound the in-memory, offline inspectors independently of stream metadata.
const MAX_MEDIA_BYTES: u64 = 64 << 20;

fn read_input(path: &str, limit: u64) -> Result<Vec<u8>, String> {
    let meta = fs::metadata(path).map_err(|e| format!("input {path}: {e}"))?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > limit {
        return Err(format!(
            "expected a nonempty regular file up to {limit} bytes"
        ));
    }
    let file = fs::File::open(path).map_err(|e| format!("read {path}: {e}"))?;
    let open_meta = file.metadata().map_err(|e| format!("read {path}: {e}"))?;
    if !open_meta.is_file() || open_meta.len() != meta.len() {
        return Err("input changed or is not a regular file".into());
    }
    let mut data = Vec::new();
    file.take(limit + 1)
        .read_to_end(&mut data)
        .map_err(|e| format!("read {path}: {e}"))?;
    if data.len() as u64 != meta.len() {
        return Err("input size changed".into());
    }
    Ok(data)
}

/// Display only the partial header-derived model. These words omit
/// reference lists, auxiliary data and frame state. No command is emitted.
fn print_preview(
    codec: &str,
    header: VideoHeaderPlan,
    dpb: VideoDpbPlan,
    metadata: String,
    words: &[(u16, u32)],
) -> Result<(), String> {
    if header.capability != CapabilityLevel::MetadataAndRegisterMapOnly
        || header.ensure_executable().is_ok()
    {
        return Err("expected a non-executable header plan".into());
    }
    println!(
        "PLAN codec={} capability={:?} execution=blocked partial=true mode={} visible={}x{} coded={}x{} bit_depth={} profile={} y_stride={} c_stride={} min_frame_bytes={}",
        codec,
        header.capability,
        header.mode as u32,
        header.width,
        header.height,
        header.coded_width,
        header.coded_height,
        header.bit_depth,
        header.profile_idc,
        header.aligned_y_stride,
        header.aligned_c_stride,
        header.min_frame_bytes
    );
    println!("HEADER {metadata}");
    println!(
        "DPB estimate=true slots={} y_bytes={} c_bytes={} mv_bytes={} total_dpb_bytes={}",
        dpb.dpb_slots, dpb.frame_y_bytes, dpb.frame_c_bytes, dpb.dir_mv_bytes, dpb.total_dpb_bytes
    );
    println!(
        "AUX tile_bytes={} scale_list_bytes={} prob_bytes={} i4x4_or_dc_bytes={} vert_filt_bytes={} vert_sao_bytes={} bsd_ctrl_bytes={}",
        dpb.tile_table_bytes,
        dpb.scale_list_bytes,
        dpb.prob_table_bytes,
        dpb.i4x4_or_dc_bytes,
        dpb.vert_filt_bytes,
        dpb.vert_sao_bytes,
        dpb.bsd_ctrl_bytes
    );
    for (number, value) in words {
        println!("SWREG{number}={value:#010x}");
    }
    Ok(())
}

fn cmd_video(codec: &str, path: &str) -> Result<(), String> {
    let input = read_input(path, MAX_MEDIA_BYTES)?;
    match codec {
        "plan-h264" => {
            let p = video_hdr::plan_h264_annexb(&input).map_err(|e| e.to_string())?;
            let r = p.regs;
            print_preview(
                "h264",
                p.header,
                p.dpb,
                format!(
                    "pps={} idr={} max_refs={} chroma_format={} cabac={}",
                    p.has_pps, p.has_idr_slice, p.max_num_ref_frames, p.chroma_format_idc, p.cabac
                ),
                &[
                    (2, r.swreg2_dev_cfg),
                    (3, r.swreg3_dec_ctrl0),
                    (4, r.swreg4_pic_params),
                    (5, r.swreg5_strm_ctrl),
                    (6, r.swreg6_stream_len),
                    (7, r.swreg7_ctrl4),
                    (8, r.swreg8_ctrl5),
                    (9, r.swreg9_ctrl6),
                    (13, r.swreg13_qp),
                    (38, r.swreg38_ref_lterm),
                    (39, r.swreg39_ref_valid),
                    (314, r.swreg314_out_stride),
                ],
            )
        }
        "plan-hevc" => {
            let p = video_hdr::plan_hevc_annexb(&input).map_err(|e| e.to_string())?;
            let r = p.regs;
            print_preview(
                "hevc",
                p.header,
                p.dpb,
                format!(
                    "pps={} max_dec_pic_buffering={} chroma_format={} ctb={}",
                    p.has_pps, p.max_dec_pic_buffering, p.chroma_format_idc, p.ctb_size
                ),
                &[
                    (2, r.swreg2_dev_cfg),
                    (3, r.swreg3_dec_ctrl0),
                    (4, r.swreg4_pic_params),
                    (5, r.swreg5_strm_ctrl),
                    (6, r.swreg6_stream_len),
                    (7, r.swreg7_ctrl4),
                    (8, r.swreg8_ctrl5),
                    (9, r.swreg9_ctrl6),
                    (12, r.swreg12_cb_cfg),
                    (13, r.swreg13_trb_qp),
                    (314, r.swreg314_out_stride),
                ],
            )
        }
        "plan-vp9" => {
            let p = video_hdr::plan_vp9_ivf(&input).map_err(|e| e.to_string())?;
            let r = p.regs;
            print_preview(
                "vp9",
                p.header,
                p.dpb,
                format!(
                    "keyframe={} color_space={} full_range={} tile_cols_log2={} tile_rows_log2={} base_q_idx={} loop_filter_level={}",
                    p.is_keyframe,
                    p.color_space,
                    p.full_range,
                    p.tile_cols_log2,
                    p.tile_rows_log2,
                    p.base_q_idx,
                    p.loop_filter_level
                ),
                &[
                    (2, r.swreg2_dev_cfg),
                    (3, r.swreg3_dec_ctrl0),
                    (4, r.swreg4_pic_params),
                    (6, r.swreg6_stream_len),
                    (8, r.swreg8_bitdepth),
                    (11, r.swreg11_tile_lf),
                    (13, r.swreg13_quant),
                    (14, r.swreg14_lf),
                    (20, r.swreg20_pic_wh),
                    (30, r.swreg30_color_ref),
                    (314, r.swreg314_out_stride),
                ],
            )
        }
        _ => Err("unknown video preview".into()),
    }
}

struct SimPilotArgs<'a> {
    input: Option<&'a str>,
    export: Option<&'a str>,
    compare: Option<&'a str>,
}

fn parse_sim_pilot_args(args: &[String]) -> Result<SimPilotArgs<'_>, ()> {
    let mut opts = SimPilotArgs {
        input: None,
        export: None,
        compare: None,
    };
    for pair in args.chunks(2) {
        let [flag, value] = pair else { return Err(()) };
        if value.is_empty() || value.starts_with("--") {
            return Err(());
        }
        let slot = match flag.as_str() {
            "--input" => &mut opts.input,
            "--compare" => &mut opts.compare,
            "--export" if args.len() == 2 => &mut opts.export,
            _ => return Err(()),
        };
        if slot.replace(value.as_str()).is_some() {
            return Err(());
        }
    }
    Ok(opts)
}

// Synthetic VMAs only. No plan or command buffer crosses into a device process.
fn sim_pilot(args: &[String]) -> Result<(), String> {
    use g2cf_exec::dec::pilot::{
        EXPECTED_VCMD_VERSION, HL225_DEC0_TIER_A_SYNTHESIS, PILOT_CB_BUFFER_BYTES, PILOT_HEIGHT,
        PILOT_MAX_JPEG_BYTES, PILOT_QTABLE_BUFFER_BYTES, PILOT_VCMD_STATUS_BYTES,
        PILOT_VSI_STATUS_BYTES, PILOT_VSI_STATUS_WORDS, PILOT_WIDTH, PILOT_Y_BUFFER_BYTES,
        PILOT_Y_STRIDE, PILOT_Y_SURFACE_BYTES, PilotBuffers, PilotFixture, PilotPlan, PilotPolicy,
        REQUIRED_VSI_BUILD_ID,
    };
    use g2cf_exec::dec::sim::SimProfile;
    use std::io::Write;

    let opts = parse_sim_pilot_args(args).unwrap_or_else(|()| usage());
    let fixture = match opts.input {
        Some(path) => {
            let bytes = read_input(path, PILOT_MAX_JPEG_BYTES as u64)?;
            PilotFixture::from_jpeg_bytes(bytes).map_err(|e| e.to_string())?
        }
        None => PilotFixture::canonical_48x48_grayscale().map_err(|e| e.to_string())?,
    };
    let expected_pixels = (PILOT_WIDTH * PILOT_HEIGHT) as usize;
    // PilotFixture checks two independent decoders before returning the pixels.
    let reference = &fixture.reference_y;
    let stream_bytes = (fixture.jpeg_bytes.len() as u64)
        .max(4096)
        .next_multiple_of(4096);
    let span = |va, bytes, write| PinnedSpan::new(va, bytes, write).map_err(|e| e.to_string());
    let buffers = PilotBuffers {
        cb_span: span(0xfff0_0000_0010_0000, PILOT_CB_BUFFER_BYTES, false)?,
        vcmd_status_span: span(0xfff0_0000_0010_2000, PILOT_VCMD_STATUS_BYTES, true)?,
        vsi_status_span: span(0xfff0_0000_0010_4000, PILOT_VSI_STATUS_BYTES, true)?,
        stream_span: span(0x1001_6000_0010_0000, stream_bytes, false)?,
        qtable_span: span(0x1001_6000_0012_0000, PILOT_QTABLE_BUFFER_BYTES, false)?,
        out_y_span: span(0x1001_6000_0013_0000, PILOT_Y_BUFFER_BYTES, true)?,
    };
    let core = DecCore::new(0).map_err(|e| e.to_string())?;
    let plan = PilotPlan::build(
        core,
        1,
        HL225_DEC0_TIER_A_SYNTHESIS,
        &fixture,
        buffers,
        PilotPolicy::default(),
    )
    .map_err(|e| e.to_string())?;
    let expected_guards = (PILOT_CB_BUFFER_BYTES as usize - plan.cb_bytes.len())
        + (PILOT_VCMD_STATUS_BYTES as usize - 0x70)
        + (PILOT_VSI_STATUS_BYTES as usize - PILOT_VSI_STATUS_WORDS * 4)
        + (PILOT_HEIGHT as usize) * ((PILOT_Y_STRIDE - PILOT_WIDTH) as usize)
        + (PILOT_Y_BUFFER_BYTES as usize - PILOT_Y_SURFACE_BYTES);
    let expected_mb_loc = ((PILOT_HEIGHT / 8) << 16) | (PILOT_WIDTH / 8);
    let expected_end_va = plan.regs.aligned_scan_base_va + u64::from(plan.regs.aligned_stream_len);

    for clear in [false, true] {
        let mut sim = SimDevice::new_vc8000d_1f84(core);
        if sim.profile != SimProfile::Vc8000d1f84
            || sim.vcmd_regs[0] != EXPECTED_VCMD_VERSION
            || sim.vsi_regs[309] != REQUIRED_VSI_BUILD_ID
            || sim.vsi_regs[320] != 0x0000_0008
        {
            return Err("unexpected build 0x1f84 simulator reset state".into());
        }
        let report = sim
            .execute_pilot_plan(&plan, &fixture, clear)
            .map_err(|e| e.to_string())?;
        if report.max_abs_pixel_diff != 0
            || report.exact_pixel_matches != expected_pixels
            || report.guard_bytes_verified != expected_guards
        {
            return Err("scan-only simulation disagrees with reference pixels or guards".into());
        }
        if report.vsi_status.swreg0_id != HL225_DEC0_TIER_A_SYNTHESIS[0]
            || report.vsi_status.swreg1_irq
                != (g2cf_proto::dec::vsi::IRQ_IRQ | g2cf_proto::dec::vsi::IRQ_RDY_INT)
            || report.vsi_status.strm_end_va != expected_end_va
            || report.vsi_status.swreg315_strm_end_off != plan.regs.aligned_stream_len
            || report.vsi_status.swreg62_mb_loc != expected_mb_loc
            || report.vsi_status.swreg63_perf_cycles == 0
            || report.vsi_status.swreg320_pp0_status != 0x0000_0001
        {
            return Err("VSI status dump failed exact build 0x1f84 terminal invariants".into());
        }
        // The shared verifier checks both valid terminal IRQ values, every
        // pixel, all stride and tail guards, the AXI counts and both CBs.
        // Here the selected simulation mode determines which IRQ must remain.
        let expected_irq = if clear { 0 } else { vcmd::IRQ_JMP };
        if sim.normal_irq_count != 1
            || sim.abnormal_irq_count != 0
            || sim.pilot_retirement().swreg17_irq_status != expected_irq
        {
            return Err("unexpected VCMD interrupt state".into());
        }
    }

    if let Some(dir) = opts.export {
        let dir = Path::new(dir);
        fs::create_dir(dir).map_err(|e| format!("new output directory required ({e})"))?;
        for (name, bytes) in [
            ("pilot.jpg", &fixture.jpeg_bytes),
            ("reference.y8", reference),
        ] {
            fs::File::create_new(dir.join(name))
                .and_then(|mut f| f.write_all(bytes))
                .map_err(|e| format!("could not write {name} ({e})"))?;
        }
    }
    if let Some(path) = opts.compare {
        let bytes = read_input(path, reference.len() as u64)?;
        if bytes.len() != reference.len() {
            return Err("expected exactly 2304 tightly packed grayscale bytes".into());
        }
        let errors = bytes.iter().zip(reference).map(|(&a, &b)| a.abs_diff(b));
        let exact = errors.clone().filter(|&d| d == 0).count();
        let diff = errors.max().unwrap_or_default();
        if diff > 1 {
            return Err(format!(
                "external grayscale mismatch, max error {diff} exceeds 1"
            ));
        }
        println!("external gray8 exact={exact}/2304 max_error={diff}");
    }
    if opts.input.is_some() {
        println!(
            "PASS sim-pilot build=0x1f84 source=external jpg_bytes={} scan_off={} start_bit={} dc_syms={} ac_syms={} exact=2304/2304 scan-only guards=OK execution=simulated",
            fixture.jpeg_bytes.len(),
            fixture.parsed.scan_data_offset,
            plan.regs.strm_start_bit,
            fixture.parsed.dc_vals.len(),
            fixture.parsed.ac_vals.len(),
        );
    } else {
        println!(
            "PASS sim-pilot build=0x1f84 exact=2304/2304 scan-only guards=OK execution=simulated"
        );
    }
    Ok(())
}

fn cmd_sim_jpeg(path: Option<&str>) -> Result<(), String> {
    let jpg = match path {
        Some(p) => read_input(p, MAX_MEDIA_BYTES)?,
        None => {
            let (y, u, v) = synthetic_yuv(32, 24);
            encode_baseline_jpeg(32, 24, JpegSampling::Yuv420, 2, &y, &u, &v)
                .map_err(|e| e.to_string())?
        }
    };
    let oracle = decode_baseline_jpeg(&jpg).map_err(|e| e.to_string())?;
    if oracle.consumed_bytes != jpg.len() {
        return Err("expected exactly one baseline JPEG without trailing bytes".into());
    }
    let w = oracle.width;
    let h = oracle.height;
    let dec_fmt = if oracle.sampling == JpegSampling::Yuv400 {
        PixelFormat::Gray8
    } else if w.is_multiple_of(2) && h.is_multiple_of(2) {
        PixelFormat::Nv12
    } else {
        PixelFormat::Yuv444p
    };
    let y_stride = w + 16;
    let c_stride = if dec_fmt == PixelFormat::Gray8 {
        0
    } else {
        w + 16
    };
    let c_h = match dec_fmt {
        PixelFormat::Gray8 => 0,
        PixelFormat::Nv12 => h / 2,
        _ => h,
    };
    let p0_bytes = u64::from(y_stride) * u64::from(h);
    let p1_bytes = u64::from(c_stride) * u64::from(c_h);
    let p2_bytes = if dec_fmt == PixelFormat::Yuv444p {
        p1_bytes
    } else {
        0
    };

    let core = DecCore::new(0).unwrap();
    let cb_va = 0xFFF0_0000_0020_0000;
    let st_va = 0xFFF0_0000_0020_2000;
    let vsi_va = 0xFFF0_0000_0020_4000;
    let strm_va = 0xFFF0_0000_0020_6000;
    let qtbl_va = 0xFFF0_0000_0800_0000;
    let p0_va = 0xFFF0_0000_1000_0000;
    let p1_va = if p1_bytes > 0 {
        0xFFF0_0000_1200_0000
    } else {
        0
    };
    let p2_va = if p2_bytes > 0 {
        0xFFF0_0000_1400_0000
    } else {
        0
    };

    let surf = SurfaceDesc {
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
    let (plan, info, table) = VcmdPlan::build_vc8000d_jpeg_decode(
        core,
        0x3FF,
        &jpg,
        PinnedSpan::new(cb_va, 4096, false).map_err(|e| e.to_string())?,
        PinnedSpan::new(st_va, 4096, true).map_err(|e| e.to_string())?,
        PinnedSpan::new(vsi_va, 64, true).map_err(|e| e.to_string())?,
        PinnedSpan::new(strm_va, jpg.len() as u64, false).map_err(|e| e.to_string())?,
        PinnedSpan::new(qtbl_va, JPEG_QTABLE_ALIGNED_BYTES as u64, false)
            .map_err(|e| e.to_string())?,
        Some(surf),
        None,
        CscStandard::Bt601Full,
    )
    .map_err(|e| e.to_string())?;

    let mut sim = SimDevice::new(core);
    sim.codec_cfg = SimCodecCfg {
        dec_out_fmt: Some(dec_fmt),
        dec_out_plane2_va: p2_va,
        ..Default::default()
    };
    let mut cb_reg = GuardedRegion::new(cb_va, 4096, 64, false);
    cb_reg.payload_mut()[..plan.cb_bytes.len()].copy_from_slice(&plan.cb_bytes);
    let mut st_reg = GuardedRegion::new(st_va, 4096, 64, true);
    st_reg.poison_u32();
    let mut vsi_reg = GuardedRegion::new(vsi_va, 64, 64, true);
    vsi_reg.poison_u32();
    let mut strm_reg = GuardedRegion::new(strm_va, jpg.len(), 64, false);
    strm_reg.payload_mut().copy_from_slice(&jpg);

    sim.add_region(cb_reg).map_err(|e| e.to_string())?;
    sim.add_region(st_reg).map_err(|e| e.to_string())?;
    sim.add_region(vsi_reg).map_err(|e| e.to_string())?;
    sim.add_region(strm_reg).map_err(|e| e.to_string())?;
    let mut tables = GuardedRegion::new(qtbl_va, JPEG_QTABLE_ALIGNED_BYTES, 64, false);
    tables.payload_mut()[..table.len()].copy_from_slice(&table);
    let table_idx = sim.add_region(tables).map_err(|e| e.to_string())?;
    let i0 = sim
        .add_region(GuardedRegion::new(p0_va, p0_bytes as usize, 64, true))
        .map_err(|e| e.to_string())?;
    let i1 = if p1_bytes > 0 {
        Some(
            sim.add_region(GuardedRegion::new(p1_va, p1_bytes as usize, 64, true))
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let i2 = if p2_bytes > 0 {
        Some(
            sim.add_region(GuardedRegion::new(p2_va, p2_bytes as usize, 64, true))
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };

    let rep = sim.execute_plan(&plan).map_err(|e| e.to_string())?;
    let (e0, e1, e2) = format_planes(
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
    .map_err(|e| e.to_string())?;
    if sim.regions[i0].payload() != e0.as_slice() {
        return Err("plane0 mismatch".to_string());
    }
    if i1.is_some_and(|i| sim.regions[i].payload() != e1)
        || i2.is_some_and(|i| sim.regions[i].payload() != e2)
    {
        return Err("chroma mismatch".into());
    }
    if rep.strm_end_offset as usize != jpg.len()
        || sim.regions[table_idx].payload()[..table.len()] != table
    {
        return Err("unexpected stream receipt or changed packed table".into());
    }
    println!(
        "PASS sim-jpeg {}x{} sampling={:?} fmt={:?} jpg_bytes={} consumed={} table_bytes={} table_crc32={:#010x} p0_crc32={:#010x} guards=OK execution=simulated",
        info.width,
        info.height,
        info.sampling,
        dec_fmt,
        jpg.len(),
        rep.strm_end_offset,
        table.len(),
        ieee_crc32(&table),
        ieee_crc32(sim.regions[i0].payload())
    );
    Ok(())
}

fn cmd_sim_pp() -> Result<(), String> {
    let core = DecCore::new(8).unwrap();
    let (y, u, v) = synthetic_yuv(32, 24);
    let full = g2cf_exec::dec::jpeg::DecodedYuv444 {
        width: 32,
        height: 24,
        sampling: JpegSampling::Yuv444,
        y,
        u,
        v,
        consumed_bytes: 0,
    };
    let (in0, in1, _) = format_planes(
        &full,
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
    .map_err(|e| e.to_string())?;
    let crop = CropRect {
        start_x: 4,
        start_y: 2,
        width: 20,
        height: 14,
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
        plane0_bytes: in0.len() as u64,
        plane1_bytes: in1.len() as u64,
        plane2_bytes: 0,
    };
    let output = SurfaceDesc {
        format: PixelFormat::Rgb24Packed as u32,
        width: crop.width,
        height: crop.height,
        y_stride: crop.width * 3 + 4,
        c_stride: 0,
        reserved: 0,
        plane0_va: 0xFFF0_0000_0033_0000,
        plane1_va: 0,
        plane2_va: 0,
        plane0_bytes: u64::from(crop.width * 3 + 4) * u64::from(crop.height),
        plane1_bytes: 0,
        plane2_bytes: 0,
    };
    let cb_va = 0xFFF0_0000_0030_0000;
    let st_va = 0xFFF0_0000_0030_2000;
    let vsi_va = 0xFFF0_0000_0030_4000;
    let plan = VcmdPlan::build_raw_pp(
        core,
        0x3FF,
        PinnedSpan::new(cb_va, 4096, false).map_err(|e| e.to_string())?,
        PinnedSpan::new(st_va, 4096, true).map_err(|e| e.to_string())?,
        PinnedSpan::new(vsi_va, 64, true).map_err(|e| e.to_string())?,
        input,
        crop,
        output,
    )
    .map_err(|e| e.to_string())?;
    let mut sim = SimDevice::new(core);
    sim.codec_cfg = SimCodecCfg {
        pp0_in_fmt: Some(PixelFormat::Nv12),
        pp0_out_fmt: Some(PixelFormat::Rgb24Packed),
        ..Default::default()
    };
    let mut cb_reg = GuardedRegion::new(cb_va, 4096, 64, false);
    cb_reg.payload_mut()[..plan.cb_bytes.len()].copy_from_slice(&plan.cb_bytes);
    let mut st_reg = GuardedRegion::new(st_va, 4096, 64, true);
    st_reg.poison_u32();
    let mut vsi_reg = GuardedRegion::new(vsi_va, 64, 64, true);
    vsi_reg.poison_u32();
    let mut r0 = GuardedRegion::new(input.plane0_va, in0.len(), 64, false);
    r0.payload_mut().copy_from_slice(&in0);
    let mut r1 = GuardedRegion::new(input.plane1_va, in1.len(), 64, false);
    r1.payload_mut().copy_from_slice(&in1);
    sim.add_region(cb_reg).map_err(|e| e.to_string())?;
    sim.add_region(st_reg).map_err(|e| e.to_string())?;
    sim.add_region(vsi_reg).map_err(|e| e.to_string())?;
    sim.add_region(r0).map_err(|e| e.to_string())?;
    sim.add_region(r1).map_err(|e| e.to_string())?;
    let out_idx = sim
        .add_region(GuardedRegion::new(
            output.plane0_va,
            output.plane0_bytes as usize,
            64,
            true,
        ))
        .map_err(|e| e.to_string())?;
    sim.execute_plan(&plan).map_err(|e| e.to_string())?;
    // Independently index the source NV12 planes and compare every RGB
    // pixel, including the zero padding at the end of each output row.
    let mut expected = vec![0u8; output.plane0_bytes as usize];
    for y in 0..crop.height {
        for x in 0..crop.width {
            let sx = crop.start_x + x;
            let sy = crop.start_y + y;
            let luma = in0[(sy * input.y_stride + sx) as usize];
            let uv = (sy / 2 * input.c_stride + (sx & !1)) as usize;
            let (r, g, b) = ycbcr_to_rgb(luma, in1[uv], in1[uv + 1]);
            let at = (y * output.y_stride + x * 3) as usize;
            expected[at..at + 3].copy_from_slice(&[r, g, b]);
        }
    }
    if sim.regions[out_idx].payload() != expected {
        return Err("RGB24 crop mismatch".into());
    }
    println!(
        "PASS sim-pp core=8 crop=({},{},{}x{}) rgb24_crc32={:#010x} guards=OK",
        crop.start_x,
        crop.start_y,
        crop.width,
        crop.height,
        ieee_crc32(sim.regions[out_idx].payload())
    );
    Ok(())
}

fn cmd_inspect_cb(path: &str) -> Result<(), String> {
    let bytes = read_input(path, u64::from(u16::MAX) * 8)?;
    let sum = validate_cb(&bytes, false).map_err(|e| format!("invalid CB: {e:?}"))?;
    println!(
        "VALID CB len={} packets={} wreg={} rreg={} stall={} clrint={} jmp={} nop={} terminal_id={} rdy={} ie={}",
        bytes.len(),
        sum.packet_count,
        sum.wreg_count,
        sum.rreg_count,
        sum.stall_count,
        sum.clrint_count,
        sum.jmp_count,
        sum.nop_count,
        sum.terminal_jmp_id,
        sum.terminal_jmp_rdy,
        sum.terminal_jmp_ie
    );
    Ok(())
}

/// Emit deterministic binary wire vectors verified directly by `upstream wire.c`.
fn cmd_vectors(out_dir: &str) -> Result<(), String> {
    let dir = Path::new(out_dir);
    fs::create_dir_all(dir).map_err(|e| e.to_string())?;

    // 1. Probe CB (core 0 + SOB 4 = 0x000C0DE0)
    let core0 = DecCore::new(0).unwrap();
    let probe_cb_va = 0xFFF0_0000_0010_0000;
    let probe_st_va = 0xFFF0_0000_0010_2000;
    let probe = VcmdPlan::build_probe(
        core0,
        0x3FF,
        PinnedSpan::new(probe_cb_va, 4096, false).map_err(|e| e.to_string())?,
        PinnedSpan::new(probe_st_va, 4096, true).map_err(|e| e.to_string())?,
        Some((4, 0x000C_0DE0)),
    )
    .map_err(|e| e.to_string())?;
    fs::write(dir.join("probe_cb.bin"), &probe.cb_bytes).map_err(|e| e.to_string())?;

    // 2. Real Baseline JPEG (32x24 YUV420 + DRI=2) + VCMD CB + expected NV12 & cropped RGB24 outputs
    let (y, u, v) = synthetic_yuv(32, 24);
    let jpg = encode_baseline_jpeg(32, 24, JpegSampling::Yuv420, 2, &y, &u, &v)
        .map_err(|e| e.to_string())?;
    let oracle = decode_baseline_jpeg(&jpg).map_err(|e| e.to_string())?;

    let jpg_cb_va = 0xFFF0_0000_0020_0000;
    let jpg_st_va = 0xFFF0_0000_0020_2000;
    let jpg_vsi_va = 0xFFF0_0000_0020_4000;
    let jpg_strm_va = 0xFFF0_0000_0020_6000;
    let jpg_qtbl_va = 0xFFF0_0000_0020_A000;
    let nv12_p0_va = 0xFFF0_0000_0021_0000;
    let nv12_p1_va = 0xFFF0_0000_0022_0000;
    let rgb_p0_va = 0xFFF0_0000_0024_0000;
    let crop = CropRect {
        start_x: 4,
        start_y: 4,
        width: 20,
        height: 12,
    };
    let direct_surf = SurfaceDesc {
        format: PixelFormat::Nv12 as u32,
        width: 32,
        height: 24,
        y_stride: 48,
        c_stride: 48,
        reserved: 0,
        plane0_va: nv12_p0_va,
        plane1_va: nv12_p1_va,
        plane2_va: 0,
        plane0_bytes: 48 * 24,
        plane1_bytes: 48 * 12,
        plane2_bytes: 0,
    };
    let pp0_surf = SurfaceDesc {
        format: PixelFormat::Rgb24Packed as u32,
        width: crop.width,
        height: crop.height,
        y_stride: crop.width * 3 + 12,
        c_stride: 0,
        reserved: 0,
        plane0_va: rgb_p0_va,
        plane1_va: 0,
        plane2_va: 0,
        plane0_bytes: u64::from(crop.width * 3 + 12) * u64::from(crop.height),
        plane1_bytes: 0,
        plane2_bytes: 0,
    };
    let (jpg_plan, _, tables) = VcmdPlan::build_vc8000d_jpeg_decode(
        core0,
        0x3FF,
        &jpg,
        PinnedSpan::new(jpg_cb_va, 4096, false).map_err(|e| e.to_string())?,
        PinnedSpan::new(jpg_st_va, 4096, true).map_err(|e| e.to_string())?,
        PinnedSpan::new(jpg_vsi_va, 64, true).map_err(|e| e.to_string())?,
        PinnedSpan::new(jpg_strm_va, jpg.len() as u64, false).map_err(|e| e.to_string())?,
        PinnedSpan::new(jpg_qtbl_va, JPEG_QTABLE_ALIGNED_BYTES as u64, false)
            .map_err(|e| e.to_string())?,
        Some(direct_surf),
        Some((pp0_surf, crop)),
        CscStandard::Bt601Full,
    )
    .map_err(|e| e.to_string())?;

    let (nv12_y, nv12_uv, _) = format_planes(
        &oracle,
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
    .map_err(|e| e.to_string())?;
    let (rgb_exp, _, _) = format_planes(
        &oracle,
        crop,
        PixelFormat::Rgb24Packed,
        pp0_surf.y_stride,
        0,
    )
    .map_err(|e| e.to_string())?;

    fs::write(dir.join("jpeg_tables.bin"), &tables).map_err(|e| e.to_string())?;
    fs::write(dir.join("jpeg_stream.jpg"), &jpg).map_err(|e| e.to_string())?;
    fs::write(dir.join("jpeg_cb.bin"), &jpg_plan.cb_bytes).map_err(|e| e.to_string())?;
    fs::write(dir.join("jpeg_exp_y.bin"), &nv12_y).map_err(|e| e.to_string())?;
    fs::write(dir.join("jpeg_exp_uv.bin"), &nv12_uv).map_err(|e| e.to_string())?;
    fs::write(dir.join("jpeg_exp_rgb.bin"), &rgb_exp).map_err(|e| e.to_string())?;

    // 3. Metadata header file (little-endian u32s) for wire.c
    let mut meta = Vec::<u8>::new();
    for v in [
        probe.first_cb_bytes,
        probe.cb_bytes.len() as u32,
        jpg_plan.first_cb_bytes,
        jpg_plan.cb_bytes.len() as u32,
        jpg.len() as u32,
        nv12_y.len() as u32,
        nv12_uv.len() as u32,
        rgb_exp.len() as u32,
    ] {
        meta.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(dir.join("meta.bin"), &meta).map_err(|e| e.to_string())?;

    // 4. IRQ classification vectors (5 structs * 40 bytes = 200 bytes)
    let cls_cases = [
        IrqClassification::classify(
            vcmd::IRQ_JMP,
            WorkState::Pend.as_u32(),
            g2cf_proto::dec::vsi::IRQ_RDY_INT,
            0,
        ),
        IrqClassification::classify(vcmd::IRQ_TIMEOUT, 1, 0, 0),
        IrqClassification::classify(vcmd::IRQ_CMDERR, 1, 0, 0),
        IrqClassification::classify(vcmd::IRQ_BUSERR, 1, 0, 1 << 17),
        IrqClassification::classify(1 << 31, 0, 0, 0),
    ];
    let mut cls_bytes = Vec::with_capacity(cls_cases.len() * 40);
    for c in &cls_cases {
        // SAFETY: `IrqClassification` is `#[repr(C)]` with no padding bytes.
        cls_bytes.extend_from_slice(unsafe { g2cf_proto::struct_as_bytes(c) });
    }
    fs::write(dir.join("irq_cls.bin"), &cls_bytes).map_err(|e| e.to_string())?;
    println!("Wrote DEC cross-wire vectors to {out_dir}");
    Ok(())
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn cmd_live_probe(op: &str, args: &[String]) -> Result<(), String> {
    use g2cf_exec::dec::driver::linux::LinuxHabanalabsDriver;

    let mut device = String::new();
    let mut core_id: Option<&str> = None;
    let mut confirmed = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--device" if device.is_empty() && i + 1 < args.len() => {
                device = args[i + 1].clone();
                i += 2;
            }
            "--core" if core_id.is_none() && i + 1 < args.len() => {
                core_id = Some(&args[i + 1]);
                i += 2;
            }
            "--confirm-live" if !confirmed => {
                confirmed = true;
                i += 1;
            }
            other => return Err(format!("unknown {op} flag: {other}")),
        }
    }
    if !confirmed || device.is_empty() || core_id.is_none() {
        return Err(format!(
            "{op} requires --device <path> --core <0..9|all> --confirm-live"
        ));
    }
    let requested = match core_id.unwrap() {
        "all" => None,
        n => Some(
            DecCore::new(n.parse().map_err(|_| "invalid --core")?)
                .map_err(|e| e.to_string())?
                .bit(),
        ),
    };
    let mut drv = LinuxHabanalabsDriver::open(&device).map_err(|e| e.to_string())?;
    let enabled = drv.info().decoder_enabled_mask;
    let selected = requested.unwrap_or(enabled);
    if selected == 0 || selected & !enabled != 0 {
        return Err(format!(
            "no such enabled decoder selected={selected:#x} enabled={enabled:#x}"
        ));
    }
    println!("DEC enabled={enabled:#05x} selected={selected:#05x}");
    for i in 0..g2cf_proto::dec::DEC_COUNT {
        let core = DecCore::new(i).map_err(|e| e.to_string())?;
        if selected & core.bit() == 0 {
            continue;
        }
        let rep = if op == "live-synth" {
            let (report, synth) = drv.synthesis(core).map_err(|e| e.to_string())?;
            println!(
                "VSI core={i} registers={:08x?} caps={:?}",
                synth.raw,
                synth.caps()
            );
            report
        } else {
            drv.probe(core).map_err(|e| e.to_string())?
        };
        println!(
            "PASS {op} core={i} observed_cb_id={} dumped={} ready={} retired=2 state={} irq={:#x} guards=exact",
            rep.observed_cb_id,
            rep.exe_cmdbuf_count,
            rep.rdy_cmdbuf_count,
            rep.work_state,
            rep.vcmd_irq_status
        );
    }
    println!("PASS {op} count={}", selected.count_ones());
    Ok(())
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn cmd_live_probe(_op: &str, _args: &[String]) -> Result<(), String> {
    Err("live-probe is only supported on x86-64 Linux".to_string())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        usage();
    };
    let res = match cmd {
        "info" if args.len() == 1 => {
            cmd_info();
            Ok(())
        }
        "sim-probe" if args.len() <= 2 => {
            let core = args
                .get(1)
                .map(|s| s.parse::<u32>().unwrap_or_else(|_| usage()))
                .unwrap_or(0);
            cmd_sim_probe(core)
        }
        "sim-jpeg" if args.len() <= 2 => cmd_sim_jpeg(args.get(1).map(String::as_str)),
        "sim-pilot" => sim_pilot(&args[1..]),
        "plan-h264" | "plan-hevc" | "plan-vp9" if args.len() == 2 => cmd_video(cmd, &args[1]),
        "sim-pp" if args.len() == 1 => cmd_sim_pp(),
        "inspect-cb" if args.len() == 2 => {
            let p = args.get(1).unwrap_or_else(|| usage());
            cmd_inspect_cb(p)
        }
        "vectors" if args.len() == 2 => {
            let dir = args.get(1).unwrap_or_else(|| usage());
            cmd_vectors(dir)
        }
        op @ ("live-probe" | "live-synth") => cmd_live_probe(op, &args[1..]),
        _ => usage(),
    };
    if let Err(e) = res {
        eprintln!("g2cf-dec error: {e}");
        process::exit(1);
    }
}
