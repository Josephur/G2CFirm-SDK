// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline self-checks and live HL-225 qualification harness for V5 autonomous
//! multi-operation scheduling (`g2cf-sched-program`).
use super::*;
use crate::packets::dag::CompactTrain;
use g2cf_mme_desc::Input;
use g2cf_proto::mme_indirect::G2cfMmeCompactSlot;
use g2cf_proto::sched_loop::{
    HOST_STOP, OP_FLAG_ROUTE_FENCE, OP_FLAG_ROUTE_PUB, OP_FLAG_WAIT_MME, OP_FLAG_WAIT_TPC,
};

mod quantized;
mod sram;
pub use sram::{preflight_sram, qualify_sram_banks, qualify_sram_probe};
mod fixtures;
mod reference;
mod tables;
pub use fixtures::qualify_tpc_fixtures;
pub use reference::{qualify_dag, qualify_dag_long};

/// Selectable live qualification trials for `g2cf-sched-program`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProgramTrial {
    /// Boot, discovered capabilities, queue audit, and private SM2 config/clear.
    Audit,
    /// One direct U32 producer at all ranks and then at one active rank.
    TpcProbe,
    /// Two independent Mode 0 dispatches chained through two TPC kernels.
    StockProbe,
    /// 1-step multi-op Compact MME (`fenced`) + partial-rank TPC route publisher
    /// + full-cluster BF16 post-op TPC + gated eDMA with exact BF16 output check.
    Single,
    /// 16-step concurrent host ring streaming over the multi-op Compact + TPC + eDMA graph.
    Stream16,
    /// 64-step concurrent host ring streaming crossing MME and TPC credit boundaries.
    Stream64,
    /// 128-step concurrent streaming wrap (`NO_EDMA`, 2x 64-slot ring recycling,
    /// 2 MME + 2 TPC ops/step = 256 MME + 256 TPC Q0 pushes).
    StreamWrap,
    /// 64-step streaming program cancelled asynchronously by the host consumer at
    /// step 12 (`LOOP_HOST_STOP`), verifying exact drain and eDMA cancellation.
    AsyncStop,
    Eos,
    HbmStop,
    Quota,
    QuotaStop,
    Bench,
    BenchDirect,
    /// Serial readback control for the overlapped MME and TPC checks.
    BenchSerial,
    /// Two warm-ups and five timed replays of a 256-step epoch.
    BenchLong,
    Restage,
    MixedWrap,
    MixedStress,
    /// Alternate a stock WD, four routed slots and another stock WD.
    MixedMme,
    TokenStream,
    /// Native W4 and BF16 quantizers, FP8 product, channel scale, dot and optional H6.
    Quantized,
}

pub(in crate::runtime) const SHARED_BYTES: u64 = 16 << 20; // 16 MiB shared region-5 allocation

/// Exact host-side BF16 rounding helper for reference verification.
fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let round = 0x7fff + ((bits >> 16) & 1);
    ((bits.wrapping_add(round)) >> 16) as u16
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

fn compare(got: &[u8], expected: &[u8]) -> Result<()> {
    if got.len() != expected.len() {
        return Err("V5 readback length mismatch".into());
    }
    if let Some(i) = got.iter().zip(expected).position(|(a, b)| a != b) {
        return Err(format!(
            "V5 data or guard error at byte {i:#x}, got {:#x}, expected {:#x}",
            got[i], expected[i]
        )
        .into());
    }
    Ok(())
}

fn probe_tpc(owner: &mut ProgramOwner<'_>, ranks: u32) -> Result<()> {
    let l = owner.layout();
    let n = u64::from(ranks) * 256;
    let src = l.data().subspan(128, n)?;
    let dst = l.data().subspan(8192 + 128, n)?;
    let binding = |span| -> Result<_> {
        Ok(TypedBinding {
            tensor: Tensor::dense(span, &[64, ranks])?,
            step: 0,
        })
    };
    let p = l.compile(ProgramRequest {
        inputs: &[src],
        outputs: &[dst],
        mme_stages: &[],
        tpc_kernels: &[TpcKernelDef::Native {
            plan: native::Plan {
                kernel: native::Pointwise::U32XorAdd,
                unroll: 1,
            },
            active_ranks: ranks,
            rows_per_rank: 1,
        }],
        tpc_stages: &[TpcStage {
            kernel: 0,
            bindings: vec![binding(src)?, binding(dst)?],
            scalars: vec![0x5a5a55aa, 17],
            publishes_route: None,
        }],
        step_ops: &[StepStage::Tpc(0)],
        feedback: None,
        direct_feedback: None,
        limit: 1,
        stream: false,
        refresh: Refresh::Full,
    })?;
    let mut initial = vec![0xab; p.data().bytes() as usize];
    let mut expected = initial.clone();
    for i in (128..128 + n as usize).step_by(4) {
        let value = (i as u32).wrapping_mul(0x1234567);
        initial[i..i + 4].copy_from_slice(&value.to_le_bytes());
        expected[i..i + 4].copy_from_slice(&value.to_le_bytes());
        expected[8192 + i..8196 + i]
            .copy_from_slice(&(value ^ 0x5a5a55aa).wrapping_add(17).to_le_bytes());
    }
    owner.put_data(p.data(), &initial)?;
    let report =
        owner.run_streaming(&p, ProgramOptions::default(), |_, _| StreamAction::Continue)?;
    compare(&owner.get_data(p.data())?, &expected)?;
    println!(
        "PASS V5 TPC U32 ranks={ranks} exact, guards, {} ticks",
        report.control.span
    );
    Ok(())
}

// Four descriptors share two weight matrices. The producer writes only
// the first four route words consumed by this train into a full U32 row.
struct RoutedCase {
    prog: CompiledProgram,
    init_data: Vec<u8>,
    expected: Vec<u8>,
    expected_token: u32,
}

fn silu() -> native::bf16::Image {
    native::bf16::Image::Standard(native::bf16::Plan {
        kernel: native::bf16::Operation::Silu,
        lanes: 128,
        unroll: 4,
    })
}

/// Shared geometry for the autonomous and host-paced controls. The latter
/// keeps the published route in its own Compact HBM2 allocation.
struct RoutedSpans {
    routes_src: Span,
    routes_dst_row: Span,
    routes_dst: Span,
    a: Span,
    b: Span,
    c: Span,
    y: Span,
}

fn routed_spans(data: Span, row: Span) -> Result<RoutedSpans> {
    const BYTES: u64 = 16 * 1024 * 2;
    Ok(RoutedSpans {
        routes_src: data.subspan(0, 256)?,
        routes_dst_row: row,
        routes_dst: row.subspan(0, 16)?,
        a: data.subspan(8192, BYTES)?,
        b: data.subspan(256 * 1024, 4 << 20)?,
        c: data.subspan(8192 + BYTES, BYTES)?,
        y: data.subspan(8192 + 2 * BYTES, BYTES)?,
    })
}

fn routed_train(a: Span, b: Span, c: Span, routes: Span) -> Result<CompactTrain> {
    Ok(CompactTrain::packed(
        1024,
        1024,
        4,
        4,
        &[(4, Input::Bf16)],
        a,
        b,
        2,
        c,
        routes,
    )?)
}

fn routed_case(
    layout: ProgramLayout,
    limit: u32,
    stream: bool,
    h6: bool,
    hbm_stop: bool,
) -> Result<RoutedCase> {
    let d = layout.data();
    let RoutedSpans {
        routes_src,
        routes_dst_row,
        routes_dst,
        a,
        b,
        c,
        y,
    } = routed_spans(d, d.subspan(4096, 256)?)?;
    let train = routed_train(a, b, c, routes_dst)?;
    let (k, n, slots, rows) = (1024u32, 1024u32, 4u32, 4u32);
    let expert_bytes = u64::from(k * n * 2);

    // Kernel 0: U32XorAdd on 1 active rank (ranks 1..23 inactive -> MSG_LONG +1 only!)
    // Writes 64 u32 words (including the 4 Compact route words at bytes 0..16).
    let k_route = TpcKernelDef::Native {
        plan: native::Plan {
            kernel: native::Pointwise::U32XorAdd,
            unroll: 1,
        },
        active_ranks: 1,
        rows_per_rank: 1,
    };
    let k_post = if h6 {
        TpcKernelDef::Bf16 {
            image: silu(),
            grid: [1, 128, 1, 1, 1],
            box_size: [1, 8, 1, 1, 1],
        }
    } else {
        TpcKernelDef::Native {
            plan: native::Plan {
                kernel: native::Pointwise::Bf16AddMul,
                unroll: 8,
            },
            active_ranks: 16,
            rows_per_rank: 8,
        }
    };

    let tpc_stages = [
        TpcStage {
            kernel: 0,
            bindings: vec![
                TypedBinding {
                    tensor: Tensor::dense(routes_src, &[64, 1])?,
                    step: 0,
                },
                TypedBinding {
                    tensor: Tensor::dense(routes_dst_row, &[64, 1])?,
                    step: 0,
                },
            ],
            scalars: vec![0, 0], // identity copy of route words via U32XorAdd
            publishes_route: Some(routes_dst),
        },
        TpcStage {
            kernel: 1,
            bindings: vec![
                TypedBinding {
                    tensor: Tensor::dense(c, &[128, 128])?,
                    step: 0,
                },
                TypedBinding {
                    tensor: Tensor::dense(y, &[128, 128])?,
                    step: 0,
                },
            ],
            // (c + 1.0) * 2.0 in BF16: 1.0 = 0x3f80, 2.0 = 0x4000
            scalars: if h6 { Vec::new() } else { vec![0x3f80, 0x4000] },
            publishes_route: None,
        },
    ];

    let prog = layout.compile(ProgramRequest {
        inputs: &[routes_src, a, b],
        outputs: &[routes_dst_row, c, y],
        mme_stages: &[MmeStage::Compact {
            train,
            fenced: true,
        }],
        tpc_kernels: &[k_route, k_post],
        tpc_stages: &tpc_stages,
        step_ops: &[
            StepStage::Tpc(0),
            StepStage::Mme(0),
            StepStage::Tpc(1),
            StepStage::Edma,
        ],
        feedback: Some(Feedback {
            first: y.subspan(0, 128)?,
            advance: 0,
            payload: 0,
            stop: hbm_stop.then_some(4),
        }),
        direct_feedback: None,
        limit,
        stream,
        refresh: Refresh::Resident,
    })?;

    // Verify exact inferred dependency & route-fence flags!
    let ops = prog.ops();
    if ops.len() != 4
        || ops[0].flags != OP_FLAG_ROUTE_PUB
        || ops[1].flags != OP_FLAG_ROUTE_FENCE
        || ops[2].flags != (OP_FLAG_WAIT_TPC | OP_FLAG_WAIT_MME)
        || ops[3].flags != OP_FLAG_WAIT_TPC
    {
        return Err(format!("unexpected V5 inferred op flags: {ops:?}").into());
    }

    // Populate exact deterministic inputs & compute BF16 reference oracle!
    // Slot 0: expert 0, m_rows = 4; Slot 1: expert 1, m_rows = 2 (partial!);
    // Slot 2: expert 0, m_rows = 0 (null/skipped!); Slot 3: expert 1, m_rows = 4.
    let route_words = [
        u32::from_le_bytes(
            G2cfMmeCompactSlot {
                expert_id: 0,
                m_rows: 4,
            }
            .to_le_bytes(),
        ),
        u32::from_le_bytes(
            G2cfMmeCompactSlot {
                expert_id: 1,
                m_rows: 2,
            }
            .to_le_bytes(),
        ),
        u32::from_le_bytes(
            G2cfMmeCompactSlot {
                expert_id: 0,
                m_rows: 0,
            }
            .to_le_bytes(),
        ),
        u32::from_le_bytes(
            G2cfMmeCompactSlot {
                expert_id: 1,
                m_rows: 4,
            }
            .to_le_bytes(),
        ),
    ];
    let data_len = prog.data().bytes() as usize;
    let mut init_data = vec![0xa7u8; data_len];
    let off = |s: Span| (s.address() - d.address()) as usize;

    for span in [a, b, c] {
        init_data[off(span)..off(span) + span.bytes() as usize].fill(0);
    }
    init_data[off(routes_dst_row)..off(routes_dst_row) + 256].fill(0);
    for (i, &w) in route_words.iter().enumerate() {
        init_data[off(routes_src) + i * 4..off(routes_src) + i * 4 + 4]
            .copy_from_slice(&w.to_le_bytes());
    }
    // Fill A with 1.0 (0x3f80) in col 0 of every row, 0 elsewhere;
    // Expert 0 row 0 = 2.0 (0x4000) across all N cols -> C = 2.0;
    // Expert 1 row 0 = 3.0 (0x4040) across all N cols -> C = 3.0.
    let one = f32_to_bf16(1.0).to_le_bytes();
    let two = f32_to_bf16(2.0).to_le_bytes();
    let three = f32_to_bf16(3.0).to_le_bytes();
    for r in 0..(slots * rows) as usize {
        let row_off = off(a) + r * (k as usize * 2);
        init_data[row_off..row_off + 2].copy_from_slice(&one);
    }
    for col in 0..n as usize {
        let e0 = off(b) + col * 2;
        let e1 = off(b) + expert_bytes as usize + col * 2;
        init_data[e0..e0 + 2].copy_from_slice(&two);
        init_data[e1..e1 + 2].copy_from_slice(&three);
    }

    // Compute exact expected Y = (C + 1.0) * 2.0 for all 16 rows x 1024 cols!
    let mut expected = init_data.clone();
    expected.copy_within(off(routes_src)..off(routes_src) + 256, off(routes_dst_row));
    let active_rows = [(0u32, 4u32), (1, 2), (0, 0), (1, 4)];
    for (slot_i, &(exp, m_active)) in active_rows.iter().enumerate() {
        let c_val = if exp == 0 { 2.0f32 } else { 3.0f32 };
        for r in 0..rows as usize {
            let c_elem = if (r as u32) < m_active { c_val } else { 0.0f32 };
            let c_elem: f32 = c_elem;
            let y_elem = if h6 {
                // The native and compiler controls both round each BF16
                // intermediate. A single FP32 sigmoid differs on this fixture.
                let round = |x| bf16_to_f32(f32_to_bf16(x));
                let denominator = round(1.0 + round((-c_elem).exp()));
                f32_to_bf16(c_elem * round(1.0 / denominator))
            } else {
                f32_to_bf16(bf16_to_f32(f32_to_bf16(c_elem + 1.0)) * 2.0)
            };
            let y_bytes = y_elem.to_le_bytes();
            let row_base = (slot_i * rows as usize + r) * (n as usize * 2);
            for col in 0..n as usize {
                let at = row_base + col * 2;
                expected[off(c) + at..off(c) + at + 2]
                    .copy_from_slice(&f32_to_bf16(c_elem).to_le_bytes());
                expected[off(y) + at..off(y) + at + 2].copy_from_slice(&y_bytes);
            }
        }
    }
    let expected_token = u32::from_le_bytes(expected[off(y)..off(y) + 4].try_into()?);
    Ok(RoutedCase {
        prog,
        init_data,
        expected,
        expected_token,
    })
}

/// Build a 128-step (`NO_EDMA`, 2x 64-slot streaming ring wrap, 2 MME + 2 TPC ops/step)
/// autonomous program for stress-testing credit wraparound & ring recycling.
fn build_wrap_showcase(layout: ProgramLayout, limit: u32) -> Result<RoutedCase> {
    let d = layout.data();
    let a = d.subspan(0, 6144)?;
    let c0 = d.subspan(8192, 6144)?;
    let y0 = d.subspan(16384, 6144)?;
    let c1 = d.subspan(24576, 6144)?;
    let y1 = layout.flag().subspan(128, 256)?;
    let b = d.subspan(65536, 2 << 20)?;

    let g0 = Gemm::contiguous(
        3,
        1024,
        1024,
        Input::Bf16,
        a.address(),
        b.address(),
        c0.address(),
    )?;
    let g1 = Gemm::contiguous(
        3,
        1024,
        1024,
        Input::Bf16,
        y0.address(),
        b.address(),
        c1.address(),
    )?;

    let k0 = TpcKernelDef::Native {
        plan: native::Plan {
            kernel: native::Pointwise::Bf16Add,
            unroll: 1,
        },
        active_ranks: 24,
        rows_per_rank: 1,
    };
    let k1 = TpcKernelDef::Native {
        plan: native::Plan {
            kernel: native::Pointwise::Bf16Copy,
            unroll: 1,
        },
        active_ranks: 1,
        rows_per_rank: 1,
    };

    let tpc_stages = [
        TpcStage {
            kernel: 0,
            bindings: vec![
                TypedBinding {
                    tensor: Tensor::dense(c0, &[128, 24])?,
                    step: 0,
                },
                TypedBinding {
                    tensor: Tensor::dense(y0, &[128, 24])?,
                    step: 0,
                },
            ],
            scalars: vec![0x3f80],
            publishes_route: None,
        },
        TpcStage {
            kernel: 1,
            bindings: vec![
                TypedBinding {
                    tensor: Tensor::dense(c1.subspan(0, 256)?, &[128, 1])?,
                    step: 0,
                },
                TypedBinding {
                    tensor: Tensor::dense(y1, &[128, 1])?,
                    step: 0,
                },
            ],
            scalars: vec![],
            publishes_route: None,
        },
    ];

    let prog = layout.compile(ProgramRequest {
        inputs: &[a, b],
        outputs: &[c0, y0, c1],
        mme_stages: &[MmeStage::Stock(g0), MmeStage::Stock(g1)],
        tpc_kernels: &[k0, k1],
        tpc_stages: &tpc_stages,
        step_ops: &[
            StepStage::Mme(0),
            StepStage::Tpc(0),
            StepStage::Mme(1),
            StepStage::Tpc(1),
        ],
        feedback: None,
        direct_feedback: Some(DirectFeedback {
            payload_off: 128,
            payload_stride: 0,
            stop_off: 0,
        }),
        limit,
        stream: true,
        refresh: Refresh::Resident,
    })?;

    let ops = prog.ops();
    if ops.len() != 4
        || ops[0].flags != 0
        || ops[1].flags != OP_FLAG_WAIT_MME
        || ops[2].flags != OP_FLAG_WAIT_TPC
        || ops[3].flags != OP_FLAG_WAIT_MME
    {
        return Err(format!("unexpected 2-MME 2-TPC inferred flags: {ops:?}").into());
    }
    // Identity weights make both products exact. Distinct, nonzero
    // rows expose a missed MME, add, final copy or stale flag.
    let mut init_data = vec![0xa5u8; prog.data().bytes() as usize];
    init_data[65536..65536 + (2 << 20)].fill(0);
    for i in 0..1024 {
        let off = 65536 + i * (1024 + 1) * 2;
        init_data[off..off + 2].copy_from_slice(&0x3f80u16.to_le_bytes());
    }
    for (i, x) in init_data[..6144].chunks_exact_mut(2).enumerate() {
        x.copy_from_slice(&f32_to_bf16((1 + i % 101) as f32).to_le_bytes());
    }
    let mut expected = init_data.clone();
    expected.copy_within(0..6144, 8192);
    for (i, x) in expected[16384..16384 + 6144]
        .chunks_exact_mut(2)
        .enumerate()
    {
        x.copy_from_slice(&f32_to_bf16((2 + i % 101) as f32).to_le_bytes());
    }
    expected.copy_within(16384..16384 + 6144, 24576);
    let expected_token = u32::from_le_bytes(expected[24576..24580].try_into()?);
    Ok(RoutedCase {
        prog,
        init_data,
        expected,
        expected_token,
    })
}

/// Complete offline verification of V5 compilation, Compact route fencing,
/// multi-kernel/partial-grid Mode 5 TPC, 128-step streaming wrap, negative
/// compiler rejections, and multi-threaded concurrent streaming loopback!
pub fn preflight(check_live_env: bool) -> Result<()> {
    let shared = Arena::hbm(0x1001_6000_5000_0000, SHARED_BYTES)?.backing();
    let layout = ProgramLayout::new(shared, true)?;

    // 1. Showcase 1: Overlapped Compact Mode 3 MME + partial-rank route publisher TPC + BF16 post-op + eDMA
    let sc = routed_case(layout, 16, true, false, false)?;
    let (pw, cmds) = sc.prog.encode_commands(1, ProgramOptions::default())?;
    assert_eq!(pw[0], wire::PROG_MAGIC);
    assert_eq!(cmds.len(), 1);
    assert_eq!(sc.prog.counts().mme_per_step, 1);
    assert_eq!(sc.prog.counts().tpc_per_step, 2);
    assert_eq!(sc.prog.counts().edma_per_step, 1);
    assert_eq!(sc.prog.counts().max_wds_per_step, 4);
    assert!(sc.prog.has_compact_mme());
    assert_eq!(sc.expected_token, 0x40c0_40c0); // (2.0 + 1.0) * 2.0 = 6.0 (0x40c0) in BF16!

    if !routed_case(layout, 16, true, true, false)?.prog.needs_h6()
        || routed_case(ProgramLayout::new(shared, false)?, 16, true, true, false).is_ok()
    {
        return Err("lookup requirements were not derived from the kernel".into());
    }

    // 2. Showcase 2: 128-step streaming wrap (NO_EDMA, 2 MME + 2 TPC ops/step)
    let wrap_prog = build_wrap_showcase(layout, 128)?.prog;
    tables::offline(layout)?;
    quantized::offline(layout)?;
    sram::offline(shared)?;
    let (wpw, wcmds) = wrap_prog.encode_commands(
        1,
        ProgramOptions {
            quota: 64,
            head: 59,
            ..Default::default()
        },
    )?;
    assert_eq!(wpw[0], wire::PROG_MAGIC);
    assert_eq!(wcmds.len(), 2);
    assert_eq!(wrap_prog.counts().mme_per_step, 2);
    assert_eq!(wrap_prog.counts().tpc_per_step, 2);
    assert_eq!(wrap_prog.counts().edma_per_step, 0);

    // 3. Negative compiler checks:
    // 3a. Fenced Compact MME without route publisher must be rejected!
    let d = layout.data();
    let routes = d.subspan(4096, 16)?;
    let a = d.subspan(8192, 32768)?;
    let c = d.subspan(8192 + 32768, 32768)?;
    let b = d.subspan(256 * 1024, 4 << 20)?;
    let train = CompactTrain::packed(1024, 1024, 4, 4, &[(4, Input::Bf16)], a, b, 2, c, routes)?;
    if layout
        .compile(ProgramRequest {
            inputs: &[routes, a, b],
            outputs: &[c],
            mme_stages: &[MmeStage::Compact {
                train: train.clone(),
                fenced: true,
            }],
            tpc_kernels: &[],
            tpc_stages: &[],
            step_ops: &[StepStage::Mme(0)],
            feedback: None,
            direct_feedback: None,
            limit: 4,
            stream: false,
            refresh: Refresh::Full,
        })
        .is_ok()
    {
        return Err("fenced Compact MME without route publisher was accepted".into());
    }
    // 3b. Uninitialized read must be rejected!
    let g_bad = Gemm::contiguous(
        3,
        1024,
        1024,
        Input::Bf16,
        c.address(),
        b.address(),
        a.address(),
    )?;
    if layout
        .compile(ProgramRequest {
            inputs: &[b], // c is NOT in inputs and not written yet!
            outputs: &[a, c],
            mme_stages: &[MmeStage::Stock(g_bad)],
            tpc_kernels: &[],
            tpc_stages: &[],
            step_ops: &[StepStage::Mme(0)],
            feedback: None,
            direct_feedback: None,
            limit: 1,
            stream: false,
            refresh: Refresh::Full,
        })
        .is_ok()
    {
        return Err("uninitialized MME read was accepted".into());
    }

    // 4. Multi-threaded concurrent host ring streaming loopback (192-step wrap, BP, async stop, corrupt rejection)
    verify_streaming_loopback()?;

    if check_live_env {
        validate_environment(Images::SchedulerProgram)?;
        drop(libraries()?);
    }
    println!(
        "PASS V5 offline preflight: routed Compact, SRAM banks, W4/FP8, partial-grid Mode 5, 128-step wrap and concurrent streaming loopback"
    );
    Ok(())
}

fn checked_wrap(owner: &mut ProgramOwner<'_>, limit: u32) -> Result<()> {
    let sc = build_wrap_showcase(owner.layout(), limit)?;
    owner.put_data(sc.prog.data(), &sc.init_data)?;
    let mut seen = 0;
    let r = owner.run_streaming(
        &sc.prog,
        ProgramOptions {
            head: 59,
            ..Default::default()
        },
        |_, _| {
            seen += 1;
            StreamAction::Continue
        },
    )?;
    if seen != limit
        || r.control.count != limit
        || r.trace.mme_ops != 2 * limit
        || r.trace.tpc_ops != 2 * limit
        || r.tokens.iter().any(|&v| v != sc.expected_token)
    {
        return Err("stock two-stage launch or direct feedback mismatch".into());
    }
    compare(&owner.get_data(sc.prog.data())?, &sc.expected)?;
    let mut flag = vec![0; PAGE as usize];
    flag[128..384].copy_from_slice(&sc.expected[24576..24576 + 256]);
    compare(&owner.read_feedback()?, &flag)?;
    println!(
        "PASS V5 stock two products and two TPC launches per step. steps={limit} exact, guards, live={} mme_credits={} tpc_credits={}",
        r.live_tokens, r.trace.mme_credits, r.trace.tpc_credits
    );
    Ok(())
}

/// Reuse a single compute owner for a combined local firmware run. The
/// caller keeps its separate global HBM and all non-compute workers idle.
pub(in crate::runtime) fn combined(session: &Session, steps: u32) -> Result<()> {
    owner::in_session(session, false, false, |owner| {
        if owner.scheduler_caps() != wire::PREFIX_CAPS {
            return Err("unexpected combined scheduler".into());
        }
        owner.configure_sync()?;
        owner.clear_sync([0; 7])?;
        if steps != 0 {
            checked_wrap(owner, steps)?;
            if steps > 1 {
                tables::exercise(owner)?;
            }
            probe_tokens(owner)?;
        }
        Ok(())
    })
}

/// Live HL-225 qualification entrypoint for `g2cf-sched-program`.
pub fn qualify(trial: ProgramTrial) -> Result<()> {
    match trial {
        ProgramTrial::Audit => with_program_owner(SHARED_BYTES, false, |owner| {
            owner.configure_sync()?;
            owner.clear_sync([0; 7])?;
            println!(
                "PASS V5 audit: caps={:#x}/{:#x}, 26 idle Q0s, SM2 sync config/clear",
                owner.scheduler_caps(),
                tpc_indirect::PROGRAM_CAPS
            );
            Ok(())
        }),
        ProgramTrial::TpcProbe => with_program_owner(SHARED_BYTES, false, |owner| {
            for ranks in [24, 1, 17] {
                probe_tpc(owner, ranks)?;
            }
            Ok(())
        }),
        ProgramTrial::StockProbe | ProgramTrial::StreamWrap => {
            with_program_owner(SHARED_BYTES, false, |owner| {
                let limit = if trial == ProgramTrial::StockProbe {
                    1
                } else {
                    128
                };
                checked_wrap(owner, limit)
            })
        }
        ProgramTrial::MixedMme => with_program_owner(SHARED_BYTES, false, tables::exercise),
        ProgramTrial::Quantized => quantized::exercise(None),
        ProgramTrial::TokenStream => with_program_owner(SHARED_BYTES, false, probe_tokens),
        _ => qualify_routed(trial, None),
    }
}

// Distinct words at every ordinal make a stale publication, reversed
// advance or repeated eDMA transfer visible even when a tag is valid.
fn probe_tokens(owner: &mut ProgramOwner<'_>) -> Result<()> {
    let layout = owner.layout();
    let limit = g2cf_proto::edma::STREAM_MAX_REPEAT;
    let src = layout.data().subspan(0, 128 * u64::from(limit))?;
    let p = layout.compile(ProgramRequest {
        inputs: &[src],
        outputs: &[],
        mme_stages: &[],
        tpc_kernels: &[],
        tpc_stages: &[],
        step_ops: &[StepStage::Edma],
        feedback: Some(Feedback {
            first: src.subspan(0, 128)?,
            advance: 128,
            payload: 16,
            stop: None,
        }),
        direct_feedback: None,
        limit,
        stream: true,
        refresh: Refresh::Full,
    })?;
    let mut data = vec![0xb5; src.bytes() as usize];
    let token = |i: u32| 0x5200_0000 ^ i.wrapping_mul(65537);
    for (i, block) in data.chunks_exact_mut(128).enumerate() {
        block[16..20].copy_from_slice(&token(i as u32).to_le_bytes());
    }
    owner.put_data(src, &data)?;
    for cancel in [false, true] {
        let r = owner.run_streaming(
            &p,
            ProgramOptions {
                head: 61,
                ..Default::default()
            },
            |i, _| {
                if cancel && i >= 69 {
                    StreamAction::Stop
                } else {
                    StreamAction::Continue
                }
            },
        )?;
        let n = r.control.count;
        if r.live_tokens == 0
            || r.tokens
                .iter()
                .enumerate()
                .any(|(i, &w)| w != token(i as u32))
            || (!cancel && (n != limit || r.control.reason != abi::LIMIT))
            || (cancel && (r.control.reason != HOST_STOP || !(70..limit).contains(&n)))
        {
            return Err(format!("incorrect strided feedback at step {n}").into());
        }
        compare(&owner.get_data(src)?, &data)?;
        println!(
            "PASS strided HBM eDMA tokens={n} live={} cancel={cancel} exact guards",
            r.live_tokens
        );
    }
    Ok(())
}

/// Run the routed program with the supplied H6 coefficients and a native
/// SiLU epilogue. Lookup admission is checked before acquiring the device.
pub fn qualify_h6(trial: ProgramTrial, data: &[u8]) -> Result<()> {
    tpc::Coefficients::verify(tpc::H6_VERSION, data)?;
    if trial == ProgramTrial::Quantized {
        return quantized::exercise(Some(data));
    }
    qualify_routed(trial, Some(data))
}

fn qualify_routed(trial: ProgramTrial, table: Option<&[u8]>) -> Result<()> {
    use ProgramTrial::*;
    let limit = match trial {
        Single => 1,
        Stream16 | Quota | QuotaStop | HbmStop | Eos => 16,
        Stream64 | AsyncStop | Bench | BenchDirect | BenchSerial | Restage => 64,
        MixedWrap => 128,
        BenchLong => 256,
        MixedStress => 512,
        _ => return Err("expected a routed trial".into()),
    };
    let h6 = table.is_some();
    with_program_owner(SHARED_BYTES, h6, |owner| {
        let sc = routed_case(owner.layout(), limit, limit > 1, h6, trial == HbmStop)?;
        if let Some(data) = table {
            owner.install_h6(data)?;
        }
        owner.put_data(sc.prog.data(), &sc.init_data)?;
        let options = ProgramOptions {
            restage: trial == Restage,
            direct_checks: trial == BenchDirect,
            serial_checks: trial == BenchSerial,
            head: 59,
            quota: if matches!(trial, Quota | QuotaStop) {
                4
            } else {
                0
            },
            eos: if trial == Eos {
                sc.expected_token
            } else {
                u32::MAX
            },
            ..Default::default()
        };
        let repetitions = if trial == BenchLong {
            7
        } else if matches!(trial, Bench | BenchDirect | BenchSerial | Restage) {
            19
        } else {
            1
        };
        for sample in 0..repetitions {
            if sample != 0 {
                // Poison every destination and reset the entire route row.
                let dirty = sc.prog.data().subspan(4096, 128 * 1024 - 4096)?;
                owner.put_data(dirty, &sc.init_data[4096..128 * 1024])?;
            }
            let start = std::time::Instant::now();
            let r = owner.run_streaming(&sc.prog, options, |step, _| {
                if (trial == AsyncStop && step >= 11) || (trial == QuotaStop && step >= 3) {
                    StreamAction::Stop
                } else {
                    StreamAction::Continue
                }
            })?;
            let wall = start.elapsed();
            if r.reused_images != (sample > 0 && !options.restage) {
                return Err("unexpected V5 page reuse state".into());
            }
            let n = r.control.count;
            let exit_ok = match trial {
                AsyncStop => r.control.reason == HOST_STOP && (12..limit).contains(&n),
                QuotaStop => r.control.reason == HOST_STOP && (4..limit).contains(&n),
                Eos => r.control.reason == abi::EOS && n == 1,
                HbmStop => {
                    r.control.reason == abi::STOP && n == 1 && r.control.flag == sc.expected_token
                }
                _ => r.control.reason == abi::LIMIT && n == limit,
            };
            if !exit_ok
                || (r.mme_patched, r.mme_skipped, r.mme_passthrough) != (3 * n, n, 0)
                || r.tokens.iter().any(|&t| t != sc.expected_token)
            {
                return Err(format!("wrong V5 result {trial:?} {:?}", r.control).into());
            }
            compare(&owner.get_data(sc.prog.data())?, &sc.expected)?;
            let t = &r.timing;
            println!(
                "PASS V5 {trial:?} h6={h6} sample={sample} steps={n} exit={} live={} pubs={} patched={} skipped={} span_ticks={} mhz={:.3} gap_mean_us={:.3} gap_p95_us={:.3} dispatch_ns={} wall_ns={} preflight_ns={} staging_ns={} worker_setup_ns={} mailbox_ns={} scheduler_check_ns={} mme_check_ns={} tpc_check_ns={} sync_clear_ns={} readback_ns={} exact guards",
                r.control.reason,
                r.live_tokens,
                r.publications,
                r.mme_patched,
                r.mme_skipped,
                r.control.span,
                r.mhz,
                r.gap_mean_us,
                r.gap_p95_us,
                r.dispatch.as_nanos(),
                wall.as_nanos(),
                t.preflight.as_nanos(),
                t.staging.as_nanos(),
                t.worker_setup.as_nanos(),
                r.mailbox.as_nanos(),
                t.scheduler_check.as_nanos(),
                t.mme_check.as_nanos(),
                t.tpc_check.as_nanos(),
                t.sync_clear.as_nanos(),
                t.readback.as_nanos(),
            );
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_preflight_passes_all_v5_showcases_and_rejections() {
        preflight(false).unwrap();
    }
}
