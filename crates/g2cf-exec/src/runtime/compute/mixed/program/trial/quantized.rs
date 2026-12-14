// SPDX-License-Identifier: MIT OR Apache-2.0
//! Cross-engine qualification of the native row templates on a cyclic program.
//! A single nonzero weight per column gives a closed-form independent oracle
//! for both widths of MME output, with no reduction-order ambiguity.
use super::*;
use crate::tpc::native::quant::{Operation, Plan, activation, reference::fp8_143};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp8Matrix, Fp32Gemm, Fp32Matrix};

const M: u32 = 24;
const K: u32 = 256;
const N: u32 = 512;
const STEPS: u32 = 16;

struct Case {
    program: CompiledProgram,
    initial: Vec<u8>,
    expected: Vec<u8>,
    tokens: Vec<u32>,
}

// The pinned bf16-silu.c reference rounds intermediate BF16 operations.
// Its exhaustive SHA-256 is bf16_silu::REFERENCE. Use only the 23 positive
// magnitudes and their negatives in this dyadic qualification fixture.
// A single final rounding of the host sigmoid differs by up to two ULPs.
fn silu(x: f32) -> Result<u16> {
    let units = x.abs() * 16.0;
    if units.fract() != 0.0 {
        return Err("unexpected V5 activation input".into());
    }
    let (pos, neg) = match units as u32 {
        1 => (0x3d04, 0xbcf8),
        2 => (0x3d88, 0xbd71),
        3 => (0x3dd2, 0xbdae),
        4 => (0x3e10, 0xbde0),
        5 => (0x3e39, 0xbe07),
        6 => (0x3e64, 0xbe1d),
        7 => (0x3e88, 0xbe30),
        8 => (0x3e9f, 0xbe41),
        10 => (0x3ed1, 0xbe5e),
        12 => (0x3f02, 0xbe78),
        14 => (0x3f1e, 0xbe84),
        16 => (0x3f3b, 0xbe8a),
        20 => (0x3f79, 0xbe8f),
        24 => (0x3f9e, 0xbe8c),
        28 => (0x3fbf, 0xbe85),
        32 => (0x3fe2, 0xbe75),
        40 => (0x4014, 0xbe42),
        48 => (0x4038, 0xbe12),
        56 => (0x4059, 0xbdd3),
        64 => (0x407c, 0xbd93),
        80 => (0x409f, 0xbd0a),
        96 => (0x40c0, 0xbc72),
        112 => (0x40e0, 0xbbd1),
        _ => return Err("unknown V5 activation input".into()),
    };
    Ok(if x.is_sign_negative() { neg } else { pos })
}

pub(super) fn row_stage(kernel: usize, tensors: &[(Span, u32, u32)]) -> Result<TpcStage> {
    let bindings = tensors
        .iter()
        .map(|&(buffer, width, rows)| {
            Ok(TypedBinding {
                tensor: Tensor::dense(buffer, &[width, rows])?,
                step: 0,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(TpcStage {
        kernel,
        bindings,
        scalars: vec![],
        publishes_route: None,
    })
}

fn build(layout: ProgramLayout, fp32: bool, words: bool, h6: bool) -> Result<Case> {
    let data = layout.data();
    let mut cursor = 0u64;
    let mut alloc = |bytes: u32| -> Result<Span> {
        cursor = cursor.next_multiple_of(128) + 128;
        let span = data.subspan(cursor, bytes.into())?;
        cursor += u64::from(bytes);
        Ok(span)
    };
    let x = alloc(M * K * 2)?;
    let sx = alloc(K * 2)?;
    let packed = alloc(K * N / 2)?;
    let groups = alloc(K * 4 * 2)?;
    let scale = alloc(N * 2)?;
    let vector = alloc(N * 2)?;
    let a = alloc(M * K)?;
    let b = alloc(K * N)?;
    let c = alloc(M * N * if fp32 { 4 } else { 2 })?;
    let y = alloc(M * N * 2)?;
    let dot = alloc(M * 4)?;
    let out = if h6 { Some(alloc(M * N * 2)?) } else { None };
    let mut outputs = vec![a, b, c, y, dot];
    outputs.extend(out);
    let a8 = Fp8Matrix::new(a.address(), a.bytes(), K, 7);
    let b8 = Fp8Matrix::new(b.address(), b.bytes(), N, 7);
    let product = if fp32 {
        MmeStage::Fp32(Fp32Gemm::fp8_143(
            M,
            K,
            N,
            BLayout::Kn,
            a8,
            b8,
            Fp32Matrix::new(c.address(), c.bytes(), N),
        )?)
    } else {
        MmeStage::Stock(Gemm::fp8_143(
            M,
            K,
            N,
            BLayout::Kn,
            a8,
            b8,
            Bf16Matrix::new(c.address(), c.bytes(), N),
        )?)
    };
    let weights = Plan::packed_weights(Operation::I4Fp8, K, 12)?;
    let post = if fp32 {
        Operation::F32CastScale
    } else {
        Operation::Bf16Scale
    };
    let rows = |image, rows, box_rows| TpcKernelDef::Rows {
        image,
        rows,
        box_rows,
    };
    let mut kernels = vec![
        rows(
            NativeRows::Quant(Plan {
                kernel: Operation::Bf16Quant,
                lanes: K,
                unroll: 1,
            }),
            M,
            1,
        ),
        rows(
            if words {
                NativeRows::PackedWords(weights)
            } else {
                NativeRows::Quant(weights)
            },
            K,
            12,
        ),
        rows(
            NativeRows::Quant(Plan {
                kernel: post,
                lanes: N,
                unroll: 1,
            }),
            M,
            1,
        ),
        rows(
            NativeRows::ScalarDot(Plan {
                kernel: Operation::Dot,
                lanes: N,
                unroll: 8,
            }),
            M,
            M,
        ),
    ];
    let mut stages = vec![
        row_stage(0, &[(x, K, M), (sx, K, 1), (a, K, M)])?,
        row_stage(
            1,
            &[
                (packed, if words { 64 } else { 256 }, K),
                (groups, 4, K),
                (b, N, K),
            ],
        )?,
        row_stage(2, &[(c, N, M), (scale, N, 1), (y, N, M)])?,
        row_stage(3, &[(y, N, M), (vector, N, 1), (dot, 1, M)])?,
    ];
    let mut ops = vec![
        StepStage::Tpc(0),
        StepStage::Tpc(1),
        StepStage::Mme(0),
        StepStage::Tpc(2),
        StepStage::Edma,
        StepStage::Tpc(3),
    ];
    if let Some(z) = out {
        kernels.push(rows(
            NativeRows::ScaledSilu(activation::Plan {
                gated: false,
                lanes: 256,
                unroll: 2,
            }),
            M * 2,
            2,
        ));
        stages.push(row_stage(
            4,
            &[
                (y, 256, M * 2),
                (scale.subspan(0, 512)?, 256, 1),
                (z, 256, M * 2),
            ],
        )?);
        ops.push(StepStage::Tpc(4));
    }
    let program = layout.compile(ProgramRequest {
        inputs: &[x, sx, packed, groups, scale, vector],
        outputs: &outputs,
        mme_stages: &[product],
        tpc_kernels: &kernels,
        tpc_stages: &stages,
        step_ops: &ops,
        feedback: Some(Feedback {
            first: y.subspan(0, 128)?,
            advance: N * 2,
            payload: 0,
            stop: None,
        }),
        direct_feedback: None,
        limit: STEPS,
        stream: true,
        refresh: if words {
            Refresh::Resident
        } else {
            Refresh::Full
        },
    })?;
    if program.needs_h6() != h6
        || program.ops()[2].flags & OP_FLAG_WAIT_TPC == 0
        || program.ops()[3].flags & OP_FLAG_WAIT_MME == 0
        || program.ops()[4].flags & OP_FLAG_WAIT_TPC == 0
    {
        return Err("missing V5 mixed-precision requirements".into());
    }

    let at = |s: Span| (s.address() - data.address()) as usize;
    let range = |s: Span| at(s)..at(s) + s.bytes() as usize;
    let mut initial = vec![0xa5; program.data().bytes() as usize];
    let mut half = |span: Span, i: u32, value: f32| {
        let off = at(span) + 2 * i as usize;
        initial[off..off + 2].copy_from_slice(&f32_to_bf16(value).to_le_bytes());
    };
    let input = |i: u32, k: u32| (1 + (17 * i + 13 * k + k / 7) % 7) as f32;
    let xs = |k: u32| if k.is_multiple_of(2) { 0.5 } else { 1.0 };
    let gs = |k: u32, g: u32| if (k + g).is_multiple_of(2) { 1.0 } else { 0.5 };
    let ys = |j: u32| if j.is_multiple_of(3) { 0.5 } else { 1.0 };
    for i in 0..M {
        for k in 0..K {
            half(x, i * K + k, input(i, k));
        }
    }
    for k in 0..K {
        half(sx, k, xs(k));
        for g in 0..4 {
            half(groups, k * 4 + g, gs(k, g));
        }
    }
    for j in 0..N {
        half(scale, j, ys(j));
        half(vector, j, if j == 179 { 1.0 } else { 0.0 });
    }
    initial[range(packed)].fill(0);
    let weight = |j: u32| {
        let k = (j * 13 + 3) % K;
        let q = if (j / 5).is_multiple_of(2) { 1i8 } else { -1 };
        (k, q)
    };
    for j in 0..N {
        let (k, q) = weight(j);
        initial[at(packed) + ((k * N + j) / 2) as usize] |= ((q as u8) & 15) << (4 * (j % 2));
    }
    let mut expected = initial.clone();
    expected[range(b)].fill(0);
    let mut tokens = Vec::new();
    for i in 0..M {
        for k in 0..K {
            expected[at(a) + (i * K + k) as usize] = fp8_143(input(i, k) * xs(k));
        }
        for j in 0..N {
            let (k, q) = weight(j);
            let w = f32::from(q) * gs(k, j / 128);
            expected[at(b) + (k * N + j) as usize] = fp8_143(w);
            let v = input(i, k) * xs(k) * w;
            let offset = (i * N + j) as usize;
            if fp32 {
                let p = at(c) + 4 * offset;
                expected[p..p + 4].copy_from_slice(&v.to_le_bytes());
            } else {
                let p = at(c) + 2 * offset;
                expected[p..p + 2].copy_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            let v = v * ys(j);
            let p = at(y) + 2 * offset;
            expected[p..p + 2].copy_from_slice(&f32_to_bf16(v).to_le_bytes());
            if j == 179 {
                let p = at(dot) + 4 * i as usize;
                expected[p..p + 4].copy_from_slice(&v.to_le_bytes());
            }
            if let Some(z) = out {
                let scaled = v * ys(j % 256);
                let p = at(z) + 2 * offset;
                expected[p..p + 2].copy_from_slice(&silu(scaled)?.to_le_bytes());
            }
        }
        if i < STEPS {
            let p = at(y) + (i * N * 2) as usize;
            tokens.push(u32::from_le_bytes(expected[p..p + 4].try_into()?));
        }
    }
    // Cross-check the scalar oracle independently against the dense
    // [256, 48] scaled-silu-control.c simulator output (LANES=256).
    if let Some(z) = out {
        const DIGEST: [u8; 32] = [
            0xb1, 0x4d, 0x54, 0x7e, 0xfe, 0xeb, 0xc8, 0xc3, 0xa4, 0x72, 0x5d, 0xd6, 0x8e, 0x04,
            0xb4, 0xdf, 0x82, 0x72, 0x3b, 0x5f, 0x7f, 0xf9, 0x4a, 0x71, 0xd3, 0x4f, 0xa6, 0xdd,
            0xcb, 0xa9, 0x2b, 0xc2,
        ];
        if g2cf_proto::crypto::sha256(&expected[range(z)]) != DIGEST {
            return Err("V5 scaled SiLU fixture digest mismatch".into());
        }
    }
    Ok(Case {
        program,
        initial,
        expected,
        tokens,
    })
}

pub(super) fn offline(layout: ProgramLayout) -> Result<()> {
    for fp32 in [false, true] {
        for words in [false, true] {
            for h6 in [false, true] {
                let case = build(layout, fp32, words, h6)?;
                case.program
                    .encode_commands(27, ProgramOptions::default())?;
                if compare(&case.initial, &case.expected).is_ok()
                    || case.tokens.windows(2).any(|w| w[0] == w[1])
                {
                    return Err("insensitive quantized V5 control".into());
                }
            }
        }
    }
    Ok(())
}

pub(super) fn exercise(table: Option<&[u8]>) -> Result<()> {
    with_program_owner(SHARED_BYTES, table.is_some(), |owner| {
        if let Some(data) = table {
            owner.install_h6(data)?;
        }
        for fp32 in [false, true] {
            for words in [false, true] {
                let case = build(owner.layout(), fp32, words, table.is_some())?;
                let span = case.program.data();
                owner.put_data(span, &case.initial)?;
                let report = owner.run_streaming(
                    &case.program,
                    ProgramOptions {
                        head: 61,
                        ..Default::default()
                    },
                    |_, _| StreamAction::Continue,
                )?;
                if report.tokens != case.tokens
                    || report.control.reason != abi::LIMIT
                    || report.mme_passthrough != STEPS
                    || report.mme_patched | report.mme_skipped != 0
                {
                    return Err("incorrect mixed-precision tokens or MME accounting".into());
                }
                compare(&owner.get_data(span)?, &case.expected)?;
                println!(
                    "PASS V5 W4 to FP8 steps={STEPS} fp32={fp32} words={words} h6={} live={} exact quantization, product, scale, scalar dot, optional SiLU and guards",
                    table.is_some(),
                    report.live_tokens
                );
            }
        }
        Ok(())
    })
}
