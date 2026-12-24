// SPDX-License-Identifier: MIT OR Apache-2.0
//! V5 single-WD FP32 lowering and dependency checks. No device access.
use super::*;
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp8Matrix, Fp32Matrix};

fn layout() -> Result<ProgramLayout> {
    ProgramLayout::new(
        Arena::hbm(0x1001_6000_5000_0000, 16 << 20)?.backing(),
        false,
    )
}

fn product(
    data: Span,
    [m, n]: [u32; 2],
    order: BLayout,
    fp8: bool,
    pad: u32,
) -> Result<(Fp32Gemm, [Span; 3])> {
    let k = 128;
    let (h, w) = if order == BLayout::Nk { (n, k) } else { (k, n) };
    let elements = |r: u32, c: u32| u64::from((r - 1) * (c + pad) + c);
    let width = if fp8 { 1 } else { 2 };
    let a = data.subspan(0, width * elements(m, k))?;
    let b = data.subspan(65536, width * elements(h, w))?;
    let c = data.subspan(2 << 20, 4 * elements(m, n))?;
    let out = Fp32Matrix::new(c.address(), c.bytes(), n + pad);
    let plan = if fp8 {
        Fp32Gemm::fp8_143(
            m,
            k,
            n,
            order,
            Fp8Matrix::new(a.address(), a.bytes(), k + pad, 3),
            Fp8Matrix::new(b.address(), b.bytes(), w + pad, 15),
            out,
        )?
    } else {
        Fp32Gemm::new(
            m,
            k,
            n,
            order,
            Bf16Matrix::new(a.address(), a.bytes(), k + pad),
            Bf16Matrix::new(b.address(), b.bytes(), w + pad),
            out,
        )?
    };
    Ok((plan, [a, b, c]))
}

fn request<'a>(
    inputs: &'a [Span],
    outputs: &'a [Span],
    stages: &'a [MmeStage],
    ops: &'a [StepStage],
) -> ProgramRequest<'a> {
    ProgramRequest {
        inputs,
        outputs,
        mme_stages: stages,
        step_ops: ops,
        tpc_kernels: &[],
        tpc_stages: &[],
        feedback: None,
        direct_feedback: None,
        limit: 64,
        stream: true,
        refresh: Refresh::Resident,
    }
}

#[test]
fn stock_fp32_has_exact_paired_program_and_context() -> Result<()> {
    let l = layout()?;
    for order in [BLayout::Kn, BLayout::Nk] {
        for fp8 in [false, true] {
            // Pitched, clipped tail and an engine with no active output columns.
            let (g, [a, b, c]) = product(l.data(), [5, 37], order, fp8, 3)?;
            let p = l.compile(request(
                &[a, b],
                &[c],
                &[MmeStage::Fp32(g)],
                &[StepStage::Mme(0)],
            ))?;
            assert_eq!(p.counts().max_wds_per_step, 1);
            assert_eq!(p.passthrough_wds_per_step, 1);
            assert!(!p.has_compact_mme());
            assert_eq!(p.encode_commands(7, ProgramOptions::default())?.1.len(), 1);
            let (span, image) = &p.resident.mme_images[0];
            assert_eq!(*span, l.mme_pages.subspan(0, PAGE)?);
            assert_eq!(
                p.mme_descs(),
                &[wire::MmeDesc::single_page(span.address() as u32)]
            );
            let mut expected = vec![0u8; PAGE as usize];
            for engine in 0..2 {
                let d = g.descriptor(0, engine, 0)?;
                assert_eq!(d.words()[10] >> 24, if fp8 { 0xac } else { 0xa9 });
                assert_eq!(d.words()[10] & 2, u32::from(order == BLayout::Nk) << 1);
                assert_eq!(d.words()[164], if fp8 { 0xf3 } else { 0 });
                let start = engine as usize * 736;
                expected[start..start + 736]
                    .copy_from_slice(&bytes(&packets::mme_program(d.words())?));
            }
            expected[2048..2084].copy_from_slice(&bytes(&packets::mme_context(CMD_COMMIT)));
            expected[2304..3072].copy_from_slice(&bytes(&packets::mme_ecb(736, true)?));
            assert_eq!(*image, expected);
            let short_c = c.subspan(0, c.bytes() - 1)?;
            assert!(
                l.compile(request(
                    &[a, b],
                    &[short_c],
                    &[MmeStage::Fp32(g)],
                    &[StepStage::Mme(0)]
                ))
                .is_err()
            );
            let short_b = b.subspan(0, b.bytes() - 1)?;
            assert!(
                l.compile(request(
                    &[a, short_b],
                    &[c],
                    &[MmeStage::Fp32(g)],
                    &[StepStage::Mme(0)]
                ))
                .is_err()
            );
        }
    }
    Ok(())
}

#[test]
fn additional_row_or_column_tile_fails_before_encoding() -> Result<()> {
    let l = layout()?;
    for shape in [[65, 32], [1, 4097]] {
        let (g, [a, b, c]) = product(l.data(), shape, BLayout::Kn, true, 0)?;
        assert!(g.tile_count() > 1);
        let err = l
            .compile(request(
                &[a, b],
                &[c],
                &[MmeStage::Fp32(g)],
                &[StepStage::Mme(0)],
            ))
            .err()
            .unwrap();
        assert!(err.to_string().contains("one tile"));
    }
    Ok(())
}

#[test]
fn output_width_controls_feedback_and_consumer_hazards() -> Result<()> {
    let l = layout()?;
    let d = l.data();
    let (g, [a, b, c]) = product(d, [1, 64], BLayout::Kn, false, 0)?;
    // Read the upper 128 bytes of a 256-byte FP32 row and then overwrite it.
    let p = l.compile(ProgramRequest {
        feedback: Some(Feedback {
            first: c.subspan(128, 128)?,
            advance: 0,
            payload: 0,
            stop: None,
        }),
        ..request(
            &[a, b],
            &[c],
            &[MmeStage::Fp32(g)],
            &[StepStage::Mme(0), StepStage::Edma, StepStage::Mme(0)],
        )
    })?;
    assert_eq!(p.ops()[1].flags, wire::OP_FLAG_WAIT_MME);
    assert_ne!(p.ops()[2].flags & wire::OP_FLAG_WAIT_EDMA, 0);
    // A BF16 reader could fit exactly in C by bytes, but has the wrong type.
    let y = d.subspan(3 << 20, 128)?;
    let bad = Gemm::contiguous(
        1,
        128,
        64,
        Input::Bf16,
        c.address(),
        b.address(),
        y.address(),
    )?;
    assert!(
        l.compile(request(
            &[a, b],
            &[c, y],
            &[MmeStage::Fp32(g), MmeStage::Stock(bad)],
            &[StepStage::Mme(0), StepStage::Mme(1)]
        ))
        .is_err()
    );
    Ok(())
}

#[test]
fn mixed_table_requires_zero_word_for_fp32_passthrough() -> Result<()> {
    let l = layout()?;
    let d = l.data();
    let (g, [a, b, c]) = product(d, [1, 64], BLayout::Kn, false, 0)?;
    let y = d.subspan(3 << 20, 128)?;
    let words = d.subspan(4 << 20, 8)?;
    let routes = words.subspan(4, 4)?;
    let train = CompactTrain::packed(128, 64, 1, 1, &[(1, Input::Bf16)], a, b, 1, y, routes)?;
    let stages = [
        MmeStage::Fp32(g),
        MmeStage::Compact {
            train,
            fenced: false,
        },
    ];
    let ops = [StepStage::Mme(0), StepStage::Mme(1)];
    let p = l.compile(request(&[a, b, words], &[c, y], &stages, &ops))?;
    assert_eq!(p.passthrough_slots, [words.subspan(0, 4)?]);
    assert_eq!((p.passthrough_wds_per_step, p.compact_wds_per_step), (1, 1));
    assert_eq!(p.ops()[1].flags, wire::OP_FLAG_WAIT_MME);
    assert!(
        l.compile(request(&[a, b, routes], &[c, y], &stages, &ops))
            .is_err()
    );
    Ok(())
}

#[test]
fn packed_weight_producer_and_feedback_use_typed_dependencies() -> Result<()> {
    use native::quant::{Operation, Plan};

    let l = layout()?;
    let d = l.data();
    let (g, [a, b, c]) = product(d, [1, 512], BLayout::Kn, true, 0)?;
    let compile = |kernel, rows| -> Result<_> {
        let packed = d.subspan(3 << 20, u64::from(rows) * 256)?;
        let scales = d.subspan(4 << 20, u64::from(rows) * 8)?;
        let weights = Plan::packed_weights(kernel, rows, 8)?;
        let bind = |span, width| -> Result<_> {
            Ok(TypedBinding {
                tensor: Tensor::dense(span, &[width, rows])?,
                step: 0,
            })
        };
        l.compile(ProgramRequest {
            tpc_kernels: &[TpcKernelDef::Rows {
                image: NativeRows::Quant(weights),
                rows,
                box_rows: 8,
            }],
            tpc_stages: &[TpcStage {
                kernel: 0,
                bindings: vec![bind(packed, 256)?, bind(scales, 4)?, bind(b, 512)?],
                scalars: vec![],
                publishes_route: None,
            }],
            feedback: Some(Feedback {
                first: c.subspan(0, 128)?,
                advance: 0,
                payload: 0,
                stop: None,
            }),
            ..request(
                &[a, packed, scales],
                &[b, c],
                &[MmeStage::Fp32(g)],
                &[StepStage::Tpc(0), StepStage::Mme(0), StepStage::Edma],
            )
        })
    };
    let p = compile(Operation::U4Fp8, 128)?;
    assert_eq!(p.ops()[1].flags, wire::OP_FLAG_WAIT_TPC);
    assert_eq!(p.ops()[2].flags, wire::OP_FLAG_WAIT_MME);
    // Exactly as many bytes as FP8[128,512], with an incompatible element type.
    let err = compile(Operation::U4Bf16, 64).err().unwrap();
    assert!(err.to_string().contains("incompatible V5 input"));
    Ok(())
}

// One panel tile fits one descriptor page, yet no panel has run here.
#[test]
fn fp32_panels_are_refused() -> Result<()> {
    let l = layout()?;
    let [m, k, n] = [256, 512, 512];
    let [a, b, c] = [
        l.data().subspan(0, 256 << 10)?,
        l.data().subspan(1 << 20, 512 << 10)?,
        l.data().subspan(2 << 20, 512 << 10)?,
    ];
    let g = Fp32Gemm::bf16_panel_nk(
        m,
        k,
        n,
        Bf16Matrix::new(a.address(), a.bytes(), k),
        Bf16Matrix::new(b.address(), b.bytes(), k),
        Fp32Matrix::new(c.address(), c.bytes(), n),
    )?;
    assert_eq!(g.tile_count(), 1);
    let stages = [MmeStage::Fp32(g)];
    let refused = l.compile(request(&[a, b], &[c], &stages, &[StepStage::Mme(0)]));
    let error = refused.err().ok_or("panel accepted")?;
    assert!(error.to_string().contains("FP32 panel"), "{error}");
    Ok(())
}
