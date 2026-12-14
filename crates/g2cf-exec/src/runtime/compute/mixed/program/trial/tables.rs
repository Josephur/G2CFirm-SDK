// SPDX-License-Identifier: MIT OR Apache-2.0
//! Each table turn contains two passthrough words and four routed slots.
use super::*;

fn build(layout: ProgramLayout, limit: u32, whole_row: bool) -> Result<RoutedCase> {
    let mut case = routed_case(layout, limit, true, false, false)?;
    let d = layout.data();
    let row = d.subspan(4096, 256)?;
    let v = routed_spans(d, row)?;
    let z = d.subspan(128 << 10, v.c.bytes())?;
    let stock = |a: Span, c: Span| -> Result<_> {
        Ok(MmeStage::Stock(Gemm::contiguous(
            16,
            1024,
            1024,
            Input::Bf16,
            a.address(),
            v.b.address(),
            c.address(),
        )?))
    };
    let routes = row.subspan(4, 16)?;
    let train = routed_train(v.a, v.b, v.c, routes)?;
    let stages = [
        stock(v.a, z)?,
        MmeStage::Compact {
            train,
            fenced: false,
        },
        stock(v.c, v.y)?,
    ];
    case.prog = layout.compile(ProgramRequest {
        inputs: &[v.a, v.b, if whole_row { row } else { routes }],
        outputs: &[z, v.c, v.y],
        mme_stages: &stages,
        tpc_kernels: &[],
        tpc_stages: &[],
        step_ops: &[
            StepStage::Mme(0),
            StepStage::Mme(1),
            StepStage::Mme(2),
            StepStage::Edma,
        ],
        feedback: Some(Feedback {
            first: v.y.subspan(0, 128)?,
            advance: 0,
            payload: 0,
            stop: None,
        }),
        direct_feedback: None,
        limit,
        stream: true,
        refresh: Refresh::Full,
    })?;
    case.init_data.copy_within(0..16, 4100);
    case.expected[4096..4096 + 256].copy_from_slice(&case.init_data[4096..4096 + 256]);
    for at in (128 << 10..(128 << 10) + 32768).step_by(2) {
        case.expected[at..at + 2].copy_from_slice(&f32_to_bf16(2.).to_le_bytes());
    }
    // The second stock WD reads C. Matrix 0 has a constant 2 in row zero.
    let at = (v.c.address() - d.address()) as usize;
    for i in (at..at + 32768).step_by(2) {
        let c = bf16_to_f32(u16::from_le_bytes(case.expected[i..i + 2].try_into()?));
        case.expected[i + 32768..i + 32770].copy_from_slice(&f32_to_bf16(c * 2.).to_le_bytes());
    }
    case.expected_token = 0x4080_4080;
    Ok(case)
}

pub(super) fn offline(layout: ProgramLayout) -> Result<()> {
    let case = build(layout, 64, true)?;
    if case.prog.passthrough_slots.len() != 2
        || case.prog.counts.max_wds_per_step != 6
        || build(layout, 64, false).is_ok()
    {
        return Err("invalid passthrough slot proof".into());
    }
    Ok(())
}

pub(super) fn exercise(owner: &mut ProgramOwner<'_>) -> Result<()> {
    for n in [1, 16, 128] {
        let sc = build(owner.layout(), n, true)?;
        owner.put_data(sc.prog.data(), &sc.init_data)?;
        let r = owner.run_streaming(&sc.prog, ProgramOptions::default(), |_, _| {
            StreamAction::Continue
        })?;
        if r.control.count != n
            || (r.mme_patched, r.mme_skipped, r.mme_passthrough) != (3 * n, n, 2 * n)
            || r.tokens.iter().any(|&t| t != sc.expected_token)
        {
            return Err(format!("bad mixed table counters {:?}", r.control).into());
        }
        compare(&owner.get_data(sc.prog.data())?, &sc.expected)?;
        println!(
            "PASS V5 mixed table steps={n} patched={} skipped={} passthrough={} exact guards",
            r.mme_patched, r.mme_skipped, r.mme_passthrough
        );
    }
    Ok(())
}
