// SPDX-License-Identifier: MIT OR Apache-2.0
//! Two guarded SRAM banks written by TPCs and consumed by Compact Mode 3.
//! Check full, clipped and null rows, a padded A pitch, and both B layouts.
use super::*;
use crate::tpc::native::quant::{Operation, Plan, reference::fp8_143};
use g2cf_mme_desc::BLayout;
use std::ops::Range;

const K: u32 = 512;
const N: u32 = 512;
const M: u32 = 24;
const LDA: u32 = K + 128;
const SLOTS: u32 = 2;
const ROWS: u32 = K * SLOTS;
const BOX: u32 = 48;
const HEIGHTS: [[u32; 2]; 2] = [[M, 7], [M, 0]];

struct Bank {
    guarded: Span,
    weights: Span,
    packed: Span,
    groups: Span,
    c: Span,
}

struct Case {
    program: CompiledProgram,
    data: Vec<u8>,
    expected: Vec<u8>,
    banks: [(Span, Vec<u8>); 2],
    token: u32,
}

fn shape(layout: ProgramLayout, fp8: bool, bank: usize) -> Result<Bank> {
    let hbm = layout.data();
    let sram = layout.sram().ok_or("V5 SRAM profile required")?;
    let size = u64::from(ROWS * N * if fp8 { 1 } else { 2 });
    let bytes = size + 2 * PAGE;
    let off = if bank == 0 { 0 } else { sram.bytes() - bytes };
    let guarded = sram.subspan(off, bytes)?;
    let start = ((bank as u64 + 1) << 20) + PAGE;
    Ok(Bank {
        guarded,
        weights: guarded.subspan(PAGE, size)?,
        packed: hbm.subspan(start, u64::from(ROWS * N / 2))?,
        groups: hbm.subspan(start + (320 << 10), u64::from(ROWS * 4 * 2))?,
        c: hbm.subspan(start + (384 << 10), u64::from(M * N * SLOTS * 2))?,
    })
}

fn build(layout: ProgramLayout, fp8: bool, order: BLayout, steps: u32) -> Result<Case> {
    let width = if fp8 { 1 } else { 2 };
    let views = [shape(layout, fp8, 0)?, shape(layout, fp8, 1)?];
    let [left, right] = &views;
    let hbm = layout.data();
    let routes = hbm.subspan(128, 16)?;
    let a = hbm.subspan(PAGE, u64::from(((SLOTS * M - 1) * LDA + K) * width))?;
    let input = if fp8 {
        Input::Fp8_143 {
            bias_a: 7,
            bias_b: 7,
        }
    } else {
        Input::Bf16
    };
    let unpack = if fp8 {
        Operation::I4Fp8
    } else {
        Operation::I4Bf16
    };
    let kernel = TpcKernelDef::Rows {
        image: NativeRows::PackedWords(Plan::packed_weights(unpack, ROWS, BOX)?),
        rows: ROWS,
        box_rows: BOX,
    };
    let mut tpcs = Vec::new();
    let mut train = Vec::new();
    for (i, bank) in views.iter().enumerate() {
        tpcs.push(quantized::row_stage(
            0,
            &[
                (bank.packed, N / 8, ROWS),
                (bank.groups, 4, ROWS),
                (bank.weights, N, ROWS),
            ],
        )?);
        train.push(MmeStage::Compact {
            train: CompactTrain::with_layout(
                K,
                N,
                M,
                SLOTS,
                &[(SLOTS, input)],
                a,
                bank.weights,
                SLOTS,
                K * N * width,
                bank.c,
                routes.subspan(8 * i as u64, 8)?,
                order,
                [LDA, N, N],
            )?,
            fenced: false,
        });
    }
    let ops = [
        StepStage::Tpc(0),
        StepStage::Mme(0),
        StepStage::Tpc(1),
        StepStage::Mme(1),
        StepStage::Edma,
    ];
    let req = ProgramRequest {
        inputs: &[
            a,
            routes,
            left.packed,
            right.packed,
            left.groups,
            right.groups,
        ],
        outputs: &[left.weights, right.weights, left.c, right.c],
        mme_stages: &train,
        tpc_kernels: &[kernel],
        tpc_stages: &tpcs,
        step_ops: &ops,
        feedback: Some(Feedback {
            first: right.c.subspan(0, 128)?,
            advance: 0,
            payload: 0,
            stop: None,
        }),
        direct_feedback: None,
        limit: steps,
        stream: true,
        refresh: Refresh::Resident,
    };
    let program = layout.compile(req.clone())?;
    let masks = program.ops().iter().map(|op| op.flags).collect::<Vec<_>>();
    if masks
        != [
            0,
            OP_FLAG_WAIT_TPC,
            0,
            OP_FLAG_WAIT_MME | OP_FLAG_WAIT_TPC,
            OP_FLAG_WAIT_MME,
        ]
    {
        return Err(format!("V5 SRAM dependency masks {masks:?}").into());
    }
    // A correctly initialized SRAM guard does not make an unwritten
    // producer's payload a declared input.
    let mut missing = req.clone();
    missing.step_ops = &ops[1..];
    if layout.compile(missing).is_ok()
        || ProgramLayout::new(layout.shared(), false)?
            .compile(req)
            .is_ok()
    {
        return Err("V5 admitted missing SRAM producer or unqualified profile".into());
    }
    let mut data = vec![0xa5; program.data().bytes() as usize];
    let at = |s: Span| (s.address() - hbm.address()) as usize;
    let range = |s: Span| -> Range<usize> { at(s)..at(s) + s.bytes() as usize };
    let x = |i: u32, k: u32| (1 + (i * 17 + k * 13 + k / 11) % 7) as f32;
    let store = |buf: &mut [u8], index: u32, v: f32| {
        if fp8 {
            buf[index as usize] = fp8_143(v);
        } else {
            let p = index as usize * 2;
            buf[p..p + 2].copy_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
    };
    for i in 0..M * SLOTS {
        for k in 0..K {
            store(&mut data[range(a)], i * LDA + k, x(i, k));
        }
    }
    let mut banks = views
        .each_ref()
        .map(|bank| (bank.guarded, vec![0x5a; bank.guarded.bytes() as usize]));
    let mut results = Vec::new();
    for (i, bank) in views.iter().enumerate() {
        let bank_no = i as u32;
        let scratch = &mut banks[i].1;
        let b = &mut scratch[PAGE as usize..][..bank.weights.bytes() as usize];
        b.fill(0);
        data[range(bank.packed)].fill(0);
        let group_scale = |r: u32, g: u32| [0.25f32, 0.5, 1., 2.][((r + g + bank_no) % 4) as usize];
        for r in 0..ROWS {
            for g in 0..4 {
                let p = at(bank.groups) + 2 * (r * 4 + g) as usize;
                data[p..p + 2].copy_from_slice(&f32_to_bf16(group_scale(r, g)).to_le_bytes());
            }
        }
        for slot in 0..SLOTS {
            let count = HEIGHTS[i][slot as usize];
            let matrix = 1 - slot;
            let p = at(routes) + 8 * i + slot as usize * 4;
            let word = G2cfMmeCompactSlot {
                expert_id: matrix as u16,
                m_rows: count as u16,
            };
            data[p..p + 4].copy_from_slice(&word.to_le_bytes());
            for j in 0..N {
                // Exactly one nonzero per logical output column, regardless
                // of how the physical packed tensor stores that column.
                let k = (19 * j + matrix * 7 + bank_no * 5) % K;
                let (row, col) = match order {
                    BLayout::Kn => (k, j),
                    BLayout::Nk => (j, k),
                };
                let r = row + matrix * K;
                let q: i8 = if (j + bank_no).is_multiple_of(3) {
                    -2
                } else {
                    1
                };
                let pos = r * N + col;
                let p = at(bank.packed) + (pos / 2) as usize;
                data[p] |= (q as u8 & 15) << (4 * (pos % 2));
                let weight = f32::from(q) * group_scale(r, col / 128);
                store(b, pos, weight);
                for row in slot * M..slot * M + count {
                    let c = at(bank.c) + 2 * (row * N + j) as usize;
                    results.push((c, f32_to_bf16(x(row, k) * weight)));
                }
            }
        }
    }
    let mut expected = data.clone();
    for (p, word) in results {
        expected[p..p + 2].copy_from_slice(&word.to_le_bytes());
    }
    let c = at(right.c);
    let token = u32::from_le_bytes(expected[c..c + 4].try_into()?);
    Ok(Case {
        program,
        data,
        expected,
        banks,
        token,
    })
}

const CASES: [(bool, BLayout); 3] = [
    (false, BLayout::Kn),
    (true, BLayout::Kn),
    (true, BLayout::Nk),
];

pub(super) fn offline(shared: Span) -> Result<()> {
    let layout = ProgramLayout::with_sram(shared, false)?;
    for (fp8, order) in CASES {
        let case = build(layout, fp8, order, 64)?;
        case.program.encode_commands(7, ProgramOptions::default())?;
        if case.data == case.expected || case.banks[0].1 == case.banks[1].1 {
            return Err("insensitive V5 bank fixture".into());
        }
    }
    Ok(())
}

/// Check the separate extended four-image set without opening a device.
pub fn preflight_sram() -> Result<()> {
    preflight(false)?;
    validate_environment(Images::SchedulerProgramSram)?;
    drop(libraries()?);
    Ok(())
}

/// Verify idle uploads and readbacks before exercising autonomous consumers.
pub fn qualify_sram_probe() -> Result<()> {
    with_sram_program_owner(SHARED_BYTES, false, |owner| {
        let s = owner.layout().sram().ok_or("no V5 SRAM")?;
        let n = (256 << 10) + PAGE;
        let tail = s.subspan(s.bytes() - n, n)?;
        for span in [s.subspan(0, PAGE)?, tail] {
            let data = (0..span.bytes())
                .map(|i| (i * 17 + (i >> 12)) as u8)
                .collect::<Vec<_>>();
            owner.put_sram(span, &data)?;
            compare(&owner.get_sram(span)?, &data)?;
        }
        println!("PASS V5 SRAM first page, staging wrap and exact aperture end");
        Ok(())
    })
}

/// Qualify alternating TPC-written weight banks with exact guards on both
/// sides of each bank, then replay a new program on the same live owner.
pub fn qualify_sram_banks() -> Result<()> {
    with_sram_program_owner(SHARED_BYTES, false, |owner| {
        for (fp8, order) in CASES {
            for steps in [1, 64] {
                let case = build(owner.layout(), fp8, order, steps)?;
                owner.put_data(case.program.data(), &case.data)?;
                for (span, expected) in &case.banks {
                    owner.put_sram(*span, &vec![0x5a; expected.len()])?;
                }
                let report = owner.run_streaming(
                    &case.program,
                    ProgramOptions {
                        head: 61,
                        ..Default::default()
                    },
                    |_, _| StreamAction::Continue,
                )?;
                if report.mme_patched != 3 * steps
                    || report.mme_skipped != steps
                    || report.mme_passthrough != 0
                    || report.tokens != vec![case.token; steps as usize]
                    || report.control.reason != abi::LIMIT
                {
                    return Err("V5 SRAM bank dispatch accounting mismatch".into());
                }
                compare(&owner.get_data(case.program.data())?, &case.expected)?;
                for (span, expected) in &case.banks {
                    compare(&owner.get_sram(*span)?, expected)?;
                }
                println!(
                    "PASS V5 SRAM banks {order:?} fp8={fp8} steps={steps} live={} patched={} skipped={} exact W4, pitch, both guards and clipped outputs",
                    report.live_tokens, report.mme_patched, report.mme_skipped
                );
            }
        }
        Ok(())
    })
}
