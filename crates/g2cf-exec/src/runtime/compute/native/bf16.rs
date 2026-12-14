// SPDX-License-Identifier: MIT OR Apache-2.0
//! Optional stock-firmware qualification. Offline by default. Compiler
//! controls are only read when an explicit directory is supplied.
mod controls;
mod data;
pub mod phased;

use crate::{
    arena::{Arena, Span},
    kernel::Kernel,
    packets::PacketError,
    runtime::{Result, STAGING, TpcContext, compute::vlm::EPS},
    tpc::{
        Authenticated, Cache, Coefficients, H6_BYTES, H6_VERSION, IndexSpace, KERNEL_BYTES, Tensor,
        native::bf16::{
            Image,
            Operation::{self, *},
            Plan,
        },
    },
};
use controls::Arm;
use std::{fs, io::Read, path::Path};

const WARM: usize = 7;
const SAMPLES: usize = 201;

#[derive(Clone, Copy, Debug)]
struct Trial {
    op: Operation,
    lanes: u32,
    rows: u32,
    pitched: bool,
}

fn grid(rows: u32, box_rows: u32) -> IndexSpace {
    IndexSpace {
        base: [0; 5],
        grid: [1, rows, 1, 1, 1],
        box_size: [1, box_rows, 1, 1, 1],
        first_tpc: 0,
    }
}

impl Trial {
    fn plan(self, unroll: u8) -> Plan {
        Plan {
            kernel: self.op,
            lanes: self.lanes,
            unroll,
        }
    }

    fn space(self) -> IndexSpace {
        grid(
            self.rows,
            if self.pitched {
                self.rows.min(24)
            } else {
                self.rows.div_ceil(24)
            },
        )
    }

    fn scalars(self) -> &'static [u32] {
        const ARGS: [u32; 1] = [EPS.to_bits()];
        if self.op == RmsNorm { &ARGS } else { &[] }
    }

    fn audit(self, auth: &Authenticated<'_>) -> Result<()> {
        let data = Arena::hbm(0x1001_6000_5000_0000, 32 << 20)?.backing();
        let code = data.subspan(0, KERNEL_BYTES)?;
        let usable = data.subspan(H6_BYTES, data.bytes() - H6_BYTES)?;
        let layout = self.layout(usable)?;
        let h6 = self.plan(1).needs_h6();
        if auth.needs_h6() != h6 || auth.small_vlm() != h6 {
            return Err("wrong H6 classification".into());
        }
        for cache in [Cache::Prefetch, Cache::Resident] {
            let owned = [code, usable];
            let raw = auth.launch(
                &owned,
                code,
                &layout.tensors,
                self.scalars(),
                self.space(),
                cache,
            );
            if h6 {
                if !matches!(raw, Err(PacketError::Sync)) {
                    return Err("raw H6 launch gate mismatch".into());
                }
                // Check only the descriptor. No page leaves this offline audit.
                if !auth
                    .bind(
                        &owned,
                        code,
                        &layout.tensors,
                        self.scalars(),
                        self.space(),
                        cache,
                    )?
                    .small_vlm()
                {
                    return Err("missing small-VLM bit".into());
                }
            } else if raw?.small_vlm() {
                return Err("unexpected small-VLM bit".into());
            }
        }
        Ok(())
    }

    fn run(
        self,
        ctx: &mut TpcContext,
        auth: &Authenticated<'_>,
        arm: Arm,
        timed: bool,
        reference: &mut Vec<Vec<u8>>,
    ) -> Result<()> {
        let layout = self.layout(ctx.data())?;
        let [compute, tx, rx] = ctx.completions();
        let mut samples = Vec::with_capacity(SAMPLES);
        let mut max_ulp = 0;
        let patterns: &[_] = if timed { &[0, 1, 4] } else { &[0, 1] };
        {
            let mut job = ctx.prepare(auth, &layout.tensors, self.scalars(), self.space())?;
            for (i, &pattern) in patterns.iter().enumerate() {
                let measure = pattern == 4;
                if measure {
                    for _ in 0..WARM {
                        job.run()?;
                    }
                }
                let initial = layout.input(pattern);
                job.upload(layout.whole, &initial)?;
                if measure {
                    for _ in 0..SAMPLES {
                        samples.push(job.run()?);
                    }
                } else {
                    job.run()?;
                }
                let (output, ulp) = layout.check(
                    &initial,
                    job.download(layout.whole)?,
                    pattern,
                    reference.get(i).map(Vec::as_slice),
                )?;
                max_ulp = max_ulp.max(ulp);
                if let Some(other) = reference.get(i) {
                    if other != &output {
                        return Err(format!(
                            "{self:?} {arm:?} pattern {pattern} differs from first arm"
                        )
                        .into());
                    }
                } else {
                    reference.push(output);
                }
            }
        }
        let launches = 2 + if timed { WARM + SAMPLES } else { 0 };
        // One code window, two command pages and each full guarded
        // allocation, in both directions. Count every staging chunk.
        let copies = 3 + patterns.len() as u64 * layout.whole.bytes().div_ceil(STAGING);
        let expected = [compute + launches as u64, tx + copies, rx + copies];
        if ctx.completions() != expected {
            return Err(format!(
                "completion mismatch {:?} vs {expected:?}",
                ctx.completions()
            )
            .into());
        }
        let mut timing = String::new();
        if timed {
            samples.sort_unstable();
            let us = |i: usize| samples[i].as_secs_f64() * 1e6;
            timing = format!(
                " samples={SAMPLES} median_us={:.3} p95_us={:.3}",
                us(SAMPLES / 2),
                us(95 * SAMPLES / 100)
            );
        }
        println!(
            "PASS {:?} k={} rows={} {arm:?} launches={launches} max_ulp={max_ulp}{timing}",
            self.op, self.lanes, self.rows
        );
        Ok(())
    }
}

struct Case {
    trial: Trial,
    arms: Vec<(Arm, Vec<u8>)>,
}

impl Case {
    fn load(trial: Trial, arms: Vec<Arm>, controls: Option<&Path>) -> Result<Self> {
        let mut images = Vec::new();
        for arm in arms {
            let text = arm.text(trial, controls)?;
            let auth = arm.auth(trial, &text)?;
            trial.audit(&auth)?;
            images.push((arm, text));
        }
        Ok(Self {
            trial,
            arms: images,
        })
    }
}

fn matrix_cases() -> Result<Vec<Case>> {
    Plan::supported()
        .map(|p| {
            Case::load(
                Trial {
                    op: p.kernel,
                    lanes: p.lanes,
                    rows: 512,
                    pitched: true,
                },
                vec![Arm::Native(p.unroll)],
                None,
            )
        })
        .collect()
}

fn comparisons(files: Option<&Path>) -> Result<Vec<Case>> {
    controls::benchmarks()
        .into_iter()
        .map(|(trial, mut arms)| {
            if files.is_none() {
                arms.retain(|arm| matches!(arm, Arm::Native(_)));
            }
            Case::load(trial, arms, files)
        })
        .collect()
}

/// Validate all native launch descriptors and optional control pins offline.
pub fn audit(files: Option<&Path>) -> Result<()> {
    let count = matrix_cases()?.len();
    let bench: usize = comparisons(files)?.iter().map(|c| c.arms.len()).sum();
    println!(
        "PASS offline plans={count} comparisons={bench} controls={}",
        files.is_some()
    );
    Ok(())
}

pub(super) fn coefficients<'a>(path: &Path, bytes: &'a mut Vec<u8>) -> Result<Coefficients<'a>> {
    fs::File::open(path)?
        .take(H6_BYTES + 1)
        .read_to_end(bytes)?;
    Ok(Coefficients::verify(H6_VERSION, bytes)?)
}

fn live(cases: Vec<Case>, table: Option<&Path>, timed: bool) -> Result<()> {
    let mut bytes = Vec::new();
    let h6 = table.map(|p| coefficients(p, &mut bytes)).transpose()?;
    let first_lookup = cases.iter().find(|c| c.trial.plan(1).needs_h6());
    if h6.is_some() != first_lookup.is_some() {
        return Err("supply H6 exactly for lookup work".into());
    }
    let mut ctx = TpcContext::with_shared(8 << 20)?;
    if let (Some(h6), Some(case)) = (h6, first_lookup) {
        let (arm, text) = &case.arms[0];
        let t = case.trial;
        let auth = arm.auth(t, text)?;
        let layout = t.layout(ctx.data())?;
        let before = ctx.completions();
        if ctx
            .prepare(&auth, &layout.tensors, t.scalars(), t.space())
            .is_ok()
            || before != ctx.completions()
        {
            return Err("uninstalled lookup admission mismatch".into());
        }
        ctx.install(&h6)?;
        if ctx.completions() != [before[0] + 1, before[1] + 3, before[2] + 3] {
            return Err("H6 completion mismatch".into());
        }
        println!("PASS H6 admission and verified installation");
    }
    for case in cases {
        let mut reference = Vec::new();
        for (arm, text) in case.arms {
            let auth = arm.auth(case.trial, &text)?;
            println!("checking {:?} {arm:?}", case.trial);
            case.trial
                .run(&mut ctx, &auth, arm, timed, &mut reference)?;
        }
    }
    let counts = ctx.completions();
    ctx.close()?;
    println!(
        "PASS closed compute={} tx={} rx={}",
        counts[0], counts[1], counts[2]
    );
    Ok(())
}

/// One guarded native launch pair, using full sweeps for activations.
pub fn smoke(op: Operation, table: Option<&Path>) -> Result<()> {
    let (lanes, rows) = if matches!(op, Silu | SiluMul) {
        (128, 512)
    } else {
        (2048, 4)
    };
    let trial = Trial {
        op,
        lanes,
        rows,
        pitched: true,
    };
    live(
        vec![Case::load(trial, vec![Arm::Native(1)], None)?],
        table,
        false,
    )
}

/// Cold and resident guarded runs for every audited native plan.
pub fn matrix(table: &Path) -> Result<()> {
    live(matrix_cases()?, Some(table), false)
}

/// Matched dense comparison. Reverse both case and implementation order
/// on an independent lease for the paired trial.
pub fn benchmark(table: &Path, controls: &Path, reverse: bool) -> Result<()> {
    timed_comparison(comparisons(Some(controls))?, table, reverse)
}

fn timed_comparison(mut cases: Vec<Case>, table: &Path, reverse: bool) -> Result<()> {
    if reverse {
        cases.reverse();
        for case in &mut cases {
            case.arms.reverse();
        }
    }
    live(cases, Some(table), true)
}

fn interleaved_sweep() -> Result<Case> {
    Case::load(
        Trial {
            op: SiluMul,
            lanes: 128,
            rows: 512,
            pitched: true,
        },
        vec![Arm::Interleaved],
        None,
    )
}

fn interleaved_comparisons(controls: &Path) -> Result<Vec<Case>> {
    controls::benchmarks()
        .into_iter()
        .filter(|(trial, _)| trial.op == SiluMul)
        .map(|(trial, mut arms)| {
            arms.push(Arm::Interleaved);
            Case::load(trial, arms, Some(controls))
        })
        .collect()
}

/// Check H6 bytes, all selected pins and both cache descriptors offline.
pub fn audit_interleaved(table: &Path, controls: &Path) -> Result<()> {
    coefficients(table, &mut Vec::new())?;
    interleaved_sweep()?;
    let cases = interleaved_comparisons(controls)?;
    let arms: usize = cases.iter().map(|c| c.arms.len()).sum();
    println!("PASS offline interleaved H6 sweep and comparisons={arms}");
    Ok(())
}

/// Guarded pitched prefetch and resident sweeps on the opt-in image only.
pub fn smoke_interleaved(table: &Path) -> Result<()> {
    live(vec![interleaved_sweep()?], Some(table), false)
}

/// Both dense gated SiLU shapes with the original four-row image, both
/// compiler controls and the separately pinned interleaved image.
pub fn benchmark_interleaved(table: &Path, controls: &Path, reverse: bool) -> Result<()> {
    timed_comparison(interleaved_comparisons(controls)?, table, reverse)
}
