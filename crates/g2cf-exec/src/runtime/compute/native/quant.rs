// SPDX-License-Identifier: MIT OR Apache-2.0
//! Optional stock-firmware qualification for the mixed-format TPC images.
//! Only explicit smoke, matrix and benchmark calls acquire a device.
pub mod activation;
mod data;
pub mod dot;
mod epilogue;

use crate::{
    arena::{Arena, SRAM_BYTES, Span},
    kernel::Kernel,
    packets::{
        SyncPool,
        dag::{Dag, Node, Operation as Work},
    },
    runtime::{
        Result,
        dag::{DagConfig, DagSession, PreparedDag, ResidentBuffer, StagedKernel},
    },
    tpc::{
        Authenticated, Cache, IndexSpace, KERNEL_BYTES, Tensor,
        native::quant::{Operation, Plan, reference},
    },
};
use data::{Pattern, Placement, Trial};
use std::time::Duration;

const HBM: u64 = 32 << 20;
const SHARED: u64 = 8 << 20;
const OFFLINE: u64 = 0x1001_6000_5000_0000;
const WARM: usize = 5;
const SAMPLES: usize = 51;

fn offline_pools() -> Result<[Span; 2]> {
    Ok([
        Arena::hbm(OFFLINE, HBM)?.backing(),
        Arena::sram(SRAM_BYTES)?.backing(),
    ])
}

fn offline_dag(
    nodes: &[Node],
    pools: &[Span],
    kernels: &[(Span, &Authenticated<'_>)],
) -> Result<()> {
    // Synthetic resources used only by the offline packet constructor.
    // The live session obtains its private resources from SCAL.
    let commands = Arena::hbm(OFFLINE + HBM + SHARED, 8 << 20)?.backing();
    let sync = SyncPool::new(0x1000_007f_fc50_0000, 512, 8, 640, 24)?;
    Dag::new(nodes, pools, commands, kernels, &sync)?;
    Ok(())
}

fn matrix_cases(plan: Plan, words: bool) -> impl Iterator<Item = Trial> {
    [Placement::Hbm, Placement::Sram, Placement::Direct]
        .into_iter()
        .filter(move |&p| plan.kernel.unpack() || !matches!(p, Placement::Direct))
        .flat_map(move |placement| {
            [false, true].into_iter().map(move |pitched| Trial {
                plan,
                rows: if pitched { 568 } else { 384 },
                pitched,
                placement,
                words,
                scalar: false,
            })
        })
}

fn authenticate(plan: Plan, text: &[u8], words: bool) -> Result<Authenticated<'_>> {
    let kernel = Kernel::binary(text)?;
    let auth = if words {
        plan.authenticate_words(kernel)?
    } else {
        plan.authenticate(kernel)?
    };
    if auth.needs_h6() || auth.small_vlm() {
        return Err("unexpected lookup or small-VLM requirement".into());
    }
    Ok(auth)
}

fn audit_trial(trial: Trial, auth: &Authenticated<'_>) -> Result<()> {
    let pools = offline_pools()?;
    let code = Arena::hbm(OFFLINE + HBM, KERNEL_BYTES)?.backing();
    let layout = trial.layout(pools)?;
    let launch = |cache| -> Result<crate::tpc::Launch> {
        auth.launch(
            &[pools[0], pools[1], code],
            code,
            &layout.tensors,
            &[],
            trial.space()?,
            cache,
        )
        .map_err(Into::into)
    };
    let _: crate::tpc::Launch = launch(Cache::Resident)?;
    let node = Node {
        op: Work::Tpc(launch(Cache::Prefetch)?),
        after: vec![],
    };
    offline_dag(&[node], &pools, &[(code, auth)])
}

/// Check all manifests, contract variants, packed-word schedules, views
/// and command images without opening SCAL or reading a device.
pub fn audit() -> Result<()> {
    audit_set(Plan::supported(), false)
}

/// Validate the separately pinned wider channel vectors and MME comparisons.
pub fn audit_wide() -> Result<()> {
    audit_set(Plan::wide(), true)
}

fn audit_set(plans: impl Iterator<Item = Plan>, wide: bool) -> Result<()> {
    let mut count = 0;
    let mut cases = 0;
    for plan in plans {
        let text = plan.emit()?;
        if plan.kernel.identify(&text)? != plan {
            return Err("image identity mismatch".into());
        }
        count += 1;
        for words in [false, true]
            .into_iter()
            .take(if plan.kernel.unpack() { 2 } else { 1 })
        {
            let kernel = authenticate(plan, &text, words)?;
            for trial in matrix_cases(plan, words) {
                audit_trial(trial, &kernel)?;
                cases += 1;
            }
        }
    }
    let shapes = if wide {
        epilogue::WIDE
    } else {
        epilogue::SHAPES
    };
    epilogue::audit(shapes)?;
    let graphs = shapes.len() * 2;
    println!(
        "PASS offline mixed-format images={count} guarded_layouts={cases} epilogue_graphs={graphs} workers=24"
    );
    Ok(())
}

fn open() -> Result<(DagSession, [ResidentBuffer; 2])> {
    let mut s = DagSession::open(DagConfig {
        hbm_bytes: HBM,
        shared_bytes: SHARED,
    })?;
    if s.sram_capacity() != SRAM_BYTES {
        return Err("expected full 48 MiB caller SRAM".into());
    }
    let pools = [s.alloc_hbm(HBM)?, s.alloc_sram(SRAM_BYTES)?];
    Ok((s, pools))
}

fn checked_run(s: &mut DagSession, graph: &PreparedDag, mme: bool) -> Result<Duration> {
    let before = s.completions();
    let report = s.run(graph)?;
    if s.completions()
        != [
            before[0] + u64::from(graph.increments()),
            before[1],
            before[2],
        ]
        || report.compute_increments != graph.increments()
        || report.sobs[..2] != graph.counters()
        || report.mme_patched != 0
        || report.mme_skipped != 0
        || (report.mme_passthrough != 0) != mme
    {
        return Err(format!("unexpected stock DAG accounting {report:?}").into());
    }
    Ok(report.submit_to_drain)
}

fn measured(s: &mut DagSession, graph: &PreparedDag, mme: bool) -> Result<[f64; 2]> {
    let mut us = Vec::with_capacity(SAMPLES);
    for i in 0..WARM + SAMPLES {
        let elapsed = checked_run(s, graph, mme)?;
        if i >= WARM {
            us.push(elapsed.as_secs_f64() * 1e6);
        }
    }
    us.sort_by(f64::total_cmp);
    Ok([us[SAMPLES / 2], us[SAMPLES * 95 / 100]])
}

fn run_case(
    s: &mut DagSession,
    pools: [ResidentBuffer; 2],
    kernel: &Authenticated<'_>,
    staged: StagedKernel,
    trial: Trial,
    timed: bool,
) -> Result<()> {
    let layout = trial.layout(pools.map(ResidentBuffer::span))?;
    let free = s.free_command_pages();
    let graph = s.prepare(|b| {
        let launch = b.tpc_launch(
            staged,
            kernel,
            &layout.tensors,
            &[],
            trial.space()?,
            Cache::Prefetch,
        )?;
        Ok(vec![Node {
            op: Work::Tpc(launch),
            after: vec![],
        }])
    })?;
    let mut timing = String::new();
    for &pattern in if timed {
        &[Pattern::Finite][..]
    } else {
        &[Pattern::Finite, Pattern::Edges][..]
    } {
        let images = layout.images(pattern)?;
        for (&pool, bytes) in pools.iter().zip(&images.input) {
            if !bytes.is_empty() {
                s.upload_range(pool, 0, bytes)?;
            }
        }
        if timed {
            let [median, p95] = measured(s, &graph, false)?;
            let bytes = layout.tensors.last().unwrap().buffer.bytes();
            timing = format!(
                " output_bytes={bytes} warm={WARM} samples={SAMPLES} median_us={median:.3} p95_us={p95:.3} output_GBps={:.3}",
                bytes as f64 / median / 1000.0
            );
        } else {
            checked_run(s, &graph, false)?;
        }
        for (i, (&pool, expected)) in pools.iter().zip(&images.expected).enumerate() {
            if !expected.is_empty() {
                let got = s.download_range(pool, 0, expected.len() as u64)?;
                layout.compare(i, &got, expected, pattern)?;
            }
        }
    }
    s.release(graph)?;
    if s.free_command_pages() != free {
        return Err("command pages leaked".into());
    }
    println!(
        "PASS {} rows={} workers=24 placement={:?} pitched={} words={}{} exact guards{timing}",
        trial.plan.name(),
        trial.rows,
        trial.placement,
        trial.pitched,
        trial.words,
        if trial.scalar { " scalar=true" } else { "" },
    );
    Ok(())
}

fn qualify(filter: Option<Operation>, smoke: bool) -> Result<()> {
    let plans: Vec<_> = Plan::supported()
        .filter(|p| {
            filter.is_none_or(|op| p.kernel == op)
                && (!smoke || (p.unroll == 1 && (p.kernel != Operation::Dot || p.lanes == 128)))
        })
        .collect();
    qualify_plans(plans, smoke)
}

/// Test 512-channel single-row loops first, or run all wide images on every
/// memory placement and layout. Neither path changes standard selection.
pub fn qualify_wide(smoke: bool) -> Result<()> {
    let plans = Plan::wide()
        .filter(|p| !smoke || p.lanes == 512 && p.unroll == 1)
        .collect();
    qualify_plans(plans, smoke)
}

fn qualify_plans(plans: Vec<Plan>, smoke: bool) -> Result<()> {
    let (mut s, pools) = open()?;
    for plan in plans {
        let text = plan.emit()?;
        let kernel = authenticate(plan, &text, false)?;
        let staged = s.stage_kernel(&kernel)?;
        if smoke {
            let trial = Trial {
                plan,
                rows: 48,
                pitched: false,
                placement: Placement::Hbm,
                words: false,
                scalar: false,
            };
            run_case(&mut s, pools, &kernel, staged, trial, false)?;
        } else {
            for trial in matrix_cases(plan, false) {
                run_case(&mut s, pools, &kernel, staged, trial, false)?;
            }
            if plan.kernel.unpack() {
                let words = authenticate(plan, &text, true)?;
                for trial in matrix_cases(plan, true) {
                    run_case(&mut s, pools, &words, staged, trial, false)?;
                }
            }
        }
    }
    s.close()
}

/// One finite and one exceptional input case per operation across 24 TPCs.
pub fn smoke(filter: Option<Operation>) -> Result<()> {
    qualify(filter, true)
}

/// Full dense and pitched HBM/SRAM suite, including a short final box.
pub fn matrix(filter: Option<Operation>) -> Result<()> {
    qualify(filter, false)
}

/// Measure signed and unsigned packed weights written directly from HBM
/// into SRAM. The payload fills the pool except for guards and row rounding.
pub fn bench_w4(reverse: bool) -> Result<()> {
    let (mut s, pools) = open()?;
    let mut plans: Vec<_> = Plan::supported().filter(|p| p.kernel.unpack()).collect();
    if reverse {
        plans.reverse();
    }
    for plan in plans {
        let text = plan.emit()?;
        let kernel = authenticate(plan, &text, false)?;
        let staged = s.stage_kernel(&kernel)?;
        let width = u64::from(plan.lanes) * plan.operands()[2].element().bytes();
        let rows = ((SRAM_BYTES - 2 * data::PAD as u64) / width / 192 * 192) as u32;
        let trial = Trial {
            plan,
            rows,
            pitched: false,
            placement: Placement::Direct,
            words: false,
            scalar: false,
        };
        run_case(&mut s, pools, &kernel, staged, trial, true)?;
    }
    s.close()
}

/// Counterbalance the single- and two-dispatch FP8 MME epilogues.
pub fn bench_epilogue(reverse: bool) -> Result<()> {
    epilogue::bench(epilogue::SHAPES, reverse)
}

/// Counterbalance 512–4096-channel FP8 MME epilogues on 24 TPCs.
pub fn bench_wide(reverse: bool) -> Result<()> {
    epilogue::bench(epilogue::WIDE, reverse)
}

#[cfg(test)]
#[test]
fn all_qualification_graphs_preflight_offline() {
    audit().unwrap();
    audit_wide().unwrap();
}
