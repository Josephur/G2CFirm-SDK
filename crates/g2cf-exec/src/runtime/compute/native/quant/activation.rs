// SPDX-License-Identifier: MIT OR Apache-2.0
//! Explicit stock-DAG qualification for the H6 scaled activations.
//! The controls use the existing BF16 scale and four-row SiLU schedules.
mod samples;

use super::{super::bf16::coefficients, *};
use crate::{
    packets::PacketError,
    runtime::dag::DagBinder,
    tpc::{
        Coefficients, Launch,
        native::{bf16, quant::activation::Plan as Activation},
    },
};
use samples::Layout;
use std::path::Path;

const SCALE: Plan = Plan {
    kernel: Operation::Bf16Scale,
    lanes: 256,
    unroll: 4,
};

#[derive(Clone, Copy)]
struct Case {
    plan: Activation,
    rows: u32,
    pitched: bool,
    sram: bool,
    fused: bool,
}

impl Case {
    fn with_kernels(&self, run: impl FnOnce(&[Authenticated<'_>]) -> Result<()>) -> Result<()> {
        if self.fused {
            let text = self.plan.emit()?;
            let kernel = self.plan.authenticate(Kernel::binary(&text)?)?;
            return run(&[kernel]);
        }
        let scale = SCALE.emit()?;
        let activation = bf16::Plan {
            kernel: if self.plan.gated {
                bf16::Operation::SiluMul
            } else {
                bf16::Operation::Silu
            },
            lanes: 128,
            unroll: 4,
        };
        let text = activation.emit()?;
        run(&[
            SCALE.authenticate(Kernel::binary(&scale)?)?,
            activation.authenticate(Kernel::binary(&text)?)?,
        ])
    }
}

fn controls() -> impl Iterator<Item = Case> {
    [false, true].into_iter().flat_map(|gated| {
        [1536, 6144, 12288].into_iter().map(move |rows| Case {
            plan: Activation {
                gated,
                lanes: 256,
                unroll: 4,
            },
            rows,
            pitched: false,
            sram: false,
            fused: true,
        })
    })
}

fn cases() -> impl Iterator<Item = Case> {
    Activation::supported().flat_map(|plan| {
        [false, true].into_iter().flat_map(move |sram| {
            [false, true].into_iter().map(move |pitched| Case {
                plan,
                rows: if pitched { 2048 } else { 1536 },
                pitched,
                sram,
                fused: true,
            })
        })
    })
}

/// Verify text, arity, H6 and small-VLM gating, both cache descriptors
/// and rejection by the table-free DAG constructor, without a device.
pub fn audit(table: Option<&Path>) -> Result<()> {
    if let Some(path) = table {
        coefficients(path, &mut Vec::new())?;
    }
    let pools = offline_pools()?;
    let code = Arena::hbm(OFFLINE + HBM, SHARED)?.backing();
    let mut count = 0;
    for case in cases().chain(controls().flat_map(|c| [c, Case { fused: false, ..c }])) {
        let pool = pools[usize::from(case.sram)];
        let layout = Layout::new(case);
        case.with_kernels(|kernels| {
            let windows = kernels
                .iter()
                .enumerate()
                .map(|(i, k)| Ok((code.subspan(i as u64 * KERNEL_BYTES, KERNEL_BYTES)?, k)))
                .collect::<Result<Vec<_>>>()?;
            let nodes = layout.nodes(pool, |i, t, g| {
                let (span, kernel) = windows[i];
                for cache in [Cache::Prefetch, Cache::Resident] {
                    if kernel.needs_h6()
                        && !matches!(
                            kernel.launch(&[pool, code], span, t, &[], g, cache),
                            Err(PacketError::Sync)
                        )
                    {
                        return Err("standalone H6 launch was not rejected".into());
                    }
                    let launch = kernel.bind(&[pool, code], span, t, &[], g, cache)?;
                    if kernel.needs_h6() != launch.small_vlm() {
                        return Err("incorrect small VLM".into());
                    }
                }
                Ok(kernel.bind(&[pool, code], span, t, &[], g, Cache::Prefetch)?)
            })?;
            // A file digest cannot stand in for an installation that was
            // read back across 24 TPCs. Only the live session can admit it.
            match offline_dag(&nodes, &[pool], &windows) {
                Err(e) if matches!(e.downcast_ref::<PacketError>(), Some(PacketError::Sync)) => {
                    Ok(())
                }
                Err(e) => Err(e),
                Ok(()) => Err("table-free DAG admitted H6".into()),
            }
        })?;
        count += 1;
    }
    println!(
        "PASS offline scaled activation images={} layouts=56 rejected_without_H6={count} table_digest={}",
        Activation::supported().count(),
        table.is_some()
    );
    Ok(())
}

struct Session<'a> {
    dag: DagSession,
    pools: [ResidentBuffer; 2],
    h6: Coefficients<'a>,
}

impl<'a> Session<'a> {
    fn new(table: &Path, bytes: &'a mut Vec<u8>) -> Result<Self> {
        let h6 = coefficients(table, bytes)?;
        let (dag, pools) = open()?;
        Ok(Self { dag, pools, h6 })
    }

    fn run(&mut self, case: Case, timed: bool, paired: &mut Option<Vec<u8>>) -> Result<()> {
        case.with_kernels(|kernels| self.run_bound(case, kernels, timed, paired))
    }

    fn run_bound(
        &mut self,
        case: Case,
        kernels: &[Authenticated<'_>],
        timed: bool,
        paired: &mut Option<Vec<u8>>,
    ) -> Result<()> {
        let layout = Layout::new(case);
        let buffer = self.pools[usize::from(case.sram)];
        let s = &mut self.dag;
        let staged = kernels
            .iter()
            .map(|k| s.stage_kernel(k))
            .collect::<Result<Vec<_>>>()?;
        let free = s.free_command_pages();
        let bind = |b: &DagBinder<'_>| {
            layout.nodes(buffer.span(), |i, t, g| {
                b.tpc_launch(staged[i], &kernels[i], t, &[], g, Cache::Prefetch)
            })
        };
        if !s.has_h6() {
            let before = s.completions();
            if s.prepare(bind).is_ok()
                || s.completions() != before
                || s.free_command_pages() != free
            {
                return Err(
                    "fresh DAG session admitted uninstalled H6 or consumed resources".into(),
                );
            }
            s.install_h6(&self.h6)?;
            if !s.has_h6() {
                return Err("H6 not verified".into());
            }
        }
        let graph = s.prepare(bind)?;
        let mut timing = String::new();
        for &pattern in if timed { &[4][..] } else { &[0, 1, 4][..] } {
            let input = layout.input(pattern);
            s.upload_range(buffer, 0, &input)?;
            if timed {
                let [median, p95] = measured(s, &graph, false)?;
                timing =
                    format!(" warm={WARM} samples={SAMPLES} median_us={median:.3} p95_us={p95:.3}");
            } else {
                checked_run(s, &graph, false)?;
            }
            let actual = s.download_range(buffer, 0, layout.bytes as u64)?;
            let active = layout.compare(input, &actual, pattern)?;
            if timed {
                if let Some(previous) = paired.take() {
                    if previous != active {
                        return Err("separate and fused activations differ".into());
                    }
                } else {
                    *paired = Some(active);
                }
            }
        }
        s.release(graph)?;
        if s.free_command_pages() != free {
            return Err("activation command pages leaked".into());
        }
        println!(
            "PASS activation {} rows={} pitched={} sram={} workers=24 gated={} fused={} tpc={} exact guards{timing}",
            case.plan.name(),
            case.rows,
            case.pitched,
            case.sram,
            case.plan.gated,
            case.fused,
            kernels.len(),
        );
        Ok(())
    }
}

/// Run the smallest one-row loop on all 24 workers, or every image in
/// dense and pitched HBM and SRAM layouts, with exhaustive and finite inputs.
pub fn qualify(table: &Path, smoke: Option<bool>) -> Result<()> {
    let mut bytes = Vec::new();
    let mut session = Session::new(table, &mut bytes)?;
    for case in cases().filter(|c| {
        smoke.is_none_or(|gated| {
            c.plan
                == Activation {
                    gated,
                    lanes: 128,
                    unroll: 1,
                }
                && !c.pitched
                && !c.sram
        })
    }) {
        session.run(case, false, &mut None)?;
    }
    session.dag.close()
}

/// Counterbalanced whole-graph measurements. Both arms use the same
/// BF16 inputs, verified H6 banking and resident HBM allocation layout.
pub fn bench(table: &Path, reverse: bool) -> Result<()> {
    let mut bytes = Vec::new();
    let mut session = Session::new(table, &mut bytes)?;
    let mut shapes = controls().collect::<Vec<_>>();
    if reverse {
        shapes.reverse();
    }
    for shape in shapes {
        let mut paired = None;
        for fused in [reverse, !reverse] {
            session.run(Case { fused, ..shape }, true, &mut paired)?;
        }
        if paired.is_some() {
            return Err("unmatched activation comparison".into());
        }
    }
    session.dag.close()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activation_arms_require_verified_coefficients() {
        assert_eq!(cases().count(), 56);
        assert_eq!(controls().count(), 6);
        audit(None).unwrap();
        for c in cases() {
            let layout = Layout::new(c);
            assert!(layout.bytes as u64 <= HBM);
            c.with_kernels(|kernels| {
                assert!(kernels[0].small_vlm() && kernels[0].needs_h6());
                Ok(())
            })
            .unwrap();
        }
    }
}
