// SPDX-License-Identifier: MIT OR Apache-2.0
//! Same inputs, output guards and timed boundary for each placement.
//! Include the first fill in every series. Exercise refresh separately.
use super::*;
use g2cf_exec::runtime::dag::{PrefetchSession, PreparedDag, SequenceProfile, WeightPlacement};
use std::time::{Duration, Instant};

enum Runner<'a> {
    Direct(&'a mut DagSession, &'a PreparedDag),
    Staged(PrefetchSession<'a>),
}

impl Runner<'_> {
    fn upload(&mut self, dst: ResidentBuffer, data: &[u8]) -> Result<()> {
        match self {
            Self::Direct(s, _) => s.upload(dst, data),
            Self::Staged(s) => s.upload(dst, data),
        }
    }

    fn check(&mut self, buf: ResidentBuffer, data: &[u8], name: &str) -> Result<()> {
        match self {
            Self::Direct(s, _) => check(s, buf, data, name),
            Self::Staged(s) => {
                let got = s.download(buf)?;
                if got != data {
                    let at = got.iter().zip(data).position(|(x, y)| x != y);
                    return Err(format!("incorrect {name}, first differing byte {at:?}").into());
                }
                Ok(())
            }
        }
    }

    fn completions(&self) -> [u64; 3] {
        match self {
            Self::Direct(s, _) => s.completions(),
            Self::Staged(s) => s.completions(),
        }
    }

    fn profile(&mut self, copies: usize) -> Result<SequenceProfile> {
        match self {
            Self::Direct(s, p) => s.run_sequence_profiled(&[p]),
            Self::Staged(s) => {
                if (copies != 0) != s.needs_fill() || copies != s.pending_copies() {
                    return Err("unexpected residency transition".into());
                }
                s.run_profiled()
            }
        }
    }
}

struct Series<'a> {
    d: &'a Data,
    weights: &'a [Vec<u8>; 2],
    poison: &'a [u8],
    arm: &'static str,
    epoch: usize,
}

impl Series<'_> {
    fn step(
        &self,
        runner: &mut Runner<'_>,
        step: usize,
        copies: usize,
        reversed: [bool; 2],
    ) -> Result<u128> {
        let fill = copies != 0;
        let d = self.d;
        let input = self.epoch * 17 + step;
        let x = [inputs(0, input, 0, false), inputs(1, input, 0, false)];
        let y = inputs(1, input, 2, false);
        let c = [
            inputs(0, input, 0, reversed[0]),
            inputs(1, input, 2, reversed[1]),
        ];
        for (i, data) in x.iter().enumerate() {
            runner.upload(d.x[i], data)?;
            runner.upload(d.c[i], &guarded(C))?;
        }
        runner.upload(d.y, &guarded(A))?;
        let before = runner.completions();
        let begin = Instant::now();
        let profile = runner.profile(copies)?;
        let wall = begin.elapsed().as_nanos();
        let r = profile.runs[0].report;
        let after = runner.completions();
        let delta: [u64; 3] = std::array::from_fn(|i| after[i] - before[i]);
        let (cg, targets) =
            if fill && matches!(self.arm, "overlap" | "background" | "edit" | "stable") {
                (1, [0, 0, 5])
            } else if fill && matches!(self.arm, "refill" | "reuse" | "refresh") {
                (6, [4, 24, 10])
            } else if self.arm == "independent" {
                (3, [0, 24, 0])
            } else {
                (1, [0; 3])
            };
        if r.compute_increments != cg
            || delta != [u64::from(cg), 0, 0]
            || r.sobs != [targets[0], targets[1], targets[2], 0, 0, 0, 0, 0]
            || (r.mme_patched, r.mme_skipped, r.mme_passthrough) != (0, 0, 2)
        {
            return Err(format!("unexpected {} progress {r:?} delta={delta:?}", self.arm).into());
        }
        runner.check(d.y, &y, "TPC")?;
        for i in 0..2 {
            runner.check(d.x[i], &x[i], "input")?;
            runner.check(d.c[i], &c[i], "MME")?;
            let expect = match runner {
                Runner::Direct(..) => self.poison,
                Runner::Staged(_) if self.arm == "bypass" => self.poison,
                Runner::Staged(_) if self.arm == "stable" && i == 1 => self.poison,
                Runner::Staged(_) => &self.weights[usize::from(reversed[i])],
            };
            runner.check(d.banks[i], expect, "SRAM")?;
        }
        println!(
            "PASS arm={} epoch={} step={step} fill={fill} copies={copies} cg={cg} wall_ns={wall} drain_ns={} preflight_ns={} clear_ns={} exact guards",
            self.arm,
            self.epoch,
            r.submit_to_drain.as_nanos(),
            profile.runs[0].host.preflight.as_nanos(),
            profile.runs[0].host.clear_readback.as_nanos()
        );
        Ok(wall)
    }

    fn refresh(&self, runner: &mut Runner<'_>) -> Result<()> {
        // Change the meaning of the first product, then corrupt one line
        // at the very end of the second SRAM bank. Both force a fresh copy.
        let refresh = if self.arm == "select" { 1 } else { 2 };
        runner.upload(self.d.w[0], &self.weights[1])?;
        self.step(runner, 0, refresh, [true, true])?;
        self.step(runner, 1, 0, [true, true])?;
        let Runner::Staged(s) = runner else {
            return Err("expected staged runner".into());
        };
        s.upload_range(self.d.banks[1], (PAD + B - 128) as u64, &[GUARD; 128])?;
        self.step(runner, 2, refresh, [true, true])?;
        let Runner::Staged(s) = runner else {
            return Err("expected staged runner".into());
        };
        s.upload_range(self.d.banks[1], (PAD + B) as u64, &[GUARD; 128])?;
        self.step(runner, 3, 0, [true, true])?;
        runner.upload(self.d.w[0], &self.weights[0])?;
        self.step(runner, 4, refresh, [false, true])?;
        // Dirty both endpoints independently before a single submission.
        runner.upload(self.d.banks[0], self.poison)?;
        runner.upload(self.d.w[1], &self.weights[0])?;
        self.step(runner, 5, 2, [false, false])?;
        runner.upload(self.d.w[1], &self.weights[1])?;
        self.step(runner, 6, refresh, [false, true])?;
        Ok(())
    }
}

pub(crate) fn run(
    path: &str,
    strict: bool,
    spin: bool,
    reverse: bool,
    selective: bool,
) -> Result<()> {
    let text = std::fs::read(path)?;
    let kernel = BF16_ADD.authenticate(Kernel::binary(&text)?)?;
    let mut s = DagSession::open(DagConfig::default())?;
    s.set_selective_clear(selective)?;
    s.set_verified_idle_reuse(!strict)?;
    if spin {
        s.set_completion_spin_limit(Duration::from_micros(100))?;
    }
    let code = s.stage_kernel(&kernel)?;
    let free = s.free_command_pages();
    let w = [weights(0), weights(1)];
    let poison = guarded(B);
    let d = Data::new(&mut s, Mode::Stock, &w, poison.len() as u64, None)?;
    let independent = s.prepare_independent(|b| d.graphs(b, code, &kernel, 3))?;
    let direct = s.prepare_pipelined_short(|b| d.graphs(b, code, &kernel, 3))?;
    let plan = s.prepare_prefetched(|b| d.graphs(b, code, &kernel, 2))?;
    let banked = s.prepare_banked_prefetch(|b| d.graphs(b, code, &kernel, 2))?;
    s.verify_prefetched(&banked)?;
    let pairs = [
        [body(d.w[0])?, body(d.banks[0])?],
        [body(d.w[1])?, body(d.banks[1])?],
    ];
    let background = s.prepare_weight_prefetch(&pairs, |b| d.graphs(b, code, &kernel, 3))?;
    s.verify_prefetched(&background)?;
    let stable = s.prepare_weight_prefetch(&pairs[..1], |b| d.graphs(b, code, &kernel, 3))?;
    s.verify_prefetched(&stable)?;
    for p in [&independent, &direct] {
        println!(
            "HBM cg={} sobs={:?}+{}",
            p.increments(),
            p.counters(),
            p.edma_counter()
        );
        s.verify_program(p)?;
    }
    s.verify_prefetched(&plan)?;
    println!("RESIDENCY strict={strict} spin={spin} reverse={reverse}");
    let arms = [
        "independent",
        "direct",
        "refill",
        "reuse",
        "overlap",
        "background",
        "fresh",
        "banked",
        "changing",
        "rotate",
        "stable",
    ];
    let mut timings: [Vec<u128>; 5] = std::array::from_fn(|_| Vec::new());
    for epoch in 0..=8 {
        for slot in 0..arms.len() {
            let arm =
                arms[(epoch + if reverse { arms.len() - 1 - slot } else { slot }) % arms.len()];
            for buf in d.banks {
                s.upload(buf, &poison)?;
            }
            let series = Series {
                d: &d,
                weights: &w,
                poison: &poison,
                arm,
                epoch,
            };
            let mut runner = match arm {
                "independent" => Runner::Direct(&mut s, &independent),
                "direct" | "changing" => Runner::Direct(&mut s, &direct),
                "banked" | "fresh" | "rotate" => Runner::Staged(s.prefetch(&banked)?),
                "stable" => Runner::Staged(s.prefetch(&stable)?),
                "overlap" | "background" => Runner::Staged(s.prefetch(&background)?),
                _ => Runner::Staged(s.prefetch(&plan)?),
            };
            let mut total = 0;
            for step in 0..17 {
                let always = matches!(arm, "refill" | "overlap" | "fresh");
                if always && step > 0 {
                    // Poison every line even on consecutive full refills.
                    for buf in d.banks {
                        runner.upload(buf, &poison)?;
                    }
                }
                let mut reversed = [false, true];
                if matches!(arm, "changing" | "rotate" | "stable") {
                    // Both controls get identical changing HBM weights.
                    // An odd number of steps restores the original input.
                    reversed[1] = step % 2 == 0;
                    runner.upload(d.w[1], &w[usize::from(reversed[1])])?;
                }
                let copies = match arm {
                    "independent" | "direct" | "changing" => 0,
                    "stable" => usize::from(step == 0),
                    _ if always || step == 0 => 2,
                    "rotate" => 1,
                    _ => 0,
                };
                let wall = series.step(&mut runner, step, copies, reversed)?;
                total += wall;
                if epoch != 0 {
                    match arm {
                        "direct" => timings[0].push(wall),
                        "background" => timings[1 + usize::from(step > 0)].push(wall),
                        "stable" => timings[3 + usize::from(step > 0)].push(wall),
                        _ => {}
                    }
                }
                if matches!(step, 0 | 1 | 3 | 7 | 15 | 16) {
                    println!(
                        "SERIES arm={arm} epoch={epoch} steps={} total_ns={total}",
                        step + 1
                    );
                }
            }
            if matches!(arm, "reuse" | "background" | "banked") && epoch == 8 {
                Series {
                    arm: match arm {
                        "reuse" => "refresh",
                        "banked" => "select",
                        _ => "edit",
                    },
                    ..series
                }
                .refresh(&mut runner)?;
            }
        }
    }
    for (buf, weights) in d.w.into_iter().zip(&w) {
        check(&mut s, buf, weights, "HBM weights")?;
    }
    s.verify_prefetched(&plan)?;
    s.release_prefetched(plan)?;
    s.verify_prefetched(&banked)?;
    s.release_prefetched(banked)?;
    s.verify_prefetched(&background)?;
    s.release_prefetched(background)?;
    s.verify_prefetched(&stable)?;
    s.release_prefetched(stable)?;
    for p in [independent, direct] {
        s.verify_program(&p)?;
        s.release(p)?;
    }
    // Make the choice on measured wall times from the same wait policy,
    // then check it with fresh inputs. One-off inputs, full reuse, and
    // changes to W1 exercise different forecasts. A forecast is never a
    // substitute for an actual dirty check.
    let [hbm, fill, resident, first, warm] = timings.map(|mut t| {
        t.sort_unstable();
        Duration::from_nanos(((t[(t.len() - 1) / 2] + t[t.len() / 2]) / 2) as u64)
    });
    for (calls, changes) in [(1, false), (17, false), (17, true)] {
        let choices = [
            WeightPlacement {
                bindings: &pairs,
                fill,
                resident,
                fills: if changes { calls } else { 1 },
            },
            WeightPlacement {
                bindings: &pairs[..1],
                fill: first,
                resident: warm,
                fills: 1,
            },
        ];
        let p =
            s.prepare_weight_placement(hbm, calls, &choices, |b| d.graphs(b, code, &kernel, 3))?;
        s.verify_prefetched(&p)?;
        for bank in d.banks {
            s.upload(bank, &poison)?;
        }
        let count = p.bindings().len();
        let arm = match count {
            0 => "bypass",
            1 => "stable",
            2 => "background",
            _ => return Err("unexpected placement".into()),
        };
        let series = Series {
            d: &d,
            weights: &w,
            poison: &poison,
            arm,
            epoch: 9,
        };
        let mut runner = Runner::Staged(s.prefetch(&p)?);
        let mut total = 0;
        for step in 0..calls as usize {
            let reverse = !changes || step % 2 == 0;
            if changes {
                runner.upload(d.w[1], &w[usize::from(reverse)])?;
            }
            let copies = if step == 0 || (changes && count == 2) {
                count
            } else {
                0
            };
            total += series.step(&mut runner, step, copies, [false, reverse])?;
        }
        println!(
            "PLACEMENT calls={calls} changes={changes} banks={count} total_ns={total} calibration={hbm:?}/{fill:?}/{resident:?}/{first:?}/{warm:?}"
        );
        s.verify_prefetched(&p)?;
        s.release_prefetched(p)?;
    }
    if free != s.free_command_pages() {
        return Err("command page leak".into());
    }
    s.close()?;
    println!(
        "PASS residency first fill, forced refill, refresh, guards, source, exact progress, command pages and teardown"
    );
    Ok(())
}
