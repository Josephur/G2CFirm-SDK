// SPDX-License-Identifier: MIT OR Apache-2.0
//! Matched live qualification. Setup, unmarked run, and the complete arm
//! (upload through checked readback) have distinct host timers.
use super::*;
use std::time::{Duration, Instant};

const WARM: usize = 4;
// Each stock arm runs first the same number of times.
const TIMED: usize = 64;

pub(super) struct Benchmark {
    pub independent: bool,
    pub reverse: bool,
    pub timed: bool,
    pub workers: usize,
    pub stock: u32,
    pub routed: u32,
}

pub(super) fn compare_rows(
    s: &mut DagSession,
    rows: ResidentBuffer,
    pitch: usize,
    bench: Benchmark,
    bind: impl Fn(&DagBinder<'_>) -> Result<Vec<Node>>,
    input: impl Fn(usize) -> (Vec<u8>, Vec<u8>),
) -> Result<()> {
    bench.compare(
        s,
        bind,
        input,
        |s, (poisoned, _)| s.upload_range(rows, 0, poisoned),
        |s, (_, expected)| {
            let got = s.download_range(rows, 0, expected.len() as u64)?;
            if got.len() != expected.len() {
                return Err("stock readback length mismatch".into());
            }
            if got != *expected {
                let i = got.iter().zip(expected).position(|(a, b)| a != b).unwrap();
                return Err(format!(
                    "guarded result row={} offset={} got={} expected={}",
                    i / pitch,
                    i % pitch,
                    got[i],
                    expected[i]
                )
                .into());
            }
            Ok(())
        },
    )
}

impl Benchmark {
    pub(super) fn compare<T>(
        &self,
        s: &mut DagSession,
        bind: impl Fn(&DagBinder<'_>) -> Result<Vec<Node>>,
        input: impl Fn(usize) -> T,
        stage: impl Fn(&mut DagSession, &T) -> Result<()>,
        verify: impl Fn(&mut DagSession, &T) -> Result<()>,
    ) -> Result<()> {
        let before = s.free_command_pages();
        let mut prepare = |fast: bool| -> Result<PreparedDag> {
            let start = Instant::now();
            let p = if fast {
                s.prepare_fast_sync(&bind)?
            } else if self.independent {
                s.prepare_independent(&bind)?
            } else {
                s.prepare_tpc_trains(&bind)?
            };
            let elapsed = start.elapsed();
            println!(
                "fast={fast} prepare={elapsed:?} CG={:?} SOB={:?} pages={} chains={} pairs={} trains={:?}",
                p.window_increments(),
                p.counters(),
                p.command_pages(),
                p.fused_chains(),
                p.independent_pairs(),
                p.tpc_train_lengths()
            );
            Ok(p)
        };
        let mut plans = [prepare(self.reverse)?, prepare(!self.reverse)?];
        if self.reverse {
            plans.swap(0, 1);
        }
        let [a, b] = &plans;
        let compact = self.routed != 0;
        if a.compact_records() != b.compact_records()
            || a.fused_chains() != b.fused_chains()
            || a.independent_pairs() != b.independent_pairs()
            || a.tpc_train_lengths() != b.tpc_train_lengths()
            || a.uses_compact_mme() != compact
            || b.increments() > a.increments()
        {
            return Err("unexpected fast synchronization schedule".into());
        }
        let mut samples: [[Vec<Duration>; 3]; 2] = Default::default();
        let reports = plans.each_ref().map(|p| {
            if compact {
                p.window_increments().len() as u64
            } else {
                0
            }
        });
        let end = if self.timed { WARM + TIMED } else { 2 };
        let mut reset = if compact {
            let pair = s.mme_counters()?.ok_or("missing MME counters")?;
            if pair[0].wd_seq != pair[1].wd_seq {
                return Err("divergent initial MME cursors".into());
            }
            !pair[0].wd_seq.is_multiple_of(self.stock + self.routed)
        } else {
            false
        };
        for step in 0..end + 2 {
            // Reversing the stock order on each pair balances drift. Each
            // Compact call must switch tables, so reverse on a fresh lease.
            let first = usize::from(self.reverse) ^ if compact { 0 } else { step % 2 };
            for arm in [first, 1 - first] {
                let mut check = || -> Result<()> {
                    let p = &plans[arm];
                    // Generate the same deterministic input independently so
                    // one arm never inherits the other's hot host buffers.
                    let data = input(step);
                    let total = Instant::now();
                    stage(s, &data)?;
                    let counts = s.completions();
                    let start = Instant::now();
                    let r = if step == end {
                        let run = s.run_sequence_traced(&[p])?.runs[0];
                        run.device.ok_or("missing boundary samples")?;
                        run.report
                    } else if step == end + 1 {
                        let trace = s.run_sequence_queues(&[p])?;
                        if trace.workers.len() != self.workers {
                            return Err("unexpected worker coverage".into());
                        }
                        trace.profile.runs[0].report
                    } else {
                        s.run(p)?
                    };
                    let wall = start.elapsed();
                    let marked = u64::from(step >= end);
                    let expected = p.increments() + u32::from(reset);
                    if r.compute_increments != expected
                        || r.sobs[..2] != p.counters()
                        || r.sobs[2..] != [0; 6]
                        || (r.mme_patched, r.mme_skipped, r.mme_passthrough)
                            != (self.routed, 0, self.stock)
                        || s.completions()
                            != [
                                counts[0] + u64::from(expected),
                                counts[1] + marked,
                                counts[2] + 2 * marked + reports[arm],
                            ]
                    {
                        return Err(format!("fast synchronization accounting {r:?}").into());
                    }
                    reset = false;
                    verify(s, &data)?;
                    let elapsed = total.elapsed();
                    if (WARM..end).contains(&step) {
                        let [host, drain, full] = &mut samples[arm];
                        host.push(wall);
                        drain.push(r.submit_to_drain);
                        full.push(elapsed);
                    }
                    Ok(())
                };
                let label = if arm == 1 { "fast" } else { "control" };
                check().map_err(|e| format!("arm={label} step={step} {e}"))?;
            }
        }
        for p in plans {
            s.verify_program(&p)?;
            s.release(p)?;
        }
        if s.free_command_pages() != before {
            return Err("command pages not reclaimed".into());
        }
        if self.timed {
            let [control, fast] = samples;
            for ((metric, a), b) in ["run", "drain", "full"].into_iter().zip(control).zip(fast) {
                let wins = a.iter().zip(&b).filter(|(x, y)| y < x).count();
                compute::report_distribution(&format!("control {metric}"), a);
                compute::report_distribution(&format!("fast {metric}"), b);
                println!("{metric} fast wins {wins}/{TIMED}");
            }
        }
        Ok(())
    }
}
