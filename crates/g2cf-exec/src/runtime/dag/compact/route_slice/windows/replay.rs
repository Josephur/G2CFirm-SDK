// SPDX-License-Identifier: MIT OR Apache-2.0
//! Matched coverage comparison on the original 800-node window fixture.
use super::*;
use crate::trace::{self, Engine};
pub(super) mod audit;

// Complete permutations balance both the position and the preceding arm.
const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
    [1, 0, 2],
    [0, 2, 1],
];
const WARM: usize = ORDERS.len();
const ROUNDS: usize = ORDERS.len() * 4;

pub(super) fn compare(
    s: &mut DagSession,
    data: &Data<'_>,
    sets: &[Vec<PreparedDag>],
    initial: &[u8],
    reverse: bool,
) -> Result<()> {
    println!("QUEUE arms=[plain, fresh, resident] reverse={reverse} samples={ROUNDS}");
    for parallel in [reverse, !reverse] {
        s.set_parallel_mme_readback(parallel)?;
        println!("QUEUE parallel_mme_readback={parallel}");
        compare_tables(s, data, sets, initial, reverse)?;
    }
    s.set_parallel_mme_readback(false)
}

fn compare_tables(
    s: &mut DagSession,
    data: &Data<'_>,
    sets: &[Vec<PreparedDag>],
    initial: &[u8],
    reverse: bool,
) -> Result<()> {
    for plans in sets {
        let seq: Vec<_> = plans.iter().collect();
        let free = s.free_command_pages();
        let credits = s.completions();
        let start = Instant::now();
        let mut plan = s.prepare_queue_trace(&seq)?;
        let setup = start.elapsed();
        let pages = plan.command_pages();
        let fresh: usize = seq.iter().map(|p| p.queue_trace_pages()).sum();
        if fresh != 1160
            || pages >= fresh
            || pages
                != seq
                    .iter()
                    .map(|p| p.resident_queue_trace_pages())
                    .sum::<usize>()
            || s.free_command_pages() + pages != free
            || delta(s.completions(), credits) != [0, 1, 1]
        {
            return Err("resident marker staging or page count mismatch".into());
        }
        println!(
            "QUEUE tables={} fresh_pages={fresh} resident_pages={pages}",
            seq.len()
        );
        let mut stats = Comparison::default();
        for step in 0..WARM + ROUNDS {
            let input = source(step as u32);
            let mut order = ORDERS[step % ORDERS.len()];
            if reverse {
                order.reverse();
            }
            for arm in order {
                // Every arm starts with exactly the same fresh input and
                // poisoned outputs, including reset of the bypass words.
                s.upload(data.writer.routes, initial)?;
                s.upload(data.writer.source, &encode_slots(&input))?;
                for buf in [data.stock, data.aux.routes, data.out] {
                    s.upload(buf, &vec![POISON; buf.bytes() as usize])?;
                }
                stats.run(s, &seq, &mut plan, arm, step >= WARM)?;
                data.check(s, &input, STAGES)?;
            }
        }
        stats.report(seq.len(), setup)?;
        s.release_queue_trace(plan)?;
        if s.free_command_pages() != free {
            return Err("resident trace pages not released".into());
        }
    }
    Ok(())
}

#[derive(Default)]
struct Comparison {
    outer: [Vec<Duration>; 3],
    checked: [Vec<Duration>; 3],
    encoding: [Vec<Duration>; 2],
    drained: [Vec<Duration>; 3],
    readback: [Vec<Duration>; 2],
    identities: Vec<(usize, usize, Engine, u32)>,
    qman: Vec<(Instant, u64)>,
    driver: Vec<(u64, u64)>,
    margins: Vec<[u64; 2]>,
    analysis: [Vec<Duration>; 2],
    ticks: Vec<[u64; 5]>,
}

impl Comparison {
    fn run(
        &mut self,
        s: &mut DagSession,
        seq: &[&PreparedDag],
        plan: &mut PreparedQueueTrace<'_>,
        arm: usize,
        measure: bool,
    ) -> Result<()> {
        let size = STAGES / seq.len();
        let first_wds = (0..size).map(|i| prefix(i) + 16).sum::<usize>() as u32;
        let cursor = s.mme_counters()?.ok_or("missing MME")?[0].wd_seq;
        let reset = !cursor.is_multiple_of(first_wds);
        let before = s.completions();
        let start = Instant::now();
        let (reports, outer, checked) = if arm == 0 {
            let reports = s.run_sequence(seq)?;
            let wall = start.elapsed();
            (reports, wall, wall)
        } else {
            let (q, bracket) =
                if arm == 1 {
                    (s.run_sequence_queues(seq)?, None)
                } else {
                    let cap =
                        if measure {
                            s.run_prepared_queues(plan)?
                        } else {
                            // Verify multi-program attribution and raw row export on
                            // warmups only. Keep the measured resident arm unchanged.
                            let a = s.run_attributed_queues(plan)?;
                            if a.gaps.iter().filter(|g|
                        g.boundary == crate::runtime::dag::attribution::Boundary::BetweenPrograms
                    ).count() != seq.len()-1 {
                        return Err("missing queue program handoff".into())
                    }
                            a.write_workers_tsv(std::io::sink())?;
                            a.capture
                        };
                    (cap.queues, Some((cap.device_ticks, cap.host_ns)))
                };
            let wall = start.elapsed();
            self.verify(&q, bracket, measure)?;
            if measure {
                self.encoding[arm - 1].push(q.profile.runs.iter().map(|r| r.host.encoding).sum());
                self.readback[arm - 1]
                    .push(q.profile.runs.iter().map(|r| r.host.mme_readback).sum());
            }
            let reports = q.profile.runs.iter().map(|r| r.report).collect();
            (reports, wall, q.profile.wall)
        };
        let mut compute = 0u64;
        for (i, (r, p)) in reports.iter().zip(seq).enumerate() {
            let stock = (i * size..(i + 1) * size).map(prefix).sum::<usize>() as u32;
            if r.sobs[..2] != p.counters()
                || r.compute_increments != p.increments() + u32::from(i == 0 && reset)
                || (r.mme_patched, r.mme_skipped, r.mme_passthrough) != (16 * size as u32, 0, stock)
            {
                return Err(format!("trace arm {arm} program {i} counter mismatch {r:?}").into());
            }
            compute += u64::from(r.compute_increments);
        }
        let [tx, rx] = [[0, 0], [1, 2], [0, 1]][arm];
        if reports.len() != seq.len() || delta(s.completions(), before) != [compute, tx, rx] {
            return Err("trace compute or transfer credit mismatch".into());
        }
        if measure {
            self.outer[arm].push(outer);
            self.checked[arm].push(checked);
            self.drained[arm].push(reports.iter().map(|r| r.submit_to_drain).sum());
        }
        Ok(())
    }

    fn verify(
        &mut self,
        q: &QueueProfile,
        bracket: Option<([u64; 2], [u64; 2])>,
        measure: bool,
    ) -> Result<()> {
        audit::check(q)?;
        let ids: Vec<_> = q
            .workers
            .iter()
            .map(|w| (w.program, w.dispatch, w.interval.engine, w.rank))
            .collect();
        if self.identities.is_empty() {
            self.identities = ids.clone();
        }
        if ids != self.identities || ids.len() != 9520 {
            return Err("worker identity or rank coverage changed".into());
        }
        let Some(([before, after], [host, _])) = bracket else {
            return Ok(());
        };
        // Outside both timers, compare with a complete endpoint sweep of
        // these exact samples. Compare all 16 bins and every gap boundary.
        let full = || -> Result<_> {
            let start = Instant::now();
            let raw = trace::analyze(&q.workers.iter().map(|w| w.interval).collect::<Vec<_>>())?;
            Ok((raw, start.elapsed()))
        };
        let bounded = || -> Result<_> {
            let start = Instant::now();
            let short =
                trace::analyze_bounded(before, after, q.workers.iter().map(|w| w.interval))?;
            Ok((short, start.elapsed()))
        };
        let ((raw, full), (short, reduced)) = if self.qman.len().is_multiple_of(2) {
            (full()?, bounded()?)
        } else {
            let brief = bounded()?;
            (full()?, brief)
        };
        let c = &q.coverage;
        if raw != *c || short != *c {
            return Err("worker coverage differs from reference sweep".into());
        }
        if measure {
            self.qman.push((q.profile.started, c.origin));
            self.driver.push((host, before));
            self.margins.push([
                c.origin.wrapping_sub(before),
                after.wrapping_sub(c.origin.wrapping_add(c.span_ticks)),
            ]);
            self.analysis[0].push(full);
            self.analysis[1].push(reduced);
            self.ticks.push([
                c.span_ticks,
                c.union_ticks(Engine::Mme),
                c.union_ticks(Engine::Tpc),
                c.ticks[3],
                c.ticks[0],
            ]);
        }
        Ok(())
    }

    fn report(&mut self, tables: usize, setup: Duration) -> Result<()> {
        if self.outer.iter().any(|v| v.len() != ROUNDS) || self.qman.len() != ROUNDS {
            return Err("incomplete trace comparison".into());
        }
        let rate = |lo, hi, elapsed| -> Result<f64> {
            let hz = trace::calibrate(lo, hi, elapsed)?;
            if elapsed < Duration::from_millis(50) || !(49_500_000..=50_500_000).contains(&hz) {
                return Err(format!("invalid trace clock {hz} Hz over {elapsed:?}").into());
            }
            Ok(hz as f64 / 1e6)
        };
        let (t0, q0) = self.qman[0];
        let (tn, qn) = self.qman[ROUNDS - 1];
        let (h0, d0) = self.driver[0];
        let (hn, dn) = self.driver[ROUNDS - 1];
        let qman = rate(q0, qn, tn.duration_since(t0))?;
        let psoc = rate(
            d0,
            dn,
            Duration::from_nanos(hn.checked_sub(h0).ok_or("driver clock reversal")?),
        )?;
        let wins = self.outer[2]
            .iter()
            .zip(&self.outer[1])
            .filter(|(a, b)| a < b)
            .count();
        let margins: [u64; 2] =
            std::array::from_fn(|i| self.margins.iter().map(|r| r[i]).min().unwrap());
        let stats = self.outer.each_mut().map(|a| percentiles(a));
        let outer = stats.map(|r| r.0);
        let p95 = stats.map(|r| r.1);
        let checked = self.checked.each_mut().map(|a| percentiles(a).0);
        let extra = [1, 2].map(|i| outer[i] - outer[0]);
        let checked_extra = [1, 2].map(|i| checked[i] - checked[0]);
        let analysis = self.analysis.each_mut().map(|a| percentiles(a).0);
        let encoding = self.encoding.each_mut().map(|a| percentiles(a).0);
        let readback = self.readback.each_mut().map(|a| percentiles(a).0);
        let drained = self.drained.each_mut().map(|a| percentiles(a).0);
        let metrics: [f64; 5] = std::array::from_fn(|i| {
            self.ticks.sort_unstable_by_key(|r| r[i]);
            (self.ticks[ROUNDS / 2 - 1][i] + self.ticks[ROUNDS / 2][i]) as f64 / 100.
        });
        println!(
            "QUEUE tables={tables} submit_to_drain_us={drained:.3?} encoding_us={encoding:.3?} mme_readback_us={readback:.3?}"
        );
        println!(
            "QUEUE tables={tables} qman_MHz={qman:.6} psoc_MHz={psoc:.6} wins={wins}/{ROUNDS} setup_us={:.3} outer_us={outer:.3?} checked_us={checked:.3?} analysis_us={analysis:.3?}",
            setup.as_secs_f64() * 1e6
        );
        println!(
            "QUEUE tables={tables} outer_p95_us={p95:.3?} extra_us={extra:.3?} checked_extra_us={checked_extra:.3?} min_margin_ticks={margins:?}"
        );
        println!(
            "QUEUE tables={tables} MME=880 TPC=8640 queue_us [span, MME, TPC, both, uncovered]={metrics:.3?}"
        );
        Ok(())
    }
}
