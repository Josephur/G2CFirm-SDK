// SPDX-License-Identifier: MIT OR Apache-2.0
//! Paired stock scheduler trials, including guarded output and accounting.
use super::*;
use std::time::{Duration, Instant};

const WARM: usize = 4;
const TIMED: usize = 63;

pub(super) struct Comparison {
    pub labels: [&'static str; 2],
    pub rows: ResidentBuffer,
    pub pitch: usize,
    pub workers: [usize; 2],
    pub mme_wds: u32,
    pub timed: bool,
    pub reverse: bool,
}

impl Comparison {
    pub fn run(
        &self,
        s: &mut DagSession,
        plans: &[PreparedDag; 2],
        trial: impl Fn(usize) -> (Vec<u8>, Vec<u8>),
    ) -> Result<()> {
        self.run_with_samples(s, plans, trial, |_, _, _| {})
    }

    pub fn run_with_samples(
        &self,
        s: &mut DagSession,
        plans: &[PreparedDag; 2],
        trial: impl Fn(usize) -> (Vec<u8>, Vec<u8>),
        record: impl Fn(usize, [Duration; 2], [Duration; 2]),
    ) -> Result<()> {
        let mut host = [Vec::new(), Vec::new()];
        let mut drain = [Vec::new(), Vec::new()];
        let mut wins = 0;
        let trials = if self.timed { WARM + TIMED } else { 2 };
        for step in 0..trials + 2 {
            let (input, reference) = trial(step);
            for arm in [0, 1].map(|a| a ^ (step % 2) ^ usize::from(self.reverse)) {
                let p = &plans[arm];
                s.upload(self.rows, &input)?;
                let before = s.completions();
                let r = if step == trials {
                    let profile = s.run_sequence_traced(&[p])?;
                    let run = &profile.runs[0];
                    run.device.ok_or("missing stock markers")?;
                    run.report
                } else if step == trials + 1 {
                    let queues = s.run_sequence_queues(&[p])?;
                    if queues.workers.len() != self.workers[arm] {
                        return Err("missing stock worker markers".into());
                    }
                    if plans[1].independent_pairs() != 0 {
                        check_pairs(&queues, p)?;
                    }
                    queues.profile.runs[0].report
                } else {
                    let start = Instant::now();
                    let r = s.run(p)?;
                    let elapsed = start.elapsed();
                    if step >= WARM {
                        host[arm].push(elapsed);
                        drain[arm].push(r.submit_to_drain);
                    }
                    r
                };
                let tx = u64::from(step >= trials);
                if s.completions()
                    != [
                        before[0] + u64::from(p.increments()),
                        before[1] + tx,
                        before[2] + 2 * tx,
                    ]
                    || r.compute_increments != p.increments()
                    || r.sobs[..2] != p.counters()
                    || (r.mme_passthrough, r.mme_patched, r.mme_skipped) != (self.mme_wds, 0, 0)
                {
                    return Err(format!("stock accounting {r:?}").into());
                }
                let got = s.download(self.rows)?;
                if got.len() != reference.len() {
                    return Err("stock comparison length mismatch".into());
                }
                if let Some(i) = got.iter().zip(&reference).position(|(a, b)| a != b) {
                    return Err(format!(
                        "{} row={} offset={}, got {} expected {}",
                        self.labels[arm],
                        i / self.pitch,
                        i % self.pitch,
                        got[i],
                        reference[i]
                    )
                    .into());
                }
            }
            if (WARM..trials).contains(&step) && host[1].last() < host[0].last() {
                wins += 1;
            }
        }
        if self.timed {
            // Record pairs in trial order, after all the timed calls and
            // correctness checks. Distribution reporting sorts each arm.
            for i in 0..TIMED {
                record(i, [host[0][i], host[1][i]], [drain[0][i], drain[1][i]]);
            }
            for ((label, wall), active) in self.labels.into_iter().zip(host).zip(drain) {
                compute::report_distribution(&format!("{label} host"), wall);
                compute::report_distribution(&format!("{label} submit-to-drain"), active);
            }
            println!("PASS {wins}/{TIMED} {} host wins", self.labels[1]);
        }
        Ok(())
    }
}

// This sweep contains only independent work pairs, no fused chains.
fn check_pairs(queues: &QueueProfile, p: &PreparedDag) -> Result<()> {
    use crate::trace::Engine;
    let mut pairs = 0;
    for slots in queues.workers.chunk_by(|a, b| a.dispatch == b.dispatch) {
        let mut ranks = [0, 0];
        for w in slots {
            let count = &mut ranks[w.interval.engine as usize];
            if *count != w.rank {
                return Err("discontinuous worker ranks".into());
            }
            *count += 1;
        }
        match ranks {
            [2, 24] => pairs += 1,
            [2, 0] | [0, 24] => (),
            _ => return Err("incomplete worker set".into()),
        }
    }
    if pairs != p.independent_pairs() {
        return Err("independent dispatch trace mismatch".into());
    }
    let c = &queues.coverage;
    println!(
        "QMAN pairs={pairs} workers={} ticks span={} MME={} TPC={} both={} uncovered={}",
        queues.workers.len(),
        c.span_ticks,
        c.union_ticks(Engine::Mme),
        c.union_ticks(Engine::Tpc),
        c.ticks[Engine::Mme.mask() | Engine::Tpc.mask()],
        c.ticks[0]
    );
    Ok(())
}
