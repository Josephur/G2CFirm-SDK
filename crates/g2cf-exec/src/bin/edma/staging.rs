// SPDX-License-Identifier: MIT OR Apache-2.0
//! Compare direct, two-bank and second-weight-only placement with a fresh
//! fill on every invocation. With --after, compare two placements of the
//! first SRAM reader instead. Rebuild only the winner and check new inputs.
use super::*;
use g2cf_exec::runtime::dag::{PreparedDag, WeightSchedule, WeightStaging};
use std::time::Duration;

const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
    [1, 0, 2],
    [0, 2, 1],
];
const WARM: usize = ORDERS.len();
const ROUNDS: usize = 5 * ORDERS.len();
fn check_uses(uses: usize, after: Option<usize>) -> Result<()> {
    if !(1..=63).contains(&uses) {
        return Err("expected 1 to 63 uses of the second weight".into());
    }
    if after.is_some_and(|count| count == 0 || count >= uses) {
        return Err("expected at least one direct and one staged use".into());
    }
    Ok(())
}

fn order(step: usize, reverse: bool) -> [usize; 3] {
    let i = step % ORDERS.len();
    ORDERS[if reverse { ORDERS.len() - 1 - i } else { i }]
}

fn median(mut times: [Duration; ROUNDS]) -> Duration {
    times.sort_unstable();
    let hi = ROUNDS / 2;
    times[hi - 1] + (times[hi] - times[hi - 1]) / 2
}

// A policy of this example, independent of the SDK timing comparison.
// Require a lower median AND at least two thirds of paired wins over HBM.
fn wins(direct: &[Duration; ROUNDS], times: &[Duration; ROUNDS]) -> usize {
    direct.iter().zip(times).filter(|(a, b)| b < a).count()
}

// Keep ties visible and preserve signed half-nanosecond medians.
fn paired(immediate: &[Duration; ROUNDS], delayed: &[Duration; ROUNDS]) -> (i128, usize, usize) {
    let mut gaps: [i128; ROUNDS] =
        std::array::from_fn(|i| immediate[i].as_nanos() as i128 - delayed[i].as_nanos() as i128);
    gaps.sort_unstable();
    (
        gaps[ROUNDS / 2 - 1] + gaps[ROUNDS / 2],
        gaps.iter().filter(|&&g| g > 0).count(),
        gaps.iter().filter(|&&g| g == 0).count(),
    )
}

fn hex(bytes: &[u8; 48]) -> String {
    use std::fmt::Write;
    let mut s = String::with_capacity(96);
    for b in bytes {
        write!(s, "{b:02x}").expect("writing to a string");
    }
    s
}

struct Trial {
    after: Option<usize>,
    data: Data,
    extra: Vec<[ResidentBuffer; 2]>,
    weights: [Vec<u8>; 2],
    poison: Vec<u8>,
}

impl Trial {
    fn labels(&self) -> [&'static str; 3] {
        if self.after.is_some() {
            ["direct", "delayed", "immediate"]
        } else {
            ["direct", "both", "second"]
        }
    }

    fn graph(
        &self,
        b: &DagBinder<'_>,
        code: StagedKernel,
        k: &Authenticated<'_>,
    ) -> Result<Vec<Node>> {
        // Same two products and independent add as the direct pipeline arm.
        let mut nodes = self.data.graphs(b, code, k, 3)?;
        for &[a, c] in &self.extra {
            nodes.push(Node {
                op: Operation::Gemm(Gemm::contiguous(
                    M,
                    K,
                    N,
                    Input::Bf16,
                    body(a)?.address(),
                    body(self.data.w[1])?.address(),
                    body(c)?.address(),
                )?),
                after: Vec::new(),
            });
        }
        Ok(nodes)
    }

    fn validate(&self, s: &mut DagSession, p: &PreparedDag, arm: usize) -> Result<()> {
        s.verify_program(p)?;
        let copies = match arm {
            0 => 0,
            1 if self.after.is_none() => 2,
            _ => 1,
        };
        let issues = p.edma_issues()?;
        let bytes: u64 = issues.iter().map(|x| u64::from(x.bytes)).sum();
        if p.increments() != 1
            || p.edma_workers() != if copies == 0 { 0 } else { 5 }
            || p.counters() != [0; 2]
            || p.edma_counters() != [0; 2]
            || p.three_way_dispatches() != usize::from(copies != 0)
            || issues.len() != 5 * copies
            || bytes != (B * copies) as u64
        {
            return Err("unexpected cold staging graph".into());
        }
        Ok(())
    }

    fn run(
        &self,
        s: &mut DagSession,
        p: &PreparedDag,
        step: usize,
        arm: usize,
        position: usize,
    ) -> Result<[Duration; 2]> {
        let d = &self.data;
        let empty = guarded(C);
        for i in 0..2 {
            s.upload(d.x[i], &inputs(i, step, 0, false))?;
            s.upload(d.c[i], &empty)?;
            s.upload(d.banks[i], &self.poison)?;
        }
        s.upload(d.y, &empty)?;
        for (i, &[a, c]) in self.extra.iter().enumerate() {
            s.upload(a, &inputs(i + 2, step, 0, false))?;
            s.upload(c, &empty)?;
        }
        let before = s.completions();
        let profile = s.run_sequence_profiled(&[p])?;
        let [run] = profile.runs.as_slice() else {
            return Err("expected one invocation".into());
        };
        let r = run.report;
        if r.compute_increments != 1
            || r.sobs != [0; 8]
            || (r.mme_patched, r.mme_skipped, r.mme_passthrough)
                != (0, 0, 2 + self.extra.len() as u32)
            || s.completions() != [before[0] + 1, before[1], before[2]]
        {
            return Err("staging receipts".into());
        }
        check(s, d.y, &inputs(1, step, 2, false), "add")?;
        for i in 0..2 {
            check(s, d.x[i], &inputs(i, step, 0, false), "input")?;
            check(s, d.c[i], &inputs(i, step, 2 * i, i == 1), "product")?;
            let copied = arm != 0 && (i == 1 || (arm == 1 && self.after.is_none()));
            let bank = if copied {
                &self.weights[i]
            } else {
                &self.poison
            };
            check(s, d.banks[i], bank, "scratch")?;
        }
        for (i, &[a, c]) in self.extra.iter().enumerate() {
            check(s, a, &inputs(i + 2, step, 0, false), "extra input")?;
            check(s, c, &inputs(i + 2, step, 0, true), "extra product")?;
        }
        println!(
            "STAGE step={step} position={position} arm={} wall_ns={} drain_ns={} preflight_ns={} submit_ns={} counters_ns={} clear_ns={} exact guards",
            self.labels()[arm],
            profile.wall.as_nanos(),
            r.submit_to_drain.as_nanos(),
            run.host.preflight.as_nanos(),
            run.host.submission.as_nanos(),
            run.host.counters.as_nanos(),
            run.host.clear_readback.as_nanos()
        );
        Ok([profile.wall, r.submit_to_drain])
    }

    fn compare(
        &self,
        s: &mut DagSession,
        code: StagedKernel,
        k: &Authenticated<'_>,
        reverse: bool,
    ) -> Result<()> {
        let d = &self.data;
        let free = s.free_command_pages();
        let pairs = [
            [body(d.w[0])?, body(d.banks[0])?],
            [body(d.w[1])?, body(d.banks[1])?],
        ];
        let bind = |b: &DagBinder<'_>| self.graph(b, code, k);
        let delayed = [self.after.unwrap_or_default()];
        let (first, counts) = match self.after {
            Some(_) => (&pairs[1..], &delayed[..]),
            None => (&pairs[..], &[0, 0][..]),
        };
        let plans = [
            s.prepare_long_pipeline(|b| b.stage_weights(bind(b)?, &[]))?,
            s.prepare_edma_pipeline(|b| {
                let nodes = b.stage_weights_after(bind(b)?, first, counts)?;
                if let Some(after) = self.after {
                    check_switch(&nodes, pairs[1], after, self.extra.len() + 1)?;
                }
                Ok(nodes)
            })?,
            s.prepare_edma_pipeline(|b| b.stage_weights(bind(b)?, &pairs[1..]))?,
        ];
        for (arm, p) in plans.iter().enumerate() {
            self.validate(s, p, arm)?;
        }
        let hashes = plans.each_ref().map(PreparedDag::command_sha384);
        if hashes[1] == hashes[2] || hashes[1..].contains(&hashes[0]) {
            return Err("calibration arms generated identical command pages".into());
        }
        let mut times = [[Duration::ZERO; ROUNDS]; 3];
        let mut drains = times;
        for step in 0..WARM + ROUNDS {
            for (pos, arm) in order(step, reverse).into_iter().enumerate() {
                let [elapsed, drain] = self.run(s, &plans[arm], step, arm, pos)?;
                if step >= WARM {
                    times[arm][step - WARM] = elapsed;
                    drains[arm][step - WARM] = drain;
                }
            }
        }
        for plan in plans {
            s.verify_program(&plan)?;
            s.release(plan)?;
        }
        let [direct, one, two] = times.map(median);
        if self.after.is_some() {
            for (metric, data) in [("wall", &times), ("drain", &drains)] {
                let (gap, wins, ties) = paired(&data[2], &data[1]);
                println!(
                    "PAIR immediate_minus_delayed={metric} median_ns_x2={gap} delayed_wins={wins} ties={ties}"
                );
            }
        }
        let paired = [wins(&times[0], &times[1]), wins(&times[0], &times[2])];
        let mut choices = Vec::new();
        let mut arms = Vec::new();
        for (i, (bindings, direct_uses, elapsed)) in
            [(first, counts, one), (&pairs[1..], &[0][..], two)]
                .into_iter()
                .enumerate()
        {
            if 3 * paired[i] >= 2 * ROUNDS {
                choices.push(WeightSchedule {
                    measured: WeightStaging { bindings, elapsed },
                    direct_uses,
                });
                arms.push(i + 1);
            }
        }
        let winner = WeightSchedule::fastest(direct, &choices)?.map_or(0, |i| arms[i]);
        let plan = s.prepare_weight_schedule(direct, &choices, bind)?;
        self.validate(s, &plan, winner)?;
        let rebuilt = plan.command_sha384();
        if rebuilt != hashes[winner] {
            return Err("rebuilt command pages do not match the measured winner".into());
        }
        let [direct_sha, first_sha, second_sha] = hashes.each_ref().map(hex);
        println!(
            "IMAGES direct={direct_sha} first={first_sha} second={second_sha} rebuilt={}",
            hex(&rebuilt)
        );
        // The first call after re-binding pays the initial counter check.
        // Verify a further steady-state call, outside the calibration data.
        for step in WARM + ROUNDS..WARM + ROUNDS + 2 {
            self.run(s, &plan, step, winner, 0)?;
        }
        s.verify_program(&plan)?;
        s.release(plan)?;
        for i in 0..2 {
            check(s, d.w[i], &self.weights[i], "weight")?;
        }
        if s.free_command_pages() != free {
            return Err("staging command pages leaked".into());
        }
        let [_, a, b] = self.labels();
        println!(
            "SELECT direct_ns={} {a}_ns={} {b}_ns={} {a}_wins={} {b}_wins={} selected={}",
            direct.as_nanos(),
            one.as_nanos(),
            two.as_nanos(),
            paired[0],
            paired[1],
            self.labels()[winner]
        );
        Ok(())
    }
}

// This fixture has one root copy, one other product and an independent add.
// Check both the actual operand address and the data edge before lowering.
fn check_switch(nodes: &[Node], pair: [Span; 2], after: usize, uses: usize) -> Result<()> {
    let mut seen = 0;
    for node in nodes.iter().skip(1) {
        let mut staged = false;
        if let Operation::Gemm(g) = node.op {
            let addr = g.matrix_spans()[1];
            if pair.iter().any(|s| addr == (s.address(), s.bytes())) {
                staged = seen >= after;
                if addr.0 != pair[usize::from(staged)].address() {
                    return Err("incorrect B address at staging switch".into());
                }
                seen += 1;
            }
        }
        if node.after.contains(&0) != staged {
            return Err("unexpected dependency on root copy".into());
        }
    }
    if seen != uses {
        return Err("unexpected number of B readers".into());
    }
    Ok(())
}

pub(crate) fn run(
    path: &str,
    uses: usize,
    after: Option<usize>,
    spin: bool,
    reverse: bool,
    selective: bool,
) -> Result<()> {
    // One MME work descriptor for B0 and one per B1 use. Keep one completion
    // in every arm, including the direct 64-descriptor control.
    check_uses(uses, after)?;
    let text = std::fs::read(path)?;
    let kernel = BF16_ADD.authenticate(Kernel::binary(&text)?)?;
    let mut s = DagSession::open(DagConfig {
        hbm_bytes: 64 << 20,
        ..DagConfig::default()
    })?;
    s.set_selective_clear(selective)?;
    if spin {
        s.set_completion_spin_limit(Duration::from_micros(100))?;
    }
    let code = s.stage_kernel(&kernel)?;
    let weights = [weights(0), weights(1)];
    let poison = guarded(B);
    let data = Data::new(&mut s, Mode::Stock, &weights, poison.len() as u64, None)?;
    let mut extra = Vec::new();
    for _ in 1..uses {
        extra.push([
            s.alloc_hbm((A + 2 * PAD) as u64)?,
            s.alloc_hbm((C + 2 * PAD) as u64)?,
        ]);
    }
    let trial = Trial {
        after,
        data,
        extra,
        weights,
        poison,
    };
    println!("STAGING uses={uses} spin={spin} reverse={reverse} warmup={WARM} samples={ROUNDS}");
    if let Some(count) = after {
        println!("SWITCH direct_uses={count} sram_uses={}", uses - count);
    }
    let result = trial.compare(&mut s, code, &kernel, reverse);
    let close = s.close();
    result?;
    close?;
    println!("PASS staging");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_switch_points_fail_before_open() {
        for n in 1..=63 {
            assert!(check_uses(n, None).is_ok());
            for direct in [0, 1, 2, n - 1, n, n + 1, usize::MAX] {
                assert_eq!(
                    check_uses(n, Some(direct)).is_ok(),
                    (1..n).contains(&direct)
                );
            }
        }
        assert!(check_uses(0, None).is_err());
        assert!(check_uses(64, Some(1)).is_err());
    }

    #[test]
    fn every_permutation_in_both_directions() {
        for reverse in [false, true] {
            let mut seen = std::collections::BTreeSet::new();
            let mut counts = [[0; 3]; 3];
            for step in WARM..WARM + ROUNDS {
                let ranks = order(step, reverse);
                seen.insert(ranks);
                for (pos, arm) in ranks.into_iter().enumerate() {
                    counts[pos][arm] += 1;
                }
            }
            assert_eq!(seen.len(), 6);
            assert_eq!(counts, [[10; 3]; 3]);
        }
    }

    #[test]
    fn marginal_median_and_matched_rounds_are_distinct() {
        let direct = [Duration::from_nanos(5); ROUNDS];
        let mut t = direct;
        t[..16].fill(Duration::from_nanos(1));
        assert!(median(t) < median(direct));
        assert_eq!(wins(&direct, &t), 16);
        assert_eq!(wins(&direct, &direct), 0);
        assert_eq!(paired(&direct, &t), (8, 16, 14));
        assert_eq!(paired(&t, &direct), (-8, 0, 14));
        assert_eq!(paired(&direct, &direct), (0, 0, 30));
        t[..15].fill(Duration::ZERO);
        t[15..].fill(Duration::from_nanos(8));
        assert_eq!(median(t), Duration::from_nanos(4));
        assert_eq!(paired(&direct, &t), (2, 15, 0));
        assert_eq!(median([Duration::MAX; ROUNDS]), Duration::MAX);
    }
}
