// SPDX-License-Identifier: MIT OR Apache-2.0
//! Matched qualification of opt-in Compact MME setup policies against current
//! G2R1 `run_sequence` on alternating unequal-width multi-window tables, a
//! stock tail, and a same-program repeated control at the same addresses.
use super::*;
use g2cf_proto::mme_indirect::CTRL_FLAG_RESET_ON_DISPATCH_ECB;

const ALT_STAGES: usize = STAGES - 1;
const WDS_A: u32 = 720;
const WDS_B: u32 = 681;
const ROUTED_A: u32 = 16 * STAGES as u32;
const STOCK_A: u32 = WDS_A - ROUTED_A;
const ROUTED_B: u32 = 16 * ALT_STAGES as u32;
const STOCK_B: u32 = WDS_B - ROUTED_B;

const ARMS: [(&str, CompactSetupPolicy); 4] = [
    (
        "baseline",
        CompactSetupPolicy {
            allow_nonzero_initial_cursor: false,
            parallel_setup_readback: false,
            fast_profile_select: false,
            share_identical_tables: false,
            carry_verified_idle_state: false,
            end_trains_early: false,
            end_fused_trains_early: false,
        },
    ),
    (
        "cursor",
        CompactSetupPolicy {
            allow_nonzero_initial_cursor: true,
            parallel_setup_readback: false,
            fast_profile_select: false,
            share_identical_tables: false,
            carry_verified_idle_state: false,
            end_trains_early: false,
            end_fused_trains_early: false,
        },
    ),
    (
        "parallel",
        CompactSetupPolicy {
            allow_nonzero_initial_cursor: false,
            parallel_setup_readback: true,
            fast_profile_select: false,
            share_identical_tables: false,
            carry_verified_idle_state: false,
            end_trains_early: false,
            end_fused_trains_early: false,
        },
    ),
    (
        "both",
        CompactSetupPolicy {
            allow_nonzero_initial_cursor: true,
            parallel_setup_readback: true,
            fast_profile_select: false,
            share_identical_tables: false,
            carry_verified_idle_state: false,
            end_trains_early: false,
            end_fused_trains_early: false,
        },
    ),
];

const ORDERS: [[usize; 4]; 4] = [[0, 1, 2, 3], [1, 2, 3, 0], [2, 3, 0, 1], [3, 0, 1, 2]];

fn arm_order(step: usize, reverse: bool) -> [usize; 4] {
    let mut order = ORDERS[step % ORDERS.len()];
    if reverse {
        order.reverse();
    }
    order
}

fn expect_entry_reset(cursor: u32, wds: u32, policy: CompactSetupPolicy) -> bool {
    cursor.checked_add(wds).is_none()
        || (!policy.allow_nonzero_initial_cursor && !cursor.is_multiple_of(wds))
}

pub(super) fn compare(
    mut s: DagSession,
    mut first: Data<'_>,
    free: usize,
    reverse: bool,
    smoke: bool,
) -> Result<()> {
    println!(
        "SETUP arms=[baseline, cursor, parallel, both] reverse={reverse} smoke={smoke} widths=[{WDS_A}, {WDS_B}]"
    );
    check_policy_admission(&mut s)?;

    // Keep both unequal-width multi-window tables live at fixed addresses.
    // Distinct rotated banks catch any stale DCCM snapshot or misaligned cursor.
    first.additions = |i| 12 + usize::from(i.is_multiple_of(4));
    let bank = s.alloc_hbm(first.bank.bytes())?;
    let mut ds = build_dataset(SHAPE);
    for row in ds.b_base.chunks_exact_mut(SHAPE.n as usize * 2) {
        row.rotate_left(2);
    }
    for row in ds.c_base.chunks_exact_mut(SHAPE.n as usize) {
        row.rotate_left(1);
    }
    ds.upload_bank(&mut s, bank, SHAPE, 16)?;
    let source_buf = s.alloc_hbm(256)?;
    let second = Data {
        additions: |_| 11,
        route_end: first.route_end,
        writer: Writer {
            source: source_buf,
            routes: s.alloc_compact_routes(first.writer.routes.bytes())?,
            ..first.writer
        },
        aux: Writer {
            source: source_buf,
            routes: s.alloc_hbm(first.aux.routes.bytes())?,
            ..first.aux
        },
        ds,
        stock: s.alloc_sram(first.stock.bytes())?,
        out: s.alloc_sram(first.out.bytes())?,
        a: first.a,
        bank,
        identity: first.identity,
    };
    let initial = second.initial_routes();
    s.upload(second.writer.routes, &initial)?;
    let data = [first, second];
    let stages = [STAGES, ALT_STAGES];
    let dst = s.alloc_sram((2 * GUARD + 256) as u64)?;

    let mut plans = Vec::with_capacity(2);
    for (i, (d, n)) in data.iter().zip(stages).enumerate() {
        let p = s.prepare_windowed(|b| d.bind(b, 0..n))?;
        let windows = p.window_increments();
        println!(
            "SETUP table={i} stages={n} records={:?} pages={} credits={} windows={windows:?}",
            p.compact_records(),
            p.command_pages(),
            p.increments()
        );
        if windows.len() < 2 || p.compact_records() != Some(3 * n as u32) {
            return Err("unexpected unequal-width window or record count".into());
        }
        let tail = s.prepare(|_| Ok(vec![d.tail(n, dst, vec![])?]))?;
        plans.push((p, tail));
    }

    // Verify single-dispatch rules and every alternate traced/queue path under
    // the full opt-in policy + audited G2R1 before running timed comparisons.
    check_single_dispatch(&mut s, &data[0], &plans[0].1, &initial)?;
    check_traced_and_queue_paths(&mut s, &data, &plans, dst, &initial)?;

    let pi = s.compute_pi();

    // Phase 1: alternating unequal-width multi-window Compact tables + stock tail.
    let warm = 4u32;
    let timed = if smoke { 8u32 } else { 32u32 };
    let mut alt_samples: [Samples; 4] = Default::default();
    for step in 0..warm + timed {
        if step == 0 {
            s.configure_reports(true, true)?;
        } else if step == warm {
            s.set_mme_completion_reports(true)?;
        }
        let parity = (step as usize / 2) % 2;
        let seq = [&plans[parity].0, &plans[1 - parity].0, &plans[1 - parity].1];
        let widths = if parity == 0 {
            [WDS_A, WDS_B]
        } else {
            [WDS_B, WDS_A]
        };
        let expected_counts = if parity == 0 {
            [(ROUTED_A, 0, STOCK_A), (ROUTED_B, 0, STOCK_B), (0, 0, 1)]
        } else {
            [(ROUTED_B, 0, STOCK_B), (ROUTED_A, 0, STOCK_A), (0, 0, 1)]
        };
        let inputs = [source(step), source(step + 7)];
        let profiled = step % 2 == 1;
        let measure = step >= warm;
        for arm in arm_order(step as usize, reverse) {
            let (_, policy) = ARMS[arm];
            s.set_compact_setup_policy(policy)?;
            stage_pair_inputs(&mut s, &data, &inputs, &initial, dst)?;
            alt_samples[arm].run_alternating(
                &mut s,
                &seq,
                widths[0],
                &expected_counts,
                policy,
                profiled,
                measure,
            )?;
            verify_pair_outputs(&mut s, &data, &stages, &inputs, 1 - parity, dst)?;
        }
    }

    report_phase("SETUP_ALT", &mut alt_samples);

    // Phase 2: same-program repeated control on live plan_a at identical addresses.
    let rep_timed = if smoke { 8u32 } else { 16u32 };
    let mut rep_samples: [[Samples; 4]; 2] = Default::default();
    for step in 0..warm + rep_timed {
        if step == 0 {
            s.configure_reports(true, true)?;
        } else if step == warm {
            s.set_mme_completion_reports(true)?;
        }
        let profiled = step % 2 == 1;
        let measure = step >= warm;
        for arm in arm_order(step as usize, reverse) {
            let (_, policy) = ARMS[arm];
            // Prime a misaligned mode-0 cursor before repeat 0, outside timing.
            s.set_compact_setup_policy(CompactSetupPolicy::NONE)?;
            s.run(&plans[0].1)?;
            if s.mme_counters()?.ok_or("missing ARC pair")?[0]
                .wd_seq
                .is_multiple_of(WDS_A)
            {
                s.run(&plans[0].1)?;
            }
            s.set_compact_setup_policy(policy)?;
            for (repeat, bucket) in rep_samples.iter_mut().enumerate() {
                let input = source(step + 11 * repeat as u32 + 3);
                stage_single_input(&mut s, &data[0], &input, &initial)?;
                bucket[arm].run_repeat(&mut s, &plans[0].0, policy, repeat, profiled, measure)?;
                data[0].check(&mut s, &input, STAGES)?;
            }
        }
    }

    report_phase("SETUP_REPEAT0", &mut rep_samples[0]);
    report_phase("SETUP_REPEAT1", &mut rep_samples[1]);

    s.set_compact_setup_policy(CompactSetupPolicy::NONE)?;
    s.set_mme_completion_reports(false)?;
    for (p, t) in plans {
        for program in [p, t] {
            s.verify_program(&program)?;
            s.release(program)?;
        }
    }
    s.restore_mme_passthrough()?;
    let bytes = s.compute_pi().wrapping_sub(pi);
    if u64::from(bytes) < 2 * CCB
        || s.free_command_pages() != free
        || s.compact_setup_policy() != CompactSetupPolicy::NONE
        || s.mme_counters()?
            .ok_or("missing ARC pair")?
            .iter()
            .any(|c| c.mode != 0 || c.flags != 0 || c.fault_code != 0)
    {
        return Err("setup qualification cleanup or ring rollover".into());
    }
    println!("PASS compact setup qualification CCB bytes={bytes}");
    s.close()
}

fn check_policy_admission(s: &mut DagSession) -> Result<()> {
    if s.compact_setup_policy() != CompactSetupPolicy::default() {
        return Err("unexpected non-default initial setup policy".into());
    }
    // G2R1 is already enabled by windows.rs. Parallel setup must coexist with
    // G2R1 while parallel window readback remains rejected.
    let setup_par = CompactSetupPolicy {
        parallel_setup_readback: true,
        ..CompactSetupPolicy::NONE
    };
    s.set_compact_setup_policy(setup_par)?;
    if s.compact_setup_policy() != setup_par {
        return Err("setup policy getter mismatch".into());
    }
    if s.set_parallel_mme_readback(true).is_ok() {
        return Err("parallel window readback accepted while G2R1 active".into());
    }
    let before = s.completions();
    s.set_mme_completion_reports(false)?;
    s.set_parallel_mme_readback(true)?;
    if s.set_mme_completion_reports(true).is_ok() {
        return Err("G2R1 accepted while parallel window readback active".into());
    }
    s.set_parallel_mme_readback(false)?;
    // Re-enabling G2R1 while parallel_setup_readback is active must succeed
    // with zero additional probe transfers (destination already initialized).
    s.configure_reports(true, true)?;
    if s.completions() != before {
        return Err("unexpected transfers re-enabling G2R1 with parallel setup".into());
    }
    s.set_compact_setup_policy(CompactSetupPolicy::NONE)?;
    Ok(())
}

fn check_single_dispatch(
    s: &mut DagSession,
    first: &Data<'_>,
    tail: &PreparedDag,
    initial: &[u8],
) -> Result<()> {
    let free_before = s.free_command_pages();
    // Initialize the tail input row so the priming stock product reads clean BF16.
    let tail_in_off = first.train_output(STAGES - 1, 1)?.address() - first.out.address();
    s.upload_range(first.out, tail_in_off, &[0u8; 128])?;
    // Misalign cursor via stock tail, then run a single-dispatch Compact graph
    // under the full opt-in policy and verify reset-on-dispatch still wins.
    s.run(tail)?;
    if s.mme_counters()?.ok_or("missing ARC pair")?[0]
        .wd_seq
        .is_multiple_of(8)
    {
        s.run(tail)?;
    }
    s.set_compact_setup_policy(ARMS[3].1)?;
    let routes_span = first.writer.routes.subspan(target(0) as u64, 32)?;
    let out_span = first.train_output(0, 0)?;
    let single = s.prepare(|b| {
        let train = b.compact_train(
            SHAPE.k,
            SHAPE.n,
            1,
            8,
            &[(8, SHAPE.input)],
            first.a.span(),
            first.bank.span(),
            16,
            SHAPE.stride() as u32,
            out_span,
            routes_span,
        )?;
        Ok(vec![Node {
            op: Operation::CompactMme(train),
            after: vec![],
        }])
    })?;
    let routes = transform_routes(&source(1)[..8], 0, 15);
    let mut full_routes = initial.to_vec();
    full_routes[target(0)..target(0) + 32].copy_from_slice(&encode_slots(&routes));
    s.upload(first.writer.routes, &full_routes)?;
    s.upload(first.out, &vec![POISON; first.out.bytes() as usize])?;
    let before = s.completions();
    let rep = s.run(&single)?;
    let ctr = s.mme_counters()?.ok_or("missing ARC pair")?;
    if rep.compute_increments != single.increments()
        || rep.sobs[..2] != single.counters()
        || (rep.mme_patched, rep.mme_skipped, rep.mme_passthrough) != (8, 0, 0)
        || delta(s.completions(), before) != [u64::from(single.increments()), 0, 1]
        || ctr.iter().any(|c| {
            c.wd_seq != 0
                || c.wd_seq_start != 0
                || (c.flags & CTRL_FLAG_RESET_ON_DISPATCH_ECB) == 0
                || c.fault_code != 0
        })
    {
        return Err(format!("single-dispatch Compact rule violated: {rep:?} {ctr:?}").into());
    }
    let expected = first.ds.expected_c(SHAPE, 1, &[(8, SHAPE.input)], &routes);
    let actual = s.download_range(first.out, 0, TRAIN_PITCH as u64)?;
    check_guarded(&actual, &expected, "single-dispatch setup check")?;
    s.verify_program(&single)?;
    s.release(single)?;
    if s.free_command_pages() != free_before {
        return Err("single-dispatch command pages leaked".into());
    }
    Ok(())
}

fn check_traced_and_queue_paths(
    s: &mut DagSession,
    data: &[Data<'_>; 2],
    plans: &[(PreparedDag, PreparedDag)],
    dst: ResidentBuffer,
    initial: &[u8],
) -> Result<()> {
    let stages = [STAGES, ALT_STAGES];
    s.set_compact_setup_policy(ARMS[3].1)?;
    // Prime misaligned cursor so every alternate path proves nonzero initial alignment.
    let tail_in_off = data[0].train_output(STAGES - 1, 1)?.address() - data[0].out.address();
    s.upload_range(data[0].out, tail_in_off, &[0u8; 128])?;
    s.run(&plans[0].1)?;
    if s.mme_counters()?.ok_or("missing ARC pair")?[0]
        .wd_seq
        .is_multiple_of(WDS_A)
    {
        return Err("expected misaligned cursor before traced setup qualification".into());
    }

    // 1. Rank-zero traced sequence (`run_sequence_traced`) on [plan_a, plan_b, tail_b].
    let seq = [&plans[0].0, &plans[1].0, &plans[1].1];
    let inputs = [source(101), source(108)];
    stage_pair_inputs(s, data, &inputs, initial, dst)?;
    let before = s.completions();
    let traced = s.run_sequence_traced(&seq)?;
    let expected_counts = [(ROUTED_A, 0, STOCK_A), (ROUTED_B, 0, STOCK_B), (0, 0, 1)];
    let mut credits = 0u64;
    let mut windows = 0u64;
    for (i, (run, p)) in traced.runs.iter().zip(seq).enumerate() {
        if run.device.is_none()
            || !run.host.mme_reset.is_zero()
            || !run.host.reset_submit_to_drain.is_zero()
            || run.report.compute_increments != p.increments()
            || run.report.sobs[..2] != p.counters()
            || (
                run.report.mme_patched,
                run.report.mme_skipped,
                run.report.mme_passthrough,
            ) != expected_counts[i]
        {
            return Err(format!("traced setup path mismatch {i}: {run:?}").into());
        }
        credits += u64::from(run.report.compute_increments);
        windows += p.window_increments().len() as u64;
    }
    if delta(s.completions(), before) != [credits, 1, windows + 2] {
        return Err("traced setup path transfer or completion mismatch".into());
    }
    verify_pair_outputs(s, data, &stages, &inputs, 1, dst)?;

    // 2. One-shot queue trace (`run_sequence_queues`) on [plan_b, tail_b].
    let q_seq = [&plans[1].0, &plans[1].1];
    let q_windows: u64 = q_seq
        .iter()
        .map(|p| p.window_increments().len() as u64)
        .sum();
    let q_credits: u64 = q_seq.iter().map(|p| u64::from(p.increments())).sum();
    let input_b = source(115);
    stage_single_input(s, &data[1], &input_b, initial)?;
    s.upload(dst, &vec![POISON; dst.bytes() as usize])?;
    let before = s.completions();
    let q = s.run_sequence_queues(&q_seq)?;
    check_queue_runs(&q.profile, &q_seq)?;
    if delta(s.completions(), before) != [q_credits, 1, q_windows + 2] || q.workers.is_empty() {
        return Err("one-shot queue setup path mismatch".into());
    }
    verify_single_with_tail(s, &data[1], ALT_STAGES, &input_b, dst)?;

    // 3. Resident queue trace (`prepare_queue_trace` + `run_prepared_queues` + `run_attributed_queues`).
    let free = s.free_command_pages();
    let before = s.completions();
    let mut plan = s.prepare_queue_trace(&q_seq)?;
    if delta(s.completions(), before) != [0, 1, 1]
        || s.free_command_pages() + plan.command_pages() != free
    {
        return Err("prepare_queue_trace setup credit or page mismatch".into());
    }

    let input_r1 = source(121);
    stage_single_input(s, &data[1], &input_r1, initial)?;
    s.upload(dst, &vec![POISON; dst.bytes() as usize])?;
    let before = s.completions();
    let cap = s.run_prepared_queues(&mut plan)?;
    check_queue_runs(&cap.queues.profile, &q_seq)?;
    if delta(s.completions(), before) != [q_credits, 0, q_windows + 1]
        || cap.queues.workers.len() != q.workers.len()
    {
        return Err("prepared queue setup path mismatch".into());
    }
    verify_single_with_tail(s, &data[1], ALT_STAGES, &input_r1, dst)?;

    let input_r2 = source(129);
    stage_single_input(s, &data[1], &input_r2, initial)?;
    s.upload(dst, &vec![POISON; dst.bytes() as usize])?;
    let before = s.completions();
    let attr = s.run_attributed_queues(&mut plan)?;
    check_queue_runs(&attr.capture.queues.profile, &q_seq)?;
    let handoffs = attr
        .gaps
        .iter()
        .filter(|g| g.boundary == crate::runtime::dag::attribution::Boundary::BetweenPrograms)
        .count();
    if handoffs != 1 || delta(s.completions(), before) != [q_credits, 0, q_windows + 1] {
        return Err("attributed queue setup path mismatch".into());
    }
    verify_single_with_tail(s, &data[1], ALT_STAGES, &input_r2, dst)?;

    s.release_queue_trace(plan)?;
    if s.free_command_pages() != free {
        return Err("resident queue trace pages not released".into());
    }
    s.set_compact_setup_policy(CompactSetupPolicy::NONE)?;
    println!("PASS setup admission, single-dispatch preservation, and traced/queue paths");
    Ok(())
}

fn check_queue_runs(profile: &SequenceProfile, seq: &[&PreparedDag; 2]) -> Result<()> {
    let counts = [(ROUTED_B, 0, STOCK_B), (0, 0, 1)];
    if profile.runs.len() != seq.len() {
        return Err("queue run count mismatch".into());
    }
    for (i, (run, p)) in profile.runs.iter().zip(seq).enumerate() {
        if !run.host.mme_reset.is_zero()
            || !run.host.reset_submit_to_drain.is_zero()
            || run.report.compute_increments != p.increments()
            || run.report.sobs[..2] != p.counters()
            || (
                run.report.mme_patched,
                run.report.mme_skipped,
                run.report.mme_passthrough,
            ) != counts[i]
        {
            return Err(format!("queue setup run {i} mismatch: {run:?}").into());
        }
    }
    Ok(())
}

fn stage_single_input(
    s: &mut DagSession,
    d: &Data<'_>,
    src: &[G2cfMmeCompactSlot],
    initial: &[u8],
) -> Result<()> {
    s.upload(d.writer.routes, initial)?;
    s.upload(d.writer.source, &encode_slots(src))?;
    for buf in [d.stock, d.out, d.aux.routes] {
        s.upload(buf, &vec![POISON; buf.bytes() as usize])?;
    }
    Ok(())
}

fn stage_pair_inputs(
    s: &mut DagSession,
    data: &[Data<'_>; 2],
    inputs: &[Vec<G2cfMmeCompactSlot>; 2],
    initial: &[u8],
    dst: ResidentBuffer,
) -> Result<()> {
    for (d, src) in data.iter().zip(inputs) {
        stage_single_input(s, d, src, initial)?;
    }
    s.upload(dst, &vec![POISON; dst.bytes() as usize])
}

fn verify_single_with_tail(
    s: &mut DagSession,
    d: &Data<'_>,
    n: usize,
    src: &[G2cfMmeCompactSlot],
    dst: ResidentBuffer,
) -> Result<()> {
    let row = d.check(s, src, n)?;
    let mut want = vec![POISON; dst.bytes() as usize];
    for (v, chunk) in row.chunks_exact(2).zip(want[GUARD..].chunks_exact_mut(4)) {
        chunk.copy_from_slice(&[0, 0, v[0], v[1]]);
    }
    if s.download(dst)? != want {
        return Err("setup stock tail or guard mismatch".into());
    }
    Ok(())
}

fn verify_pair_outputs(
    s: &mut DagSession,
    data: &[Data<'_>; 2],
    stages: &[usize; 2],
    inputs: &[Vec<G2cfMmeCompactSlot>; 2],
    tail_idx: usize,
    dst: ResidentBuffer,
) -> Result<()> {
    for i in 0..2 {
        if i == tail_idx {
            verify_single_with_tail(s, &data[i], stages[i], &inputs[i], dst)?;
        } else {
            data[i].check(s, &inputs[i], stages[i])?;
        }
    }
    Ok(())
}

#[derive(Default)]
struct Samples {
    plain: Vec<Duration>,
    // [wall, mme_setup, idle_read, mme_apply, mme_reset, reset_drain, mme_check, submit_to_drain]
    profiled: Vec<[Duration; 8]>,
}

impl Samples {
    #[allow(clippy::too_many_arguments)]
    fn run_alternating(
        &mut self,
        s: &mut DagSession,
        seq: &[&PreparedDag; 3],
        first_wds: u32,
        expected_counts: &[(u32, u32, u32); 3],
        policy: CompactSetupPolicy,
        profiled: bool,
        measure: bool,
    ) -> Result<()> {
        let cursor = s.mme_counters()?.ok_or("missing ARC pair")?[0].wd_seq;
        let misaligned = !cursor.is_multiple_of(first_wds);
        if measure && !misaligned {
            return Err("expected misaligned entry cursor on measured step".into());
        }
        let reset = expect_entry_reset(cursor, first_wds, policy);
        let windows: u64 = seq.iter().map(|p| p.window_increments().len() as u64).sum();
        let before = s.completions();
        let reports = if profiled {
            let p = s.run_sequence_profiled(seq)?;
            let mut a = [Duration::ZERO; 8];
            a[0] = p.wall;
            for (i, r) in p.runs.iter().enumerate() {
                if i == 0 {
                    if reset {
                        if r.host.mme_reset.is_zero()
                            || r.host.reset_submit_to_drain.is_zero()
                            || r.host.mme_reset < r.host.reset_submit_to_drain
                        {
                            return Err(format!("missing reset timing: {:?}", r.host).into());
                        }
                    } else if !r.host.mme_reset.is_zero() || !r.host.reset_submit_to_drain.is_zero()
                    {
                        return Err(format!("unexpected reset timing: {:?}", r.host).into());
                    }
                } else if !r.host.mme_reset.is_zero() {
                    return Err(format!("unexpected inner reset on program {i}").into());
                }
                let idle = r
                    .host
                    .mme_setup
                    .checked_sub(r.host.mme_apply + r.host.mme_reset)
                    .ok_or("setup phase accounting underflow")?;
                a[1] += r.host.mme_setup;
                a[2] += idle;
                a[3] += r.host.mme_apply;
                a[4] += r.host.mme_reset;
                a[5] += r.host.reset_submit_to_drain;
                a[6] += r.host.mme_check;
                a[7] += r.report.submit_to_drain;
            }
            if measure {
                self.profiled.push(a);
            }
            p.runs.into_iter().map(|r| r.report).collect()
        } else {
            let start = Instant::now();
            let reports = s.run_sequence(seq)?;
            if measure {
                self.plain.push(start.elapsed());
            }
            reports
        };
        let mut credits = 0u64;
        for (i, (r, p)) in reports.iter().zip(seq).enumerate() {
            if r.sobs[..2] != p.counters()
                || r.sobs[2..] != [0; 6]
                || (r.mme_patched, r.mme_skipped, r.mme_passthrough) != expected_counts[i]
                || r.compute_increments != p.increments() + u32::from(i == 0 && reset)
            {
                return Err(format!("setup alternating report {i} mismatch: {r:?}").into());
            }
            credits += u64::from(r.compute_increments);
        }
        if reports.len() != seq.len() || delta(s.completions(), before) != [credits, 0, windows] {
            return Err("setup alternating credit or G2R1 transfer mismatch".into());
        }
        Ok(())
    }

    fn run_repeat(
        &mut self,
        s: &mut DagSession,
        program: &PreparedDag,
        policy: CompactSetupPolicy,
        repeat: usize,
        profiled: bool,
        measure: bool,
    ) -> Result<()> {
        let cursor = s.mme_counters()?.ok_or("missing ARC pair")?[0].wd_seq;
        let reset = expect_entry_reset(cursor, WDS_A, policy);
        if repeat == 0 && cursor.is_multiple_of(WDS_A) {
            return Err("repeat 0 did not start from misaligned cursor".into());
        }
        if repeat == 1 && reset {
            return Err("same-program repeat unexpectedly required reset".into());
        }
        let seq = [program];
        let windows = program.window_increments().len() as u64;
        let before = s.completions();
        let reports = if profiled {
            let p = s.run_sequence_profiled(&seq)?;
            let r = p.runs[0];
            if repeat == 1 && (!r.host.mme_reset.is_zero() || !r.host.mme_apply.is_zero()) {
                return Err(format!(
                    "same-program repeat unexpectedly reset or re-applied: {:?}",
                    r.host
                )
                .into());
            }
            if repeat == 0 && reset && r.host.mme_reset.is_zero() {
                return Err("repeat 0 missing expected reset".into());
            }
            if repeat == 0 && !reset && !r.host.mme_reset.is_zero() {
                return Err("repeat 0 performed unexpected reset".into());
            }
            let idle = r
                .host
                .mme_setup
                .checked_sub(r.host.mme_apply + r.host.mme_reset)
                .ok_or("repeat setup phase accounting underflow")?;
            if measure {
                self.profiled.push([
                    p.wall,
                    r.host.mme_setup,
                    idle,
                    r.host.mme_apply,
                    r.host.mme_reset,
                    r.host.reset_submit_to_drain,
                    r.host.mme_check,
                    r.report.submit_to_drain,
                ]);
            }
            vec![r.report]
        } else {
            let start = Instant::now();
            let reports = s.run_sequence(&seq)?;
            if measure {
                self.plain.push(start.elapsed());
            }
            reports
        };
        let r = reports[0];
        let expected_inc = program.increments() + u32::from(reset);
        if r.sobs[..2] != program.counters()
            || r.sobs[2..] != [0; 6]
            || (r.mme_patched, r.mme_skipped, r.mme_passthrough) != (ROUTED_A, 0, STOCK_A)
            || r.compute_increments != expected_inc
            || delta(s.completions(), before) != [u64::from(expected_inc), 0, windows]
        {
            return Err(format!("setup repeat {repeat} report mismatch: {r:?}").into());
        }
        Ok(())
    }
}

fn report_phase(tag: &str, samples: &mut [Samples; 4]) {
    let base_plain = samples[0].plain.clone();
    let base_prof: Vec<Duration> = samples[0].profiled.iter().map(|a| a[0]).collect();
    for (arm, (label, _)) in ARMS.iter().enumerate() {
        let (plain_p50, plain_p95, _) = percentiles(&mut samples[arm].plain.clone());
        let medians: [f64; 8] = std::array::from_fn(|i| {
            percentiles(
                &mut samples[arm]
                    .profiled
                    .iter()
                    .map(|a| a[i])
                    .collect::<Vec<_>>(),
            )
            .0
        });
        if arm == 0 {
            println!(
                "{tag} arm={arm}({label}) us plain={plain_p50:.3} p95={plain_p95:.3} [profiled, setup, idle_read, apply, reset, reset_drain, checks, drain]={medians:.3?}"
            );
        } else {
            let pw = samples[arm]
                .plain
                .iter()
                .zip(&base_plain)
                .filter(|(c, b)| c < b)
                .count();
            let prw = samples[arm]
                .profiled
                .iter()
                .zip(&base_prof)
                .filter(|(c, b)| c[0] < **b)
                .count();
            println!(
                "{tag} arm={arm}({label}) us plain={plain_p50:.3} p95={plain_p95:.3} wins_plain={pw}/{} wins_prof={prw}/{} [profiled, setup, idle_read, apply, reset, reset_drain, checks, drain]={medians:.3?}",
                base_plain.len(),
                base_prof.len()
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn setup_fixture_has_unequal_widths_and_balanced_orders() {
        let wds_a: usize = (0..STAGES).map(|i| prefix(i) + 16).sum();
        let wds_b: usize = (0..ALT_STAGES).map(|i| prefix(i) + 16).sum();
        assert_eq!(wds_a as u32, WDS_A);
        assert_eq!(wds_b as u32, WDS_B);
        assert_ne!(WDS_A, WDS_B);
        assert_eq!(ROUTED_A + STOCK_A, WDS_A);
        assert_eq!(ROUTED_B + STOCK_B, WDS_B);

        // Both forward and reversed Latin squares place every arm in every
        // position exactly once per four steps.
        for reverse in [false, true] {
            let mut pos_counts = [[0usize; 4]; 4];
            for step in 0..4 {
                let ord = arm_order(step, reverse);
                for (pos, arm) in ord.into_iter().enumerate() {
                    pos_counts[arm][pos] += 1;
                }
            }
            assert_eq!(pos_counts, [[1; 4]; 4]);
            assert_ne!(arm_order(0, false), arm_order(0, true));
        }

        // Across 100 alternating steps with no reset, wd_seq never accidentally
        // aligns modulo either unequal width.
        let mut wd_seq = WDS_A + WDS_B + 1;
        for _ in 0..100 {
            assert!(!wd_seq.is_multiple_of(WDS_A));
            assert!(!wd_seq.is_multiple_of(WDS_B));
            assert!(expect_entry_reset(wd_seq, WDS_A, ARMS[0].1));
            assert!(!expect_entry_reset(wd_seq, WDS_A, ARMS[1].1));
            assert!(expect_entry_reset(wd_seq, WDS_A, ARMS[2].1));
            assert!(!expect_entry_reset(wd_seq, WDS_A, ARMS[3].1));
            wd_seq += WDS_A + WDS_B + 1;
        }
        // Impending u32 wrap still expects a reset under every policy.
        for (_, policy) in ARMS {
            assert!(expect_entry_reset(u32::MAX - WDS_A + 1, WDS_A, policy));
            assert!(expect_entry_reset(u32::MAX - WDS_B + 1, WDS_B, policy));
        }
    }
}
