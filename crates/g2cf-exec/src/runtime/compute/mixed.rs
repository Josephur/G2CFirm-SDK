// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exclusive, opt-in scheduler qualification. Only the scheduler owns Q0.
//! No stream submission, PDMA, global firmware override or arbitrary code.
use super::*;
use crate::runtime::{edma, sched, sync::Resources};
use g2cf_proto::{sched as abi, sched_loop as wire, tpc_indirect};
mod body;
mod child;
pub mod graph;
mod mailbox;
pub mod program;
mod typed;
use crate::runtime::sync;
use child::{Case, Child};
use g2cf_proto::window::Window;
pub use typed::{typed_tpc, typed_tpc_preflight};
const ID: u32 = sync::SM * 8192 + sync::SOB;
use mailbox::Mailbox;
use mme::pair::Pair;

/// Verify the four private images and local library pins without opening a device.
pub fn scheduler_mixed_preflight() -> Result<()> {
    validate_environment(Images::Mixed)?;
    drop(libraries()?);
    Ok(())
}

/// Check bindings, all physical workers and the queue indices. No engine work.
pub fn scheduler_mixed_audit() -> Result<()> {
    run(false, None)
}

/// Check the V1 recurrence and V2 ticket loop, including the wrapped ring.
pub fn scheduler_mixed_steps() -> Result<()> {
    run(true, None)
}

/// Stage the complete checked workload even when qualifying a short prefix.
#[derive(Clone, Copy, Debug)]
pub enum MixedTrial {
    /// One iteration for initial monitor and worker qualification.
    Single,
    /// Repeated work crossing the first MME credit boundary.
    Short,
    /// Cross the first MME and TPC credit and both engine rings.
    Wrap,
    /// Exercise one wrap of the scheduler credit queue itself.
    Stress,
    /// Matched bounded, EOS and stop tests across several queue wraps.
    Full { reverse: bool },
}

/// Authenticate a pinned BF16 add before opening an exclusive SCAL context.
/// All compute commands and test tensors are generated locally.
pub fn scheduler_mixed(path: &Path, trial: MixedTrial) -> Result<()> {
    let text = fs::read(path)?;
    let kernel = crate::tpc::BF16_ADD.authenticate(crate::kernel::Kernel::binary(&text)?)?;
    if kernel.needs_h6() || kernel.small_vlm() {
        return Err("mixed add requires a lookup-free image".into());
    }
    run(
        false,
        Some(Work {
            kernel,
            trial,
            typed: None,
        }),
    )
}

struct Work<'a> {
    kernel: crate::tpc::Authenticated<'a>,
    trial: MixedTrial,
    typed: Option<&'a [u8]>,
}

fn run(test_steps: bool, work: Option<Work<'_>>) -> Result<()> {
    let images = match &work {
        Some(Work { typed: Some(_), .. }) => Images::MixedTyped,
        _ => Images::Mixed,
    };
    let mut s = Session::acquire_sized(images, 32 << 20, 8 << 20)?;
    let result = exercise(&s, test_steps, work);
    s.dev.close()?;
    result
}

fn exercise(s: &Session, test_steps: bool, work: Option<Work<'_>>) -> Result<()> {
    let sync = Resources::discover(&s.dev)?;
    s.dev.check_chain_pools()?;
    let pair = Pair::open(&s.dev, MmeLayout::Compact)?;
    let boot = pair.read()?;
    let workers = edma::discover(&s.dev, g2cf_proto::edma::LOOP_CAPS)?;
    let caps = if work.as_ref().is_some_and(|w| w.typed.is_some()) {
        tpc_indirect::TYPED_CAPS
    } else {
        tpc_indirect::LOOP_CAPS
    };
    let mut engines = tpc_live::Engine::discover(&s.dev, caps)?;
    if sync.all_counters() != [0; 8]
        || boot.iter().any(|c| {
            c.cfg_seq | c.mode | c.wd_seq | c.patched_count | c.skipped_count | c.passthrough_count
                != 0
        })
        || workers.len() != 5
        || engines.len() != 24
    {
        return Err("unexpected initial mixed scheduler state".into());
    }
    let mut io = Mailbox::open(s)?;
    let mut ci = io.audit()?;
    if !test_steps && work.is_none() {
        return Ok(());
    }
    let shared = s.shared_span()?;
    let mut arena = Arena::hbm(shared.address(), shared.bytes())?;
    let mut child = Child::allocate(&mut arena)?;
    if let Some(Work {
        kernel,
        trial,
        typed,
    }) = work
    {
        let mut body = body::Body::stage(&mut arena, &mut io, &kernel, typed.is_some())?;
        sync.mixed_monitors(&s.dev.api)?;
        let worker = &workers[0];
        let mut total = 0;
        let trials = match typed {
            None => cases(trial).into_iter().map(|c| (c, None)).collect(),
            Some(text) => typed::cases(text, trial),
        };
        for (case, variant) in trials {
            let before = pair.read()?;
            let generation = child.generation + 1;
            let plan = body.prepare(&mut io, &mut engines, generation, case, variant)?;
            child.stage(&mut io, case, true)?;
            let flag = child.flag.address() as u32;
            let first = io.next()?;
            // Prepare the host-paced reference up front. The only host
            // inter-step work is moving the next mailbox command and ACK.
            let commands = (0..case.limit)
                .step_by(case.quota as usize)
                .enumerate()
                .map(|(i, cursor)| plan.encode(first + i as u32, flag, cursor))
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|e| e.to_string())?;
            if sync.all_counters() != [0; 8] {
                return Err("mixed SOBs not idle".into());
            }
            let (publications, elapsed) = child.run(&mut io, worker, &sync, case, &commands)?;
            let (n, reason) = case.expected();
            let last = &commands[publications - 1];
            let trace = io.trace();
            trace
                .check(&ci, total, n, last[1])
                .map_err(|e| format!("queue credits or timestamps: {e} {trace:?}"))?;
            ci = trace.ci;
            if publications != n.div_ceil(case.quota) as usize {
                return Err("unexpected host publication count".into());
            }
            mme::pair::check_progress(before, pair.read()?, None, n)?;
            total += n;
            for engine in &mut engines {
                let c = engine.wait_ready(generation)?;
                if (c.dispatched, c.patched, c.last_generation, c.last_rows)
                    != (total, total, generation, 1)
                    || c.ecr | c.eret | c.efa | c.erstatus != 0
                {
                    return Err(format!("TPC progress {c:#x?}").into());
                }
            }
            sync.clear_mixed(&s.dev.api, case.counters(true))?;
            let c = child.verify(&mut io, case, true, last)?;
            body.verify(&mut io, n)?;
            let (mean, p95) = metrics(&trace, &c, io.mhz)?;
            if let Some(v) = variant {
                print!("{} ", v);
            }
            println!(
                "PASS MIXED policy={:?} limit={} quota={} n={n} reason={reason} publications={publications} gap_mean_us={mean:.3} gap_p95_us={p95:.3} span_us={:.3} host_us={:.3} mme_ci={} tpc_ci={} credits={}/{} credit_ci={} exact+guards",
                case.policy,
                case.limit,
                case.quota,
                f64::from(c.span) / io.mhz,
                elapsed.as_secs_f64() * 1e6,
                ci[0],
                ci[2],
                trace.mme_credits,
                trace.tpc_credits,
                trace.credit_ci
            );
        }
        body.verify_immutable(&mut io, &kernel)?;
        println!("PASS {total} mixed iterations, all 26 physical Q0 cursors verified");
        return Ok(());
    }
    io.verify_recurrence(child.flag)?;
    for case in [
        Case::bounded(16, 16),
        Case {
            eos_at: 5,
            ..Case::bounded(16, 16)
        },
    ] {
        child.stage(&mut io, case, false)?;
        let cmd = case.step().encode(io.next()?).map_err(|e| e.to_string())?;
        child.run(&mut io, &workers[0], &sync, case, &[cmd])?;
        let (n, reason) = case.expected();
        sync.clear_mixed(&s.dev.api, case.counters(false))?;
        let c = child.verify(&mut io, case, false, &cmd)?;
        println!(
            "PASS V2 STEP count={n} reason={reason} mean gap {:.3} us",
            f64::from(c.gap_sum) / f64::from(c.gaps) / io.mhz
        );
    }
    Ok(())
}

fn cases(trial: MixedTrial) -> Vec<Case> {
    match trial {
        MixedTrial::Single => vec![Case::bounded(1, 1)],
        MixedTrial::Short => vec![
            Case::bounded(2, 2),
            Case::bounded(16, 16),
            Case::bounded(2, 2),
        ],
        MixedTrial::Wrap => vec![
            Case {
                policy: wire::CiPolicy::Each,
                ..Case::bounded(64, 64)
            },
            Case::bounded(64, 64),
            Case::bounded(64, 64),
        ],
        MixedTrial::Stress => vec![Case::bounded(64, 64); 126],
        MixedTrial::Full { reverse } => {
            let mut list = vec![Case {
                policy: wire::CiPolicy::Each,
                ..Case::bounded(64, 64)
            }];
            for limit in [16, 64, 64, 16] {
                let mut pair = [Case::bounded(limit, 1), Case::bounded(limit, limit)];
                if reverse {
                    pair.reverse();
                }
                list.extend(pair);
            }
            list.extend([
                Case {
                    eos_at: 5,
                    ..Case::bounded(16, 16)
                },
                Case {
                    stop_at: 9,
                    ..Case::bounded(64, 64)
                },
                Case {
                    stop_at: 7,
                    eos_at: 7,
                    ..Case::bounded(16, 3)
                },
            ]);
            list
        }
    }
}

fn metrics(trace: &wire::Trace, c: &abi::Ctrl, mhz: f64) -> Result<(f64, f64)> {
    let n = trace.steps as usize;
    if n == 0 || n > 64 || trace.end[n - 1].wrapping_sub(trace.begin[0]) != c.span {
        return Err("scheduler timer span mismatch".into());
    }
    let mut gaps: Vec<u32> = (1..n)
        .map(|i| trace.begin[i].wrapping_sub(trace.end[i - 1]))
        .collect();
    gaps.sort_unstable();
    if (
        gaps.first().copied().unwrap_or_default(),
        gaps.last().copied().unwrap_or_default(),
        gaps.iter().sum::<u32>(),
    ) != (c.gap_min, c.gap_max, c.gap_sum)
    {
        return Err(format!("scheduler timer accounting {c:?} {gaps:?}").into());
    }
    if gaps.is_empty() {
        return Ok((0., 0.));
    }
    let p95 = gaps[(gaps.len() * 95).div_ceil(100) - 1];
    Ok((
        f64::from(c.gap_sum) / mhz / gaps.len() as f64,
        f64::from(p95) / mhz,
    ))
}
