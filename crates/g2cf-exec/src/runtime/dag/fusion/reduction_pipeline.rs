// SPDX-License-Identifier: MIT OR Apache-2.0
//! Generic matched live qualification driver for `DagSession::prepare_reduction_pipeline`.
//!
//! Compares `prepare_pipelined_short` (control) against `prepare_reduction_pipeline`
//! (candidate) on identical graphs, identical guarded buffers, and identical inputs
//! in balanced order, checking exact CPU integer oracles, the `--dag-reduction`
//! BF16/FP32 rounding-trap digests, all intermediates, 4 KiB poison guards,
//! rank-zero markers, per-worker queue markers, attributed queue traces, and
//! compute CCB rollover.

mod cases;

use super::pipeline::{DispatchRanks, check_prepared_capture};
use super::*;
use crate::trace::Engine;
use cases::*;
use std::time::Instant;

const WARM: usize = 4;
const TIMED: usize = 63;

fn check_bytes_eq(label: &str, got: &[u8], expected: &[u8]) -> Result<()> {
    if got.len() != expected.len() {
        return Err(format!("{label}: length {} != {}", got.len(), expected.len()).into());
    }
    if let Some(i) = got.iter().zip(expected).position(|(a, b)| a != b) {
        return Err(format!(
            "{label}: mismatch at byte {i}, got {:#04x} expected {:#04x}",
            got[i], expected[i]
        )
        .into());
    }
    Ok(())
}

struct AttributedArm<'a> {
    case: Case,
    steps: &'a [Step],
    label: &'a str,
    plan: &'a PreparedDag,
    expected_ranks: &'a [DispatchRanks],
    mme_wds: u32,
}

struct Fixture<'a> {
    kernel: &'a Authenticated<'a>,
    code: StagedKernel,
    oracle_a: Vec<u8>,
    b_oracle: ResidentBuffer,
    b_exact: ResidentBuffer,
    b_expand: ResidentBuffer,
    b_fold: ResidentBuffer,
    b_id64: ResidentBuffer,
    scratch: ResidentBuffer,
    multi_a: ResidentBuffer,
    multi_bf16: ResidentBuffer,
    multi_fp32: ResidentBuffer,
    multi_tpc: ResidentBuffer,
}

impl Fixture<'_> {
    fn interior(buf: ResidentBuffer) -> Result<Span> {
        Ok(buf.subspan(GUARD as u64, buf.bytes() - 2 * GUARD as u64)?)
    }

    fn bind(&self, b: &DagBinder<'_>, steps: &[Step]) -> Result<Vec<Node>> {
        bind_nodes(
            steps,
            self.scratch.span(),
            self.multi_a.span(),
            self.multi_bf16.span(),
            self.multi_fp32.span(),
            self.multi_tpc.span(),
            Self::interior(self.b_oracle)?,
            Self::interior(self.b_exact)?,
            Self::interior(self.b_expand)?,
            Self::interior(self.b_fold)?,
            Self::interior(self.b_id64)?,
            |tensors, scalars, space, cache| {
                b.tpc_launch(self.code, self.kernel, tensors, scalars, space, cache)
            },
        )
    }

    fn upload_trial(&self, s: &mut DagSession, buf: &TrialBuffers) -> Result<()> {
        s.upload(self.scratch, &buf.scratch_in)?;
        s.upload(self.multi_a, &buf.multi_a_in)?;
        s.upload(
            self.multi_bf16,
            &vec![POISON; self.multi_bf16.bytes() as usize],
        )?;
        s.upload(
            self.multi_fp32,
            &vec![POISON; self.multi_fp32.bytes() as usize],
        )?;
        s.upload(
            self.multi_tpc,
            &vec![POISON; self.multi_tpc.bytes() as usize],
        )?;
        Ok(())
    }

    fn download_and_verify(
        &self,
        s: &mut DagSession,
        case: Case,
        steps: &[Step],
        buf: &TrialBuffers,
        label: &str,
    ) -> Result<[Vec<u8>; 4]> {
        let got_a = s.download(self.multi_a)?;
        check_bytes_eq(&format!("{label} multi_a"), &got_a, &buf.multi_a_in)?;

        let got_scratch = s.download(self.scratch)?;
        let got_bf16 = s.download(self.multi_bf16)?;
        let got_fp32 = s.download(self.multi_fp32)?;
        let got_tpc = s.download(self.multi_tpc)?;

        if let Some(exp) = &buf.scratch_exp {
            check_bytes_eq(&format!("{label} scratch"), &got_scratch, exp)?;
            check_bytes_eq(
                &format!("{label} multi_bf16"),
                &got_bf16,
                buf.multi_bf16_exp.as_ref().unwrap(),
            )?;
            check_bytes_eq(
                &format!("{label} multi_fp32"),
                &got_fp32,
                buf.multi_fp32_exp.as_ref().unwrap(),
            )?;
            check_bytes_eq(
                &format!("{label} multi_tpc"),
                &got_tpc,
                buf.multi_tpc_exp.as_ref().unwrap(),
            )?;
        } else {
            // Oracle rounding-trap case: check all 4 KiB guards on every buffer + paired SHA-256 digests!
            for slot in 0..NUM_SLOTS {
                let slice = &got_scratch[slot * SLOT_PITCH..(slot + 1) * SLOT_PITCH];
                guarded_body(slice, &format!("{label} scratch slot {slot}"))?;
            }
            // Input slots 0 and 1 must be unchanged.
            check_bytes_eq(
                &format!("{label} seed slots"),
                &got_scratch[..2 * SLOT_PITCH],
                &buf.scratch_in[..2 * SLOT_PITCH],
            )?;
            guarded_body(&got_bf16, &format!("{label} multi_bf16"))?;
            guarded_body(&got_fp32, &format!("{label} multi_fp32"))?;
            let tpc_body = guarded_body(&got_tpc, &format!("{label} multi_tpc"))?;
            if case == Case::OracleMultiRow16 {
                if tpc_body[8192..].iter().any(|&b| b != POISON) {
                    return Err(format!("{label} multi_tpc untouched tail corrupted").into());
                }
            } else {
                if got_bf16.iter().any(|&b| b != POISON)
                    || got_fp32.iter().any(|&b| b != POISON)
                    || got_tpc.iter().any(|&b| b != POISON)
                {
                    return Err(format!("{label} unused multi buffers corrupted").into());
                }
            }
            verify_oracle_digests(case, steps, &got_scratch, &got_bf16, &got_fp32)?;
        }
        Ok([got_scratch, got_bf16, got_fp32, got_tpc])
    }

    fn audit_attributed(
        &self,
        s: &mut DagSession,
        arm: &AttributedArm<'_>,
        buf: &TrialBuffers,
    ) -> Result<[Vec<u8>; 4]> {
        let free = s.free_command_pages();
        let mut trace = s.prepare_queue_trace(&[arm.plan])?;
        self.upload_trial(s, buf)?;
        let before = s.completions();
        let cap = s.run_attributed_queues(&mut trace)?;
        let delta_cg = delta(s.completions(), before);
        if delta_cg != [u64::from(arm.plan.increments()), 0, 1] {
            return Err(format!("{} attributed CG delta {delta_cg:?}", arm.label).into());
        }
        check_prepared_capture(&cap, arm.plan, arm.expected_ranks, arm.mme_wds)?;
        let out = self.download_and_verify(s, arm.case, arm.steps, buf, arm.label)?;
        let c = &cap.capture.queues.coverage;
        println!(
            "REDUCTION_PIPELINE_ATTR {:?} arm={} dispatches={} workers={} ticks span={} MME={} TPC={} both={} shared={} gaps={}",
            arm.case,
            arm.label,
            cap.dispatches.len(),
            cap.capture.queues.workers.len(),
            c.span_ticks,
            c.union_ticks(Engine::Mme),
            c.union_ticks(Engine::Tpc),
            c.ticks[Engine::Mme.mask() | Engine::Tpc.mask()],
            cap.shared_ticks,
            c.ticks[0],
        );
        s.release_queue_trace(trace)?;
        if s.free_command_pages() != free {
            return Err("attributed queue trace leaked command pages".into());
        }
        Ok(out)
    }

    fn compare(&self, s: &mut DagSession, case: Case, reverse: bool, smoke: bool) -> Result<()> {
        let steps = case.steps();
        let mme_wds = total_mme_wds(&steps);
        if smoke {
            let max_w = max_batch_wds(&steps);
            if max_w[0] > SMOKE_MAX_PER_ENGINE || max_w[1] > SMOKE_MAX_PER_ENGINE {
                return Err(format!("smoke case {case:?} exceeded 8-WD bound: {max_w:?}").into());
            }
        }
        let bind = |b: &DagBinder<'_>| self.bind(b, &steps);
        let mut plans = if reverse {
            [
                s.prepare_reduction_pipeline(bind)?,
                s.prepare_pipelined_short(bind)?,
            ]
        } else {
            [
                s.prepare_pipelined_short(bind)?,
                s.prepare_reduction_pipeline(bind)?,
            ]
        };
        if reverse {
            plans.reverse();
        }
        let [ctrl, cand] = &plans;
        if cand.increments() >= ctrl.increments() {
            return Err(format!(
                "{case:?}: reduction-pipeline credits {} did not improve over control {}",
                cand.increments(),
                ctrl.increments()
            )
            .into());
        }
        let (ctrl_ranks, ctrl_workers) = audit_dispatch_ranks(
            ctrl.dispatch_map().ok_or("missing ctrl dispatch_map")?,
            |d| ctrl.dispatch_nodes(d).map(|s| s.to_vec()),
            &steps,
        )?;
        let (cand_ranks, cand_workers) = audit_dispatch_ranks(
            cand.dispatch_map().ok_or("missing cand dispatch_map")?,
            |d| cand.dispatch_nodes(d).map(|s| s.to_vec()),
            &steps,
        )?;

        println!(
            "REDUCTION_PIPELINE {case:?} mme_wds={mme_wds} credits=[{}, {}] sob=[{:?}, {:?}] pages=[{}, {}] bytes=[{:?}, {:?}] workers=[{ctrl_workers}, {cand_workers}]",
            ctrl.increments(),
            cand.increments(),
            ctrl.counters(),
            cand.counters(),
            ctrl.command_pages(),
            cand.command_pages(),
            ctrl.mme_static_program_bytes()?,
            cand.mme_static_program_bytes()?,
        );

        let labels = ["pipelined-short", "reduction-pipeline"];
        let workers = [ctrl_workers, cand_workers];
        let timed = !smoke && case.timed_in_full();
        let trials = if timed { WARM + TIMED } else { 2 };
        let mut host = [Vec::new(), Vec::new()];
        let mut drain = [Vec::new(), Vec::new()];
        let mut wins = 0usize;

        for step in 0..trials + 2 {
            let buf = build_trial_buffers(case, &steps, &self.oracle_a, step)?;
            let mut captured: [Option<[Vec<u8>; 4]>; 2] = [None, None];
            for arm in [0usize, 1].map(|a| a ^ (step % 2) ^ usize::from(reverse)) {
                let p = &plans[arm];
                self.upload_trial(s, &buf)?;
                let before = s.completions();
                let r = if step == trials {
                    let profile = s.run_sequence_traced(&[p])?;
                    let run = &profile.runs[0];
                    run.device.ok_or("missing rank-zero markers")?;
                    run.report
                } else if step == trials + 1 {
                    let queues = s.run_sequence_queues(&[p])?;
                    if queues.workers.len() != workers[arm] {
                        return Err(format!(
                            "{} worker markers {} != {}",
                            labels[arm],
                            queues.workers.len(),
                            workers[arm]
                        )
                        .into());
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
                    || (r.mme_passthrough, r.mme_patched, r.mme_skipped) != (mme_wds, 0, 0)
                {
                    return Err(format!("{} accounting mismatch: {r:?}", labels[arm]).into());
                }
                captured[arm] =
                    Some(self.download_and_verify(s, case, &steps, &buf, labels[arm])?);
            }
            // Bit-for-bit equality between control and candidate on identical inputs!
            let [Some(c0), Some(c1)] = captured else {
                return Err("missing arm output".into());
            };
            for (idx, name) in ["scratch", "multi_bf16", "multi_fp32", "multi_tpc"]
                .into_iter()
                .enumerate()
            {
                check_bytes_eq(&format!("{case:?} ctrl-vs-cand {name}"), &c1[idx], &c0[idx])?;
            }
            if (WARM..trials).contains(&step) && host[1].last() < host[0].last() {
                wins += 1;
            }
        }
        if timed {
            for ((label, wall), active) in labels.into_iter().zip(host).zip(drain) {
                compute::report_distribution(&format!("{label} host"), wall);
                compute::report_distribution(&format!("{label} submit-to-drain"), active);
            }
            println!("PASS {wins}/{TIMED} reduction-pipeline host wins ({case:?})");
        }

        // Attributed per-dispatch queue capture on both arms in balanced order.
        let attr_buf = build_trial_buffers(case, &steps, &self.oracle_a, 991)?;
        let mut attr_out: [Option<[Vec<u8>; 4]>; 2] = [None, None];
        for arm in [0usize, 1].map(|a| a ^ usize::from(reverse)) {
            let ranks = if arm == 0 {
                ctrl_ranks.as_slice()
            } else {
                cand_ranks.as_slice()
            };
            attr_out[arm] = Some(self.audit_attributed(
                s,
                &AttributedArm {
                    case,
                    steps: &steps,
                    label: labels[arm],
                    plan: &plans[arm],
                    expected_ranks: ranks,
                    mme_wds,
                },
                &attr_buf,
            )?);
        }
        let [Some(a0), Some(a1)] = attr_out else {
            return Err("missing attributed arm output".into());
        };
        for (idx, name) in ["scratch", "multi_bf16", "multi_fp32", "multi_tpc"]
            .into_iter()
            .enumerate()
        {
            check_bytes_eq(
                &format!("{case:?} attr ctrl-vs-cand {name}"),
                &a1[idx],
                &a0[idx],
            )?;
        }

        for p in plans {
            s.verify_program(&p)?;
            s.release(p)?;
        }
        Ok(())
    }
}

/// Matched live qualification driver for `DagSession::prepare_reduction_pipeline`.
pub fn reduction_pipeline_sweep(path: &Path, reverse: bool, smoke: bool) -> Result<()> {
    let text = fs::read(path)?;
    let kernel = BF16_ADD.authenticate(Kernel::binary(&text)?)?;
    let (oracle_a, b_oracle_body) = verify_oracle_inputs_ready()?;
    let b_exact_body = build_b_exact()?;
    let b_expand_body = build_b_expand()?;
    let b_fold_body = build_b_fold()?;
    let b_id64_body = build_b_id64()?;

    let config = DagConfig {
        hbm_bytes: 64 << 20,
        shared_bytes: 16 << 20,
    };
    let mut s = DagSession::open(config)?;
    let code = s.stage_kernel(&kernel)?;

    let alloc_upload_weight =
        |s: &mut DagSession, name: &str, body: &[u8]| -> Result<(ResidentBuffer, Vec<u8>)> {
            let img = guarded(body);
            let buf = s.alloc_hbm(img.len() as u64)?;
            s.upload(buf, &img)?;
            check_bytes_eq(&format!("{name} upload"), &s.download(buf)?, &img)?;
            Ok((buf, img))
        };
    let (b_oracle, b_oracle_img) = alloc_upload_weight(&mut s, "b_oracle", &b_oracle_body)?;
    let (b_exact, b_exact_img) = alloc_upload_weight(&mut s, "b_exact", &b_exact_body)?;
    let (b_expand, b_expand_img) = alloc_upload_weight(&mut s, "b_expand", &b_expand_body)?;
    let (b_fold, b_fold_img) = alloc_upload_weight(&mut s, "b_fold", &b_fold_body)?;
    let (b_id64, b_id64_img) = alloc_upload_weight(&mut s, "b_id64", &b_id64_body)?;

    let scratch = s.alloc_sram((NUM_SLOTS * SLOT_PITCH) as u64)?;
    let multi_a = s.alloc_sram((MULTI_A_BYTES + 2 * GUARD) as u64)?;
    let multi_bf16 = s.alloc_sram((MULTI_BF16_BYTES + 2 * GUARD) as u64)?;
    let multi_fp32 = s.alloc_sram((MULTI_FP32_BYTES + 2 * GUARD) as u64)?;
    let multi_tpc = s.alloc_sram((MULTI_TPC_BYTES + 2 * GUARD) as u64)?;

    let fixture = Fixture {
        kernel: &kernel,
        code,
        oracle_a,
        b_oracle,
        b_exact,
        b_expand,
        b_fold,
        b_id64,
        scratch,
        multi_a,
        multi_bf16,
        multi_fp32,
        multi_tpc,
    };

    let free = s.free_command_pages();
    let pi = s.compute_pi();
    let cases = if smoke {
        Case::smoke_cases()
    } else {
        Case::full_cases()
    };
    for &case in &cases {
        fixture.compare(&mut s, case, reverse, smoke)?;
    }

    let bytes = s.compute_pi().wrapping_sub(pi);
    if (!smoke && u64::from(bytes) <= CCB) || s.free_command_pages() != free {
        return Err(format!(
            "reduction-pipeline rollover (PI+{bytes}) or page reclamation (free {} != {free}) failed",
            s.free_command_pages()
        )
        .into());
    }
    for (name, buf, img) in [
        ("b_oracle", b_oracle, &b_oracle_img),
        ("b_exact", b_exact, &b_exact_img),
        ("b_expand", b_expand, &b_expand_img),
        ("b_fold", b_fold, &b_fold_img),
        ("b_id64", b_id64, &b_id64_img),
    ] {
        check_bytes_eq(&format!("{name} post-check"), &s.download(buf)?, img)?;
    }
    s.check_kernel_image(code, &kernel.image())?;
    println!(
        "PASS reduction-pipeline sweep smoke={smoke} reverse={reverse} cases={} PI+{bytes}, CG {:?}",
        cases.len(),
        s.completions()
    );
    s.close()
}
