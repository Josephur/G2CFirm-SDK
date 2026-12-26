// SPDX-License-Identifier: MIT OR Apache-2.0
//! Live HL-225 correctness and counterbalanced timing harness for
//! `mixed_bank_reuse`. Never called in `offline` or `preflight` modes.
//!
//! Enforces a wall-clock deadline (`<= 60 s`) and drains/closes `DagSession`
//! cleanly on every exit path.

use super::work::{
    Cli, Layout, PAD, Result, RoundData, build_hbm_program_nodes, build_round_nodes,
    build_sram_reuse_program_nodes, poison_bytes, validate_device_span,
};
use g2cf_exec::{
    kernel::Kernel,
    runtime::{
        self,
        dag::{
            DagConfig, DagSession, MAX_COMPACT_SHARED_BYTES, MIN_SHARED_BYTES, PreparedDag,
            ResidentBuffer, RunReport,
        },
    },
};
use std::time::{Duration, Instant};

type LiveOutcome = std::result::Result<(), (u8, Box<dyn std::error::Error>)>;

/// Verify the `compact-sram-b` image and SCAL override without opening a card.
pub fn preflight() -> Result<()> {
    runtime::dag_sram_b_preflight()?;
    println!("PASS preflight (compact-sram-b)");
    Ok(())
}

fn check_deadline(deadline: Instant, stage: &str) -> LiveOutcome {
    if Instant::now() >= deadline {
        return Err((
            3,
            format!("wall-clock time limit reached before {stage}").into(),
        ));
    }
    Ok(())
}

fn compare_bytes(got: &[u8], want: &[u8], label: &str) -> std::result::Result<(), String> {
    if got == want {
        return Ok(());
    }
    let diffs = got.iter().zip(want).filter(|(a, b)| a != b).count();
    let first = got.iter().zip(want).position(|(a, b)| a != b);
    Err(format!(
        "{label}: {diffs} of {} bytes differ (first at {first:?})",
        want.len()
    ))
}

fn percentile_us(samples: &[Duration], p: f64) -> f64 {
    let mut v: Vec<u128> = samples.iter().map(Duration::as_nanos).collect();
    v.sort_unstable();
    let n = v.len();
    if n == 0 {
        return 0.0;
    }
    if (p - 0.5).abs() < 1e-9 {
        let mid = n / 2;
        return (v[mid] + v[(n - 1) / 2]) as f64 / 2000.0;
    }
    let idx = ((n as f64 - 1.0) * p).round().clamp(0.0, (n - 1) as f64) as usize;
    v[idx] as f64 / 1000.0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Form {
    Separate,
    Hbm,
    SramReuse,
}

impl Form {
    fn name(self) -> &'static str {
        match self {
            Self::Separate => "separate",
            Self::Hbm => "hbm",
            Self::SramReuse => "sram-reuse",
        }
    }
}

struct LiveBench {
    session: DagSession,
    layout: Layout,
    hbm: ResidentBuffer,
    sram: ResidentBuffer,
    routes: ResidentBuffer,
    rounds_data: Vec<RoundData>,
    route_bytes: Vec<u8>,
    separate: Vec<PreparedDag>,
    hbm_prog: PreparedDag,
    sram_prog: PreparedDag,
    expected_patched: u32,
    expected_skipped: u32,
    free_pages_before: usize,
}

impl LiveBench {
    fn open_and_prepare(cfg: &Cli, deadline: Instant) -> std::result::Result<Self, (u8, Box<dyn std::error::Error>)> {
        preflight().map_err(|e| (1, e))?;
        check_deadline(deadline, "open")?;

        let layout = Layout::compute(cfg).map_err(|e| (1, e))?;
        let plan = cfg.unpack_plan().map_err(|e| (1, e))?;
        let text = plan.emit().map_err(|e| (1, e.into()))?;
        let auth = plan
            .authenticate(Kernel::binary(&text).map_err(|e| (1, e.into()))?)
            .map_err(|e| (1, e.into()))?;

        // Conservative command arena sizing based on total nodes across all 3 forms.
        let total_nodes = 3 * cfg.rounds * (1 + cfg.trains_per_round);
        let est_shared = (((total_nodes as u64) * 32 * PAD) + (4 << 20))
            .next_multiple_of(1 << 20)
            .clamp(MIN_SHARED_BYTES, MAX_COMPACT_SHARED_BYTES);
        let config = DagConfig {
            hbm_bytes: (layout.hbm_total + (16 << 20)).next_multiple_of(PAD),
            shared_bytes: est_shared,
        };
        config.validate_compact().map_err(|e| (1, e))?;

        let mut session = DagSession::open_compact_mme_sram_b(config).map_err(|e| (2, e))?;
        let setup = (|session: &mut DagSession| -> Result<_> {
            let hbm = session.alloc_hbm_aligned(layout.hbm_total, PAD)?;
            let sram = session.alloc_sram_aligned(layout.sram_total, PAD)?;
            let routes = session.alloc_compact_routes(cfg.route_bytes())?;
            validate_device_span(hbm.span(), "live hbm")?;
            validate_device_span(sram.span(), "live sram")?;
            validate_device_span(routes.span(), "live routes")?;

            let code = session.stage_kernel(&auth)?;
            let free_pages_before = session.free_command_pages();

            // Generate and upload per-round distinct random inputs and route words.
            let mut rounds_data = Vec::with_capacity(cfg.rounds);
            let mut route_bytes = vec![0u8; cfg.route_bytes() as usize];
            let mut expected_patched = 0u32;
            let mut expected_skipped = 0u32;
            let mut route_cursor = 0usize;
            for r in 0..cfg.rounds {
                let rd = RoundData::generate(cfg, r);
                session.upload_range(hbm, layout.source_off[r], &rd.source)?;
                session.upload_range(hbm, layout.scale_off[r], &rd.scales)?;
                for t in 0..cfg.trains_per_round {
                    session.upload_range(hbm, layout.a_off[r][t], &rd.a[t])?;
                }
                for &w in &rd.routes {
                    route_bytes[route_cursor..route_cursor + 4].copy_from_slice(&w.to_le_bytes());
                    route_cursor += 4;
                }
                expected_patched += rd.expected_patched;
                expected_skipped += rd.expected_skipped;
                rounds_data.push(rd);
            }
            session.upload(routes, &route_bytes)?;

            let hbm_span = hbm.span();
            let sram_span = sram.span();
            let routes_span = routes.span();
            let banks = layout.sram_banks(cfg, sram_span)?;

            // Form 1: separate write-once program per round.
            let mut separate = Vec::with_capacity(cfg.rounds);
            for r in 0..cfg.rounds {
                let prog = session.prepare_tiled_mixed_pipeline(|b| {
                    build_round_nodes(
                        cfg,
                        &layout,
                        hbm_span,
                        sram_span,
                        routes_span,
                        r,
                        |t, sp, c| b.tpc_launch(code, &auth, t, &[], sp, c),
                    )
                })?;
                separate.push(prog);
            }

            // Form 2: one write-once HBM program.
            let hbm_prog = session.prepare_tiled_mixed_pipeline(|b| {
                build_hbm_program_nodes(cfg, &layout, hbm_span, routes_span, |t, sp, c| {
                    b.tpc_launch(code, &auth, t, &[], sp, c)
                })
            })?;

            // Form 3: one alternating two-SRAM-bank reusing program.
            let sram_prog = session.prepare_tiled_mixed_pipeline_reusing(&banks, |b| {
                let raw = build_sram_reuse_program_nodes(
                    cfg,
                    &layout,
                    hbm_span,
                    sram_span,
                    routes_span,
                    |t, sp, c| b.tpc_launch(code, &auth, t, &[], sp, c),
                )?;
                b.with_tiled_reuse(raw, &banks)
            })?;

            if cfg.reports {
                session.set_mme_completion_reports(true)?;
            }
            if cfg.profiles {
                let mut all: Vec<&PreparedDag> = separate.iter().collect();
                all.push(&hbm_prog);
                all.push(&sram_prog);
                session.install_compact_profiles(&all)?;
            }

            println!(
                "PREPARED separate={} progs (pages={}), hbm (pages={}, credits={}, windows={:?}), sram-reuse (pages={}, credits={}, windows={:?})",
                separate.len(),
                separate.iter().map(PreparedDag::command_pages).sum::<usize>(),
                hbm_prog.command_pages(),
                hbm_prog.increments(),
                hbm_prog.window_increments(),
                sram_prog.command_pages(),
                sram_prog.increments(),
                sram_prog.window_increments(),
            );
            Ok((
                hbm,
                sram,
                routes,
                rounds_data,
                route_bytes,
                separate,
                hbm_prog,
                sram_prog,
                expected_patched,
                expected_skipped,
                free_pages_before,
            ))
        })(&mut session);

        match setup {
            Ok((
                hbm,
                sram,
                routes,
                rounds_data,
                route_bytes,
                separate,
                hbm_prog,
                sram_prog,
                expected_patched,
                expected_skipped,
                free_pages_before,
            )) => Ok(Self {
                session,
                layout,
                hbm,
                sram,
                routes,
                rounds_data,
                route_bytes,
                separate,
                hbm_prog,
                sram_prog,
                expected_patched,
                expected_skipped,
                free_pages_before,
            }),
            Err(e) => {
                let _ = session.close();
                Err((2, e))
            }
        }
    }

    fn poison_outputs_and_scratch(&mut self, cfg: &Cli, tag: u64) -> Result<()> {
        for r in 0..cfg.rounds {
            // Poison HBM unpack bank and its guards.
            let bank_start = self.layout.hbm_bank_off[r] - PAD;
            let bank_len = cfg.bank_bytes() + 2 * PAD;
            let p = poison_bytes(bank_len, tag ^ ((r as u64) << 16) ^ 0x1111);
            self.session.upload_range(self.hbm, bank_start, &p)?;
            for t in 0..cfg.trains_per_round {
                let (at, len) = self.layout.guarded_output(cfg, r, t);
                let p = poison_bytes(len, tag ^ ((r as u64) << 16) ^ (t as u64));
                self.session.upload_range(self.hbm, at, &p)?;
            }
        }
        // Poison entire SRAM allocation (both banks and guards).
        let sram_p = poison_bytes(self.layout.sram_total, tag ^ 0x5555_aaaa);
        self.session.upload(self.sram, &sram_p)?;
        Ok(())
    }

    fn read_all_guarded_outputs(&mut self, cfg: &Cli) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        for r in 0..cfg.rounds {
            for t in 0..cfg.trains_per_round {
                let (at, len) = self.layout.guarded_output(cfg, r, t);
                out.extend_from_slice(&self.session.download_range(self.hbm, at, len)?);
            }
        }
        Ok(out)
    }

    fn check_inputs_untouched(&mut self, cfg: &Cli) -> Result<()> {
        let got_routes = self.session.download(self.routes)?;
        compare_bytes(&got_routes, &self.route_bytes, "routes")?;
        for r in 0..cfg.rounds {
            let rd = &self.rounds_data[r];
            let got_src =
                self.session
                    .download_range(self.hbm, self.layout.source_off[r], cfg.source_bytes())?;
            compare_bytes(&got_src, &rd.source, &format!("round {r} source"))?;
            let got_sc =
                self.session
                    .download_range(self.hbm, self.layout.scale_off[r], cfg.scale_bytes())?;
            compare_bytes(&got_sc, &rd.scales, &format!("round {r} scales"))?;
            for t in 0..cfg.trains_per_round {
                let got_a =
                    self.session
                        .download_range(self.hbm, self.layout.a_off[r][t], cfg.a_bytes())?;
                compare_bytes(&got_a, &rd.a[t], &format!("round {r} train {t} A"))?;
            }
        }
        Ok(())
    }

    /// Execute one form, verify exact MME ARC counters and zero faults, and
    /// return `(host_wall, summed_submit_to_drain)`.
    fn run_form(&mut self, form: Form) -> Result<(Duration, Duration)> {
        let before = self.session.mme_counters()?;
        let t0 = Instant::now();
        let reports: Vec<RunReport> = match form {
            Form::Separate => {
                let refs: Vec<&PreparedDag> = self.separate.iter().collect();
                self.session.run_sequence(&refs)?
            }
            Form::Hbm => vec![self.session.run(&self.hbm_prog)?],
            Form::SramReuse => vec![self.session.run(&self.sram_prog)?],
        };
        let wall = t0.elapsed();
        let after = self.session.mme_counters()?;

        let mut patched = 0u32;
        let mut skipped = 0u32;
        let mut passthrough = 0u32;
        let mut drain = Duration::ZERO;
        for r in &reports {
            patched += r.mme_patched;
            skipped += r.mme_skipped;
            passthrough += r.mme_passthrough;
            drain += r.submit_to_drain;
            if r.sobs[2..] != [0; 6] {
                return Err(format!("{}: unexpected extra SOBs {:?}", form.name(), r.sobs).into());
            }
        }
        if (patched, skipped, passthrough) != (self.expected_patched, self.expected_skipped, 0) {
            return Err(format!(
                "{}: report MME totals ({patched}, {skipped}, {passthrough}) != expected ({}, {}, 0)",
                form.name(),
                self.expected_patched,
                self.expected_skipped
            )
            .into());
        }
        for (a, b) in before.iter().flatten().zip(after.iter().flatten()) {
            let dp = b.patched_count.wrapping_sub(a.patched_count);
            let ds = b.skipped_count.wrapping_sub(a.skipped_count);
            let dt = b.passthrough_count.wrapping_sub(a.passthrough_count);
            if b.fault_code != 0
                || (dp, ds, dt) != (self.expected_patched, self.expected_skipped, 0)
            {
                return Err(format!(
                    "{}: ARC {} counters ({dp}, {ds}, {dt}) fault={}",
                    form.name(),
                    b.arc_num,
                    b.fault_code
                )
                .into());
            }
        }
        Ok((wall, drain))
    }

    fn verify_all_forms(&mut self, cfg: &Cli, deadline: Instant) -> LiveOutcome {
        // Poison with one shared seed before each form so guards match identically too.
        let guard_tag = cfg.seed ^ 0xa5a5_5a5a_dead_beef;
        check_deadline(deadline, "check hbm")?;
        self.poison_outputs_and_scratch(cfg, guard_tag)
            .map_err(|e| (2u8, e))?;
        self.run_form(Form::Hbm).map_err(|e| (2u8, e))?;
        let reference = self.read_all_guarded_outputs(cfg).map_err(|e| (2u8, e))?;

        // Check SRAM-reuse against write-once HBM (byte-for-byte including 4 KiB guards).
        check_deadline(deadline, "check sram-reuse")?;
        self.poison_outputs_and_scratch(cfg, guard_tag)
            .map_err(|e| (2u8, e))?;
        self.run_form(Form::SramReuse).map_err(|e| (2u8, e))?;
        let got_sram = self.read_all_guarded_outputs(cfg).map_err(|e| (2u8, e))?;
        compare_bytes(&got_sram, &reference, "sram-reuse vs hbm")
            .map_err(|e| (2u8, e.into()))?;

        // Check SRAM guards untouched after sram-reuse.
        let sram_img = self.session.download(self.sram).map_err(|e| (2u8, e))?;
        let sram_poison = poison_bytes(self.layout.sram_total, guard_tag ^ 0x5555_aaaa);
        for &bank_off in &self.layout.sram_bank_off {
            let pre = (bank_off - PAD) as usize..bank_off as usize;
            let post = (bank_off + cfg.bank_bytes()) as usize
                ..(bank_off + cfg.bank_bytes() + PAD) as usize;
            compare_bytes(&sram_img[pre.clone()], &sram_poison[pre], "sram pre-guard")
                .map_err(|e| (2u8, e.into()))?;
            compare_bytes(&sram_img[post.clone()], &sram_poison[post], "sram post-guard")
                .map_err(|e| (2u8, e.into()))?;
        }

        // Check separate programs against write-once HBM.
        check_deadline(deadline, "check separate")?;
        self.poison_outputs_and_scratch(cfg, guard_tag)
            .map_err(|e| (2u8, e))?;
        self.run_form(Form::Separate).map_err(|e| (2u8, e))?;
        let got_sep = self.read_all_guarded_outputs(cfg).map_err(|e| (2u8, e))?;
        compare_bytes(&got_sep, &reference, "separate vs hbm")
            .map_err(|e| (2u8, e.into()))?;

        self.check_inputs_untouched(cfg).map_err(|e| (2u8, e))?;
        println!(
            "CHECK PASS: {} guarded output bytes matched exactly across hbm, sram-reuse, and separate (patched={}, skipped={})",
            reference.len(),
            self.expected_patched,
            self.expected_skipped
        );
        Ok(())
    }

    /// Always verify programs, release command pages, evict profiles, and close
    /// the session cleanly so queues are drained on every exit path.
    fn finish(mut self, cfg: &Cli, check_clean: bool) -> Result<()> {
        let mut err: Option<Box<dyn std::error::Error>> = None;
        let mut record = |r: Result<()>| {
            if let Err(e) = r {
                if err.is_none() {
                    err = Some(e);
                }
            }
        };
        if check_clean {
            if cfg.profiles {
                record(self.session.evict_compact_profiles());
            }
            if cfg.reports {
                record(self.session.set_mme_completion_reports(false));
            }
            for p in self
                .separate
                .into_iter()
                .chain([self.hbm_prog, self.sram_prog])
            {
                record(self.session.verify_program(&p));
                record(self.session.release(p));
            }
            if self.session.free_command_pages() != self.free_pages_before {
                record(Err("command pages leaked after release".into()));
            }
        }
        record(self.session.close());
        match err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

pub fn check(cfg: &Cli) -> LiveOutcome {
    let deadline = Instant::now() + Duration::from_secs(cfg.time_limit_secs);
    let mut bench = LiveBench::open_and_prepare(cfg, deadline)?;
    let res = bench.verify_all_forms(cfg, deadline);
    let close_res = bench.finish(cfg, res.is_ok());
    res?;
    close_res.map_err(|e| (2u8, e))?;
    println!("PASS check");
    Ok(())
}

pub fn time(cfg: &Cli) -> LiveOutcome {
    let deadline = Instant::now() + Duration::from_secs(cfg.time_limit_secs);
    let mut bench = LiveBench::open_and_prepare(cfg, deadline)?;

    let body = (|| -> LiveOutcome {
        // Always prove exact outputs across all three forms before timing.
        bench.verify_all_forms(cfg, deadline)?;

        const FWD: [Form; 3] = [Form::Separate, Form::Hbm, Form::SramReuse];
        const REV: [Form; 3] = [Form::SramReuse, Form::Hbm, Form::Separate];

        for w in 0..cfg.warmups {
            check_deadline(deadline, &format!("warmup {w}"))?;
            let order = if w % 2 == 0 { FWD } else { REV };
            for form in order {
                bench.run_form(form).map_err(|e| (2u8, e))?;
            }
        }

        // Timed pairs: each pair runs BOTH forward and reverse orders so every
        // form is measured identically in both directions.
        let mut wall_fwd: [Vec<Duration>; 3] = Default::default();
        let mut wall_rev: [Vec<Duration>; 3] = Default::default();
        let mut drain_fwd: [Vec<Duration>; 3] = Default::default();
        let mut drain_rev: [Vec<Duration>; 3] = Default::default();

        for iter in 0..cfg.iters {
            check_deadline(deadline, &format!("timed pair {iter} forward"))?;
            for form in FWD {
                let (w, d) = bench.run_form(form).map_err(|e| (2u8, e))?;
                wall_fwd[form as usize].push(w);
                drain_fwd[form as usize].push(d);
            }
            check_deadline(deadline, &format!("timed pair {iter} reverse"))?;
            for form in REV {
                let (w, d) = bench.run_form(form).map_err(|e| (2u8, e))?;
                wall_rev[form as usize].push(w);
                drain_rev[form as usize].push(d);
            }
        }

        // Post-timing exact correctness re-check.
        bench.verify_all_forms(cfg, deadline)?;

        println!("TIMING ({} paired forward+reverse iterations, us):", cfg.iters);
        println!(
            "{:<12} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}",
            "form", "fwd_wall50", "rev_wall50", "fwd_drn50", "rev_drn50", "all_drn50", "all_drn95"
        );
        for form in FWD {
            let idx = form as usize;
            let mut all_drain = drain_fwd[idx].clone();
            all_drain.extend_from_slice(&drain_rev[idx]);
            println!(
                "{:<12} {:>10.2} {:>10.2} {:>10.2} {:>10.2} {:>10.2} {:>10.2}",
                form.name(),
                percentile_us(&wall_fwd[idx], 0.5),
                percentile_us(&wall_rev[idx], 0.5),
                percentile_us(&drain_fwd[idx], 0.5),
                percentile_us(&drain_rev[idx], 0.5),
                percentile_us(&all_drain, 0.5),
                percentile_us(&all_drain, 0.95),
            );
        }
        Ok(())
    })();

    let close_res = bench.finish(cfg, body.is_ok());
    body?;
    close_res.map_err(|e| (2u8, e))?;
    println!("PASS time");
    Ok(())
}
