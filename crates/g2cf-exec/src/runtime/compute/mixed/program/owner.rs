// SPDX-License-Identifier: MIT OR Apache-2.0
//! Live exclusive V5 `ProgramOwner` with concurrent generation-protected
//! host ring streaming, H6 LUT installation + readback verification, Compact
//! Mode 3 MME configuration (`ROUTER_SYNC_SOB`), Mode 5 TPC cluster dispatch,
//! and fail-closed terminal verification & fault drain retention.
use super::stream::StreamRing;
use super::*;
use crate::packets::h6::H6Plan;
use std::io::Write;
use std::sync::atomic::{Ordering, fence};
use std::time::Instant;
mod dispatch;
mod sram;
mod verify;

fn covered_pages(data: Span, span: Span) -> Result<std::ops::Range<usize>> {
    if !data.contains(span) {
        return Err("initial data escapes the V5 data reservation".into());
    }
    let start = span.address() - data.address();
    let end = (start + span.bytes()).div_ceil(PAGE);
    Ok(usize::try_from(start / PAGE)?..usize::try_from(end)?)
}

// Host-paced SRAM transfers bypass the scheduler's trace, but consume
// the same physical issue counter as the gated feedback ring.
fn preflight_edma_issues(scheduled: u32, worker: u32, limit: u32, per_step: u32) -> Result<()> {
    let issues = limit
        .checked_mul(per_step)
        .ok_or("eDMA issue budget overflow")?;
    scheduled
        .checked_add(issues)
        .ok_or("eDMA session counter exhausted")?;
    if worker < scheduled || !edma::ring_budget(worker, issues) {
        return Err("invalid eDMA worker issue budget".into());
    }
    Ok(())
}

/// Exclusive live session for V5 multi-operation autonomous programs.
///
/// Any device fault permanently latches `failed = true` and blocks further
/// admission until the session closes cleanly after proving device drain.
pub struct ProgramOwner<'a> {
    io: Mailbox<'a>,
    sync: Resources,
    pair: Pair,
    workers: Vec<edma::Worker>,
    engines: Vec<tpc_live::Engine>,
    layout: ProgramLayout,
    ci: [u32; wire::WORKERS],
    tpc_gen: u32,
    edma_gen: u32,
    total_steps: u32,
    total_edma: u32,
    total_mme_ops: u32,
    total_tpc_ops: u32,
    total_mme_wds: u32,
    h6_verified: bool,
    initialized: Vec<bool>,
    sram_initialized: Vec<bool>,
    sync_configured: bool,
    failed: bool,
    installed: Option<(std::sync::Arc<Resident>, bool)>,
}

/// Acquire one fresh, exclusively leased SCAL context for V5 autonomous programs.
///
/// Requires the pinned V5 scheduler, TPC Mode 5, Compact MME and eDMA ring set.
/// SCAL can change SIGINT, SIGTERM and SIGPIPE even on failed opens.
/// Register [crate::runtime::install_signal_restore_hook] before preflight
/// to restore the application policy before `f` and during cleanup.
pub fn with_program_owner<T>(
    shared_bytes: u64,
    with_h6: bool,
    f: impl FnOnce(&mut ProgramOwner<'_>) -> Result<T>,
) -> Result<T> {
    with_profile(shared_bytes, with_h6, Images::SchedulerProgram, f)
}

/// Open a separate V5 profile with the SRAM B and pitched Compact MME
/// image. The aperture belongs to the exclusive owner for its entire life.
/// See [with_program_owner] for signal handling before `f` and on return.
pub fn with_sram_program_owner<T>(
    shared_bytes: u64,
    with_h6: bool,
    f: impl FnOnce(&mut ProgramOwner<'_>) -> Result<T>,
) -> Result<T> {
    with_profile(shared_bytes, with_h6, Images::SchedulerProgramSram, f)
}

pub(in crate::runtime) fn with_profile<T>(
    shared_bytes: u64,
    with_h6: bool,
    images: Images,
    f: impl FnOnce(&mut ProgramOwner<'_>) -> Result<T>,
) -> Result<T> {
    if !(PAGE..=1 << 28).contains(&shared_bytes) || !shared_bytes.is_multiple_of(PAGE) {
        return Err("invalid V5 shared HBM allocation".into());
    }
    let s = Session::acquire_sized(images, 32 << 20, shared_bytes)?;
    let result = in_session(
        &s,
        with_h6,
        matches!(images, Images::SchedulerProgramSram),
        f,
    );
    s.dev.finish(result)
}

// Also used by the isolated combined image qualification. No stock CCB
// may be submitted when the private transport rings own the PCIe workers.
pub(super) fn in_session<T>(
    session: &Session,
    with_h6: bool,
    with_sram: bool,
    f: impl FnOnce(&mut ProgramOwner<'_>) -> Result<T>,
) -> Result<T> {
    let mut owner = ProgramOwner::open(session, with_h6, with_sram)?;
    let result = f(&mut owner);
    let close = owner.verify_idle();
    let value = result?;
    close?;
    Ok(value)
}

fn tpc_trigger_page() -> Result<Vec<u8>> {
    let mut ecb = bytes(&packets::tpc_ecb(272)?);
    ecb.resize(PAGE as usize, 0);
    Ok(ecb)
}

impl<'a> ProgramOwner<'a> {
    fn open(session: &'a Session, with_h6: bool, with_sram: bool) -> Result<Self> {
        let dev = &session.dev;
        let sync = Resources::discover(dev)?;
        dev.check_chain_pools()?;
        let pair = Pair::open(dev, MmeLayout::Compact)?;
        let workers = edma::discover(dev, g2cf_proto::edma::STREAM_CAPS)?;
        let engines = tpc_live::Engine::discover(dev, tpc_indirect::PROGRAM_CAPS)?;
        let expected_caps = if with_sram {
            mme::pair::SRAM_B_CAPS
        } else {
            g2cf_proto::mme_indirect::CAP_ALL
        };
        if sync.all_counters() != [0; 8]
            || workers.len() != 5
            || engines.len() != 24
            || pair.read()?.iter().any(|c| {
                c.caps & !mme::pair::LATER_CAPS != expected_caps
                    || c.cfg_seq
                        | c.mode
                        | c.wd_seq
                        | c.patched_count
                        | c.skipped_count
                        | c.passthrough_count
                        != 0
            })
        {
            return Err("non-idle V5 worker at boot".into());
        }
        let mut io = Mailbox::with_caps(session, wire::PROGRAM_CAPS)?;
        let ci = io.audit()?;
        let layout = if with_sram {
            let l = ProgramLayout::with_sram(session.shared_span()?, with_h6)?;
            if l.sram != Some(session.sram) {
                return Err("V5 SRAM aperture mismatch".into());
            }
            l
        } else {
            ProgramLayout::new(session.shared_span()?, with_h6)?
        };
        Ok(Self {
            io,
            sync,
            pair,
            workers,
            engines,
            layout,
            ci,
            tpc_gen: 0,
            edma_gen: 0,
            total_steps: 0,
            total_edma: 0,
            total_mme_ops: 0,
            total_tpc_ops: 0,
            total_mme_wds: 0,
            h6_verified: false,
            initialized: vec![false; (layout.data.bytes() / PAGE) as usize],
            sram_initialized: vec![false; layout.sram.map_or(0, |s| (s.bytes() / PAGE) as usize)],
            sync_configured: false,
            failed: false,
            installed: None,
        })
    }

    fn checked<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        if std::mem::replace(&mut self.failed, true) {
            return Err("failed V5 scheduler session".into());
        }
        let result = f(self)?;
        self.failed = false;
        Ok(result)
    }

    pub fn layout(&self) -> ProgramLayout {
        self.layout
    }

    /// Capability bits read and validated at scheduler discovery.
    pub fn scheduler_caps(&self) -> u32 {
        self.io.caps()
    }

    /// Stage the 819,200-byte H6 lookup table into `layout.h6`, install all
    /// 24 x 8 TPC LUT registers via `LOOP_H6_INSTALL`, and verify the full
    /// 768-byte hardware readback against the requested per-rank bindings.
    pub fn install_h6(&mut self, table_bytes: &[u8]) -> Result<()> {
        self.checked(|s| {
            let h6 = s
                .layout
                .h6
                .ok_or("ProgramOwner was opened without with_h6 = true")?;
            tpc::Coefficients::verify(tpc::H6_VERSION, table_bytes)?;
            let plan = H6Plan::new(h6, s.io.session.tpc_engine_ids()?)?;
            s.io.put(h6, table_bytes)?;
            s.io.set_flag_page(s.layout.flag)?;
            let cmd = wire::H6InstallCmd {
                h6_base: h6.address(),
            }
            .encode(s.io.next()?)
            .map_err(|e| e.to_string())?;
            s.io.send(cmd)?;
            s.io.check(s.layout.flag)?;
            let readback = s.io.stage_readback(wire::H6_READBACK_BYTES)?;
            let _verified = plan.verify(&readback)?;
            s.h6_verified = true;
            Ok(())
        })
    }

    /// Configure the 3 private SM2 V5 monitors (`mme->mme_receipt`,
    /// `tpc->tpc_receipt`, `tpc->route_sob`) via `LOOP_SYNC_CONFIG`.
    pub fn configure_sync(&mut self) -> Result<()> {
        self.checked(|s| {
            s.io.set_flag_page(s.layout.flag)?;
            let cmd = wire::SyncCmd::encode_config(ProgramLayout::sync_pool(), s.io.next()?)
                .map_err(|e| e.to_string())?;
            s.io.send(cmd)?;
            s.io.check(s.layout.flag)?;
            s.sync_configured = true;
            Ok(())
        })
    }

    /// Verify exact terminal private SOB values and clear all 7 private SOBs
    /// back to zero via `LOOP_SYNC_CLEAR`.
    pub fn clear_sync(&mut self, expected: [u32; 7]) -> Result<()> {
        self.checked(|s| {
            s.io.set_flag_page(s.layout.flag)?;
            let cmd = wire::SyncCmd {
                sync: ProgramLayout::sync_pool(),
                expected,
            }
            .encode_clear(s.io.next()?)
            .map_err(|e| e.to_string())?;
            s.io.send(cmd)?;
            s.io.check(s.layout.flag)?;
            if s.sync.all_counters() != [0; 8] {
                return Err(format!(
                    "SM2 counters nonzero after LOOP_SYNC_CLEAR: {:?}",
                    s.sync.all_counters()
                )
                .into());
            }
            Ok(())
        })
    }

    /// Stage caller data into `layout.data` (or any page-aligned subspan).
    /// Remaining bytes are zero-filled. Data survives program replays,
    /// including rows left untouched by an inactive Compact slot.
    pub fn put_data(&mut self, span: Span, data: &[u8]) -> Result<()> {
        self.checked(|s| {
            if !s.layout.data.contains(span) {
                return Err("put_data target escapes layout.data".into());
            }
            s.io.put(span, data)?;
            s.initialized[covered_pages(s.layout.data, span)?].fill(true);
            Ok(())
        })
    }

    /// Read back caller data from `layout.data` via `LOOP_READ`.
    pub fn get_data(&mut self, span: Span) -> Result<Vec<u8>> {
        self.checked(|s| {
            if !s.layout.data.contains(span) {
                return Err("get_data source escapes layout.data".into());
            }
            s.io.get(span)
        })
    }

    fn edma_issued(&self) -> Result<u32> {
        self.workers
            .first()
            .map(edma::Worker::issued)
            .ok_or("missing V5 eDMA worker".into())
    }

    fn preflight(
        &mut self,
        prog: &CompiledProgram,
        options: ProgramOptions,
    ) -> Result<Option<Vec<u8>>> {
        if prog.layout != self.layout {
            return Err("CompiledProgram layout does not match this ProgramOwner".into());
        }
        if prog.needs_h6 && !self.h6_verified {
            return Err("program requires H6 LUTs: call install_h6() first".into());
        }
        for &span in &prog.initial_data {
            if let Some(sram) = self.layout.sram.filter(|s| s.contains(span)) {
                if !self.sram_initialized[covered_pages(sram, span)?]
                    .iter()
                    .all(|v| *v)
                {
                    return Err("initialize all V5 SRAM pages with put_sram before launch".into());
                }
                continue;
            }
            if !self.initialized[covered_pages(self.layout.data, span)?]
                .iter()
                .all(|v| *v)
            {
                return Err("initialize every input and Compact output page with put_data before starting V5".into());
            }
        }
        // Refuse invalid options and exhausted credit/counter budgets
        // before publishing a generation to any worker.
        let _ = prog.encode_commands(1, options)?;
        let _ = self
            .total_mme_wds
            .checked_add(prog.limit * prog.counts.max_wds_per_step)
            .filter(|&n| n <= wire::SESSION_STEPS)
            .ok_or("V5 session WD budget exhausted")?;
        let _ = self
            .total_tpc_ops
            .checked_add(prog.limit * prog.counts.tpc_per_step)
            .filter(|x| x.checked_mul(wire::TPC_BYTES).is_some())
            .ok_or("TPC queue budget exhausted")?;
        let _ = self
            .total_steps
            .checked_add(prog.limit)
            .ok_or("V5 session step wrap")?;
        let edma_gen = if prog.has_edma {
            preflight_edma_issues(
                self.total_edma,
                self.edma_issued()?,
                prog.limit,
                prog.counts.edma_per_step,
            )?;
            self.edma_gen.checked_add(1).ok_or("eDMA generation wrap")?
        } else {
            0
        };
        let edma_image = prog.edma_ring(edma_gen)?;
        self.verify_passthrough(prog)?;
        if !self.sync_configured {
            self.io.set_flag_page(self.layout.flag)?;
            let cfg_cmd = wire::SyncCmd::encode_config(ProgramLayout::sync_pool(), self.io.next()?)
                .map_err(|e| e.to_string())?;
            self.io.send(cfg_cmd)?;
            self.io.check(self.layout.flag)?;
            self.sync_configured = true;
        }
        if self.sync.all_counters() != [0; 8] {
            return Err(format!(
                "non-zero SM2 counters before V5 run: {:?}",
                self.sync.all_counters()
            )
            .into());
        }

        Ok(edma_image)
    }

    fn install(&mut self, prog: &CompiledProgram, options: ProgramOptions) -> Result<bool> {
        // The cyclic list returns to dispatch zero at each complete
        // step. No reconfiguration is needed on an identical replay.
        let resident = &prog.resident;
        let reused_images = !options.restage
            && self
                .installed
                .as_ref()
                .is_some_and(|(old, _)| std::sync::Arc::ptr_eq(old, resident));
        if !reused_images {
            self.verify_installed()?;
            // 1. Stage MME pages, Compact run table, TPC code windows & ECB trigger.
            for (span, img) in &resident.mme_images {
                self.io.put(*span, img)?;
            }
            if !resident.compact_table_bytes.is_empty() {
                self.io
                    .put(self.layout.compact_table, &resident.compact_table_bytes)?;
            }
            for (span, img) in &resident.tpc_code {
                self.io.put(*span, img)?;
            }
            if resident.uses_tpc {
                let trig = tpc_trigger_page()?;
                self.io.put(self.layout.tpc_trigger, &trig)?;
                self.tpc_gen = self.tpc_gen.checked_add(1).ok_or("TPC generation wrap")?;
                let mut tpc_words = resident.tpc_list_words;
                tpc_words[1] = self.tpc_gen;
                tpc_words[tpc_indirect::TYPED_WORDS - 1] = self.tpc_gen;
                self.io.put(self.layout.tpc_patch, &bytes(&tpc_words))?;
                let cfg = [
                    self.layout.tpc_patch.address() as u32,
                    self.layout.shared.address() as u32,
                    (self.layout.shared.address() >> 32) as u32,
                    self.layout.shared.bytes().try_into()?,
                ];
                tpc_live::publish(&mut self.engines, &cfg, self.tpc_gen)?;
            }
            self.installed = Some((resident.clone(), options.direct_checks));
        } else if let Some((_, direct)) = &mut self.installed {
            // Preserve the strongest diagnostic requested during residency.
            *direct |= options.direct_checks;
        }
        Ok(reused_images)
    }

    fn activate_pair(pair: &mut Pair, prog: &CompiledProgram) -> Result<[G2cfMmeCtrlV1; 2]> {
        // Configure MME pair (Compact Mode 3 or Passthrough).
        if let Some(mut cfg) = prog.compact_cfg {
            if prog.counts.mme_per_step > 1 {
                let idle = pair.read()?;
                if idle[0].wd_seq != idle[1].wd_seq {
                    return Err("divergent MME cursors before V5".into());
                }
                cfg.wd_seq_start = idle[0].wd_seq;
            }
            pair.apply(cfg)
        } else {
            pair.read()
        }
    }

    /// Execute one compiled V5 autonomous program with optional concurrent
    /// generation-protected host ring streaming and fail-closed verification.
    ///
    /// Callbacks execute on the draining thread. They must return promptly
    /// and must not panic. With unwinding enabled an exception requests a
    /// stop and is reported after drain. Aborting panics cannot be caught.
    pub fn run_streaming(
        &mut self,
        prog: &CompiledProgram,
        options: ProgramOptions,
        mut on_token: impl FnMut(u32, u32) -> StreamAction,
    ) -> Result<ProgramReport> {
        self.checked(|s| {
            let started = Instant::now();
            let edma_image = s.preflight(prog, options)?;
            let staging_started = Instant::now();
            let reused_images = s.install(prog, options)?;
            if let Some(ring_img) = &edma_image {
                s.edma_gen += 1;
                s.io.put(s.layout.ring, ring_img)?;
            }

            // The program page embeds the generation after both page transfers.
            let first_seq =
                s.io.next()?
                    .checked_add(2)
                    .ok_or("scheduler generation wrap")?;
            let (prog_words, commands) = prog.encode_commands(first_seq, options)?;
            s.io.put(s.layout.prog_page, &bytes(&prog_words))?;
            let pair = &mut s.pair;
            let mut configure = || {
                let start = Instant::now();
                let before = Self::activate_pair(pair, prog)?;
                Ok((before, start.elapsed()))
            };
            let (mme_before, setup_time) = if options.serial_checks || options.direct_checks {
                s.io.zero_flag(s.layout.flag, || Ok(()))?;
                configure()?
            } else {
                s.io.zero_flag(s.layout.flag, configure)?
            };
            let staged = Instant::now();
            if s.io.next()? != first_seq {
                return Err("internal staging generation mismatch".into());
            }

            let dispatch::Completed {
                mut tokens,
                live_tokens,
                publications,
                last_seq,
                stop_sent,
                mailbox: mailbox_elapsed,
                started: dispatch_start,
                elapsed: dispatch_elapsed,
            } = s.dispatch(prog, options, &commands, &mut on_token)?;
            let verify_start = Instant::now();
            // Both the scheduler and any armed eDMA worker have now drained.
            let ctrl = s.io.check(s.layout.flag)?;
            let trace = s.io.v5_trace();
            let steps = ctrl.count;
            if steps == 0 || steps > prog.limit {
                return Err(format!("invalid V5 step count {steps}").into());
            }
            let expected_mme = steps * prog.counts.mme_per_step;
            let expected_tpc = steps * prog.counts.tpc_per_step;
            let expected_edma = steps * prog.counts.edma_per_step;

            s.verify_queues(prog, &trace, steps, last_seq)?;
            verify::check_stamps(&ctrl, &trace)?;
            if !prog.stream {
                for i in 0..steps {
                    tokens.push(s.io.token((options.head + i) % abi::SLOTS)?);
                }
            }

            verify::terminal(prog, &ctrl, options, &tokens, publications, stop_sent)?;

            let mme_start = Instant::now();
            let pair = &mut s.pair;
            let mut check_mme = || -> Result<_> {
                let t = Instant::now();
                let counts = verify::mme_progress(pair, prog, mme_before, steps)?;
                Ok((counts, t.elapsed()))
            };
            let tpc = expected_tpc > 0 && !options.direct_checks;
            let (report, (counts, mme_check)) = if tpc && !options.serial_checks {
                let n = if s.io.caps() == wire::PREFIX_CAPS {
                    // The three low DCOREs balanced the host's six TPC
                    // reads and MME pair on HL-225. See STAGE5_PAGE_STAGING.
                    18
                } else {
                    wire::TPC_REPORT_COUNT
                };
                // The scheduler owns the first n physical controllers.
                // While it snapshots those, check both MMEs and fetch all
                // remaining TPCs, including their eight reserved words.
                let engines = &s.engines;
                let mut suffix = [tpc_indirect::Ctrl::default(); wire::TPC_REPORT_COUNT];
                let (mut r, checked) = s.io.tpc_report(s.layout.flag, n, || {
                    let value = check_mme()?;
                    for (c, eng) in suffix[n..].iter_mut().zip(&engines[n..]) {
                        *c = eng.terminal_snapshot();
                    }
                    Ok(value)
                })?;
                r.controls[n..].copy_from_slice(&suffix[n..]);
                (Some(r.controls), checked)
            } else {
                let checked = check_mme()?;
                let report = if tpc {
                    Some(
                        s.io.tpc_report(s.layout.flag, wire::TPC_REPORT_COUNT, || Ok(()))?
                            .0
                            .controls,
                    )
                } else {
                    None
                };
                (report, checked)
            };
            let (mme_patched, mme_skipped, mme_passthrough) = counts;
            if expected_tpc > 0 {
                s.verify_tpcs(prog, report.as_ref(), expected_tpc)?;
            }
            let sync_start = Instant::now();
            let expected_edma_gate = if prog.has_edma && steps < prog.limit {
                32767
            } else {
                expected_edma
            };
            let want_sobs = [
                expected_mme * 4,
                expected_tpc * 24,
                expected_edma_gate,
                expected_edma,
                expected_tpc,
                expected_mme,
                0,
                0,
            ];
            let got_sobs = s.sync.all_counters();
            if got_sobs != want_sobs {
                return Err(format!(
                    "V5 terminal SM2 counter mismatch: got {got_sobs:?} want {want_sobs:?}"
                )
                .into());
            }

            // Verify and clear the private counters before allowing a replay.
            let mut clear_exp = [0u32; 7];
            clear_exp.copy_from_slice(&want_sobs[..7]);
            let clr_cmd = wire::SyncCmd {
                sync: ProgramLayout::sync_pool(),
                expected: clear_exp,
            }
            .encode_clear(s.io.next()?)
            .map_err(|e| e.to_string())?;
            s.io.send(clr_cmd)?;
            s.io.check(s.layout.flag)?;

            let readback_start = Instant::now();
            s.verify_pages(
                prog,
                &prog_words,
                edma_image.as_deref(),
                &ctrl,
                options.direct_checks,
            )?;
            if options.restage {
                s.verify_installed()?;
            }
            s.total_steps += steps;
            s.total_edma += expected_edma;
            s.total_mme_ops += expected_mme;
            s.total_tpc_ops += expected_tpc;
            s.total_mme_wds += trace.mme_wds;

            let mhz = s.io.mhz;
            let (gap_mean_us, gap_p95_us) = verify::gaps(&ctrl, &trace, mhz);
            Ok(ProgramReport {
                tokens,
                publications,
                live_tokens,
                reused_images,
                control: ctrl,
                trace,
                mhz,
                mailbox: mailbox_elapsed,
                dispatch: dispatch_elapsed,
                timing: ProgramTiming {
                    preflight: staging_started - started,
                    staging: (staged - staging_started).saturating_sub(setup_time),
                    worker_setup: dispatch_start - staged + setup_time,
                    scheduler_check: mme_start - verify_start,
                    mme_check,
                    tpc_check: (sync_start - mme_start).saturating_sub(mme_check),
                    sync_clear: readback_start - sync_start,
                    readback: readback_start.elapsed(),
                },
                gap_mean_us,
                gap_p95_us,
                mme_patched,
                mme_skipped,
                mme_passthrough,
            })
        })
    }

    /// Read a drained feedback page, including untouched bytes.
    pub fn read_feedback(&mut self) -> Result<Vec<u8>> {
        self.checked(|s| s.io.get(s.layout.flag))
    }

    fn verify_idle(&mut self) -> Result<()> {
        // A failed validation after a proven drain can bypass the normal
        // worker check. Restore both ARCs before reporting the latched error.
        if self.pair.active_config().mode != 0 {
            self.pair.restore_passthrough()?;
        }
        if self.failed {
            return Err("V5 session failed".into());
        }
        self.verify_installed()?;
        self.io.set_flag_page(self.layout.flag)?;
        let seq = self.io.next()?;
        self.io.send(wire::audit(seq).map_err(|e| e.to_string())?)?;
        self.io.check(self.layout.flag)?;
        let t = self.io.trace();
        if t.seq != seq
            || t.total != 0
            || t.steps != 0
            || t.ci != self.ci
            || !self.credits_match(t.mme_credits, t.tpc_credits, t.credit_ci, 0, 0)
            || self.sync.all_counters() != [0; 8]
        {
            return Err("V5 session not idle at close".into());
        }
        let _ = self.pair.read()?;
        Ok(())
    }
}

/// Fail-closed drain check on V5 scheduler faults. Never authorizes unmapping
/// on an ARC exception, changed generation, or unproven active engine wait.
fn v5_failure_drained(first: abi::Ctrl, c: abi::Ctrl, seq: u32, caps: u32) -> bool {
    if (first.seq, first.fault, first.count) != (c.seq, c.fault, c.count)
        || c.magic != abi::MAGIC
        || c.abi != abi::ABI
        || !matches!(caps, wire::PROGRAM_CAPS | wire::PREFIX_CAPS)
        || first.caps != caps
        || c.caps != caps
        || c.seq != seq
        || seq == 0
        || c.arc != 0
        || c.ecr | c.eret | c.efa | c.erstatus != 0
    {
        return false;
    }
    if c.fault == 0 {
        // A host-side error (for example a rejected slot) can still be
        // followed by a fully drained terminal acknowledgement.
        return c.ack == seq
            && c.state == 2
            && matches!(
                c.reason,
                abi::EOS | abi::STOP | abi::LIMIT | wire::HOST_STOP
            );
    }
    // The scheduler can fail before admitting an operation or after a
    // full step. A zero SOB or count cannot prove a live wait has retired.
    c.state == 3
        && matches!(
            c.fault,
            4 | 15 | 16 | 20 | 24 | wire::V5_ADMIT_FAULT | wire::V5_STREAM_FAULT
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gated_preflight_includes_sram_issues_before_switching_modes() {
        // 64 steps of two copies still fit the scheduler's trace. A prior
        // host transfer can use up the last available worker issue.
        let exact = u32::MAX - 128;
        let scheduled = exact - 2;
        preflight_edma_issues(scheduled, exact, 64, 2).unwrap();
        assert!(preflight_edma_issues(scheduled, exact + 1, 64, 2).is_err());
        assert!(preflight_edma_issues(scheduled, scheduled - 1, 64, 2).is_err());
        assert!(preflight_edma_issues(exact + 1, exact + 1, 64, 2).is_err());
        assert!(preflight_edma_issues(0, 0, u32::MAX, 2).is_err());
        assert!(preflight_edma_issues(0, 0, 1, 0).is_err());
    }

    #[test]
    fn v5_fault_drain_retains_unproven_active_faults() {
        let base = abi::Ctrl {
            magic: abi::MAGIC,
            abi: abi::ABI,
            caps: wire::PROGRAM_CAPS,
            state: 3,
            seq: 5,
            count: 2,
            fault: wire::V5_ADMIT_FAULT,
            ..Default::default()
        };
        assert!(v5_failure_drained(base, base, 5, wire::PROGRAM_CAPS));
        let extended = abi::Ctrl {
            caps: wire::PREFIX_CAPS,
            ..base
        };
        assert!(v5_failure_drained(extended, extended, 5, wire::PREFIX_CAPS));
        assert!(!v5_failure_drained(base, extended, 5, wire::PREFIX_CAPS));
        assert!(!v5_failure_drained(
            extended,
            extended,
            5,
            wire::PROGRAM_CAPS
        ));
        let elapsed = abi::Ctrl { fault: 20, ..base };
        assert!(v5_failure_drained(elapsed, elapsed, 5, wire::PROGRAM_CAPS));
        assert!(!v5_failure_drained(elapsed, base, 5, wire::PROGRAM_CAPS));
        assert!(v5_failure_drained(
            abi::Ctrl {
                fault: wire::V5_STREAM_FAULT,
                ..base
            },
            abi::Ctrl {
                fault: wire::V5_STREAM_FAULT,
                ..base
            },
            5,
            wire::PROGRAM_CAPS
        ));
        // Active op wait fault with count > 0 must retain (never unmap unproven work)
        let active_wait = abi::Ctrl {
            fault: wire::V5_OP_WAIT_FAULT,
            ..base
        };
        assert!(!v5_failure_drained(
            active_wait,
            active_wait,
            5,
            wire::PROGRAM_CAPS
        ));
        for fault in [
            wire::V5_OP_WAIT_FAULT,
            wire::V5_ROUTE_FAULT,
            17,
            19,
            22,
            23,
            25,
            28,
            29,
        ] {
            let first = abi::Ctrl {
                fault,
                count: 0,
                ..base
            };
            assert!(!v5_failure_drained(first, first, 5, wire::PROGRAM_CAPS));
        }
        let clean = abi::Ctrl {
            state: 2,
            fault: 0,
            ack: 5,
            reason: wire::HOST_STOP,
            ..base
        };
        assert!(v5_failure_drained(clean, clean, 5, wire::PROGRAM_CAPS));
        assert!(!v5_failure_drained(clean, clean, 6, wire::PROGRAM_CAPS));
        let paused = abi::Ctrl {
            reason: wire::PAUSED,
            ..clean
        };
        assert!(!v5_failure_drained(paused, paused, 5, wire::PROGRAM_CAPS));
        // ARC exception must NEVER authorize unmapping
        let exc = abi::Ctrl { ecr: 1, ..base };
        assert!(!v5_failure_drained(exc, exc, 5, wire::PROGRAM_CAPS));
    }
}
