// SPDX-License-Identifier: MIT OR Apache-2.0
//! Own the entire interval from arming the gated worker to terminal drain.
use super::*;

pub(super) struct Completed {
    pub tokens: Vec<u32>,
    pub live_tokens: u32,
    pub publications: usize,
    pub last_seq: u32,
    pub stop_sent: bool,
    pub mailbox: Duration,
    pub started: Instant,
    pub elapsed: Duration,
}

impl ProgramOwner<'_> {
    pub(super) fn dispatch(
        &mut self,
        prog: &CompiledProgram,
        options: ProgramOptions,
        commands: &[[u32; 64]],
        on_token: &mut impl FnMut(u32, u32) -> StreamAction,
    ) -> Result<Completed> {
        if commands.is_empty() {
            return Err("empty V5 publication list".into());
        }
        let mut tokens = Vec::with_capacity(prog.limit as usize);
        let mut live_tokens = 0;
        // Start the gated worker only after all fallible staging.
        let edma_initial = if prog.has_edma {
            let max_issues = prog
                .limit
                .checked_mul(prog.counts.edma_per_step)
                .ok_or("eDMA issue budget overflow")?;
            Some(self.workers[0].publish_ring(
                self.layout.ring.address() as u32,
                self.edma_gen,
                max_issues,
            )?)
        } else {
            None
        };

        // No early return between publication and both retirement checks.
        // SAFETY: exclusive, aligned, pinned 64 KiB CCB.
        let mut stream_ring = unsafe { StreamRing::new(self.io.buf_ptr()) };
        let mut cons = 0u32;
        let mut stop_sent = false;

        let mut publications = 0usize;
        let mut last_seq = commands[0][1];
        let dispatch_start = Instant::now();
        let mailbox_start = dispatch_start;
        let mut run_err: Option<Box<dyn std::error::Error>> = None;

        for (idx, cmd) in commands.iter().enumerate() {
            let seq = cmd[1];
            last_seq = seq;
            if prog.stream {
                if idx == 0 {
                    stream_ring.init(seq);
                } else {
                    stream_ring.prepare_resume(seq, cons, stop_sent);
                }
            }
            if let Err(e) = self.io.publish_async(*cmd) {
                run_err = Some(e);
                break;
            }
            publications += 1;
            let wait_start = Instant::now();
            let mut late = false;
            loop {
                let mut drain = || {
                    if !prog.stream || run_err.is_some() {
                        return;
                    }
                    if let Err(e) = stream_ring.poll_and_drain(
                        options.head,
                        seq,
                        &mut cons,
                        &mut stop_sent,
                        &mut tokens,
                        on_token,
                    ) {
                        // Even a corrupt slot cannot release the mapping or
                        // strand the gated worker. Request a terminal stop.
                        stream_ring.request_stop(seq);
                        stop_sent = true;
                        run_err = Some(e);
                    }
                };
                drain();
                let (ack, fault) = self.io.poll_ack();
                if ack == seq {
                    fence(Ordering::SeqCst);
                    drain();
                    break;
                }
                if fault != 0 {
                    run_err =
                        Some(format!("V5 scheduler faulted {:#x?}", self.io.snapshot()).into());
                    break;
                }
                live_tokens = cons;
                if !late && wait_start.elapsed() > Duration::from_secs(3) {
                    late = true;
                    self.io.mark_late();
                    let _ = writeln!(
                        std::io::stderr().lock(),
                        "pending V5 scheduler, retaining lease {:#x?}",
                        self.io.snapshot()
                    );
                }
                if late {
                    std::thread::sleep(Duration::from_millis(50));
                } else {
                    std::hint::spin_loop();
                }
            }
            if self.io.poll_ack() != (seq, 0) || self.io.reason() != wire::PAUSED {
                break;
            }
        }
        let mailbox_elapsed = mailbox_start.elapsed();

        // A failed admission may leave an already armed worker waiting
        // for its first gate. Report the scheduler cause before retaining.
        if let Some(err) = &run_err {
            let _ = writeln!(
                std::io::stderr().lock(),
                "V5 command {last_seq} failed before retirement: {err}"
            );
        }

        // drain_ring proves worker retirement on both success and failure.
        // A scheduler admission fault cannot release an armed worker.
        let edma_drain = if let Some(init) = edma_initial {
            let expected_edma = self.io.count().saturating_mul(prog.counts.edma_per_step);
            let bytes_len = prog.feedback.map_or(128, |f| f.first.bytes() as u32);
            Some(self.workers[0].drain_ring(
                self.edma_gen,
                init.saturating_add(expected_edma),
                ID + 3,
                bytes_len,
            ))
        } else {
            None
        };
        let verify_start = Instant::now();
        let dispatch_elapsed = verify_start - dispatch_start;

        if let Some(err) = run_err {
            let snap = self.io.snapshot();
            let part_trace = self.io.v5_trace();
            let _ = writeln!(
                std::io::stderr().lock(),
                "V5 failure {err}, counters={:?}, partial_trace_fault_op={}, edma={edma_drain:?}",
                self.sync.all_counters(),
                part_trace.fault_op
            );
            let mut term = snap;
            while !v5_failure_drained(snap, term, last_seq, self.io.caps()) {
                std::thread::sleep(Duration::from_millis(100));
                term = self.io.snapshot();
            }
            if prog.compact_cfg.is_some() {
                let _ = self.pair.restore_passthrough();
            }
            return Err(err);
        }
        if let Some(d) = edma_drain {
            d?;
        }

        if prog.stream {
            stream_ring.verify_terminal(tokens.len() as u32, last_seq, cons)?;
        }
        Ok(Completed {
            tokens,
            live_tokens,
            publications,
            last_seq,
            stop_sent,
            mailbox: mailbox_elapsed,
            started: dispatch_start,
            elapsed: dispatch_elapsed,
        })
    }
}
