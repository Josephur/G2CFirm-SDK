// SPDX-License-Identifier: MIT OR Apache-2.0
//! A port has a single producer. Ordinary submissions drain exactly once.
//! The opt-in compute queue retains byte and completion credits until observed.
mod credits;
mod reads;
mod uploads;
pub(super) use credits::{Credits, ExchangeQueue};
pub use credits::StreamStats;
pub(super) use reads::PIECE as READ_PIECE;
pub use uploads::UploadError;
pub(super) use uploads::{PIECE as UPLOAD_PIECE, Uploads};

use super::*;
use crate::packets::{Ccb, Completion, Direction, Job, Transfer};
use std::sync::atomic::{Ordering, fence};
use std::time::{Duration, Instant};

/// Upper bound for opt-in user-space completion-group spin-polling before
/// falling back to the blocking SCAL completion wait.
pub const MAX_COMPLETION_SPIN: Duration = Duration::from_secs(1);

fn validate_spin_limit(limit: Duration) -> Result<Duration> {
    if limit > MAX_COMPLETION_SPIN {
        return Err(format!(
            "completion spin limit {limit:?} exceeds maximum {MAX_COMPLETION_SPIN:?}"
        )
        .into());
    }
    Ok(limit)
}

// Only progress and timer values can change while the port owns the CG.
// A later value from a different binding cannot retire these mappings.
pub(super) fn same_binding(a: &CompletionGroupInfoV3, b: &CompletionGroupInfoV3) -> bool {
    a.scheduler_handle == b.scheduler_handle
        && a.index_in_scheduler == b.index_in_scheduler
        && a.sm == b.sm
        && a.sm_base_addr == b.sm_base_addr
        && a.sos_base == b.sos_base
        && a.sos_num == b.sos_num
        && a.long_so_index == b.long_so_index
        && a.long_so_sm == b.long_so_sm
        && a.long_so_sm_base_addr == b.long_so_sm_base_addr
        && a.force_order == b.force_order
        && a.force_order_inc_value == b.force_order_inc_value
        && a.tdr_enabled == b.tdr_enabled
        && (a.tdr_enabled == 0 || a.tdr_sos == b.tdr_sos)
        && a.is_direct_mode == b.is_direct_mode
        && a.num_slave_schedulers == b.num_slave_schedulers
}

// Tier B provenance:
// - Intel_Gaudi3_Software (6de1f66a) `scal/src/common/scal.cpp:933-953` and
//   `scal/src/common/scal_rt.cpp:106-127`
// - HabanaAI/HCL (11f9114b)
//   `hcl/src/infra/scal/gen2_arch_common/scal_wrapper.cpp:155-167`
// Tier C confirmation:
// - Decompiled `libscal-1.24.1` `completionGroupWait`
//   (`002adee0_completionGroupWait.c:116-126`).
//
// `scal_completion_group_wait(cg, target, 0)` calls
// `Scal::completionGroupWait(pComp_grp, target, 0, alwaysWaitForInterrupt=false)`,
// which dereferences the host-mapped counter `*(completionGroup->pCounter)` in
// user space and returns `SCAL_SUCCESS` (0) when `>= target` or
// `SCAL_TIMED_OUT` (-2) when `timeout == 0`, with zero ioctl or syscall.
fn wait_for_target(
    spin_limit: Duration,
    (target, binding): (u64, &CompletionGroupInfoV3),
    mut poll_zero: impl FnMut() -> i32,
    mut wait_blocking: impl FnMut() -> i32,
    mut get_info: impl FnMut(&mut CompletionGroupInfoV3) -> i32,
    mut on_late: impl FnMut(i32, i32, &CompletionGroupInfoV3),
    mut sleep_late: impl FnMut(),
) -> (CompletionGroupInfoV3, Option<i32>) {
    let mut current = CompletionGroupInfoV3::default();
    let mut late = None;
    if !spin_limit.is_zero() {
        let spin_start = Instant::now();
        loop {
            let wait = poll_zero();
            if wait == scal::SCAL_SUCCESS {
                let read = get_info(&mut current);
                if read == scal::SCAL_SUCCESS && !same_binding(binding, &current) {
                    late = Some(wait);
                    on_late(wait, read, &current);
                    break;
                }
                if read == scal::SCAL_SUCCESS && current.current_value >= target {
                    return (current, None);
                }
                // Unexpected info error or counter regression after zero-timeout
                // success: fall back to the exact blocking wait and diagnostics.
                break;
            }
            if wait != scal::SCAL_TIMED_OUT || spin_start.elapsed() >= spin_limit {
                break;
            }
            std::hint::spin_loop();
        }
    }
    loop {
        let wait = wait_blocking();
        let read = get_info(&mut current);
        if read == scal::SCAL_SUCCESS
            && same_binding(binding, &current)
            && current.current_value >= target
        {
            if wait != scal::SCAL_SUCCESS {
                late = Some(wait);
            }
            break;
        }
        if late.is_none() {
            late = Some(wait);
            on_late(wait, read, &current);
        }
        sleep_late();
    }
    (current, late)
}

#[derive(Clone, Copy)]
pub(super) struct Timing {
    pub submitted: Instant,
    pub completed: Instant,
    pub doorbell: Duration,
    pub drained: Duration,
}

// Leave a fetch quantum free and wrap only at the ring boundary.
fn ring_parts(pi: u32, bytes: usize, quantum: u32) -> Result<(usize, usize, u32)> {
    if bytes == 0
        || !quantum.is_power_of_two()
        || quantum > 256
        || bytes > CCB as usize - 256
        || !bytes.is_multiple_of(quantum as usize)
        || !pi.is_multiple_of(quantum)
    {
        return Err("invalid CCB length or PI".into());
    }
    let offset = pi as usize % CCB as usize;
    let first = (CCB as usize - offset).min(bytes);
    Ok((offset, first, pi.wrapping_add(bytes as u32)))
}

// A joined group must be able to abort the other cards. Qualify an exact
// target against the original binding. A stop may interrupt ordinary group
// polling, but must never abandon a published staging transfer or teardown.
fn group_completion(
    binding: &CompletionGroupInfoV3,
    target: u64,
    timeout: Duration,
    mut proceed: impl FnMut() -> Result<()>,
    mut wait: impl FnMut() -> i32,
    mut read: impl FnMut(&mut CompletionGroupInfoV3) -> i32,
) -> Result<Option<CompletionGroupInfoV3>> {
    let start = Instant::now();
    loop {
        proceed()?;
        let status = wait();
        if status == scal::SCAL_SUCCESS {
            let mut current = CompletionGroupInfoV3::default();
            check("exchange CG info",read(&mut current))?;
            if current.current_value != target || !same_binding(binding,&current) {
                return Err("unexpected exchange CG count or binding".into());
            }
            fence(Ordering::SeqCst);
            return Ok(Some(current));
        }
        if status != scal::SCAL_TIMED_OUT {
            return Err(format!("exchange CG wait returned {status}").into());
        }
        if start.elapsed() >= timeout { return Ok(None); }
        std::hint::spin_loop();
    }
}

impl Port {
    pub(super) fn poll_group(&mut self, dev: &Device, target: u64, timeout: Duration,
        proceed: impl FnMut() -> Result<()>) -> Result<bool> {
        let current = group_completion(&self.state,target,timeout,proceed,
            // SAFETY: bound to this session. Timeout zero reads the mapped
            // completion counter and the destination has the full V3 layout.
            || unsafe { (dev.api.scal_completion_group_wait)(self.cg,target,0) },
            |info| unsafe { (dev.api.scal_completion_group_get_infoV3)(self.cg,info) })?;
        if let Some(info) = current { self.state = info; }
        Ok(current.is_some())
    }

    pub(super) fn builder(&self) -> Result<Ccb> {
        Ok(Ccb::new(
            self.info.current_pi,
            self.info.command_alignment,
            self.info.submission_alignment,
        )?)
    }

    pub(super) fn completion(&self) -> Completion {
        Completion {
            index: self.state.index_in_scheduler,
            tdr: self.state.tdr_enabled != 0,
            force_order_inc: if self.state.force_order != 0 {
                self.state.force_order_inc_value
            } else {
                0
            },
        }
    }

    pub(super) fn submit(&mut self, dev: &Device, ccb: Ccb, increments: u32) -> Result<Timing> {
        let words = ccb.finish()?;
        let target = self
            .state
            .current_value
            .checked_add(increments.into())
            .ok_or("CG wrap")?;
        if increments == 0 {
            return Err("invalid submission".into());
        }
        let (submitted, doorbell) = self.publish(dev, &words)?;
        let completed = if let Some(timeout) = self.group_timeout {
            if !self.poll_group(dev, target, timeout, || Ok(()))? {
                return Err(format!("joined stream {} timeout at target {target}",self.info.index).into());
            }
            Instant::now()
        } else {
            self.wait_through(dev, target, target)?
        };
        Ok(Timing {
            submitted,
            completed,
            doorbell,
            drained: completed.duration_since(submitted),
        })
    }

    // Call only when the ring is idle, or after reserving the complete
    // padded byte range and all its force-ordered CG slots in Credits.
    pub(super) fn publish(&mut self, dev: &Device, words: &[u32]) -> Result<(Instant, Duration)> {
        // Callers finish uploads first. Never let a program race one.
        if dev.uploading.get() && self.info.index == COMPUTE_INDEX {
            return Err("compute submission with uploads in flight".into());
        }
        let bytes = std::mem::size_of_val(words);
        let align = self.info.submission_alignment;
        let (offset, first, next) = ring_parts(self.info.current_pi, bytes, align)?;
        if self.ring.bytes != CCB {
            return Err("invalid ring size".into());
        }
        // SAFETY: Linux x86_64 is little endian. The bound host allocation is
        // at least CCB bytes. The caller reserved these free bytes and
        // neither source slice aliases the pinned destination.
        let ring = self.ring.info.host_address.cast::<u8>();
        let src = words.as_ptr().cast::<u8>();
        unsafe {
            ptr::copy_nonoverlapping(src, ring.add(offset), first);
            ptr::copy_nonoverlapping(src.add(first), ring, bytes - first);
        }
        fence(Ordering::SeqCst);
        let api = &dev.api;
        let start = Instant::now();
        // SAFETY: stream, alignment, CCB and CG are bound to the same scheduler.
        let status = unsafe { (api.scal_stream_submit)(self.stream, next, align) };
        let doorbell = start.elapsed();
        check("scal_stream_submit", status)?;
        self.info.current_pi = next;
        Ok((start, doorbell))
    }

    fn wait_through(&mut self, dev: &Device, target: u64, published: u64) -> Result<Instant> {
        let api = &dev.api;
        let next = self.info.current_pi;
        // Never destroy DMA mappings on a timeout. Keep the lease and all
        // backing allocations until the same CG actually reaches the target.
        let (current, late) = wait_for_target(
            self.spin_limit,
            (target, &self.state),
            // SAFETY: the CG remains live. Timeout 0 performs a pure
            // user-space check of the host-mapped completion counter.
            || unsafe { (api.scal_completion_group_wait)(self.cg, target, 0) },
            // SAFETY: the CG remains live. The timeout is in microseconds and
            // lets the operator inspect stalls.
            || unsafe { (api.scal_completion_group_wait)(self.cg, target, 2_000_000) },
            // SAFETY: the CG remains live and the output is full sized.
            |info| unsafe { (api.scal_completion_group_get_infoV3)(self.cg, info) },
            |wait, read, info| {
                // Keep waiting even if the diagnostic pipe has closed.
                use std::io::Write as _;
                let _ = writeln!(
                    std::io::stderr().lock(),
                    "SCAL drain pending stream={} PI={next} wait={wait} info={read} counter={} target={target} tdr={} binding_match={}. Retaining mappings and lease.",
                    self.info.index,
                    info.current_value,
                    info.tdr_value,
                    same_binding(&self.state, info)
                );
                let _ = std::process::Command::new("hl-smi").status();
            },
            || std::thread::sleep(Duration::from_millis(100)),
        );
        let completed = Instant::now();
        fence(Ordering::SeqCst);
        self.state = current;
        if current.current_value > published || late.is_some() {
            return Err(format!(
                "late or unexpected CG completion at {}, requested {target} through {published}, wait {late:?}",
                current.current_value
            )
            .into());
        }
        Ok(completed)
    }

    fn copy(&mut self, dev: &Device, dir: Direction, transfer: Transfer) -> Result<Timing> {
        let mut ccb = self.builder()?;
        ccb.pdma(dir, self.completion(), &[transfer])?;
        self.submit(dev, ccb, 1)
    }
}

impl Session {
    pub(super) fn set_completion_spin_limit(&mut self, limit: Duration) -> Result<()> {
        let limit = validate_spin_limit(limit)?;
        self.compute.spin_limit = limit;
        self.tx.spin_limit = limit;
        self.rx.spin_limit = limit;
        Ok(())
    }

    pub(super) fn completion_spin_limit(&self) -> Duration {
        self.compute.spin_limit
    }

    pub(super) fn shared_span(&self) -> Result<Span> {
        Ok(Arena::hbm(self.shared.info.device_address, self.shared.bytes)?.backing())
    }

    fn owned(&self, span: Span) -> Result<()> {
        if self.sram.contains(span)
            || self.hbm.contains(span)
            || self.hbm_segments.iter().any(|s| s.contains(span))
            || self.shared_span()?.contains(span)
        {
            Ok(())
        } else {
            Err("DMA outside the current context".into())
        }
    }

    pub(super) fn upload(&mut self, dst: Span, src: &[u8]) -> Result<()> {
        self.owned(dst)?;
        if dst.bytes() != src.len() as u64 {
            return Err("upload size mismatch".into());
        }
        self.finish_uploads()?;
        for (i, part) in src.chunks(STAGING as usize).enumerate() {
            let target = dst.subspan(i as u64 * STAGING, part.len() as u64)?;
            // SAFETY: part fits the isolated pinned staging allocation, and
            // reuse occurs only after the previous completion.
            unsafe {
                ptr::copy_nonoverlapping(
                    part.as_ptr(),
                    self.staging.info.host_address.cast(),
                    part.len(),
                );
            }
            self.tx.copy(
                &self.dev,
                Direction::HostToDevice,
                Transfer {
                    src: self.staging.info.device_address,
                    dst: target.address(),
                    bytes: part.len() as u32,
                },
            )?;
        }
        Ok(())
    }

    pub(super) fn download(&mut self, src: Span) -> Result<Vec<u8>> {
        self.download_poisoned(src, 0xd3)
    }

    pub(super) fn download_poisoned(&mut self, src: Span, poison: u8) -> Result<Vec<u8>> {
        self.owned(src)?;
        self.finish_uploads_to(src)?;
        let len = usize::try_from(src.bytes()).map_err(|_| "download size overflow")?;
        let mut result = vec![0; len];
        for (i, part) in result.chunks_mut(STAGING as usize).enumerate() {
            let source = src.subspan(i as u64 * STAGING, part.len() as u64)?;
            part.copy_from_slice(self.rx_chunk(source, poison)?);
        }
        Ok(result)
    }

    // Let a synchronous consumer inspect a single transfer in place. The
    // borrow ends before another DMA can use staging. Larger images retain
    // the normal chunked download and a contiguous CPU copy. Callers that
    // accept pieces use read_pieces instead.
    pub(super) fn consume_download<T>(
        &mut self,
        src: Span,
        consume: impl FnOnce(&[u8]) -> Result<T>,
    ) -> Result<T> {
        if src.bytes() > STAGING {
            return consume(&self.download(src)?);
        }
        self.owned(src)?;
        self.finish_uploads_to(src)?;
        consume(self.rx_chunk(src, 0xd3)?)
    }

    // Only called after checking ownership of the whole source allocation.
    fn rx_chunk(&mut self, source: Span, poison: u8) -> Result<&[u8]> {
        if source.bytes() > STAGING || source.bytes() > self.staging.bytes {
            return Err("download exceeds pinned staging allocation".into());
        }
        let len = source.bytes() as usize;
        let host = self.staging.info.host_address.cast::<u8>();
        // SAFETY: the previous transfer has drained. Poison the checked
        // mapped range so a missing D2H cannot pass after H2D.
        unsafe { ptr::write_bytes(host, poison, len) };
        self.rx.copy(
            &self.dev,
            Direction::DeviceToHost,
            Transfer {
                src: source.address(),
                dst: self.staging.info.device_address,
                bytes: len as u32,
            },
        )?;
        // SAFETY: exact DMA completion and the CPU fence precede the borrow.
        // The initialized pinned range belongs exclusively to this session.
        Ok(unsafe { std::slice::from_raw_parts(host, len) })
    }

    pub(super) fn execute(&mut self, jobs: &[Job]) -> Result<Timing> {
        self.execute_batch(jobs, 1)
    }

    pub(super) fn execute_batch(&mut self, jobs: &[Job], repeats: u32) -> Result<Timing> {
        // Only publish our own checked command pages,
        // never consume the complete CG credit window in a single submission.
        if !(1..=8).contains(&repeats)
            || repeats >= self.compute.state.sos_num
            || self.compute.state.force_order != 1
            || self.compute.state.force_order_inc_value != 1
        {
            return Err("unsupported completion ordering or batch size".into());
        }
        let shared = self.shared_span()?;
        for job in jobs {
            let (engines, count) = match job.group {
                crate::packets::Group::Mme => (true, self.mme.num_completions),
                crate::packets::Group::Tpc => (false, self.tpc.num_completions),
                crate::packets::Group::Edma => return Err("eDMA requires a ranked DAG".into()),
            };
            let offset = job
                .program
                .checked_sub(shared.address())
                .ok_or("command below pool")?;
            let page = shared.subspan(offset, 4096)?;
            if offset % 4096 != 0
                || job.context != Some(page.address() + 2048)
                || job.ecb != (page.address() + 2304) as u32
                || job.per_engine != engines
                || job.completions != count
                || (engines && job.program_bytes != 736)
                || job.program_bytes > 2048
            {
                return Err("command page or completion mismatch".into());
            }
        }
        let mut ccb = self.compute.builder()?;
        for _ in 0..repeats {
            ccb.compute(self.compute.info.index, self.compute.completion(), jobs)?;
        }
        self.compute.submit(&self.dev, ccb, repeats)
    }

    pub(super) fn transfers(&mut self) -> Result<()> {
        for (label, span) in [("HBM", self.hbm.subspan(0, 4096)?), ("SRAM", self.sram)] {
            let mut seed = 0xa517_491du32;
            let input: Vec<_> = (0..span.bytes())
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    seed as u8
                })
                .collect();
            eprintln!("checking {label} transfer, bytes={}", span.bytes());
            let start = Instant::now();
            self.upload(span, &input)?;
            let mid = start.elapsed();
            let output = self.download(span)?;
            let read = start.elapsed() - mid;
            if let Some(i) = input.iter().zip(&output).position(|(a, b)| a != b) {
                return Err(format!(
                    "{label} roundtrip byte {i} got {}, expected {}",
                    output[i], input[i]
                )
                .into());
            }
            println!(
                "PASS {label} {} bytes exact, H2D {:.3} ms D2H {:.3} ms including staging and drains, tx={} rx={}",
                span.bytes(),
                mid.as_secs_f64() * 1e3,
                read.as_secs_f64() * 1e3,
                self.tx.state.current_value,
                self.rx.state.current_value
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn group_completion_requires_exact_count_original_binding_and_drain_after_stop() {
        let original = CompletionGroupInfoV3 {sos_num:128,current_value:33,..Default::default()};
        let run = |value,sm,status,drain| group_completion(&original,34,Duration::ZERO,
            || if drain { Ok(()) } else { Err("stop".into()) },
            || status, |info| {
                *info = CompletionGroupInfoV3 {current_value:value,sm,..original};
                scal::SCAL_SUCCESS
            });
        assert!(run(34,0,scal::SCAL_SUCCESS,false).is_err());
        assert!(run(34,0,scal::SCAL_SUCCESS,true).unwrap().is_some());
        assert!(run(33,0,scal::SCAL_TIMED_OUT,true).unwrap().is_none());
        assert!(run(33,0,scal::SCAL_SUCCESS,true).is_err());
        assert!(run(35,0,scal::SCAL_SUCCESS,true).is_err());
        assert!(run(34,1,scal::SCAL_SUCCESS,true).is_err());
        assert!(run(34,0,-99,true).is_err());
    }

    #[test]
    fn ring_wrap_and_credit() {
        assert_eq!(ring_parts(65532, 12, 4).unwrap(), (65532, 4, 65544));
        assert_eq!(ring_parts(u32::MAX - 3, 8, 4).unwrap(), (65532, 4, 4));
        assert_eq!(ring_parts(0, 256, 256).unwrap(), (0, 256, 256));
        for (pi, n, align) in [
            (0, 0, 4),
            (0, 65536, 4),
            (0, 257, 4),
            (1, 128, 4),
            (0, 128, 0),
        ] {
            assert!(ring_parts(pi, n, align).is_err());
        }
    }

    #[test]
    fn completion_spin_limit_validation_bounds() {
        assert_eq!(validate_spin_limit(Duration::ZERO).unwrap(), Duration::ZERO);
        assert_eq!(
            validate_spin_limit(MAX_COMPLETION_SPIN).unwrap(),
            MAX_COMPLETION_SPIN
        );
        assert!(validate_spin_limit(MAX_COMPLETION_SPIN + Duration::from_nanos(1)).is_err());
    }

    #[test]
    fn wait_through_drift_pins_the_original_cg_and_reports_recovery_as_late() {
        let original = CompletionGroupInfoV3 {
            sos_num: 128,
            tdr_enabled: 1,
            ..Default::default()
        };
        for spin in [Duration::ZERO, Duration::from_secs(1)] {
            let mut observations = [
                CompletionGroupInfoV3 {
                    current_value: 99,
                    sm: 1,
                    ..original
                },
                CompletionGroupInfoV3 {
                    current_value: 99,
                    sos_num: 256,
                    ..original
                },
                CompletionGroupInfoV3 {
                    current_value: 99,
                    tdr_sos: 5,
                    ..original
                },
                CompletionGroupInfoV3 {
                    current_value: 99,
                    force_order: 1,
                    ..original
                },
                CompletionGroupInfoV3 {
                    current_value: 99,
                    long_so_index: 2,
                    ..original
                },
                CompletionGroupInfoV3 {
                    current_value: 41,
                    ..original
                },
                CompletionGroupInfoV3 {
                    current_value: 42,
                    ..original
                },
            ]
            .into_iter();
            let mut diagnostics = 0;
            let mut retained = 0;
            let (info, late) = wait_for_target(
                spin,
                (42, &original),
                || scal::SCAL_SUCCESS,
                || scal::SCAL_SUCCESS,
                |out| {
                    *out = observations.next().unwrap();
                    scal::SCAL_SUCCESS
                },
                |_, _, _| diagnostics += 1,
                || retained += 1,
            );
            assert_eq!(diagnostics, 1);
            assert_eq!(retained, if spin.is_zero() { 6 } else { 5 });
            assert!(observations.next().is_none());
            assert!(late.is_some());
            assert!(same_binding(&info, &original));
            assert_eq!(info.current_value, 42);
        }
    }

    #[test]
    fn wait_for_target_zero_spin_skips_poll_and_uses_blocking_wait() {
        let mut polls = 0usize;
        let mut blocks = 0usize;
        let mut lates = 0usize;
        let (info, late) = wait_for_target(
            Duration::ZERO,
            (42, &CompletionGroupInfoV3::default()),
            || {
                polls += 1;
                scal::SCAL_SUCCESS
            },
            || {
                blocks += 1;
                scal::SCAL_SUCCESS
            },
            |out| {
                out.current_value = 42;
                scal::SCAL_SUCCESS
            },
            |_, _, _| lates += 1,
            || panic!("unexpected late sleep"),
        );
        assert_eq!(polls, 0);
        assert_eq!(blocks, 1);
        assert_eq!(lates, 0);
        assert_eq!(info.current_value, 42);
        assert_eq!(late, None);
    }

    #[test]
    fn wait_for_target_spin_hit_avoids_blocking_wait_and_preserves_overshoot() {
        let mut polls = 0usize;
        let mut blocks = 0usize;
        let (info, late) = wait_for_target(
            Duration::from_millis(20),
            (10, &CompletionGroupInfoV3::default()),
            || {
                polls += 1;
                if polls >= 3 {
                    scal::SCAL_SUCCESS
                } else {
                    scal::SCAL_TIMED_OUT
                }
            },
            || {
                blocks += 1;
                scal::SCAL_SUCCESS
            },
            |out| {
                out.current_value = 10;
                scal::SCAL_SUCCESS
            },
            |_, _, _| panic!("unexpected late callback"),
            || panic!("unexpected late sleep"),
        );
        assert_eq!(polls, 3);
        assert_eq!(blocks, 0);
        assert_eq!(info.current_value, 10);
        assert_eq!(late, None);

        // Overshoot still surfaces through info.current_value != target in Port::submit.
        let (over, late) = wait_for_target(
            Duration::from_millis(20),
            (10, &CompletionGroupInfoV3::default()),
            || scal::SCAL_SUCCESS,
            || panic!("unexpected blocking wait"),
            |out| {
                out.current_value = 11;
                scal::SCAL_SUCCESS
            },
            |_, _, _| panic!("unexpected late callback"),
            || panic!("unexpected late sleep"),
        );
        assert_eq!(over.current_value, 11);
        assert_eq!(late, None);
    }

    #[test]
    fn wait_for_target_spin_budget_expiry_and_errors_fall_back_to_blocking_diagnostics() {
        // 1. Spin budget expiry falls back cleanly to blocking wait.
        let mut polls = 0usize;
        let blocks = std::cell::Cell::new(0usize);
        let mut lates = 0usize;
        let mut sleeps = 0usize;
        let (info, late) = wait_for_target(
            Duration::from_micros(50),
            (7, &CompletionGroupInfoV3::default()),
            || {
                polls += 1;
                scal::SCAL_TIMED_OUT
            },
            || {
                let n = blocks.get() + 1;
                blocks.set(n);
                if n == 1 {
                    scal::SCAL_TIMED_OUT
                } else {
                    scal::SCAL_SUCCESS
                }
            },
            |out| {
                out.current_value = if blocks.get() >= 2 { 7 } else { 6 };
                scal::SCAL_SUCCESS
            },
            |wait, read, info| {
                lates += 1;
                assert_eq!(wait, scal::SCAL_TIMED_OUT);
                assert_eq!(read, scal::SCAL_SUCCESS);
                assert_eq!(info.current_value, 6);
            },
            || sleeps += 1,
        );
        assert!(polls >= 1);
        assert_eq!(blocks.get(), 2);
        assert_eq!(lates, 1);
        assert_eq!(sleeps, 1);
        assert_eq!(info.current_value, 7);
        assert_eq!(late, Some(scal::SCAL_TIMED_OUT));

        // 2. Non-timeout SCAL error during spin immediately falls back to blocking wait.
        let mut polls = 0usize;
        let mut blocks = 0usize;
        let (info, late) = wait_for_target(
            Duration::from_millis(50),
            (9, &CompletionGroupInfoV3::default()),
            || {
                polls += 1;
                -5
            },
            || {
                blocks += 1;
                scal::SCAL_SUCCESS
            },
            |out| {
                out.current_value = 9;
                scal::SCAL_SUCCESS
            },
            |_, _, _| panic!("unexpected late callback"),
            || panic!("unexpected late sleep"),
        );
        assert_eq!(polls, 1);
        assert_eq!(blocks, 1);
        assert_eq!(info.current_value, 9);
        assert_eq!(late, None);

        // 3. Spin reports SCAL_SUCCESS but get_info disagrees (< target or error):
        // falls through to blocking wait without accepting incomplete state.
        let mut blocks = 0usize;
        let mut info_calls = 0usize;
        let (info, late) = wait_for_target(
            Duration::from_millis(50),
            (12, &CompletionGroupInfoV3::default()),
            || scal::SCAL_SUCCESS,
            || {
                blocks += 1;
                scal::SCAL_SUCCESS
            },
            |out| {
                info_calls += 1;
                if info_calls == 1 {
                    out.current_value = 11;
                } else {
                    out.current_value = 12;
                }
                scal::SCAL_SUCCESS
            },
            |_, _, _| panic!("unexpected late callback"),
            || panic!("unexpected late sleep"),
        );
        assert_eq!(info_calls, 2);
        assert_eq!(blocks, 1);
        assert_eq!(info.current_value, 12);
        assert_eq!(late, None);
    }
}
