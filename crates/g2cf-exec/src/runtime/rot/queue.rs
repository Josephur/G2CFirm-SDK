// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exclusive, single-flight stock compute scheduler transport for ROT.

use super::super::{STAGING, submit::Credits};
use super::*;
use crate::rot::{ImagePlan, check_queue_image};
use crate::scal::{CompletionGroupInfoV3, StreamInfo};
use std::{env, fs, path};

const PAGE: usize = 4096;
// The retirement checks below expect one stock dispatch per transfer.
const _: () =
    assert!(DATA as u64 <= STAGING && PAGE as u64 <= STAGING && PAGE >= TABLE_BYTES as usize);
const TABLE_OFFSET: usize = (PAGE - TABLE_BYTES as usize) / 2;
const SCHEDULER: [u8; 32] = [
    0xab, 0xad, 0x56, 0x2f, 0x2a, 0x0a, 0xb9, 0xe8, 0xbd, 0x91, 0x31, 0x0d, 0xd6, 0x8a, 0xe0, 0x79,
    0x9e, 0xf1, 0xbe, 0x18, 0x19, 0x44, 0x49, 0x17, 0x49, 0x14, 0xce, 0x41, 0x71, 0x7a, 0x25, 0xd3,
];

fn images() -> Result<()> {
    validate_environment(Images::RotQueue)?;
    let dir = env::var_os("HABANA_SCAL_BIN_PATH").ok_or("missing ROT image directory")?;
    let dir = path::Path::new(&dir);
    check_queue_image(&fs::read(dir.join("eng_g2cf_rot.bin"))?)?;
    let sched = dir.join("sched_cmpt_media.bin");
    // Tier C. The stock scheduler-to-worker dialect is part of this pin.
    if fs::read_link(&sched)? != path::Path::new("/opt/habanalabs/engines_fw/sched_cmpt_media.bin")
        || g2cf_proto::crypto::sha256(&fs::read(sched)?) != SCHEDULER
    {
        return Err("unverified ROT compute scheduler".into());
    }
    Ok(())
}

/// Verify both image identities, the unchanged stock symlinks, the SCAL
/// patch and shared library pins without opening an accelerator.
pub fn queue_preflight() -> Result<()> {
    images()?;
    check_libraries()
}

// Scope this guard inside the borrowing operation. It runs *before* any
// backing storage, driver mapping, SCAL instance or outer lease can drop.
// An error from the submit call is ambiguous even if its cached PI stayed
// unchanged. There is no offline cancellation protocol for this profile.
pub(super) struct Retention {
    stage: &'static str,
    ordinal: u32,
    hold: Option<fn(&'static str, u32)>,
}

fn retain(stage: &'static str, n: u32) {
    let _ = writeln!(
        std::io::stderr().lock(),
        "ROT {stage} job {n} has no retirement proof. Holding the lease, mappings and all buffers for controlled recovery."
    );
    loop {
        std::thread::sleep(Duration::from_secs(1));
    }
}

impl Retention {
    pub(super) fn arm(stage: &'static str, ordinal: u32) -> Self {
        Self {
            stage,
            ordinal,
            hold: Some(retain),
        }
    }

    pub(super) fn proved(mut self) {
        self.hold = None;
    }
}

impl Drop for Retention {
    fn drop(&mut self) {
        if let Some(hold) = self.hold {
            hold(self.stage, self.ordinal);
        }
    }
}

pub(super) fn cg_base(info: &StreamInfo, cg: &CompletionGroupInfoV3, n: u32) -> Result<u32> {
    if n > MAX_JOBS
        || info.index != 1
        || info.current_pi != n * 256
        || info.command_alignment != 256
        || info.submission_alignment != 1
        || info.control_core_buffer.is_null()
        || info.scheduler_handle.is_null()
        || info.scheduler_handle != cg.scheduler_handle
        || info.is_direct_mode != 0
        || cg.is_direct_mode != 0
        || cg.index_in_scheduler != info.index
        || cg.current_value != u64::from(n)
        || cg.sm != 3
        || cg.sm_base_addr != 0x1000_007f_fc70_0000
        || cg.sos_base != 1152
        || cg.sos_num != 128
        || cg.tdr_enabled != 1
        || cg.force_order != 1
        || cg.force_order_inc_value != 1
        || cg.num_slave_schedulers != 0
    {
        return Err(
            "ROT requires exclusive compute1, one full fetch per pair and the ordered SM3 CG"
                .into(),
        );
    }
    Ok(cg.sm * 8192 + cg.sos_base)
}

fn page(plan: &Plan, n: u32, planes: [Plane; 2]) -> Result<[u8; PAGE]> {
    let mut bytes = [0x97 ^ n as u8; PAGE];
    let table = plan.table(n, planes)?.map(u32::to_le_bytes);
    bytes[TABLE_OFFSET..TABLE_OFFSET + TABLE_BYTES as usize].copy_from_slice(table.as_flattened());
    Ok(bytes)
}

/// A checked result from one paired scheduler job.
#[derive(Debug)]
pub struct Rotation {
    /// One-based completion count from this exclusive session.
    pub ordinal: u32,
    /// Global SM3 short SOB acknowledged by both workers.
    pub cg_sob: u32,
    /// Two tightly packed output images, in worker order.
    pub outputs: [Vec<u8>; 2],
}

impl Job {
    fn result(&self, plan: &Plan, n: u32, after: &[u8]) -> Result<Rotation> {
        self.verify(plan, n, after)?;
        let outputs = std::array::from_fn(|i| {
            let p = self.planes[i];
            let mut output = Vec::with_capacity((p.width * p.height) as usize);
            for y in 0..p.width {
                let j = i * LANE + (p.dst + y * p.dst_stride) as usize;
                output.extend_from_slice(&after[j..j + p.height as usize]);
            }
            output
        });
        Ok(Rotation {
            ordinal: n,
            cg_sob: plan.stock_cg(n)?,
            outputs,
        })
    }
}

fn workers_done(plan: &Plan, n: u32, first: [Ctrl; 2], second: [Ctrl; 2], raw: [u32; 8]) -> bool {
    plan.stock_cg(n).is_ok()
        && raw == totals(n)
        && second.iter().enumerate().all(|(i, c)| {
            stable(first[i], *c) && plan.check_terminal(i as u32, n, c, raw[i]).is_ok()
        })
}

impl Owner {
    fn drain_queue(&self, n: u32) -> bool {
        let start = Instant::now();
        let mut late = false;
        loop {
            let first = self.workers.each_ref().map(control);
            let raw = self.resources.all_counters();
            let second = self.workers.each_ref().map(control);
            if workers_done(&self.plan, n, first, second, raw)
                && self.resources.all_counters() == raw
            {
                return late;
            }
            if !late && start.elapsed() >= WAIT {
                late = true;
                let _ = writeln!(
                    std::io::stderr().lock(),
                    "ROT queue {n} awaiting both workers, holding SCAL and all buffers, SM2={raw:?}, {second:#x?}"
                );
            }
            if late {
                std::thread::sleep(Duration::from_millis(100));
            } else {
                std::hint::spin_loop();
            }
        }
    }

    fn packets(&self, job: &Job) -> Result<()> {
        for (i, map) in self.workers.iter().enumerate() {
            if map.read::<122>(PACKET_OFFSET) != job.packets[i] {
                return Err(format!("ROT rank {i} physical packet mismatch").into());
            }
        }
        Ok(())
    }
}

/// An exclusive, synchronous two-rank Queue 0 owner, scoped by [with_queue].
/// No arbitrary command buffers, device addresses or streams are accepted.
pub struct Queue<'a> {
    owner: Owner,
    session: &'a mut Session,
    credits: Credits,
    shared: Span,
    completed: u32,
    failed: bool,
    lanes: Vec<u8>,
}

fn pair_budget(failed: bool, completed: u32, tx: u64, rx: u64) -> u32 {
    if failed {
        return 0;
    }
    // Each pair uploads two spans and reads both before and after execution.
    u64::from(MAX_JOBS.saturating_sub(completed))
        .min((u64::MAX - tx) / 2)
        .min((u64::MAX - rx) / 4) as u32
}

impl<'a> Queue<'a> {
    fn bind(session: &'a mut Session) -> Result<Self> {
        session.dev.check_chain_pools()?;
        let credits = Credits::new(session.compute.state)?;
        let shared = session.shared_span()?;
        if shared.bytes() != PAGE as u64
            || shared.address() as u32 != session.shared.info.core_address
        {
            return Err("unexpected ROT table allocation".into());
        }
        let table = shared.subspan(TABLE_OFFSET as u64, TABLE_BYTES.into())?;
        let owner = Owner::discover(session, Some(table))?;
        for boot in &owner.boots {
            let cfg = u64::from(boot.aux[3]) << 32 | u64::from(boot.aux[5]);
            if shared.overlaps(Arena::hbm(cfg, 252)?.backing()) {
                return Err("ROT table guards overlap a boot record".into());
            }
        }
        owner.bind()?;
        Ok(Self {
            owner,
            session,
            credits,
            shared,
            completed: 0,
            failed: false,
            lanes: Vec::new(),
        })
    }

    /// Submit one job on each worker. Inputs are dense row-major bytes.
    /// Offsets and pitches in `planes` describe placements within disjoint
    /// 128 KiB lanes. All padding and every byte outside the two destinations
    /// are compared after completion. A malformed pair is rejected before
    /// submission. A failed execution cannot be retried in this session.
    pub fn submit(&mut self, planes: [Plane; 2], inputs: [&[u8]; 2]) -> Result<Rotation> {
        self.admit(1)?;
        let job = Job::prepare(
            &self.owner.plan,
            self.completed + 1,
            planes,
            Some(inputs),
            std::mem::take(&mut self.lanes),
        )?;
        self.run(job)
    }

    /// Remaining paired submissions in this session. Returns zero if an
    /// execution error ended admission. Compare with [ImagePlan::jobs].
    #[must_use]
    pub fn remaining_jobs(&self) -> u32 {
        pair_budget(
            self.failed,
            self.completed,
            self.session.tx.state.current_value,
            self.session.rx.state.current_value,
        )
    }

    fn admit(&self, jobs: u32) -> Result<()> {
        if self.failed {
            return Err("ROT queue owner is unusable after an error".into());
        }
        if jobs > self.remaining_jobs() {
            return Err("ROT request exceeds worker or transfer counter budget".into());
        }
        Ok(())
    }

    /// Rotate an interleaved image using the existing paired U8 workers.
    /// Each pair goes through [Self::submit], including full readback and
    /// guard checks. The result has dense rows with unchanged channel order.
    ///
    /// The complete image must fit the remaining queue budget. A bad input
    /// length or insufficient budget rejects the call before the first pair.
    /// A device error discards the partial image and ends admission.
    pub fn rotate(&mut self, plan: &ImagePlan, input: &[u8]) -> Result<Vec<u8>> {
        self.admit(plan.jobs())?;
        plan.apply(input, self.completed, |planes, inputs| {
            Ok(self.submit(planes, inputs)?.outputs)
        })
    }

    fn boundary(&self, n: u32) -> Result<()> {
        let port = &self.session.compute;
        let base = cg_base(&port.info, &port.state, n)?;
        if self.credits.published() != u64::from(n)
            || self.owner.plan.binding(0)?.cg_base != base
            || port.info.control_core_buffer != port.ring.handle
        {
            return Err("ROT scheduler counter, ring or grant mismatch".into());
        }
        self.owner.boundary(n)
    }

    // Each <=256 KiB transfer uses a single stock PDMA dispatch. A failed
    // submission must never free or overwrite that port's staging buffer.
    fn upload(&mut self, span: Span, bytes: &[u8], n: u32) -> Result<()> {
        let target = self
            .session
            .tx
            .state
            .current_value
            .checked_add(1)
            .ok_or("TX wrap")?;
        let pending = Retention::arm("upload", n);
        let result = self.session.upload(span, bytes);
        if self.session.tx.state.current_value == target {
            pending.proved();
        }
        result
    }

    fn inspect<T>(
        session: &mut Session,
        span: Span,
        n: u32,
        inspect: impl FnOnce(&[u8]) -> Result<T>,
    ) -> Result<T> {
        let target = session
            .rx
            .state
            .current_value
            .checked_add(1)
            .ok_or("RX wrap")?;
        let pending = Retention::arm("download", n);
        let result = session.consume_download(span, inspect);
        if session.rx.state.current_value == target {
            pending.proved();
        }
        result
    }

    fn run(&mut self, job: Job) -> Result<Rotation> {
        self.admit(1)?;
        let n = self.completed + 1;
        let page = page(&self.owner.plan, n, job.planes)?;
        let port = &self.session.compute;
        let words = port
            .builder()?
            .rot(&self.owner.plan, port.info.index, port.completion(), RANKS)?
            .finish()?;
        self.failed = true;
        self.boundary(n - 1)?;
        let data = self.session.hbm;
        self.upload(data, &job.before, n)?;
        self.upload(self.shared, &page, n)?;
        if !Self::inspect(self.session, data, n, |b| Ok(b == job.before))?
            || !Self::inspect(self.session, self.shared, n, |b| Ok(b == page))?
        {
            return Err("ROT input, table, poison or guard staging mismatch".into());
        }
        self.boundary(n - 1)?;
        let pending = Retention::arm("stock scheduler", n);
        let issued = self
            .credits
            .issue(&mut self.session.compute, &self.session.dev, &words, 1);
        if let Err(e) = issued {
            let _ = writeln!(
                std::io::stderr().lock(),
                "ROT job {n} submission failed, {e}"
            );
            return Err(e);
        }
        // The worker signals CG before it publishes the terminal counters
        // and poisons the consumed Q0 words. Require both independently.
        let late = self.owner.drain_queue(n);
        let waited = self
            .credits
            .wait(&mut self.session.compute, &self.session.dev, n.into());
        self.boundary(n)?;
        self.owner.packets(&job)?;
        self.boundary(n)?;
        pending.proved();
        self.completed = n;
        waited?;
        if late {
            return Err("ROT worker completion was late".into());
        }
        // Validate each transfer in the borrowed staging slice before the next
        // transfer reuses it. Only the dense worker output leaves this scope.
        let result = Self::inspect(self.session, data, n, |after| {
            job.result(&self.owner.plan, n, after)
        })?;
        if !Self::inspect(self.session, self.shared, n, |b| Ok(b == page))? {
            return Err("ROT table or its guards changed after completion".into());
        }
        self.owner.packets(&job)?;
        self.boundary(n)?;
        self.lanes = job.before;
        self.failed = false;
        Ok(result)
    }

    fn finish(&self) -> Result<()> {
        self.boundary(self.completed)?;
        if self.completed != 0 {
            self.owner.resources.clear_pair(&self.session.dev.api)?;
        }
        if self.failed {
            return Err("ROT queue execution failed".into());
        }
        Ok(())
    }
}

/// Open an isolated, pinned Queue 0 override, execute a synchronous callback
/// and verify retirement before closing SCAL. An uncertain publication
/// retains the lease and mappings, including during Rust unwinding.
/// Use [queue_preflight] for a software-only check.
pub fn with_queue<T>(f: impl FnOnce(&mut Queue<'_>) -> Result<T>) -> Result<T> {
    images()?;
    let mut session = Session::acquire_sized(Images::RotQueue, DATA as u64, PAGE as u64)?;
    let result = (|| {
        let mut queue = Queue::bind(&mut session)?;
        let result = f(&mut queue);
        Device::combine(result, queue.finish())
    })();
    session.dev.finish(result)
}

/// Run one opposite-direction pair or the full guarded sweep on stock Q0.
pub fn run_queue(trial: Trial) -> Result<()> {
    let jobs = cases(trial);
    if jobs.is_empty() || jobs.len() > MAX_JOBS as usize {
        return Err("expected a ROT queue single or sweep trial".into());
    }
    let count = jobs.len();
    let pixels = with_queue(|queue| {
        let mut pixels = 0;
        for planes in jobs {
            let n = queue.completed + 1;
            let job = Job::new(&queue.owner.plan, n, planes)?;
            pixels += job.pixels;
            let receipt = queue.run(job)?;
            if n == 1 || n as usize == count || n.is_multiple_of(256) {
                eprintln!(
                    "ROT queue {n}/{count} both ranks exact, CG={n}, SM3 SOB={}, SM2={:?}, Q0 words/rank={}",
                    receipt.cg_sob,
                    totals(n),
                    n * 13
                );
            }
        }
        Ok(pixels)
    })?;
    println!(
        "ROT queue {trial:?} PASS  2 workers  {count} paired jobs  {pixels} exact pixels  clean close"
    );
    Ok(())
}

#[cfg(test)]
mod tests;
