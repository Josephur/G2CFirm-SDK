// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exclusive, single-flight stock compute scheduler transport for ROT.

use super::super::{STAGING, submit::Credits};
use super::*;
use crate::rot::{ImagePlan, check_queue_image};
use crate::scal::{CompletionGroupInfoV3, StreamInfo};
use std::{fs, path};

const PAGE: usize = 4096;
mod dma;
const _: () = assert!(PAGE >= TABLE_BYTES as usize);
const TABLE_OFFSET: usize = (PAGE - TABLE_BYTES as usize) / 2;
const SCHEDULER: [u8; 32] = [
    0xab, 0xad, 0x56, 0x2f, 0x2a, 0x0a, 0xb9, 0xe8, 0xbd, 0x91, 0x31, 0x0d, 0xd6, 0x8a, 0xe0, 0x79,
    0x9e, 0xf1, 0xbe, 0x18, 0x19, 0x44, 0x49, 0x17, 0x49, 0x14, 0xce, 0x41, 0x71, 0x7a, 0x25, 0xd3,
];

fn images(profile: QueueProfile) -> Result<()> {
    validate_environment(Images::RotQueue(profile))?;
    let dir =
        crate::host::library_env("HABANA_SCAL_BIN_PATH").ok_or("missing ROT image directory")?;
    let dir = path::Path::new(&dir);
    match profile {
        QueueProfile::QuarterTurns => check_queue_image(&fs::read(dir.join("eng_g2cf_rot.bin"))?)?,
        QueueProfile::Axes => {
            crate::rot::check_axes_image(&fs::read(dir.join("eng_g2cf_rot_axes.bin"))?)?
        }
    }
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
    images(QueueProfile::QuarterTurns)?;
    check_libraries()
}

/// Verify the eight-orientation worker and the stock scheduler offline.
pub fn axes_preflight() -> Result<()> {
    images(QueueProfile::Axes)?;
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

fn page(plan: &Plan, n: u32, planes: [impl Into<OrientedPlane>; 2]) -> Result<[u8; PAGE]> {
    let mut bytes = [0x97 ^ n as u8; PAGE];
    let table = plan
        .oriented_table(n, planes.map(Into::into))?
        .map(u32::to_le_bytes);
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
    fn extract_outputs(&self, after: &[u8]) -> [Vec<u8>; 2] {
        std::array::from_fn(|i| {
            let p = self.planes[i];
            let len = (p.width * p.height) as usize;
            if p.dst_stride == p.output_width() {
                let start = i * LANE + p.dst as usize;
                return after[start..start + len].to_vec();
            }
            let mut output = Vec::with_capacity(len);
            for y in 0..p.output_height() {
                let j = i * LANE + (p.dst + y * p.dst_stride) as usize;
                output.extend_from_slice(&after[j..j + p.output_width() as usize]);
            }
            output
        })
    }

    fn dense_outputs<'a>(&self, after: &'a [u8]) -> Option<[&'a [u8]; 2]> {
        if after.len() != DATA {
            return None;
        }
        let p0 = self.planes[0];
        let p1 = self.planes[1];
        if p0.dst_stride != p0.output_width() || p1.dst_stride != p1.output_width() {
            return None;
        }
        let s0 = p0.dst as usize;
        let l0 = (p0.width * p0.height) as usize;
        let s1 = LANE + p1.dst as usize;
        let l1 = (p1.width * p1.height) as usize;
        Some([&after[s0..s0 + l0], &after[s1..s1 + l1]])
    }

    #[cfg(test)]
    fn result(&self, plan: &Plan, n: u32, after: &[u8]) -> Result<Rotation> {
        self.verify(plan, n, after)?;
        Ok(Rotation {
            ordinal: n,
            cg_sob: plan.stock_cg(n)?,
            outputs: self.extract_outputs(after),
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
    completed: u32,
    failed: bool,
    lanes: Vec<u8>,
    expected: [Vec<u8>; 2],
    batch_transfers: bool,
}

fn pair_budget(failed: bool, completed: u32, tx: u64, rx: u64, batched: bool) -> u32 {
    if failed {
        return 0;
    }
    // Each of one upload and two downloads needs one or two completions.
    let submissions = if batched { 1 } else { 2 };
    u64::from(MAX_JOBS.saturating_sub(completed))
        .min((u64::MAX - tx) / submissions)
        .min((u64::MAX - rx) / (2 * submissions)) as u32
}

impl<'a> Queue<'a> {
    fn bind(session: &'a mut Session, profile: QueueProfile) -> Result<Self> {
        session.dev.check_chain_pools()?;
        let credits = Credits::new(session.compute.state)?;
        let shared = session.shared_span()?;
        if shared.bytes() != PAGE as u64
            || shared.address() as u32 != session.shared.info.core_address
        {
            return Err("unexpected ROT table allocation".into());
        }
        let table = shared.subspan(TABLE_OFFSET as u64, TABLE_BYTES.into())?;
        let owner = Owner::discover(session, Some((table, profile)))?;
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
            completed: 0,
            failed: false,
            lanes: Vec::new(),
            expected: [Vec::new(), Vec::new()],
            batch_transfers: true,
        })
    }

    /// Submit one job on each worker. Inputs are dense row-major bytes.
    /// Offsets and pitches in `planes` describe placements within disjoint
    /// 128 KiB lanes. All padding and every byte outside the two destinations
    /// are compared after completion. A malformed pair is rejected before
    /// submission. A failed execution cannot be retried in this session.
    pub fn submit(&mut self, planes: [Plane; 2], inputs: [&[u8]; 2]) -> Result<Rotation> {
        self.submit_oriented(planes.map(Into::into), inputs)
    }

    /// Submit two oriented byte planes. They may have different transforms
    /// and strides. Extension codes require the axes worker on both ranks.
    pub fn submit_oriented(
        &mut self,
        planes: [OrientedPlane; 2],
        inputs: [&[u8]; 2],
    ) -> Result<Rotation> {
        let job = self.prepare(planes, Some(inputs))?;
        self.run(job)
    }

    fn prepare(&mut self, planes: [OrientedPlane; 2], inputs: Option<[&[u8]; 2]>) -> Result<Job> {
        self.admit(1)?;
        Job::prepare_reusing(
            &self.owner.plan,
            self.completed + 1,
            planes,
            inputs,
            &mut self.lanes,
            &mut self.expected,
        )
    }

    fn submit_borrowed(
        &mut self,
        planes: [OrientedPlane; 2],
        inputs: [&[u8]; 2],
        mut place: impl FnMut([&[u8]; 2]) -> std::result::Result<(), crate::rot::Error>,
    ) -> Result<()> {
        let job = self.prepare(planes, Some(inputs))?;
        self.run_with(job, |job, plan, n, after| {
            let _ = plan.stock_cg(n)?;
            if let Some(slices) = job.dense_outputs(after) {
                place(slices)?;
            } else {
                let outputs = job.extract_outputs(after);
                place([&outputs[0], &outputs[1]])?;
            }
            Ok(())
        })
    }

    /// Send the complete lanes and their table in one PDMA batch per phase
    /// (the default). Disable for separate submissions and completions as a
    /// diagnostic control. Both modes verify all bytes before and after
    /// execution. A change affects subsequent jobs and [Self::remaining_jobs].
    pub fn set_transfer_batching(&mut self, enabled: bool) {
        self.batch_transfers = enabled;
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
            self.batch_transfers,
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
    /// Each pair executes through the full Queue 0 submission, readback and
    /// guard verification path. The result has dense rows with unchanged
    /// channel order.
    ///
    /// For a single-pass half turn use [ImagePlan::oriented] with
    /// [crate::rot::Orientation::HalfTurn] on [with_axes_queue].
    /// [ImagePlan::new] with [crate::rot::Angle::HalfTurn] uses two quarter
    /// turns on either worker profile.
    ///
    /// An unsupported orientation, short input or insufficient queue budget
    /// rejects the call before allocating output or submitting the first pair.
    /// A device error discards the partial image and ends admission.
    pub fn rotate(&mut self, plan: &ImagePlan, input: &[u8]) -> Result<Vec<u8>> {
        self.admit(plan.jobs())?;
        plan.check_worker(&self.owner.plan)?;
        plan.apply_borrowed(input, self.completed, |planes, inputs, place| {
            self.submit_borrowed(planes, inputs, place)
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

    fn run(&mut self, job: Job) -> Result<Rotation> {
        self.run_with(job, |job, plan, n, after| {
            Ok(Rotation {
                ordinal: n,
                cg_sob: plan.stock_cg(n)?,
                outputs: job.extract_outputs(after),
            })
        })
    }

    fn run_with<T>(
        &mut self,
        job: Job,
        extract: impl FnOnce(&Job, &Plan, u32, &[u8]) -> Result<T>,
    ) -> Result<T> {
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
        dma::upload(self.session, n, &job.before, &page, self.batch_transfers)?;
        let (input, table) = dma::download(self.session, n, self.batch_transfers)?;
        if input != job.before || table != page {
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
        // Wait for the host-mapped compute CG first to avoid polling PCIe BAR
        // MMIO while the workers are still running. Because the worker signals
        // CG before publishing terminal counters and consuming the final Q0
        // word, independently drain both workers before proving retirement.
        let waited = self
            .credits
            .wait(&mut self.session.compute, &self.session.dev, n.into());
        let late = self.owner.drain_queue(n);
        self.boundary(n)?;
        self.owner.packets(&job)?;
        self.boundary(n)?;
        pending.proved();
        self.completed = n;
        waited?;
        if late {
            return Err("ROT worker completion was late".into());
        }
        // Validate both the guarded table page and full two-rank lanes in the
        // borrowed staging slices before extracting any output bytes.
        let (after, table) = dma::download(self.session, n, self.batch_transfers)?;
        if table != page {
            return Err("ROT table or its guards changed after completion".into());
        }
        job.verify(&self.owner.plan, n, after)?;
        let result = extract(&job, &self.owner.plan, n, after)?;
        self.owner.packets(&job)?;
        self.boundary(n)?;
        self.lanes = job.before;
        self.expected = job.expected;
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
    with_profile(QueueProfile::QuarterTurns, f)
}

/// Open the worker with all eight orientations, including single-pass
/// half turns. Requires its own opt-in worker and override. This uses the
/// same exclusive queue and retirement checks as [with_queue].
pub fn with_axes_queue<T>(f: impl FnOnce(&mut Queue<'_>) -> Result<T>) -> Result<T> {
    with_profile(QueueProfile::Axes, f)
}

fn with_profile<T>(
    profile: QueueProfile,
    f: impl FnOnce(&mut Queue<'_>) -> Result<T>,
) -> Result<T> {
    images(profile)?;
    let mut session = Session::acquire_sized(Images::RotQueue(profile), DATA as u64, PAGE as u64)?;
    let result = (|| {
        let mut queue = Queue::bind(&mut session, profile)?;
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
            let job = queue.prepare(planes.map(Into::into), None)?;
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
