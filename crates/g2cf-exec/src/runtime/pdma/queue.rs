// SPDX-License-Identifier: MIT OR Apache-2.0
//! Opt-in stock compute-scheduler Q0. GPQ1 on both workers, or GPQ2 on
//! RX only. The owner serializes the three scheduler streams through drain.
use super::super::{Port, submit::Credits};
use super::*;
use crate::{
    pdma::{audit_device_queue_image, audit_stock_queue_image, device, queue::StockStream},
    scal::CompletionGroupInfoV3,
};
use p::{PdmaWindow, QueueTransfer, StockLease};
use std::{fs, path::Path};

const RX_Q0: super::super::ImagePin = (
    "eng_g2cf_pdma_rx.bin",
    &["afc30e490892dae50fbb095f3c077d45e614aa3cb9a7790340a7e89dbd9f9abb"],
);
const TX_Q0: super::super::ImagePin = (
    "eng_g2cf_pdma_tx.bin",
    &["bbb38b6709c76fe9da9106e4dd6663df71289326c9f98dfc2dd2cd67569a2614"],
);

const RX_DEVICE: super::super::ImagePin = (
    "eng_g2cf_pdma_rx.bin",
    &["5cf63db07ca454c43d53ff069dd4a99e89cd0cdc5f5d65a62bc42d0882f9f5f3"],
);

pub(super) fn images(device: bool) -> Result<()> {
    let rx = if device { RX_DEVICE } else { RX_Q0 };
    check_images(OVERRIDE_BOTH_JSON.as_bytes(), &[rx, TX_Q0])?;
    let value =
        crate::host::library_env("HABANA_SCAL_BIN_PATH").ok_or("missing image directory")?;
    let dir = Path::new(&value);
    let stock = Path::new("/opt/habanalabs/engines_fw");
    let scheduler = "sched_cmpt_media.bin";
    if fs::read_link(dir.join(scheduler))? != stock.join(scheduler) {
        return Err("PDMA Q0 requires an unchanged stock scheduler link".into());
    }
    // The observed pin and scheduler-to-Q0 wire are inseparable.
    crate::pdma::capture::check_stock(stock)?;
    audit_stock_queue_image(&fs::read(dir.join(TX_Q0.0))?, Role::Tx)?;
    let bin = fs::read(dir.join(rx.0))?;
    if device {
        audit_device_queue_image(&bin)?;
    } else {
        audit_stock_queue_image(&bin, Role::Rx)?;
    }
    Ok(())
}

/// Relative byte offsets within this owner's pinned host and HBM allocations.
#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub host: u32,
    pub device: u32,
    pub bytes: u32,
}

fn slot(role: Role) -> usize {
    if role == Role::Rx { 0 } else { 4 }
}

fn grant(
    role: Role,
    state: CompletionGroupInfoV3,
    host: u64,
    hbm: u64,
    bytes: u32,
    budget: u32,
) -> Result<StockLease> {
    Credits::new(state)?;
    let (index, first) = if role == Role::Tx {
        (6, 6144)
    } else {
        (3, 6168)
    };
    // SCAL default_edma_v3, checked independently against the live V3
    // binding. Use the binding for all actual addresses and limits.
    if state.index_in_scheduler != index
        || state.sm != 3
        || state.sm_base_addr != 0x1000_007f_fc70_0000
        || state.sos_base != first
        || state.sos_num != 4
        || state.current_value != 0
        || state.tdr_enabled != 1
    {
        return Err("PDMA Q0 group differs from pinned ordered stream".into());
    }
    let lease = StockLease {
        magic: p::STOCK_LEASE_MAGIC,
        seq: 1,
        role: role as u32,
        queue_mask: 1,
        hbm: PdmaWindow {
            base: hbm,
            bytes,
            alignment: 128,
        },
        host: PdmaWindow {
            base: host,
            bytes,
            alignment: 128,
        },
        sob_first: state.sm * 8192 + state.sos_base,
        sob_count: state.sos_num,
        receipt_first: sync::SM * 8192 + sync::SOB + slot(role) as u32,
        commands: budget,
        ..StockLease::default()
    };
    lease
        .validate(role, 1)
        .map_err(|e| format!("PDMA Q0 grant {e:?}"))?;
    Ok(lease)
}

/// The stock device copy stream is separate from the readback stream.
/// Their physical destination is the same RX engine queue. Never use
/// the two ports concurrently.
pub(super) fn device_port(session: &mut Session) -> Result<Port> {
    use crate::pdma::device::{FIRST, INDEX};
    let port = Port::bind(
        &mut session.dev,
        c"pdma_device2device0",
        c"pdma_device2device_completion_queue0",
        INDEX,
    )?;
    for (p, index, first) in [
        (&port, INDEX, FIRST),
        (&session.rx, 3, 6168),
        (&session.tx, 6, 6144),
    ] {
        Credits::new(p.state)?;
        if p.state.scheduler_handle != session.compute.state.scheduler_handle
            || p.info.command_alignment != 256
            || p.info.submission_alignment != 1
            || p.info.current_pi != 0
            || p.info.index != index
            || p.state.index_in_scheduler != index
            || p.state.sm != 3
            || p.state.sm_base_addr != 0x1000_007f_fc70_0000
            || p.state.sos_base != first
            || p.state.sos_num != 4
            || p.state.current_value != 0
            || p.state.tdr_enabled != 1
            || p.state.tdr_value != 0
        {
            return Err("stock PDMA streams, ordered groups or initial cursors mismatched".into());
        }
    }
    if port.stream == session.rx.stream
        || port.stream == session.tx.stream
        || port.cg == session.rx.cg
        || port.cg == session.tx.cg
        || port.ring.handle == session.rx.ring.handle
        || port.ring.handle == session.tx.ring.handle
        || session.staging.bytes != super::super::STAGING
    {
        return Err("device copy stream or ring aliases another producer".into());
    }
    Ok(port)
}

fn device_grant(host: StockLease, state: CompletionGroupInfoV3) -> Result<p::DeviceLease> {
    Credits::new(state)?;
    if state.index_in_scheduler != device::INDEX
        || state.sm != 3
        || state.sm_base_addr != 0x1000_007f_fc70_0000
        || state.sos_base != device::FIRST
        || state.sos_num != 4
        || state.current_value != 0
        || state.tdr_enabled != 1
        || state.tdr_value != 0
    {
        return Err("PDMA device CG differs from the measured stream".into());
    }
    let b = p::DeviceLease {
        magic: p::DEVICE_LEASE_MAGIC,
        seq: host.seq,
        role: host.role,
        queue_mask: host.queue_mask,
        hbm: host.hbm,
        sram: host.sram,
        host: host.host,
        sob_first: host.sob_first,
        sob_count: host.sob_count,
        receipt_first: host.receipt_first,
        watchdog_mask: host.watchdog_mask,
        first_slot: host.first_slot,
        initial: host.initial,
        commands: host.commands,
        device_first: state.sm * 8192 + state.sos_base,
        device_count: state.sos_num,
        device_commands: host.commands,
        ..p::DeviceLease::default()
    };
    b.validate(1).map_err(|e| format!("GPQ2 grant {e:?}"))?;
    if b.download() != host {
        return Err("GPQ2 projection changed its D2H grant".into());
    }
    Ok(b)
}

fn control(worker: &Worker) -> Ctrl {
    Ctrl::from_words(worker.map.read(p::CTRL_OFFSET))
}

// Tier B SCAL completion_group.cpp:1-68 exposes the scheduler's expected
// progress through the TDR engines counter. Check the V3 readback only
// after both producers are stopped. It never authorizes release of a DMA.
fn idle_watchdog(
    previous: &CompletionGroupInfoV3,
    current: &CompletionGroupInfoV3,
    commands: u32,
) -> bool {
    super::super::submit::same_binding(previous, current)
        && previous.current_value == u64::from(commands)
        && current.current_value == u64::from(commands)
        && current.tdr_enabled == 1
        && current.tdr_value == u64::from(commands)
}

pub(super) fn verify_watchdog(dev: &Device, port: &Port, role: Role, commands: u32) -> Result<()> {
    let mut now = CompletionGroupInfoV3::default();
    // SAFETY: this is the same owner-held CG handle used to wait for every
    // target. The full SCAL V3 record stays live for the duration of the call.
    super::super::check("PDMA final watchdog readback", unsafe {
        (dev.api.scal_completion_group_get_infoV3)(port.cg, &mut now)
    })?;
    let ok = idle_watchdog(&port.state, &now, commands);
    let _ = writeln!(
        std::io::stderr().lock(),
        "PDMA {role:?} stream={} final commands={commands} CG={} TDR={} verified={ok}",
        port.state.index_in_scheduler,
        now.current_value,
        now.tdr_value
    );
    if !ok {
        return Err(format!("PDMA {role:?} watchdog, CG or binding mismatch").into());
    }
    Ok(())
}

fn publish(worker: &mut Worker, words: &[u32; 32]) -> Result<()> {
    let seq = worker
        .last
        .seq
        .checked_add(1)
        .ok_or("lease sequence exhausted")?;
    if seq != words[1] || !stable(control(worker), worker.last) {
        return Err("PDMA Q0 control changed before lease publication".into());
    }
    worker.map.write(p::LEASE_OFFSET, words);
    if worker.map.read::<32>(p::LEASE_OFFSET) != *words || !stable(control(worker), worker.last) {
        return Err("PDMA Q0 staging changed".into());
    }
    worker.map.publish(SEQ, seq);
    let want = Ctrl {
        seq,
        ack: seq,
        ..worker.last
    };
    let start = Instant::now();
    loop {
        let a = control(worker);
        if stable(want, a)
            && worker.map.read::<32>(p::LEASE_OFFSET) == *words
            && stable(want, control(worker))
        {
            worker.last = a;
            return Ok(());
        }
        if a.fault != 0 || start.elapsed() >= WAIT {
            return Err(
                format!("PDMA {:?} lease {seq} refused or late {a:x?}", worker.role).into(),
            );
        }
        std::hint::spin_loop();
    }
}

// A stream-submit error may follow a posted doorbell. Keep all buffers,
// workers, the SCAL session and exclusive lease alive on any ambiguous fault,
// including unwinding. Stock copies need the exact CG. GPQ1 additionally
// requires stable worker controls and the complete private receipt proof.
pub(super) struct Retain(pub(super) Option<Role>);
impl Drop for Retain {
    fn drop(&mut self) {
        if let Some(role) = self.0 {
            let _ = writeln!(
                std::io::stderr().lock(),
                "PDMA {role:?} publication or retirement uncertain. Retaining the lease and mappings for recovery."
            );
            loop {
                std::thread::sleep(Duration::from_secs(1));
            }
        }
    }
}

enum Batch<'a> {
    Host(&'a [Region]),
    Device(device::Operation, &'a [device::Region]),
}

struct Bound {
    worker: Worker,
    lease: StockLease,
    stream: StockStream,
    words: [u32; 32],
    armed: bool,
}

impl Bound {
    fn bind(
        session: &Session,
        role: Role,
        bytes: u32,
        budget: u32,
        resources: &Resources,
        device: Option<&Port>,
    ) -> Result<Self> {
        let profile = if device.is_some() {
            Workers::DeviceQueue
        } else {
            Workers::StockQueue
        };
        let mut worker = Worker::discover_profile(&session.dev, role, profile)?;
        let port = if role == Role::Tx {
            &session.tx
        } else {
            &session.rx
        };
        if port.state.scheduler_handle != session.compute.state.scheduler_handle
            || port.info.current_pi != 0
            || port.info.command_alignment != 256
            || port.info.submission_alignment != 1
            || resources.all_counters() != [0; 8]
        {
            return Err("PDMA Q0 requires fresh streams and idle receipts".into());
        }
        let lease = grant(
            role,
            port.state,
            session.staging.info.device_address,
            session.hbm.address(),
            bytes,
            budget,
        )?;
        if resources.pool.sob_address(slot(role) as u32)?
            != (u64::from(p::G2_LBW_HI32) << 32)
                | u64::from(p::sob_id_to_lbw_lo(lease.receipt_first).ok_or("receipt")?)
        {
            return Err("PDMA receipt mapping mismatch".into());
        }
        let ctrl = Ctrl {
            seq: 1,
            ack: 1,
            ..worker.last
        };
        let (words, stream) = if let Some(local) = device {
            let combined = device_grant(lease, local.state)?;
            if resources.pool.sob_address(1)?
                != (u64::from(p::G2_LBW_HI32) << 32)
                    | u64::from(p::sob_id_to_lbw_lo(combined.receipt_first + 1).ok_or("receipt")?)
            {
                return Err("PDMA device receipt mapping mismatch".into());
            }
            (
                combined.words(1),
                StockStream::new_device(combined, port.completion(), local.completion(), ctrl),
            )
        } else {
            (
                lease.words(role, 1),
                StockStream::new(role, lease, port.completion(), ctrl),
            )
        };
        let words = words.map_err(|e| format!("binding {e:?}"))?;
        let stream = stream.map_err(|e| format!("PDMA Q0 stream {e:?}"))?;
        // No stream has been published. A refusal here is pre-issue.
        publish(&mut worker, &words)?;
        Ok(Self {
            worker,
            lease,
            stream,
            words,
            armed: true,
        })
    }

    fn revoke(&mut self) -> Result<()> {
        if self.armed {
            let no_access = if self.words[0] == p::DEVICE_LEASE_MAGIC {
                p::DeviceLease::revoke(2)
            } else {
                StockLease::revoke(self.worker.role, 2)
            }
            .map_err(|e| format!("revoke {e:?}"))?;
            publish(&mut self.worker, &no_access)?;
            self.armed = false;
        }
        Ok(())
    }

    fn issue(
        &mut self,
        port: &mut Port,
        dev: &Device,
        resources: &Resources,
        totals: &mut [u32; 8],
        batch: Batch<'_>,
    ) -> Result<()> {
        let role = self.worker.role;
        let (counter, index) = match batch {
            Batch::Device(..) => (1, device::INDEX),
            Batch::Host(_) if role == Role::Rx => (0, 3),
            Batch::Host(_) => (4, 6),
        };
        let before = self.stream.control();
        let commands = if role == Role::Rx {
            totals[0] + totals[1]
        } else {
            totals[4]
        };
        if !self.armed
            || !stable(before, control(&self.worker))
            || port.state.index_in_scheduler != index
            || port.state.current_value != u64::from(totals[counter])
            || commands != before.queue_cmds
            || resources.all_counters() != *totals
            || self.worker.map.read::<32>(p::LEASE_OFFSET) != self.words
        {
            return Err("PDMA Q0 owner changed before launch".into());
        }
        let mut credits = Credits::new(port.state)?;
        let pi = port.info.current_pi;
        let plan = match batch {
            Batch::Host(regions) => {
                let x = regions_to_transfers(role, &self.lease, regions)?;
                self.stream.prepare(pi, &x)
            }
            Batch::Device(op, regions) => self.stream.prepare_device(pi, op, regions),
        }
        .map_err(|e| format!("PDMA Q0 preflight {e:?}"))?;
        if plan.receipt().receipt_sob != sync::SM * 8192 + sync::SOB + counter as u32
            || plan.receipt().receipt_value != totals[counter] + 1
            || plan.receipt().cg_sob
                != port.state.sm * 8192 + port.state.sos_base + totals[counter] % port.state.sos_num
        {
            return Err("PDMA stream and physical receipt diverged".into());
        }
        let mut expected = *totals;
        expected[counter] = plan.receipt().receipt_value;
        let target = port.state.current_value + 1;
        let mut retain = Retain(Some(role));
        if let Err(err) = credits.issue(port, dev, plan.words(), 1) {
            let _ = writeln!(std::io::stderr().lock(), "PDMA Q0 submit failed {err}");
            return Err(err);
        }
        let mut late = false;
        let start = Instant::now();
        let next = loop {
            let a = control(&self.worker);
            let raw = resources.all_counters();
            let b = control(&self.worker);
            if let Some(next) = plan.confirm(a, raw[counter], b) {
                if raw == expected && resources.all_counters() == raw {
                    break next;
                }
            }
            if !late && start.elapsed() >= WAIT {
                late = true;
                let _ = writeln!(
                    std::io::stderr().lock(),
                    "PDMA {role:?} command {target} awaiting worker and receipt. Keeping mappings. Raw {raw:?} control {b:x?}"
                );
            }
            if late {
                std::thread::sleep(Duration::from_millis(100));
            } else {
                std::hint::spin_loop();
            }
        };
        let waited = credits.wait(port, dev, target);
        let drained = credits.settle(port, dev);
        if port.state.current_value != target
            || resources.all_counters() != expected
            || !stable(next.control(), control(&self.worker))
        {
            return Err("PDMA Q0 terminal changed after CG".into());
        }
        fence(Ordering::SeqCst);
        self.worker.last = next.control();
        self.stream = next;
        *totals = expected;
        retain.0 = None;
        waited?;
        drained?;
        if late {
            return Err("PDMA completion arrived late".into());
        }
        Ok(())
    }
}

impl Drop for Bound {
    fn drop(&mut self) {
        if self.armed && self.revoke().is_err() {
            drop(Retain(Some(self.worker.role)));
        }
    }
}

fn regions_to_transfers(
    role: Role,
    lease: &StockLease,
    regions: &[Region],
) -> Result<Vec<QueueTransfer>> {
    if !(1..=p::MAX_BATCH_COUNT).contains(&regions.len()) {
        return Err("PDMA batch size".into());
    }
    regions
        .iter()
        .map(|r| {
            let h = lease
                .host
                .base
                .checked_add(r.host.into())
                .ok_or("host offset")?;
            let d = lease
                .hbm
                .base
                .checked_add(r.device.into())
                .ok_or("device offset")?;
            if !lease.host.contains(h, r.bytes) || !lease.hbm.contains(d, r.bytes) {
                return Err("PDMA region outside allocation or not 128-byte aligned".into());
            }
            let (src, dst) = if role == Role::Tx { (h, d) } else { (d, h) };
            Ok(QueueTransfer::new(src, dst, r.bytes))
        })
        .collect()
}

/// Single synchronous producer. Pinned storage never escapes the session.
pub struct Queue<'a> {
    rx: Bound,
    tx: Bound,
    device: Option<Port>,
    resources: Resources,
    totals: [u32; 8],
    session: &'a mut Session,
    bytes: usize,
    initialized: bool,
}

impl Queue<'_> {
    /// Retired command, transfer, packet and credit counts, RX then TX.
    pub fn progress(&self) -> [[u32; 4]; 2] {
        [&self.rx, &self.tx].map(|worker| {
            let c = worker.stream.control();
            [
                c.queue_cmds,
                c.completed_ops,
                c.issued_chunks,
                c.credit_returns,
            ]
        })
    }

    fn staging(&mut self) -> &mut [u8] {
        let ptr = self.session.staging.info.host_address.cast::<u8>();
        // SAFETY: Device::allocate verified the pinned mapping. The owner's
        // exclusive borrow cannot outlive a submission. All calls drain first.
        unsafe { std::slice::from_raw_parts_mut(ptr, self.bytes) }
    }

    /// Upload 1..4 aligned regions. The first upload must initialize the
    /// entire HBM span, so no read can expose stale allocation contents.
    pub fn upload(&mut self, input: &[u8], regions: &[Region]) -> Result<()> {
        if input.len() != self.bytes
            || (!self.initialized
                && !matches!(regions,[Region{host:0,device:0,bytes}] if *bytes as usize == self.bytes))
        {
            return Err("PDMA Q0 requires full initial upload".into());
        }
        // If the caller catches a late completion or a failed source check,
        // no read may observe the uncertain result of this upload.
        self.initialized = false;
        self.staging().copy_from_slice(input);
        self.tx.issue(
            &mut self.session.tx,
            &self.session.dev,
            &self.resources,
            &mut self.totals,
            Batch::Host(regions),
        )?;
        if self.staging() != input {
            return Err("PDMA modified source or host guard".into());
        }
        self.initialized = true;
        Ok(())
    }

    /// Download 1..4 aligned regions, seeding all bytes from the caller's
    /// output so guards outside the requested ranges remain observable.
    pub fn download(&mut self, output: &mut [u8], regions: &[Region]) -> Result<()> {
        if !self.initialized || output.len() != self.bytes {
            return Err("PDMA Q0 output or initialization".into());
        }
        self.staging().copy_from_slice(output);
        self.rx.issue(
            &mut self.session.rx,
            &self.session.dev,
            &self.resources,
            &mut self.totals,
            Batch::Host(regions),
        )?;
        output.copy_from_slice(self.staging());
        Ok(())
    }

    /// Synchronous GPQ2 HBM copy or byte fill. Pinned addresses can only
    /// refer to this session's fully initialized allocation.
    pub fn device(&mut self, op: device::Operation, regions: &[device::Region]) -> Result<()> {
        if !self.initialized {
            return Err("GPQ2 requires full initial upload".into());
        }
        let local = self
            .device
            .as_mut()
            .ok_or("device operations require GPQ2 RX")?;
        self.initialized = false;
        self.rx.issue(
            local,
            &self.session.dev,
            &self.resources,
            &mut self.totals,
            Batch::Device(op, regions),
        )?;
        self.initialized = true;
        Ok(())
    }

    fn close(&mut self) -> Result<()> {
        self.rx.revoke()?;
        self.tx.revoke()?;
        let rx = verify_watchdog(
            &self.session.dev,
            &self.session.rx,
            Role::Rx,
            self.totals[0],
        );
        let tx = verify_watchdog(
            &self.session.dev,
            &self.session.tx,
            Role::Tx,
            self.totals[4],
        );
        let device = if let Some(port) = self.device.as_ref() {
            verify_watchdog(&self.session.dev, port, Role::Rx, self.totals[1])
        } else {
            Ok(())
        };
        if self.resources.all_counters() != self.totals {
            return Err("Q0 receipt drift".into());
        }
        let api = &self.session.dev.api;
        for (i, second) in [(0, false), (4, true)] {
            self.resources.clear_changed(
                api,
                second,
                [self.totals[i], self.totals[i + 1], 0, 0],
            )?;
        }
        if self.resources.all_counters() != [0; 8] {
            return Err("Q0 receipt cleanup".into());
        }
        Device::combine(Device::combine(rx, tx), device)
    }
}

/// Open the pinned scheduler and both GPQ1 images. The command budget is
/// per direction. The first upload counts against it. Never expose a raw
/// stream, receipt or privileged register to the supplied operation.
pub fn with_queue<T>(
    bytes: u32,
    budget: u32,
    operation: impl FnOnce(&mut Queue<'_>) -> Result<T>,
) -> Result<T> {
    with_profile(bytes, budget, false, operation)
}

/// Open GPQ2 RX with GPQ1 TX and the pinned compute scheduler. Each of
/// upload, download, and the combined device copy/fill stream has its own
/// command budget. The owner permits only a single operation in flight.
pub fn with_device_queue<T>(
    bytes: u32,
    budget: u32,
    operation: impl FnOnce(&mut Queue<'_>) -> Result<T>,
) -> Result<T> {
    with_profile(bytes, budget, true, operation)
}

fn with_profile<T>(
    bytes: u32,
    budget: u32,
    local: bool,
    operation: impl FnOnce(&mut Queue<'_>) -> Result<T>,
) -> Result<T> {
    if bytes == 0
        || !bytes.is_multiple_of(PAGE)
        || u64::from(bytes) > super::super::STAGING
        || !(1..=p::SOB_VAL_MAX).contains(&budget)
    {
        return Err("PDMA Q0 allocation or budget".into());
    }
    let workers = if local {
        Workers::DeviceQueue
    } else {
        Workers::StockQueue
    };
    let mut session = Session::acquire_sized(Images::Pdma(workers), bytes.into(), PAGE.into())?;
    let result = (|| {
        images(local)?;
        if session.staging.info.host_address.is_null()
            || session.staging.bytes < u64::from(bytes)
            || session.hbm.bytes() != u64::from(bytes)
        {
            return Err("invalid PDMA Q0 allocation".into());
        }
        let resources = Resources::discover(&session.dev)?;
        let device = if local {
            Some(device_port(&mut session)?)
        } else {
            None
        };
        let rx = Bound::bind(
            &session,
            Role::Rx,
            bytes,
            budget,
            &resources,
            device.as_ref(),
        )?;
        let tx = Bound::bind(&session, Role::Tx, bytes, budget, &resources, None)?;
        let mut queue = Queue {
            rx,
            tx,
            device,
            resources,
            totals: [0; 8],
            session: &mut session,
            bytes: bytes as usize,
            initialized: false,
        };
        let result = operation(&mut queue);
        Device::combine(result, queue.close())
    })();
    session.dev.finish(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn binding(role: Role) -> CompletionGroupInfoV3 {
        let tx = role == Role::Tx;
        CompletionGroupInfoV3 {
            index_in_scheduler: if tx { 6 } else { 3 },
            force_order: 1,
            force_order_inc_value: 1,
            sm: 3,
            sm_base_addr: 0x1000_007f_fc70_0000,
            sos_base: if tx { 6144 } else { 6168 },
            sos_num: 4,
            tdr_enabled: 1,
            ..CompletionGroupInfoV3::default()
        }
    }

    #[test]
    fn device_binding_excludes_foreign_groups_and_both_receipts() {
        let host = grant(
            Role::Rx,
            binding(Role::Rx),
            p::HOST_VA_BASE,
            p::HBM_USER_BASE,
            8192,
            7,
        )
        .unwrap();
        let state = CompletionGroupInfoV3 {
            index_in_scheduler: 12,
            sos_base: 6196,
            ..binding(Role::Rx)
        };
        let grant = device_grant(host, state).unwrap();
        assert_eq!(grant.download(), host);
        assert_eq!(
            &grant.words(1).unwrap()[23..28],
            &[3 * 8192 + 6196, 4, 0, 0, 7]
        );
        assert_eq!(
            grant.device_completion(1, 6).unwrap().receipt_sob,
            2 * 8192 + 513
        );
        assert!(grant.device_completion(1, 7).is_err());
        for i in 0..12 {
            let mut bad = state;
            match i {
                0 => bad.index_in_scheduler = 3,
                1 => bad.sm = 2,
                2 => bad.sm_base_addr += 4,
                3 => bad.sos_base = 6168,
                4 => bad.sos_num = 8,
                5 => bad.current_value = 1,
                6 => bad.tdr_enabled = 0,
                7 => bad.force_order = 0,
                8 => bad.force_order_inc_value = 2,
                9 => bad.is_direct_mode = 1,
                10 => bad.num_slave_schedulers = 1,
                _ => bad.tdr_value = 1,
            }
            assert!(device_grant(host, bad).is_err());
        }
        for id in [
            grant.sob_first - 3,
            grant.sob_first + 3,
            grant.receipt_first - 3,
            grant.receipt_first + 1,
            p::SOB_MAX - 3,
            u32::MAX,
        ] {
            assert!(
                p::DeviceLease {
                    device_first: id,
                    ..grant
                }
                .validate(1)
                .is_err()
            );
        }
        for route in grant.validate(1).unwrap() {
            let mut wd = [0; p::CG_COUNT as usize];
            route
                .check_reservations(Role::Rx, 1, &[1100, 1200], &wd)
                .unwrap();
            for id in [
                route.sob_first + 3,
                route.receipt_first,
                route.receipt_first + 1,
            ] {
                wd[3] = id;
                assert!(
                    route
                        .check_reservations(Role::Rx, 1, &[1100, 1200], &wd)
                        .is_err()
                );
                wd[3] = 0;
                assert!(
                    route
                        .check_reservations(Role::Rx, 1, &[id - 1, 1200], &wd)
                        .is_err()
                );
            }
        }
        assert_eq!(
            &p::DeviceLease::revoke(2).unwrap()[..3],
            &[p::DEVICE_LEASE_MAGIC, 2, 0]
        );
        assert!(p::DeviceLease::revoke(0).is_err());
    }

    #[test]
    fn idle_requires_both_counters_on_the_original_binding() {
        for role in [Role::Rx, Role::Tx] {
            for n in [0, 1, 37, 108] {
                let state = CompletionGroupInfoV3 {
                    current_value: u64::from(n),
                    tdr_value: u64::from(n),
                    ..binding(role)
                };
                assert!(idle_watchdog(&state, &state, n));
                assert!(!idle_watchdog(&state, &state, n + 1));
                for i in 0..7 {
                    let mut bad = state;
                    match i {
                        0 => bad.current_value += 1,
                        1 => bad.tdr_value += 1,
                        2 => bad.tdr_value = bad.tdr_value.wrapping_sub(1),
                        3 => bad.tdr_enabled = 0,
                        4 => bad.tdr_sos ^= 1,
                        5 => bad.long_so_index ^= 1,
                        _ => bad.sos_base ^= 4,
                    }
                    assert!(!idle_watchdog(&state, &bad, n));
                }
            }
        }
    }

    #[test]
    fn bindings_require_exact_pools_and_quiescence() {
        for role in [Role::Tx, Role::Rx] {
            let state = binding(role);
            let bind = |s| grant(role, s, p::HOST_VA_BASE, p::HBM_USER_BASE, 4096, 7);
            let lease = bind(state).unwrap();
            assert_eq!(lease.sob_first, 3 * 8192 + state.sos_base);
            assert_eq!(lease.receipt_first, 2 * 8192 + 512 + slot(role) as u32);
            assert_eq!(lease.commands, 7);
            assert_eq!(lease.words(role, 1).unwrap()[20..23], [0, 0, 7]);
            assert_eq!(StockLease::revoke(role, 2).unwrap()[3..], [0; 29]);
            assert!(StockLease::revoke(role, 0).is_err());
            for i in 0..11 {
                let mut bad = state;
                match i {
                    0 => bad.index_in_scheduler ^= 1,
                    1 => bad.sm ^= 1,
                    2 => bad.sm_base_addr ^= 4,
                    3 => bad.sos_base ^= 4,
                    4 => bad.sos_num = 5,
                    5 => bad.current_value = 1,
                    6 => bad.tdr_enabled = 0,
                    7 => bad.force_order = 0,
                    8 => bad.force_order_inc_value = 2,
                    9 => bad.is_direct_mode = 1,
                    _ => bad.num_slave_schedulers = 1,
                }
                assert!(bind(bad).is_err(), "unexpected binding {i}");
            }
            let h = p::HOST_VA_BASE;
            let d = p::HBM_USER_BASE;
            for (a, b, n) in [
                (h, d, 0),
                (h, d, 32768),
                (h, d + 4, 1),
                (h, p::HBM_USER_END - 128, 1),
                (p::HOST_MSIX_HOLE_BASE - 128, d, 1),
                (u64::MAX - 127, d, 1),
                (d, h, 1),
            ] {
                assert!(grant(role, state, a, b, 4096, n).is_err());
            }
        }
    }

    #[test]
    fn region_conversion_enforces_both_offsets_and_all_trailing_bytes() {
        for role in [Role::Tx, Role::Rx] {
            let h = p::HOST_VA_BASE + 0xffff_f000;
            let d = p::HBM_USER_BASE + 0xffff_f000;
            let lease = grant(role, binding(role), h, d, 8192, 1).unwrap();
            let call = |regions: &[Region]| regions_to_transfers(role, &lease, regions);
            let r = Region {
                host: 8064,
                device: 4096,
                bytes: 128,
            };
            let x = call(&[r]).unwrap()[0];
            assert_eq!(x.transfer_size, 128);
            let (a, b) = (h + 8064, d + 4096);
            assert_eq!(
                (x.src(), x.dst()),
                if role == Role::Tx { (a, b) } else { (b, a) }
            );
            assert!(call(&[]).is_err());
            assert!(call(&[r; 5]).is_err());
            for bad in [
                Region { host: 3, ..r },
                Region { device: 16, ..r },
                Region { bytes: 0, ..r },
                Region { bytes: 64, ..r },
                Region { bytes: 256, ..r },
                Region { device: 8192, ..r },
                Region {
                    host: u32::MAX - 127,
                    ..r
                },
            ] {
                assert!(call(&[r, bad]).is_err());
            }
        }
    }
}
