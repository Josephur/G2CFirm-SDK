// SPDX-License-Identifier: MIT OR Apache-2.0
//! Explicitly leased qualification of the PCIe transfer workers. Never
//! submit a stock scheduler stream to the experimental queue format.
pub mod capture;
mod carry;
mod receipt;
pub(super) use receipt::check_receipt_images;
pub use receipt::{fp32_add_trial, preflight_fp32_add};
pub mod queue;
mod repeat;
use super::{
    Device, Images, Result, check_images, check_libraries, control::RoleMapping,
    validate_environment,
};
use crate::pdma::{OVERRIDE_BOTH_JSON, OVERRIDE_RX_JSON, OVERRIDE_TX_JSON};
pub use carry::carry_sweep;
use g2cf_proto::{
    pdma::{self as p, Ctrl, Role},
    topology::ArcCore,
};
pub use repeat::repeat_sweep;

pub(super) const RX: super::ImagePin = (
    "eng_g2cf_pdma_rx.bin",
    &["79f42fc4d95b1d230125e741509e5d403d0cb5595e4e5fb1f4059ec8e08def64"],
);
pub(super) const TX: super::ImagePin = (
    "eng_g2cf_pdma_tx.bin",
    &["bf5cf1efafa065be1bdafa95faa97817f7f50b699f537d263f2977835c5b86a5"],
);

/// One image at a time for boot diagnosis, both images for a round trip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Workers {
    Rx,
    Tx,
    Pair,
    /// Pinned GPQ1 pair behind the original compute scheduler.
    StockQueue,
    /// Opt-in GPQ2 RX with separate D2H and device streams, GPQ1 TX.
    DeviceQueue,
}

impl Workers {
    pub(super) fn check(self) -> Result<()> {
        match self {
            Self::Rx => check_images(OVERRIDE_RX_JSON.as_bytes(), &[RX]),
            Self::Tx => check_images(OVERRIDE_TX_JSON.as_bytes(), &[TX]),
            Self::Pair => check_images(OVERRIDE_BOTH_JSON.as_bytes(), &[RX, TX]),
            Self::StockQueue => queue::images(false),
            Self::DeviceQueue => queue::images(true),
        }
    }

    /// Validate the images, configuration and loader without opening a device.
    pub fn preflight(self) -> Result<()> {
        validate_environment(Images::Pdma(self))?;
        check_libraries()?;
        Ok(())
    }

    /// Read identity and progress only. All queues must be idle at boot.
    pub fn boot(self) -> Result<()> {
        Device::scoped(Images::Pdma(self), |dev| self.verify(dev))
    }

    pub(super) fn verify(self, dev: &Device) -> Result<()> {
        if self != Self::Tx {
            Worker::discover_profile(dev, Role::Rx, self)?;
        }
        if self != Self::Rx {
            Worker::discover_profile(dev, Role::Tx, self)?;
        }
        Ok(())
    }
}

struct Worker {
    map: RoleMapping,
    role: Role,
    last: Ctrl,
}

fn stable(c: Ctrl, d: Ctrl) -> bool {
    Ctrl {
        heartbeat: d.heartbeat,
        ..c
    } == d
}

impl Worker {
    fn discover(dev: &Device, role: Role) -> Result<Self> {
        Self::discover_profile(dev, role, Workers::Pair)
    }

    fn discover_profile(dev: &Device, role: Role, profile: Workers) -> Result<Self> {
        Self::discover_checked(dev, role, |c| match (profile, role) {
            (Workers::DeviceQueue, Role::Rx) => c.is_ready_for_device(),
            (Workers::StockQueue | Workers::DeviceQueue, _) => c.is_ready_for_stock(role),
            _ => c.is_ready_for(role),
        })
    }

    fn discover_checked(
        dev: &Device,
        role: Role,
        ready: impl FnOnce(Ctrl) -> bool,
    ) -> Result<Self> {
        let core = ArcCore::new(role.arc_id()).map_err(|_| "invalid PDMA core")?;
        let cluster = if role == Role::Rx {
            c"pdma_rx"
        } else {
            c"pdma_tx"
        };
        let status = super::topology::engine(dev, cluster, core)?;
        if status.kind != role.eng_type() {
            return Err(format!("wrong PDMA type {status:?}").into());
        }
        let map = RoleMapping::open(dev, core)?;
        let start = Instant::now();
        let mut c = Ctrl::from_words(map.read(p::CTRL_OFFSET));
        while c.magic != p::MAGIC && c.fault == 0 && start.elapsed() < WAIT {
            c = Ctrl::from_words(map.read(p::CTRL_OFFSET));
        }
        let mut d = Ctrl::from_words(map.read(p::CTRL_OFFSET));
        while d.heartbeat == c.heartbeat && d.fault == 0 && start.elapsed() < WAIT {
            d = Ctrl::from_words(map.read(p::CTRL_OFFSET));
        }
        if !ready(c)
            || !stable(c, d)
            || c.heartbeat == d.heartbeat
            || c.seq
                | c.ack
                | c.mode
                | c.ring_addr
                | c.ring_bytes
                | c.default_chunk
                | c.issued_chunks
                | c.completed_ops
                | c.queue_cmds
                | c.credit_returns
                | c.last_sob
                | c.last_bytes
                | c.last_source
                != 0
        {
            return Err(format!("unverified PDMA boot {c:x?} {d:x?}").into());
        }
        println!(
            "PDMA {role:?} ARC {} caps={:#x} queues={} idle",
            c.arc, c.caps, c.queue_count
        );
        Ok(Self { map, role, last: d })
    }
}

use super::{
    Allocation, Session,
    sync::{self, Resources},
};
use crate::pdma::{ControlPublication, Retirement, RingBuilder, RingFlight};
use p::{Desc, Direction, Ring};
use std::{
    io::Write,
    sync::atomic::{Ordering, fence},
    time::{Duration, Instant},
};

const WAIT: Duration = Duration::from_secs(3);
const PAGE: u32 = 4096;
// Exclusive last word. ROT owns 0..2 and network eDMA may own 2..5.
// The seven other words must remain exactly as the caller proved.
const SLOT: usize = 7;
const RECEIPT: u32 = 2 * 8192 + sync::SOB + SLOT as u32;
const SEQ: u32 = p::CTRL_OFFSET + core::mem::offset_of!(Ctrl, seq) as u32;
const MODE: u32 = p::CTRL_OFFSET + core::mem::offset_of!(Ctrl, mode) as u32;

// The entire mapping is retained, including the DCCM control mapping,
// on any DMA for which retirement cannot be proved. A timeout is only a
// diagnostic. A torn terminal snapshot must not prematurely unpin a page.
struct Pending<'a> {
    map: &'a RoleMapping,
    sync: &'a Resources,
    expected: [u32; 8],
    flight: RingFlight,
    done: bool,
}

// Worker::submit_checked issues ungated single-pass jobs with one receipt
// per descriptor and a zero initial value. Repeated or gated submissions
// use repeat::flight, which also verifies the physically retired prefix.
fn retired(status: &Retirement, seen: [u32; 8], expected: [u32; 8]) -> bool {
    match status {
        Retirement::RetiredClean { completed_ops, .. } => {
            *completed_ops != 0 && *completed_ops == expected[SLOT] && seen == expected
        }
        Retirement::RefusedNoInflight { .. } => seen == prior(expected),
        _ => false,
    }
}

fn prior(mut expected: [u32; 8]) -> [u32; 8] {
    expected[SLOT] = 0;
    expected
}

// Check all eight words from between the same two generation snapshots.
// A reduction has two independent terminal conditions and starts with
// every SOB at zero. No other job may borrow its clear slot.
fn settlement(
    flight: &RingFlight,
    a: &Ctrl,
    counters: [u32; 8],
    b: &Ctrl,
    expected: [u32; 8],
) -> Option<Retirement> {
    if flight.clear_sob().is_some() {
        return receipt::settlement(flight, a, counters, b, expected);
    }
    let r = flight.confirm_receipt(a, RECEIPT, counters[SLOT], b)?;
    retired(&r.status, counters, expected).then_some(r.status)
}

impl Pending<'_> {
    fn finish(&mut self) -> Result<Ctrl> {
        let start = Instant::now();
        let mut late = false;
        loop {
            let a = Ctrl::from_words(self.map.read(p::CTRL_OFFSET));
            // Bracket the physical receipt with the same acknowledged
            // generation. A DCCM ACK alone cannot release a DMA buffer.
            let counters = self.sync.all_counters();
            let b = Ctrl::from_words(self.map.read(p::CTRL_OFFSET));
            if let Some(status) = settlement(&self.flight, &a, counters, &b, self.expected) {
                self.done = true;
                fence(Ordering::SeqCst);
                if late || matches!(status, Retirement::RefusedNoInflight { .. }) {
                    return Err(format!("PDMA submission did not complete cleanly {b:x?}").into());
                }
                return Ok(b);
            }
            if start.elapsed() >= WAIT {
                if !late {
                    let status = self.flight.confirm(&a, &b);
                    let _ = writeln!(
                        std::io::stderr(),
                        "PDMA retirement unproven. Keeping all buffers mapped. {status:x?} SM2 {counters:?} {b:x?}"
                    );
                    late = true;
                }
                std::thread::sleep(Duration::from_millis(2));
            } else {
                std::hint::spin_loop();
            }
        }
    }
}
impl Drop for Pending<'_> {
    fn drop(&mut self) {
        if !self.done {
            let _ = self.finish();
        }
    }
}

/// A command page and disjoint data ranges, all from a single live owner.
struct Storage {
    page: Allocation,
    bounce: Allocation,
    hbm: u64,
    bytes: u32,
    sync: Resources,
}
impl Storage {
    fn new(dev: &mut Device, hbm: u64, bytes: u32) -> Result<Self> {
        if bytes == 0 || !bytes.is_multiple_of(PAGE) {
            return Err("PDMA allocation size".into());
        }
        let page = dev.allocate(c"host_shared", PAGE.into(), PAGE.into())?;
        let bounce = dev.allocate(c"host_shared", bytes.into(), PAGE.into())?;
        let sync = Resources::discover(dev)?;
        let a = page.info.device_address;
        let b = bounce.info.device_address;
        let (_, pool) = dev.pool_info(c"host_shared")?;
        let offset = a
            .checked_sub(pool.device_base_address)
            .ok_or("command below host pool")?;
        let lo = p::sob_id_to_lbw_lo(RECEIPT).ok_or("bad receipt")?;
        // Device::allocate has already checked the full host ranges
        // and their mapping offsets. Check the caller's device subrange
        // separately, including both pools reserved for ARC images/data.
        let memory = crate::arena::Arena::hbm(hbm, u64::from(bytes))?.backing();
        for name in [c"hbm_binary", c"hbm_shared"] {
            let (_, meta) = dev.pool_info(name)?;
            if memory.overlaps(
                crate::arena::Arena::hbm(meta.device_base_address, meta.total_size)?.backing(),
            ) {
                return Err("PDMA data intersects an image or shared pool".into());
            }
        }
        if !p::host_span_valid(a, PAGE)
            || !p::host_span_valid(b, bytes)
            || !p::hbm_span_valid(hbm, bytes)
            || (a < b + u64::from(bytes) && b < a + u64::from(PAGE))
            || page.info.core_address >> 28 != 9
            || pool.core_base_address.checked_add(u32::try_from(offset)?)
                != Some(page.info.core_address)
            || !p::ring_core_addr_valid(page.info.core_address)
            || page.info.host_address.is_null()
            || bounce.info.host_address.is_null()
            || (page.info.host_address as usize)
                .checked_add(PAGE as usize)
                .is_none()
            || (bounce.info.host_address as usize)
                .checked_add(bytes as usize)
                .is_none()
            || !page.info.host_address.cast::<u32>().is_aligned()
            || !bounce.info.host_address.cast::<u32>().is_aligned()
            || sync.pool.sob_address(SLOT as u32)?
                != (u64::from(p::G2_LBW_HI32) << 32) | u64::from(lo)
            || sync.all_counters() != [0; 8]
        {
            return Err(format!(
                "PDMA allocations or receipt outside owner. Command {a:x}/{:x} host {b:x} HBM {:x}",
                page.info.core_address, hbm
            )
            .into());
        }
        Ok(Self {
            page,
            bounce,
            hbm,
            bytes,
            sync,
        })
    }

    fn put_host(&self, data: &[u8]) -> Result<()> {
        if data.len() != self.bytes as usize {
            return Err("incorrect PDMA input length".into());
        }
        // SAFETY: exclusively owned, disjoint and quiescent pinned pages.
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                self.bounce.info.host_address.cast(),
                data.len(),
            )
        }
        Ok(())
    }
    fn verify_host(&self, expected: &[u8]) -> Result<()> {
        if expected.len() != self.bytes as usize {
            return Err("incorrect PDMA output length".into());
        }
        let ptr = self.bounce.info.host_address.cast::<u32>();
        for (i, v) in expected.chunks_exact(4).enumerate() {
            // SAFETY: aligned WB mapping is exclusively host-owned after drain.
            let actual = unsafe { ptr.add(i).read_volatile() };
            if actual.to_le_bytes() != v {
                return Err(format!(
                    "PDMA mismatch at byte {} got {actual:08x} expected {v:02x?}",
                    i * 4
                )
                .into());
            }
        }
        Ok(())
    }
    fn command(&self, ring: &Ring, stage: bool) -> Result<()> {
        command_page(&self.page, ring, stage)
    }
}

fn command_page(slot: &Allocation, ring: &Ring, stage: bool) -> Result<()> {
    if slot.bytes != u64::from(PAGE) {
        return Err("PDMA command page length".into());
    }
    let mut page = [0u32; PAGE as usize / 4];
    page[..p::RING_WORDS].copy_from_slice(&ring.to_words());
    let ptr = slot.info.host_address.cast::<u32>();
    if stage {
        for (i, &v) in page.iter().enumerate() {
            // SAFETY: aligned DCCM source page is host-owned until publication.
            unsafe { ptr.add(i).write_volatile(v) }
        }
        fence(Ordering::SeqCst);
    }
    for (i, &v) in page.iter().enumerate() {
        // SAFETY: read only before publication or after proven retirement.
        if unsafe { ptr.add(i).read_volatile() } != v {
            return Err("PDMA command page mutated".into());
        }
    }
    Ok(())
}

fn build(
    role: Role,
    seq: u32,
    host: u64,
    hbm: u64,
    bytes: u32,
    chunk: u32,
    jobs: &[Desc],
) -> Result<Ring> {
    let mut builder = RingBuilder::new(role, seq)
        .hbm_window(hbm, bytes, 128)
        .host_window(host, bytes, 128)
        .chunk_bytes(chunk);
    for &job in jobs {
        if job.sob != RECEIPT || job.delta != 1 || job.context_id() != 0 {
            return Err("PDMA requires one receipt and a zero context per descriptor".into());
        }
        builder = builder.push(job).map_err(|e| format!("PDMA push {e:?}"))?;
    }
    builder
        .build()
        .map_err(|e| format!("PDMA preflight {e:?}").into())
}

impl Worker {
    fn submit(&mut self, dev: &Device, s: &Storage, chunk: u32, jobs: &[Desc]) -> Result<()> {
        self.submit_checked(dev, s, chunk, jobs, [0; 8])
    }

    fn submit_checked(
        &mut self,
        dev: &Device,
        s: &Storage,
        chunk: u32,
        jobs: &[Desc],
        idle: [u32; 8],
    ) -> Result<()> {
        let before = self.quiescent(s, idle)?;
        let seq = before
            .ack
            .checked_add(1)
            .ok_or("PDMA generation exhausted")?;
        let ring = build(
            self.role,
            seq,
            s.bounce.info.device_address,
            s.hbm,
            s.bytes,
            chunk,
            jobs,
        )?;
        let addr = s.page.info.core_address;
        let cmd = ControlPublication::ring_submit(seq, addr, before.default_chunk)
            .map_err(|e| format!("PDMA publication {e:?}"))?;
        let flight = RingFlight::from_publication(self.role, &before, &ring, cmd)
            .map_err(|e| format!("PDMA retirement budget {e:?}"))?;
        self.publish(dev, s, &ring, cmd, flight, idle)
    }

    fn quiescent(&self, s: &Storage, idle: [u32; 8]) -> Result<Ctrl> {
        let before = Ctrl::from_words(self.map.read(p::CTRL_OFFSET));
        if !stable(before, self.last) || s.sync.all_counters() != idle || idle[SLOT] != 0 {
            return Err("unexpected PDMA activity before launch".into());
        }
        Ok(before)
    }

    fn publish(
        &mut self,
        dev: &Device,
        s: &Storage,
        ring: &Ring,
        cmd: ControlPublication,
        flight: RingFlight,
        idle: [u32; 8],
    ) -> Result<()> {
        let mut counters = idle;
        let clear = match flight.clear_sob() {
            Some(receipt::CLEAR_SOB) if idle == [0; 8] && ring.count == 1 => {
                counters[receipt::CLEAR_SLOT] = 1;
                1
            }
            Some(_) => return Err("unexpected PDMA clear receipt".into()),
            None => 0,
        };
        counters[SLOT] = ring.count;
        s.command(ring, true)?;
        let mode = [cmd.mode, cmd.ring_addr, cmd.ring_bytes, cmd.default_chunk];
        self.map.write(MODE, &mode);
        let mut expected = self.last;
        expected.mode = cmd.mode;
        expected.ring_addr = cmd.ring_addr;
        expected.ring_bytes = cmd.ring_bytes;
        expected.default_chunk = cmd.default_chunk;
        if !stable(expected, Ctrl::from_words(self.map.read(p::CTRL_OFFSET)))
            || s.sync.all_counters() != idle
        {
            return Err("PDMA control staging changed".into());
        }
        let mut pending = Pending {
            map: &self.map,
            sync: &s.sync,
            expected: counters,
            flight,
            done: false,
        };
        self.map.publish(SEQ, ring.seq);
        let settled = pending.finish()?;
        s.command(ring, false)?;
        if s.sync.all_counters() != counters {
            return Err("PDMA private counters changed after retirement".into());
        }
        s.sync
            .clear_changed(&dev.api, true, [0, 0, clear, ring.count])?;
        if s.sync.all_counters() != idle {
            return Err("PDMA receipt did not clear or unrelated counter changed".into());
        }
        self.last = settled;
        Ok(())
    }
}

fn job(direction: Direction, src: u64, dst: u64, bytes: u32, fill: bool) -> Desc {
    Desc {
        src,
        dst,
        bytes,
        flags: Desc::make_flags(direction, fill, false, 0),
        sob: RECEIPT,
        delta: 1,
    }
}

/// Session-local transfer port. Replacement PDMA workers are reached only
/// by a validated ring. Never send the vendor scheduler's private queue
/// encoding to them. The stock arm is for the isolated group and ROT tests.
pub(super) enum Transfers {
    Stock,
    Direct(Box<Port>),
}

pub(super) struct Port {
    rx: Worker,
    tx: Worker,
    mem: Storage,
}

// Session::upload and download issue one force-ordered CG target for each
// staging-sized chunk. Check the full request before arming the guard.
fn stock_target(
    current: u64,
    span_bytes: u64,
    requested: u64,
    staging: u64,
    capacity: u64,
) -> Result<u64> {
    let chunk = span_bytes.min(super::STAGING);
    if requested != span_bytes
        || chunk == 0
        || chunk > capacity
        || !p::host_span_valid(staging, u32::try_from(chunk)?)
    {
        return Err("invalid stock PDMA span or staging buffer".into());
    }
    current
        .checked_add(span_bytes.div_ceil(super::STAGING))
        .ok_or_else(|| "stock PDMA CG wrap".into())
}

fn stock_port(session: &Session, role: Role) -> &super::Port {
    match role {
        Role::Rx => &session.rx,
        Role::Tx => &session.tx,
    }
}

// Neither a failed stream_submit nor an unwind proves that no doorbell
// was posted. The synchronous helper updates port.state only after a wait
// on its original binding. An exact late completion is safe to release but
// the original error must still propagate to the caller.
fn guarded_stock<T>(
    session: &mut Session,
    role: Role,
    bytes: u64,
    copy: impl FnOnce(&mut Session) -> Result<T>,
) -> Result<T> {
    let port = stock_port(session, role);
    let staging = &session.staging;
    let target = stock_target(
        port.state.current_value,
        session.hbm.bytes(),
        bytes,
        staging.info.device_address,
        staging.bytes,
    )?;
    let index = if role == Role::Rx { 3 } else { 6 };
    if staging.info.host_address.is_null()
        || port.ring.info.host_address.is_null()
        || port.ring.bytes != super::CCB
        || port.info.control_core_buffer != port.ring.handle
        || port.info.index != index
        || port.state.index_in_scheduler != index
        || port.info.scheduler_handle != port.state.scheduler_handle
    {
        return Err("stock PDMA stream or mapping changed".into());
    }
    port.builder()?;
    super::submit::Credits::new(port.state)?;
    let mut retain = queue::Retain(Some(role));
    let result = copy(session);
    if stock_port(session, role).state.current_value == target {
        retain.0 = None;
    }
    result
}

fn stock_upload(session: &mut Session, src: &[u8]) -> Result<()> {
    guarded_stock(session, Role::Tx, src.len() as u64, |s| {
        s.upload(s.hbm, src)
    })
}

fn stock_download(session: &mut Session) -> Result<Vec<u8>> {
    guarded_stock(session, Role::Rx, session.hbm.bytes(), |s| {
        s.download(s.hbm)
    })
}

impl Transfers {
    pub(super) fn direct(session: &mut Session) -> Result<Self> {
        let dev = &mut session.dev;
        let rx = Worker::discover(dev, Role::Rx)?;
        let tx = Worker::discover(dev, Role::Tx)?;
        let mem = Storage::new(dev, session.hbm.address(), session.hbm.bytes().try_into()?)?;
        Ok(Self::Direct(Box::new(Port { rx, tx, mem })))
    }

    pub(super) fn upload(
        &mut self,
        session: &mut Session,
        idle: [u32; 8],
        src: &[u8],
    ) -> Result<()> {
        let Self::Direct(port) = self else {
            return stock_upload(session, src);
        };
        let port = &mut **port;
        let m = &port.mem;
        m.put_host(src)?;
        let desc = job(
            Direction::Host2Dev,
            m.bounce.info.device_address,
            m.hbm,
            m.bytes,
            false,
        );
        port.tx.submit_checked(&session.dev, m, 0, &[desc], idle)?;
        m.verify_host(src)
    }

    // An exchange accepts arbitrary bytes, including the staging poison.
    // The direct path already performs a second independently poisoned DMA.
    pub(super) fn read_twice(&mut self, session: &mut Session, idle: [u32; 8]) -> Result<Vec<u8>> {
        let data = self.download(session, idle)?;
        if matches!(self, Self::Stock) {
            let again = guarded_stock(session, Role::Rx, session.hbm.bytes(), |s| {
                s.download_poisoned(s.hbm, !0xd3)
            })?;
            if data != again {
                return Err("stock PDMA readbacks differ".into());
            }
        }
        Ok(data)
    }

    pub(super) fn download(&mut self, session: &mut Session, idle: [u32; 8]) -> Result<Vec<u8>> {
        let Self::Direct(port) = self else {
            return stock_download(session);
        };
        let port = &mut **port;
        let m = &port.mem;
        let desc = job(
            Direction::Dev2Host,
            m.hbm,
            m.bounce.info.device_address,
            m.bytes,
            false,
        );
        let mut data = vec![0xa5; m.bytes as usize];
        m.put_host(&data)?;
        port.rx.submit_checked(&session.dev, m, 0, &[desc], idle)?;
        let ptr = m.bounce.info.host_address.cast::<u32>();
        for (i, word) in data.chunks_exact_mut(4).enumerate() {
            // SAFETY: verified mapping, aligned, fully retired and exclusively leased.
            word.copy_from_slice(&unsafe { ptr.add(i).read_volatile() }.to_le_bytes());
        }
        // A short second read cannot match the first in any untouched byte.
        m.put_host(&data.iter().map(|x| !x).collect::<Vec<_>>())?;
        port.rx.submit_checked(&session.dev, m, 0, &[desc], idle)?;
        m.verify_host(&data)?;
        Ok(data)
    }
}

/// Run a checked H2D/D2H round trip. The sweep also exercises short,
/// fragmented and multi-descriptor transfers, D2D and memset. No stock
/// scheduler stream points into this owner.
pub fn round_trip(sweep: bool) -> Result<()> {
    Device::scoped(Images::Pdma(Workers::Pair), |dev| exercise(dev, sweep))
}

fn exercise(dev: &mut Device, sweep: bool) -> Result<()> {
    use Direction::*;
    let mut tx = Worker::discover(dev, Role::Tx)?;
    let mut rx = Worker::discover(dev, Role::Rx)?;
    let size = if sweep { 132 * PAGE } else { 3 * PAGE };
    let hbm = dev.allocate(c"global_hbm", size.into(), PAGE.into())?;
    let s = Storage::new(dev, hbm.info.device_address, size)?;
    let h = s.bounce.info.device_address;
    let d = s.hbm;
    let mut expected = vec![0; size as usize];
    let mut poison = vec![0; size as usize];
    let cases: &[(u32, u32)] = if sweep {
        &[
            (128, 0),
            (PAGE - 128, PAGE),
            (PAGE, PAGE),
            (PAGE + 128, PAGE),
            (31 * PAGE + 128, 4 * PAGE),
            (64 * PAGE, PAGE),
            (64 * PAGE, 0),
        ]
    } else {
        &[(PAGE, 0)]
    };
    for (trial, &(n, chunk)) in cases.iter().enumerate() {
        let seed = 0xe49a_02d5u32 ^ trial as u32;
        for (i, word) in expected.chunks_exact_mut(4).enumerate() {
            let w = seed
                .wrapping_add((i as u32).wrapping_mul(0xb529_7a4d))
                .rotate_left(9);
            word.copy_from_slice(&w.to_le_bytes());
        }
        s.put_host(&expected)?;
        tx.submit(dev, &s, chunk, &[job(Host2Dev, h, d, size, false)])?;
        s.verify_host(&expected)?;
        let readback = |rx: &mut Worker, reference: &[u8], scratch: &mut [u8]| -> Result<()> {
            for (v, &b) in scratch.iter_mut().zip(reference) {
                *v = !b;
            }
            s.put_host(scratch)?;
            rx.submit(dev, &s, chunk, &[job(Dev2Host, d, h, size, false)])?;
            s.verify_host(reference)
        };
        readback(&mut rx, &expected, &mut poison)?;
        // Re-read just a subrange. Guard bytes differ from the source, so
        // copying as little as one byte past the request becomes observable.
        let k = PAGE as usize;
        let end = k + n as usize;
        s.put_host(&poison)?;
        rx.submit(
            dev,
            &s,
            chunk,
            &[job(Dev2Host, d + PAGE as u64, h + PAGE as u64, n, false)],
        )?;
        poison[k..end].copy_from_slice(&expected[k..end]);
        s.verify_host(&poison)?;
        if sweep {
            let target = 66 * k;
            let fill = 0xa5a5_a5a5_a5a5_a5a5;
            rx.submit(
                dev,
                &s,
                chunk,
                &[
                    job(Dev2Dev, d + k as u64, d + target as u64, n, false),
                    job(Dev2Dev, fill, d + k as u64, n, true),
                ],
            )?;
            expected.copy_within(k..end, target);
            expected[k..end].fill(0xa5);
            readback(&mut rx, &expected, &mut poison)?;
        }
        println!(
            "PASS PDMA trial {trial} bytes={n} chunk={chunk} TX ops={} RX ops={} TX chunks={} RX chunks={} full data and guards",
            tx.last.completed_ops,
            rx.last.completed_ops,
            tx.last.issued_chunks,
            rx.last.issued_chunks
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stock_copy_checks_size_aperture_and_all_targets_before_arming() {
        let cap = super::super::STAGING;
        let h = p::HOST_VA_BASE;
        for (bytes, count) in [(1, 1), (cap, 1), (cap + 1, 2), (3 * cap, 3)] {
            let target = stock_target(17, bytes, bytes, h, cap).unwrap();
            assert_eq!(target, 17 + count);
            assert!(stock_target(17, bytes, bytes - 1, h, cap).is_err());
            assert!(stock_target(u64::MAX - count + 1, bytes, bytes, h, cap).is_err());
        }
        assert!(stock_target(0, 0, 0, h, cap).is_err());
        assert!(stock_target(0, cap, cap, h, cap - 1).is_err());
        assert!(stock_target(0, 128, 128, p::HOST_MSIX_HOLE_BASE - 64, cap).is_err());
        assert!(stock_target(0, 128, 128, p::HOST_VA_END - 64, cap).is_err());
    }

    #[test]
    fn cannot_release_from_dccm_without_matching_physical_receipts() {
        let clean = Retirement::RetiredClean {
            completed_ops: 2,
            issued_chunks: 3,
        };
        let expected = [0, 0, 0, 0, 0, 0, 0, 2];
        let refused = Retirement::RefusedNoInflight {
            fault: 17,
            detail: 17,
            aux: 0,
        };
        assert!(retired(&clean, expected, expected));
        assert!(retired(&refused, [0; 8], expected));
        assert!(!retired(&refused, expected, expected));
        assert!(!retired(&Retirement::InProgress, expected, expected));
        let concurrent = [3, 3, 11, 11, 11, 0, 0, 2];
        assert!(retired(&clean, concurrent, concurrent));
        assert!(retired(&refused, prior(concurrent), concurrent));
        assert!(!retired(&refused, [0; 8], concurrent));
        assert!(!retired(&clean, expected, concurrent));
        for i in 0..8 {
            for bit in 0..32 {
                let mut torn = expected;
                torn[i] ^= 1 << bit;
                assert!(!retired(&clean, torn, expected));
            }
        }
    }

    #[test]
    fn real_owner_shapes_and_bounds() {
        let d = p::HBM_USER_BASE + 0x10000;
        let h = p::HOST_VA_BASE + 0x20000;
        let bytes = 132 * PAGE;
        let n = 64 * PAGE;
        for chunk in [0, PAGE, 4 * PAGE] {
            for (r, j) in [
                (Role::Tx, job(Direction::Host2Dev, h, d, bytes, false)),
                (Role::Rx, job(Direction::Dev2Host, d, h, bytes, false)),
            ] {
                let ring = build(r, 1, h, d, bytes, chunk, &[j]).unwrap();
                assert_eq!(
                    ring.chunks_per_repeat().unwrap(),
                    bytes.checked_div(chunk).unwrap_or(1)
                );
                for invalid in [
                    Desc {
                        bytes: bytes + 128,
                        ..j
                    },
                    Desc {
                        sob: RECEIPT + 1,
                        ..j
                    },
                    Desc { delta: 0, ..j },
                    Desc {
                        src: j.src + 1,
                        ..j
                    },
                    Desc {
                        flags: j.flags | (2 << p::DESC_CTX_SHIFT),
                        ..j
                    },
                ] {
                    assert!(build(r, 1, h, d, bytes, chunk, &[invalid]).is_err());
                }
            }
            let two = [
                job(Direction::Dev2Dev, d + 4096, d + 66 * 4096, n, false),
                job(Direction::Dev2Dev, u64::MAX, d + 4096, n, true),
            ];
            let ring = build(Role::Rx, 2, h, d, bytes, chunk, &two).unwrap();
            assert_eq!(Ring::from_words(&ring.to_words()), ring);
        }
    }
}
