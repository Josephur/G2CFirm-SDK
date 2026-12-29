// SPDX-License-Identifier: MIT OR Apache-2.0
//! Explicit, process-local qualification of the two Gaudi 2 ROT workers.
//! The direct and serialized stock scheduler paths have distinct pinned
//! images. Both reserve the entire data pool and verify both ranks.

mod queue;
pub use queue::{
    Queue, Rotation, axes_preflight, queue_preflight, run_queue, with_axes_queue, with_queue,
};

#[derive(Clone, Copy)]
pub(super) enum QueueProfile {
    QuarterTurns,
    Axes,
}

impl QueueProfile {
    fn caps(self) -> u32 {
        match self {
            Self::QuarterTurns => CAPS_STOCK,
            Self::Axes => CAPS_AXES,
        }
    }
}

use super::control::RoleMapping;
use super::sync::{self, Resources};
use super::{Device, Images, Result, Session, check, check_libraries, scal, validate_environment};
use crate::arena::{Arena, Span};
use crate::rot::{Boot, Counters, OrientedPlane, Path, Plan, Plane, Turn};
use g2cf_proto::rot::*;
use g2cf_proto::topology::ArcCore;
use std::io::Write;
use std::time::{Duration, Instant};

const LANE: usize = 128 << 10;
const DATA: usize = 2 * LANE;
const POLL_BUDGET: u32 = 1 << 20;
const WAIT: Duration = Duration::from_secs(2);
const SEQ: u32 = CTRL_OFFSET + core::mem::offset_of!(Ctrl, seq) as u32;

fn placement(dev: &Device) -> Result<(Span, Span)> {
    let (_, bin) = dev.pool_info(c"hbm_binary")?;
    let (_, shared) = dev.pool_info(c"hbm_shared")?;
    let binary = Arena::hbm(bin.device_base_address, bin.total_size)?.backing();
    let region = Arena::hbm(shared.device_base_address, shared.total_size)?.backing();
    if binary.overlaps(region)
        || !binary.address().is_multiple_of(1 << 28)
        || shared.core_base_address != region.address() as u32
        || shared.core_base_address >> 28 != 5
        || (region.address() + region.bytes() - 1) >> 28 != region.address() >> 28
    {
        return Err("unexpected ROT image or shared HBM allocation".into());
    }
    Ok((binary, region))
}

fn padding(base: u64, binary: Span, shared: Span) -> Result<u64> {
    // Exclude every byte in any extension carrying ARC code or control.
    // SCAL can start the global pool in the tail of the same extension.
    let end = [binary, shared]
        .into_iter()
        .map(|s| (s.address() + s.bytes()).next_multiple_of(1 << 28))
        .max()
        .ok_or("missing ROT placement")?;
    Ok(end.saturating_sub(base))
}

fn isolated(data: Span, binary: Span, shared: Span) -> bool {
    // An ARC extension covers a full 256 MiB. One writable owner table
    // also carries just one high word, even when several slots are used.
    let last = |s: Span| s.address() + s.bytes() - 1;
    (data.address() >> 32 == last(data) >> 32)
        && [binary, shared]
            .into_iter()
            .all(|s| last(data) >> 28 < s.address() >> 28 || last(s) >> 28 < data.address() >> 28)
}

pub(super) fn isolated_data(dev: &mut Device, bytes: u64) -> Result<Span> {
    let (binary, shared) = placement(dev)?;
    let (_, pool) = dev.pool_info(c"global_hbm")?;
    let pad = padding(pool.device_base_address, binary, shared)?;
    let allocation = dev.allocate(
        c"global_hbm",
        bytes.checked_add(pad).ok_or("ROT pool overflow")?,
        4096,
    )?;
    let global = Arena::hbm(allocation.info.device_address, allocation.bytes)?.backing();
    let data = global.subspan(pad, bytes)?;
    if !isolated(data, binary, shared) {
        return Err("ROT data shares an ARC extension or crosses a 4 GiB boundary".into());
    }
    Ok(data)
}

fn check_placement(dev: &Device, boots: &[Boot; 2]) -> Result<()> {
    let (binary, shared) = placement(dev)?;
    for b in boots {
        let [slot, hi, shared_slot, shared_hi, offset, config] = b.aux;
        if slot > 15
            || (u64::from(hi) << 32 | u64::from(slot) << 28) != binary.address()
            || shared_slot != 5
            || u64::from(shared_hi) != shared.address() >> 32
            || offset != 0
            || !shared.contains(
                Arena::hbm(u64::from(shared_hi) << 32 | u64::from(config), 252)?.backing(),
            )
        {
            return Err(format!("ROT boot maps outside SCAL pools {:x?}", b.aux).into());
        }
    }
    Ok(())
}

/// Each option requires the exact firmware, SCAL override and device lease.
/// Boot publishes no requests. Single runs both directions on separate ranks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trial {
    Boot,
    Single,
    Sweep,
}

/// Validate the pinned image, override and shared libraries without opening a device.
pub fn preflight() -> Result<()> {
    validate_environment(Images::Rot)?;
    check_libraries()
}

fn control(map: &RoleMapping) -> Ctrl {
    Ctrl::from_words(map.read(CTRL_OFFSET))
}

fn stable(mut a: Ctrl, b: Ctrl) -> bool {
    a.heartbeat = b.heartbeat;
    a == b
}

fn cores(dev: &Device) -> Result<[RoleMapping; 2]> {
    let cluster = dev.cluster(c"rotator", RANKS)?;
    if cluster.num_completions != RANKS {
        return Err("expected one completion per ROT engine".into());
    }
    let core = |rank: u32| -> Result<ArcCore> {
        let mut info = scal::CoreInfo::default();
        // SAFETY: cluster verified both live handles in this SCAL instance.
        check("ROT core", unsafe {
            (dev.api.scal_control_core_get_info)(cluster.engines[rank as usize], &mut info)
        })?;
        if info.scal != dev.scal || info.idx != ARC_BASE + rank {
            return Err(format!("unexpected ROT rank {rank}, core {}", info.idx).into());
        }
        ArcCore::new(info.idx).map_err(|e| format!("ROT core {e:?}").into())
    };
    let ids = [core(0)?, core(1)?];
    Ok([
        RoleMapping::open(dev, ids[0])?,
        RoleMapping::open(dev, ids[1])?,
    ])
}

fn boot_record(c: Ctrl, words: [u32; BOOT_WORDS], caps: u32) -> Result<Boot> {
    Ok(match caps {
        CAPS => Boot::decode(c, words)?,
        CAPS_STOCK => Boot::decode_stock(c, words)?,
        CAPS_AXES => Boot::decode_axes(c, words)?,
        _ => return Err("unrecognized ROT profile".into()),
    })
}

fn ready(map: &RoleMapping, rank: u32, caps: u32) -> Result<Boot> {
    let start = Instant::now();
    let mut c = control(map);
    while c.magic == 0 && c.fault == 0 && start.elapsed() < WAIT {
        std::thread::sleep(Duration::from_millis(1));
        c = control(map);
    }
    let record = map.read(BOOT_OFFSET);
    let boot = boot_record(c, record, caps).map_err(|e| {
        let cfg = BootRecord::from_words(record).config;
        format!(
            "ROT rank {rank} boot {e}, ctrl={c:#x?} cfg[0,1,8,9,17,19,20,21,23]={:x?}",
            [0, 1, 8, 9, 17, 19, 20, 21, 23].map(|i| cfg[i])
        )
    })?;
    while start.elapsed() < WAIT {
        let second = control(map);
        if !stable(c, second) {
            return Err(format!("ROT rank {rank} unstable boot {second:#x?}").into());
        }
        if second.heartbeat != c.heartbeat {
            if second.rank != rank || record != map.read::<BOOT_WORDS>(BOOT_OFFSET) {
                return Err("ROT boot record changed or came from the wrong rank".into());
            }
            return Ok(boot);
        }
        std::thread::yield_now();
    }
    Err(format!("ROT rank {rank} did not advance its heartbeat").into())
}

fn totals(n: u32) -> [u32; 8] {
    [n, n, 0, 0, 0, 0, 0, 0]
}

struct Owner {
    workers: [RoleMapping; 2],
    resources: Resources,
    plan: Plan,
    boots: [Boot; 2],
    grants: [[u32; 16]; 2],
}

impl Owner {
    fn discover(session: &Session, queue: Option<(Span, QueueProfile)>) -> Result<Self> {
        let workers = cores(&session.dev)?;
        let caps = queue.map_or(CAPS, |(_, profile)| profile.caps());
        let boots = [ready(&workers[0], 0, caps)?, ready(&workers[1], 1, caps)?];
        check_placement(&session.dev, &boots)?;
        let resources = Resources::discover(&session.dev)?;
        let counters = resources.all_counters();
        let data = session.hbm;
        let shared = session.shared_span()?;
        if data.bytes() != DATA as u64 || data.overlaps(shared) || counters != [0; 8] {
            return Err(
                format!("ROT needs disjoint allocations and idle counters {counters:?}").into(),
            );
        }
        let grant = Counters {
            sm_address: resources
                .pool
                .sob_address(0)?
                .checked_sub(4 * u64::from(sync::SOB))
                .ok_or("invalid SM2 address")?,
            first: sync::SOB,
            count: 8,
        };
        let plan = if let Some((table, profile)) = queue {
            if !shared.contains(table) {
                return Err("ROT queue table outside the shared allocation".into());
            }
            let cg = &session.compute.state;
            let base = queue::cg_base(&session.compute.info, cg, 0)?;
            let make = match profile {
                QueueProfile::QuarterTurns => Plan::stock_queue,
                QueueProfile::Axes => Plan::axes_queue,
            };
            make(data, grant, table, base, cg.sos_num, POLL_BUDGET)?
        } else {
            Plan::new(data, grant, Path::Direct, POLL_BUDGET)?
        };
        plan.check_boot(&boots, [counters[0], counters[1]])?;
        let shared_slot = (u64::from(boots[0].aux[3]) << 4) | u64::from(boots[0].aux[2]);
        if shared.address() >> 28 != shared_slot
            || (shared.address() + shared.bytes() - 1) >> 28 != shared_slot
        {
            return Err("ROT shared map disagrees with the live SCAL allocation".into());
        }
        let grants = [plan.binding(0)?.words(), plan.binding(1)?.words()];
        Ok(Self {
            workers,
            resources,
            plan,
            boots,
            grants,
        })
    }

    fn bind(&self) -> Result<()> {
        for (i, map) in self.workers.iter().enumerate() {
            map.write(BIND_OFFSET, &self.grants[i]);
        }
        for (i, map) in self.workers.iter().enumerate() {
            if map.read::<16>(BIND_OFFSET) != self.grants[i]
                || !stable(self.boots[i].ready, control(map))
            {
                return Err("ROT grant readback or boot state changed".into());
            }
        }
        if self.resources.all_counters() != [0; 8] {
            return Err("ROT counter changed before bind".into());
        }
        for map in &self.workers {
            map.publish(SEQ, 1);
        }
        // No direct request or scheduler job has been published yet.
        let start = Instant::now();
        for (i, map) in self.workers.iter().enumerate() {
            let mut c = control(map);
            while c.ack == 0 && c.fault == 0 && start.elapsed() < WAIT {
                std::thread::yield_now();
                c = control(map);
            }
            if c.ack != 1 || c.fault != 0 {
                return Err(format!("ROT rank {i} failed to bind {c:#x?}").into());
            }
        }
        self.boundary(0)
    }

    fn boundary(&self, n: u32) -> Result<()> {
        let counters = self.resources.all_counters();
        if counters != totals(n) {
            return Err(format!("ROT expected {n} on both ranks, got {counters:?}").into());
        }
        for (i, map) in self.workers.iter().enumerate() {
            let c = control(map);
            let rank = i as u32;
            if n == 0 {
                self.plan.check_bound(rank, &c, counters[i])?;
            } else {
                self.plan.check_terminal(rank, n, &c, counters[i])?;
            }
            let snapshot = boot_record(
                self.boots[i].ready,
                map.read(BOOT_OFFSET),
                self.boots[i].ready.caps,
            )?;
            if snapshot != self.boots[i]
                || map.read::<16>(BIND_OFFSET) != self.grants[i]
                || !stable(c, control(map))
            {
                return Err(format!("ROT rank {rank} changed before publication").into());
            }
        }
        if self.resources.all_counters() != counters {
            return Err("ROT counter changed at idle boundary".into());
        }
        Ok(())
    }
}

// Publication cannot be undone. Only an exact finish or a stable rejection
// before any launch can end the wait. In particular, a timeout, a changed
// owner with an active slot, a trap, or a counter without an ACK is unsafe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Retirement {
    Complete,
    Refused,
}

fn retirement(
    plan: &Plan,
    n: u32,
    first: [Ctrl; 2],
    second: [Ctrl; 2],
    raw: [u32; 8],
) -> Option<Retirement> {
    if !(1..=MAX_JOBS).contains(&n) || raw[2..] != [0; 6] {
        return None;
    }
    let mut outcome = Retirement::Complete;
    for (i, mut c) in second.into_iter().enumerate() {
        let rank = i as u32;
        if !stable(first[i], c) || c.mode != MODE_DIRECT {
            return None;
        }
        if plan.check_terminal(rank, n, &c, raw[i]).is_ok() {
            continue;
        }
        // direct() faults 6 and 7 before execute(). Queue 0 and the
        // ownership, counter and CQ prechecks may also stop this request.
        // Once issued, even if hardware retires later, a fault preserves
        // active and never fabricates an ACK or a previous completed count.
        if c.state != STATE_FAULT
            || c.seq != n + 1
            || c.ack != n
            || !matches!(
                c.fault,
                FAULT_SEQ | FAULT_REQUEST | FAULT_QUEUE | FAULT_CHANGED | FAULT_COUNTER | FAULT_CQ
            )
        {
            return None;
        }
        c.seq = c.ack;
        c.fault = 0;
        c.state = STATE_BOUND;
        if n == 1 {
            plan.check_bound(rank, &c, raw[i]).ok()?;
        } else {
            plan.check_terminal(rank, n - 1, &c, raw[i]).ok()?;
        }
        outcome = Retirement::Refused;
    }
    Some(outcome)
}

struct Job {
    planes: [OrientedPlane; 2],
    requests: [[u32; 16]; 2],
    packets: [[u32; 122]; 2],
    before: Vec<u8>,
    expected: [Vec<u8>; 2],
    pixels: u64,
}

fn write_complement(dst: &mut [u8], src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    let mut d = dst.chunks_exact_mut(8);
    let mut s = src.chunks_exact(8);
    for (xd, xs) in (&mut d).zip(&mut s) {
        let w = !u64::from_ne_bytes(std::array::from_fn(|i| xs[i]));
        xd.copy_from_slice(&w.to_ne_bytes());
    }
    for (b, &v) in d.into_remainder().iter_mut().zip(s.remainder()) {
        *b = !v;
    }
}

impl Job {
    fn new(plan: &Plan, n: u32, planes: [Plane; 2]) -> Result<Self> {
        Self::build(plan, n, planes, None)
    }

    fn build(plan: &Plan, n: u32, planes: [Plane; 2], inputs: Option<[&[u8]; 2]>) -> Result<Self> {
        Self::prepare(plan, n, planes, inputs, Vec::new())
    }

    fn prepare(
        plan: &Plan,
        n: u32,
        planes: [Plane; 2],
        inputs: Option<[&[u8]; 2]>,
        mut before: Vec<u8>,
    ) -> Result<Self> {
        Self::prepare_reusing(
            plan,
            n,
            planes,
            inputs,
            &mut before,
            &mut [Vec::new(), Vec::new()],
        )
    }

    fn prepare_reusing(
        plan: &Plan,
        n: u32,
        planes: [impl Into<OrientedPlane>; 2],
        inputs: Option<[&[u8]; 2]>,
        before: &mut Vec<u8>,
        reference: &mut [Vec<u8>; 2],
    ) -> Result<Self> {
        let planes = planes.map(Into::into);
        before.resize(DATA, 0);
        let mut requests = [[0; 16]; 2];
        let mut packets = [[0; 122]; 2];
        let mut pixels = 0;
        for (i, p) in planes.into_iter().enumerate() {
            let rank = i as u32;
            if plan.binding(rank)?.lane_bytes as usize != LANE {
                return Err("wrong ROT qualification lane size".into());
            }
            requests[i] = plan.oriented_request(rank, n, p)?.words();
            packets[i] = plan.oriented_packet(rank, n, p)?;
            let generated;
            let input = if let Some(rows) = inputs {
                rows[i]
            } else {
                let mut seed = 0x693e_c1d5 ^ (rank << 31) ^ n;
                generated = (0..p.width * p.height)
                    .map(|_| {
                        seed ^= seed << 13;
                        seed ^= seed >> 17;
                        seed ^= seed << 5;
                        seed as u8
                    })
                    .collect::<Vec<_>>();
                &generated
            };
            plan.reference_into(rank, p, input, &mut reference[i])?;
            let expected = reference[i].as_slice();
            if (inputs.is_none()
                && ((p.turn != crate::rot::Orientation::Identity && expected == input)
                    || expected.iter().eq(expected.iter().rev())))
                || plan
                    .verify_packet_model(rank, p, input, &packets[i], expected)
                    .is_err()
            {
                return Err(
                    "ROT qualification needs distinct, independently verified pixels".into(),
                );
            }
            let lane = &mut before[i * LANE..(i + 1) * LANE];
            let fill = (0x7bu8 ^ (0x55 * i as u8)).wrapping_add(n as u8);
            if p.src_stride == p.width && p.dst_stride == p.output_width() {
                let len = input.len();
                let src_start = p.src as usize;
                let src_end = src_start + len;
                let dst_start = p.dst as usize;
                let dst_end = dst_start + len;
                let (lo_start, lo_end, hi_start, hi_end) = if src_start < dst_start {
                    (src_start, src_end, dst_start, dst_end)
                } else {
                    (dst_start, dst_end, src_start, src_end)
                };
                lane[..lo_start].fill(fill);
                lane[lo_end..hi_start].fill(fill);
                lane[hi_end..].fill(fill);
                lane[src_start..src_end].copy_from_slice(input);
                write_complement(&mut lane[dst_start..dst_end], expected);
            } else {
                lane.fill(fill);
                for (y, row) in input.chunks_exact(p.width as usize).enumerate() {
                    let at = p.src as usize + y * p.src_stride as usize;
                    lane[at..at + row.len()].copy_from_slice(row);
                }
                for (y, row) in expected.chunks_exact(p.output_width() as usize).enumerate() {
                    let at = p.dst as usize + y * p.dst_stride as usize;
                    write_complement(&mut lane[at..at + row.len()], row);
                }
            }
            pixels += input.len() as u64;
        }
        // Keep both allocations with the queue if either rank fails validation.
        Ok(Self {
            planes,
            requests,
            packets,
            before: std::mem::take(before),
            expected: std::mem::take(reference),
            pixels,
        })
    }

    fn verify(&self, plan: &Plan, n: u32, after: &[u8]) -> Result<()> {
        if after.len() != DATA {
            return Err("truncated ROT download".into());
        }
        for (i, p) in self.planes.iter().copied().enumerate() {
            let span = i * LANE..(i + 1) * LANE;
            plan.check_lane(
                i as u32,
                p,
                &self.before[span.clone()],
                &after[span],
                Some(&self.expected[i]),
            )
            .map_err(|e| format!("ROT job {n} rank {i} {p:?} {e}"))?;
        }
        Ok(())
    }
}

impl Owner {
    fn publish_and_wait(&self, n: u32) -> Result<[Ctrl; 2]> {
        let start = Instant::now();
        let pending = queue::Retention::arm("direct publication", n);
        for map in &self.workers {
            map.publish(SEQ, n + 1);
        }
        let mut late = false;
        loop {
            let first = self.workers.each_ref().map(control);
            let raw = self.resources.all_counters();
            let second = self.workers.each_ref().map(control);
            if let Some(result) = retirement(&self.plan, n, first, second, raw)
                .filter(|_| raw == self.resources.all_counters())
            {
                pending.proved();
                if late || result == Retirement::Refused {
                    return Err(format!(
                        "ROT job {n} {result:?}, late={late}, SOBs={raw:?}, {second:#x?}"
                    )
                    .into());
                }
                return Ok(second);
            }
            if !late && start.elapsed() >= WAIT {
                late = true;
                // Keep the instance, data, counters and both mappings
                // alive even when a diagnostic sink has been disconnected.
                let _ = writeln!(
                    std::io::stderr().lock(),
                    "ROT job {n} unretired, retaining both mappings and HBM, SOBs={raw:?}, {second:#x?}"
                );
            }
            if late {
                std::thread::sleep(Duration::from_millis(100));
            } else {
                std::hint::spin_loop();
            }
        }
    }

    fn run_one(
        &self,
        session: &mut Session,
        io: &mut super::pdma::Transfers,
        n: u32,
        planes: [Plane; 2],
    ) -> Result<u64> {
        let job = Job::new(&self.plan, n, planes)?;
        self.boundary(n - 1)?;
        io.upload(session, totals(n - 1), &job.before)?;
        if io.download(session, totals(n - 1))? != job.before {
            return Err("ROT input, poison or guard upload mismatch".into());
        }
        for (i, map) in self.workers.iter().enumerate() {
            map.write(REQUEST_OFFSET, &job.requests[i]);
        }
        for (i, map) in self.workers.iter().enumerate() {
            if map.read::<16>(REQUEST_OFFSET) != job.requests[i] {
                return Err(format!("ROT rank {i} request readback failed").into());
            }
        }
        self.boundary(n - 1)?;
        let final_ctrl = self.publish_and_wait(n)?;
        for (i, map) in self.workers.iter().enumerate() {
            if map.read::<122>(PACKET_OFFSET) != job.packets[i]
                || map.read::<16>(REQUEST_OFFSET) != job.requests[i]
                || !stable(final_ctrl[i], control(map))
            {
                return Err(format!("ROT rank {i} command, packet or control changed").into());
            }
        }
        let after = io.download(session, totals(n))?;
        job.verify(&self.plan, n, &after)?;
        self.boundary(n)?;
        Ok(job.pixels)
    }
}

fn cases(trial: Trial) -> Vec<[Plane; 2]> {
    let directions = [Turn::Clockwise, Turn::CounterClockwise];
    if trial == Trial::Boot {
        return vec![];
    }
    if trial == Trial::Single {
        return vec![directions.map(|turn| Plane::dense(128, 64, 128, 65536, turn))];
    }
    let mut out = Vec::new();
    for w in (BLOCK..=MAX_WIDTH).step_by(BLOCK as usize) {
        for h in (BLOCK..=MAX_HEIGHT).step_by(BLOCK as usize) {
            for flip in 0..2 {
                for padded in [false, true] {
                    out.push(std::array::from_fn(|i| {
                        let (src, dst) = if i == flip {
                            (128, 65536)
                        } else {
                            (65536, 128)
                        };
                        let mut plane = Plane::dense(w, h, src, dst, directions[i ^ flip]);
                        if padded {
                            plane.src_stride = w.next_multiple_of(128) + 128;
                            plane.dst_stride = 128;
                        }
                        plane
                    }));
                }
            }
        }
    }
    out
}

pub(super) fn verify(dev: &Device) -> Result<()> {
    let workers = cores(dev)?;
    check_placement(
        dev,
        &[ready(&workers[0], 0, CAPS)?, ready(&workers[1], 1, CAPS)?],
    )
}

pub(super) fn exercise(
    session: &mut Session,
    io: &mut super::pdma::Transfers,
    trial: Trial,
) -> Result<(u32, u64)> {
    let owner = Owner::discover(session, None)?;
    eprintln!("ROT ARC 43,44 ready, coherent boot maps, private SM2 pool 512+8 idle");
    let jobs = cases(trial);
    if jobs.is_empty() {
        return Ok((0, 0));
    }
    let count = u32::try_from(jobs.len())?;
    if count > MAX_JOBS {
        return Err("ROT sequence limit exceeded".into());
    }
    owner.bind()?;
    let mut pixels = 0;
    for (i, planes) in jobs.into_iter().enumerate() {
        let n = i as u32 + 1;
        pixels += owner.run_one(session, io, n, planes)?;
        if n == 1 || n == count || n.is_multiple_of(256) {
            eprintln!("ROT {n}/{count} exact on both ranks including guards and all eight SOBs");
        }
    }
    // No more publications on either worker. Reset only the two verified
    // private counters after the last complete, checked transfer.
    owner.boundary(count)?;
    owner.resources.clear_pair(&session.dev.api)?;
    Ok((count, pixels))
}

/// Acquire an isolated, pinned ROT override. Require exact retirement before
/// dropping either worker's backing, then report only after successful close.
pub fn run(trial: Trial) -> Result<()> {
    let mut session = Session::acquire_hbm(Images::Rot, DATA as u64)?;
    let result = exercise(&mut session, &mut super::pdma::Transfers::Stock, trial);
    let (count, pixels) = session.dev.finish(result)?;
    println!(
        "ROT {trial:?} PASS  2 workers  {count} paired jobs  {pixels} exact pixels  clean close"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::Arena;

    #[test]
    fn packed_global_pool_keeps_writable_data_above_both_extensions() {
        let base = 0x1001_6001_5000_0000;
        let binary = Arena::hbm(base, 32 << 20).unwrap().backing();
        let shared = Arena::hbm(base + (32 << 20), 128 << 20).unwrap().backing();
        assert_eq!(
            padding(base + (160 << 20), binary, shared).unwrap(),
            96 << 20
        );
        assert_eq!(padding(base + (256 << 20), binary, shared).unwrap(), 0);
        let ok = |a| {
            isolated(
                Arena::hbm(a, DATA as u64).unwrap().backing(),
                binary,
                shared,
            )
        };
        assert!(!ok(base + (160 << 20)));
        assert!(!ok(base + (256 << 20) - 4096));
        assert!(ok(base + (256 << 20)));
        assert!(ok(base - DATA as u64));
        assert!(!ok(base - 4096));
        assert!(!ok(0x1001_6001_ffff_f000));
        assert!(ok(0x1001_6002_5000_0000));
    }

    fn plan() -> Plan {
        Plan::new(
            Arena::hbm(0x1001_6001_1000_0000, DATA as u64)
                .unwrap()
                .backing(),
            Counters {
                sm_address: 0x1000_007f_fc50_0000,
                first: sync::SOB,
                count: 8,
            },
            Path::Direct,
            POLL_BUDGET,
        )
        .unwrap()
    }

    fn done(n: u32) -> [Ctrl; 2] {
        std::array::from_fn(|i| Ctrl {
            magic: MAGIC,
            abi: ABI,
            caps: CAPS,
            state: STATE_BOUND,
            arc: ARC_BASE + i as u32,
            rank: i as u32,
            heartbeat: 100 + i as u32,
            seq: n + 1,
            ack: n + 1,
            mode: MODE_DIRECT,
            issued: n,
            completed: n,
            sob: 2 * 8192 + sync::SOB + i as u32,
            raw: n,
            packet_bytes: if n == 0 { 0 } else { PACKET_BYTES },
            polls: n,
            ..Default::default()
        })
    }

    #[test]
    fn require_two_exact_stable_retirements_even_on_fault() {
        let plan = plan();
        for n in [1, 2, MAX_JOBS] {
            let good = done(n);
            let mut moving = good;
            moving[1].heartbeat += 1;
            assert_eq!(
                retirement(&plan, n, good, moving, totals(n)),
                Some(Retirement::Complete)
            );
            for i in 0..8 {
                let mut raw = totals(n);
                raw[i] ^= 1;
                assert_eq!(retirement(&plan, n, good, good, raw), None);
            }
            for i in 0..2 {
                let mut bad = good;
                let mut raw = totals(n);
                raw[i] -= 1;
                bad[i] = Ctrl {
                    state: STATE_FAULT,
                    seq: n + 1,
                    fault: FAULT_REQUEST,
                    ..done(n - 1)[i]
                };
                assert_eq!(
                    retirement(&plan, n, bad, bad, raw),
                    Some(Retirement::Refused)
                );
                assert_eq!(retirement(&plan, n, good, bad, raw), None);
                assert_eq!(retirement(&plan, n, bad, good, totals(n)), None);
                assert_eq!(retirement(&plan, n, bad, bad, totals(n)), None);
                let c = bad[i];
                for changed in [
                    Ctrl { active: n, ..c },
                    Ctrl { issued: n, ..c },
                    Ctrl { raw: n, ..c },
                    Ctrl { ecr: 1, ..c },
                    Ctrl { eret: 1, ..c },
                    Ctrl {
                        fault: FAULT_TIMEOUT,
                        ..c
                    },
                    Ctrl {
                        fault: FAULT_TRAP,
                        ..c
                    },
                    Ctrl {
                        fault: FAULT_CHANGED,
                        active: n,
                        ..c
                    },
                    Ctrl {
                        fault: FAULT_COUNTER,
                        issued: n,
                        active: n,
                        ..c
                    },
                    Ctrl {
                        state: STATE_BOUND,
                        ..c
                    },
                    Ctrl { seq: n, ..c },
                    Ctrl {
                        arc: c.arc ^ 1,
                        ..c
                    },
                    Ctrl {
                        mode: MODE_QUEUE,
                        ..c
                    },
                ] {
                    bad[i] = changed;
                    assert_eq!(retirement(&plan, n, bad, bad, raw), None, "{changed:?}");
                }
            }
        }
    }

    #[test]
    fn sweep_covers_both_ranks_all_sizes_and_padding_with_legal_commands() {
        let owner = plan();
        assert!(cases(Trial::Boot).is_empty());
        assert_eq!(cases(Trial::Single).len(), 1);
        let jobs = cases(Trial::Sweep);
        assert_eq!(jobs.len(), 1920);
        let mut counts = [0; 8];
        let mut pixels = 0u64;
        for (i, planes) in jobs.into_iter().enumerate() {
            let n = i as u32 + 1;
            for (rank, p) in planes.into_iter().enumerate() {
                owner.request(rank as u32, n, p).unwrap();
                let group = rank * 4
                    + usize::from(p.turn == Turn::Clockwise) * 2
                    + usize::from(p.dst_stride != p.height);
                counts[group] += 1;
                pixels += u64::from(p.width * p.height);
            }
        }
        assert_eq!(counts, [480; 8]);
        assert_eq!(pixels, 32_440_320);
    }

    #[test]
    fn poisoned_destination_and_guards_checked_in_both_orders() {
        let plan = plan();
        let sweep = cases(Trial::Sweep);
        for planes in [
            cases(Trial::Single)[0],
            sweep[0],
            sweep[1],
            sweep[1918],
            sweep[1919],
        ] {
            let job = Job::new(&plan, 1, planes).unwrap();
            let mut after = job.before.clone();
            assert!(job.verify(&plan, 1, &after).is_err());
            for (rank, p) in planes.into_iter().enumerate() {
                let base = rank * LANE;
                for y in 0..p.height {
                    for x in 0..p.width {
                        let (col, row) = if p.turn == Turn::Clockwise {
                            (p.height - 1 - y, x)
                        } else {
                            (y, p.width - 1 - x)
                        };
                        let src = base + (p.src + y * p.src_stride + x) as usize;
                        let dst = base + (p.dst + row * p.dst_stride + col) as usize;
                        assert_eq!(job.before[dst], !job.before[src]);
                        after[dst] = job.before[src];
                    }
                }
            }
            job.verify(&plan, 1, &after).unwrap();
            for i in [
                0,
                LANE - 1,
                LANE,
                DATA - 1,
                planes[0].dst as usize,
                LANE + planes[1].src as usize,
            ] {
                after[i] ^= 1;
                assert!(job.verify(&plan, 1, &after).is_err());
                after[i] ^= 1;
            }
        }
    }
}
