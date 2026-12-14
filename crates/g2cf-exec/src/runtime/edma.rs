// SPDX-License-Identifier: MIT OR Apache-2.0
//! The private SCAL compute eDMA group owns five physical ARCs and five
//! short SM2 counters. No packet is issued on its scheduler stream.
use super::{control::Mapping, sync::Resources, *};
use g2cf_proto::edma::*;
use std::time::{Duration, Instant};

macro_rules! off {
    ($f:ident) => {
        CTRL_OFFSET + std::mem::offset_of!(Ctrl, $f) as u32
    };
}

pub(super) struct Worker {
    caps: u32,
    ring_start: std::cell::Cell<RingStart>,
    map: Mapping,
    rank: u32,
    arc: u32,
}

// Pin the actual publication. A partial scheduler reply cannot tell us
// which transfers the independent worker may have issued.
#[derive(Clone, Copy, Default)]
struct RingStart {
    arc: u32,
    rank: u32,
    caps: u32,
    page: u32,
    seq: u32,
    initial: u32,
    limit: u32,
    last_bytes: u32,
}

fn snapshot(m: &Mapping) -> Ctrl {
    macro_rules! words {
        ($($f:ident),+) => {
            Ctrl { $($f: m.read(off!($f)),)+ ..Ctrl::default() }
        }
    }
    words!(
        magic, abi, caps, state, fault, arc, rank, heartbeat, seq, ack, direction, pool_lo,
        pool_hi, pool_bytes, issued, completed, ecr, eret, efa, erstatus, rank_count, last_sob,
        last_bytes, last_slot
    )
}

fn identity(c: &Ctrl, arc: u32) -> bool {
    identity_with_caps(c, arc, CAPS)
}
fn identity_with_caps(c: &Ctrl, arc: u32, caps: u32) -> bool {
    (
        c.magic,
        c.abi,
        c.caps,
        c.state,
        c.fault,
        c.arc,
        c.rank_count,
    ) == (MAGIC, ABI, caps, STATE_READY, 0, arc, COMPUTE_RANKS)
        && c.rank < COMPUTE_RANKS
        && c.ecr | c.eret | c.efa | c.erstatus == 0
}

fn check_ranks(ids: &[u32], completions: u32) -> Result<()> {
    if completions != COMPUTE_RANKS || !ids.iter().copied().eq(ARC_FIRST..ARC_FIRST + COMPUTE_RANKS)
    {
        return Err(
            format!("unexpected compute eDMA ids {ids:?}, completions {completions}").into(),
        );
    }
    Ok(())
}

/// The stock SCAL rank order selects both the per-rank static list and
/// the CP4 fence address. A count alone cannot exclude networking ARCs.
pub(super) fn verify_cluster(dev: &Device) -> Result<()> {
    let cluster = dev.cluster(c"compute_edma", COMPUTE_RANKS)?;
    let mut ids = [0; COMPUTE_RANKS as usize];
    for (id, &handle) in ids.iter_mut().zip(&cluster.engines) {
        let mut core = scal::CoreInfo::default();
        // SAFETY: cluster() checked the live handle for every compute rank.
        check("compute eDMA core", unsafe {
            (dev.api.scal_control_core_get_info)(handle, &mut core)
        })?;
        if core.scal != dev.scal {
            return Err("foreign eDMA core".into());
        }
        *id = core.idx;
    }
    check_ranks(&ids, cluster.num_completions)
}

pub(super) fn discover(dev: &Device, caps: u32) -> Result<Vec<Worker>> {
    verify_cluster(dev)?;
    let mut workers = Vec::new();
    let mut seen = 0u32;
    for i in 0..COMPUTE_RANKS {
        let map = Mapping::edma(dev, i)?;
        let arc = ARC_FIRST + i;
        let start = Instant::now();
        while map.read(off!(magic)) == 0 && start.elapsed() < Duration::from_secs(2) {
            std::thread::sleep(Duration::from_millis(1));
        }
        let c = snapshot(&map);
        if !identity_with_caps(&c, arc, caps)
            || seen & (1 << c.rank) != 0
            || c.seq | c.ack | c.issued | c.completed != 0
        {
            return Err(format!("invalid eDMA ARC {arc} boot {c:#x?}").into());
        }
        while map.read(off!(heartbeat)) == c.heartbeat {
            if start.elapsed() > Duration::from_secs(2) {
                return Err("stopped eDMA heartbeat".into());
            }
        }
        seen |= 1 << c.rank;
        workers.push(Worker {
            caps,
            ring_start: std::cell::Cell::default(),
            map,
            arc,
            rank: c.rank,
        });
    }
    println!(
        "PASS five eDMA ARCs 33..37, magic={MAGIC:#x}, ABI={ABI}, caps={caps:#x}, unique ranks, advancing heartbeats"
    );
    Ok(workers)
}

impl RingStart {
    // Both loop and stream images use g2cf-arc-edma/execute.h. Faults
    // 8..10 precede the first issue. Fault 16 occurs at the ticket wait
    // after all earlier transfers have physically completed. Equal issue
    // and completion words alone cannot fence a failed engine submission.
    fn retired(&self, c: &Ctrl) -> bool {
        if self.seq == 0
            || !matches!(self.caps, LOOP_CAPS | STREAM_CAPS)
            || c.magic != MAGIC
            || c.abi != ABI
            || c.caps != self.caps
            || c.arc != self.arc
            || c.rank_count != COMPUTE_RANKS
            || c.rank != self.rank
            || self.rank >= COMPUTE_RANKS
            || c.seq != self.seq
            || c.direction != MODE_RING
            || (c.pool_lo, c.pool_hi, c.pool_bytes) != (self.page, 0, 0)
            || c.ecr | c.eret | c.efa | c.erstatus != 0
            || c.issued != c.completed
            || c.issued
                .checked_sub(self.initial)
                .is_none_or(|n| n > self.limit)
        {
            return false;
        }
        if c.state == STATE_READY {
            return c.fault == 0 && c.ack == self.seq;
        }
        c.state == STATE_FAULT
            && c.ack == self.seq - 1
            && (c.fault == 16 || (matches!(c.fault, 8..=10) && c.issued == self.initial))
    }

    fn exact(&self, c: &Ctrl, seq: u32, issued: u32, sob: u32, size: u32) -> bool {
        // A zero-ticket cancellation leaves the previous size intact.
        let size = if issued == self.initial {
            self.last_bytes
        } else {
            size
        };
        self.retired(c)
            && c.state == STATE_READY
            && (c.seq, c.issued, c.last_sob, c.last_slot, c.last_bytes)
                == (seq, issued, sob, 0, size)
    }

    fn confirmed(&self, fault: u32, first: &Ctrl, confirm: impl FnOnce() -> Ctrl) -> bool {
        // main.c publishes fault before state, then stops accepting
        // commands. A different fault or a reset cannot retire this one.
        if first.fault != fault || !self.retired(first) {
            return false;
        }
        let next = confirm();
        self.retired(&next)
            && (first.issued, first.state, first.fault) == (next.issued, next.state, next.fault)
    }
}

// A worker's lifetime counter includes both scheduler-gated rings and
// host-initiated SRAM staging. Reserve the worst case before arming, even
// when we expect a data-dependent early stop. These callers publish
// gated rings or one plain SRAM copy, never a larger ungated batch.
pub(super) fn ring_budget(issued: u32, max_issues: u32) -> bool {
    (1..=STREAM_MAX_REPEAT).contains(&max_issues) && issued.checked_add(max_issues).is_some()
}

impl Worker {
    /// Read the lifetime issue counter while idle, before staging a sequence
    /// of publications. This includes both gated work and SRAM transfers.
    pub(super) fn issued(&self) -> u32 {
        self.map.read(off!(issued))
    }

    /// Retain the entire owner and its lease after a failed exact drain
    /// until the worker independently proves no DMA is in flight.
    fn retain_until_retired(&self, start: RingStart, fault: u32) {
        let mut warned = false;
        loop {
            let c = snapshot(&self.map);
            if start.confirmed(fault, &c, || snapshot(&self.map)) {
                return;
            }
            if !warned {
                use std::io::Write;
                let _ = writeln!(
                    std::io::stderr().lock(),
                    "unproven eDMA retirement, retaining mapping and lease {c:#x?}"
                );
                warned = true;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    // Caller has validated the ring and drained all earlier generations.
    pub(super) fn publish_ring(&self, page: u32, seq: u32, max_issues: u32) -> Result<u32> {
        let c = snapshot(&self.map);
        if !matches!(self.caps, LOOP_CAPS | STREAM_CAPS)
            || (page & 0xf000_0fff) != 0x5000_0000
            || !identity_with_caps(&c, self.arc, self.caps)
            || c.rank != self.rank
            || seq == 0
            || c.ack != seq - 1
            || c.seq != c.ack
            || c.issued != c.completed
            || !ring_budget(c.issued, max_issues)
        {
            return Err(format!("invalid eDMA ring publication {c:#x?}").into());
        }
        for (reg, value) in [
            (off!(direction), MODE_RING),
            (off!(pool_lo), page),
            (off!(pool_hi), 0),
            (off!(pool_bytes), 0),
        ] {
            self.map.write(reg, value);
            if self.map.read(reg) != value {
                return Err("eDMA ring readback".into());
            }
        }
        self.ring_start.set(RingStart {
            arc: self.arc,
            rank: self.rank,
            caps: self.caps,
            page,
            seq,
            initial: c.completed,
            limit: max_issues,
            last_bytes: c.last_bytes,
        });
        self.map.write(off!(seq), seq);
        Ok(c.completed)
    }

    /// Even the error path retains the mapping until the published ring
    /// has retired. The scheduler must still be drained independently.
    pub(super) fn drain_ring(&self, seq: u32, issued: u32, sob: u32, size: u32) -> Result<()> {
        let start = Instant::now();
        let mut late = false;
        let mut fault = 0;
        while self.map.read(off!(ack)) != seq {
            fault = self.map.read(off!(fault));
            if fault != 0 {
                break;
            }
            if !late && start.elapsed() > Duration::from_secs(2) {
                use std::io::Write;
                let _ = writeln!(
                    std::io::stderr().lock(),
                    "eDMA pending, retaining mappings {:#x?}",
                    snapshot(&self.map)
                );
                late = true;
            }
            if late {
                std::thread::sleep(Duration::from_millis(100));
            }
        }
        let c = snapshot(&self.map);
        let ring = self.ring_start.get();
        if late || fault != 0 || !ring.exact(&c, seq, issued, sob, size) {
            self.retain_until_retired(ring, fault);
            return Err(format!("eDMA ring did not drain exactly {c:#x?}").into());
        }
        Ok(())
    }
}

fn counters(target: u32) -> [u32; 8] {
    std::array::from_fn(|i| {
        if i < COMPUTE_RANKS as usize {
            target
        } else {
            0
        }
    })
}

// V1 run() faults 4 and 5 precede submission. Fault 6 follows a fully
// completed prefix and an engine_issue refusal before the CQ pointer
// write. An unexpected SOB (7), a trap or a ring-only fault cannot prove
// that the current worker has stopped using the pool.
fn standalone_refusal(
    first: &Ctrl,
    second: &Ctrl,
    arc: u32,
    rank: u32,
    base: u64,
    prev: u32,
    target: u32,
) -> bool {
    let Ok(plan) = Plan::new(base, rank, target) else {
        return false;
    };
    let stopped = |c: &Ctrl| {
        c.magic == MAGIC
            && c.abi == ABI
            && c.caps == CAPS
            && c.state == STATE_FAULT
            && c.arc == arc
            && c.rank_count == COMPUTE_RANKS
            && c.rank == rank
            && rank < COMPUTE_RANKS
            && c.seq == target
            && c.ack == prev
            && c.direction == plan.direction
            && c.pool_bytes == POOL_BYTES
            && (c.pool_lo, c.pool_hi) == (base as u32, (base >> 32) as u32)
            && c.ecr | c.eret | c.efa | c.erstatus == 0
            && c.issued == c.completed
            && (prev..target).contains(&c.issued)
            && match c.fault {
                4 | 5 => c.issued == prev,
                6 => true,
                _ => false,
            }
    };
    stopped(first)
        && stopped(second)
        && (first.fault, first.issued) == (second.fault, second.issued)
}

// All five workers and their private SOBs must be idle at the same
// generation before the first publication.
fn dispatch(
    workers: &[Worker],
    sync: &Resources,
    base: u64,
    prev: u32,
    target: u32,
) -> Result<Duration> {
    if workers.len() != COMPUTE_RANKS as usize
        || target <= prev
        || sync.all_counters() != counters(prev)
    {
        return Err("invalid eDMA boundary".into());
    }
    for w in workers {
        let plan = Plan::new(base, w.rank, target).map_err(|e| e.to_string())?;
        let c = snapshot(&w.map);
        if !identity(&c, w.arc)
            || c.rank != w.rank
            || (c.seq, c.ack, c.issued, c.completed) != (prev, prev, prev, prev)
        {
            return Err(format!("eDMA precheck {c:?}").into());
        }
        w.map.write(off!(direction), plan.direction);
        w.map.write(off!(pool_lo), base as u32);
        w.map.write(off!(pool_hi), (base >> 32) as u32);
        w.map.write(off!(pool_bytes), POOL_BYTES);
    }
    let start = Instant::now();
    for w in workers {
        w.map.write(off!(seq), target);
    }
    let mut late = false;
    for w in workers {
        while w.map.read(off!(ack)) != target {
            if w.map.read(off!(fault)) != 0 {
                let first = snapshot(&w.map);
                let second = snapshot(&w.map);
                if standalone_refusal(&first, &second, w.arc, w.rank, base, prev, target) {
                    break;
                }
            }
            if !late && start.elapsed() > Duration::from_secs(2) {
                late = true;
                use std::io::Write as _;
                let _ = writeln!(
                    std::io::stderr().lock(),
                    "eDMA still pending {:?} SOBs {:?}, retaining backing",
                    snapshot(&w.map),
                    sync.all_counters()
                );
                let _ = std::process::Command::new("hl-smi").status();
            }
            if late {
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    }
    let elapsed = start.elapsed();
    let actual = sync.all_counters();
    for w in workers {
        let c = snapshot(&w.map);
        let plan = Plan::new(base, w.rank, target).map_err(|e| e.to_string())?;
        if late
            || !identity(&c, w.arc)
            || c.rank != w.rank
            || (c.seq, c.ack, c.issued, c.completed) != (target, target, target, target)
            || (c.last_sob, c.last_bytes, c.last_slot) != (plan.sob, plan.bytes, plan.slot)
            || actual != counters(target)
        {
            return Err(format!("eDMA completion failed {c:?} counters={actual:?}").into());
        }
    }
    let bytes = u64::from(target - prev) * u64::from(COMPUTE_RANKS) * u64::from(CHUNK);
    println!(
        "eDMA {prev}..{target} SOBs={actual:?} bytes={bytes} elapsed={:.3} us {:.3} GB/s",
        elapsed.as_secs_f64() * 1e6,
        bytes as f64 / elapsed.as_secs_f64() / 1e9
    );
    Ok(elapsed)
}

fn compare(what: &str, got: &[u8], expected: &[u8]) -> Result<()> {
    if got.len() != expected.len() {
        return Err("wrong download length".into());
    }
    if let Some(i) = got.iter().zip(expected).position(|(a, b)| a != b) {
        return Err(format!(
            "eDMA {what} mismatch at {i:#x}, got {} expected {}",
            got[i], expected[i]
        )
        .into());
    }
    Ok(())
}

impl Session {
    pub(super) fn edma_live(&mut self, boot_only: bool) -> Result<()> {
        let workers = discover(&self.dev, CAPS)?;
        let sync = Resources::discover(&self.dev)?;
        if sync.all_counters() != [0; 8]
            || self.hbm.bytes() != u64::from(POOL_BYTES)
            || self.sram.address() != g2cf_proto::mem_map::SRAM_BASE_ADDR
            || self.sram.bytes() != SRAM_BYTES
        {
            return Err("invalid eDMA arena or busy SOBs".into());
        }
        if boot_only {
            return Ok(());
        }
        let base = self.hbm.address();
        let output = OUTPUT_OFF as usize;
        let mut hbm = vec![0xadu8; POOL_BYTES as usize];
        let mut sram = vec![0x69u8; SRAM_BYTES as usize];
        self.upload(self.sram, &sram)?;
        let mut prev = 0;
        for (round, targets) in [&[1u32, 2, 3, 4][..], &[260][..]].into_iter().enumerate() {
            let mut x = 0x684724fbu32 + round as u32;
            for v in &mut hbm[..output] {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                *v = x as u8;
            }
            hbm[output..].fill(0xad);
            self.upload(self.hbm, &hbm)?;
            for &target in targets {
                dispatch(&workers, &sync, base, prev, target)?;
                for seq in prev + 1..=target {
                    let plan = Plan::new(base, 0, seq).map_err(|e| e.to_string())?;
                    let start = (plan.slot * SLOT_BYTES) as usize;
                    let end = start + (COMPUTE_RANKS * CHUNK) as usize;
                    if plan.direction == H2S {
                        sram[start..end].copy_from_slice(&hbm[start..end]);
                    } else {
                        hbm[output + start..output + end].copy_from_slice(&sram[start..end]);
                    }
                }
                compare("HBM", &self.download(self.hbm)?, &hbm)?;
                compare("SRAM", &self.download(self.sram)?, &sram)?;
                println!("PASS eDMA {target} exact 32 MiB HBM and 48 MiB SRAM including guards");
                prev = target;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn require_ordered_compute_edma_ranks_and_one_completion_each() {
        let ids = [33, 34, 35, 36, 37];
        check_ranks(&ids, 5).unwrap();
        assert!(check_ranks(&ids, 4).is_err());
        assert!(check_ranks(&ids[..4], 5).is_err());
        for bad in [
            [34, 33, 35, 36, 37],
            [33, 34, 35, 35, 37],
            [33, 34, 35, 36, 38],
        ] {
            assert!(check_ranks(&bad, 5).is_err());
        }
    }

    #[test]
    fn standalone_refusals_require_two_matching_idle_snapshots() {
        let base = 0x1001_6000_5000_0000u64;
        let c = Ctrl {
            magic: MAGIC,
            abi: ABI,
            caps: CAPS,
            state: STATE_FAULT,
            arc: 33,
            rank_count: 5,
            seq: 10,
            ack: 4,
            issued: 4,
            completed: 4,
            fault: 4,
            direction: Plan::new(base, 0, 10).unwrap().direction,
            pool_bytes: POOL_BYTES,
            pool_lo: base as u32,
            pool_hi: (base >> 32) as u32,
            ..Ctrl::default()
        };
        let stopped = |a, b| standalone_refusal(&a, &b, 33, 0, base, 4, 10);
        for fault in 0..=16 {
            let fresh = Ctrl { fault, ..c };
            let partial = Ctrl {
                fault,
                issued: 6,
                completed: 6,
                ..c
            };
            assert_eq!(stopped(fresh, fresh), matches!(fault, 4..=6));
            assert_eq!(stopped(partial, partial), fault == 6);
            assert!(!stopped(fresh, partial));
        }
        for other in [
            Ctrl { ack: 10, ..c },
            Ctrl { issued: 5, ..c },
            Ctrl { fault: 6, ..c },
            Ctrl { rank: 3, ..c },
            Ctrl { ecr: 1, ..c },
            Ctrl { seq: 9, ..c },
            Ctrl { pool_lo: 0, ..c },
            Ctrl {
                state: STATE_READY,
                ..c
            },
            Ctrl {
                caps: LOOP_CAPS,
                ..c
            },
        ] {
            assert!(!stopped(c, other));
            assert!(!stopped(other, c));
        }
    }

    #[test]
    fn rejects_network_rank_or_stopped_worker() {
        let c = Ctrl {
            magic: MAGIC,
            abi: ABI,
            caps: CAPS,
            state: STATE_READY,
            arc: 33,
            rank_count: 5,
            ..Ctrl::default()
        };
        assert!(identity(&c, 33));
        assert!(!identity(&c, 34));
        assert!(!identity(&Ctrl { rank: 5, ..c }, 33));
        assert!(!identity(&Ctrl { fault: 4, ..c }, 33));
        assert!(!identity(&Ctrl { rank_count: 8, ..c }, 33));
        assert_eq!(counters(260), [260, 260, 260, 260, 260, 0, 0, 0]);
    }
}

#[cfg(test)]
mod stream_drain_tests {
    use super::*;

    #[test]
    fn reserves_all_possible_issues_before_publication() {
        for n in [1, 64, STREAM_MAX_REPEAT] {
            assert!(ring_budget(u32::MAX - n, n));
            assert!(!ring_budget(u32::MAX - n + 1, n));
        }
        assert!(!ring_budget(0, 0));
        assert!(!ring_budget(0, STREAM_MAX_REPEAT + 1));
    }

    #[test]
    fn retirement_needs_identity_no_trap_and_a_proven_idle_point() {
        for caps in [LOOP_CAPS, STREAM_CAPS] {
            check_retirement(caps);
        }
    }

    fn publication(caps: u32) -> (RingStart, Ctrl) {
        let start = RingStart {
            arc: ARC_FIRST,
            rank: 2,
            caps,
            page: 0x5000_1000,
            seq: 11,
            initial: 3,
            limit: 100,
            last_bytes: 128,
        };
        let c = Ctrl {
            magic: MAGIC,
            abi: ABI,
            caps,
            state: STATE_READY,
            direction: MODE_RING,
            pool_lo: start.page,
            seq: 11,
            ack: 11,
            arc: ARC_FIRST,
            rank: 2,
            rank_count: COMPUTE_RANKS,
            issued: 71,
            completed: 71,
            last_sob: 99,
            last_bytes: 256,
            ..Ctrl::default()
        };
        (start, c)
    }

    #[test]
    fn exact_drain_preserves_previous_size_only_on_zero_ticket_cancel() {
        for caps in [LOOP_CAPS, STREAM_CAPS] {
            let (start, c) = publication(caps);
            let exact = |c: Ctrl, issued| start.exact(&c, start.seq, issued, 99, 256);
            assert!(exact(c, 71));
            assert!(!exact(c, 70));
            assert!(!exact(
                Ctrl {
                    last_bytes: 128,
                    ..c
                },
                71
            ));
            assert!(!exact(Ctrl { last_slot: 1, ..c }, 71));
            assert!(!exact(Ctrl { last_sob: 100, ..c }, 71));

            let cancel = Ctrl {
                issued: start.initial,
                completed: start.initial,
                last_bytes: start.last_bytes,
                ..c
            };
            assert!(exact(cancel, start.initial));
            assert!(!exact(cancel, start.initial + 1));
            assert!(!exact(
                Ctrl {
                    last_bytes: 256,
                    ..cancel
                },
                start.initial
            ));
            assert!(!exact(
                Ctrl {
                    last_sob: 0,
                    ..cancel
                },
                start.initial
            ));
            assert!(!exact(
                Ctrl {
                    ack: start.seq - 1,
                    ..cancel
                },
                start.initial
            ));
        }
    }

    #[test]
    fn retain_on_torn_or_changed_fault_even_if_counters_match() {
        for caps in [LOOP_CAPS, STREAM_CAPS] {
            let (start, ready) = publication(caps);
            let expired = Ctrl {
                state: STATE_FAULT,
                ack: start.seq - 1,
                fault: 16,
                ..ready
            };
            assert!(start.confirmed(0, &ready, || ready));
            assert!(start.confirmed(16, &expired, || expired));
            assert!(!start.confirmed(12, &expired, || expired));
            assert!(!start.confirmed(12, &ready, || ready));
            assert!(!start.confirmed(
                16,
                &Ctrl {
                    state: STATE_READY,
                    ..expired
                },
                || expired
            ));
            assert!(!start.confirmed(16, &expired, || ready));
            assert!(!start.confirmed(16, &expired, || Ctrl {
                issued: 72,
                completed: 72,
                ..expired
            }));
            assert!(!start.confirmed(16, &expired, || Ctrl { ecr: 1, ..expired }));
        }
    }

    fn check_retirement(caps: u32) {
        let (start, mut c) = publication(caps);
        let proven = |c: Ctrl| start.retired(&c);
        assert!(proven(c));
        assert!(!proven(Ctrl { ack: 10, ..c }));
        c.state = STATE_FAULT;
        c.ack = 10;
        for f in 0..=20 {
            c.fault = f;
            assert_eq!(proven(c), f == 16);
            assert_eq!(
                proven(Ctrl {
                    issued: 3,
                    completed: 3,
                    ..c
                }),
                matches!(f, 8..=10 | 16)
            );
        }
        c.fault = 16;
        for bad in [
            Ctrl { issued: 72, ..c },
            Ctrl { completed: 72, ..c },
            Ctrl {
                issued: 104,
                completed: 104,
                ..c
            },
            Ctrl {
                issued: 2,
                completed: 2,
                ..c
            },
            Ctrl { seq: 12, ..c },
            Ctrl { rank: 1, ..c },
            Ctrl {
                arc: ARC_FIRST + 1,
                ..c
            },
            Ctrl { rank_count: 0, ..c },
            Ctrl {
                pool_lo: start.page + 4096,
                ..c
            },
            Ctrl { pool_hi: 1, ..c },
            Ctrl { pool_bytes: 1, ..c },
            Ctrl { direction: 0, ..c },
            Ctrl { ack: 11, ..c },
            Ctrl {
                caps: if caps == LOOP_CAPS {
                    STREAM_CAPS
                } else {
                    LOOP_CAPS
                },
                ..c
            },
            Ctrl { ecr: 1, ..c },
            Ctrl { eret: 1, ..c },
            Ctrl { efa: 1, ..c },
            Ctrl { erstatus: 1, ..c },
        ] {
            assert!(!proven(bad));
        }
    }
}
