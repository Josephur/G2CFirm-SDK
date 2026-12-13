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
    map: Mapping,
    rank: u32,
    arc: u32,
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
}

pub(super) fn discover(dev: &Device, caps: u32) -> Result<Vec<Worker>> {
    dev.cluster(c"compute_edma", COMPUTE_RANKS)?;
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

impl Worker {
    // Caller has validated the ring and drained all earlier generations.
    pub(super) fn publish_ring(&self, page: u32, seq: u32) -> Result<u32> {
        let c = snapshot(&self.map);
        if (page & 0xf000_0fff) != 0x5000_0000
            || !identity_with_caps(&c, self.arc, LOOP_CAPS)
            || c.rank != self.rank
            || seq == 0
            || c.ack != seq - 1
            || c.seq != c.ack
            || c.issued != c.completed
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
        self.map.write(off!(seq), seq);
        Ok(c.completed)
    }

    pub(super) fn drain_ring(&self, seq: u32, issued: u32, sob: u32, size: u32) -> Result<()> {
        let start = Instant::now();
        let mut late = false;
        while self.map.read(off!(ack)) != seq {
            if matches!(self.map.read(off!(fault)), 1..=16)
                && self.map.read(off!(state)) == STATE_FAULT
                && self.map.read(off!(issued)) == self.map.read(off!(completed))
            {
                break;
            }
            if !late && start.elapsed() > Duration::from_secs(2) {
                eprintln!(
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
        if late
            || !identity_with_caps(&c, self.arc, LOOP_CAPS)
            || c.rank != self.rank
            || (
                c.ack,
                c.seq,
                c.direction,
                c.issued,
                c.completed,
                c.last_sob,
                c.last_slot,
                c.last_bytes,
            ) != (seq, seq, MODE_RING, issued, issued, sob, 0, size)
        {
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

// TODO(rusty-bends-overhaul): All five workers and their private SOBs
// must be idle at the same generation before the first publication.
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
            if w.map.read(off!(fault)) != 0
                && w.map.read(off!(issued)) == w.map.read(off!(completed))
            {
                break;
            }
            if !late && start.elapsed() > Duration::from_secs(2) {
                late = true;
                eprintln!(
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
