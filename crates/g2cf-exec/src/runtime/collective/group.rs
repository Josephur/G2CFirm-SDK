// SPDX-License-Identifier: MIT OR Apache-2.0
//! One exclusive local eDMA group with three independent producers.
//! There are no NIC recipients. Each handoff follows a full group drain.
use super::{
    Device, Resources, Result, Session, Trial,
    c::Role,
    checked,
    engine::Engine,
    n,
    pdma::Transfers,
    retire,
    scheduler::{self, Scheduler},
};
use crate::collective::{Group, Snapshot};

pub(super) struct Cluster {
    schedulers: Vec<Scheduler>,
    engines: Vec<Engine>,
    physical: bool,
}

const PRODUCERS: [Role; 3] = [Role::GarbageReduction, Role::UpSend, Role::OutRecv];

pub(super) fn owners(base: u64, size: u32, sob: u32, cookie: u32) -> [n::Owner; 3] {
    std::array::from_fn(|i| n::Owner {
        cookie,
        role: n::EDMA_PM + i as u32,
        arc: 38 + i as u32,
        rank: i as u32,
        engines: 3,
        queue_mask: 7,
        pool_lo: base as u32,
        pool_hi: (base >> 32) as u32,
        pool_bytes: size,
        sob_lbw: sob,
        sob_count: 2,
        ..Default::default()
    })
}

fn counters(pulses: u32) -> [u32; 8] {
    [0, 0, pulses, pulses, pulses, 0, 0, 0]
}

fn verify(sync: &Resources, expected: [u32; 8]) -> Result<()> {
    let seen = sync.all_counters();
    if seen != expected {
        return Err(format!("network eDMA SM2 counters {seen:?}, expected {expected:?}").into());
    }
    Ok(())
}

struct Copy {
    frame: [u32; 8],
    src: usize,
    dst: usize,
    bytes: usize,
}

impl Copy {
    fn new(owner: &n::Owner, role: Role, seq: u32) -> Result<Self> {
        // Rotate source/destination and vary the last rank's share. Leave
        // a full guard page at each end and between the two halves.
        let blocks = [11, 3, 4, 5, 8, 31, 127, 512, 959];
        let i = seq.checked_sub(1).ok_or("zero sequence")? as usize;
        let bytes = blocks[i % blocks.len()] * 128;
        let mut src = 4096;
        let mut dst = owner.pool_bytes as usize / 2 + 4096;
        if dst + bytes + 4096 > owner.pool_bytes as usize || src + bytes + 4096 > dst {
            return Err("network eDMA fixture span too small".into());
        }
        if !i.is_multiple_of(2) {
            std::mem::swap(&mut src, &mut dst);
        }
        Self::at(owner, role, src, dst, bytes, 0)
    }

    fn at(
        owner: &n::Owner,
        role: Role,
        src: usize,
        dst: usize,
        bytes: usize,
        context: u8,
    ) -> Result<Self> {
        checked(owner.validate())?;
        let pool = owner.pool_bytes as usize;
        if bytes < 3 * 128 || bytes > pool || src > pool - bytes || dst > pool - bytes {
            return Err("network eDMA range outside the local arena".into());
        }
        let opcode = match role {
            Role::GarbageReduction => 6,
            Role::UpSend | Role::OutRecv => 10,
            _ => return Err("producer has no network eDMA".into()),
        };
        let mut frame = [0; 8];
        frame[0] = (32 << 16) | (2 << 5) | opcode;
        frame[1..].copy_from_slice(&checked(n::command::copy(
            owner.pool() + src as u64,
            owner.pool() + dst as u64,
            bytes as u32,
            owner.sob_lbw,
            context,
        ))?);
        Ok(Self {
            frame,
            src,
            dst,
            bytes,
        })
    }

    fn input(&self, size: usize, seq: u32) -> Vec<u8> {
        let mut data = vec![0; size];
        for (i, v) in data.chunks_exact_mut(4).enumerate() {
            let value =
                (i as u32).wrapping_mul(0x9e37_79b1).rotate_left(7) ^ seq.wrapping_mul(0x045d_9f3b);
            v.copy_from_slice(&value.to_le_bytes());
        }
        for j in 0..self.bytes {
            data[self.dst + j] = !data[self.src + j];
        }
        data
    }
}

impl Cluster {
    pub(super) fn discover(dev: &Device, physical: bool) -> Result<Self> {
        let schedulers = scheduler::ROLES
            .into_iter()
            .map(|r| Scheduler::discover(dev, r))
            .collect::<Result<_>>()?;
        let engines = (0..3)
            .map(|i| Engine::discover(dev, i, physical))
            .collect::<Result<_>>()?;
        Ok(Self {
            schedulers,
            engines,
            physical,
        })
    }

    fn snapshots(&self, sync: &Resources, seq: u32, released: bool) -> Result<Vec<Snapshot>> {
        self.engines
            .iter()
            .map(|e| e.snapshot(sync, seq, released))
            .collect()
    }

    fn audit(&mut self, session: &Session, sync: &Resources, sob: u32, cookie: u32) -> Result<()> {
        for (i, (scheduler, role)) in self.schedulers.iter_mut().zip(scheduler::ROLES).enumerate() {
            scheduler.bind(scheduler::binding(role, cookie, sob))?;
            let before = [i as u32, 0, 0, 0, 0, 0, 0, 0];
            scheduler.issue(&[4], sync, before)?; // NOP
            scheduler.issue(&[3], sync, before)?; // increment local fence 0
            scheduler.issue(&[1 << 12], sync, before)?; // consume one credit
            scheduler.issue(&[1, sob, g2cf_proto::network::sm2::SOB_ADD_ONE], sync, before)?;
            verify(sync, [i as u32 + 1, 0, 0, 0, 0, 0, 0, 0])?;
        }
        sync.clear_mixed(&session.dev.api, [5, 0, 0, 0, 0, 0, 0, 0])?;
        println!("Five schedulers passed mailbox, local fence and independent SM2 readback");
        Ok(())
    }

    fn bind(mut self, s: &mut Session) -> Result<Bound> {
        let sync = Resources::discover(&s.dev)?;
        verify(&sync, [0; 8])?;
        let cookie = (std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos() as u32)
            | 1;
        let sob = sync.pool.sob_address(0)? as u32;
        let grant = owners(s.hbm.address(), s.hbm.bytes().try_into()?, sob, cookie);
        let cfg = scheduler::binding(PRODUCERS[0], cookie, sob);
        let group = checked(if self.physical {
            Group::with_local_ack(cfg, &grant, sync.pool.sob_address(2)? as u32)
        } else {
            Group::new(cfg, &grant, None)
        })?;
        let probes = super::probe::Batch::new(&s.dev, &sync);
        for (i, engine) in self.engines.iter_mut().enumerate() {
            if let Err(e) = engine.bind(&probes, grant[i], group.proof(i)) {
                let err = format!("{e}, host SM2 {:x?}", sync.all_counters());
                return Device::combine(Err(err.into()), probes.clear());
            }
            if self.physical {
                let mut expected = [0; 8];
                expected[2..=i + 2].fill(1);
                verify(&sync, expected)?;
            }
        }
        if self.physical {
            // The NCP2 preflight writes no payload. All three markers,
            // live and shadow CIs, and exclusive short SOBs must agree.
            if probes.confirmed() != counters(1) {
                return Err("incomplete network eDMA probe receipts".into());
            }
            probes.clear()?;
            println!("Three network eDMA local markers and physical probe receipts verified");
        }
        drop(probes);
        verify(&sync, [0; 8])?;
        self.audit(s, &sync, sob, cookie)?;
        Ok(Bound {
            cluster: self,
            sync,
            group,
            owner: grant[0],
            generation: 0,
            pulses: 0,
        })
    }

    pub(super) fn run(self, s: &mut Session, io: &mut Transfers, trial: Trial) -> Result<()> {
        let mut bound = self.bind(s)?;
        let count = match trial {
            Trial::Audit => 0,
            Trial::Single => 1,
            // 76 x 28 bytes per physical queue exceeds its 2048-byte capacity.
            Trial::Sweep => 3 * 76,
        };
        for seq in 1..=count {
            let copy = Copy::new(&bound.owner, bound.producer(), seq)?;
            let mut data = copy.input(s.hbm.bytes() as usize, seq);
            bound.load(s, io, &data)?;
            bound.issue(&copy)?;
            if bound.cluster.physical {
                data.copy_within(copy.src..copy.src + copy.bytes, copy.dst);
            }
            let got = bound.read(s, io)?;
            if got != data {
                let byte = data.iter().zip(&got).position(|(a, b)| a != b);
                return Err(format!("network eDMA generation {seq} mismatch at {byte:?}").into());
            }
        }
        let pulses = bound.pulses;
        bound.close(s)?;
        println!(
            "Network eDMA checked {count} local requests, {pulses} copies per rank, exact HBM including guards"
        );
        Ok(())
    }
}

// Keep qualification and arbitrary byte exchanges on the same publication,
// all-rank retirement and scheduler handoff path.
struct Bound {
    cluster: Cluster,
    sync: Resources,
    group: Group,
    owner: n::Owner,
    generation: u32,
    pulses: u32,
}

impl Bound {
    fn producer(&self) -> Role {
        PRODUCERS[self.generation as usize % PRODUCERS.len()]
    }

    fn load(&self, s: &mut Session, io: &mut Transfers, data: &[u8]) -> Result<()> {
        verify(&self.sync, counters(self.pulses))?;
        io.upload(s, counters(self.pulses), data)?;
        if self.read(s, io)? != data {
            return Err("network eDMA input or poison changed".into());
        }
        Ok(())
    }

    fn read(&self, s: &mut Session, io: &mut Transfers) -> Result<Vec<u8>> {
        verify(&self.sync, counters(self.pulses))?;
        let got = io.read_twice(s, counters(self.pulses))?;
        verify(&self.sync, counters(self.pulses))?;
        Ok(got)
    }

    fn issue(&mut self, copy: &Copy) -> Result<()> {
        let role = self.producer();
        let seq = self
            .generation
            .checked_add(1)
            .ok_or("network generation overflow")?;
        let cluster = &mut self.cluster;
        let sync = &self.sync;
        for sch in &cluster.schedulers {
            sch.verify()?;
        }
        let scheduler = &mut cluster.schedulers[(role.arc() - 1) as usize];
        checked(self.group.select_scheduler(scheduler.owner))?;
        let requests = checked(self.group.stage(&copy.frame))?;
        if requests.len() != 3
            || requests
                .iter()
                .any(|r| r.record.seq != seq || r.record.kind != n::COPY)
        {
            return Err("network eDMA did not plan a three-rank copy".into());
        }
        verify(sync, counters(self.pulses))?;
        scheduler.issue(&copy.frame, sync, counters(self.pulses))?;
        let prepared = cluster.snapshots(sync, seq, false)?;
        let arms = checked(self.group.check_staged(&prepared))?;
        verify(sync, counters(self.pulses))?;
        if cluster.physical {
            retire::execute(&cluster.engines, sync, &prepared, &arms, seq)?;
            self.pulses += 1;
        } else if !arms.is_empty() {
            return Err("planning-only image requested a DMA".into());
        }
        let release = checked(
            self.group
                .check_release(&cluster.snapshots(sync, seq, false)?),
        )?;
        verify(sync, counters(self.pulses))?;
        if release != seq {
            return Err("release generation changed".into());
        }
        for e in &cluster.engines {
            e.release(release);
        }
        checked(self.group.finish(&cluster.snapshots(sync, seq, true)?))?;
        verify(sync, counters(self.pulses))?;
        self.generation = seq;
        Ok(())
    }

    fn close(self, s: &Session) -> Result<()> {
        for sch in &self.cluster.schedulers {
            sch.verify()?;
        }
        self.sync.clear_mixed(&s.dev.api, counters(self.pulses))
    }
}

mod exchange;
#[cfg(test)]
mod packets;
pub use exchange::ExchangeQueue;

#[cfg(test)]
mod tests {
    use super::super::c;
    use super::*;
    const BASE: u64 = 0x1001_6001_6000_0000;
    const SOB: u32 = 0xfc50_0800;
    const BYTES: u32 = 256 << 10;

    #[test]
    fn all_fixtures_have_exact_partition_and_no_port_access() {
        let grants = owners(BASE, BYTES, SOB, 9);
        for role in scheduler::ROLES {
            let cfg = scheduler::binding(role, 9, SOB);
            assert_eq!(cfg.up_ports | cfg.out_ports | cfg.streams | cfg.cg_limit, 0);
            for op in [
                &[4][..],
                &[3],
                &[1 << 12],
                &[1, SOB, g2cf_proto::network::sm2::SOB_ADD_ONE],
            ] {
                assert_eq!(c::Frame::decode(&cfg, op).unwrap().engines(), 0);
            }
            assert!(
                c::Frame::decode(&cfg, &[1, SOB + 8, g2cf_proto::network::sm2::SOB_ADD_ONE])
                    .is_err()
            );
            if !PRODUCERS.contains(&role) {
                assert!(Copy::new(&grants[0], role, 1).is_err());
                assert!(Group::new(cfg, &grants, None).is_err());
                continue;
            }
            for seq in 1..=18 {
                let t = Copy::new(&grants[0], role, seq).unwrap();
                let mut g = Group::new(cfg, &grants, Some(SOB + 8)).unwrap();
                let parts = g.stage(&t.frame).unwrap();
                assert_eq!(parts.len(), 3);
                assert_eq!(
                    parts.iter().map(|r| r.record.bytes as usize).sum::<usize>(),
                    t.bytes
                );
                for part in parts {
                    let off = u64::from(part.record.offset);
                    assert_eq!(part.record.context, 0);
                    assert_eq!(part.record.program[1], 0x8900_0000);
                    assert_eq!(part.record.program[2], (BASE + t.src as u64 + off) as u32);
                    assert_eq!(part.record.program[4], (BASE + t.dst as u64 + off) as u32);
                }
                let data = t.input(BYTES as usize, seq);
                assert!((0..t.bytes).all(|j| data[t.src + j] != data[t.dst + j]));
                assert!(g.select_scheduler(cfg).is_err());
            }
        }
    }
}
