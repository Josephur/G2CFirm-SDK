// SPDX-License-Identifier: MIT OR Apache-2.0
//! Whole-group admission and release for G2C1 schedulers and G2N1 engines.
//!
//! Every generation holds one immutable set of SCAL bindings. The host
//! previews the actual engine packets, including rank-specific scatter,
//! before allowing the scheduler to push any words. This is an offline
//! planning and evidence API. Its snapshots must come from an exclusive
//! transport. Accepting a NIC plan proves no remote delivery or RDMA.
mod exchange;
pub use exchange::{ExchangeError, LocalExchange};

use g2cf_proto::{
    collective::{Frame, Operation, Owner, Role},
    network::{self as net, CopyCtrl, CopyGuard, CopyLease, Fault, Kind, Record, Session},
};

type Result<T> = std::result::Result<T, Fault>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Request {
    pub arc: u32,
    pub record: Record,
    pub words: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Proof {
    pub lease: CopyLease,
    pub status: CopyCtrl,
    /// Full, independently sampled short SOB, no masking or truncation.
    pub raw: u32,
}

/// Two matching control reads bracket all other fields of a snapshot.
/// The heartbeat is the only allowed difference.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Snapshot {
    pub owner: net::Owner,
    pub before: net::Ctrl,
    pub after: net::Ctrl,
    pub record: Record,
    pub words: Vec<u32>,
    pub proof: Option<Proof>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Arm {
    pub arc: u32,
    pub generation: u32,
    pub program: [u32; 12],
    pub local_tail: Option<[u32; 4]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Ready,
    Pending,
    Checked,
    Released,
    Failed,
}

/// A peer group or one network eDMA cluster. Physical order is ascending
/// ARC number. Split PM/SM and slave groups have separate owners.
#[derive(Debug)]
pub struct Group {
    scheduler: Owner,
    mask: u32,
    dma: bool,
    engines: Vec<Session>,
    guards: Vec<Option<CopyGuard>>,
    requests: Vec<Request>,
    generation: u32,
    phase: Phase,
}

fn overlap(a: u32, n: u32, b: u32, m: u32) -> bool {
    n != 0 && m != 0 && a < b + 4 * m && b < a + 4 * n
}

impl Group {
    /// `proof_first` selects the physical copy workers. Its three exclusive
    /// counters must be disjoint from all logical SOBs and LBW writes.
    pub fn new(scheduler: Owner, members: &[net::Owner], proof_first: Option<u32>) -> Result<Self> {
        Self::build(scheduler, members, proof_first, false)
    }

    /// Require local QMAN engine-barrier markers and independent host
    /// WRCOMP checks on every worker. A mixed NCP1/NCP2 group is invalid.
    pub fn with_local_ack(scheduler: Owner, members: &[net::Owner], first: u32) -> Result<Self> {
        Self::build(scheduler, members, Some(first), true)
    }

    fn build(
        scheduler: Owner,
        members: &[net::Owner],
        proof_first: Option<u32>,
        local: bool,
    ) -> Result<Self> {
        let r = scheduler.validate().map_err(|_| Fault::Owner)?;
        let first = members.first().ok_or(Fault::Owner)?;
        let dma = first.role >= net::EDMA_PM;
        let want = if dma {
            match (scheduler.edma_groups, first.role) {
                (1 | 3, net::EDMA_PM) => 7,
                (2, net::EDMA_PM) => 3,
                (2, net::EDMA_SLAVE) => 4,
                _ => return Err(Fault::Owner),
            }
        } else {
            match (r, first.role) {
                (Role::UpRecv | Role::UpSend, net::NIC_UP) => scheduler.up_ports,
                (Role::OutRecv | Role::OutSend, net::NIC_OUT) => scheduler.out_ports,
                _ => return Err(Fault::Owner),
            }
        };
        if members.len() != want.count_ones() as usize || proof_first.is_some() && !dma {
            return Err(Fault::Owner);
        }
        let mut engines = Vec::with_capacity(members.len());
        let mut guards = Vec::with_capacity(members.len());
        let mut mask = 0;
        for (i, &a) in members.iter().enumerate() {
            a.validate().map_err(|_| Fault::Owner)?;
            let queues = if dma {
                if scheduler.edma_groups == 1 { 3 } else { 4 }
            } else {
                2
            };
            if a.cookie != scheduler.cookie
                || a.rank as usize != i
                || a.engines as usize != members.len()
                || !a.accepts_queue_count(queues)
                || a.pool() != first.pool()
                || a.pool_bytes != first.pool_bytes
                || a.comm != first.comm
                || a.sob_lbw != first.sob_lbw
                || a.sob_count != first.sob_count
                || a.queue_mask != first.queue_mask
                || (a.role >= net::EDMA_PM) != dma
                || i > 0 && a.arc <= members[i - 1].arc
            {
                return Err(Fault::Owner);
            }
            if !dma
                && (a.role != first.role
                    || a.up_ports != scheduler.up_ports
                    || a.out_ports != scheduler.out_ports
                    || a.role == net::NIC_OUT
                        && (a.peer != first.peer || i > 0 && members[i - 1].slot >= a.slot))
            {
                return Err(Fault::Route);
            }
            mask |= 1u32 << (a.arc - if dma { 38 } else { 45 });
            let guard = if let Some(proof) = proof_first {
                let guard = if local {
                    CopyGuard::new_local(&a, proof)?
                } else {
                    CopyGuard::new(&a, proof)?
                };
                if overlap(
                    proof,
                    net::COPY_PROOFS,
                    scheduler.sob_base,
                    scheduler.sob_count,
                ) {
                    return Err(Fault::Sob);
                }
                Some(guard)
            } else {
                None
            };
            guards.push(guard);
            engines.push(Session::new(a, net::STOCK)?);
        }
        if want == 0 || mask != want {
            return Err(Fault::Route);
        }
        Ok(Self {
            scheduler,
            mask,
            dma,
            engines,
            guards,
            requests: Vec::new(),
            generation: 0,
            phase: Phase::Ready,
        })
    }

    /// Model inputs, ordered by rank. No mutable session escapes.
    pub fn engines(&self) -> &[Session] {
        &self.engines
    }
    pub fn requests(&self) -> &[Request] {
        &self.requests
    }
    pub fn proof(&self, i: usize) -> Option<&CopyLease> {
        self.guards.get(i)?.as_ref().map(CopyGuard::lease)
    }

    /// Change only the scheduler driving a drained group. All physical
    /// grants and engine sequence numbers survive a producer handoff.
    /// The caller must keep the previous scheduler quiescent.
    pub fn select_scheduler(&mut self, next: Owner) -> Result<()> {
        if self.phase != Phase::Ready {
            return Err(Fault::Sequence);
        }
        if next.cookie != self.scheduler.cookie
            || next.sob_base != self.scheduler.sob_base
            || next.sob_count != self.scheduler.sob_count
            || next.mode != self.scheduler.mode
            || self.dma && next.edma_groups != self.scheduler.edma_groups
        {
            return Err(Fault::Owner);
        }
        // Reapply the complete topology and role checks for the new
        // producer. No changes to the retained sessions or copy guards.
        let grants = self.engines.iter().map(|s| *s.owner()).collect::<Vec<_>>();
        let proof = self.proof(0).map(|lease| lease.first);
        let local = self
            .guards
            .first()
            .and_then(Option::as_ref)
            .is_some_and(CopyGuard::local_ack);
        let _ = Self::build(next, &grants, proof, local)?;
        self.scheduler = next;
        Ok(())
    }

    /// No mutation on input error, including a bad final endpoint.
    pub fn stage(&mut self, words: &[u32]) -> Result<&[Request]> {
        if self.phase != Phase::Ready {
            return Err(Fault::Sequence);
        }
        let generation = self.generation.checked_add(1).ok_or(Fault::Sequence)?;
        let frame = Frame::decode(&self.scheduler, words).map_err(|_| Fault::Packet)?;
        let queue = frame.queue().ok_or(Fault::Route)?;
        if self.dma != (frame.operation() == Operation::Edma) || frame.engines() != self.mask {
            return Err(Fault::Route);
        }
        let mut pending = Vec::with_capacity(self.engines.len());
        let mut slots = [0u32; 8];
        let mut sub = [0u32; 8];
        for (s, guard) in self.engines.iter().zip(&self.guards) {
            let a = s.owner();
            let mut buf = [0; net::MAX_WORDS];
            let idx = a.arc - if self.dma { 38 } else { 45 };
            let p = frame.endpoint(idx, &mut buf).map_err(|_| Fault::Packet)?;
            let record = s.preview(generation, queue, p.words())?;
            if let Some(g) = guard {
                if record.kind == net::COPY && g.pulses() >= net::MAX_PULSES {
                    return Err(Fault::Sob);
                }
            }
            // Validate logical port assignment as a bijection within each
            // peer. Individual per-rank validation cannot see duplicates.
            if p.kind() == Kind::Global && a.role == net::NIC_UP {
                let start = (p.words()[0] >> 14) & 31;
                let entry = p.words()[2 + (a.slot - start) as usize];
                let n = entry >> 12;
                let bit = 1 << ((entry >> 9) & 7);
                let k = a.peer as usize;
                if slots[k] != 0 && slots[k] != n || sub[k] & bit != 0 {
                    return Err(Fault::Route);
                }
                slots[k] = n;
                sub[k] |= bit;
            }
            pending.push(Request {
                arc: a.arc,
                record,
                words: p.words().to_vec(),
            });
        }
        if slots
            .into_iter()
            .zip(sub)
            .any(|(n, bits)| bits != (1 << n) - 1)
        {
            return Err(Fault::Route);
        }
        if self.dma {
            check_dma(&pending)?
        } else {
            check_peers(&pending, &self.engines)?
        }
        // Everything above is read-only. Any divergence from that preview
        // is internal corruption and permanently quarantines this group.
        self.phase = Phase::Failed;
        for (s, t) in self.engines.iter_mut().zip(&pending) {
            if s.stage(generation, queue, &t.words)? != t.record {
                return Err(Fault::Sequence);
            }
        }
        self.requests = pending;
        self.phase = Phase::Pending;
        Ok(&self.requests)
    }

    fn prepared(&self, obs: &[Snapshot]) -> Result<()> {
        if obs.len() != self.engines.len() {
            return Err(Fault::Owner);
        }
        for (i, o) in obs.iter().enumerate() {
            let a = self.engines[i].owner();
            let t = &self.requests[i];
            let c = o.after;
            let good = match &self.guards[i] {
                Some(g) if g.local_ack() => c.local_prepared(a, net::STOCK, &t.record),
                Some(_) => c.copy_prepared(a, net::STOCK, &t.record),
                None => c.prepared(a, net::STOCK, &t.record),
            };
            if !good
                || !o.stable()
                || &o.owner != a
                || o.record != t.record
                || o.words != t.words
                || o.proof.is_some() != self.guards[i].is_some()
            {
                return Err(Fault::Sequence);
            }
        }
        Ok(())
    }

    /// Only after all ranks pass may the owner publish the returned arm
    /// generations. Empty output means this command has no DMA side effects.
    pub fn check_staged(&mut self, obs: &[Snapshot]) -> Result<Vec<Arm>> {
        if self.phase != Phase::Pending {
            return Err(Fault::Sequence);
        }
        self.prepared(obs)?;
        let mut arms = Vec::new();
        for (i, o) in obs.iter().enumerate() {
            if let (Some(g), Some(p)) = (&self.guards[i], o.proof) {
                let s = &self.engines[i];
                if o.record.kind == net::COPY {
                    let generation = g.verify_arm(s, &p.lease, &p.status, p.raw)?;
                    arms.push(Arm {
                        arc: o.owner.arc,
                        generation,
                        program: g.program(s)?,
                        local_tail: g.local_ack().then(|| g.local_tail(s)).transpose()?,
                    });
                } else {
                    g.verify_ready(&p.lease, &p.status, p.raw)?;
                }
            }
        }
        self.phase = Phase::Checked;
        Ok(arms)
    }

    /// After any physical copies retire, verify the complete Fanout before
    /// allowing even one release. A planning image produces no data receipt.
    pub fn check_release(&mut self, obs: &[Snapshot]) -> Result<u32> {
        if self.phase != Phase::Checked {
            return Err(Fault::Sequence);
        }
        self.prepared(obs)?;
        for (i, o) in obs.iter().enumerate() {
            if let (Some(g), Some(p)) = (&self.guards[i], o.proof) {
                g.verify_release(&self.engines[i], &p.lease, &p.status, p.raw)?;
            }
        }
        self.phase = Phase::Failed;
        for (i, o) in obs.iter().enumerate() {
            let s = &mut self.engines[i];
            if let (Some(g), Some(p)) = (&mut self.guards[i], o.proof) {
                g.commit_release(s, &p.lease, &p.status, p.raw)?;
            }
            s.release(&o.record, &o.words)?;
        }
        self.generation += 1;
        self.phase = Phase::Released;
        Ok(self.generation)
    }

    /// Two READY snapshots after the release doorbell. Verify the separate
    /// raw proof again before reusing the slot or changing host data.
    pub fn finish(&mut self, obs: &[Snapshot]) -> Result<()> {
        if self.phase != Phase::Released || obs.len() != self.engines.len() {
            return Err(Fault::Sequence);
        }
        for (i, o) in obs.iter().enumerate() {
            let a = self.engines[i].owner();
            if !o.stable() || &o.owner != a {
                return Err(Fault::Owner);
            }
            match (&self.guards[i], o.proof) {
                (Some(g), Some(p)) => {
                    let ready = if g.local_ack() {
                        o.after.local_ready(a, net::STOCK, self.generation)
                    } else {
                        o.after.copy_ready(a, net::STOCK, self.generation)
                    };
                    if !ready {
                        return Err(Fault::Sequence);
                    }
                    g.verify_ready(&p.lease, &p.status, p.raw)?;
                }
                (None, None) if o.after.ready(a, net::STOCK, self.generation) => {}
                _ => return Err(Fault::Sequence),
            }
        }
        self.requests.clear();
        self.phase = Phase::Ready;
        Ok(())
    }
}

impl Snapshot {
    fn stable(&self) -> bool {
        self.after
            == net::Ctrl {
                heartbeat: self.after.heartbeat,
                ..self.before
            }
    }
}

// The engines validate their own shares. Independently require a complete,
// gap-free partition with a single source and destination at group scope.
fn check_dma(parts: &[Request]) -> Result<()> {
    let first = &parts[0];
    let mut offset = 0;
    let r = first.record;
    let src = |p: &Record| u64::from(p.program[2]) | u64::from(p.program[3]) << 32;
    for t in parts {
        let v = t.record;
        if t.words != first.words
            || v.kind != r.kind
            || v.sob_lbw != r.sob_lbw
            || v.total != r.total
            || v.offset != offset
            || v.address() != r.address() + u64::from(offset)
            || src(&v)
                != src(&r)
                    + if r.kind == net::COPY {
                        u64::from(offset)
                    } else {
                        0
                    }
        {
            return Err(Fault::Span);
        }
        offset = offset.checked_add(v.bytes).ok_or(Fault::Span)?;
    }
    if offset != r.total {
        return Err(Fault::Span);
    }
    Ok(())
}

// A credit NOP can stand for an entirely inactive peer. Dropping just one
// of a peer's data slices would silently truncate its transfer. A receive
// must also be disjoint from every other peer's destination.
fn check_peers(requests: &[Request], engines: &[Session]) -> Result<()> {
    let mut writes = Vec::new();
    for (i, s) in engines.iter().enumerate() {
        let peer = s.owner().peer;
        if engines[..i].iter().any(|x| x.owner().peer == peer) {
            continue;
        }
        let mut slices = engines
            .iter()
            .zip(requests)
            .filter(|(x, _)| x.owner().peer == peer)
            .map(|(_, x)| x.record)
            .collect::<Vec<_>>();
        if slices
            .iter()
            .all(|r| matches!(r.kind, net::CREDIT | net::CONTEXT))
        {
            continue;
        }
        slices.sort_unstable_by_key(|r| r.sub_nic);
        let f = slices[0];
        let start = f.address();
        let end = start.checked_add(u64::from(f.total)).ok_or(Fault::Span)?;
        if f.kind == net::RECEIVE {
            if writes.iter().any(|&(a, b)| a < end && start < b) {
                return Err(Fault::Span);
            }
            writes.push((start, end));
        }
        let mut used = 0;
        for (index, r) in slices.iter().enumerate() {
            if r.sub_nic != index as u32
                || r.total != f.total
                || r.context != f.context
                || r.peer != peer
                || r.flags != f.flags
                || r.queue != f.queue
                || r.sob_lbw != f.sob_lbw
            {
                return Err(Fault::Route);
            }
            if r.kind == net::IDLE_PORT
                && index > 0
                && r.bytes == 0
                && r.offset == 0
                && used == f.total
                && r.address() == start
            {
                continue;
            }
            if !matches!(r.kind, net::SEND | net::RECEIVE)
                || r.kind != f.kind
                || r.bytes == 0
                || r.offset != used
                || r.address() != start + u64::from(used)
            {
                return Err(Fault::Span);
            }
            used = used.checked_add(r.bytes).ok_or(Fault::Span)?;
        }
        if used != f.total {
            return Err(Fault::Span);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
