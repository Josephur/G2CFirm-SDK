//! Optional single-flight eDMA guard. The lease, public progress record
//! and independent raw short-SOB read must be stable for the whole check.
//! The group owner must exclude other writers and compare every recipient's
//! complete packet, record and control before arming or releasing any rank.

use super::{ABI, COPY, EDMA_PM, EDMA_SLAVE, Fault, Owner, Record, Session, is_sob};

pub const CAP_COPY: u32 = 0x10;
pub const CAP_LOCAL_ACK: u32 = 0x20;
pub const COPY_MAGIC: u32 = 0x3150_434e; // NCP1
pub const LOCAL_MAGIC: u32 = 0x3250_434e; // NCP2
pub const LOCAL_SLOT: u32 = 0x3e40;
pub const LOCAL_PROBE: u32 = 0x324b_4341;
pub const COPY_CTRL: u32 = 0x3080;
pub const COPY_CREDITS: u32 = 0x30c0;
pub const COPY_LEASE: u32 = 0x3180;
pub const COPY_PROOFS: u32 = 3;
pub const MAX_PULSES: u32 = 32767;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Default)]
#[repr(C)]
pub struct CopyLease {
    pub magic: u32,
    pub abi: u32,
    pub cookie: u32,
    /// First LBW low word of three consecutive, exclusively held short SOBs.
    pub first: u32,
    pub reserved: [u32; 12],
}

impl CopyLease {
    pub fn new(owner: &Owner, first: u32) -> Result<Self, Fault> {
        owner.validate().map_err(|_| Fault::Owner)?;
        if !(EDMA_PM..=EDMA_SLAVE).contains(&owner.role) {
            return Err(Fault::Owner);
        }
        if (owner.pool_lo | owner.pool_bytes) & 127 != 0 {
            return Err(Fault::Span);
        }
        if !is_sob(first)
            || !(0..COPY_PROOFS).all(|i| {
                let addr = first + i * 4;
                is_sob(addr) && !owner.contains_sob(addr)
            })
        {
            return Err(Fault::Sob);
        }
        Ok(Self {
            magic: COPY_MAGIC,
            abi: ABI,
            cookie: owner.cookie,
            first,
            reserved: [0; 12],
        })
    }
}

/// The client writes only `arm`. ARC publishes `complete` last, after
/// checking its receipt (SOB on NCP1, engine-barrier marker on NCP2).
/// Both versions require the independent host SOB read on every release.
/// `pulses` counts copies, excluding the NCP2 bind probe.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Default)]
#[repr(C)]
pub struct CopyCtrl {
    pub arm: u32,
    pub issued: u32,
    pub observed: u32,
    pub complete: u32,
    pub proof: u32,
    pub pulses: u32,
    pub reserved: [u32; 10],
}

/// Read-only boot snapshot of physical queue count and SCAL credit pairs.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Default)]
#[repr(C)]
pub struct CopyCredits {
    pub count: u32,
    pub starts: [u32; 5],
    pub reserved: [u32; 2],
}

const _: () = {
    use core::mem::{offset_of, size_of};
    assert!(size_of::<CopyLease>() == 64 && size_of::<CopyCtrl>() == 64);
    assert!(size_of::<CopyCredits>() == 32 && offset_of!(CopyCredits, starts) == 4);
    assert!(offset_of!(CopyLease, first) == 12 && offset_of!(CopyCtrl, arm) == 0);
    assert!(offset_of!(CopyCtrl, complete) == 12 && offset_of!(CopyCtrl, pulses) == 20);
};

/// Shadow of one boot's immutable domain and last verified completion.
/// No counter reset or modular arithmetic. A failed physical submission
/// requires quarantining the owner until a separate drain is proven.
#[derive(Debug)]
pub struct CopyGuard {
    owner: Owner,
    lease: CopyLease,
    released: u32,
    complete: u32,
    pulses: u32,
}

impl CopyGuard {
    pub fn new(owner: &Owner, first: u32) -> Result<Self, Fault> {
        Ok(Self {
            owner: *owner,
            lease: CopyLease::new(owner, first)?,
            released: 0,
            complete: 0,
            pulses: 0,
        })
    }

    pub fn lease(&self) -> &CopyLease {
        &self.lease
    }

    /// Authorize a data-free pair of QMAN messages at bind. After all
    /// three physical counters have been independently checked at one,
    /// the exclusive host clears them and verifies zero before any arm.
    pub fn new_local(owner: &Owner, first: u32) -> Result<Self, Fault> {
        let mut guard = Self::new(owner, first)?;
        guard.lease.magic = LOCAL_MAGIC;
        Ok(guard)
    }

    pub fn local_ack(&self) -> bool {
        self.lease.magic == LOCAL_MAGIC
    }

    /// Expected bind-time messages. Neither message can access a payload.
    pub fn local_probe(&self) -> Result<[u32; 8], Fault> {
        if !self.local_ack() || self.pulses != 0 || self.released != 0 {
            return Err(Fault::Sequence);
        }
        let mut q = [0; 8];
        q[..4].copy_from_slice(&[
            super::sm2::SOB_ADD_ONE,
            0xa300_0000,
            self.proof(),
            0x1000_007f,
        ]);
        q[4..].copy_from_slice(&local_marker(LOCAL_PROBE));
        Ok(q)
    }

    /// NCP2 appends an engine-barrier marker to the WRCOMP transfer.
    /// Its destination is a private DCCM slot in the issuing QMAN.
    pub fn local_tail(&self, session: &Session) -> Result<[u32; 4], Fault> {
        if !self.local_ack() || self.command(session)?.kind != COPY {
            return Err(Fault::Unsupported);
        }
        Ok(local_marker(self.pulses + 1))
    }

    /// Physical ordinal remains unique even when the slave's group rank is zero.
    pub fn proof(&self) -> u32 {
        self.lease.first + 4 * (self.owner.role - EDMA_PM)
    }

    pub fn pulses(&self) -> u32 {
        self.pulses
    }

    /// Check the five physical `engine_config_t.eng_resp_config` entries,
    /// including queues excluded from this owner's mask, before binding.
    /// Each active global SOB ID reserves two consecutive short counters.
    /// The allocator must also exclude other groups' and clients' leases.
    pub fn verify_credit_pairs(&self, queue_count: u32, starts: &[u32; 5]) -> Result<(), Fault> {
        if !self.owner.accepts_queue_count(queue_count) {
            return Err(Fault::Queue);
        }
        let proof = (self.lease.first >> 8 & 0x6000) | (self.lease.first >> 2 & 8191);
        for (q, &id) in starts.iter().enumerate() {
            let active = if queue_count == 3 { q < 3 } else { q > 0 };
            if !active {
                if id != 0 {
                    return Err(Fault::Queue);
                }
            } else if id >= 32768
                || id & 8191 == 8191
                || (id < proof + COPY_PROOFS && proof <= id + 1)
            {
                return Err(Fault::Sob);
            }
        }
        Ok(())
    }

    fn verify(
        &self,
        lease: &CopyLease,
        status: &CopyCtrl,
        raw: u32,
        complete: u32,
        pulses: u32,
    ) -> Result<(), Fault> {
        if lease != &self.lease || status.proof != self.proof() || status.reserved != [0; 10] {
            return Err(Fault::Owner);
        }
        if status.arm != complete || status.issued != complete || status.complete != complete {
            return Err(Fault::Sequence);
        }
        if pulses > MAX_PULSES
            || raw != pulses
            || status.observed != pulses
            || status.pulses != pulses
        {
            return Err(Fault::Sob);
        }
        Ok(())
    }

    pub fn verify_ready(
        &self,
        lease: &CopyLease,
        status: &CopyCtrl,
        raw: u32,
    ) -> Result<(), Fault> {
        self.verify(lease, status, raw, self.complete, self.pulses)
    }

    fn command<'a>(&self, session: &'a Session) -> Result<&'a Record, Fault> {
        if session.owner() != &self.owner {
            return Err(Fault::Owner);
        }
        if session.ack() != self.released {
            return Err(Fault::Sequence);
        }
        let (r, _) = session.pending().ok_or(Fault::Sequence)?;
        if r.kind == COPY && self.pulses >= MAX_PULSES {
            return Err(Fault::Sob);
        }
        Ok(r)
    }

    /// Returns the one arm sequence to publish after checking the entire fanout.
    pub fn verify_arm(
        &self,
        session: &Session,
        lease: &CopyLease,
        status: &CopyCtrl,
        raw: u32,
    ) -> Result<u32, Fault> {
        let r = self.command(session)?;
        if r.kind != COPY {
            return Err(Fault::Unsupported);
        }
        self.verify_ready(lease, status, raw)?;
        Ok(r.seq)
    }

    /// Reconstruct the private 48-byte WRCOMP prefix of a validated copy.
    /// NCP2 additionally requires [`Self::local_tail`].
    pub fn program(&self, session: &Session) -> Result<[u32; 12], Fault> {
        let r = self.command(session)?;
        if r.kind != COPY {
            return Err(Fault::Unsupported);
        }
        let mut q = [0u32; 12];
        q[..6].copy_from_slice(&[
            0x1000_007f,
            0x81b8_bc00,
            self.proof(),
            0x81b8_c000,
            super::sm2::SOB_ADD_ONE,
            0x81b8_c400,
        ]);
        q[6..].copy_from_slice(&r.program);
        q[7] |= 1;
        Ok(q)
    }

    /// `raw` is a separate, full-width read of the leased counter. A fetch
    /// CI, a public status field, or a masked low 15-bit count cannot stand in.
    pub fn verify_release(
        &self,
        session: &Session,
        lease: &CopyLease,
        status: &CopyCtrl,
        raw: u32,
    ) -> Result<(), Fault> {
        let r = self.command(session)?;
        if r.kind == COPY {
            self.verify(lease, status, raw, r.seq, self.pulses + 1)
        } else {
            self.verify_ready(lease, status, raw)
        }
    }

    /// After all checks pass on stable reads, commit each guard immediately
    /// before releasing the corresponding `Session`.
    pub fn commit_release(
        &mut self,
        session: &Session,
        lease: &CopyLease,
        status: &CopyCtrl,
        raw: u32,
    ) -> Result<(), Fault> {
        self.verify_release(session, lease, status, raw)?;
        let r = self.command(session)?;
        self.released = r.seq;
        if r.kind == COPY {
            self.complete = r.seq;
            self.pulses += 1;
        }
        Ok(())
    }
}

fn local_marker(value: u32) -> [u32; 4] {
    [value, 0xa300_0000, 0xfca0_0000 + LOCAL_SLOT, 0x1000_007f]
}
