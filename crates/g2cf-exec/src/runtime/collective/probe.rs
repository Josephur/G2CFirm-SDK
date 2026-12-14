// SPDX-License-Identifier: MIT OR Apache-2.0
//! NCP2 bind issues two MSG_LONGs before there is a data arm. Each rank
//! drains synchronously so a later bind failure cannot strand an earlier
//! write to SM2 or to a DCCM slot in the next context.
use super::{
    Device, Resources, Result, RoleMapping, checked,
    engine::initial,
    n,
    post::{self, Outcome},
    wire,
};
use std::cell::Cell;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Snapshot {
    ctrl: n::Ctrl,
    owner: n::Owner,
    lease: n::CopyLease,
    status: n::CopyCtrl,
    program: [u32; 8],
    marker: u32,
}

impl Snapshot {
    fn read(map: &RoleMapping) -> Self {
        let mut ctrl = wire::engine(map);
        ctrl.heartbeat = 0;
        Self {
            ctrl,
            owner: wire::owner(map),
            lease: wire::lease(map),
            status: wire::status(map),
            program: map.read(0x3e00),
            marker: map.read::<1>(n::LOCAL_SLOT)[0],
        }
    }
}

struct Probe {
    expected: Snapshot,
    before: [u32; 8],
    after: [u32; 8],
}

impl Probe {
    fn new(owner: n::Owner, g: &n::CopyGuard) -> Result<Self> {
        let i = owner.rank as usize;
        if i >= 3 || checked(n::CopyGuard::new_local(&owner, g.lease().first))?.lease() != g.lease()
        {
            return Err("probe identity".into());
        }
        let expected = Snapshot {
            ctrl: n::Ctrl {
                bind: owner.cookie,
                cookie: owner.cookie,
                state: n::READY,
                ..initial(owner.rank, true)
            },
            owner,
            lease: *g.lease(),
            status: n::CopyCtrl {
                proof: g.proof(),
                ..Default::default()
            },
            program: checked(g.local_probe())?,
            marker: 0,
        };
        if !expected.ctrl.local_ready(&owner, n::STOCK, 0) {
            return Err("probe control".into());
        }
        let mut before = [0; 8];
        before[2..2 + i].fill(1);
        let mut after = before;
        after[2 + i] = 1;
        Ok(Self {
            expected,
            before,
            after,
        })
    }

    fn confirm(&self, a: Snapshot, raw: [u32; 8], again: [u32; 8], b: Snapshot) -> Outcome {
        if a != b || raw != again {
            return Outcome::Unproven;
        }
        if a == self.expected && raw == self.after {
            return Outcome::Complete;
        }
        // bind_owner can refuse the owner or a dirty queue before setting
        // cookie, or reject copy_bind before publishing proof. A zero from
        // start_local_probe precedes ARC_CQ_CTL. After publication, sequence
        // and SOB faults cannot prove retirement.
        let mut refusal = self.expected;
        refusal.ctrl.state = n::FAULT;
        refusal.ctrl.fault = a.ctrl.fault;
        refusal.program = a.program;
        if a.ctrl.fault == n::Fault::Owner as u32 || a.ctrl.fault == n::Fault::Queue as u32 {
            if a.ctrl.cookie == 0 {
                refusal.ctrl.cookie = 0;
            } else if a.ctrl.fault != n::Fault::Owner as u32 {
                return Outcome::Unproven;
            }
            refusal.status = n::CopyCtrl::default();
        } else if a.ctrl.fault != n::Fault::Qman as u32 {
            return Outcome::Unproven;
        }
        if a == refusal && raw == self.before {
            Outcome::Refused
        } else {
            Outcome::Unproven
        }
    }
}

/// Own only the confirmed prefix of bind receipts. No copy may be armed
/// until this guard is cleared. The inner post guard settles first, also
/// on unwind, and only a complete proof adds a receipt to the prefix.
pub(super) struct Batch<'a> {
    dev: &'a Device,
    sync: &'a Resources,
    receipts: Cell<[u32; 8]>,
}

impl<'a> Batch<'a> {
    pub(super) fn new(dev: &'a Device, sync: &'a Resources) -> Self {
        Self {
            dev,
            sync,
            receipts: Cell::new([0; 8]),
        }
    }

    pub(super) fn confirmed(&self) -> [u32; 8] {
        self.receipts.get()
    }

    pub(super) fn clear(&self) -> Result<()> {
        let earned = self.receipts.replace([0; 8]);
        if earned == [0; 8] {
            return Ok(());
        }
        // clear_mixed compares every live lane to the earned prefix
        // before any write and checks the complete zero readback.
        self.sync.clear_mixed(&self.dev.api, earned)
    }
}

impl Drop for Batch<'_> {
    fn drop(&mut self) {
        let _ = self.clear();
    }
}

pub(super) fn bind(
    map: &RoleMapping,
    batch: &Batch<'_>,
    owner: n::Owner,
    g: &n::CopyGuard,
) -> Result<()> {
    let probe = Probe::new(owner, g)?;
    let sync = batch.sync;
    if batch.confirmed() != probe.before
        || sync.all_counters() != probe.before
        || wire::status(map) != n::CopyCtrl::default()
        || map.read::<1>(n::LOCAL_SLOT) != [0]
    {
        return Err("network eDMA prebind proof was not idle".into());
    }
    post::publish(
        "network eDMA bind",
        || map.publish(n::CTRL + 36, owner.cookie),
        || {
            let a = Snapshot::read(map);
            let raw = sync.all_counters();
            let again = sync.all_counters();
            let outcome = probe.confirm(a, raw, again, Snapshot::read(map));
            if outcome == Outcome::Complete {
                batch.receipts.set(probe.after);
            }
            outcome
        },
    )
    .map_err(|err| format!("{err}, ARC {} {:?}", owner.arc, Snapshot::read(map)).into())
}

#[cfg(test)]
mod tests {
    use super::super::group::owners;
    use super::*;

    #[test]
    fn bind_requires_the_whole_rank_prefix_and_local_receipt() {
        for owner in owners(0x1001_6001_6000_0000, 256 << 10, 0xfc50_0800, 9) {
            let g = n::CopyGuard::new_local(&owner, 0xfc50_0808).unwrap();
            let p = Probe::new(owner, &g).unwrap();
            let a = p.expected;
            let ok = |b| p.confirm(b, p.after, p.after, b);
            assert_eq!(ok(a), Outcome::Complete);
            for marker in [1, n::LOCAL_PROBE, u32::MAX] {
                let stale = Snapshot { marker, ..a };
                assert_eq!(ok(stale), Outcome::Unproven);
                assert_eq!(p.confirm(stale, p.after, p.after, a), Outcome::Unproven);
            }
            for i in 0..8 {
                let mut bad = p.after;
                bad[i] ^= 1;
                assert_eq!(p.confirm(a, bad, p.after, a), Outcome::Unproven);
                assert_eq!(p.confirm(a, bad, bad, a), Outcome::Unproven);
                let mut broken = a;
                broken.program[i] ^= 1;
                assert_eq!(ok(broken), Outcome::Unproven);
            }
            let mut b = a;
            b.ctrl.state = n::FAULT;
            for id in 1..=12 {
                b.ctrl.fault = id;
                let proof = p.confirm(b, p.before, p.before, b);
                assert_eq!(proof == Outcome::Refused, id == n::Fault::Qman as u32);
                assert_eq!(ok(b), Outcome::Unproven);
            }
            b.ctrl.ecr = 1;
            assert_eq!(p.confirm(b, p.before, p.before, b), Outcome::Unproven);
            b.ctrl.ecr = 0;
            b.ctrl.cookie = 0;
            b.status = n::CopyCtrl::default();
            for id in 1..=12 {
                b.ctrl.fault = id;
                assert_eq!(
                    p.confirm(b, p.before, p.before, b) == Outcome::Refused,
                    matches!(id, 3 | 9)
                );
                assert_eq!(p.confirm(b, p.before, p.before, a), Outcome::Unproven);
            }
        }
    }
}
