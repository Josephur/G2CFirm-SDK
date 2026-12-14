// SPDX-License-Identifier: MIT OR Apache-2.0
//! The three network eDMAs accept only the scheduler's queue packets.
//! Host release and optional physical execution are distinct operations.
use super::{Device, Resources, Result, RoleMapping, checked, n, open, poll, wire};
use crate::collective::{Proof, Snapshot};

pub(super) struct Engine {
    pub(super) map: RoleMapping,
    pub(super) owner: n::Owner,
    pub(super) lease: Option<n::CopyLease>,
    pub(super) index: usize,
    credits: Option<n::CopyCredits>,
}

pub(super) fn initial(rank: u32, copy: bool) -> n::Ctrl {
    let role = n::EDMA_PM + rank;
    n::Ctrl {
        magic: n::MAGIC,
        abi: n::ABI,
        caps: n::caps(role)
            | if copy {
                n::CAP_COPY | n::CAP_LOCAL_ACK
            } else {
                0
            },
        state: n::UNBOUND,
        arc: 38 + rank,
        role,
        rank,
        engines: 3,
        ..Default::default()
    }
}

impl Engine {
    pub(super) fn discover(dev: &Device, index: usize, copy: bool) -> Result<Self> {
        let mut want = initial(index as u32, copy);
        let map = open(dev, want.arc)?;
        let mut first = poll(|| wire::engine(&map), |s| s.magic != 0 || s.fault != 0)?;
        let second = wire::engine(&map);
        want.heartbeat = second.heartbeat;
        first.heartbeat = second.heartbeat;
        if first != want || second != want {
            return Err(format!("unexpected network eDMA boot {first:x?} {second:x?}").into());
        }
        let credits = if copy {
            let table = wire::credits(&map);
            if table.count != 3
                || table.reserved != [0; 2]
                || table != wire::credits(&map)
                || wire::status(&map) != n::CopyCtrl::default()
            {
                return Err(format!(
                    "network eDMA credit or proof boot mismatch {index} {table:x?}"
                )
                .into());
            }
            Some(table)
        } else {
            None
        };
        Ok(Self {
            map,
            index,
            credits,
            owner: n::Owner::default(),
            lease: None,
        })
    }

    pub(super) fn bind(
        &mut self,
        probes: &super::probe::Batch<'_>,
        owner: n::Owner,
        grant: Option<&n::CopyLease>,
    ) -> Result<()> {
        checked(owner.validate())?;
        if owner.arc != 38 + self.index as u32
            || owner.rank as usize != self.index
            || owner.queue_mask != 7
            || owner.engines != 3
            || self.owner.cookie != 0
            || grant.is_some() != self.credits.is_some()
        {
            return Err("network eDMA binding mismatch".into());
        }
        let guard = if let (Some(lease), Some(table)) = (grant, self.credits) {
            let g = checked(n::CopyGuard::new_local(&owner, lease.first))?;
            checked(g.verify_credit_pairs(table.count, &table.starts))?;
            if g.lease() != lease || wire::credits(&self.map) != table {
                return Err("network eDMA credit or lease mismatch".into());
            }
            self.map.write(n::COPY_LEASE, &wire::lease_words(*lease));
            if wire::lease(&self.map) != *lease {
                return Err("network eDMA proof lease readback".into());
            }
            Some(g)
        } else {
            None
        };
        self.map.write(n::OWNER, &wire::owner_words(owner));
        let mut ctrl = wire::engine(&self.map);
        ctrl.heartbeat = 0;
        if wire::owner(&self.map) != owner || ctrl != initial(owner.rank, guard.is_some()) {
            return Err("network eDMA prebind changed".into());
        }
        if let Some(g) = &guard {
            super::probe::bind(&self.map, probes, owner, g)?;
        } else {
            self.map.publish(n::CTRL + 36, owner.cookie);
            poll(
                || wire::engine(&self.map),
                |s| s.state != n::UNBOUND || s.fault != 0,
            )?;
        }
        let before = wire::engine(&self.map);
        let expected = wire::owner(&self.map);
        if let Some(g) = &guard {
            let status = wire::status(&self.map);
            if before.fault != 0 || before.ecr != 0 {
                return Err(format!(
                    "network eDMA ARC {} pre-issue fault {} ecr={:x} efa={:x} proof={status:x?}",
                    owner.arc, before.fault, before.ecr, before.efa
                )
                .into());
            }
            // No data arm occurs during bind. The host separately checks
            // all three probe increments before a single clear to zero.
            if wire::lease(&self.map) != *g.lease()
                || status
                    != (n::CopyCtrl {
                        proof: g.proof(),
                        ..Default::default()
                    })
                || self.map.read::<8>(0x3e00) != checked(g.local_probe())?
            {
                return Err("network eDMA local proof or binding changed".into());
            }
        }
        let after = wire::engine(&self.map);
        let ready = |s: n::Ctrl| {
            if guard.is_some() {
                s.local_ready(&owner, n::STOCK, 0)
            } else {
                s.ready(&owner, n::STOCK, 0)
            }
        };
        if !ready(before) || !ready(after) || expected != owner {
            return Err(format!("network eDMA failed bind {before:x?} {after:x?}").into());
        }
        self.owner = owner;
        self.lease = grant.copied();
        Ok(())
    }

    pub(super) fn snapshot(&self, sync: &Resources, seq: u32, released: bool) -> Result<Snapshot> {
        let map = &self.map;
        let before = poll(
            || wire::engine(map),
            |s| {
                s.fault != 0
                    || s.state == n::FAULT
                    || if released {
                        s.state == n::READY && s.ack == seq
                    } else {
                        s.state == n::STAGED && s.staged == seq
                    }
            },
        )?;
        if before.state == n::FAULT || before.fault != 0 {
            return Err(format!("network eDMA fault {before:x?}").into());
        }
        let owner = wire::owner(map);
        let record = wire::record(map);
        let packet = map.read::<63>(n::PACKET);
        let words = packet
            .get(..record.words as usize)
            .ok_or("network eDMA packet size")?
            .to_vec();
        let proof = if let Some(table) = self.credits {
            if wire::credits(map) != table {
                return Err("credit table changed".into());
            }
            Some(Proof {
                lease: wire::lease(map),
                status: wire::status(map),
                raw: sync.all_counters()[2 + self.index],
            })
        } else {
            None
        };
        let after = wire::engine(map);
        Ok(Snapshot {
            owner,
            before,
            after,
            record,
            words,
            proof,
        })
    }

    pub(super) fn release(&self, seq: u32) {
        self.map.publish(n::CTRL + 48, seq);
    }
}
