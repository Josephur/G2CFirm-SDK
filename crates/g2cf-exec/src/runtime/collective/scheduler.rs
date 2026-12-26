// SPDX-License-Identifier: MIT OR Apache-2.0
//! Local mailbox producer. No ports, QP, completion groups or streams
//! are granted to the replacement schedulers in the stock-NIC profiles.
use super::{
    Device, Resources, Result, RoleMapping, c, checked, open, poll,
    post::{self, Outcome},
    wire,
};
use c::Role;

pub(super) const ROLES: [Role; 5] = [
    Role::OutRecv,
    Role::OutSend,
    Role::UpRecv,
    Role::GarbageReduction,
    Role::UpSend,
];

pub(super) fn binding(role: Role, cookie: u32, sob_base: u32) -> c::Owner {
    c::Owner {
        cookie,
        role: role as u32,
        mode: c::MAIL,
        edma_groups: u32::from(role.caps() & c::CAP_EDMA != 0),
        sob_base,
        sob_count: 2,
        ..Default::default()
    }
}

pub(super) struct Scheduler {
    map: RoleMapping,
    last: c::Ctrl,
    pub(super) owner: c::Owner,
}

fn expected(role: Role) -> c::Ctrl {
    c::Ctrl {
        magic: c::MAGIC,
        abi: c::ABI,
        caps: role.caps(),
        role: role as u32,
        arc: role.arc(),
        config_bytes: 1292,
        state: c::UNBOUND,
        ..Default::default()
    }
}

fn exact(mut ctrl: c::Ctrl, expected: c::Ctrl) -> bool {
    ctrl.heartbeat = expected.heartbeat;
    ctrl == expected
}

impl Scheduler {
    pub(super) fn discover(dev: &Device, role: Role) -> Result<Self> {
        let map = open(dev, role.arc())?;
        let last = expected(role);
        let ctrl = poll(|| wire::scheduler(&map), |s| s.magic != 0 || s.fault != 0)?;
        if !exact(ctrl, last) || !exact(wire::scheduler(&map), last) {
            return Err(format!("unexpected {role:?} scheduler boot {ctrl:x?}").into());
        }
        Ok(Self {
            map,
            last,
            owner: c::Owner::default(),
        })
    }

    pub(super) fn bind(&mut self, owner: c::Owner) -> Result<()> {
        let words = checked(owner.encode())?;
        if self.owner.cookie != 0
            || owner.role != self.last.role
            || owner.mode != c::MAIL
            || owner.up_ports | owner.out_ports != 0
            || !exact(wire::scheduler(&self.map), self.last)
        {
            return Err("scheduler binding mismatch".into());
        }
        self.map.write(c::OWNER, &words);
        self.map.write(c::CTRL + 32, &[owner.mode]);
        self.last.mode = owner.mode;
        self.owner = owner;
        self.verify()?;
        self.map.publish(c::CTRL + 36, owner.cookie);
        self.last.bind = owner.cookie;
        self.last.cookie = owner.cookie;
        self.last.state = c::READY;
        poll(
            || wire::scheduler(&self.map),
            |s| s.state != c::UNBOUND || s.fault != 0,
        )?;
        self.verify()
    }

    pub(super) fn verify(&self) -> Result<()> {
        let a = wire::scheduler(&self.map);
        let words = self.map.read::<32>(c::OWNER);
        let b = wire::scheduler(&self.map);
        if !exact(a, self.last) || !exact(b, self.last) || words != checked(self.owner.encode())? {
            return Err(
                format!("scheduler mismatch {a:x?} {b:x?} expected {:x?}", self.last).into(),
            );
        }
        Ok(())
    }

    pub(super) fn issue(
        &mut self,
        words: &[u32],
        sync: &Resources,
        before: [u32; 8],
    ) -> Result<()> {
        let frame = checked(c::Frame::decode(&self.owner, words))?;
        let mut after = before;
        match frame.operation() {
            c::Operation::Write
                if words
                    == [1, self.owner.sob_base, g2cf_proto::network::sm2::SOB_ADD_ONE]
                    && before[0] < g2cf_proto::network::sm2::SOB_MAX_VAL =>
            {
                after[0] += 1
            }
            c::Operation::Nop
            | c::Operation::Increment
            | c::Operation::Wait
            | c::Operation::Edma => (),
            _ => return Err("unsupported local mailbox effect".into()),
        }
        if sync.all_counters() != before {
            return Err("collective counters changed before command".into());
        }
        let packet = frame.mailbox();
        let n = words.len() as u32;
        let seq = self.last.seq.checked_add(1).ok_or("scheduler generation")?;
        let pushed = self
            .last
            .pushed
            .checked_add(frame.engines().count_ones())
            .ok_or("recipient count")?;
        self.verify()?;
        self.map.write(c::PACKET, &packet);
        self.map.write(c::CTRL + 44, &[n]);
        self.last.words = n;
        if self.map.read::<64>(c::PACKET) != packet {
            return Err("mailbox packet readback mismatch".into());
        }
        self.verify()?;
        let next = c::Ctrl {
            seq,
            ack: seq,
            header: words[0],
            consumed: seq,
            pushed,
            ..self.last
        };
        // col_endpoint checks every target before writing the first queue
        // word. Only COL_BAD_TARGET on that exact generation proves refusal.
        let refused = c::Ctrl {
            seq,
            header: words[0],
            state: c::FAULT,
            fault: 7,
            ..self.last
        };
        post::publish(
            "collective mailbox",
            || self.map.publish(c::CTRL + 24, seq),
            || {
                let a = wire::scheduler(&self.map);
                if a.ack != seq && a.fault == 0 {
                    return Outcome::Unproven;
                }
                let raw = sync.all_counters();
                let b = wire::scheduler(&self.map);
                if exact(a, next) && exact(b, next) && raw == after {
                    Outcome::Complete
                } else if frame.operation() == c::Operation::Edma
                    && exact(a, refused)
                    && exact(b, refused)
                    && raw == before
                {
                    Outcome::Refused
                } else {
                    Outcome::Unproven
                }
            },
        )?;
        self.last = next;
        self.verify()?;
        if !self.last.accepted(&self.owner, seq) || self.map.read::<64>(c::PACKET) != packet {
            return Err("bad scheduler receipt or mutated packet".into());
        }
        Ok(())
    }
}
