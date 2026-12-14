// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use g2cf_proto::{
    collective::MAIL,
    network::command::{self, Command, Port},
};

const BASE: u64 = 0x1001_6000_ffff_f000;
const LOGICAL: u32 = 0xfc50_0800;
const PROOF: u32 = LOGICAL + 4 * 5;
fn owner(role: Role) -> Owner {
    Owner {
        cookie: 1111,
        role: role as u32,
        mode: MAIL,
        sob_base: LOGICAL,
        sob_count: 2,
        edma_groups: u32::from(role.caps() & g2cf_proto::collective::CAP_EDMA != 0),
        ..Default::default()
    }
}
fn dma() -> [net::Owner; 3] {
    core::array::from_fn(|i| net::Owner {
        cookie: 1111,
        role: net::EDMA_PM + i as u32,
        arc: 38 + i as u32,
        rank: i as u32,
        engines: 3,
        queue_mask: 7,
        pool_lo: BASE as u32,
        pool_hi: (BASE >> 32) as u32,
        pool_bytes: 16384,
        sob_lbw: LOGICAL,
        sob_count: 2,
        ..Default::default()
    })
}
fn copy(op: u32, group: u32) -> Vec<u32> {
    let mut w = vec![0x0020_0000 | group << 5 | op];
    w.extend(command::copy(BASE, BASE + 8192, 11 * 128, LOGICAL, 3).unwrap());
    w
}
fn snapshots(g: &Group) -> Vec<Snapshot> {
    g.requests
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let a = *g.engines[i].owner();
            let guard = g.guards[i].as_ref();
            let c = net::Ctrl {
                magic: net::MAGIC,
                abi: net::ABI,
                caps: net::caps(a.role)
                    | match guard {
                        Some(g) if g.local_ack() => net::CAP_COPY | net::CAP_LOCAL_ACK,
                        Some(_) => net::CAP_COPY,
                        None => 0,
                    },
                role: a.role,
                arc: a.arc,
                rank: a.rank,
                engines: a.engines,
                state: net::STAGED,
                bind: a.cookie,
                cookie: a.cookie,
                staged: t.record.seq,
                release: t.record.seq - 1,
                ack: t.record.seq - 1,
                ..Default::default()
            };
            Snapshot {
                owner: a,
                before: c,
                after: net::Ctrl { heartbeat: 77, ..c },
                record: t.record,
                words: t.words.clone(),
                proof: guard.map(|x| Proof {
                    lease: *x.lease(),
                    status: CopyCtrl {
                        proof: x.proof(),
                        ..Default::default()
                    },
                    raw: 0,
                }),
            }
        })
        .collect()
}
fn ready(s: &mut [Snapshot]) {
    for o in s {
        o.after.state = net::READY;
        o.after.ack = o.record.seq;
        o.after.release = o.record.seq;
        o.before = o.after;
    }
}

#[test]
fn split_unified_and_pinned_fanout() {
    for (role, op, queue) in [
        (Role::GarbageReduction, 6, 1),
        (Role::OutRecv, 10, 2),
        (Role::UpSend, 10, 0),
    ] {
        let owner = owner(role);
        for profile in 1..=3 {
            if role == Role::OutRecv && profile != 1 {
                continue;
            }
            for id in 2..=3 {
                if id == 3 && profile != 2 {
                    continue;
                }
                let owner = Owner {
                    edma_groups: profile,
                    ..owner
                };
                let mut all = dma();
                let members = match (profile, id) {
                    (2, 2) => &mut all[..2],
                    (2, 3) => &mut all[2..],
                    _ => &mut all[..],
                };
                let n = members.len() as u32;
                for (i, a) in members.iter_mut().enumerate() {
                    a.engines = n;
                    a.rank = i as u32;
                    a.queue_mask = if profile == 1 { 7 } else { 30 };
                }
                let mut g = Group::new(owner, members, None).unwrap();
                let words = copy(op, id);
                for gen_idx in 1..=3 {
                    let req = g.stage(&words).unwrap();
                    assert_eq!(req.iter().map(|t| t.record.bytes).sum::<u32>(), 11 * 128);
                    assert_eq!(req[0].record.queue, queue + u32::from(profile != 1));
                    for part in req {
                        assert_eq!(part.record.context, 3);
                        assert_eq!(part.record.program[1], 0x8900_0000);
                    }
                    let mut pool: Vec<_> = (0..16384).map(|i| (i * 43 + i / 256) as u8).collect();
                    pool[8192..].fill(55);
                    let mut expect = pool.clone();
                    expect.copy_within(..11 * 128, 8192);
                    net::model::edma(g.engines(), &mut pool).unwrap();
                    assert_eq!(pool, expect);
                    let mut snap = snapshots(&g);
                    assert!(g.check_staged(&snap).unwrap().is_empty());
                    assert_eq!(g.check_release(&snap), Ok(gen_idx));
                    assert!(g.finish(&snap).is_err());
                    ready(&mut snap);
                    g.finish(&snap).unwrap();
                }
            }
        }
    }
}

#[test]
fn no_partial_arms_and_independent_physical_retirement() {
    for g in [
        Group::new(owner(Role::UpSend), &dma(), Some(PROOF)).unwrap(),
        Group::with_local_ack(owner(Role::UpSend), &dma(), PROOF).unwrap(),
    ] {
        complete_one(g);
    }
}

fn complete_one(mut g: Group) {
    let local = g.proof(0).unwrap().magic == net::LOCAL_MAGIC;
    let original = *g.proof(0).unwrap();
    for role in [Role::OutRecv, Role::GarbageReduction, Role::UpSend] {
        g.select_scheduler(owner(role)).unwrap();
        assert_eq!(g.proof(0), Some(&original));
    }
    let w = copy(10, 2);
    g.stage(&w).unwrap();
    let mut v = snapshots(&g);
    assert!(g.stage(&w).is_err());
    assert!(g.check_release(&v).is_err());
    for i in 0..10 {
        let mut bad = v.clone();
        let b = &mut bad[2];
        match i {
            0 => b.after.heartbeat = b.before.heartbeat + 3,
            1 => b.before.ack += 1,
            2 => b.owner.cookie += 1,
            3 => b.record.program[0] ^= 128,
            4 => b.words[0] ^= 1,
            5 => b.proof.as_mut().unwrap().lease.first += 4,
            6 => b.proof.as_mut().unwrap().status.arm = 1,
            7 => b.proof.as_mut().unwrap().lease.magic ^= net::COPY_MAGIC ^ net::LOCAL_MAGIC,
            8 => {
                b.before.caps ^= net::CAP_LOCAL_ACK;
                b.after.caps ^= net::CAP_LOCAL_ACK;
            }
            _ => b.proof.as_mut().unwrap().raw = 0x8000,
        }
        if i == 0 {
            bad.pop();
        }
        assert!(g.check_staged(&bad).is_err());
    }
    let arms = g.check_staged(&v).unwrap();
    assert_eq!(arms.len(), 3);
    assert!(g.check_staged(&v).is_err());
    for (i, a) in arms.iter().enumerate() {
        assert_eq!(v[i].record.context, 3);
        assert_eq!(v[i].record.program[1], 0x8900_0000);
        assert_eq!(a.program[7], 0x8900_0001);
        assert_eq!(a.program[2], PROOF + 4 * i as u32);
        assert_eq!(a.arc, 38 + i as u32);
        assert_eq!(a.generation, 1);
        assert_eq!(
            a.local_tail,
            local.then_some([1, 0xa300_0000, 0xfca0_3e40, 0x1000_007f])
        );
        assert!(g.check_release(&v).is_err());
        assert!(
            g.engines()
                .iter()
                .all(|s| s.ack() == 0 && s.pending().is_some())
        );
        let p = v[i].proof.as_mut().unwrap();
        p.raw = 1;
        p.status = CopyCtrl {
            arm: 1,
            issued: 1,
            complete: 1,
            pulses: 1,
            observed: 1,
            ..p.status
        };
    }
    let mut corrupt = v.clone();
    corrupt[2].proof.as_mut().unwrap().raw += 32768;
    assert!(g.check_release(&corrupt).is_err());
    assert_eq!(g.check_release(&v), Ok(1));
    ready(&mut v);
    v[2].proof.as_mut().unwrap().raw = 2;
    assert!(g.finish(&v).is_err());
    v[2].proof.as_mut().unwrap().raw = 1;
    g.finish(&v).unwrap();
}

#[test]
fn reject_bad_profiles_before_any_state_or_dma_change() {
    let a = owner(Role::UpSend);
    let mismatches = [
        net::Owner {
            cookie: 22,
            ..dma()[2]
        },
        net::Owner {
            pool_lo: 0,
            ..dma()[2]
        },
        net::Owner {
            rank: 1,
            ..dma()[2]
        },
        net::Owner {
            queue_mask: 30,
            ..dma()[2]
        },
        net::Owner {
            sob_count: 4,
            ..dma()[2]
        },
    ];
    for last in mismatches {
        let mut members = dma();
        members[2] = last;
        assert!(Group::new(a, &members, Some(PROOF)).is_err());
    }
    assert!(Group::new(a, &dma(), Some(LOGICAL)).is_err());
    assert!(Group::new(Owner { sob_count: 6, ..a }, &dma(), Some(PROOF)).is_err());
    assert!(Group::new(a, &dma()[..2], Some(PROOF)).is_err());
    let mut g = Group::new(a, &dma(), None).unwrap();
    let mut w = copy(10, 2);
    w[3] = 128;
    assert_eq!(g.stage(&w), Err(Fault::Span));
    assert!(
        g.engines()
            .iter()
            .all(|s| s.ack() == 0 && s.pending().is_none())
    );
    g.stage(&copy(10, 2)).unwrap();
}

#[test]
fn distinct_nic_subports_and_scaleout_holes() {
    let a = Owner {
        up_ports: 3,
        ..owner(Role::UpRecv)
    };
    let mut engines = [net::Owner::default(); 2];
    for (i, e) in engines.iter_mut().enumerate() {
        *e = net::Owner {
            role: net::NIC_UP,
            arc: 45 + i as u32,
            engines: 2,
            slot: i as u32,
            up_ports: 3,
            queue_mask: 3,
            qpn: 1,
            peer: 5,
            ..dma()[i]
        };
    }
    let mut g = Group::new(a, &engines, None).unwrap();
    for sub_nic in [0, 1] {
        let first = Port {
            engines: 2,
            peer: 5,
            sub_nic: 0,
            ports_per_rank: 2,
        };
        let cmd =
            Command::global(net::NIC_UP, 0, LOGICAL, &[first, Port { sub_nic, ..first }]).unwrap();
        let mut w = vec![0x0014_0005];
        w.extend(cmd.words());
        if sub_nic == 0 {
            assert_eq!(g.stage(&w), Err(Fault::Route));
            assert!(g.engines().iter().all(|s| s.pending().is_none()));
        } else {
            g.stage(&w).unwrap();
        }
    }
    let a = Owner {
        out_ports: 3,
        ..owner(Role::OutRecv)
    };
    for e in &mut engines {
        e.role = net::NIC_OUT;
        e.up_ports = 0;
        e.out_ports = 3;
        e.slot = 1;
    }
    assert!(Group::new(a, &engines, None).is_err());
    engines[0].slot = 0;
    engines[1].slot = 2;
    let cmd = Command::scale_out_global(LOGICAL, &[true, false, true]).unwrap();
    let mut w = vec![0x0018_0008];
    w.extend(cmd.words());
    let mut g = Group::new(a, &engines, None).unwrap();
    assert_eq!(g.stage(&w).unwrap().len(), 2);
}
