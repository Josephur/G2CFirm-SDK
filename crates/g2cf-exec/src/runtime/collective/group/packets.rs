// SPDX-License-Identifier: MIT OR Apache-2.0
//! Decode the programs actually armed by the owner. Replaying logical
//! exchange steps alone would miss a lost high word or a bad rank split.
use super::*;
use crate::collective::{LocalExchange, Proof};

const BASE: u64 = 0x1001_6000_ffff_f000;
const LOGICAL: u32 = 0xfc50_0800;
const FIRST: u32 = LOGICAL + 8;

fn proof(rank: usize, done: u32, lease: n::CopyLease) -> Proof {
    Proof {
        lease,
        raw: done,
        status: n::CopyCtrl {
            proof: FIRST + 4 * rank as u32,
            arm: done,
            issued: done,
            complete: done,
            observed: done,
            pulses: done,
            ..Default::default()
        },
    }
}

fn staged(g: &Group, seq: u32) -> Vec<Snapshot> {
    g.requests()
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let a = *g.engines()[i].owner();
            let before = n::Ctrl {
                magic: n::MAGIC,
                abi: n::ABI,
                caps: n::caps(a.role) | n::CAP_COPY | n::CAP_LOCAL_ACK,
                role: a.role,
                arc: a.arc,
                rank: i as u32,
                engines: 3,
                state: n::STAGED,
                bind: 9,
                cookie: 9,
                staged: seq,
                release: seq - 1,
                ack: seq - 1,
                ..Default::default()
            };
            Snapshot {
                owner: a,
                before,
                after: n::Ctrl {
                    heartbeat: seq,
                    ..before
                },
                record: t.record,
                words: t.words.clone(),
                proof: Some(proof(i, seq - 1, *g.proof(i).unwrap())),
            }
        })
        .collect()
}

fn offset(lo: u32, hi: u32) -> usize {
    ((u64::from(hi) << 32 | u64::from(lo))
        .checked_sub(BASE)
        .unwrap())
    .try_into()
    .unwrap()
}

fn replay(plan: &LocalExchange, data: &[&[u8]]) -> Vec<Vec<u8>> {
    let grants = owners(BASE, plan.arena_bytes() as u32, LOGICAL, 9);
    let mut group =
        Group::with_local_ack(scheduler::binding(PRODUCERS[0], 9, LOGICAL), &grants, FIRST)
            .unwrap();
    let before = plan.seed(plan.arena_bytes(), data).unwrap();
    let mut actual = before.clone();
    for (j, step) in plan.steps().iter().enumerate() {
        let seq = j as u32 + 1;
        let role = PRODUCERS[j % 3];
        let tag = (j % 128) as u8;
        let t = Copy::at(&grants[0], role, step.src, step.dst, step.bytes, tag).unwrap();
        group
            .select_scheduler(scheduler::binding(role, 9, LOGICAL))
            .unwrap();
        group.stage(&t.frame).unwrap();
        let mut obs = staged(&group, seq);
        let arms = group.check_staged(&obs).unwrap();
        assert_eq!(arms.len(), 3);
        let mut end = step.bytes;
        // The remaining ranks divide the remaining blocks. Assign from the
        // tail to test reverse completion order and a different split oracle.
        for (i, arm) in arms.iter().enumerate().rev() {
            let r = obs[i].record;
            assert_eq!(
                (arm.arc, arm.generation, r.context),
                (38 + i as u32, seq, u32::from(tag))
            );
            let w = arm.program;
            assert_eq!(
                w[..6],
                [
                    0x1000_007f,
                    0x81b8_bc00,
                    FIRST + 4 * i as u32,
                    0x81b8_c000,
                    g2cf_proto::network::sm2::SOB_ADD_ONE,
                    0x81b8_c400
                ]
            );
            assert_eq!(
                arm.local_tail,
                Some([seq, 0xa300_0000, 0xfca0_3e40, 0x1000_007f])
            );
            let bytes = end / (i + 1) / 128 * 128;
            end -= bytes;
            assert_eq!(w[6..8], [bytes as u32, 0x8900_0001]);
            let src = offset(w[8], w[9]);
            let dst = offset(w[10], w[11]);
            assert_eq!((src, dst), (step.src + end, step.dst + end));
            assert!(group.check_release(&obs).is_err());
            actual.copy_within(src..src + bytes, dst);
            obs[i].proof = Some(proof(i, seq, *group.proof(i).unwrap()));
        }
        assert_eq!(end, 0);
        assert_eq!(group.check_release(&obs), Ok(seq));
        for o in &mut obs {
            o.after.state = n::READY;
            o.after.ack = seq;
            o.after.release = seq;
            o.before = o.after;
        }
        group.finish(&obs).unwrap();
    }
    plan.verify(before, &actual).unwrap()
}

#[test]
fn armed_programs_restore_packed_bytes_across_tag_wrap_and_4gib() {
    let shape = [
        1, 128, 383, 384, 385, 512, 640, 767, 768, 0, 1025, 2048, 601, 5011, 17, 19, 32, 4096,
    ];
    let v: Vec<_> = shape
        .iter()
        .enumerate()
        .map(|(k, &n)| (0..n).map(|x| (k * 229 + x * 17) as u8).collect::<Vec<_>>())
        .collect();
    let data: Vec<_> = v.iter().map(Vec::as_slice).collect();
    let plan = LocalExchange::all_gather(&shape).unwrap();
    let expected = v.concat();
    assert_eq!(replay(&plan, &data), vec![expected; shape.len()]);
    let max = LocalExchange::broadcast(1, 4_194_048).unwrap();
    let values = [0xd3, 0x2c, 0x5a, 0xa5].repeat(4_194_048 / 4);
    assert_eq!(replay(&max, &[&values]), [values]);
}

#[test]
fn bad_spans_and_unleased_producers_refused_before_staging() {
    let owner = owners(BASE, 4096, LOGICAL, 9)[0];
    for (src, dst, bytes) in [
        (0, 128, 384),
        (1, 512, 384),
        (0, 513, 384),
        (0, 512, 385),
        (0, 512, 256),
        (0, 4096, 384),
        (usize::MAX, 512, 384),
    ] {
        assert!(Copy::at(&owner, PRODUCERS[0], src, dst, bytes, 1).is_err());
    }
    for o in [
        n::Owner {
            pool_hi: u32::MAX,
            pool_lo: 0xffff_ff80,
            ..owner
        },
        n::Owner { cookie: 0, ..owner },
    ] {
        assert!(Copy::at(&o, PRODUCERS[0], 128, 640, 384, 2).is_err());
    }
    assert!(Copy::at(&owner, Role::UpRecv, 128, 640, 384, 3).is_err());
    assert!(Copy::at(&owner, PRODUCERS[0], 128, 640, 384, 128).is_err());
}
