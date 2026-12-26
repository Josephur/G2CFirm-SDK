use super::*;
use crate::network::{
    command::{Command, copy as linear, fill},
    model,
    sm2::SOB_ADD_ONE,
};

const SOB: u32 = 0xfc50_0000;
const FIRST: u32 = SOB + 0x100;
const BASE: u64 = 0x1001_6000_ffff_ff80;
const LEN: usize = 8192;

fn owner(n: u32, rank: u32) -> Owner {
    let role = if n == 1 { EDMA_SLAVE } else { EDMA_PM + rank };
    Owner {
        role,
        rank,
        arc: role + 35,
        engines: n,
        cookie: 71,
        queue_mask: if n == 3 { 7 } else { 6 },
        pool_lo: BASE as u32,
        pool_hi: (BASE >> 32) as u32,
        pool_bytes: LEN as u32,
        sob_lbw: SOB,
        sob_count: 64,
        ..Owner::default()
    }
}

fn session(n: u32, rank: u32) -> Session {
    Session::new(owner(n, rank), STOCK).unwrap()
}

fn context() -> Command {
    let mut updates = [None; EDMA_WORDS];
    updates[9] = Some(SOB);
    updates[16] = Some(SOB + 8);
    Command::edma_context(updates, Some(SOB)).unwrap()
}

fn groups<const N: usize>() {
    let mut g: [Session; N] = core::array::from_fn(|i| session(N as u32, i as u32));
    let cmd = context();
    let pattern = 0x8ff2_3711u32;
    let f = fill(BASE + 2048, 896, pattern, 7, 4, 127).unwrap();
    let q = u32::from(N != 3);
    let c = linear(BASE, BASE + 2048, 896, SOB, 127).unwrap();
    for s in &mut g {
        assert!(s.owner().accepts_queue_count(if N == 3 { 3 } else { 4 }));
        let preview = s.preview(1, 2, cmd.words()).unwrap();
        assert_eq!(s.preview(1, q, &f), Err(Fault::Context));
        let r = s.stage(1, 2, cmd.words()).unwrap();
        assert_eq!(r, preview);
        assert_eq!(s.preview(1, 2, cmd.words()), Err(Fault::Sequence));
        let mut corrupted = r;
        corrupted.program[5] = 1;
        assert_eq!(s.release(&corrupted, cmd.words()), Err(Fault::Sequence));
        assert_eq!(s.release(&r, &[]), Err(Fault::Sequence));
        s.release(&r, cmd.words()).unwrap();
        let expected = s.preview(2, q, &c).unwrap();
        assert_eq!(s.stage(2, q, &c).unwrap(), expected);
    }
    let mut pool: [u8; LEN] = core::array::from_fn(|i| ((i * 11) ^ (i >> 4)) as u8);
    let mut oracle = pool;
    assert!(model::edma(&g[..N - 1], &mut pool).is_err());
    assert!(model::edma(&g, &mut pool[..LEN - 1]).is_err());
    if N > 1 {
        g.swap(0, N - 1);
        assert!(model::edma(&g, &mut pool).is_err());
        g.swap(0, N - 1);
    }
    assert_eq!(pool, oracle);
    assert_eq!(model::edma(&g, &mut pool), Ok(896));
    oracle.copy_within(..896, 2048);
    assert_eq!(pool, oracle);
    for s in &mut g {
        let r = *s.pending().unwrap().0;
        s.release(&r, &c).unwrap();
        let r = s.stage(3, 2, &f).unwrap();
        assert_eq!(r.sob_lbw, SOB + 24);
    }
    assert_eq!(model::edma(&g, &mut pool), Ok(896));
    for x in oracle[2048..2048 + 896].chunks_exact_mut(4) {
        x.copy_from_slice(&pattern.to_le_bytes());
    }
    assert_eq!(pool, oracle);
}

#[test]
fn exact_group_bytes_with_tail_carry_and_both_queue_profiles() {
    groups::<1>();
    groups::<2>();
    groups::<3>();
}

#[test]
fn owners_spans_and_queue_holes_fail_before_stage() {
    let mut o = owner(3, 0);
    assert!(!o.accepts_queue_count(4));
    o.queue_mask = 0x1e;
    assert!(o.accepts_queue_count(4));
    assert!(!o.accepts_queue_count(3));
    o.queue_mask = 9;
    assert!(o.validate().is_err());
    let mut split = owner(2, 0);
    split.queue_mask = 1;
    assert!(split.validate().is_err());
    let mut s = session(3, 0);
    let q = 0;
    let c = linear(BASE, BASE + 2048, 512, SOB, 0).unwrap();
    for (word, bits, expected) in [
        (6, 1 << 24, Fault::Unsupported),
        (1, 2, Fault::Unsupported),
        (4, 1, Fault::Span),
        (3, 16, Fault::Span),
        (0, 0x1000, Fault::Sob),
        (2, 128 * 4, Fault::Packet),
        (6, 1 << 31, Fault::Packet),
    ] {
        let mut bad = c;
        bad[word] ^= bits;
        assert_eq!(
            s.stage(1, q, &bad),
            Err(expected),
            "word {word}, xor {bits:x}"
        );
    }
    assert!(linear(BASE, BASE + 128, 512, SOB, 0).is_err());
    let mut overlap = c;
    overlap[3] = 0;
    assert_eq!(s.preview(1, q, &overlap), Err(Fault::Span));
    let mut poisoned = fill(BASE, 384, POISON, 0, 0, 0).unwrap();
    assert!(!packet_supported(EDMA_PM, q, &poisoned));
    assert_eq!(s.preview(1, q, &poisoned), Err(Fault::Packet));
    poisoned[4] = 0;
    assert_eq!(s.preview(1, q, &poisoned), Err(Fault::Context));
    assert_eq!(s.ack(), 0);
    assert!(s.pending().is_none());
    assert_eq!(s.preview(1, 32, &c), Err(Fault::Queue));
    assert_eq!(s.preview(0, q, &c), Err(Fault::Sequence));
    assert_eq!(s.preview(2, q, &c), Err(Fault::Sequence));
    assert_eq!(s.stage(1, q, &c).unwrap().bytes, 256);
}

#[test]
fn v3_context_survives_staging_without_changing_the_dma_program() {
    let init = context();
    for rank in 0..3 {
        let mut s = session(3, rank);
        let r = s.stage(1, 2, init.words()).unwrap();
        s.release(&r, init.words()).unwrap();
        let mut expected = None;
        for tag in 0..128 {
            let cmd = linear(BASE, BASE + 2048, 896, SOB, tag).unwrap();
            let copy = s.preview(2, 1, &cmd).unwrap();
            let f = fill(BASE + 2048, 896, 0xa5a5_a5a5, 7, 4, tag).unwrap();
            let fill = s.preview(2, 2, &f).unwrap();
            assert_eq!(
                (copy.context, fill.context),
                (u32::from(tag), u32::from(tag))
            );
            assert_eq!(
                (copy.program[1], fill.program[1]),
                (0x8900_0000, 0x8900_0010)
            );
            let programs = (copy.program, fill.program);
            assert_eq!(programs, *expected.get_or_insert(programs));
        }
    }
}

#[test]
fn private_physical_proofs_are_disjoint_and_never_faked_by_ci() {
    for (n, rank) in [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2)] {
        let mut s = session(n, rank);
        for first in [0, SOB, FIRST - 4, FIRST + 1, SOB + 0x7ff8, u32::MAX] {
            assert!(CopyGuard::new(s.owner(), first).is_err());
        }
        let mut guard = CopyGuard::new(s.owner(), FIRST).unwrap();
        let lease = *guard.lease();
        let proof = guard.proof();
        assert_eq!(proof, FIRST + 4 * (s.owner().role - EDMA_PM));
        let status = CopyCtrl {
            proof,
            ..CopyCtrl::default()
        };
        guard.verify_ready(&lease, &status, 0).unwrap();
        let ctx = context();
        let initial = s.stage(1, 2, ctx.words()).unwrap();
        assert_eq!(
            guard.verify_arm(&s, &lease, &status, 0),
            Err(Fault::Unsupported)
        );
        guard.commit_release(&s, &lease, &status, 0).unwrap();
        s.release(&initial, ctx.words()).unwrap();
        let c = linear(BASE, BASE + 2048, 896, SOB, 71).unwrap();
        let r = s.stage(2, 1, &c).unwrap();
        assert_eq!(guard.verify_arm(&s, &lease, &status, 0), Ok(2));
        assert_eq!(guard.verify_arm(&s, &lease, &status, 1), Err(Fault::Sob));
        let p = guard.program(&s).unwrap();
        assert_eq!(
            &p[..8],
            &[
                0x1000007f, 0x81b8bc00, proof, 0x81b8c000, SOB_ADD_ONE, 0x81b8c400, r.bytes,
                0x89000001
            ]
        );
        assert_eq!(&p[8..], &r.program[2..]);
        let done = CopyCtrl {
            arm: 2,
            issued: 2,
            observed: 1,
            complete: 2,
            proof,
            pulses: 1,
            reserved: [0; 10],
        };
        for raw in [0, 2, SOB_ADD_ONE, 0x8001] {
            assert_eq!(
                guard.verify_release(&s, &lease, &done, raw),
                Err(Fault::Sob)
            );
            assert!(guard.commit_release(&s, &lease, &done, raw).is_err());
        }
        for bad in [
            CopyCtrl { arm: 0, ..done },
            CopyCtrl { issued: 0, ..done },
            CopyCtrl {
                observed: 0,
                ..done
            },
            CopyCtrl {
                complete: 0,
                ..done
            },
            CopyCtrl {
                proof: proof + 4,
                ..done
            },
            CopyCtrl { pulses: 0, ..done },
            CopyCtrl {
                reserved: [1; 10],
                ..done
            },
        ] {
            assert!(guard.verify_release(&s, &lease, &bad, 1).is_err());
        }
        assert_eq!(guard.pulses(), 0);
        guard.verify_release(&s, &lease, &done, 1).unwrap();
        guard.commit_release(&s, &lease, &done, 1).unwrap();
        assert!(guard.commit_release(&s, &lease, &done, 1).is_err());
        s.release(&r, &c).unwrap();
        guard.verify_ready(&lease, &done, 1).unwrap();
        assert_eq!(guard.pulses(), 1);
    }
}

#[test]
fn guard_retires_the_last_physical_increment_without_wrapping() {
    let mut s = session(3, 2);
    let mut guard = CopyGuard::new(s.owner(), FIRST).unwrap();
    let lease = *guard.lease();
    let c = linear(BASE, BASE + 2048, 384, SOB, 0).unwrap();
    let mut status = CopyCtrl {
        proof: guard.proof(),
        ..CopyCtrl::default()
    };
    for seq in 1..=MAX_PULSES {
        let r = s.stage(seq, 0, &c).unwrap();
        assert_eq!(guard.verify_arm(&s, &lease, &status, seq - 1), Ok(seq));
        status = CopyCtrl {
            arm: seq,
            issued: seq,
            observed: seq,
            complete: seq,
            pulses: seq,
            ..status
        };
        guard.commit_release(&s, &lease, &status, seq).unwrap();
        s.release(&r, &c).unwrap();
    }
    assert_eq!(guard.pulses(), 0x7fff);
    s.stage(0x8000, 0, &c).unwrap();
    assert_eq!(
        guard.verify_arm(&s, &lease, &status, 0x7fff),
        Err(Fault::Sob)
    );
    assert_eq!(guard.program(&s), Err(Fault::Sob));
    assert_eq!(
        guard.commit_release(&s, &lease, &status, 0),
        Err(Fault::Sob)
    );
    assert_eq!(guard.pulses(), 0x7fff);
}

#[test]
fn mailbox_payload_and_binding_are_distinct_from_a_stock_ring() {
    let owner = owner(3, 0);
    let mut s = Session::new(owner, MAILBOX).unwrap();
    let ready = Ctrl {
        magic: MAGIC,
        abi: ABI,
        caps: caps(owner.role),
        state: READY,
        mode: MAILBOX,
        bind: owner.cookie,
        cookie: owner.cookie,
        arc: owner.arc,
        role: owner.role,
        engines: 3,
        ..Ctrl::default()
    };
    assert!(ready.ready(&owner, MAILBOX, 0));
    assert!(!ready.ready(&owner, STOCK, 0));
    assert!(!ready.copy_ready(&owner, MAILBOX, 0));
    let copy = Ctrl {
        caps: ready.caps | CAP_COPY,
        ..ready
    };
    assert!(copy.copy_ready(&owner, MAILBOX, 0));
    assert!(!copy.ready(&owner, MAILBOX, 0));
    for bad in [
        Ctrl { fault: 1, ..ready },
        Ctrl { ecr: 1, ..ready },
        Ctrl {
            reserved: [1; 7],
            ..ready
        },
        Ctrl { rank: 1, ..ready },
        Ctrl { bind: 0, ..ready },
        Ctrl {
            state: STAGED,
            ..ready
        },
        Ctrl { seq: 1, ..ready },
    ] {
        assert!(!bad.ready(&owner, MAILBOX, 0));
    }
    let c = context();
    let r = s.stage(1, 2, c.words()).unwrap();
    s.release(&r, c.words()).unwrap();
    let f = fill(BASE, 384, POISON, 0, 0, 0).unwrap();
    let r = s.stage(2, 1, &f).unwrap();
    assert_eq!(r.program[2..4], [POISON; 2]);
    assert!(!packet_supported(owner.role, 1, &f));
    let staged = Ctrl {
        state: STAGED,
        seq: 2,
        staged: 2,
        ack: 1,
        release: 1,
        queue: 1,
        words: 5,
        ..ready
    };
    assert!(staged.prepared(&owner, MAILBOX, &r));
    assert!(!staged.copy_prepared(&owner, MAILBOX, &r));
    assert!(
        Ctrl {
            caps: copy.caps,
            ..staged
        }
        .copy_prepared(&owner, MAILBOX, &r)
    );
    for bad in [
        Ctrl { words: 4, ..staged },
        Ctrl { queue: 2, ..staged },
        Ctrl {
            release: 2,
            ..staged
        },
        Ctrl { ack: 0, ..staged },
        Ctrl { seq: 1, ..staged },
    ] {
        assert!(!bad.prepared(&owner, MAILBOX, &r));
    }
}
