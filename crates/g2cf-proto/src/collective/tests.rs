// SPDX-License-Identifier: Apache-2.0 OR MIT
use super::*;

fn owner(role: Role) -> Owner {
    let ports = role != Role::GarbageReduction;
    Owner {
        role: role as u32,
        cookie: 10,
        mode: MAIL,
        up_ports: if ports { 0x201 } else { 0 },
        out_ports: if ports { 0x100 } else { 0 },
        edma_groups: u32::from(role.caps() & CAP_EDMA != 0),
        sob_base: 0xfc50_0000,
        sob_count: 64,
        cg_limit: 8,
        ..Owner::default()
    }
}

const ROLES: [Role; 5] = [
    Role::UpRecv,
    Role::UpSend,
    Role::OutRecv,
    Role::OutSend,
    Role::GarbageReduction,
];

#[test]
fn owner_and_stream_assignment() {
    for r in ROLES {
        let mut a = owner(r);
        assert_eq!(a.core().unwrap().id(), r.arc());
        assert_eq!(a.encode().unwrap()[1], r as u32);
        let mut s = [Stream::default(); 32];
        a.validate_streams(&s).unwrap();
        a.mode = STOCK;
        assert!(a.validate_streams(&s).is_err());
        let last = if r == Role::GarbageReduction { 31 } else { 11 };
        a.streams = 1 | (1 << last);
        s[0] = Stream {
            addr: 0x9000_0080,
            bytes: 256,
            context: 0x200,
        };
        s[last] = Stream {
            addr: 0x9fff_0000,
            bytes: 65536,
            context: 0x210,
        };
        a.validate_streams(&s).unwrap();
        for (addr, bytes, context) in [
            (0x9000_0100, 256, 0),
            (0x9fff_0080, 65536, 0),
            (0x9001_0000, 384, 0),
            (0xb000_0000, 256, 0),
            (0x9000_1000, 256, 0x7ff8),
            (0x9fff_0000, 65536, 2),
        ] {
            s[last] = Stream {
                addr,
                bytes,
                context,
            };
            assert!(a.validate_streams(&s).is_err());
        }
        a.reserved[20] = 1;
        assert!(a.validate().is_err());
    }
    let base = owner(Role::UpSend);
    for a in [
        Owner { cookie: 0, ..base },
        Owner { mode: 2, ..base },
        Owner { role: 6, ..base },
        Owner { streams: 1, ..base },
        Owner {
            up_ports: 1 << 8,
            ..base
        },
        Owner {
            out_ports: 0xf000,
            ..base
        },
        Owner {
            sob_base: 0xfc50_7ff8,
            sob_count: 3,
            ..base
        },
        Owner {
            sob_base: 0xf450_0000,
            ..base
        },
        Owner {
            edma_groups: 4,
            ..base
        },
        Owner {
            cg_index: 16,
            ..base
        },
        Owner {
            cg_limit: 8193,
            ..base
        },
    ] {
        assert!(a.validate().is_err());
    }
}

#[test]
fn stock_front_ends_and_diagnostic_shapes() {
    // Receive-in-order has a valid wire shape but needs an unsupported
    // transport mode. Even the scheduler must refuse it before publishing.
    let incoming = [0x1807, 0x2800_0001, 3];
    assert!(network::Packet::parse(network::NIC_UP, 1, &incoming[1..]).is_ok());
    assert!(Frame::decode(&owner(Role::UpRecv), &incoming).is_err());
    let fixtures: &[(Role, &[u32], Operation, u32)] = &[
        (
            Role::UpRecv,
            &[0x0010_0005, 0x0008_0000, 0xfc50_0000, 0x3021],
            Operation::Nic,
            0x201,
        ),
        (
            Role::UpRecv,
            &[0x1807, crate::network::sm2::SOB_ADD_ONE, 3],
            Operation::Nic,
            0x201,
        ),
        (
            Role::UpSend,
            &[6, 0x0c01_0060, 55, 0x800],
            Operation::Nic,
            0x201,
        ),
        (
            Role::UpSend,
            &[0x2007, 0x6001_6000, 0, 16],
            Operation::Nic,
            0x201,
        ),
        (
            Role::OutRecv,
            &[0x0010_0008, 0x1200_0000, 0xfc50_0000, 0x3021],
            Operation::Nic,
            0x100,
        ),
        (
            Role::OutSend,
            &[0x3006, 0x0200_4000, 256, 0, 65536, 0],
            Operation::Nic,
            0x100,
        ),
        (
            Role::GarbageReduction,
            &[
                0x0020_0046,
                0x4500_0001,
                10,
                384,
                0x1000,
                0x1001_6000,
                0,
                0x16000,
            ],
            Operation::Edma,
            7,
        ),
        (
            Role::UpSend,
            &[0x0010_004a, 0x0800_0018, 0, 0],
            Operation::Edma,
            7,
        ),
    ];
    let mut buf = [0; 63];
    for &(r, w, op, mask) in fixtures {
        let a = owner(r);
        let f = Frame::decode(&a, w).unwrap_or_else(|err| panic!("{r:?} {w:x?} {err}"));
        assert_eq!(f.operation(), op);
        assert_eq!(f.engines(), mask);
        for i in 0..24 {
            let p = f.endpoint(i, &mut buf);
            if (1 << i) & mask != 0 {
                assert_eq!(p.unwrap().words(), &w[1..]);
            } else {
                assert!(p.is_err())
            }
        }
        assert!(f.endpoint(32, &mut buf).is_err());
        for i in 0..w.len() {
            assert!(Frame::decode(&a, &w[..i]).is_err())
        }
        let mut pad = f.mailbox();
        assert!(Frame::decode(&a, &pad[..w.len() + 1]).is_err());
        pad[0] |= 0x8000_0000;
        assert!(Frame::decode(&a, &pad[..w.len()]).is_err());
    }
    let mut a = owner(Role::UpSend);
    a.edma_groups = 2;
    let mut w = [0x0010_006a, 0x0800_0018, 0, 0];
    assert_eq!(Frame::decode(&a, &w).unwrap().engines(), 4);
    w[0] -= 32;
    assert_eq!(Frame::decode(&a, &w).unwrap().engines(), 3);
    w[0] = 0x0010_0046;
    assert!(Frame::decode(&a, &w).is_err());
}

#[test]
fn stock_network_edma_queue_ordinals() {
    for (role, queue, tag) in [
        (Role::UpSend, 0, 0x0010_004a),
        (Role::GarbageReduction, 1, 0x0010_0046),
        (Role::OutRecv, 2, 0x0010_004a),
    ] {
        let mut a = owner(role);
        let words = [tag, 0x0800_0018, 0, 0];
        let p = Frame::decode(&a, &words).unwrap();
        assert_eq!((p.queue(), p.engines()), (Some(queue), 7));
        for (groups, engines) in [(2, 3), (3, 7)] {
            a.edma_groups = groups;
            let p = Frame::decode(&a, &words);
            if role == Role::OutRecv {
                assert!(p.is_err());
            } else {
                let p = p.unwrap();
                assert_eq!((p.queue(), p.engines()), (Some(queue + 1), engines));
            }
        }
    }
}

#[test]
fn scatter_respects_sparse_physical_ports_and_nop_credits() {
    let a = owner(Role::UpSend);
    let w = [
        0x0308_0009,
        0x0020_0001,
        0x6001_6000,
        0,
        1,
        16,
        0x00c0_0002,
        0x1406_0000,
    ];
    let f = Frame::decode(&a, &w).unwrap();
    let mut buf = [0; 63];
    assert_eq!(
        f.endpoint(0, &mut buf).unwrap().words(),
        &[0x6001_6000, 0, 16]
    );
    assert!(f.endpoint(1, &mut buf).is_err());
    assert_eq!(f.endpoint(9, &mut buf).unwrap().credit_bytes(), 12);
    for (i, bits) in [
        (0, 1 << 22),
        (1, 4),
        (1, 1 << 22),
        (1, 1 << 23),
        (2, 1 << 29),
        (3, 0x8f8f_8f8f),
        (4, 2),
        (6, 1 << 22),
        (6, 1 << 21),
        (7, 1 << 17),
    ] {
        let mut t = w;
        t[i] ^= bits;
        assert!(Frame::decode(&a, &t).is_err(), "{i} {bits:x}");
    }
}

#[test]
fn sync_boundaries_and_mailbox_receipts() {
    for role in ROLES {
        let a = owner(role);
        let op = if matches!(role, Role::UpRecv | Role::UpSend) {
            8
        } else {
            5
        };
        let h = op | (7 << 9) | (8 << 13) | (5 << 20) | (1 << 26);
        for w in [
            &[4][..],
            &[36, 0],
            &[0x1000],
            &[0x003f_0003],
            &[1, 0xfc50_00fc, crate::network::sm2::SOB_ADD_ONE],
            &[0x8000_0022, 0xf450_0000, 1],
            &[h, 0x3f03_0201, 0x0011_1100, 0xfc50_0000, 0],
        ] {
            let f = Frame::decode(&a, w).unwrap();
            assert_eq!(f.engines(), 0);
            assert_eq!(&f.mailbox()[..w.len()], w);
        }
        for w in [
            &[0][..],
            &[0x1800],
            &[0x103],
            &[1, 0xfc50_0100, 1],
            &[0xc000_0022, 0xf450_0000, 1],
            &[1, 0xfc50_0000, 0x0001_0000],
            &[1, 0xfc50_0001, 1],
            &[1, 0xfc50_0000, 0, 0],
            &[h, 0x4000_0000, 0, 0xfc50_0000, 0],
            &[h, 0, 0x0100_0000, 0xfc50_0000, 0],
            &[h + (1 << 13), 0, 0, 0xfc50_0000, 0],
        ] {
            assert!(Frame::decode(&a, w).is_err());
        }
        let c = Ctrl {
            magic: MAGIC,
            abi: ABI,
            caps: role.caps(),
            role: a.role,
            arc: role.arc(),
            bind: 10,
            cookie: 10,
            mode: MAIL,
            state: READY,
            seq: 4,
            ack: 4,
            consumed: 4,
            allocated: 9,
            retired: 1,
            ..Ctrl::default()
        };
        assert!(c.accepted(&a, 4));
        for d in [
            Ctrl { ecr: 1, ..c },
            Ctrl { ack: 3, ..c },
            Ctrl { retired: 0, ..c },
            Ctrl { retired: 10, ..c },
            Ctrl { cookie: 2, ..c },
            Ctrl { state: FAULT, ..c },
        ] {
            assert!(!d.accepted(&a, 4))
        }
    }
}
