// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;

const HOST: u64 = 0xfff0_7800_9000_0000;
const HBM: u64 = 0x1001_6000_5000_0000;
const SRAM: u64 = 0x1000_ffff_fd00_0000;
const CG: Completion = Completion {
    index: 2,
    tdr: true,
    force_order_inc: 0,
};
const MME: Job = Job {
    group: Group::Mme,
    program: HBM,
    program_bytes: 736,
    context: Some(HBM + 0x800),
    ecb: 0x5000_1000,
    per_engine: true,
    completions: 4,
};
const TPC: Job = Job {
    group: Group::Tpc,
    program: HBM + 0x2000,
    program_bytes: 1024,
    context: Some(HBM + 0x2800),
    ecb: 0x5000_3000,
    per_engine: false,
    completions: 24,
};

fn fresh() -> Ccb {
    Ccb::new(0, 256, 4).unwrap()
}

#[test]
fn mme_program_is_one_absolute_address_bulk_without_commit() {
    let mut desc = [0; 182];
    assert_eq!(mme_program(&desc), Err(PacketError::Address));
    for (i, addr) in [HBM, SRAM, HBM + 4096].into_iter().enumerate() {
        desc[2 + i * 2] = addr as u32;
        desc[3 + i * 2] = (addr >> 32) as u32;
    }
    desc[164] = 0x77;
    desc[181] = 1234;
    let q = mme_program(&desc).unwrap();
    assert_eq!(q.len() * 4, 736);
    assert_eq!(&q[..2], &[91, 0xc2b0_0800]);
    assert_eq!(&q[2..], &desc);
    assert_eq!(q[2 + (0xb298 - 0xb008) / 4], 0x77);
    assert_eq!(mme_context(0x3ff), [0x3ff, 0x101, 0, 0, 0, 0, 0, 0, 0]);
    desc[0] = 1;
    assert_eq!(mme_program(&desc), Err(PacketError::Address));
}

#[test]
fn mme_one_wd_has_exact_engine_offsets_and_switches() {
    let ecb = mme_ecb(736, true).unwrap();
    assert_eq!(ecb.len(), 3 * 64);
    assert_eq!(&ecb[..6], &[0x10020, 0x101, 0x2453, 0, 0x32, 0x7401]);
    assert!(ecb[6..64].iter().all(|w| *w == 0));
    for i in 0..2 {
        let s = &ecb[(1 + i) * 64..(2 + i) * 64];
        assert_eq!(
            &s[..5],
            &[0x10020, 0x22e0_fe15, 736 * i as u32, 0x101, 0x7601]
        );
        assert!(s[5..].iter().all(|w| *w == 0));
    }
    assert_eq!(mme_ecb(736, false).unwrap(), ecb[..128]);
}

#[test]
fn tpc_and_transport_only_broadcast() {
    let wd = tpc_ecb(1024).unwrap();
    assert_eq!(wd.len(), 128);
    assert_eq!(&wd[..6], &[0x10020, 0x101, 0x5853, 0, 0x32, 0x7401]);
    assert_eq!(wd[65], 0x2400_fe15);
    let nop = static_ecb(8).unwrap();
    assert_eq!(qman_nop(), [0, 0x0a00_0000]);
    assert_eq!(nop.len(), 128);
    assert_eq!(&nop[..3], &[0x10020, 0x101, 0x7a01]);
    assert_eq!(&nop[64..69], &[0x10020, 0x2008_fe05, 0, 0x101, 0x7601]);
    for size in [0, 4, 7, 8185, 8192, u32::MAX] {
        assert_eq!(static_ecb(size), Err(PacketError::Length));
    }
    assert!(static_ecb(8184).is_ok());
}

#[test]
fn one_wd_single_outer_barrier() {
    let mut c = fresh();
    c.compute(1, CG, &[MME]).unwrap();
    assert_eq!(
        c.finish().unwrap(),
        [
            0x0210_0169,
            0,
            0x5000_0000,
            0x1001_6000,
            0x5000_0000,
            0x1001_6000,
            0x5000_0800,
            0x1001_6000,
            0x1180_0846,
            0,
            0,
            0xc087,
            0x10001,
            0x5000_1000,
            0x0100_0023,
            0,
        ]
    );
}

#[test]
fn independent_groups_share_one_completion() {
    let mut c = fresh();
    c.compute(0, CG, &[TPC, MME]).unwrap();
    let w = c.finish().unwrap();
    assert_eq!(&w[0..2], &[0x0210_0169, 1]);
    assert_eq!(&w[8..10], &[0x0210_0169, 0]);
    assert_eq!(
        &w[16..],
        &[
            0x2180_3846,
            1,
            0,
            0xc407,
            1,
            0x5000_3000,
            0xc007,
            0x10001,
            0x5000_1000,
            0x0200_0023,
            1,
        ]
    );
}

#[test]
fn static_only_does_not_lease_so_sets() {
    let mut c = fresh();
    let job = Job {
        context: None,
        program_bytes: 8,
        ..TPC
    };
    c.compute(
        2,
        Completion {
            index: 0,
            tdr: false,
            force_order_inc: 0,
        },
        &[job],
    )
    .unwrap();
    assert_eq!(
        c.finish().unwrap(),
        [
            0x0010_0149,
            1,
            0x5000_2000,
            0x1001_6000,
            0x5000_2000,
            0x1001_6000,
            0x1000_3006,
            1,
            0,
            0xc507,
            1,
            0x5000_3000,
            0x0100_0003,
            1
        ]
    );
}

#[test]
fn validate_all_jobs_before_writing_any_command() {
    let mut c = fresh();
    for bad in [
        Job {
            completions: 2,
            ..MME
        },
        Job {
            program: HBM | 1,
            ..MME
        },
        Job {
            program: 0x1001_6000_ffff_fc00,
            ..MME
        },
        Job {
            program_bytes: 8192,
            ..MME
        },
        Job {
            ecb: 0x5fff_fe00,
            ..MME
        },
        Job {
            ecb: 0x5000_0080,
            ..MME
        },
        Job {
            context: Some(0x1001_6000_5fff_ffe0),
            ..MME
        },
        Job {
            context: Some(0x1001_6000_6000_0000),
            ..MME
        },
        Job {
            context: None,
            ..MME
        },
        Job {
            completions: 0,
            ..MME
        },
        Job {
            completions: 0x4000 - 24,
            ..MME
        },
        Job {
            completions: u32::MAX,
            ..MME
        },
    ] {
        assert!(c.compute(0, CG, &[TPC, bad]).is_err(), "{bad:?}");
    }
    assert!(c.compute(0, CG, &[]).is_err());
    assert!(c.compute(0, CG, &[MME, MME]).is_err());
    assert!(
        c.compute(
            0,
            CG,
            &[Job {
                per_engine: true,
                ..TPC
            }]
        )
        .is_err()
    );
    assert!(c.compute(3, CG, &[MME]).is_err());
    assert!(
        c.compute(0, Completion { index: 16, ..CG }, &[MME])
            .is_err()
    );
    assert_eq!(c.finish(), Err(PacketError::Empty));
}

#[test]
fn pdma_batch_little_endian_addresses_and_cg() {
    let mut c = fresh();
    let a = Transfer {
        src: HOST,
        dst: SRAM,
        bytes: 256,
    };
    let b = Transfer {
        src: HOST + 256,
        dst: HBM,
        bytes: 512,
    };
    c.pdma(Direction::HostToDevice, CG, &[a, b]).unwrap();
    assert_eq!(
        c.finish().unwrap(),
        [
            0x6a8,
            0x80010,
            0,
            2,
            256,
            0x9000_0000,
            0xfff0_7800,
            0xfd00_0000,
            0x1000_ffff,
            512,
            0x9000_0100,
            0xfff0_7800,
            0x5000_0000,
            0x1001_6000
        ]
    );
    for (dir, dst, context) in [
        (Direction::DeviceToHost, HOST, 0x40000),
        (Direction::DeviceToDevice, HBM, 0x40020),
    ] {
        let mut c = fresh();
        c.pdma(
            dir,
            Completion { tdr: false, ..CG },
            &[Transfer {
                src: SRAM,
                dst,
                bytes: 0x0300_0000,
            }],
        )
        .unwrap();
        assert_eq!(
            c.finish().unwrap(),
            [
                0x4c8,
                context,
                0,
                2,
                0x0300_0000,
                0xfd00_0000,
                0x1000_ffff,
                dst as u32,
                (dst >> 32) as u32
            ]
        );
    }
}

#[test]
fn pdma_fails_closed_at_aperture_edges() {
    let a = Transfer {
        src: HOST,
        dst: HBM,
        bytes: 32,
    };
    let mut c = fresh();
    for bad in [
        Transfer { bytes: 0, ..a },
        Transfer { src: u64::MAX, ..a },
        Transfer {
            dst: 0x1000_ffff_ffff_fff0,
            ..a
        },
        Transfer {
            dst: 0x1001_ffff_ffff_fff0,
            ..a
        },
        Transfer {
            src: 0xfff0_77ff_fffe_fff0,
            ..a
        },
        Transfer {
            src: 0xfff0_77ff_ffff_1000,
            ..a
        },
        Transfer { src: HBM, ..a },
        Transfer { dst: HOST, ..a },
    ] {
        assert!(c.pdma(Direction::HostToDevice, CG, &[a, bad]).is_err());
    }
    assert!(c.pdma(Direction::HostToDevice, CG, &[a; 5]).is_err());
    assert!(c.pdma(Direction::DeviceToHost, CG, &[a]).is_err());
    assert!(
        c.pdma(
            Direction::DeviceToDevice,
            CG,
            &[Transfer { src: HBM + 16, ..a }]
        )
        .is_err()
    );
    assert_eq!(c.finish(), Err(PacketError::Empty));
}

#[test]
fn no_packet_crosses_a_firmware_fetch_for_any_pi() {
    for quantum in [1, 2, 4, 8, 16, 32, 64, 128, 256] {
        for pi in (0..256).step_by(quantum.max(4) as usize) {
            let mut c = Ccb::new(pi, 256, quantum).unwrap();
            c.compute(0, CG, &[MME, TPC]).unwrap();
            let w = c.finish().unwrap();
            let mut seen = vec![];
            let mut p = 0;
            while p < w.len() {
                let op = w[p] & 31;
                let len = match op {
                    5 => 1 + (w[p] >> 5) as usize,
                    6 | 7 => 3,
                    3 => 2,
                    9 => 2 + 2 * ((w[p] >> 5) & 7) as usize,
                    _ => panic!("unexpected opcode {op}"),
                };
                if op != 5 {
                    seen.push(op);
                }
                assert!((pi as usize + p * 4) % 256 + len * 4 <= 256);
                p += len;
            }
            assert_eq!(p, w.len());
            assert_eq!((p * 4) % quantum as usize, 0);
            assert_eq!(seen, [9, 9, 6, 7, 7, 3]);
        }
    }
    for (pi, cmd, q) in [
        (3, 256, 4),
        (4, 256, 8),
        (0, 512, 4),
        (0, 256, 0),
        (0, 256, 12),
    ] {
        assert!(Ccb::new(pi, cmd, q).is_err());
    }
}

#[test]
fn mapped_mme_monitor_plans_match_both_static_diagnostics() {
    let pool = SyncPool::new(0x1000_007f_fc50_0000, 512, 8, 640, 24).unwrap();
    assert_eq!(
        pool.signal(0).unwrap(),
        [0x8000_0001, 0xa300_0000, 0xfc50_0800, 0x1000_007f]
    );
    assert_eq!(
        pool.signal(1).unwrap(),
        [0x8000_0001, 0xa300_0000, 0xfc50_0804, 0x1000_007f]
    );
    assert_eq!(qman_fence3(), [0xc001_0001, 0x0800_0000]);
    for (diagnostic, destinations, data) in [
        (Some(2), [0xfc50_0808; 2], 0x8000_0001),
        (None, [0xfc0c_a2dc, 0xfc4c_a2dc], 1),
    ] {
        let plan = pool.monitor_plan(0, 0, 24, Group::Mme, diagnostic).unwrap();
        assert_eq!(
            plan.configuration(),
            &[
                (0x10a00 / 4, 0),
                (0x8a00 / 4, destinations[0]),
                (0xaa00 / 4, 0x1000_007f),
                (0xca00 / 4, data),
                (0x10a04 / 4, 0),
                (0x8a04 / 4, destinations[1]),
                (0xaa04 / 4, 0x1000_007f),
                (0xca04 / 4, data),
            ]
        );
        assert_eq!(
            plan.arms(),
            &[(0xea00 / 4, 0x0030_fe40), (0xea04 / 4, 0x0030_fe40)]
        );
    }
}

#[test]
fn mapped_offsets_are_words_and_extended_sob_index_is_preserved() {
    let pool = SyncPool::new(0x1000_007f_fc50_0000, 0x1000, 8, 1000, 4).unwrap();
    assert_eq!(
        pool.signal(3).unwrap(),
        [0x8000_0001, 0xa300_0000, 0xfc50_400c, 0x1000_007f]
    );
    let plan = pool.monitor_plan(3, 2, 24, Group::Mme, None).unwrap();
    for i in 0..2 {
        let row = 1002 + i;
        assert_eq!(plan.configuration()[4 * i], (0x10000 / 4 + row, 2 << 16));
        assert_eq!(plan.arms()[i], (0xe000 / 4 + row, 0x0030_f700));
    }
}

#[test]
fn mapped_tpc_plan_targets_24_unique_consumer_fences() {
    let pool = SyncPool::new(0x1000_007f_fc50_0000, 8191, 1, 2024, 24).unwrap();
    let plan = pool.monitor_plan(0, 0, 2, Group::Tpc, None).unwrap();
    assert_eq!(plan.configuration().len(), 24 * 4);
    assert_eq!(plan.arms().len(), 24);
    for (i, cfg) in plan.configuration().chunks_exact(4).enumerate() {
        let row = 2024 + i;
        let base = [0xfc00_a2dc, 0xfc20_a2dc, 0xfc40_a2dc, 0xfc60_a2dc][i / 6];
        assert_eq!(cfg[0], (0x10000 / 4 + row, 3 << 16));
        assert_eq!(cfg[1], (0x8000 / 4 + row, base + (i % 6) as u32 * 0x1_0000));
        assert_eq!(cfg[2], (0xa000 / 4 + row, 0x1000_007f));
        assert_eq!(cfg[3], (0xc000 / 4 + row, 1));
        assert_eq!(plan.arms()[i], (0xe000 / 4 + row, 0x0004_7fff));
    }
}

#[test]
fn sync_indices_are_pool_relative_and_cannot_wrap() {
    let base = 0x1000_007f_fc30_0000;
    for (addr, s, n, m, k) in [
        (base + 4, 0, 1, 0, 2),
        (base, 8192, 1, 0, 2),
        (base, 0, 1, 2047, 2),
        (base, 0, u32::MAX, 1, 1),
    ] {
        assert!(SyncPool::new(addr, s, n, m, k).is_err());
    }
    let pool = SyncPool::new(base, 0, 1, 0, 2).unwrap();
    assert!(pool.monitor_plan(0, 0, 0x7fff, Group::Mme, None).is_ok());
    for (s, m, target, group) in [
        (0, 1, 1, Group::Mme),
        (0, 0, 0, Group::Mme),
        (0, 0, 1 << 15, Group::Mme),
        (1, 0, 1, Group::Mme),
        (0, 0, 1, Group::Tpc),
        (0, u32::MAX, 1, Group::Mme),
    ] {
        assert!(pool.monitor_plan(s, m, target, group, None).is_err());
    }
    for invalid in [0, 1, u32::MAX] {
        assert!(
            pool.monitor_plan(0, 0, 1, Group::Mme, Some(invalid))
                .is_err()
        );
    }
}

#[test]
fn ordered_completion_adds_one_shared_prior_credit() {
    let cg = Completion {
        index: 1,
        tdr: true,
        force_order_inc: 1,
    };
    for (jobs, target) in [(&[MME][..], 5u32), (&[TPC][..], 25), (&[MME, TPC][..], 29)] {
        let mut c = Ccb::new(0, 256, 1).unwrap();
        c.compute(1, cg, jobs).unwrap();
        let w = c.finish().unwrap();
        let alloc = w[jobs.len() * 8];
        assert_eq!(alloc & 31, 6);
        assert_eq!((alloc >> 9) & 0x3fff, target);
        assert_eq!((alloc >> 5) & 15, 1);
    }
    for credit in [0x4000 - 4, u32::MAX] {
        let mut c = fresh();
        assert_eq!(
            c.compute(
                1,
                Completion {
                    force_order_inc: credit,
                    ..cg
                },
                &[MME]
            ),
            Err(PacketError::Completion)
        );
        assert!(c.words.is_empty());
    }
    let mut c = fresh();
    c.pdma(
        Direction::HostToDevice,
        Completion { index: 6, ..cg },
        &[Transfer {
            src: HOST,
            dst: HBM,
            bytes: 256,
        }],
    )
    .unwrap();
    c.pdma(
        Direction::DeviceToHost,
        Completion { index: 3, ..cg },
        &[Transfer {
            src: HBM,
            dst: HOST,
            bytes: 256,
        }],
    )
    .unwrap();
    let p = c.finish().unwrap();
    assert_eq!(&p[..4], &[0x6a8, 0x40010, 0, 6]);
    assert_eq!(&p[9..13], &[0x6c8, 0x40000, 0, 3]);
}
