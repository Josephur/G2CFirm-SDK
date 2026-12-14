// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use crate::arena::Arena;

mod axes;
mod images;

const POOL: u64 = 0x1001_6001_1000_0000;
const SHARED: u64 = 0x1001_6000_5000_0000;
const PAIR: Counters = Counters {
    sm_address: 0x1000_007f_fc50_0000,
    first: 512,
    count: 2,
};
const PLANE: Plane = Plane::dense(256, 120, 128, 32768, Turn::Clockwise);
const CG: u32 = 3 * 8192 + 1152;

fn span(start: u64, bytes: u64) -> Span {
    Arena::hbm(start, bytes).unwrap().backing()
}

fn queue() -> Path {
    Path::Queue {
        table: span(SHARED + 0x10000, 2048),
        cg_base: CG,
        cg_count: 128,
    }
}

fn plan(path: Path) -> Plan {
    Plan::new(span(POOL, 131072), PAIR, path, 4096).unwrap()
}

fn boot(rank: u32) -> (Ctrl, [u32; BOOT_WORDS]) {
    let mut words = [0; BOOT_WORDS];
    words[..9].copy_from_slice(&[
        MAGIC,
        ABI,
        rank,
        0,
        0x1001_6000,
        5,
        0x1001_6000,
        0,
        0x5000_f000 + rank * 256,
    ]);
    let cfg = &mut words[9..];
    cfg[..2].copy_from_slice(&[26, 3 * 8192 + 2048]);
    cfg[8..10].copy_from_slice(&[1, 2 * 8192 + 6]);
    cfg[17] = 2;
    cfg[19..22].copy_from_slice(&[rank, 2, 3 * 8192 + 1024]);
    cfg[23] = 384;
    let ready = Ctrl {
        magic: MAGIC,
        abi: ABI,
        caps: CAPS,
        state: STATE_READY,
        rank,
        arc: ARC_BASE + rank,
        heartbeat: 1024,
        ..Default::default()
    };
    (ready, words)
}

#[test]
fn a_shared_extension_keeps_tables_and_configuration_outside_every_image() {
    let mut workers = core::array::from_fn(|i| {
        let (c, mut w) = boot(i as u32);
        w[3] = 5;
        w[8] = 0x5200_f000 + i as u32 * 256;
        Boot::decode(c, w).unwrap()
    });
    let direct = plan(Path::Direct);
    direct.check_boot(&workers, [0; 2]).unwrap();
    let mut q = queue();
    if let Path::Queue { ref mut table, .. } = q {
        *table = span(SHARED + 0x200_0000, 2048);
    }
    plan(q).check_boot(&workers, [0; 2]).unwrap();
    assert!(plan(queue()).check_boot(&workers, [0; 2]).is_err());
    workers[0].aux[5] = IMAGE_END;
    direct.check_boot(&workers, [0; 2]).unwrap();
    workers[0].aux[5] -= 4;
    assert!(direct.check_boot(&workers, [0; 2]).is_err());
}

#[test]
fn both_boot_records_and_acknowledged_grants_are_checked_before_first_use() {
    let (c0, w0) = boot(0);
    let (c1, w1) = boot(1);
    let p = plan(queue());
    let workers = [Boot::decode(c0, w0).unwrap(), Boot::decode(c1, w1).unwrap()];
    p.check_boot(&workers, [0, 0]).unwrap();
    assert!(p.check_boot(&workers, [1, 0]).is_err());
    assert!(p.check_boot(&workers, [0, 1]).is_err());
    for i in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 17, 18, 26, 28, 29, 30, 32] {
        let mut bad = w1;
        bad[i] ^= 1;
        if let Ok(record) = Boot::decode(c1, bad) {
            assert!(p.check_boot(&[workers[0].clone(), record], [0; 2]).is_err());
        }
    }
    for cfg in [
        w0[8],
        w0[8] + 248,
        0x5001_0000 - 248,
        0x5001_07fc,
        0x5fff_ff08,
    ] {
        let mut bad = workers.clone();
        bad[1].aux[5] = cfg;
        assert!(p.check_boot(&bad, [0; 2]).is_err());
    }
    for bad in [
        Ctrl { ack: 1, ..c1 },
        Ctrl { ecr: 1, ..c1 },
        Ctrl { active: 1, ..c1 },
    ] {
        let w = Boot::decode(bad, w1).unwrap();
        assert!(p.check_boot(&[workers[0].clone(), w], [0; 2]).is_err());
    }
    for path in [queue(), Path::Direct] {
        let p = plan(path);
        for (rank, worker) in workers.iter().enumerate() {
            let rank = rank as u32;
            let grant = p.binding(rank).unwrap();
            let c = Ctrl {
                state: STATE_BOUND,
                seq: 1,
                ack: 1,
                mode: grant.mode,
                sob: grant.sob_base + rank,
                ..worker.ready
            };
            p.check_bound(rank, &c, 0).unwrap();
            assert!(p.check_bound(rank, &c, 1).is_err());
            assert!(
                p.check_bound(
                    rank,
                    &Ctrl {
                        sob: c.sob ^ 1,
                        ..c
                    },
                    0
                )
                .is_err()
            );
            assert!(
                p.check_bound(
                    rank,
                    &Ctrl {
                        mode: c.mode ^ 1,
                        ..c
                    },
                    0
                )
                .is_err()
            );
            assert!(p.check_bound(rank, &Ctrl { ack: 0, ..c }, 0).is_err());
        }
    }
}

#[test]
fn enforces_both_lanes_windows_counters_and_table() {
    let data = span(POOL, 131072);
    for (first, count) in [(0, 2), (333, 2), (512, 1), (8191, 2), (334, u32::MAX)] {
        assert!(
            Plan::new(
                data,
                Counters {
                    first,
                    count,
                    ..PAIR
                },
                Path::Direct,
                1
            )
            .is_err()
        );
    }
    for (address, size) in [
        (POOL + 4, 131072),
        (POOL, 131071),
        (POOL, 1024),
        (0x1001_6000_ffff_8000, 131072),
        (0x1001_6000_0000_0000, 1u64 << 32),
    ] {
        assert!(Plan::new(span(address, size), PAIR, Path::Direct, 1).is_err());
    }
    assert!(Plan::new(data, PAIR, queue(), 0).is_err());
    assert!(Plan::new(span(SHARED, 131072), PAIR, queue(), 1).is_err());
    for (base, size, cg_base, cg_count) in [
        (SHARED, 1024, CG, 128),
        (SHARED + 128, 2048, CG, 128),
        (SHARED + 0x0fff_ff00, 2048, CG, 128),
        (SHARED, 2048, CG, 0),
        (SHARED, 2048, CG, 257),
        (SHARED, 2048, CG + 1, 128),
        (SHARED, 2048, CG, 127),
        (SHARED, 2048, CG, 256),
        (SHARED, 2048, u32::MAX, 2),
    ] {
        let path = Path::Queue {
            table: span(base, size),
            cg_base,
            cg_count,
        };
        assert!(Plan::new(data, PAIR, path, 1).is_err());
    }
    let p = plan(queue());
    p.check_windows(0x1001_6000_0000_0000, SHARED).unwrap();
    for (binary, shared) in [
        (POOL, SHARED),
        (POOL - 0x1000_0000, SHARED + 1),
        (0, SHARED),
        (SHARED, SHARED),
        (0x1001_6000_0000_0000, SHARED + 0x1_0000_0000),
    ] {
        assert_eq!(p.check_windows(binary, shared), Err(Error::Ownership));
    }
    assert_eq!(p.binding(2), Err(Error::Binding));
}

#[test]
fn final_row_and_each_guard_count_toward_the_lane() {
    let p = plan(Path::Direct);
    let b = p.binding(1).unwrap();
    let mut r = p.request(1, MAX_JOBS, PLANE).unwrap();
    assert_eq!(r.seq, 32768);
    assert!(p.request(1, 0, PLANE).is_err());
    assert!(p.request(1, MAX_JOBS + 1, PLANE).is_err());
    assert!(p.request(1, u32::MAX, PLANE).is_err());
    for value in [0, 1, 127, 129, 65536, u32::MAX] {
        assert!(!Request { src: value, ..r }.valid(&b, 32768));
        assert!(!Request { dst: value, ..r }.valid(&b, 32768));
    }
    for bad in [
        Request { width: 0, ..r },
        Request { height: 121, ..r },
        Request { width: 264, ..r },
        Request { height: 128, ..r },
        Request {
            src_stride: 512,
            ..r
        },
        Request {
            dst_stride: 128,
            ..r
        },
        Request { seq: 0, ..r },
        Request { end_seq: 0, ..r },
        Request { rank: 0, ..r },
        Request { turn: 3, ..r },
        Request {
            reserved: [0, 0, 0, 0, 0, 1],
            ..r
        },
    ] {
        assert!(!bad.valid(&b, 32768));
    }
    r.dst = 128 + 256 * 121 + 2 * GUARD;
    assert!(r.valid(&b, 32768));
    r.dst -= ALIGNMENT;
    assert!(!r.valid(&b, 32768)); // final row padding crosses output guard
    r.dst = 128;
    r.src = 65536 - (256 * 121 + GUARD);
    assert!(r.valid(&b, 32768));
    r.src += ALIGNMENT;
    assert!(!r.valid(&b, 32768));
    r.src = 128;
    r.dst = 65536 - (256 * 120 + GUARD);
    assert!(r.valid(&b, 32768));
    r.dst += ALIGNMENT;
    assert!(!r.valid(&b, 32768));
}

#[test]
fn padded_pitch_guards_and_stride_products_are_bounded() {
    let plan = plan(queue());
    let p = Plane {
        src_stride: 256,
        dst_stride: 384,
        ..Plane::dense(24, 16, 32768, 128, Turn::CounterClockwise)
    };
    let mut before = vec![0x7b; 65536];
    let mut after = before.clone();
    for y in 0..16 {
        for x in 0..24 {
            let value = (31 * x + 127 * y) as u8;
            let src = 32768 + y * 256 + x;
            before[src] = value;
            after[src] = value;
            after[128 + (23 - x) * 384 + y] = value;
        }
    }
    plan.check_readback(1, p, &before, &after).unwrap();
    for i in [
        127,
        128,
        143,
        144,
        511,
        512,
        8975,
        8976,
        32768 + 15 * 256 + 24,
        65535,
    ] {
        after[i] ^= 1;
        assert!(plan.check_readback(1, p, &before, &after).is_err());
        after[i] ^= 1;
    }
    let big = Plan::new(
        span(0x1001_6001_0000_0000, 0xffff_ff00),
        PAIR,
        Path::Direct,
        1,
    )
    .unwrap();
    let p = Plane {
        dst_stride: MAX_STRIDE,
        ..PLANE
    };
    big.request(1, 1, p).unwrap();
    for bad in [
        Plane {
            src_stride: 128,
            ..p
        },
        Plane {
            dst_stride: MAX_STRIDE + 128,
            ..p
        },
        Plane {
            src_stride: 0x8000_0000,
            ..p
        },
        Plane {
            dst_stride: u32::MAX,
            ..p
        },
    ] {
        assert!(big.request(1, 1, bad).is_err());
    }
}

#[test]
fn reference_and_inverse_packet_model_match_all_supported_planes() {
    let plan = plan(Path::Direct);
    let mut count = 0;
    for width in (8..=256).step_by(8) {
        for height in (8..=120).step_by(8) {
            let input: Vec<u8> = (0..width * height)
                .map(|i: u32| i.wrapping_mul(0x9e37_79b9).rotate_left(9) as u8)
                .collect();
            for rank in 0..2 {
                for turn in [Turn::Clockwise, Turn::CounterClockwise] {
                    let p = Plane::dense(width, height, 128, 32768, turn);
                    let words = plan.packet(rank, 1, p).unwrap();
                    let expected = plan.reference(rank, p, &input).unwrap();
                    assert_eq!(
                        plan.model_packet(rank, p, &input, &words).unwrap(),
                        expected
                    );
                    count += 1;
                }
            }
        }
    }
    assert_eq!(count, 1920);
}

#[test]
fn decoder_rejects_every_one_bit_change_and_both_truncated_ends() {
    let plan = plan(Path::Direct);
    let p = Plane::dense(16, 8, 128, 32768, Turn::Clockwise);
    let input = [0x54; 128];
    let mut q = plan.packet(1, 1, p).unwrap();
    for i in 0..q.len() {
        for bit in 0..32 {
            q[i] ^= 1 << bit;
            assert_eq!(
                plan.model_packet(1, p, &input, &q),
                Err(Error::Program),
                "word {i} bit {bit}"
            );
            q[i] ^= 1 << bit;
        }
    }
    assert!(plan.model_packet(1, p, &input, &q[1..]).is_err());
    assert!(plan.model_packet(1, p, &input, &q[..121]).is_err());
    assert!(plan.model_packet(0, p, &input, &q).is_err());
}

#[test]
fn full_lane_oracle_detects_scribbles_and_checks_both_directions() {
    let plan = plan(Path::Direct);
    let before: Vec<u8> = (0..65536).map(|i| (i * 67 + i / 13) as u8).collect();
    for turn in [Turn::Clockwise, Turn::CounterClockwise] {
        let p = Plane::dense(16, 8, 128, 32768, turn);
        let src = &before[128..256];
        let mut after = before.clone();
        after[32768..32896].copy_from_slice(&plan.reference(0, p, src).unwrap());
        assert_eq!(
            after[32768],
            if turn == Turn::Clockwise {
                src[112]
            } else {
                src[15]
            }
        );
        plan.check_readback(0, p, &before, &after).unwrap();
        for idx in [0, 127, 128, 256, 32767, 32768, 32895, 32896, 65535] {
            after[idx] ^= 1;
            assert_eq!(
                plan.check_readback(0, p, &before, &after),
                Err(Error::Readback)
            );
            after[idx] ^= 1;
        }
    }
}

#[test]
fn scheduler_table_programs_and_private_sobs_match_one_ranked_wd() {
    let direct = plan(Path::Direct);
    let plan = plan(queue());
    let turns = [
        PLANE,
        Plane {
            turn: Turn::CounterClockwise,
            ..PLANE
        },
    ];
    let table = plan.table(1, turns).unwrap();
    for (rank, plane) in turns.into_iter().enumerate() {
        let program = &table[rank * 128..rank * 128 + 116];
        let mut packet = plan.packet(rank as u32, 1, plane).unwrap();
        assert_eq!(packet[116], 0xfc50_0800 + rank as u32 * 4);
        assert_eq!(packet[118..], [0x8000_0001, 0x81b1_5400, 1, 0x81b2_0400]);
        packet[115] |= 0x4000_0000;
        assert_eq!(program, &packet[..116]);
        let static_list = &table[384 + 64 * rank..384 + 64 * (rank + 1)];
        assert_eq!(
            static_list[..5],
            [0x10020, 0x21d0_fe15, 512 * rank as u32, 0x101, 0x7601]
        );
        assert!(static_list[5..].iter().all(|&v| v == 0));
    }
    assert_eq!(table[256..260], [0x103, 0, 0, 0]);
    assert_eq!(table[320..326], [0x10020, 0x101, 0x1053, 0, 0x32, 0x7401]);
    assert!(table[326..384].iter().all(|&v| v == 0));
    let cg = Completion {
        index: 1,
        tdr: true,
        force_order_inc: 1,
    };
    let chunk = plan.scheduler_chunk(1, cg, 2).unwrap();
    assert_eq!(
        chunk[..17],
        [
            0x0210_0169,
            3,
            0x5001_0000,
            0x1001_6000,
            0x5001_0000,
            0x1001_6000,
            0x5001_0400,
            0x1001_6000,
            0x1180_0626,
            3,
            0,
            0x0000_cc87,
            0x0001_0001,
            0x5001_0500,
            0x0100_0023,
            3,
            0x5e5
        ]
    );
    assert!(chunk[17..].iter().all(|&w| w == 0));
    assert!(plan.scheduler_chunk(3, cg, 2).is_err());
    assert!(plan.scheduler_chunk(1, cg, 1).is_err());
    assert!(
        plan.scheduler_chunk(1, Completion { index: 16, ..cg }, 2)
            .is_err()
    );
    assert!(
        plan.scheduler_chunk(
            1,
            Completion {
                force_order_inc: 0x3ffe,
                ..cg
            },
            2
        )
        .is_err()
    );
    assert!(direct.table(1, turns).is_err());
    assert!(direct.scheduler_chunk(1, cg, 2).is_err());
}

#[test]
fn terminal_readback_requires_physical_counter_exact_state_and_correct_barrier() {
    for path in [Path::Direct, queue()] {
        let p = plan(path);
        let direct = matches!(path, Path::Direct);
        let seq = if direct { 3 } else { 1 };
        let c = Ctrl {
            magic: MAGIC,
            abi: ABI,
            caps: CAPS,
            state: STATE_BOUND,
            arc: 44,
            rank: 1,
            seq,
            ack: seq,
            mode: u32::from(direct),
            issued: 2,
            completed: 2,
            sob: 16897,
            raw: 2,
            last_cg: if direct { 0 } else { CG },
            packet_bytes: 488,
            queue_words: if direct { 0 } else { 26 },
            header: if direct { 0 } else { CG << 5 },
            polls: 1,
            ..Default::default()
        };
        p.check_terminal(1, 2, &c, 2).unwrap();
        for bad in [
            Ctrl { issued: 3, ..c },
            Ctrl { active: 2, ..c },
            Ctrl { rank: 0, ..c },
            Ctrl { header: 1, ..c },
            Ctrl { completed: 1, ..c },
            Ctrl {
                fault: FAULT_TRAP,
                ..c
            },
            Ctrl { seq: 4, ..c },
            Ctrl { ack: 0, ..c },
            Ctrl { raw: 3, ..c },
            Ctrl { sob: 16896, ..c },
            Ctrl { polls: 4097, ..c },
            Ctrl { ecr: 1, ..c },
            Ctrl {
                last_cg: CG + 128,
                ..c
            },
            Ctrl {
                queue_words: 13,
                ..c
            },
        ] {
            assert!(p.check_terminal(1, 2, &bad, 2).is_err());
        }
        assert!(p.check_terminal(1, 2, &c, 1).is_err());
    }
}

#[test]
fn only_the_granted_compute_stream_can_target_its_completion_group() {
    for chosen in 0..3 {
        let grant = plan(Path::Queue {
            table: span(SHARED + 0x10000, 2048),
            cg_base: 3 * 8192 + 1024 + 128 * chosen,
            cg_count: 128,
        });
        for stream in 0..3 {
            for index in 0..3 {
                let cg = Completion {
                    index,
                    force_order_inc: 1,
                    tdr: true,
                };
                assert_eq!(
                    grant.scheduler_chunk(stream, cg, 2).is_ok(),
                    stream == chosen && index == stream
                );
            }
        }
    }
}

fn stock(stream: u32) -> Plan {
    Plan::stock_queue(
        span(POOL, 131072),
        PAIR,
        span(0x1001_6001_5300_1000, 2048),
        3 * 8192 + 1024 + stream * 128,
        128,
        4096,
    )
    .unwrap()
}

#[test]
fn stock_queue_requires_its_own_boot_capability_on_both_ranks() {
    let p = stock(1);
    let mut pair = std::array::from_fn(|i| {
        let (mut c, words) = boot(i as u32);
        assert!(Boot::decode_stock(c, words).is_err());
        c.caps = 0x7f;
        assert!(Boot::decode(c, words).is_err());
        let mut record = words;
        record[6] += 1;
        Boot::decode_stock(c, record).unwrap()
    });
    p.check_boot(&pair, [0; 2]).unwrap();
    pair[1].ready.caps = CAPS;
    assert!(p.check_boot(&pair, [0; 2]).is_err());
    pair[1].ready.caps = CAPS_STOCK | 128;
    assert!(p.check_boot(&pair, [0; 2]).is_err());
}

#[test]
fn stock_scheduler_and_engine_words_match_the_independent_qemu_capture() {
    use crate::packets::Ccb;
    let p = stock(1);
    let cg = Completion {
        index: 1,
        tdr: true,
        force_order_inc: 1,
    };
    // Pinned scheduler, compute1 slot 0 and SO set 1. The four opcode
    // handlers ran independently of this encoder on fake RAM in QEMU.
    let sched = [
        0x0210_0169,
        3,
        0x5300_1000,
        0x1001_6001,
        0x5300_1000,
        0x1001_6001,
        0x5300_1400,
        0x1001_6001,
        0x1380_0626,
        3,
        0,
        0xcc87,
        0x10001,
        0x5300_1500,
        0x0100_0023,
        3,
        0x5e5,
    ];
    let q0 = [
        0x0210_0163,
        0x5300_1000,
        0x1001_6001,
        0x5300_1000,
        0x1001_6001,
        0x5300_1400,
        0x1001_6001,
        0x02c9_0021,
        0x8000,
        0xcc82,
        0x10001,
        0x5300_1500,
        0xc9000,
    ];
    let words = p.scheduler_chunk(1, cg, 2).unwrap();
    assert_eq!(words[..sched.len()], sched);
    assert_eq!(words[sched.len()..], [0; 47]);
    p.check_stock_words(1, &q0).unwrap();
    for length in 0..13 {
        assert!(p.check_stock_words(1, &q0[..length]).is_err());
    }
    assert!(p.check_stock_words(1, &[0; 14]).is_err());
    assert!(plan(queue()).check_stock_words(1, &q0).is_err());
    for i in 0..13 {
        for bit in 0..32 {
            let mut changed = q0;
            changed[i] ^= 1 << bit;
            assert_eq!(
                p.check_stock_words(1, &changed).is_ok(),
                i == 7 && (5..=8).contains(&bit),
                "word {i}, bit {bit}"
            );
        }
    }
    for pi in [0, 256, 65536 - 256, 65536, 32766 * 256] {
        let mut ccb = Ccb::new(pi, 256, 1).unwrap().rot(&p, 1, cg, 2).unwrap();
        assert!(
            ccb.pdma(crate::packets::Direction::HostToDevice, cg, &[])
                .is_err()
        );
        assert_eq!(ccb.finish().unwrap(), words);
    }
    let empty = || Ccb::new(0, 256, 1).unwrap();
    assert!(Ccb::new(4, 256, 1).unwrap().rot(&p, 1, cg, 2).is_err());
    assert!(empty().rot(&plan(queue()), 1, cg, 2).is_err());
    assert!(
        empty()
            .rot(&p, 1, cg, 2)
            .unwrap()
            .rot(&p, 1, cg, 2)
            .is_err()
    );
    assert!(empty().rot(&p, 0, cg, 2).is_err());
    assert!(empty().rot(&p, 1, cg, 1).is_err());
    assert!(
        empty()
            .rot(&p, 1, Completion { tdr: false, ..cg }, 2)
            .is_err()
    );
    assert!(
        empty()
            .rot(
                &p,
                1,
                Completion {
                    force_order_inc: 0,
                    ..cg
                },
                2
            )
            .is_err()
    );
}

#[test]
fn stock_wire_rejects_cross_job_ids_and_wraps_only_the_cg_ring() {
    for stream in 0..3 {
        let p = stock(stream);
        assert!(p.stock_cg(0).is_err());
        assert!(p.stock_cg(MAX_JOBS + 1).is_err());
        for job in 1..=MAX_JOBS {
            let slot = 25600 + stream * 128 + (job - 1) % 128;
            let mut q = [
                0x0210_0163,
                0x5300_1000,
                0x1001_6001,
                0x5300_1000,
                0x1001_6001,
                0x5300_1400,
                0x1001_6001,
                0x0200_0001 + slot * 512 + job % 16 * 32,
                stream * 32768,
                0xcc02 + stream * 128,
                0x10001,
                0x5300_1500,
                slot * 32,
            ];
            p.check_stock_words(job, &q).unwrap();
            q[12] ^= 32;
            assert!(p.check_stock_words(job, &q).is_err());
            q[7] ^= 512;
            assert!(p.check_stock_words(job, &q).is_err());
        }
    }
}

#[test]
fn blocked_reference_and_zero_alloc_packet_verify_match_naive_oracle_and_reject_corruptions() {
    let p = plan(Path::Direct);
    let mut reused = Vec::new();
    for (w, h) in [(8, 8), (8, 120), (256, 8), (136, 72), (256, 120)] {
        let len = (w * h) as usize;
        let input: Vec<u8> = (0..len)
            .map(|i| (i.wrapping_mul(131) ^ (i >> 3) ^ 0x5a) as u8)
            .collect();
        for rank in 0..2 {
            for turn in [Turn::Clockwise, Turn::CounterClockwise] {
                let plane = Plane::dense(w, h, 128, 32768, turn);
                let mut naive = vec![0u8; len];
                for y in 0..h as usize {
                    for x in 0..w as usize {
                        let dst = match turn {
                            Turn::Clockwise => x * h as usize + (h as usize - 1 - y),
                            Turn::CounterClockwise => (w as usize - 1 - x) * h as usize + y,
                        };
                        naive[dst] = input[y * w as usize + x];
                    }
                }
                p.reference_into(rank, plane.into(), &input, &mut reused)
                    .unwrap();
                assert_eq!(reused, naive);
                let words = p.packet(rank, 1, plane).unwrap();
                p.verify_packet_model(rank, plane.into(), &input, &words, &reused)
                    .unwrap();
                assert_eq!(p.model_packet(rank, plane, &input, &words).unwrap(), naive);
                for idx in [0, 7, 8, len / 2, len - 9, len - 1] {
                    reused[idx] ^= 1;
                    assert_eq!(
                        p.verify_packet_model(rank, plane.into(), &input, &words, &reused),
                        Err(Error::Program)
                    );
                    reused[idx] ^= 1;
                }
                assert_eq!(
                    p.verify_packet_model(rank, plane.into(), &input, &words, &reused[..len - 1]),
                    Err(Error::Program)
                );
                assert_eq!(
                    p.verify_packet_model(rank, plane.into(), &input[..len - 1], &words, &reused),
                    Err(Error::Program)
                );
            }
        }
    }
    // Exhaustive single-bit packet mutations against verify_packet_model.
    let plane = Plane::dense(16, 16, 128, 32768, Turn::CounterClockwise);
    let input: Vec<u8> = (0..256).map(|i| i as u8).collect();
    let expected = p.reference(1, plane, &input).unwrap();
    let mut words = p.packet(1, 1, plane).unwrap();
    for i in 0..words.len() {
        for bit in 0..32 {
            words[i] ^= 1 << bit;
            assert_eq!(
                p.verify_packet_model(1, plane.into(), &input, &words, &expected),
                Err(Error::Program)
            );
            words[i] ^= 1 << bit;
        }
    }
}

#[test]
fn check_lane_dense_and_strided_reject_every_poison_and_guard_corruption() {
    let p = plan(Path::Direct);
    for (plane, is_dense) in [
        (Plane::dense(24, 16, 128, 32768, Turn::Clockwise), true),
        (
            Plane {
                src_stride: 256,
                dst_stride: 128,
                ..Plane::dense(24, 16, 32768, 128, Turn::CounterClockwise)
            },
            false,
        ),
    ] {
        let len = (plane.width * plane.height) as usize;
        let input: Vec<u8> = (0..len).map(|i| (i * 37 + 11) as u8).collect();
        let mut expected = p.reference(0, plane, &input).unwrap();
        let mut before = vec![0x6c; 65536];
        for (y, row) in input.chunks_exact(plane.width as usize).enumerate() {
            let at = (plane.src + y as u32 * plane.src_stride) as usize;
            before[at..at + row.len()].copy_from_slice(row);
        }
        let mut after = before.clone();
        for (y, row) in expected.chunks_exact(plane.height as usize).enumerate() {
            let at = (plane.dst + y as u32 * plane.dst_stride) as usize;
            for (j, &b) in row.iter().enumerate() {
                before[at + j] = !b;
                after[at + j] = b;
            }
        }
        p.check_lane(0, plane.into(), &before, &after, Some(&expected))
            .unwrap();
        // Simultaneous corruption of expected + after must still fail the poison complement check.
        let dst0 = plane.dst as usize;
        for off in [0, 7, 8, 15] {
            let mut bad_exp = expected.clone();
            let mut bad_after = after.clone();
            bad_exp[off] ^= 1;
            bad_after[dst0 + off] ^= 1;
            assert_eq!(
                p.check_lane(0, plane.into(), &before, &bad_after, Some(&bad_exp)),
                Err(Error::Readback),
                "dense={is_dense} off={off}"
            );
        }
        // Corrupting any byte outside dst fails.
        for idx in [
            0,
            plane.src as usize - 1,
            plane.src as usize,
            plane.dst as usize - 1,
            if is_dense {
                plane.dst as usize + len
            } else {
                plane.dst as usize + plane.height as usize
            },
            65535,
        ] {
            after[idx] ^= 1;
            assert_eq!(
                p.check_lane(0, plane.into(), &before, &after, Some(&expected)),
                Err(Error::Readback)
            );
            after[idx] ^= 1;
        }
        expected.pop();
        assert_eq!(
            p.check_lane(0, plane.into(), &before, &after, Some(&expected)),
            Err(Error::Readback)
        );
    }
}
