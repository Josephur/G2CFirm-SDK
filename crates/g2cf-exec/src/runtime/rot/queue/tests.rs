// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use std::sync::atomic::{AtomicU32, Ordering};

const BASE: u32 = 3 * 8192 + 1152;

#[test]
fn images_and_individual_jobs_share_the_remaining_transfer_budget() {
    let end = u64::MAX;
    assert_eq!(pair_budget(false, 0, 0, 0), MAX_JOBS);
    assert_eq!(pair_budget(true, 0, 0, 0), 0);
    assert_eq!(pair_budget(false, MAX_JOBS, 0, 0), 0);
    assert_eq!(pair_budget(false, u32::MAX, 0, 0), 0);
    for jobs in [1, 2, 7, 128, 537, MAX_JOBS] {
        let tx = end - u64::from(jobs) * 2;
        let rx = end - u64::from(jobs) * 4;
        assert_eq!(pair_budget(false, 0, tx, rx), jobs);
        assert_eq!(pair_budget(false, 0, tx + 1, 0), jobs - 1);
        assert_eq!(pair_budget(false, 0, 0, rx + 1), jobs - 1);
        assert_eq!(pair_budget(false, MAX_JOBS - jobs + 1, tx, rx), jobs - 1);
    }
}

fn plan() -> Plan {
    let data = Arena::hbm(0x1001_6001_1000_0000, DATA as u64)
        .unwrap()
        .backing();
    let table = Arena::hbm(0x1001_6000_5200_0400, 2048).unwrap().backing();
    Plan::stock_queue(
        data,
        Counters {
            sm_address: 0x1000_007f_fc50_0000,
            first: sync::SOB,
            count: 8,
        },
        table,
        BASE,
        128,
        POLL_BUDGET,
    )
    .unwrap()
}

#[test]
fn only_the_bound_compute1_ring_and_exact_counter_are_admitted() {
    let handle = std::ptr::NonNull::<u8>::dangling().as_ptr().cast();
    let info = StreamInfo {
        index: 1,
        command_alignment: 256,
        submission_alignment: 1,
        scheduler_handle: handle,
        control_core_buffer: handle,
        ..Default::default()
    };
    let cg = CompletionGroupInfoV3 {
        index_in_scheduler: 1,
        scheduler_handle: handle,
        sm: 3,
        sm_base_addr: 0x1000_007f_fc70_0000,
        sos_base: 1152,
        sos_num: 128,
        tdr_enabled: 1,
        force_order: 1,
        force_order_inc_value: 1,
        ..Default::default()
    };
    assert_eq!(cg_base(&info, &cg, 0).unwrap(), BASE);
    for n in [1, 127, 128, 129, 255, 256, 257, 1920, MAX_JOBS] {
        let live = StreamInfo {
            current_pi: n * 256,
            ..info
        };
        let done = CompletionGroupInfoV3 {
            current_value: u64::from(n),
            ..cg
        };
        assert_eq!(cg_base(&live, &done, n).unwrap(), BASE);
        assert!(cg_base(&live, &done, n - 1).is_err());
        assert!(cg_base(&info, &done, n).is_err());
        assert!(cg_base(&live, &cg, n).is_err());
    }
    for wrong in [
        StreamInfo { index: 2, ..info },
        StreamInfo {
            scheduler_handle: std::ptr::null_mut(),
            ..info
        },
        StreamInfo {
            control_core_buffer: std::ptr::null_mut(),
            ..info
        },
        StreamInfo {
            is_direct_mode: 1,
            ..info
        },
        StreamInfo {
            submission_alignment: 4,
            ..info
        },
        StreamInfo {
            command_alignment: 128,
            ..info
        },
    ] {
        assert!(cg_base(&wrong, &cg, 0).is_err());
    }
    for wrong in [
        CompletionGroupInfoV3 {
            scheduler_handle: std::ptr::null_mut(),
            ..cg
        },
        CompletionGroupInfoV3 {
            index_in_scheduler: 0,
            ..cg
        },
        CompletionGroupInfoV3 { sm: 2, ..cg },
        CompletionGroupInfoV3 {
            sm_base_addr: 0,
            ..cg
        },
        CompletionGroupInfoV3 { sos_num: 64, ..cg },
        CompletionGroupInfoV3 {
            sos_base: 1024,
            ..cg
        },
        CompletionGroupInfoV3 {
            force_order: 0,
            ..cg
        },
        CompletionGroupInfoV3 {
            force_order_inc_value: 0,
            ..cg
        },
        CompletionGroupInfoV3 {
            tdr_enabled: 0,
            ..cg
        },
        CompletionGroupInfoV3 {
            num_slave_schedulers: 1,
            ..cg
        },
        CompletionGroupInfoV3 {
            is_direct_mode: 1,
            ..cg
        },
    ] {
        assert!(cg_base(&info, &wrong, 0).is_err());
    }
}

fn done(n: u32) -> [Ctrl; 2] {
    let id = BASE + (n - 1) % 128;
    std::array::from_fn(|i| Ctrl {
        magic: MAGIC,
        abi: ABI,
        caps: CAPS_STOCK,
        state: STATE_BOUND,
        arc: ARC_BASE + i as u32,
        rank: i as u32,
        seq: 1,
        ack: 1,
        issued: n,
        completed: n,
        raw: n,
        sob: 2 * 8192 + sync::SOB + i as u32,
        last_cg: id,
        queue_words: n * 13,
        header: id << 5,
        polls: 2,
        packet_bytes: PACKET_BYTES,
        ..Default::default()
    })
}

#[test]
fn independent_sm2_evidence_and_stable_ranked_queue_receipts_are_required() {
    let p = plan();
    for n in [1, 2, 128, 129, MAX_JOBS] {
        let good = done(n);
        let mut moving = good;
        moving[1].heartbeat += 1;
        assert!(workers_done(&p, n, good, moving, totals(n)));
        for i in 0..8 {
            let mut raw = totals(n);
            raw[i] += 1;
            assert!(!workers_done(&p, n, good, good, raw));
        }
        for (i, c) in good.into_iter().enumerate() {
            let other = c.last_cg ^ 1;
            for wrong in [
                Ctrl { caps: CAPS, ..c },
                Ctrl {
                    mode: MODE_DIRECT,
                    ..c
                },
                Ctrl {
                    state: STATE_RUNNING,
                    ..c
                },
                Ctrl {
                    fault: FAULT_QUEUE,
                    ..c
                },
                Ctrl {
                    seq: 2,
                    ack: 2,
                    ..c
                },
                Ctrl { active: n, ..c },
                Ctrl { issued: n - 1, ..c },
                Ctrl { raw: n - 1, ..c },
                Ctrl {
                    completed: n - 1,
                    ..c
                },
                Ctrl {
                    queue_words: n * 13 - 1,
                    ..c
                },
                Ctrl {
                    last_cg: other,
                    header: other << 5,
                    ..c
                },
                Ctrl { header: 0, ..c },
                Ctrl {
                    rank: 1 - c.rank,
                    ..c
                },
                Ctrl {
                    packet_bytes: 0,
                    ..c
                },
                Ctrl {
                    sob: c.sob ^ 1,
                    ..c
                },
                Ctrl { efa: 1, ..c },
            ] {
                let mut bad = good;
                bad[i] = wrong;
                assert!(!workers_done(&p, n, bad, bad, totals(n)));
                assert!(!workers_done(&p, n, bad, good, totals(n)));
            }
        }
    }
}

#[test]
fn packed_inputs_and_complete_guarded_table_before_and_after_wrap() {
    let plan = plan();
    let mut planes = [
        Plane::dense(16, 8, 128, 65536, Turn::Clockwise),
        Plane::dense(8, 24, 65536, 128, Turn::CounterClockwise),
    ];
    planes[1].src_stride = 256;
    planes[1].dst_stride = 128;
    let a = [0x77; 128];
    let b: Vec<_> = (0..192).collect();
    let rows: [&[u8]; 2] = [&a, &b];
    assert!(Job::build(&plan, 1, planes, Some([&a[1..], &b])).is_err());
    assert!(Job::build(&plan, 1, planes, Some([&a, &a])).is_err());
    for n in [1, 129, 257, MAX_JOBS] {
        let bytes = page(&plan, n, planes).unwrap();
        assert_eq!(bytes[..1024], [0x97 ^ n as u8; 1024]);
        assert_eq!(bytes[3072..], bytes[..1024]);
        assert_eq!(bytes[2048..2052], 0x103u32.to_le_bytes());
        let job = Job::build(&plan, n, planes, Some(rows)).unwrap();
        let mut result = job.before.clone();
        assert!(job.result(&plan, n, &result).is_err());
        for (i, p) in planes.into_iter().enumerate() {
            for y in 0..p.height {
                for x in 0..p.width {
                    let dst = if i == 0 {
                        x * p.dst_stride + p.height - 1 - y
                    } else {
                        (p.width - 1 - x) * p.dst_stride + y
                    };
                    result[i * LANE + (p.dst + dst) as usize] = rows[i][(y * p.width + x) as usize];
                }
            }
        }
        let got = job.result(&plan, n, &result).unwrap();
        assert_eq!(got.ordinal, n);
        assert_eq!(got.cg_sob, BASE + (n - 1) % 128);
        assert_eq!(got.outputs[0], a);
        assert_eq!(got.outputs[1], plan.reference(1, planes[1], &b).unwrap());
        for index in [0, 128, 65536, LANE - 1, LANE + 128 + 24, DATA - 1] {
            result[index] ^= 1;
            assert!(job.result(&plan, n, &result).is_err());
            result[index] ^= 1;
        }
    }
}

#[test]
fn reused_lanes_are_reinitialized_and_readback_checks_are_independent() {
    let hw = plan();
    let mut lanes = vec![0xff; DATA];
    let ptr = lanes.as_ptr();
    for n in [1, 128, 129, MAX_JOBS] {
        let planes = [
            Plane::dense(16, 8, 128, 65536, Turn::Clockwise),
            Plane::dense(8, 16, 65536, 128, Turn::CounterClockwise),
        ];
        let a: Vec<u8> = (0..128).map(|i| i ^ n as u8).collect();
        let b = [0; 128];
        let mut job = Job::prepare(&hw, n, planes, Some([&a, &b]), lanes).unwrap();
        assert_eq!(job.before.as_ptr(), ptr);
        let fresh = Job::build(&hw, n, planes, Some([&a, &b])).unwrap();
        assert_eq!(job.before, fresh.before);
        let mut after = job.before.clone();
        for (i, p) in planes.into_iter().enumerate() {
            let range = i * LANE..(i + 1) * LANE;
            let begin = i * LANE + p.dst as usize;
            after[begin..begin + 128].copy_from_slice(&job.expected[i]);
            hw.check_readback(i as u32, p, &job.before[range.clone()], &after[range])
                .unwrap();
        }
        let got = job.result(&hw, n, &after).unwrap();
        assert_eq!(got.outputs, fresh.expected);
        job.expected[0][0] ^= 1;
        assert!(job.result(&hw, n, &after).is_err());
        after[65536] ^= 1;
        // A matching corruption of the returned row and saved reference
        // must still disagree with the independently staged poison.
        assert!(job.result(&hw, n, &after).is_err());
        job.expected[0].clear();
        assert!(job.result(&hw, n, &after).is_err());
        lanes = job.before;
    }
}

#[test]
fn a_failed_or_unwinding_publication_runs_retention_before_unmapping() {
    static LIFE: AtomicU32 = AtomicU32::new(0);
    struct Mapping;
    impl Drop for Mapping {
        fn drop(&mut self) {
            LIFE.fetch_add(2, Ordering::SeqCst);
        }
    }
    fn witness(_: &'static str, _: u32) {
        LIFE.fetch_add(
            if LIFE.load(Ordering::SeqCst) == 0 {
                1
            } else {
                100
            },
            Ordering::SeqCst,
        );
    }
    for case in 0..3 {
        LIFE.store(0, Ordering::SeqCst);
        let result = std::panic::catch_unwind(|| {
            let _mapping = Mapping;
            let mut pending = Retention::arm("test", 1);
            pending.hold = Some(witness);
            match case {
                0 => pending.proved(),
                1 => return Err(()),
                _ => panic!("interrupted after publication"),
            }
            Ok(())
        });
        assert_eq!(result.is_err(), case == 2);
        assert_eq!(LIFE.load(Ordering::SeqCst), if case == 0 { 2 } else { 3 });
    }
}
