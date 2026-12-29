// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use std::sync::atomic::{AtomicU32, Ordering};

const BASE: u32 = 3 * 8192 + 1152;

#[test]
fn images_and_individual_jobs_share_the_remaining_transfer_budget() {
    for batched in [false, true] {
        let end = u64::MAX;
        let budget = |failed, completed, tx, rx| pair_budget(failed, completed, tx, rx, batched);

        assert_eq!(budget(false, 0, 0, 0), MAX_JOBS);
        assert_eq!(budget(true, 0, 0, 0), 0);
        assert_eq!(budget(false, MAX_JOBS, 0, 0), 0);
        assert_eq!(budget(false, u32::MAX, 0, 0), 0);
        for jobs in [1, 2, 7, 128, 537, MAX_JOBS] {
            let uploads = u64::from(jobs) * if batched { 1 } else { 2 };
            let tx = end - uploads;
            let rx = end - uploads * 2;
            assert_eq!(budget(false, 0, tx, rx), jobs);
            assert_eq!(budget(false, 0, tx + 1, 0), jobs - 1);
            assert_eq!(budget(false, 0, 0, rx + 1), jobs - 1);
            assert_eq!(budget(false, MAX_JOBS - jobs + 1, tx, rx), jobs - 1);
        }
    }
}

fn plan() -> Plan {
    queue_plan(false)
}

fn queue_plan(axes: bool) -> Plan {
    let data = Arena::hbm(0x1001_6001_1000_0000, DATA as u64)
        .unwrap()
        .backing();
    let table = Arena::hbm(0x1001_6000_5200_0400, 2048).unwrap().backing();
    let make = if axes {
        Plan::axes_queue
    } else {
        Plan::stock_queue
    };
    make(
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

#[test]
fn reused_expected_and_dense_prepare_match_fresh_lanes_and_preserve_strided_fallback() {
    let hw = plan();
    let mut lanes = vec![0xaa; DATA];
    let mut expected = [vec![0x11; 30_720], vec![0x22; 30_720]];
    let lane_ptr = lanes.as_ptr();
    let exp_ptrs = [expected[0].as_ptr(), expected[1].as_ptr()];

    let configs: [([Plane; 2], bool); 3] = [
        // Dense src < dst (ImagePlan layout)
        (
            [
                Plane::dense(256, 120, 128, 31_360, Turn::Clockwise),
                Plane::dense(24, 16, 128, 896, Turn::CounterClockwise),
            ],
            true,
        ),
        // Dense dst < src (arbitrary Queue::submit layout)
        (
            [
                Plane::dense(32, 24, 65_536, 128, Turn::CounterClockwise),
                Plane::dense(16, 8, 65_536, 128, Turn::Clockwise),
            ],
            true,
        ),
        // Strided src + dst (arbitrary Queue::submit fallback path)
        (
            [
                Plane {
                    src_stride: 256,
                    dst_stride: 128,
                    ..Plane::dense(24, 16, 128, 65_536, Turn::Clockwise)
                },
                Plane::dense(16, 8, 65_536, 128, Turn::CounterClockwise),
            ],
            false,
        ),
    ];

    for (idx, (planes, expect_dense)) in configs.into_iter().enumerate() {
        let n = idx as u32 + 1;
        let in0: Vec<u8> = (0..(planes[0].width * planes[0].height) as usize)
            .map(|k| (k * 29 + idx * 7 + 3) as u8)
            .collect();
        let in1: Vec<u8> = (0..(planes[1].width * planes[1].height) as usize)
            .map(|k| (k * 53 + idx * 11 + 5) as u8)
            .collect();

        let job = Job::prepare_reusing(
            &hw,
            n,
            planes,
            Some([&in0, &in1]),
            &mut lanes,
            &mut expected,
        )
        .unwrap();
        assert_eq!(job.before.as_ptr(), lane_ptr);
        assert_eq!(job.expected[0].as_ptr(), exp_ptrs[0]);
        assert_eq!(job.expected[1].as_ptr(), exp_ptrs[1]);

        let fresh = Job::build(&hw, n, planes, Some([&in0, &in1])).unwrap();
        assert_eq!(job.before, fresh.before);
        assert_eq!(job.expected, fresh.expected);
        assert_eq!(job.packets, fresh.packets);
        assert_eq!(job.requests, fresh.requests);

        let mut after = job.before.clone();
        for (i, p) in planes.into_iter().enumerate() {
            for (y, row) in job.expected[i].chunks_exact(p.height as usize).enumerate() {
                let at = i * LANE + (p.dst + y as u32 * p.dst_stride) as usize;
                after[at..at + row.len()].copy_from_slice(row);
            }
        }
        job.verify(&hw, n, &after).unwrap();
        assert_eq!(job.dense_outputs(&after).is_some(), expect_dense);
        assert!(job.dense_outputs(&after[..DATA - 1]).is_none());
        if let Some(slices) = job.dense_outputs(&after) {
            assert_eq!(slices[0], job.expected[0].as_slice());
            assert_eq!(slices[1], job.expected[1].as_slice());
        } else {
            assert_eq!(job.extract_outputs(&after), job.expected);
        }

        // Single-bit corruption in outer unused 128 KiB lane tails must still fail.
        for bad_idx in [
            0,
            127,
            LANE - 1,
            LANE,
            DATA - 1,
            planes[0].src as usize + (planes[0].src_stride * planes[0].height) as usize,
        ] {
            after[bad_idx] ^= 1;
            assert!(job.verify(&hw, n, &after).is_err(), "idx={bad_idx}");
            after[bad_idx] ^= 1;
        }

        lanes = job.before;
        expected = job.expected;
    }

    // Even a refusal on the second rank leaves the scratch buffers reusable.
    let planes = [
        Plane::dense(16, 8, 128, 65_536, Turn::Clockwise),
        Plane::dense(16, 8, 128, 65_536, Turn::CounterClockwise),
    ];
    let short = [0u8; 127];
    let ok = [0u8; 128];
    let mut bad_planes = planes;
    bad_planes[1].dst = bad_planes[1].src;
    for (pair, inputs) in [
        (planes, [&short[..], &ok[..]]),
        (planes, [&ok[..], &short[..]]),
        (bad_planes, [&ok[..], &ok[..]]),
    ] {
        assert!(
            Job::prepare_reusing(&hw, 4, pair, Some(inputs), &mut lanes, &mut expected).is_err()
        );
        assert_eq!(lanes.as_ptr(), lane_ptr);
        assert_eq!(expected.each_ref().map(Vec::as_ptr), exp_ptrs);
    }
    let retry =
        Job::prepare_reusing(&hw, 4, planes, Some([&ok, &ok]), &mut lanes, &mut expected).unwrap();
    let fresh = Job::build(&hw, 4, planes, Some([&ok, &ok])).unwrap();
    assert_eq!(retry.before.as_ptr(), lane_ptr);
    assert_eq!(retry.expected.each_ref().map(Vec::as_ptr), exp_ptrs);
    assert_eq!(retry.before, fresh.before);
    assert_eq!(retry.expected, fresh.expected);
}

#[test]
fn generated_identity_preserves_the_input_and_still_needs_a_write() {
    use crate::rot::Orientation::{HalfTurn, Identity};
    let hw = queue_plan(true);
    let planes = [
        OrientedPlane::oriented(16, 8, 512, 65536, Identity),
        OrientedPlane::oriented(16, 8, 66048, 128, HalfTurn),
    ];
    let job = Job::prepare_reusing(
        &hw,
        1,
        planes,
        None,
        &mut Vec::new(),
        &mut [Vec::new(), Vec::new()],
    )
    .unwrap();
    assert_eq!(job.expected[0], job.before[512..640]);
    let mut after = job.before.clone();
    after[LANE + 128..LANE + 256].copy_from_slice(&job.expected[1]);
    assert!(job.verify(&hw, 1, &after).is_err());
    after[65536..65536 + 128].copy_from_slice(&job.expected[0]);
    job.verify(&hw, 1, &after).unwrap();
}

#[test]
fn oriented_pairs_verify_strided_placement_and_both_guard_rows_on_reuse() {
    use crate::rot::Orientation::*;

    let hw = queue_plan(true);
    let legacy = plan();
    let mut before = vec![0xd2; DATA];
    let mut buffers = [Vec::new(), Vec::new()];
    let input = |count, seed: usize| {
        (0..count)
            .map(|i| ((i * 13) ^ (i / seed)) as u8)
            .collect::<Vec<_>>()
    };
    let (a, b) = (input(120 * 80, 7), input(256 * 120, 29));
    for (index, turns) in [
        [HalfTurn, Transverse],
        [MirrorX, MirrorY],
        [Transpose, Identity],
    ]
    .into_iter()
    .enumerate()
    {
        let n = 127 + index as u32;
        for padded in [false, true] {
            let mut planes = [
                OrientedPlane::oriented(120, 80, 512, 65536, turns[0]),
                OrientedPlane::oriented(256, 120, 66048, 128, turns[1]),
            ];
            if padded {
                planes[0].src_stride = 256;
                planes[0].dst_stride = 128;
                planes[1].src_stride = 384;
                planes[1].dst_stride = 384;
                if turns[1].swaps_axes() {
                    // 256 output rows at pitch 384 would overwrite the source.
                    assert!(page(&hw, n, planes).is_err());
                    planes[1].dst_stride = 128;
                }
            }
            assert!(page(&legacy, n, planes).is_err());
            assert!(page(&hw, n, planes).is_ok());
            let job =
                Job::prepare_reusing(&hw, n, planes, Some([&a, &b]), &mut before, &mut buffers)
                    .unwrap();
            let mut after = job.before.clone();
            for (rank, p) in planes.into_iter().enumerate() {
                for (y, row) in job.expected[rank]
                    .chunks_exact(p.output_width() as usize)
                    .enumerate()
                {
                    let at = rank * LANE + p.dst as usize + y * p.dst_stride as usize;
                    after[at..at + row.len()].copy_from_slice(row);
                }
            }
            assert!(job.verify(&hw, n, &job.before).is_err());
            job.verify(&hw, n, &after).unwrap();
            assert_eq!(job.result(&hw, n, &after).unwrap().outputs, job.expected);
            assert_eq!(job.dense_outputs(&after).is_some(), !padded);
            for (rank, p) in planes.into_iter().enumerate() {
                for offset in [
                    0,
                    p.src - p.src_stride - 1,
                    p.src - 1,
                    p.src,
                    p.src + p.src_stride * p.height,
                    p.dst - 1,
                    p.dst,
                    p.dst + p.output_width(),
                    p.dst + p.output_height() * p.dst_stride,
                    LANE as u32 - 1,
                ] {
                    let k = rank * LANE + offset as usize;
                    after[k] ^= 1;
                    assert!(job.verify(&hw, n, &after).is_err(), "{rank} {offset}");
                    after[k] ^= 1;
                }
            }
            before = job.before;
            buffers = job.expected;
        }
    }
}
