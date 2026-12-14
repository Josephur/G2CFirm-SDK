// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use crate::{
    packets::PacketError,
    runtime::dag::session::tests::{make_state, prepare_offline},
    scal::TimeSync,
    tpc::Element,
};
use g2cf_mme_desc::{Bf16Matrix, Gemm};

fn sample(device_time: u64, host_time: u64) -> TimeSync {
    TimeSync {
        device_time,
        host_time,
        ..Default::default()
    }
}

#[test]
fn split_freshness_canary_psoc_wrap_and_monotonicity() {
    for origin in [1u64 << 32, 7 << 32, 0] {
        let before = sample(origin.wrapping_sub(20), 1_000);
        let after = sample(origin.wrapping_add(120), 1_000 + 140 * 20);
        let bracket = Bracket::new(&before, &after).unwrap();

        let slots = [
            (
                0,
                SplitWorkerSlot {
                    dispatch: 0,
                    group: Group::Mme,
                    rank: 0,
                    pre_offset: 0,
                    post_fence_offset: None,
                    end_offset: 128,
                },
            ),
            (
                0,
                SplitWorkerSlot {
                    dispatch: 1,
                    group: Group::Tpc,
                    rank: 0,
                    pre_offset: 256,
                    post_fence_offset: Some(384),
                    end_offset: 512,
                },
            ),
        ];

        let mut expected = vec![0u8; 640];
        for off in [0usize, 128, 256, 384, 512] {
            expected[off + 4..off + 8].copy_from_slice(&SPLIT_CANARY.to_le_bytes());
        }

        let make_raw = |ticks: [u32; 5]| {
            let mut raw = expected.clone();
            for (off, tick) in [0usize, 128, 256, 384, 512].into_iter().zip(ticks) {
                raw[off..off + 4].copy_from_slice(&tick.to_le_bytes());
            }
            raw
        };

        let t = |d: i64| origin.wrapping_add_signed(d) as u32;
        let raw = make_raw([t(-15), t(25), t(-10), t(28), t(60)]);
        let parsed = parse_split_workers(bracket, &[], &slots, &raw, &expected).unwrap();
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].post_fence, None);
        assert_eq!(parsed[0].wait_ticks, 0);
        assert_eq!(parsed[0].post_fence_ticks, 40);
        assert_eq!(parsed[1].post_fence, Some(origin.wrapping_add(28)));
        assert_eq!(parsed[1].wait_ticks, 38);
        assert_eq!(parsed[1].post_fence_ticks, 32);

        let env =
            checked_split_coverage(before.device_time, after.device_time, &parsed, false).unwrap();
        let post =
            checked_split_coverage(before.device_time, after.device_time, &parsed, true).unwrap();
        assert_eq!(env.ticks[Engine::Mme.mask() | Engine::Tpc.mask()], 35);
        assert_eq!(post.ticks[Engine::Mme.mask() | Engine::Tpc.mask()], 0);
        assert_eq!(post.ticks[Engine::Mme.mask()], 40);
        assert_eq!(post.ticks[Engine::Tpc.mask()], 32);
        assert_eq!(post.gaps, vec![40..43]);

        // Ready-fence zero-wait case (t0 == t1 < t2) is admitted cleanly.
        let zero_wait = make_raw([t(-15), t(25), t(28), t(28), t(60)]);
        let zw = parse_split_workers(bracket, &[], &slots, &zero_wait, &expected).unwrap();
        assert_eq!(zw[1].wait_ticks, 0);
        assert_eq!(zw[1].post_fence_ticks, 32);

        // Reversed post_fence (t1 < t0), zero post span (t2 <= t1), or zero raw fail closed.
        for bad_ticks in [
            [t(-15), t(25), t(29), t(28), t(60)],
            [t(-15), t(25), t(-10), t(60), t(60)],
            [t(-15), t(25), t(-10), t(61), t(60)],
            [t(-15), t(25), t(-10), 0, t(60)],
        ] {
            let bad = make_raw(bad_ticks);
            assert!(parse_split_workers(bracket, &[], &slots, &bad, &expected).is_err());
        }

        // Clobbering ANY canary or guard byte fails closed.
        for line in [0usize, 128, 256, 384, 512] {
            for byte in [4usize, 5, 6, 7, 8, 127] {
                let mut bad = raw.clone();
                bad[line + byte] ^= 1;
                assert!(
                    parse_split_workers(bracket, &[], &slots, &bad, &expected)
                        .unwrap_err()
                        .to_string()
                        .contains("canary")
                );
            }
        }

        // Replay freshness: unchanged t0, t1, or t2 fails even if valid in new bracket.
        let prev_fresh = [
            [Some(t(-16)), None, Some(t(24))],
            [Some(t(-11)), Some(t(27)), Some(t(59))],
        ];
        assert!(parse_split_workers(bracket, &prev_fresh, &slots, &raw, &expected).is_ok());
        for (slot_idx, ep, val) in [
            (0, 0, t(-15)),
            (0, 2, t(25)),
            (1, 0, t(-10)),
            (1, 1, t(28)),
            (1, 2, t(60)),
        ] {
            let mut stale = prev_fresh;
            stale[slot_idx][ep] = Some(val);
            assert!(
                parse_split_workers(bracket, &stale, &slots, &raw, &expected)
                    .unwrap_err()
                    .to_string()
                    .contains("unchanged")
            );
        }
    }
}

#[test]
fn prepared_split_queue_reservation_replay_and_upfront_rejection() {
    let mut state = make_state(4 << 20, MIN_SHARED_BYTES);
    let mut matrix = || {
        let buf = state.alloc_data(Memory::Hbm, 8192, CACHE_LINE).unwrap();
        Bf16Matrix::new(buf.address(), buf.bytes(), 64)
    };
    let a = matrix();
    let b = matrix();
    let c0 = matrix();
    let c1 = matrix();
    let nodes = [
        Node {
            op: Operation::Gemm(Gemm::bf16(64, 64, 64, a, b, c0).unwrap()),
            after: vec![],
        },
        Node {
            op: Operation::Gemm(Gemm::bf16(64, 64, 64, c0, b, c1).unwrap()),
            after: vec![0],
        },
    ];
    let p = prepare_offline(&mut state, &nodes).unwrap();

    // Unsupported shape (padded 128 B eDMA) fails up front with PacketError::Sync
    // without touching ResidentState free pages.
    let free_before_reject = state.shared.free_command_pages();
    let src = state.alloc_data(Memory::Hbm, 128, CACHE_LINE).unwrap();
    let dst = state.alloc_data(Memory::Hbm, 128, CACHE_LINE).unwrap();
    let padded = prepare_offline(
        &mut state,
        &[Node {
            op: Operation::Edma(
                crate::packets::dag::EdmaTransfer::linear(src.span(), dst.span(), 128, Element::U8)
                    .unwrap(),
            ),
            after: vec![],
        }],
    )
    .unwrap();
    let err = padded.split_queue_trace_pages().unwrap_err();
    assert_eq!(err.downcast_ref::<PacketError>(), Some(&PacketError::Sync));
    let err = split_page_count(&[&padded]).unwrap_err();
    assert_eq!(err.downcast_ref::<PacketError>(), Some(&PacketError::Sync));
    state.release_prepared(padded).unwrap();
    assert_eq!(state.shared.free_command_pages(), free_before_reject);

    let programs = vec![&p, &p];
    let pages = split_page_count(&programs).unwrap();
    let free = state.shared.free_command_pages();
    let (first, scratch) = state.queue_space(pages).unwrap();
    assert!(!p.command_span().overlaps(scratch));
    let image = SplitQueueImage::build(&programs, scratch, |_| Ok(())).unwrap();
    assert_eq!(image.slots.len(), 8);
    assert!(image.slots[0].1.post_fence_offset.is_none());
    assert!(image.slots[2].1.post_fence_offset.is_some());

    let slot_id = state.next_slot_id;
    let templates = image
        .commands
        .iter()
        .map(|g| {
            let ccb = g
                .enqueue(
                    Ccb::new(0, 256, 4).unwrap(),
                    1,
                    crate::packets::Completion {
                        index: 1,
                        tdr: true,
                        force_order_inc: 1,
                    },
                    [4, 24],
                    128,
                )
                .unwrap();
            Template::from_test_ccb(ccb)
        })
        .collect();
    let plan = PreparedSplitQueueTrace {
        programs,
        image,
        templates,
        last_marker: None,
        last_words: Vec::new(),
        first,
        slot_id,
    };
    assert!(plan.validate(&state).is_err());
    state
        .shared
        .commit_command_slot(first, pages, slot_id)
        .unwrap();
    plan.validate(&state).unwrap();
    assert!(
        plan.validate(&make_state(4 << 20, MIN_SHARED_BYTES))
            .is_err()
    );

    // Simulate a complete capture across both occurrences with canaries intact.
    let mut raw = plan.image.bytes.clone();
    let mut cursor = 10u32;
    for &(_, slot) in &plan.image.slots {
        raw[slot.pre_offset..slot.pre_offset + 4].copy_from_slice(&cursor.to_le_bytes());
        cursor += 5;
        if let Some(mid) = slot.post_fence_offset {
            raw[mid..mid + 4].copy_from_slice(&cursor.to_le_bytes());
            cursor += 5;
        }
        raw[slot.end_offset..slot.end_offset + 4].copy_from_slice(&cursor.to_le_bytes());
        cursor += 5;
    }
    let parsed = parse_split_workers(
        Bracket::wrap_fixture(),
        &[],
        &plan.image.slots,
        &raw,
        &plan.image.bytes,
    )
    .unwrap();
    assert_eq!(parsed.len(), 8);
    assert_eq!(parsed.iter().filter(|w| w.post_fence.is_some()).count(), 4);

    state
        .shared
        .release_command_slot(first, pages, slot_id)
        .unwrap();
    assert_eq!(state.shared.free_command_pages(), free);
    assert!(plan.validate(&state).is_err());
}
