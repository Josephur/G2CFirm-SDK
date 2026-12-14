// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

fn sample() -> Layout {
    trial_layout(
        p::HOST_VA_BASE + 0x100000,
        p::HBM_USER_BASE + 0x200000,
        0x90001000,
        PAGE,
        PAGE,
    )
    .unwrap()
}

fn flight() -> (RingFlight, Ctrl) {
    let plan = sample();
    let (ring, cmd) = plan.build_reduce_fp32_add(1).unwrap();
    let ready = Ctrl {
        magic: p::MAGIC,
        abi: p::ABI,
        caps: p::TX_REDUCE_RECEIPT_CAPS,
        state: p::STATE_READY,
        arc: p::ARC_TX,
        role: p::ROLE_TX,
        queue_count: p::TX_MAX_QUEUES,
        ..Ctrl::default()
    };
    let f = RingFlight::from_tx_reduce_receipt_publication(&ready, &ring, cmd).unwrap();
    let terminal = Ctrl {
        seq: 1,
        ack: 1,
        mode: p::MODE_RING,
        ring_addr: cmd.ring_addr,
        ring_bytes: cmd.ring_bytes,
        issued_chunks: 1,
        completed_ops: 1,
        last_sob: RECEIPT,
        last_bytes: PAGE,
        last_source: 0x104,
        ..ready
    };
    (f, terminal)
}

#[test]
fn receipt_needs_complete_quiescent_generation() {
    let (f, c) = flight();
    let check = |a: Ctrl, seen, b: Ctrl| super::super::settlement(&f, &a, seen, &b, EXPECTED);
    let ok = Some(Retirement::RetiredClean {
        completed_ops: 1,
        issued_chunks: 1,
    });
    assert_eq!(check(c, EXPECTED, c), ok);
    for i in 0..32 {
        for bit in 0..32 {
            let mut words = c.to_words();
            words[i] ^= 1 << bit;
            let v = Ctrl::from_words(words);
            // Only heartbeat is outside the publication contract.
            let want = if i == 7 { ok } else { None };
            assert_eq!(check(v, EXPECTED, c), want, "first {i} {bit}");
            assert_eq!(check(c, EXPECTED, v), want, "second {i} {bit}");
            assert_eq!(check(v, EXPECTED, v), want, "both {i} {bit}");
        }
    }
    let refused = Ctrl {
        state: p::STATE_FAULT,
        ack: 0,
        fault: p::FAULT_BAD_RING,
        fault_detail: (p::STAGE_RING_PREFLIGHT << 24) | p::FAULT_BAD_RING,
        issued_chunks: 0,
        completed_ops: 0,
        last_sob: 0,
        last_bytes: 0,
        last_source: 0,
        ..c
    };
    assert!(matches!(
        check(refused, [0; 8], refused),
        Some(Retirement::RefusedNoInflight { .. })
    ));
    let unsupported = Ctrl {
        fault: p::FAULT_UNSUPPORTED_REDUCT,
        fault_detail: (p::STAGE_RING_PREFLIGHT << 24) | p::FAULT_UNSUPPORTED_REDUCT,
        ..refused
    };
    assert!(matches!(
        check(unsupported, [0; 8], unsupported),
        Some(Retirement::RefusedNoInflight { .. })
    ));
    let issued = Ctrl {
        issued_chunks: 1,
        ..unsupported
    };
    assert_eq!(check(issued, [0; 8], issued), None);
    for i in 0..8 {
        for bit in 0..32 {
            let mut v = EXPECTED;
            v[i] ^= 1 << bit;
            assert_eq!(check(c, v, c), None);
            assert_eq!(super::super::settlement(&f, &c, v, &c, v), None);
            let mut bad = [0; 8];
            bad[i] = 1 << bit;
            assert_eq!(check(refused, bad, refused), None);
        }
    }
    for fault in [
        p::FAULT_SEQ_MUTATED,
        p::FAULT_QMAN_FULL,
        p::FAULT_SOB_OVERSHOOT,
    ] {
        let failed = Ctrl {
            fault,
            fault_detail: (p::STAGE_RING_EXEC << 24) | fault,
            issued_chunks: 1,
            last_sob: RECEIPT,
            ..refused
        };
        for data in [0, 1, 2] {
            for clear in [0, 1, 2] {
                let mut seen = [0; 8];
                seen[SLOT] = data;
                seen[CLEAR_SLOT] = clear;
                assert_eq!(check(failed, seen, failed), None);
            }
        }
    }
}

#[test]
fn distinct_guards_and_same_width_controls() {
    let b = sample();
    for n in [128, PAGE, PAGE + 128, PAGE * 16, PAGE * 32] {
        let trial = trial_layout(b.host_base, b.hbm_base, b.ring_core_addr, PAGE * 32, n).unwrap();
        let [initial, input, plain] = patterns(trial, 351);
        let mut memory = initial.clone();
        let mut results = Vec::new();
        // Interpret the three independently validated descriptors, including all offsets.
        for (phase, action) in [
            trial.build_plain_before(1),
            trial.build_reduce_fp32_add(2),
            trial.build_plain_after(3),
        ]
        .into_iter()
        .enumerate()
        {
            let (ring, cmd) = action.unwrap();
            assert_eq!(ring.count, 1);
            assert_eq!(ring.repeat, 1);
            assert_eq!(ring.chunks_per_repeat(), Ok(1));
            assert_eq!(ring.seq, (phase + 1) as u32);
            assert_eq!(cmd.ring_addr, trial.ring_core_addr);
            let d = ring.entry[0];
            let off = (d.src - trial.host_base) as usize;
            assert_eq!(off, (d.dst - trial.hbm_base) as usize);
            assert_eq!(d.sob, RECEIPT);
            assert_eq!(d.delta, 1);
            let src = [&initial, &input, &plain][phase];
            let region = off..off + d.bytes as usize;
            let copied = &src[region.clone()];
            let old = &memory[region.clone()];
            assert_eq!(d.is_reduce_fp32_add(), phase == 1);
            assert_eq!(ring.reduce_clear_sob(), (phase == 1).then_some(CLEAR_SOB));
            if phase == 0 {
                assert_eq!(copied, initial);
            } else {
                let (added, _) = fp32_add_buffer(old, copied).unwrap();
                for ((a, b), c) in old
                    .chunks_exact(4)
                    .zip(copied.chunks_exact(4))
                    .zip(added.chunks_exact(4))
                {
                    assert_ne!(a, c);
                    assert_ne!(b, c);
                    assert_ne!(a, b);
                    let lane = |s: &[u8]| f32::from_le_bytes(s.try_into().unwrap()) as f64;
                    assert_eq!(lane(a) + lane(b), lane(c));
                }
                let expected = if phase == 1 { &added[..] } else { copied };
                memory[region].copy_from_slice(expected);
            }
            results.push(memory.clone());
        }
        for i in 0..trial.total_bytes {
            let inside = |offset| (offset..offset + n).contains(&i);
            let i = i as usize;
            if !inside(trial.target_offset) {
                assert_eq!(results[1][i], initial[i]);
            }
            if !inside(trial.after_offset) {
                assert_eq!(results[2][i], results[1][i]);
            }
        }
    }
    for (span, n) in [
        (0, 128),
        (1, 128),
        (PAGE, 0),
        (PAGE, 127),
        (PAGE, PAGE + 128),
        (33 * PAGE, 128),
    ] {
        assert!(trial_layout(b.host_base, b.hbm_base, b.ring_core_addr, span, n).is_err());
    }
}

#[test]
fn reject_overlapping_or_unguarded_layout() {
    let b = sample();
    for layout in [
        Layout {
            clear_sob: b.comp_sob,
            ..b
        },
        Layout {
            clear_sob: p::SOB_MAX,
            ..b
        },
        Layout { alignment: 3, ..b },
        Layout {
            alignment: 256,
            target_offset: 128,
            ..b
        },
        Layout {
            target_offset: 0,
            ..b
        },
        Layout {
            target_offset: u32::MAX,
            ..b
        },
        Layout {
            after_offset: 2 * PAGE,
            ..b
        },
        Layout {
            after_offset: 4 * PAGE,
            ..b
        },
        Layout {
            after_bytes: u32::MAX,
            ..b
        },
        Layout {
            hbm_base: b.host_base,
            ..b
        },
        Layout {
            host_base: b.hbm_base,
            ..b
        },
    ] {
        assert!(layout.validate().is_err());
        assert!(layout.build_plain_before(1).is_err());
        assert!(layout.build_reduce_fp32_add(2).is_err());
        assert!(layout.build_plain_after(3).is_err());
    }
}

#[test]
fn tx_operand_and_result_words_match_the_independent_oracle() {
    use crate::pdma::reduce_receipt::fp32_add_gaudi2;
    use g2cf_proto::crypto::sha256;

    // Exact rational addition and nearest/even rounding produced the
    // reference hashes. Input words are interleaved (old, incoming).
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut ties = [[0; 2]; 2];
    for i in 0..vectors::LANES {
        let (a, b) = vectors::operands(i);
        inputs.extend(a.to_le_bytes());
        inputs.extend(b.to_le_bytes());
        let (v, _) = fp32_add_gaudi2(a, b);
        outputs.extend(v.to_le_bytes());
        if i < 4096 {
            continue;
        }
        match i % 4 {
            0 => {
                assert_eq!(b & 0x7f_ffff, 0);
                assert_eq!(a >> 31, b >> 31);
                assert_eq!((a >> 23) - (b >> 23), 24);
                assert_eq!(v, a + (a & 1));
                ties[(a >> 31) as usize][(a & 1) as usize] += 1;
            }
            1 => {
                let exp = (a >> 23) & 255;
                assert!((1..=24).contains(&exp));
                assert_eq!(b, (a + 1) ^ 0x8000_0000);
                assert_eq!(v, (b & 0x8000_0000) | (u32::from(exp == 24) << 23));
            }
            _ => (),
        }
    }
    assert_eq!(ties, [[1788, 1777], [1801, 1802]]);
    let hex = |bytes: &[u8]| {
        sha256(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    };
    assert_eq!(
        hex(&inputs),
        "a79dd60ab00fa632d7454252593b118782f438344f211ab19fba03251da87d1d"
    );
    assert_eq!(
        hex(&outputs),
        "9d19cf28c6b21bafe6f08216c919d4257349cfaececd05d9953f8970c0a06fb4"
    );
}

#[test]
fn receipt_builder_refuses_an_ordinary_rx_ring() {
    let ordinary = RingBuilder::new(Role::Rx, 1)
        .host_window(p::HOST_VA_BASE + 0x10000, PAGE, 128)
        .hbm_window(p::HBM_USER_BASE + 0x10000, PAGE, 128)
        .push(job(
            Direction::Dev2Host,
            p::HBM_USER_BASE + 0x10000,
            p::HOST_VA_BASE + 0x10000,
            128,
            false,
        ))
        .unwrap();
    assert!(ordinary.clone().build().is_ok());
    assert_eq!(
        ordinary.build_tx_reduce_receipt(),
        Err(p::ValidationError::BadDirection)
    );
}
