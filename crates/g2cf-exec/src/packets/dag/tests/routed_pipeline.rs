// SPDX-License-Identifier: MIT OR Apache-2.0
use super::long_runs::{
    assert_same_compact_table, check_marked_and_workers, compact_train, prepare_compact,
    route_writer,
};
use super::short_programs::replay_delta_words;
use super::*;

pub(super) fn read(graph: &Dag, address: u64, count: usize) -> Vec<u32> {
    let i = (address - BASE) as usize;
    graph.image[i..i + count * 4]
        .chunks_exact(4)
        .map(|p| u32::from_le_bytes(p.try_into().unwrap()))
        .collect()
}

fn chain_to_train(m: usize, t: usize, slots: u32) -> Vec<Node> {
    let mut nodes = vec![];
    let k = kernel(&[0; 32]);
    let mut work = |matrix| {
        let i = nodes.len();
        let after = i.checked_sub(1).into_iter().collect();
        nodes.push(if matrix {
            product(0, 1, 100 + i, after)
        } else {
            Node {
                op: add_from(&k, 0, 100 + i, Cache::Prefetch),
                after,
            }
        });
    };
    for i in 0..m.max(t) {
        if i < t {
            work(false)
        }
        if i < m {
            work(true)
        }
    }
    let writer = nodes.len();
    nodes.push(route_writer(slots, m as u64, vec![writer - 1]));
    nodes.push(compact_train(slots, m as u64, 10, vec![writer]));
    nodes
}

// Decode the static addresses and programs without calling the encoder.
// No first-WD or cross-list carry is assumed. Compare both independent
// register files at every commit against the original node descriptors.
fn check_registers(d: &Dag, nodes: &[Node], job: (Job, u32, u32), m: usize, slots: usize) {
    let (job, dc, sc) = job;
    let start = (BASE & !0xffffffff) + u64::from(job.ecb) + u64::from(dc) * 256;
    for cp in 0..2 {
        let list = read(d, start + u64::from(sc) * 256 * cp, 64 * sc as usize);
        let mut regs = [0xfedc_ba98; 182];
        let mut wanted = nodes.iter().flat_map(|node| match &node.op {
            Operation::Gemm(g) => vec![compact::Template::Bf16(*g)],
            Operation::CompactMme(train) => train.plans().to_vec(),
            _ => vec![],
        });
        let mut i = 1;
        let mut wd = 0;
        while i < list.len() {
            let w = list[i];
            i += 1;
            match w & 15 {
                1 => i += (w >> 9) as usize,
                5 => {
                    let size = ((w >> 16) & 0x1fff) as usize;
                    let program = read(d, job.program + u64::from(list[i]), size / 4);
                    i += 1;
                    if wd == 0 || wd == m {
                        assert_eq!(size, 736)
                    }
                    if wd > m {
                        assert_eq!(size, 24)
                    }
                    regs = replay_delta_words(&regs, &program).0;
                    let expected = wanted.next().unwrap().descriptor(0, cp as u32, 0).unwrap();
                    assert_eq!(regs, *expected.words(), "cp={cp} wd={wd}");
                    wd += 1;
                }
                _ => panic!("invalid static command {w:#x}"),
            }
        }
        assert!(wanted.next().is_none());
        assert_eq!(wd, m + slots);
    }
}

#[test]
fn terminal_wait_targets_the_actual_publisher_after_every_context_wrap() {
    for (m, t, slots) in [
        (1, 0, 8),
        (2, 1, 1),
        (2, 7, 8),
        (12, 8, 8),
        (18, 19, 8),
        (31, 21, 8),
        (32, 31, 16),
        (48, 32, 16),
        (56, 33, 8),
        (56, 63, 8),
        (63, 63, 1),
    ] {
        let nodes = chain_to_train(m, t, slots);
        let control = prepare_compact(&nodes, None, Fusion::LongPipeline, 128).unwrap();
        let d = prepare_compact(&nodes, None, Fusion::RoutedPipeline, 128).unwrap();
        assert_same_compact_table(&control, &d);
        assert_eq!(d.increments(), 2);
        assert_eq!(d.counters(), [2, 0]);
        assert_eq!(
            d.dispatch_nodes(0).unwrap(),
            (0..nodes.len()).collect::<Vec<_>>()
        );
        assert!(d.windows.is_empty()); // A single checked window uses the plan totals.
        let p = d.compact_plan().unwrap();
        assert_eq!(p.compact_wds, slots);
        assert_eq!(p.passthrough_wds, m as u32);
        let Dispatch::Pipeline([matrix, tpc]) = d.dispatches[0] else {
            panic!("expected paired work")
        };
        let contexts = read(&d, matrix.0.context.unwrap(), 9 * (m + slots as usize));
        let mut waited = 0;
        for (i, c) in contexts.chunks_exact(9).enumerate() {
            assert_eq!(c[0], 0x3ff);
            assert_eq!(c[1] & 0x00ff_ffff, 257);
            if c[1] >> 24 & 1 != 0 {
                waited += c[2] & 65535
            }
            if i == m {
                assert_ne!(c[1] >> 24 & 1, 0);
                assert_eq!(waited, t as u32 + 32);
            } else if i > m {
                assert_eq!(c, mme_context(CMD_COMMIT));
            }
        }
        let signals = read(&d, tpc.0.context.unwrap(), 22 * (t + 1));
        assert_eq!(
            signals.chunks_exact(22).map(|c| c[16] >> 16).sum::<u32>(),
            waited
        );
        check_registers(&d, &nodes, matrix, m, slots as usize);
        check_marked_and_workers(&d, 26);
    }
}

#[test]
fn safe_cuts_when_a_complete_train_or_publication_cannot_fit() {
    for (m, t, slots, depth) in [(57, 1, 8, 128), (2, 64, 8, 128), (2, 1, 8, 4)] {
        let nodes = chain_to_train(m, t, slots);
        let a = prepare_compact(&nodes, None, Fusion::LongPipeline, depth).unwrap();
        let b = prepare_compact(&nodes, None, Fusion::RoutedPipeline, depth).unwrap();
        assert_same_compact_table(&a, &b);
        assert_eq!(a.image().1, b.image().1);
        assert_eq!(a.windows, b.windows);
        assert!(b.dispatches.iter().any(|x| matches!(x, Dispatch::Fused(_))));
    }
    let nodes = chain_to_train(0, 3, 8);
    let graph = prepare_compact(&nodes, None, Fusion::RoutedPipeline, 128).unwrap();
    assert!(graph.compact_plan().unwrap().resets_wd_seq);
    assert_eq!(graph.counters()[0], 2);
    assert!(
        graph
            .dispatches
            .iter()
            .any(|x| matches!(x, Dispatch::Fused(_)))
    );
}

#[test]
fn one_writer_two_trains_and_later_consumers_keep_the_physical_boundary() {
    let mut nodes = chain_to_train(2, 1, 16);
    let first = nodes.len() - 1;
    nodes[first] = compact_train(8, 2, 10, vec![first - 1]);
    let k = kernel(&[0; 32]);
    nodes.push(Node {
        op: add_from(&k, 0, 300, Cache::Prefetch),
        after: vec![first],
    });
    nodes.push(compact_train(8, 10, 11, vec![first - 1, first + 1]));
    nodes.push(product(0, 1, 301, vec![first - 1, first + 2]));
    let control = prepare_compact(&nodes, None, Fusion::LongPipeline, 5).unwrap();
    let d = prepare_compact(&nodes, None, Fusion::RoutedPipeline, 5).unwrap();
    assert_same_compact_table(&control, &d);
    let map = d.dispatch_map().unwrap();
    let work: Vec<_> = map
        .iter()
        .enumerate()
        .filter(|(_, x)| matches!(x, DispatchInfo::Work { .. }))
        .map(|(i, _)| d.dispatch_nodes(i).unwrap())
        .collect();
    assert_eq!(work, [&[0, 1, 2, 3, 4][..], &[5, 6], &[7]]);
    assert!(map.contains(&DispatchInfo::TpcRelay));
    assert_eq!(d.counters(), [2, 24]);
    assert_eq!(d.windows.last().unwrap().routed, 16);
    assert_eq!(d.windows.last().unwrap().stock, 3);
    let mut prior = 0;
    for w in &d.windows {
        assert!((1..5).contains(&(w.end - prior)));
        prior = w.end
    }
    check_marked_and_workers(&d, 54);
    nodes[first].after.clear();
    assert!(prepare_compact(&nodes, None, Fusion::RoutedPipeline, 5).is_err());
}

#[test]
fn every_u32_offset_and_split_prefix_preserve_the_exact_publication() {
    for m in (1..=32).chain([65, 66, 95, 96, 120]) {
        let nodes = chain_to_train(m, 1, 8);
        let control = prepare_compact(&nodes, None, Fusion::LongPipeline, 128).unwrap();
        let d = prepare_compact(&nodes, None, Fusion::RoutedPipeline, 128).unwrap();
        assert_same_compact_table(&control, &d);
        let work: Vec<_> = (0..d.increments() as usize)
            .filter_map(|i| d.dispatch_nodes(i))
            .filter(|ids| !ids.is_empty())
            .collect();
        assert_eq!(work.len(), m.div_ceil(64));
        assert!(
            work.iter()
                .flat_map(|ids| ids.iter().copied())
                .eq(0..nodes.len())
        );
        assert!(work.last().unwrap().len() >= 3);
        let k = d
            .dispatches
            .iter()
            .rposition(|v| matches!(v, Dispatch::Pipeline(_)))
            .unwrap();
        let Dispatch::Pipeline([matrix, _]) = d.dispatches[k] else {
            unreachable!()
        };
        let lead = (m - 1) % 64 + 1;
        let contexts = read(&d, matrix.0.context.unwrap(), 9 * (lead + 8));
        let mut threshold = 0;
        for c in contexts.chunks_exact(9).take(lead + 1) {
            if c[1] & (1 << 24) != 0 {
                threshold += c[2] & 0xffff;
            }
        }
        assert_eq!(threshold, if m > 64 { 32 } else { 33 });
        assert_ne!(contexts[9 * lead + 1] & (1 << 24), 0);
        assert_eq!(d.compact_plan().unwrap().total_mme_wds, m as u32 + 8);
        check_marked_and_workers(&d, if m > 64 { 52 } else { 26 });
    }
}

#[test]
fn cursor_proof_rejects_changed_route_bytes_records_and_flags() {
    use super::super::pipeline::tail::verify_train;
    use g2cf_proto::mme_indirect::{
        COMPACT_RUN_BYTES, CTRL_FLAG_COMPACT_BUCKETS, CTRL_FLAG_WAIT_VIRT_TPC_SOB,
    };
    let nodes = chain_to_train(7, 4, 8);
    let d = prepare_compact(&nodes, None, Fusion::RoutedPipeline, 128).unwrap();
    let Operation::CompactMme(train) = &nodes.last().unwrap().op else {
        unreachable!()
    };
    let plan = d.compact_plan().unwrap();
    assert_eq!(plan.table_bytes.len(), 2 * COMPACT_RUN_BYTES);
    verify_train(plan, train, 7, true).unwrap();
    for start in [0, 6, 8, u32::MAX - 1] {
        assert!(verify_train(plan, train, start, true).is_err());
    }
    for change in 0..10 {
        let mut altered = plan.clone();
        let q = &mut altered.cfg;
        match change {
            0 => q.flags ^= CTRL_FLAG_WAIT_VIRT_TPC_SOB,
            1 => q.flags ^= CTRL_FLAG_COMPACT_BUCKETS,
            2 => q.flags |= 1 << 31,
            3 => q.mode = 0,
            4 => q.router_entries -= 1,
            5 => q.router_hbm_off += 4,
            6 => q.table_entries -= 1,
            7 => altered.table_bytes[16..20].fill(0),
            8 => altered.table_bytes.truncate(COMPACT_RUN_BYTES + 8),
            9 => altered.total_mme_wds -= 1,
            _ => unreachable!(),
        }
        assert!(
            verify_train(&altered, train, 7, true).is_err(),
            "case {change}"
        );
    }
    for i in COMPACT_RUN_BYTES..2 * COMPACT_RUN_BYTES {
        let mut altered = plan.clone();
        altered.table_bytes[i] ^= 1;
        assert!(verify_train(&altered, train, 7, true).is_err(), "byte {i}");
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn early_end_stays_out_of_programs_with_a_publisher_for_most_trains() {
    use compact::EarlyEnd;
    use g2cf_proto::mme_indirect::CTRL_FLAG_COMPACT_EARLY_END;
    // Eight-slot trains behind each other, `own` of them with a publisher of
    // their own. The first publisher writes the words of all the others.
    let graph = |trains: usize, own: usize| {
        let mut nodes = vec![];
        let shared = trains - own.saturating_sub(1);
        for i in 0..trains {
            let last = nodes.len().checked_sub(1);
            let mut after: Vec<usize> = last.into_iter().collect();
            if own > 0 && (i == 0 || i >= shared) {
                let words = if i == 0 { 8 * shared as u32 } else { 8 };
                nodes.push(route_writer(words, 8 * i as u64, after));
                after = vec![nodes.len() - 1];
            } else if own > 0 && i > 1 {
                after.push(0);
            }
            nodes.push(compact_train(8, 8 * i as u64, 10 + i, after));
        }
        nodes
    };
    for (trains, own, faster) in [
        (1, 0, true),
        (6, 0, true),
        (6, 1, true),
        (5, 1, false),
        (6, 2, false),
        (6, 6, false),
        (1, 1, false),
    ] {
        let nodes = graph(trains, own);
        for (when, set) in [
            (EarlyEnd::Never, false),
            (EarlyEnd::WhereFaster, faster),
            (EarlyEnd::Always, true),
        ] {
            let mut d = prepare_compact(&nodes, None, Fusion::MixedPipeline, 128).unwrap();
            let plan = d.compact_plan().unwrap();
            let counts = [plan.trains, plan.fused_trains].map(|n| n as usize);
            assert_eq!(counts, [trains, own]);
            let flags = plan.cfg.flags;
            d.end_trains_early(when);
            let want = if set { CTRL_FLAG_COMPACT_EARLY_END } else { 0 };
            assert_eq!(
                d.compact_plan().unwrap().cfg.flags,
                flags | want,
                "{trains} {own} {when:?}"
            );
        }
    }
}
