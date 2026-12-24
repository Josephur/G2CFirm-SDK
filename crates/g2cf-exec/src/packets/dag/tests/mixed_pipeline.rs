// SPDX-License-Identifier: MIT OR Apache-2.0
//! Reconstruct descriptor, dependency and completion order independently
//! of the mixed-list encoder. Start from an unknown bank on each CP.
use super::long_runs::{
    assert_same_compact_table, check_marked_and_workers, compact_train, prepare_compact,
    route_writer,
};
use super::routed_pipeline::read;
use super::short_programs::replay_delta_words;
use super::*;
use g2cf_mme_desc::{Gemm, PairedReduction};

fn weights() -> Span {
    span(64 << 20, 16 << 20)
}

fn make(stages: usize, lead: usize, extra: usize, slots: u32) -> Vec<Node> {
    let k = kernel(&[0; 32]);
    let mut nodes = Vec::new();
    let mut cursor = 0;
    let tpc = |nodes: &mut Vec<Node>| {
        let i = nodes.len();
        nodes.push(Node {
            op: add_from(&k, 0, i + 110, Cache::Prefetch),
            after: i.checked_sub(1).into_iter().collect(),
        });
    };
    for stage in 0..stages {
        for _ in 0..lead {
            tpc(&mut nodes);
        }
        for _ in 0..extra {
            let i = nodes.len();
            nodes.push(product(
                0,
                1,
                i + 110,
                i.checked_sub(1).into_iter().collect(),
            ));
            cursor += 1;
        }
        // One exact slice, two separate readers. The synchronizing TPC
        // follows the route producer and is the first train's only parent.
        let p = nodes.len();
        nodes.push(route_writer(
            2 * slots,
            cursor,
            p.checked_sub(1).into_iter().collect(),
        ));
        tpc(&mut nodes);
        for j in 0..2 {
            let dst = 10 + 2 * stage + j;
            nodes.push(compact_train(slots, cursor, dst, vec![nodes.len() - 1]));
            cursor += u64::from(slots);
            tpc(&mut nodes);
        }
        let i = nodes.len();
        let gemm = Gemm::bf16(
            1,
            4096,
            2048,
            Bf16Matrix::new(matrix(4).address(), 8192, 4096),
            Bf16Matrix::new(weights().address(), weights().bytes(), 2048),
            Bf16Matrix::new(matrix(110 + i).address(), 4096, 2048),
        )
        .unwrap();
        nodes.push(Node {
            op: Operation::Reduction(PairedReduction::bf16(gemm).unwrap()),
            after: vec![i - 1],
        });
        cursor += 2;
        tpc(&mut nodes);
        for _ in 0..2 {
            let i = nodes.len();
            nodes.push(product(0, 1, i + 110, vec![i - 1]));
            cursor += 1;
        }
    }
    nodes
}

// The programs use two independent static ECBs. Decode every WREG
// between arbitrary Compact and reduction boundaries on both processors.
pub(super) fn check_registers(d: &Dag, nodes: &[Node], pairs: &[ParallelGemm]) {
    let mut seen = vec![];
    for (index, dispatch) in d.dispatches.iter().enumerate() {
        let Some(ids) = d.dispatch_nodes(index) else {
            continue;
        };
        let DispatchInfo::Work { tile, .. } = d.dispatch_map().unwrap()[index] else {
            panic!()
        };
        if tile == 0 {
            seen.extend_from_slice(ids);
        } else {
            assert_eq!(ids[0], *seen.last().unwrap());
            seen.extend_from_slice(&ids[1..]);
        }
        let triple = match *dispatch {
            Dispatch::Pipeline([m, _]) => m,
            Dispatch::Single(job, dc, sc) if job.group == Group::Mme => (job, dc, sc),
            Dispatch::Single(job, _, _) if job.group == Group::Tpc => {
                assert!(
                    ids.iter()
                        .all(|&id| matches!(nodes[id].op, Operation::Tpc(_)))
                );
                continue;
            }
            _ => panic!("unexpected mixed dispatch at {index}"),
        };
        check_job(d, nodes, triple, pairs, ids, tile);
    }
    assert_eq!(seen, (0..nodes.len()).collect::<Vec<_>>());
}

fn check_job(
    d: &Dag,
    nodes: &[Node],
    triple: (Job, u32, u32),
    pairs: &[ParallelGemm],
    ids: &[usize],
    first_tile: u32,
) {
    let (job, dc, sc) = triple;
    let start = (BASE & !0xffffffff) + u64::from(job.ecb) + u64::from(dc) * 256;
    for cp in 0..2 {
        let list = read(d, start + u64::from(sc) * 256 * cp, 64 * sc as usize);
        let mut regs = [0xfeed_cafe; 182];
        let mut reload = true;
        let mut i = 1;
        for (at, &id) in ids.iter().enumerate() {
            let first_tile = if at == 0 { first_tile } else { 0 };
            let node = &nodes[id];
            let expected = match &node.op {
                Operation::Gemm(g) => {
                    let peer = pairs.iter().find(|p| p.node == id).filter(|_| cp == 1);
                    let (active, plane) = peer.map_or((*g, cp as u32), |p| (p.second, 0));
                    (first_tile..active.tile_count().min(first_tile + 64))
                        .map(|tile| active.descriptor(tile, plane, 0).unwrap())
                        .collect()
                }
                Operation::Fp32(g) => (first_tile..g.tile_count().min(first_tile + 64))
                    .map(|tile| g.descriptor(tile, cp as u32, 0).unwrap())
                    .collect(),
                Operation::DenseF32(g) => {
                    let desc = g.selected_descriptor(0, cp as u32, 0).unwrap();
                    // An ordinary batch encodes identically on both paths.
                    if g.selection().is_none() {
                        assert_eq!(g.descriptor(0, cp as u32, 0).unwrap(), desc);
                    }
                    vec![desc]
                }
                Operation::Reduction(r) => r.descriptors(cp as u32).unwrap().to_vec(),
                Operation::CompactMme(train) => train
                    .plans()
                    .iter()
                    .map(|g| g.descriptor(0, cp as u32, 0).unwrap())
                    .collect(),
                Operation::Tpc(_) => continue,
                _ => unreachable!(),
            };
            for (part, desc) in expected.into_iter().enumerate() {
                while list[i] & 15 == 1 {
                    i += 1 + (list[i] >> 9) as usize;
                }
                assert_eq!(list[i] & 15, 5);
                let total = ((list[i] >> 16) & 0x1fff) as usize;
                let program = read(d, job.program + u64::from(list[i + 1]), total / 4);
                // A new list may include leading CP waits. Its first WD
                // must always finish with a complete 182-word reload.
                let program = if i == 1 {
                    let (prefix, full) = program.split_at(program.len() - 184);
                    assert_eq!(full[0], 91);
                    assert_eq!((full[1] >> 24) & 31, 2);
                    assert_eq!(prefix.len() % 2, 0);
                    full
                } else {
                    &program[..]
                };
                let bytes = program.len() * 4;
                match &node.op {
                    Operation::CompactMme(_) => assert_eq!(bytes, if part == 0 { 736 } else { 24 }),
                    Operation::Reduction(_) => assert_eq!(bytes, 736),
                    _ if reload && part == 0 => assert_eq!(bytes, 736),
                    _ => assert!(bytes < 736),
                }
                regs = replay_delta_words(&regs, program).0;
                assert_eq!(regs, *desc.words(), "cp {cp}, command {i}");
                i += 2;
            }
            reload = !matches!(
                node.op,
                Operation::Gemm(_) | Operation::Fp32(_) | Operation::DenseF32(_)
            );
        }
        assert!(i < list.len());
        while i < list.len() {
            assert_eq!(list[i] & 15, 1);
            i += 1 + (list[i] >> 9) as usize;
        }
        assert_eq!(i, list.len());
    }
}

#[test]
fn every_train_signals_through_its_last_slot_and_every_reduction_signals_once() {
    for (stages, lead, extra, slots) in [
        (1, 0, 0, 1),
        (1, 1, 3, 8),
        (1, 26, 2, 8),
        (1, 27, 2, 8),
        (1, 30, 2, 8),
        (1, 31, 2, 8),
        (1, 59, 44, 8),
        (2, 27, 12, 8),
        (3, 6, 1, 8),
        (4, 11, 2, 5),
    ] {
        let nodes = make(stages, lead, extra, slots);
        let control =
            prepare_compact(&nodes, Some(weights()), Fusion::RoutedPipeline, 128).unwrap();
        let d = prepare_compact(&nodes, Some(weights()), Fusion::MixedPipeline, 128).unwrap();
        assert_same_compact_table(&control, &d);
        assert_eq!(d.increments(), 2);
        assert_eq!(d.counters(), [2, 0]);
        assert_eq!(
            d.dispatch_nodes(0).unwrap(),
            (0..nodes.len()).collect::<Vec<_>>()
        );
        let Dispatch::Pipeline([m, t]) = d.dispatches[0] else {
            panic!("expected one mixed pair")
        };
        let mw = stages * (extra + slots as usize * 2 + 4);
        let tw = stages * (lead + 5);
        assert_eq!(d.compact_plan().unwrap().total_mme_wds, mw as u32);
        let mctx = read(&d, m.0.context.unwrap(), 9 * mw);
        let tctx = read(&d, t.0.context.unwrap(), 22 * tw);
        let mut mwords = mctx.chunks_exact(9);
        let mut twords = tctx.chunks_exact(22);
        let mut emitted = [0u32; 2];
        let mut targets = [[0u32; 2]; 2];
        let mut last = None;
        for node in &nodes {
            let engine = usize::from(matches!(node.op, Operation::Tpc(_)));
            let (mask, delta, inc) = if engine == 1 {
                let w = twords.next().unwrap();
                (w[15] >> 16 & 3, w[17], w[16] >> 16)
            } else {
                let w = mwords.next().unwrap();
                (w[1] >> 24 & 3, w[2], (w[1] >> 8) & 0xffff)
            };
            for (producer, bit) in [(0, 1), (1, 0)] {
                let d = (delta >> (16 * bit)) & 65535;
                assert_eq!((mask >> bit) & 1, u32::from(d > 0));
                targets[engine][producer] += d;
                assert!(targets[engine][producer] <= emitted[producer]);
            }
            // Every edge in this fixture is an explicit immediate chain.
            if let Some(previous) = last {
                assert_eq!(targets[engine][previous], emitted[previous]);
            }
            last = Some(engine);
            match &node.op {
                Operation::CompactMme(train) => {
                    assert_eq!(inc, 1);
                    assert_eq!(mask & 1, 1);
                    for _ in 1..train.slots() {
                        assert_eq!(mwords.next().unwrap(), mme_context(CMD_COMMIT));
                    }
                    emitted[0] += train.slots();
                }
                Operation::Reduction(_) => {
                    assert_eq!(inc, 0);
                    assert_eq!(mwords.next().unwrap(), mme_context(CMD_COMMIT));
                    emitted[0] += 1;
                }
                Operation::Tpc(_) => {
                    assert_eq!(inc, if emitted[1] == 0 { 32 } else { 1 });
                    emitted[1] += inc;
                }
                _ => {
                    assert_eq!(inc, 1);
                    emitted[0] += 1;
                }
            }
        }
        assert_eq!(
            emitted,
            [u32::try_from(mw - stages).unwrap(), tw as u32 + 31]
        );
        assert!(mwords.next().is_none() && twords.next().is_none());
        check_registers(&d, &nodes, &[]);
        check_marked_and_workers(&d, 26);
    }
}

#[test]
fn cuts_preserve_complete_publications_physical_credits_and_reduction_pairs() {
    check_cuts(Fusion::MixedPipeline);
    check_cuts(Fusion::BalancedMixed);
}

fn check_cuts(policy: Fusion) {
    let mut saved = 0;
    for (n, lead, extra, slots) in [
        (2, 29, 13, 8),
        (3, 60, 15, 8),
        (3, 1, 63, 8),
        (4, 2, 57, 4),
        (4, 31, 2, 16),
        (7, 28, 19, 8),
    ] {
        let nodes = make(n, lead, extra, slots);
        let control =
            prepare_compact(&nodes, Some(weights()), Fusion::RoutedPipeline, 128).unwrap();
        for depth in [5, 6, 9, 128] {
            let d = prepare_compact(&nodes, Some(weights()), policy, depth).unwrap();
            if policy == Fusion::BalancedMixed {
                let old =
                    prepare_compact(&nodes, Some(weights()), Fusion::MixedPipeline, depth).unwrap();
                assert!(d.increments() <= old.increments());
                assert!(d.image.len() <= old.image.len());
                assert!(d.windows.len() <= old.windows.len());
                if d.increments() == old.increments() {
                    assert_eq!(d.image, old.image);
                }
                saved += old.increments() - d.increments();
            }
            assert_same_compact_table(&control, &d);
            let mut seen = Vec::new();
            let mut total = [0, 0];
            let mut workers = 0;
            let mut window = 0;
            let mut stock = 0;
            let mut routed = 0;
            let mut last_end = 0;
            for (dispatch, _) in d.dispatches.iter().enumerate() {
                if let Some(group) = d.dispatch_nodes(dispatch) {
                    seen.extend_from_slice(group);
                    let mut counts = [0, 0];
                    for &id in group {
                        match &nodes[id].op {
                            Operation::Tpc(_) => counts[1] += 1,
                            Operation::Gemm(_) => {
                                counts[0] += 1;
                                stock += 1;
                            }
                            Operation::Reduction(_) => {
                                counts[0] += 2;
                                stock += 2;
                            }
                            Operation::CompactMme(train) => {
                                counts[0] += train.slots();
                                routed += train.slots();
                                // Only the second half may begin a new
                                // list without a local synchronizing TPC.
                                let first = matches!(nodes[id - 2].op, Operation::Tpc(_));
                                if first {
                                    assert!(group.contains(&(id - 1)));
                                }
                            }
                            _ => unreachable!(),
                        }
                    }
                    for i in [0, 1] {
                        assert!(counts[i] <= 64);
                        total[i] += counts[i];
                        if counts[i] > 0 {
                            workers += [2, 24][i];
                        }
                    }
                }
                if let Some(w) = d
                    .windows
                    .get(window)
                    .filter(|w| w.end == dispatch as u32 + 1)
                {
                    assert!((1..depth).contains(&(w.end - last_end)));
                    assert_eq!((w.routed, w.stock), (routed, stock));
                    last_end = w.end;
                    window += 1;
                }
            }
            assert_eq!(
                total,
                [
                    n as u32 * (extra as u32 + 2 * slots + 4),
                    (n * (lead + 5)) as u32
                ]
            );
            assert_eq!(seen, (0..nodes.len()).collect::<Vec<_>>());
            assert_eq!(window, d.windows.len());
            if window > 0 {
                assert_eq!(d.increments(), last_end);
            } else {
                assert!(d.increments() < depth);
            }
            check_marked_and_workers(&d, workers);
        }
    }
    if policy == Fusion::BalancedMixed {
        assert!(saved > 0);
    }
}

#[test]
fn missing_publication_ancestry_never_defaults_to_slot_order() {
    let mut nodes = make(1, 3, 2, 8);
    let first = nodes
        .iter()
        .position(|n| matches!(n.op, Operation::CompactMme(_)))
        .unwrap();
    let saved = nodes[first - 1].after.clone();
    nodes[first - 1].after.clear();
    assert!(prepare_compact(&nodes, Some(weights()), Fusion::MixedPipeline, 128).is_err());
    assert!(prepare_compact(&nodes, Some(weights()), Fusion::BalancedMixed, 128).is_err());
    nodes[first - 1].after = saved;
    nodes[first + 2].after.clear();
    assert!(prepare_compact(&nodes, Some(weights()), Fusion::MixedPipeline, 128).is_err());
    assert!(prepare_compact(&nodes, Some(weights()), Fusion::BalancedMixed, 128).is_err());
}

#[test]
fn parallel_gemms_preserve_compact_slots_and_per_engine_registers() {
    let mut saved = 0;
    for (stages, lead, extra, slots) in [
        (1, 1, 3, 8),
        (2, 4, 5, 8),
        (3, 1, 63, 8),
        (7, 28, 19, 8),
        (2, 29, 13, 8),
        (3, 60, 15, 8),
        (4, 2, 57, 4),
        (4, 31, 2, 16),
    ] {
        let nodes = make(stages, lead, extra, slots);
        let mut pairs = Vec::new();
        for (id, node) in nodes.iter().enumerate() {
            if matches!(node.op, Operation::Gemm(_)) && id % 3 != 1 {
                let n = if id % 2 == 0 { 4 } else { 64 };
                let second = Gemm::contiguous(
                    64,
                    64,
                    n,
                    Input::Bf16,
                    matrix(0).address(),
                    matrix(3).address(),
                    matrix(600 + pairs.len()).address(),
                )
                .unwrap();
                pairs.push(ParallelGemm { node: id, second });
            }
        }
        assert!(pairs.len() >= 2);
        let build = |pairs: &[ParallelGemm], policy| {
            Dag::compile(
                &GraphNodes::new(&nodes, pairs)?,
                &[data(), weights()],
                span(0, (Dag::page_count(&nodes)? * PAGE) as u64),
                &[
                    KernelBinding::from_authenticated(code(), &kernel(&[0; 32])),
                    KernelBinding::from_authenticated(
                        super::long_runs::pub_code(),
                        &kernel(&[0; 64]),
                    ),
                ],
                &pool(),
                None,
                Signaling::Fused {
                    table: Some(span(10 << 20, PAGE as u64)),
                    depth: 128,
                    policy,
                },
            )
        };
        for policy in [
            Fusion::MixedPipeline,
            Fusion::BalancedMixed,
            Fusion::MixedThroughput,
        ] {
            let base = prepare_compact(&nodes, Some(weights()), policy, 128).unwrap();
            let d = build(&pairs, policy).unwrap();
            assert_same_compact_table(&base, &d);
            assert_eq!(d.issued_mme_wds, base.issued_mme_wds);
            assert_ne!(d.image().1, base.image().1);
            assert!(d.parallel.is_empty());
            check_registers(&d, &nodes, &pairs);
            if policy == Fusion::BalancedMixed {
                saved +=
                    build(&pairs, Fusion::MixedPipeline).unwrap().increments() - d.increments();
            }
            if stages <= 2 {
                // A second result cannot overwrite the implicit zero of
                // a passthrough slot or a later device-published route.
                let mut bad = pairs.clone();
                bad[0].second = Gemm::contiguous(
                    64,
                    64,
                    4,
                    Input::Bf16,
                    matrix(0).address(),
                    matrix(3).address(),
                    matrix(32).address(),
                )
                .unwrap();
                assert_eq!(build(&bad, policy).err(), Some(PacketError::Address));
            }
        }
    }
    assert!(saved > 0);
}
