// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

fn linear(k: &Authenticated<'_>, pattern: &str) -> Vec<Node> {
    pattern
        .bytes()
        .enumerate()
        .map(|(i, op)| {
            let after = i.checked_sub(1).into_iter().collect();
            if op == b'm' {
                product(i + 1, 0, i + 2, after)
            } else {
                Node {
                    op: add_from(k, i + 1, i + 2, Cache::Prefetch),
                    after,
                }
            }
        })
        .collect()
}

fn compile(nodes: &[Node], k: &Authenticated<'_>) -> Result<Dag> {
    Dag::new_pipelined(nodes, &[data()], commands(), &[(code(), k)], &pool())
}

fn jobs(d: &Dag, i: usize) -> Vec<Job> {
    match d.dispatches[i] {
        Dispatch::Single(j, 1, 1) => vec![j],
        Dispatch::Pipeline([(m, 1, 1), (t, 1, 1)]) => vec![m, t],
        _ => panic!("unexpected list"),
    }
}

fn read(d: &Dag, addr: u64, len: usize) -> Vec<u32> {
    let pos = (addr - BASE) as usize;
    d.image[pos..pos + len * 4]
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

fn dynamic_words(d: &Dag, j: Job) -> Vec<u32> {
    read(d, (BASE & !0xffff_ffff) | u64::from(j.ecb), 64)
}

fn compiled_list_bytes(
    k: &Authenticated<'_>,
    cases: Vec<String>,
    compile: impl Fn(&[Node], &Authenticated<'_>) -> Result<Dag>,
) -> (usize, Vec<u8>) {
    let mut bytes = vec![];
    let mut jobs_count = 0;
    for s in cases {
        let nodes = linear(k, &s);
        let d = compile(&nodes, k).unwrap();
        assert_eq!(d.increments(), 1, "{s}");
        assert_eq!(
            d.dispatch_nodes(0).unwrap(),
            (0..nodes.len()).collect::<Vec<_>>()
        );
        let mut workers = 0;
        for (j, dc, _) in jobs_with_chunks(&d, 0) {
            jobs_count += 1;
            workers += j.group.engines() as usize;
            let base = (BASE & !0xffff_ffff) | u64::from(j.ecb);
            let header = read(&d, base, 1)[0];
            let list_bytes = header >> 8;
            assert_eq!(header & 0xff, 32);
            assert_eq!(dc * 256, list_bytes);
            assert!(matches!(list_bytes, 256 | 512 | 768 | 1024));
            let mut words = read(&d, base, list_bytes as usize / 4);
            let (letter, stride) = match j.group {
                Group::Edma => panic!("unexpected eDMA work in two-group fixture"),
                Group::Mme => ('m', 9),
                Group::Tpc => ('t', 22),
            };
            let count = s.matches(letter).count();
            let contexts = read(&d, j.context.unwrap(), count * stride);
            for wd in contexts.chunks_exact(stride) {
                match j.group {
                    Group::Edma => panic!("unexpected eDMA work in two-group fixture"),
                    Group::Mme => {
                        assert_eq!(wd[0], 0x3ff);
                        assert_eq!(wd[3..], [0; 6]);
                        words.extend_from_slice(&wd[1..3]);
                    }
                    Group::Tpc => {
                        assert_eq!(wd[18..], [0; 4]);
                        words.extend([wd[15] & !255, wd[16], wd[17]]);
                    }
                }
            }
            bytes.extend(words.into_iter().flat_map(u32::to_le_bytes));
        }
        worker_trace::check_streams(&d, workers);
        let marked = d
            .marked(span(8 << 20, (d.marker_pages() * PAGE) as u64))
            .unwrap();
        assert_eq!(marked.increments(), 1);
    }
    (jobs_count, bytes)
}

#[test]
fn long_pipeline_matches_normalized_compile_only_sweep() {
    // Tier C, 1.24.2. Full dynamic streams including chunk-end NOPs.
    // The same normalization is applied to both sweeps.
    let k = kernel(&[0; 32]);
    let mut cases = vec!["mmtt".repeat(32), "mttm".repeat(32), "tmmttm".repeat(21)];
    for n in 20..=64 {
        cases.extend(["m", "t", "mt", "tm"].map(|s| s.repeat(n)));
    }
    cases.sort();
    assert_eq!(cases.len(), 183);
    assert_eq!(cases.iter().map(String::len).sum::<usize>(), 11722);
    let (jobs_count, bytes) = compiled_list_bytes(&k, cases, compile_long);
    assert_eq!((jobs_count, bytes.len()), (276, 294884));
    assert_eq!(
        sha384(&bytes),
        [
            0xd1, 0x5b, 0x4e, 0x46, 0x97, 0xda, 0x2c, 0x3a, 0x28, 0xe1, 0x63, 0x09, 0x91, 0xfa,
            0x21, 0x64, 0x4c, 0x73, 0x1b, 0x87, 0x68, 0x90, 0x90, 0x89, 0x3d, 0xf7, 0x93, 0x15,
            0x05, 0xbb, 0xf9, 0xd3, 0x50, 0x97, 0xb7, 0x65, 0x41, 0xbe, 0x78, 0x13, 0x4b, 0xe9,
            0x92, 0xa9, 0x19, 0xc4, 0x8e, 0xa2
        ]
    );
}

#[test]
fn stock_dynamic_and_virtual_fields_match_compile_only_sweep() {
    // Tier C, normalized references described in DIRECT_SCAL_PIPELINE.md.
    // No vendor software, compiler output or live device required here.
    let k = kernel(&[0; 32]);
    let mut cases: Vec<String> = [
        "mmt", "mtm", "mttm", "mttmmttm", "mtttmtm", "tmm", "tmmt", "tmt", "ttmttmtm", "ttttmmt",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    cases.extend([
        "mmtt".repeat(10),
        "ttmm".repeat(4),
        "ttmm".repeat(10),
        "tm".repeat(13) + &"mt".repeat(7),
    ]);
    for n in 1..=20 {
        cases.extend(["m".repeat(n), "t".repeat(n), "mt".repeat(n)]);
        if n <= 12 || n == 20 {
            cases.push("tm".repeat(n));
        }
    }
    cases.sort();
    assert_eq!(cases.len(), 87);
    let (jobs_count, bytes) = compiled_list_bytes(&k, cases, compile);
    assert_eq!((jobs_count, bytes.len()), (134, 46532));
    assert_eq!(
        sha384(&bytes),
        [
            0xda, 0xec, 0x70, 0x45, 0x89, 0x12, 0xf0, 0x0d, 0xf1, 0x67, 0xb5, 0xd7, 0xd3, 0x51,
            0xfb, 0x62, 0x5b, 0xf6, 0xdf, 0xa0, 0x72, 0x62, 0xad, 0x4e, 0x86, 0x43, 0xcf, 0x39,
            0x84, 0x34, 0x4d, 0xd7, 0x96, 0x62, 0x5b, 0x7a, 0xd0, 0x46, 0x6a, 0xfc, 0x1f, 0x4f,
            0xb7, 0xfc, 0xa4, 0xeb, 0xbe, 0x8d
        ]
    );
}

// Reconstruct availability from the bytes. No ordering is inferred from
// the relative positions of the two jobs in a scheduler dispatch.
fn audit_edges(d: &Dag, nodes: &[Node]) {
    let mut done = [0u128; 2];
    let mut relayed = None;
    let mut signals = vec![];
    let mut all = 0u128;
    for (i, info) in d.dispatch_map().unwrap().iter().enumerate() {
        let lists = jobs(d, i);
        match info {
            DispatchInfo::Signal(Group::Tpc) => {
                let j = lists[0];
                assert_eq!(j.context, None);
                assert_eq!(read(d, j.program, 4), pool().signal(1).unwrap());
                signals.push(done[1]);
                continue;
            }
            DispatchInfo::TpcRelay => {
                let j = lists[0];
                assert_eq!(j.context, None);
                assert_eq!(j.program_bytes, 192);
                for cp in 0..2 {
                    for r in 0..12 {
                        let reg = sync::fence_address(Group::Tpc, cp + 2 * r);
                        let at = j.program + u64::from(cp * 192 + r * 16);
                        assert_eq!(read(d, at, 4), sync::message(reg, 1));
                    }
                }
                assert!(relayed.replace(done[0]).is_none());
                continue;
            }
            DispatchInfo::Work { tile: 0, .. } => (),
            _ => panic!("unexpected static work"),
        }
        let ids = d.dispatch_nodes(i).unwrap();
        let mut sequence = [Vec::new(), Vec::new()];
        for job in lists {
            let group = job.group as usize;
            let n = ids
                .iter()
                .filter(|&&id| usize::from(matches!(nodes[id].op, Operation::Tpc(_))) == group)
                .count();
            if group == 0 && job.program_bytes > 736 {
                let stride = 736 * n + 24;
                let target = read(d, job.program, 1)[0] >> 17;
                assert!(target > 0 && target.is_multiple_of(24));
                let gate = pool().monitor_plan(1, 0, target, Group::Mme, None).unwrap();
                for cp in 0..2 {
                    let at = job.program + (stride * cp) as u64;
                    assert_eq!(read(d, at, 4), pool().arm_message(&gate, cp));
                    assert_eq!(read(d, at + 16, 2), qman_fence3());
                }
                done[0] |= signals[target as usize / 24 - 1];
            } else if group == 1 && read(d, job.program, 2) == qman_fence3() {
                done[1] |= relayed.take().unwrap();
            }
            let mut slots: [Option<Vec<u32>>; 8] = Default::default();
            let mut pending = std::collections::VecDeque::new();
            let dynamic = dynamic_words(d, job);
            let mut pos = 2;
            while dynamic[pos] & 15 != 1 {
                let cmd = dynamic[pos];
                pos += 1;
                match cmd & 15 {
                    3 => {
                        let bytes = (cmd >> 8) & 1023;
                        let dst = (cmd >> 18) & 8191;
                        assert_eq!(bytes, [36, 88][group]);
                        assert_eq!(dst % bytes, 0);
                        let slot = (dst / bytes) as usize;
                        let ctx = job.context.unwrap() + u64::from(dynamic[pos]);
                        pos += 1;
                        assert!(
                            slots[slot]
                                .replace(read(d, ctx, bytes as usize / 4))
                                .is_none()
                        );
                        pending.push_back(slot);
                    }
                    2 => {
                        assert_eq!((cmd >> 5) & 7, 1);
                        let slot = (cmd >> 11 & 7) as usize;
                        assert_eq!(pending.pop_front(), Some(slot));
                        sequence[group].push(slots[slot].take().unwrap());
                    }
                    _ => panic!("bad dynamic list"),
                }
            }
            assert!(pending.is_empty());
            assert_eq!(sequence[group].len(), n);
        }
        let mut waited = done;
        let mut target = [[0; 2]; 2];
        let mut complete: [Vec<u128>; 2] = Default::default();
        for &id in ids {
            let g = usize::from(matches!(nodes[id].op, Operation::Tpc(_)));
            let wd = &sequence[g][complete[g].len()];
            let (mask, delta) = if g == 0 {
                assert_eq!(wd[1] & 0xffffff, 0x101);
                (wd[1] >> 24, wd[2])
            } else {
                assert_eq!(
                    wd[16],
                    if complete[1].is_empty() {
                        32 << 16
                    } else {
                        1 << 16
                    }
                );
                (wd[15] >> 16, wd[17])
            };
            assert!(mask <= 3);
            for bit in 0..2 {
                let p = 1 - bit;
                let inc = (delta >> (bit * 16)) & 0xffff;
                assert_eq!(inc > 0, mask & (1 << bit) != 0);
                if inc != 0 {
                    target[g][p] += inc as usize;
                    // Future targets, wrong-engine deltas and unresolved
                    // cycles fail the independent ready-prefix walk.
                    let index = target[g][p].checked_sub([1, 32][p]).unwrap();
                    waited[g] |= complete[p][index];
                }
            }
            for &parent in &nodes[id].after {
                assert_ne!(waited[g] & (1u128 << parent), 0, "missing {parent} -> {id}");
            }
            if g == 1 {
                assert_eq!(waited[1] & done[1], done[1], "TPC cache sequence");
            }
            assert_eq!(all & (1u128 << id), 0);
            all |= 1u128 << id;
            done[g] |= waited[g] | (1u128 << id);
            complete[g].push(done[g]);
        }
    }
    assert_eq!(all, (1u128 << nodes.len()) - 1);
    assert_eq!(d.counters(), [0, signals.len() as u32 * 24]);
    assert!(relayed.is_none());
}

#[test]
fn exhaustive_virtual_waits_and_seeded_external_gates() {
    let k = kernel(&[0; 32]);
    let make = |i: usize, tpc: bool, after: Vec<usize>| {
        if tpc {
            Node {
                op: add_from(&k, 0, i + 2, Cache::Prefetch),
                after,
            }
        } else {
            product(0, 1, i + 2, after)
        }
    };
    let n = if cfg!(debug_assertions) { 4 } else { 5 };
    let skip = n * (n - 1) / 2;
    for mask in 0u32..1 << (n + skip) {
        let mut bit = 0;
        let mut nodes = vec![];
        for i in 0..n {
            let mut after = vec![];
            for dep in 0..i {
                if (mask & (1 << bit)) != 0 {
                    after.push(dep);
                }
                bit += 1;
            }
            nodes.push(make(i, mask & (1 << (skip + i)) != 0, after));
        }
        let d = compile(&nodes, &k).unwrap();
        assert_eq!(d.increments(), 1);
        audit_edges(&d, &nodes);
    }
    let mut state = 31847u32;
    let mut next = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        state >> 16
    };
    for seed in 0..96 {
        let mut nodes = vec![];
        for i in 0..92 {
            let mut after = vec![];
            for dep in (0..i).rev() {
                if next() % 17 == 0 {
                    after.push(dep);
                }
            }
            nodes.push(make(i, next() % 6 <= seed % 5, after));
        }
        let d = compile(&nodes, &k).unwrap();
        audit_edges(&d, &nodes);
    }
}

#[test]
fn pipeline_preserves_data_hazards_and_rejects_short_command_space() {
    let k = kernel(&[0; 32]);
    let mut nodes = linear(&k, &"mt".repeat(24));
    let d = compile(&nodes, &k).unwrap();
    audit_edges(&d, &nodes);
    assert_eq!(d.counters(), [0, 24]);
    let short = span(0, d.image().0.bytes() - PAGE as u64);
    assert!(matches!(
        Dag::new_pipelined(&nodes, &[data()], short, &[(code(), &k)], &pool()),
        Err(PacketError::CommandSpace)
    ));
    nodes[40].after.clear();
    assert!(matches!(compile(&nodes, &k), Err(PacketError::Address)));
    nodes[40].after = vec![39, 39];
    assert!(matches!(compile(&nodes, &k), Err(PacketError::Job)));
}

#[test]
fn mixed_context_reuse_preserves_all_publications_and_window_totals() {
    use super::long_runs::{
        assert_same_compact_table, check_marked_and_workers, compact_train, prepare_compact,
        route_writer,
    };
    let k = kernel(&[0; 32]);
    for length in [1usize, 7, 8, 9, 19, 20, 21, 24] {
        let mut nodes = vec![];
        let mut route = 0;
        let mut after = Vec::new();
        let mut groups = vec![];
        let mut dst = 40;
        for i in 0..3 {
            let mut begin = nodes.len();
            for j in 0..length {
                let t = Node {
                    op: add_from(&k, 0, dst, Cache::Prefetch),
                    after: after.clone(),
                };
                nodes.push(t);
                nodes.push(product(0, 1, dst + 1, vec![nodes.len() - 1]));
                dst += 2;
                after = vec![nodes.len() - 1];
                if (j + 1) % 20 == 0 || j + 1 == length {
                    groups.push((begin..nodes.len(), 26));
                    begin = nodes.len();
                }
            }
            // Neither ordinary prefix nor the two train barriers may absorb the writer.
            route += length as u64;
            let writer = nodes.len();
            nodes.push(route_writer(16, route, after));
            nodes.push(compact_train(8, route, 9 + 2 * i, vec![writer]));
            nodes.push(compact_train(
                8,
                route + 8,
                10 + 2 * i,
                vec![writer, writer + 1],
            ));
            groups.extend([(writer..writer + 2, 26), (writer + 2..writer + 3, 2)]);
            route += 16;
            after = vec![writer + 2];
        }
        let ctrl = prepare_compact(&nodes, None, Fusion::RoutedSync, 128).unwrap();
        let piped = prepare_compact(&nodes, None, Fusion::Pipelined, 6).unwrap();
        assert_same_compact_table(&ctrl, &piped);
        let short = prepare_compact(&nodes, None, Fusion::PipelinedShort, 6).unwrap();
        super::short_programs::assert_full_vs_short_equivalent(&piped, &short);
        if length >= 2 {
            assert!(
                short.mme_static_program_bytes().unwrap()[0]
                    < piped.mme_static_program_bytes().unwrap()[0]
            );
        }
        let mut expected = groups.iter();
        let mut releases = 0;
        for (i, dispatch) in piped.dispatches.iter().enumerate() {
            let Some(ids) = piped.dispatch_nodes(i) else {
                continue;
            };
            let (range, _) = expected.next().unwrap();
            assert!(ids.iter().copied().eq(range.clone()));
            if matches!(nodes[ids[0]].op, Operation::Tpc(_))
                && matches!(nodes[ids[1]].op, Operation::CompactMme(_))
            {
                let Dispatch::Fused([(t, ..), (m, ..)]) = dispatch else {
                    panic!()
                };
                assert_eq!((t.group, m.group), (Group::Tpc, Group::Mme));
                let offset = (m.context.unwrap() - BASE) as usize;
                let mut c = mme_context(CMD_COMMIT);
                c[1] |= 1 << 24;
                c[2] = 32;
                assert_eq!(
                    piped.image[offset..offset + 36],
                    c.map(u32::to_le_bytes).as_flattened()[..]
                );
                releases += 1;
            }
        }
        assert!(expected.next().is_none());
        assert_eq!(releases, 3);
        let mut prev = 0;
        for w in &piped.windows {
            assert!((1..6).contains(&(w.end - prev)));
            prev = w.end;
        }
        let end = piped.windows.last().unwrap();
        assert_eq!(end.end, piped.increments());
        assert_eq!((end.stock, end.routed), (length as u32 * 3, 48));
        assert_eq!(end.counters, piped.counters());
        check_marked_and_workers(&piped, groups.iter().map(|(_, r)| r).sum());
    }
}

#[test]
fn small_windows_split_only_when_the_complete_proof_does_not_fit() {
    use super::long_runs::{assert_same_compact_table, compact_train, prepare_compact};
    let k = kernel(&[0; 32]);
    let mut nodes = vec![
        compact_train(8, 0, 9, vec![]),
        Node {
            op: add(&k, 11, Cache::Prefetch),
            after: vec![0],
        },
        product(0, 1, 10, vec![0]),
    ];
    for policy in [Fusion::Pipelined, Fusion::PipelinedShort] {
        let wide = prepare_compact(&nodes, None, policy, 4).unwrap();
        let tight = prepare_compact(&nodes, None, policy, 3).unwrap();
        assert_same_compact_table(&wide, &tight);
        assert!(
            wide.dispatches
                .iter()
                .any(|d| matches!(d, Dispatch::Pipeline(_)))
        );
        assert!(
            !tight
                .dispatches
                .iter()
                .any(|d| matches!(d, Dispatch::Pipeline(_)))
        );
        assert_eq!(tight.counters(), [2, 0]);
        assert_eq!(
            tight.windows.iter().map(|w| w.end).collect::<Vec<_>>(),
            [1, 3, 5]
        );
        assert_eq!(tight.windows.last().unwrap().stock, 1);
        assert_eq!(tight.windows.last().unwrap().routed, 8);
        assert!(matches!(
            prepare_compact(&nodes, None, policy, 2),
            Err(PacketError::Completion)
        ));
    }
    nodes[1].after.clear();
    // No relay. A paired list plus its terminal MME signal fits depth 3.
    let d = prepare_compact(&nodes, None, Fusion::Pipelined, 3).unwrap();
    assert!(
        d.dispatches
            .iter()
            .any(|d| matches!(d, Dispatch::Pipeline(_)))
    );
}

#[test]
fn only_cross_list_matrix_readers_require_the_static_tpc_signal() {
    let k = kernel(&[0; 32]);
    // A virtual TPC -> MME edge followed by a TPC reader in the next
    // list. A later same-engine edge cannot consume a static TPC signal.
    let mut nodes = vec![
        Node {
            op: add(&k, 40, Cache::Prefetch),
            after: vec![],
        },
        product(0, 1, 41, vec![0]),
    ];
    for i in 1..=20 {
        nodes.push(Node {
            op: add(&k, 41 + i, Cache::Prefetch),
            after: vec![0],
        });
    }
    let d = compile(&nodes, &k).unwrap();
    assert_eq!(d.counters(), [0, 0]);
    assert_eq!(d.increments(), 2);
    nodes.push(product(0, 1, 70, vec![0]));
    let d = compile(&nodes, &k).unwrap();
    assert_eq!(d.counters(), [0, 24]);
    assert_eq!(d.increments(), 3);
    // A newer local TPC predecessor covers the external one.
    nodes.last_mut().unwrap().after.push(21);
    let d = compile(&nodes, &k).unwrap();
    assert_eq!(d.counters(), [0, 0]);
    assert_eq!(d.increments(), 2);
}

fn compile_long(nodes: &[Node], k: &Authenticated<'_>) -> Result<Dag> {
    Dag::new_long_pipeline(nodes, &[data()], commands(), &[(code(), k)], &pool())
}

fn jobs_with_chunks(d: &Dag, i: usize) -> Vec<(Job, u32, u32)> {
    match d.dispatches[i] {
        Dispatch::Single(j, dc, sc) => vec![(j, dc, sc)],
        Dispatch::Pipeline(pair) => pair.to_vec(),
        _ => panic!("unexpected dispatch variant in long-pipeline audit"),
    }
}

fn read_at(d: &Dag, addr: u64, words: usize) -> Vec<u32> {
    let pos = (addr - d.storage.address()) as usize;
    d.image[pos..pos + words * 4]
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

fn expected_dyn_chunks(n: usize) -> u32 {
    let mut words = 2usize; // LIST_SIZE + NOP|SWITCH
    for _ in 0..n.min(8) {
        if words % 64 == 63 {
            words += 1;
        }
        words += 2;
    }
    for i in 0..n {
        words += 1;
        if i + 8 < n {
            if words % 64 == 63 {
                words += 1;
            }
            words += 2;
        }
    }
    words.div_ceil(64) as u32
}

fn expected_static_chunks(n: usize) -> u32 {
    let mut words = 1usize; // LIST_SIZE
    for _ in 0..n {
        if words % 64 == 63 {
            words += 1;
        }
        words += 2;
    }
    words += 1; // NOP|SWITCH
    words.div_ceil(64) as u32
}

// Independent multi-chunk ECB, yield, 8-slot context ring, 32-SOB TPC wrap,
// CCB encoding, and dependency-coverage audit supporting arbitrary node counts.
fn audit_long_pipeline(d: &Dag, nodes: &[Node]) {
    let n_total = nodes.len();
    let mut done = [vec![false; n_total], vec![false; n_total]];
    let mut relayed: Option<Vec<bool>> = None;
    let mut signals: Vec<Vec<bool>> = vec![];
    let mut all = vec![false; n_total];
    let or_into = |dst: &mut [bool], src: &[bool]| {
        for (a, &b) in dst.iter_mut().zip(src) {
            *a |= b;
        }
    };

    // Verify CCB encoding on a wrapping PI with exact single-chunk flags.
    let ccb = d
        .enqueue(Ccb::new(u32::MAX - 3, 256, 4).unwrap(), 1, CG, [4, 24], 128)
        .unwrap();
    let ccb_words = ccb.finish().unwrap();

    for (i, info) in d.dispatch_map().unwrap().iter().enumerate() {
        let lists = jobs_with_chunks(d, i);
        match info {
            DispatchInfo::Signal(Group::Tpc) => {
                let (j, dc, sc) = lists[0];
                assert_eq!((dc, sc), (1, 1));
                assert_eq!(j.context, None);
                assert_eq!(read_at(d, j.program, 4), pool().signal(1).unwrap());
                signals.push(done[1].clone());
                continue;
            }
            DispatchInfo::TpcRelay => {
                let (j, dc, sc) = lists[0];
                assert_eq!((dc, sc), (1, 1));
                assert_eq!(j.context, None);
                assert_eq!(j.program_bytes, 192);
                for cp in 0..2 {
                    for r in 0..12 {
                        let reg = sync::fence_address(Group::Tpc, cp + 2 * r);
                        let at = j.program + u64::from(cp * 192 + r * 16);
                        assert_eq!(read_at(d, at, 4), sync::message(reg, 1));
                    }
                }
                assert!(relayed.replace(done[0].clone()).is_none());
                continue;
            }
            DispatchInfo::Work { tile: 0, .. } => (),
            _ => panic!("unexpected dispatch info {info:?} at {i}"),
        }
        let ids = d.dispatch_nodes(i).unwrap();
        let mut sequence = [Vec::new(), Vec::new()];
        for (job, dyn_c, st_c) in lists {
            let group = job.group as usize;
            let n = ids
                .iter()
                .filter(|&&id| usize::from(matches!(nodes[id].op, Operation::Tpc(_))) == group)
                .count();
            assert!((1..=64).contains(&n));
            assert_eq!(
                dyn_c,
                expected_dyn_chunks(n),
                "dyn chunks mismatch for n={n}"
            );
            assert_eq!(
                st_c,
                expected_static_chunks(n),
                "static chunks mismatch for n={n}"
            );
            assert!(job.program.is_multiple_of(8));
            assert!(job.ecb.is_multiple_of(256));

            // Check DISPATCH_COMPUTE_ECB_LIST_V3 word triplet in CCB.
            let single = u32::from(st_c == 1) | (u32::from(dyn_c == 1) << 1);
            let dw0 = 7 | (1 << 7) | ((job.group as u32) << 10) | (single << 14);
            let dw1 = dyn_c | ((u32::from(job.per_engine) * st_c) << 16);
            assert!(
                ccb_words.windows(3).any(|w| w == [dw0, dw1, job.ecb]),
                "missing CCB dispatch for (group={group}, d={dyn_c}, s={st_c})"
            );

            // Independently decode static ECB(s): no chunk boundary crossings, exact yields,
            // exact LIST_SIZE, valid 8-byte aligned program offsets, and MME/TPC gate checks.
            let ecb_base = (d.storage.address() & !0xffff_ffff) | u64::from(job.ecb);
            let cp_count = if job.per_engine { 2 } else { 1 };
            let mut cp_first_addrs = [0u64; 2];
            for (cp, first_addr) in cp_first_addrs.iter_mut().enumerate().take(cp_count) {
                let st_addr = ecb_base + u64::from(dyn_c + st_c * cp as u32) * 256;
                let st_words = read_at(d, st_addr, st_c as usize * 64);
                assert_eq!(
                    st_words[0],
                    ((st_c * 256) << 8) | (1 << 5),
                    "static LIST_SIZE mismatch cp={cp}"
                );
                let mut sp = 1usize;
                let mut seen = 0usize;
                let mut prev_end = 0u64;
                loop {
                    let w = st_words[sp];
                    if w == 0x101 {
                        sp += 1;
                        break;
                    }
                    if w & 0x1ff == 1 {
                        let pad = (w >> 9) as usize;
                        assert_eq!(w & (1 << 4), 0, "static pad NOP must not yield");
                        assert!(st_words[sp + 1..sp + 1 + pad].iter().all(|&z| z == 0));
                        sp += 1 + pad;
                        continue;
                    }
                    assert_ne!(
                        sp % 64,
                        63,
                        "STATIC_DESC_V2 crossed 256B chunk boundary at word {sp}"
                    );
                    assert_eq!(
                        w & !(0x1fff << 16),
                        5 | (1 << 4) | (0xfe << 8) | (1 << 29),
                        "bad STATIC_DESC_V2 word {w:#010x}"
                    );
                    let len = (w >> 16) & 0x1fff;
                    assert!(len >= 8 && len.is_multiple_of(8));
                    let prog_off = st_words[sp + 1];
                    let prog_addr = job.program + u64::from(prog_off);
                    assert!(prog_addr.is_multiple_of(8));
                    if seen == 0 {
                        assert_eq!(len, job.program_bytes);
                        *first_addr = prog_addr;
                    } else {
                        assert_eq!(prog_addr, prev_end);
                    }
                    prev_end = prog_addr + u64::from(len);
                    seen += 1;
                    sp += 2;
                }
                assert_eq!(seen, n, "static WD count mismatch cp={cp}");
                let rem = st_words.len() - sp;
                assert!(rem < 64, "unnecessary trailing static chunk");
                if rem > 0 {
                    assert_eq!(st_words[sp], 1 | (((rem - 1) as u32) << 9));
                    assert!(st_words[sp + 1..].iter().all(|&z| z == 0));
                }
            }

            if group == 0 && job.program_bytes > 736 {
                let target = read_at(d, cp_first_addrs[0], 1)[0] >> 17;
                assert!(target > 0 && target.is_multiple_of(24));
                let gate = pool().monitor_plan(1, 0, target, Group::Mme, None).unwrap();
                for (cp, &at) in cp_first_addrs.iter().enumerate() {
                    assert_eq!(read_at(d, at, 4), pool().arm_message(&gate, cp));
                    assert_eq!(read_at(d, at + 16, 2), qman_fence3());
                }
                or_into(&mut done[0], &signals[target as usize / 24 - 1]);
            } else if group == 1 && read_at(d, cp_first_addrs[0], 2) == qman_fence3() {
                or_into(&mut done[1], &relayed.take().unwrap());
            }

            // Independently decode multi-chunk dynamic ECB: no chunk boundary crossings,
            // exact yields, exact 8-slot context ring without overwriting live slots.
            let dyn_words = read_at(d, ecb_base, dyn_c as usize * 64);
            assert_eq!(
                dyn_words[0],
                ((dyn_c * 256) << 8) | (1 << 5),
                "dynamic LIST_SIZE mismatch"
            );
            assert_eq!(dyn_words[1], 0x101);
            let mut slots: [Option<Vec<u32>>; 8] = Default::default();
            let mut pending = std::collections::VecDeque::new();
            let mut pos = 2usize;
            let mut dma_idx = 0usize;
            let mut wd_idx = 0usize;
            let ctx_bytes = [36u32, 88u32][group];
            while pos < dyn_words.len() {
                let cmd = dyn_words[pos];
                if cmd & 0x1ff == 1 {
                    assert_eq!(cmd & (1 << 4), 0, "dynamic pad NOP must not yield");
                    let pad = (cmd >> 9) as usize;
                    assert!(pos + 1 + pad <= dyn_words.len());
                    assert!(dyn_words[pos + 1..pos + 1 + pad].iter().all(|&z| z == 0));
                    // Only 1-word boundary NOP (at index 63) or trailing chunk-end NOP allowed.
                    if pos + 1 + pad < dyn_words.len() {
                        assert_eq!(pos % 64, 63, "unexpected mid-chunk NOP at {pos}");
                        assert_eq!(pad, 0);
                    }
                    pos += 1 + pad;
                    continue;
                }
                match cmd & 15 {
                    3 => {
                        assert_ne!(
                            pos % 64,
                            63,
                            "SCHED_DMA crossed 256B chunk boundary at word {pos}"
                        );
                        assert_ne!(cmd & (1 << 4), 0, "SCHED_DMA must yield");
                        assert_eq!((cmd >> 5) & 7, 2);
                        let bytes = (cmd >> 8) & 1023;
                        let dst = (cmd >> 18) & 0x3fff;
                        assert_eq!(bytes, ctx_bytes);
                        assert_eq!(dst, ((dma_idx % 8) as u32) * ctx_bytes);
                        let src_off = dyn_words[pos + 1];
                        assert_eq!(src_off, (dma_idx as u32) * ctx_bytes);
                        let slot = dma_idx % 8;
                        let ctx = job.context.unwrap() + u64::from(src_off);
                        assert!(
                            slots[slot]
                                .replace(read_at(d, ctx, ctx_bytes as usize / 4))
                                .is_none(),
                            "context slot {slot} overwritten before WD consumed it"
                        );
                        pending.push_back(slot);
                        dma_idx += 1;
                        pos += 2;
                    }
                    2 => {
                        let expect_yield = if n - wd_idx >= 8 { 0 } else { 1 << 4 };
                        assert_eq!(
                            cmd & (1 << 4),
                            expect_yield,
                            "WD yield mismatch at wd {wd_idx}/{n}"
                        );
                        assert_eq!((cmd >> 5) & 7, 1);
                        let slot = ((cmd >> 11) & 7) as usize;
                        assert_eq!(slot, wd_idx % 8);
                        assert_eq!(pending.pop_front(), Some(slot));
                        sequence[group].push(slots[slot].take().unwrap());
                        wd_idx += 1;
                        pos += 1;
                    }
                    _ => panic!("bad dynamic ECB word {cmd:#010x} at {pos}"),
                }
            }
            assert!(pending.is_empty());
            assert_eq!(dma_idx, n);
            assert_eq!(wd_idx, n);
            assert_eq!(sequence[group].len(), n);
        }

        // Hardware-level virtual SOB simulation (32 shared TPC SOBs + MME pair 0).
        let mut waited = done.clone();
        let mut target = [[0u32; 2]; 2];
        let mut complete: [Vec<Vec<bool>>; 2] = Default::default();
        let mut tpc_emit = 0u32;
        let mut phys_tpc_sob = [0u32; 32];
        let mut phys_tpc_last_node: [Option<usize>; 32] = [None; 32];

        for &id in ids {
            let g = usize::from(matches!(nodes[id].op, Operation::Tpc(_)));
            let wd = &sequence[g][complete[g].len()];
            let (mask, delta) = if g == 0 {
                assert_eq!(wd[1] & 0xffffff, 0x101);
                (wd[1] >> 24, wd[2])
            } else {
                let emit_inc = wd[16] >> 16;
                assert_eq!(wd[16] & 0xffff, 0);
                assert_eq!(emit_inc, if complete[1].is_empty() { 32 } else { 1 });
                tpc_emit += emit_inc;
                assert_eq!(tpc_emit & 0x8000, 0, "TPC virtual SOB cycle bit set");
                assert_ne!(tpc_emit & 0x7fe0, 0, "TPC virtual SOB threshold zero");
                (wd[15] >> 16, wd[17])
            };
            assert!(mask <= 3);
            for bit in 0..2 {
                let p = 1 - bit;
                let inc = (delta >> (bit * 16)) & 0xffff;
                assert_eq!(inc > 0, mask & (1 << bit) != 0);
                if inc != 0 {
                    target[g][p] += inc;
                    let index = if p == 1 {
                        // Decode tpc_virt_sob_id_t hardware bitfields precisely.
                        let raw = target[g][p];
                        assert_eq!(raw & 0x8000, 0, "TPC wait cycle bit set");
                        let sob_off = (raw & 0x1f) as usize;
                        let thr_units = ((raw & 0x7fe0) >> 5) as usize;
                        assert!(thr_units >= 1, "TPC wait threshold must be >= 1 (32)");
                        (thr_units - 1) * 32 + sob_off
                    } else {
                        let raw = target[g][p];
                        assert!((1..=0x1fff).contains(&raw));
                        raw as usize - 1
                    };
                    or_into(&mut waited[g], &complete[p][index]);
                }
            }
            // Guard shared physical TPC SOB reuse at ordinal >= 33 (sob_off wraps 31 -> 0,
            // threshold jumps 32 -> 64): prior writer on the same physical SOB must already
            // be strictly in waited[1] before this TPC WD executes.
            if g == 1 {
                let sob_off = (tpc_emit & 0x1f) as usize;
                let expected_thr = ((tpc_emit & 0x7fe0) >> 5) * 32;
                if let Some(prev_node) = phys_tpc_last_node[sob_off] {
                    assert!(
                        waited[1][prev_node],
                        "TPC node {id} reused physical SOB {sob_off} before prior writer {prev_node} completed"
                    );
                }
                phys_tpc_sob[sob_off] += 32;
                assert_eq!(phys_tpc_sob[sob_off], expected_thr);
                phys_tpc_last_node[sob_off] = Some(id);
            }
            for &parent in &nodes[id].after {
                assert!(waited[g][parent], "missing dependency {parent} -> {id}");
            }
            if g == 1 {
                for j in 0..n_total {
                    if done[1][j] {
                        assert!(waited[1][j], "TPC cache sequence broken before {id}");
                    }
                }
            }
            assert!(!all[id]);
            all[id] = true;
            or_into(&mut done[g], &waited[g]);
            done[g][id] = true;
            complete[g].push(done[g].clone());
        }
    }
    assert!(all.iter().all(|&v| v));
    assert_eq!(d.counters(), [0, signals.len() as u32 * 24]);
    assert!(relayed.is_none());
}

fn check_long_markers_and_workers(d: &Dag, nodes: &[Node], expected_workers: usize) {
    let pages = d.marker_pages();
    assert!((1..=3).contains(&pages), "unexpected marker pages {pages}");
    let mark_span = span(9 << 20, (pages * PAGE) as u64);
    let marked = d.marked(mark_span).unwrap();
    assert_eq!(marked.increments(), d.increments());
    assert_eq!(marked.counters(), d.counters());
    marked
        .enqueue(Ccb::new(0, 256, 4).unwrap(), 1, CG, [4, 24], 128)
        .unwrap();
    super::short_programs::assert_mme_descriptors_match(&marked, Some(d), nodes);
    if pages >= 2 {
        assert!(matches!(
            d.marked(span(9 << 20, ((pages - 1) * PAGE) as u64)),
            Err(PacketError::Address)
        ));
    }
    worker_trace::check_streams(d, expected_workers);
    for packed in [false, true] {
        let wbytes = (d.worker_layout_pages(packed) * PAGE) as u64;
        let (wmarked, _) = d.worker_layout(span(8 << 20, wbytes), packed).unwrap();
        wmarked
            .enqueue(Ccb::new(0, 256, 4).unwrap(), 1, CG, [4, 24], 128)
            .unwrap();
        super::short_programs::assert_mme_descriptors_match(&wmarked, Some(d), nodes);
    }
}

#[test]
fn long_pipeline_boundaries_discontinuity_short_mme_and_large_endpoints() {
    let k = kernel(&[0; 32]);
    // Key chunk & virtual-SOB boundaries: 20/21, 31/32/33, 40/41/42, 61/62/63/64, and cuts beyond.
    const RUNGS: [usize; 16] = [
        8, 20, 21, 31, 32, 33, 40, 41, 42, 61, 62, 63, 64, 65, 80, 128,
    ];
    for n in RUNGS {
        for (pat, kind) in [
            ("t".repeat(n), "tpc"),
            ("m".repeat(n), "mme"),
            ("mt".repeat(n), "mt"),
            ("tm".repeat(n), "tm"),
        ] {
            let nodes = linear(&k, &pat);
            let long = compile_long(&nodes, &k).unwrap();
            let short20 =
                Dag::new_pipelined_short(&nodes, &[data()], commands(), &[(code(), &k)], &pool())
                    .unwrap();
            audit_long_pipeline(&long, &nodes);
            super::short_programs::assert_mme_descriptors_match(&long, None, &nodes);

            let want_batches = n.div_ceil(64) as u32;
            let ctrl_batches = n.div_ceil(20) as u32;
            match kind {
                "tpc" | "mme" => {
                    assert_eq!(long.increments(), want_batches, "{kind} n={n}");
                    assert_eq!(short20.increments(), ctrl_batches, "ctrl {kind} n={n}");
                    assert_eq!(long.counters(), [0, 0]);
                }
                "mt" => {
                    assert_eq!(long.increments(), 2 * want_batches - 1, "{kind} n={n}");
                    assert_eq!(long.counters(), [0, 24 * (want_batches - 1)]);
                }
                "tm" => {
                    assert_eq!(long.increments(), 2 * want_batches - 1, "{kind} n={n}");
                    assert_eq!(long.counters(), [0, 0]);
                }
                _ => unreachable!(),
            }
            if n <= 20 {
                // Exact parity with prepare_pipelined_short for <= 20 WDs per engine.
                assert_eq!(long.increments(), short20.increments());
                assert_eq!(long.counters(), short20.counters());
                assert_eq!(
                    long.mme_static_program_bytes().unwrap(),
                    short20.mme_static_program_bytes().unwrap()
                );
                assert_eq!(long.image().1, short20.image().1);
            } else if kind != "tpc" {
                // Merging > 20 MME WDs eliminates full 736-byte reloads at cut boundaries.
                assert!(
                    long.mme_static_program_bytes().unwrap()[0]
                        < short20.mme_static_program_bytes().unwrap()[0],
                    "{kind} n={n}"
                );
            }
            // Qualify markers and worker traces at all critical boundaries, including
            // 128-pair (2 full 64+64 endpoints -> 3 marker pages!).
            if [20, 21, 31, 32, 33, 40, 41, 42, 61, 62, 63, 64, 65, 128].contains(&n) {
                let per_batch_workers = match kind {
                    "tpc" => 24,
                    "mme" => 2,
                    _ => 26,
                };
                check_long_markers_and_workers(
                    &long,
                    &nodes,
                    want_batches as usize * per_batch_workers,
                );
                if n == 128 && matches!(kind, "mt" | "tm") {
                    assert_eq!(long.marker_pages(), 3);
                }
            }
        }
    }
}

#[test]
fn long_pipeline_tpc_threshold_discontinuity_direct_and_incremental_waits() {
    let k = kernel(&[0; 32]);
    // 64 serialized TPCs followed by MMEs directly waiting on TPC #31, #32, #33, #64
    // (both cold first-wait and incremental steps across 31 -> 32 -> 33 -> 64).
    for targets in [
        vec![30usize],        // direct wait on TPC #31 -> raw 62 (sob 30, thr 32)
        vec![31],             // direct wait on TPC #32 -> raw 63 (sob 31, thr 32)
        vec![32],             // direct wait on TPC #33 -> raw 64 (sob 0, thr 64)
        vec![63],             // direct wait on TPC #64 -> raw 95 (sob 31, thr 64)
        vec![30, 31, 32, 63], // incremental 62 -> +1 (63) -> +1 (64) -> +31 (95)
        vec![30, 32],         // jump across boundary 62 -> +2 (64)
        vec![0, 31, 32, 33],  // 32 -> +31 (63) -> +1 (64) -> +1 (65)
    ] {
        let mut nodes = Vec::new();
        for i in 0..64 {
            nodes.push(Node {
                op: add_from(&k, i, i + 1, Cache::Prefetch),
                after: i.checked_sub(1).into_iter().collect(),
            });
        }
        for (j, &tpc_idx) in targets.iter().enumerate() {
            nodes.push(product(tpc_idx + 1, 0, 100 + j, vec![tpc_idx]));
        }
        let d = compile_long(&nodes, &k).unwrap();
        assert_eq!(d.increments(), 1, "targets={targets:?}");
        audit_long_pipeline(&d, &nodes);
        super::short_programs::assert_mme_descriptors_match(&d, None, &nodes);

        // Verify the exact MME virtual TPC deltas encoded in the MME contexts.
        let Dispatch::Pipeline([(mme_job, _, _), _]) = d.dispatches[0] else {
            panic!("expected Dispatch::Pipeline");
        };
        let ctx = read_at(&d, mme_job.context.unwrap(), targets.len() * 9);
        let mut prev_raw = 0u32;
        for (j, &tpc_idx) in targets.iter().enumerate() {
            let wd = &ctx[j * 9..(j + 1) * 9];
            let raw = 32 + tpc_idx as u32;
            let expected_delta = raw - prev_raw;
            assert_eq!(wd[1] >> 24, 1, "expected TPC virtual wait mask");
            assert_eq!(wd[2], expected_delta, "targets={targets:?} j={j}");
            prev_raw = raw;
        }
        check_long_markers_and_workers(&d, &nodes, 26);
    }
}

#[test]
fn long_pipeline_64kib_crossing_256mib_guard_and_tight_command_space() {
    use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Gemm, Input};

    let arena = Arena::hbm(BASE + (64 << 20), 64 << 20).unwrap().backing();
    let k = kernel(&[0; 32]);
    // Alternate distinct FP8_143 / BF16 / FP32 geometries, strides, and B layouts
    // so per-WD MME deltas are large enough that a single 64-WD MME job exceeds
    // 64 KiB (testing > 64 KiB STATIC_DESC_V2 addr_offset, context_offset, and ecb_offset).
    let mut nodes = Vec::new();
    for i in 0..64usize {
        let a_off = (i as u64) * 0x40000;
        let b_off = 0x0140_0000 + (i as u64) * 0x40000;
        let c_off = 0x0280_0000 + (i as u64) * 0x40000;
        let op = match i % 2 {
            0 => {
                let m = 8 + ((i / 2) % 7) as u32 * 8;
                let k_dim = 512;
                let n_dim = 1024;
                let biases = [3u8, 7, 11, 15];
                let bias_a = biases[(i / 2) % 4];
                let bias_b = biases[(i / 2 + 1) % 4];
                Operation::Gemm(
                    Gemm::contiguous(
                        m,
                        k_dim,
                        n_dim,
                        Input::Fp8_143 { bias_a, bias_b },
                        arena.address() + a_off,
                        arena.address() + 0x0100_0000,
                        arena.address() + c_off,
                    )
                    .unwrap(),
                )
            }
            _ => {
                let m = 16 + ((i / 2) % 6) as u32 * 8;
                let k_dim = 128 + ((i / 2) % 3) as u32 * 64;
                let n_dim = 128 + ((i / 2) % 4) as u32 * 64;
                let layout = if (i / 2) % 2 == 0 {
                    BLayout::Nk
                } else {
                    BLayout::Kn
                };
                let a_stride = k_dim + 64;
                let b_stride = if layout == BLayout::Nk { k_dim } else { n_dim };
                let b_rows = if layout == BLayout::Nk { n_dim } else { k_dim };
                let a = Bf16Matrix::new(
                    arena.address() + a_off,
                    u64::from(m * a_stride) * 2,
                    a_stride,
                );
                let b = Bf16Matrix::new(
                    arena.address() + b_off,
                    u64::from(b_rows * b_stride) * 2,
                    b_stride,
                );
                let c = Fp32Matrix::new(
                    arena.address() + c_off,
                    u64::from(m * (n_dim + 64)) * 4,
                    n_dim + 64,
                );
                Operation::Fp32(Fp32Gemm::new(m, k_dim, n_dim, layout, a, b, c).unwrap())
            }
        };
        nodes.push(Node {
            op,
            after: i.checked_sub(1).into_iter().collect(),
        });
    }

    // Command span starting 4 KiB before a 64 KiB boundary.
    let cross_64k = span(0xf000, 1 << 20);
    let d = Dag::new_long_pipeline(&nodes, &[arena], cross_64k, &[], &pool()).unwrap();
    assert_eq!(d.increments(), 1);
    let bytes = d.mme_static_program_bytes().unwrap();
    assert!(cross_64k.address() & 0xffff == 0xf000);
    assert!(d.image().0.bytes() > 8 * PAGE as u64);
    assert!(bytes[0] < 64 * 736 && bytes[1] < 64 * 736);
    // Confirm the job crosses 64 KiB on a 64-WD mixed list (or verify > 64 KiB offsets
    // when combined with a full-descriptor list below).
    let Dispatch::Single(job, dc, sc) = d.dispatches[0] else {
        panic!("expected Dispatch::Single");
    };
    assert_eq!(
        (dc, sc),
        (expected_dyn_chunks(64), expected_static_chunks(64))
    );
    assert!(
        job.program + d.image().0.bytes() > (job.program & !0xffff) + 0x10000,
        "expected 64 KiB VA boundary crossing"
    );
    audit_long_pipeline(&d, &nodes);
    super::short_programs::assert_mme_descriptors_match(&d, None, &nodes);
    check_long_markers_and_workers(&d, &nodes, 2);

    // Exact tight command span rejection when 1 page smaller than actual image.
    let short_cmd = span(0, d.image().0.bytes() - PAGE as u64);
    assert!(matches!(
        Dag::new_long_pipeline(&nodes, &[arena], short_cmd, &[], &pool()),
        Err(PacketError::CommandSpace)
    ));

    // Also verify > 64 KiB job-internal offsets (CP1 STATIC_DESC_V2 addr_offset >= 65536,
    // context_offset >= 65536, ecb_offset >= 65536) via an unshortened 64-WD pipeline job.
    {
        let mut full64 = Dag::empty(cross_64k, false, None, 64);
        let lane = super::super::pipeline::test_full_mme_lane(&nodes);
        let (full_job, fdc, fsc) = full64
            .pipeline_job_for_test(&nodes, &lane, Group::Mme, [vec![], vec![]], 64)
            .unwrap();
        assert_eq!(
            (fdc, fsc),
            (expected_dyn_chunks(64), expected_static_chunks(64))
        );
        assert!(full_job.context.unwrap() - full_job.program >= 65536);
        let ecb_off = u64::from(full_job.ecb) - (full_job.program & 0xffff_ffff);
        assert!(ecb_off >= 65536);
        let ecb_base = (full64.storage.address() & !0xffff_ffff) | u64::from(full_job.ecb);
        let cp1_st = read_at(
            &full64,
            ecb_base + u64::from(fdc + fsc) * 256,
            fsc as usize * 64,
        );
        assert!(cp1_st.iter().any(|&w| w >= 65536));
        full64.dispatches.push(Dispatch::Single(full_job, fdc, fsc));
        full64
            .enqueue(Ccb::new(0, 256, 4).unwrap(), 1, CG, [4, 24], 128)
            .unwrap();
        super::long_runs::check_marked_and_workers(&full64, 2);
    }

    // Dual crossing beyond 64 WDs (both external TPC signal and MME->TPC relay).
    {
        let mut dual = Vec::new();
        for i in 0..64 {
            dual.push(product(0, 1, 2 + i, i.checked_sub(1).into_iter().collect()));
        }
        dual.push(Node {
            op: add_from(&k, 65, 70, Cache::Prefetch),
            after: vec![63],
        });
        // Node 65 (65th MME) starts batch 1 and depends on TPC node 64 -> TPC signal.
        dual.push(product(70, 1, 71, vec![64]));
        // Node 66 (TPC in batch 1) depends on MME node 63 in batch 0 -> MME->TPC relay.
        dual.push(Node {
            op: add_from(&k, 65, 72, Cache::Resident),
            after: vec![63],
        });
        let d_dual = compile_long(&dual, &k).unwrap();
        assert_eq!(d_dual.counters(), [0, 24]);
        assert_eq!(d_dual.increments(), 4);
        audit_long_pipeline(&d_dual, &dual);
        super::short_programs::assert_mme_descriptors_match(&d_dual, None, &dual);
        check_long_markers_and_workers(&d_dual, &dual, 52);
    }

    // 256 MiB HBM core-region crossing fails closed.
    let near_256m = Arena::hbm(0x1001_6000_5fff_0000, 0x20000)
        .unwrap()
        .backing();
    assert!(matches!(
        Dag::new_long_pipeline(&nodes, &[arena], near_256m, &[], &pool()),
        Err(PacketError::Address)
    ));

    // Unaligned command span fails closed.
    let unaligned = span(256, 1 << 20);
    assert!(matches!(
        Dag::new_long_pipeline(&nodes, &[arena], unaligned, &[], &pool()),
        Err(PacketError::Address)
    ));

    // Confirm data-hazard and duplicate-edge guards remain active at > 20 WDs.
    let mut hazard = linear(&k, &"mt".repeat(33));
    hazard[64].after.clear();
    assert!(matches!(
        compile_long(&hazard, &k),
        Err(PacketError::Address)
    ));
    hazard[64].after = vec![63, 63];
    assert!(matches!(compile_long(&hazard, &k), Err(PacketError::Job)));
}

#[test]
fn long_pipeline_preserves_multitile_reduction_compact_and_small_depth_cuts() {
    use super::long_runs::{
        assert_same_compact_table, compact_train, prepare_compact, route_writer,
    };
    use g2cf_mme_desc::{Gemm, Input, PairedReduction};

    let k = kernel(&[0; 32]);
    let arena = Arena::hbm(BASE + (64 << 20), 64 << 20).unwrap().backing();

    // 1. Multi-tile product and PairedReduction split ordinary sections (no folding).
    let two_tile = Gemm::contiguous(
        128,
        64,
        64,
        Input::Bf16,
        arena.address(),
        arena.address() + 0x10_0000,
        arena.address() + 0x20_0000,
    )
    .unwrap();
    assert_eq!(two_tile.tile_count(), 2);
    let red = PairedReduction::bf16(
        Gemm::contiguous(
            8,
            4096,
            2048,
            Input::Bf16,
            arena.address() + 0x40_0000,
            arena.address() + 0x100_0000,
            arena.address() + 0x240_0000,
        )
        .unwrap(),
    )
    .unwrap();
    let mut mixed = Vec::new();
    for i in 0..25usize {
        mixed.push(Node {
            op: Operation::Gemm(
                Gemm::contiguous(
                    64,
                    64,
                    64,
                    Input::Bf16,
                    arena.address() + 0x280_0000 + (i as u64) * 0x4000,
                    arena.address() + 0x10_0000,
                    arena.address() + 0x280_0000 + ((i + 1) as u64) * 0x4000,
                )
                .unwrap(),
            ),
            after: i.checked_sub(1).into_iter().collect(),
        });
    }
    let mt_id = mixed.len();
    mixed.push(Node {
        op: Operation::Gemm(two_tile),
        after: vec![mt_id - 1],
    });
    let red_id = mixed.len();
    mixed.push(Node {
        op: Operation::Reduction(red),
        after: vec![mt_id],
    });
    for j in 0..25usize {
        let idx = mixed.len();
        mixed.push(Node {
            op: Operation::Gemm(
                Gemm::contiguous(
                    64,
                    64,
                    64,
                    Input::Bf16,
                    arena.address() + 0x2c0_0000 + (j as u64) * 0x4000,
                    arena.address() + 0x10_0000,
                    arena.address() + 0x2c0_0000 + ((j + 1) as u64) * 0x4000,
                )
                .unwrap(),
            ),
            after: vec![idx - 1],
        });
    }
    let d_long = Dag::new_long_pipeline(&mixed, &[arena], commands(), &[], &pool()).unwrap();
    let d_short = Dag::new_pipelined_short(&mixed, &[arena], commands(), &[], &pool()).unwrap();
    // LongPipeline packs each 25-WD ordinary half into 1 dispatch (1 + 2 tiles + 1 red + 1 = 5),
    // while PipelinedShort splits each 25-WD half into 20 + 5 (2 + 2 tiles + 1 red + 2 = 7).
    assert_eq!(d_long.increments(), 5);
    assert_eq!(d_short.increments(), 7);
    assert_eq!(d_long.dispatch_nodes(0).unwrap().len(), 25);
    assert_eq!(d_long.dispatch_nodes(1).unwrap(), &[mt_id]);
    assert_eq!(d_long.dispatch_nodes(2).unwrap(), &[mt_id]);
    assert_eq!(d_long.dispatch_nodes(3).unwrap(), &[red_id]);
    assert_eq!(d_long.dispatch_nodes(4).unwrap().len(), 25);

    // 2. Compact trains stay unfused and preserve exact tables, windows, and terminal signals.
    for length in [1usize, 20, 21, 31, 32, 33, 42, 63, 64, 65] {
        let mut nodes = vec![];
        let mut route = 0;
        let mut after = Vec::new();
        let mut dst = 40;
        for i in 0..2 {
            for _ in 0..length {
                nodes.push(Node {
                    op: add_from(&k, 0, dst, Cache::Prefetch),
                    after: after.clone(),
                });
                nodes.push(product(0, 1, dst + 1, vec![nodes.len() - 1]));
                dst += 2;
                after = vec![nodes.len() - 1];
            }
            route += length as u64;
            let writer = nodes.len();
            nodes.push(route_writer(16, route, after));
            nodes.push(compact_train(8, route, 9 + 2 * i, vec![writer]));
            nodes.push(compact_train(
                8,
                route + 8,
                10 + 2 * i,
                vec![writer, writer + 1],
            ));
            route += 16;
            after = vec![writer + 2];
        }
        let ctrl = prepare_compact(&nodes, None, Fusion::PipelinedShort, 6).unwrap();
        let long = prepare_compact(&nodes, None, Fusion::LongPipeline, 6).unwrap();
        assert_same_compact_table(&ctrl, &long);
        assert!(long.increments() <= ctrl.increments());
        if length > 20 {
            assert!(long.increments() < ctrl.increments(), "length={length}");
            assert!(
                long.mme_static_program_bytes().unwrap()[0]
                    < ctrl.mme_static_program_bytes().unwrap()[0]
            );
        }
        let mut prev = 0;
        for w in &long.windows {
            assert!((1..6).contains(&(w.end - prev)));
            prev = w.end;
        }
        let end = long.windows.last().unwrap();
        assert_eq!(end.end, long.increments());
        assert_eq!((end.stock, end.routed), (length as u32 * 2, 32));
        assert_eq!(end.counters, long.counters());
    }

    // 3. Small CG depth (depth = 2 fails, depth = 3 splits cleanly, depth = 4 keeps paired list).
    let small = vec![
        compact_train(8, 0, 9, vec![]),
        Node {
            op: add(&k, 11, Cache::Prefetch),
            after: vec![0],
        },
        product(0, 1, 10, vec![0]),
    ];
    let wide = prepare_compact(&small, None, Fusion::LongPipeline, 4).unwrap();
    let tight = prepare_compact(&small, None, Fusion::LongPipeline, 3).unwrap();
    assert_same_compact_table(&wide, &tight);
    assert!(
        wide.dispatches
            .iter()
            .any(|d| matches!(d, Dispatch::Pipeline(_)))
    );
    assert!(
        !tight
            .dispatches
            .iter()
            .any(|d| matches!(d, Dispatch::Pipeline(_)))
    );
    assert_eq!(tight.counters(), [2, 0]);
    assert!(matches!(
        prepare_compact(&small, None, Fusion::LongPipeline, 2),
        Err(PacketError::Completion)
    ));
}

#[test]
fn long_pipeline_seeded_random_graphs_independent_decode() {
    let k = kernel(&[0; 32]);
    let make = |i: usize, tpc: bool, after: Vec<usize>| {
        if tpc {
            Node {
                op: add_from(&k, 0, i + 2, Cache::Prefetch),
                after,
            }
        } else {
            product(0, 1, i + 2, after)
        }
    };
    let mut state = 918273u32;
    let mut next = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        state >> 16
    };
    for seed in 0..32 {
        let count = 135 + (seed % 30);
        let mut nodes = vec![];
        for i in 0..count {
            let mut after = vec![];
            for dep in (0..i).rev() {
                if next() % 23 == 0 {
                    after.push(dep);
                }
            }
            nodes.push(make(i, next() % 6 <= seed as u32 % 5, after));
        }
        let d = compile_long(&nodes, &k).unwrap();
        audit_long_pipeline(&d, &nodes);
        super::short_programs::assert_mme_descriptors_match(&d, None, &nodes);
    }
}

#[test]
fn long_pipeline_exact_chunk_boundaries_and_virt_sob_bounds() {
    use super::super::pipeline::{dynamic, virt_sob_value};

    // Exact TPC virtual SOB discontinuity 31/32/33 and fail-closed overflow bounds.
    assert_eq!(virt_sob_value(1, 0).unwrap(), 0);
    assert_eq!(virt_sob_value(1, 1).unwrap(), 32); // sob_offset=0, threshold=1 (32)
    assert_eq!(virt_sob_value(1, 31).unwrap(), 62); // sob_offset=30, threshold=1 (32)
    assert_eq!(virt_sob_value(1, 32).unwrap(), 63); // sob_offset=31, threshold=1 (32)
    assert_eq!(virt_sob_value(1, 33).unwrap(), 64); // sob_offset=0, threshold=2 (64)
    assert_eq!(virt_sob_value(1, 64).unwrap(), 95); // sob_offset=31, threshold=2 (64)
    assert!(matches!(
        virt_sob_value(1, 0x8000 - 31),
        Err(PacketError::Sync)
    ));
    assert!(matches!(
        virt_sob_value(1, u32::MAX),
        Err(PacketError::Sync)
    ));
    assert_eq!(virt_sob_value(0, 64).unwrap(), 64);
    assert!(matches!(virt_sob_value(0, 0x2000), Err(PacketError::Sync)));

    // Exhaustively verify every length 1..=64 dynamic ECB chunk count, boundary NOPs,
    // yields, and fail-closed length rejection.
    for group in [Group::Mme, Group::Tpc] {
        assert!(matches!(dynamic(group, 0, 64), Err(PacketError::Length)));
        assert!(matches!(dynamic(group, 65, 64), Err(PacketError::Length)));
        assert!(matches!(dynamic(group, 21, 20), Err(PacketError::Length)));
        for n in 1..=64 {
            let (words, chunks) = dynamic(group, n, 64).unwrap();
            assert_eq!(chunks, expected_dyn_chunks(n));
            assert_eq!(words.len(), chunks as usize * 64);
            assert_eq!(words[0], ((chunks * 256) << 8) | (1 << 5));
            assert_eq!(words[1], 0x101);
            // Specific multi-chunk transitions:
            match n {
                20 => assert_eq!(chunks, 1),
                21 => assert_eq!(chunks, 2),
                42 => {
                    assert_eq!(chunks, 2);
                    // Exact 128-word fill: last word is WD 41 with YIELD, no trailing NOP chunk.
                    assert_eq!(words[127] & 0x1f, 2 | (1 << 4));
                }
                43 => assert_eq!(chunks, 3),
                45 => {
                    // Word 127 must be a 1-word padding NOP before 2-word SCHED_DMA at word 128.
                    assert_eq!(words[127], 1);
                    assert_eq!(words[128] & 0x1f, 3 | (1 << 4));
                }
                63 => {
                    assert_eq!(chunks, 3);
                    assert_eq!(words[191] & 0x1f, 2 | (1 << 4));
                }
                64 => assert_eq!(chunks, 4),
                _ => {}
            }
        }
    }
}

mod adjacent;
