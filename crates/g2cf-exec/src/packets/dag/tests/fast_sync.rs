// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

fn tpc(k: &Authenticated<'_>, src: usize, dst: usize, after: Vec<usize>) -> Node {
    Node {
        op: add_from(k, src, dst, Cache::Prefetch),
        after,
    }
}

fn compile(nodes: &[Node], k: &Authenticated<'_>) -> Result<Dag> {
    Dag::new_fast_sync(nodes, &[data()], commands(), &[(code(), k)], &pool())
}

fn check_releases(words: &[u32], engine: usize) {
    // Each physical CP releases its own half of the TPC workers once.
    for i in 0..12 {
        let addr = sync::fence_address(Group::Tpc, (2 * i + engine) as u32);
        assert_eq!(words[4 * i..4 * i + 4], sync::message(addr, 1));
    }
}

fn check_arm(words: &[u32], engine: usize, threshold: u32) {
    let plan = pool()
        .monitor_plan(1, 0, threshold, Group::Mme, None)
        .unwrap();
    assert_eq!(words[..4], pool().arm_message(&plan, engine));
    assert_eq!(words[4..6], qman_fence3());
}

#[test]
fn same_group_dependencies_keep_every_fenced_work_list() {
    let k = kernel(&[0; 32]);
    let mut nodes: Vec<_> = (0..25usize)
        .map(|i| tpc(&k, i, i + 1, i.checked_sub(1).into_iter().collect()))
        .collect();
    let t = compile(&nodes, &k).unwrap();
    assert_eq!((t.increments(), t.counters()), (4, [0; 2]));
    assert_eq!(t.tpc_train_lengths(), [8, 8, 8]);
    let mut triples = triples(&k, 17);
    for i in 1..17 {
        triples[3 * i] = product(3 * i + 1, 1, 3 * i + 2, vec![3 * i - 1]);
    }
    let chains = compile(&triples, &k).unwrap();
    assert_eq!((chains.fused_chains(), chains.counters()), (17, [0; 2]));
    assert_eq!(chains.stock_mme_wds(), 34);
    let m = compile(&chain(32), &k).unwrap();
    assert_eq!(m.counters(), [0; 2]);
    for (d, lists, groups, target) in [(&t, 4, 1, 25), (&m, 32, 1, 5), (&chains, 17, 2, 29)] {
        assert_eq!(d.increments(), lists);
        let encode = |depth, counts| {
            d.enqueue(
                Ccb::new(u32::MAX - 3, 256, 4).unwrap(),
                1,
                CG,
                counts,
                depth,
            )
        };
        assert!(matches!(
            encode(lists, [4, 24]),
            Err(PacketError::Completion)
        ));
        assert!(matches!(
            encode(lists + 1, [4, 23]),
            Err(PacketError::Completion)
        ));
        let words = encode(lists + 1, [4, 24]).unwrap().finish().unwrap();
        // One full allocate/release per list, B2B_NO_FENCE (bit 25) clear.
        let barrier = 6 | (1 << 5) | (target << 9) | (3 << 23) | (groups << 28);
        assert_eq!(
            words.iter().filter(|&&w| w == barrier).count(),
            lists as usize
        );
        assert!(!words.contains(&(barrier | (1 << 25))));
    }
    // Removing the explicit edge across an eight-slot boundary must fail
    // even though the emitted list order would have covered the dependency.
    nodes[8].after.clear();
    assert!(matches!(compile(&nodes, &k), Err(PacketError::Address)));
    nodes[8].after = vec![7, 7];
    assert!(matches!(compile(&nodes, &k), Err(PacketError::Job)));
    nodes[8].after = vec![9];
    assert!(matches!(compile(&nodes, &k), Err(PacketError::Job)));
}

#[test]
fn multi_tile_product_acquires_once_and_releases_only_after_the_last_tile() {
    let k = kernel(&[0; 32]);
    let tall = |i| Bf16Matrix::new(matrix(i).address(), 16384, 64);
    let wide = Gemm::bf16(65, 64, 64, tall(0), bf(1), tall(2)).unwrap();
    let out = Fp32Matrix::new(matrix(5).address(), 16384, 64);
    let nodes = [
        tpc(&k, 3, 1, vec![]),
        Node {
            op: Operation::Gemm(wide),
            after: vec![0],
        },
        tpc(&k, 2, 4, vec![1]),
        Node {
            op: Operation::Fp32(Fp32Gemm::new(64, 64, 64, BLayout::Kn, bf(4), bf(1), out).unwrap()),
            after: vec![2, 0, 1],
        },
    ];
    let d = compile(&nodes, &k).unwrap();
    assert_eq!(
        (d.increments(), d.counters(), d.stock_mme_wds()),
        (8, [0, 48], 3)
    );
    assert_eq!(d.independent_pairs(), 0);
    for cp in 0..2 {
        check_arm(&words(&d, 2)[190 * cp..], cp, 24);
        for tile in 0..2 {
            let page = words(&d, 2 + tile);
            let gates = if tile == 0 { 6 } else { 0 };
            let pos = cp * (184 + gates) + gates;
            assert_eq!(
                &page[pos + 2..pos + 184],
                wide.descriptor(tile as u32, cp as u32, 0).unwrap().words()
            );
        }
        check_releases(&words(&d, 4)[48 * cp..], cp);
        check_arm(&words(&d, 7)[190 * cp..], cp, 48);
    }
    assert_eq!(words(&d, 5)[..2], qman_fence3());
}

#[test]
fn independent_forks_release_before_product_gates_and_consume_exactly_once() {
    let k = kernel(&[0; 32]);
    let nodes = [
        product(0, 1, 2, vec![]),
        tpc(&k, 0, 3, vec![]),
        product(3, 1, 4, vec![0, 1]),
        tpc(&k, 2, 5, vec![1, 0]),
        product(3, 1, 6, vec![1]),
        tpc(&k, 2, 7, vec![0]),
        product(5, 1, 8, vec![3, 1]),
        tpc(&k, 4, 9, vec![0, 2]),
    ];
    let d = compile(&nodes, &k).unwrap();
    assert_eq!(d.independent_pairs(), 4);
    assert_eq!(d.increments(), 6);
    assert_eq!(d.counters(), [0, 48]);
    for (dispatch, page, target) in [(2, 3, 24), (5, 8, 48)] {
        let Dispatch::Independent([(m, 1, 1), (t, 1, 1)]) = d.dispatches[dispatch] else {
            panic!()
        };
        assert_eq!(m.program_bytes, 192 + 24 + 736);
        assert_eq!(t.program, BASE + (page as u64 + 1) * PAGE as u64);
        let program = words(&d, page);
        for engine in 0..2 {
            let cp = &program[engine * 238..];
            check_releases(cp, engine);
            check_arm(&cp[48..], engine, target);
            assert_eq!(cp[54], 91);
        }
        assert_eq!(words(&d, page + 1)[..2], qman_fence3());
    }
    // The third pair reads the first pair's results. The second pair
    // already acquired both, so neither direction may create a new credit.
    let Dispatch::Independent([(m, ..), _]) = d.dispatches[4] else {
        panic!()
    };
    assert_eq!(m.program_bytes, 736);
    assert_ne!(words(&d, 7)[..2], qman_fence3());
    for page in [2, 5] {
        assert_eq!(words(&d, page)[..4], pool().signal(1).unwrap());
    }
    let marked = d.marked(span(8 << 20, 4096)).unwrap();
    assert_eq!(marked.independent_endpoints(), [true, true]);
    assert_eq!(marked.counters(), d.counters());
    let (_, slots) = d.worker_markers(span(8 << 20, 12 * 4096)).unwrap();
    assert_eq!(slots.len(), 4 * 26);
}

#[test]
fn inverted_ids_fan_in_and_reuse_across_train_boundaries() {
    let k = kernel(&[0; 32]);
    // Two MME producers in the opposite order to their node IDs, then
    // nine TPC consumers (eight work slots and a separate trailing WD).
    let mut nodes = vec![product(2, 1, 3, vec![1]), product(0, 1, 2, vec![])];
    for i in 0..9 {
        nodes.push(tpc(&k, 2 + i % 2, 4 + i, vec![1 - i % 2]));
    }
    nodes.push(product(4, 12, 13, vec![10, 2, 9]));
    let d = compile(&nodes, &k).unwrap();
    assert_eq!(d.independent_pairs(), 0);
    assert_eq!(d.tpc_train_lengths(), [8]);
    // Only the last TPC list needs a signal. Its fence covers all
    // three requested producers, including two in the first list.
    assert_eq!((d.increments(), d.counters()), (7, [0, 24]));
    let relay = words(&d, 2);
    for engine in 0..2 {
        check_releases(&relay[48 * engine..], engine);
        check_arm(&words(&d, 6)[190 * engine..], engine, 24);
    }
    assert_eq!(words(&d, 3)[..2], qman_fence3());
    assert_ne!(words(&d, 4)[..2], qman_fence3());
    // Newer MME position with a *smaller* node number must force a
    // second relay when the first train only requests the older one.
    for (i, node) in nodes[2..10].iter_mut().enumerate() {
        *node = tpc(&k, 2, 4 + i, vec![1]);
    }
    nodes[10] = tpc(&k, 3, 12, vec![0]);
    let d = compile(&nodes, &k).unwrap();
    assert_eq!(d.independent_pairs(), 1);
    assert_eq!(words(&d, 2)[..2], qman_fence3());
    assert_eq!(words(&d, 4)[..2], qman_fence3());
}

#[test]
fn fast_sync_cannot_make_unchecked_bindings_or_missing_signals_valid() {
    let k = kernel(&[0; 32]);
    let mut nodes = [tpc(&k, 0, 2, vec![]), product(2, 1, 3, vec![0])];
    let schedule = [
        validate::ScheduleStep::Single(0),
        validate::ScheduleStep::Single(1),
    ];
    let mut signals = Signals::new(
        &nodes,
        &schedule,
        Signaling::Fused {
            policy: Fusion::FastSync,
            depth: 0,
            table: None,
        },
    );
    for target in [(1, 0), (0, 2), (1, 0x8000)] {
        signals.targets[0] = target;
        assert!(matches!(
            signals.gates(&pool(), Group::Mme, &[0], None),
            Err(PacketError::Sync)
        ));
    }
    assert!(Dag::new_fast_sync(&nodes, &[data()], commands(), &[], &pool()).is_err());
    let bad = SyncPool::new(SM, 2047, 2, 640, 24).unwrap();
    assert!(matches!(
        Dag::new_fast_sync(&nodes, &[data()], commands(), &[(code(), &k)], &bad),
        Err(PacketError::Sync)
    ));
    nodes[0].op = add_from(&k, 0, 2, Cache::Resident);
    assert!(matches!(compile(&nodes, &k), Err(PacketError::Job)));
    nodes[0].op = add_from(&k, 0, 2, Cache::Prefetch);
    nodes[1].after = vec![2];
    assert!(matches!(compile(&nodes, &k), Err(PacketError::Job)));
}

// Reconstruct which operations each physical group has acquired from the
// *emitted packets*, without consulting the planner's matching decisions.
// Separate input/output views allow every subset of control edges.
fn verify_work_order(d: &Dag, nodes: &[Node]) {
    // Distinct output addresses identify products even after scheduling.
    // Key by complete descriptor bytes, independently of ScheduleReport.
    let mut mme = nodes
        .iter()
        .enumerate()
        .filter_map(|(id, n)| {
            let Operation::Gemm(g) = &n.op else {
                return None;
            };
            let programs = [0, 1]
                .map(|engine| mme_program(g.descriptor(0, engine, 0).unwrap().words()).unwrap());
            Some((id, n, programs))
        })
        .collect::<Vec<_>>();
    let mut tpc = nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| matches!(n.op, Operation::Tpc(_)));
    let mut acquired = [0u32; 2];
    let mut targets = vec![];
    let mut released = None;
    let execute = |acquired: &mut u32, (id, node): (usize, &Node)| {
        for &dep in &node.after {
            assert_ne!(*acquired & (1 << dep), 0, "missing edge {dep} -> {id}");
        }
        *acquired |= 1 << id;
    };
    for dispatch in &d.dispatches {
        let jobs = match dispatch {
            Dispatch::Three(_) => panic!("unexpected eDMA work in two-group fixture"),
            Dispatch::Single(job, ..)
            | Dispatch::ExternalSignal(job)
            | Dispatch::ExternalWait(job) => vec![*job],
            Dispatch::Independent([(m, ..), (t, ..)]) => vec![*m, *t],
            Dispatch::Fused(_)
            | Dispatch::Prefixed(_)
            | Dispatch::Forward(_)
            | Dispatch::Pipeline(_) => {
                panic!("fixture has no complete matrix links")
            }
        };
        for job in jobs {
            let page = words(d, (job.program - BASE) as usize / PAGE);
            let size = job.program_bytes as usize / 4;
            match (job.group, job.context) {
                (Group::Edma, _) => panic!("unexpected eDMA work in two-group fixture"),
                (Group::Mme, wd) => {
                    let width = if wd.is_some() {
                        let offset = (job.ecb - BASE as u32) as usize;
                        let count = d.image[offset..offset + 256]
                            .chunks_exact(4)
                            .filter(|cmd| cmd[0] & 15 == 2)
                            .count();
                        assert!((1..=Train::RUN_LIMIT).contains(&count));
                        count
                    } else {
                        0
                    };
                    let stride = size + 184 * width.saturating_sub(1);
                    let offset = (job.program - BASE) as usize;
                    let page = d.image[offset..offset + 8 * stride]
                        .chunks_exact(4)
                        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                        .collect::<Vec<_>>();
                    let mut prefix = 0;
                    if page[0] == 1 {
                        assert!(released.replace(acquired[0]).is_none());
                        for cp in 0..2 {
                            check_releases(&page[cp * stride..], cp);
                        }
                        prefix += 48;
                    }
                    if wd.is_none() {
                        assert_eq!(size, 48);
                        continue;
                    }
                    if size > prefix + 184 {
                        let target = page[prefix] >> 17;
                        for cp in 0..2 {
                            check_arm(&page[cp * stride + prefix..], cp, target);
                        }
                        assert!(target.is_multiple_of(24));
                        acquired[0] |= targets[target as usize / 24 - 1];
                        prefix += 6;
                    }
                    assert_eq!(size, prefix + 184);
                    let start = acquired[0];
                    for i in 0..width {
                        let at = prefix + i * 184;
                        let j = mme
                            .iter()
                            .position(|(_, _, programs)| {
                                programs.iter().enumerate().all(|(cp, original)| {
                                    let a = cp * stride + at;
                                    page[a..a + 184] == *original
                                })
                            })
                            .expect("unknown or duplicated matrix work");
                        let (id, node, _) = mme.swap_remove(j);
                        let mut seen = start;
                        execute(&mut seen, (id, node));
                        acquired[0] |= seen;
                    }
                }
                (Group::Tpc, None) => {
                    assert_eq!(page[..size], pool().signal(1).unwrap());
                    targets.push(acquired[1]);
                }
                (Group::Tpc, Some(_)) => {
                    if page[..2] == qman_fence3() {
                        acquired[1] |= released.take().unwrap();
                    }
                    // WD_FENCE_AND_EXE opcodes in the single dynamic chunk.
                    let ecb = (job.ecb - job.program as u32) as usize / 4;
                    let width = page[ecb..ecb + 64].iter().filter(|&&w| w & 15 == 2).count();
                    assert!((1..=8).contains(&width));
                    for _ in 0..width {
                        execute(&mut acquired[1], tpc.next().unwrap());
                    }
                }
            }
        }
    }
    assert!(mme.is_empty() && tpc.next().is_none() && released.is_none());
    assert_eq!(d.counters(), [0, targets.len() as u32 * 24]);
}

#[test]
fn every_forward_edge_subset_and_engine_assignment_on_small_graphs() {
    let k = kernel(&[0; 32]);
    // Exhaust 1,024 schedules in debug, 32,768 in the release suite.
    let n = if cfg!(debug_assertions) { 4 } else { 5 };
    let edge_count = n * (n - 1) / 2;
    for engines in 0..1 << n {
        for edges in 0..1 << edge_count {
            let mut bit = 0;
            let mut nodes = vec![];
            for i in 0..n {
                let mut after = vec![];
                for dep in (0..i).rev() {
                    if edges & (1 << bit) != 0 {
                        after.push(dep);
                    }
                    bit += 1;
                }
                nodes.push(if engines & (1 << i) == 0 {
                    product(0, 1, 2 + i, after)
                } else {
                    tpc(&k, 0, 2 + i, after)
                });
            }
            verify_work_order(&compile(&nodes, &k).unwrap(), &nodes);
            let wide = Dag::new_wide_pairs(&nodes, &[data()], commands(), &[(code(), &k)], &pool())
                .unwrap_or_else(|e| panic!("ops={engines} edges={edges}: {e:?}"));
            verify_work_order(&wide, &nodes);
        }
    }
}

pub(super) fn check_publication_windows(fast: &Dag, control: &Dag) {
    let before = control.compact_plan().unwrap();
    let after = fast.compact_plan().unwrap();
    assert_eq!(before.table_bytes, after.table_bytes);
    assert_eq!(before.passthrough_zero_spans, after.passthrough_zero_spans);
    assert_eq!(before.cfg.flags, after.cfg.flags);
    assert_eq!(
        fast.windows
            .iter()
            .map(|w| (w.end, w.counters, w.stock, w.routed))
            .collect::<Vec<_>>(),
        [
            (2, [0, 0], 2, 0),
            (6, [2, 24], 2, 8),
            (8, [4, 24], 2, 16),
            (12, [6, 48], 2, 24),
            (16, [10, 48], 3, 32),
        ]
    );
    for index in [3, 9] {
        let Dispatch::Fused([(writer, ..), (train, ..)]) = fast.dispatches[index] else {
            panic!()
        };
        assert_eq!(writer.group, Group::Tpc);
        assert_eq!(train.group, Group::Mme);
        let off = (train.context.unwrap() - BASE) as usize;
        let mut gated = mme_context(CMD_COMMIT);
        gated[1] |= 1 << 24;
        gated[2] = 32;
        assert_eq!(
            fast.image[off..off + 36],
            gated.map(u32::to_le_bytes).as_flattened()[..]
        );
    }
    let ccbs = fast
        .window_ccbs(Ccb::new(u32::MAX - 3, 256, 4).unwrap(), 1, CG, [4, 24], 5)
        .unwrap();
    assert_eq!(ccbs.len(), 5);
    assert_eq!(
        fast.marked(span(8 << 20, 4096)).unwrap().windows,
        fast.windows
    );
    assert_eq!(
        words(fast, fast.image.len() / PAGE - 1)[..4],
        pool().signal(0).unwrap()
    );
}
