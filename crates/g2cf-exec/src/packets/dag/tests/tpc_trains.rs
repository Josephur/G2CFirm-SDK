// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

fn ordered(k: &Authenticated<'_>, count: usize) -> Vec<Node> {
    let tensor = |i: usize| {
        Tensor::dense(
            span((16 << 20) + 65536 * i as u64, 128 * 94 * 2),
            &[128, 94],
        )
        .unwrap()
    };
    (0..count)
        .map(|i| {
            let launch = k
                .launch(
                    &[data(), code()],
                    code(),
                    &[tensor(i), tensor(i + 1)],
                    &[if i % 2 == 0 { 0x4000 } else { 0xc080 }],
                    IndexSpace {
                        base: [0; 5],
                        grid: [1, 94, 1, 1, 1],
                        box_size: [1, 4, 1, 1, 1],
                        first_tpc: ((24 - i % 24) % 24) as u32,
                    },
                    Cache::Prefetch,
                )
                .unwrap();
            Node {
                op: Operation::Tpc(launch),
                after: i.checked_sub(1).into_iter().collect(),
            }
        })
        .collect()
}

fn encode(nodes: &[Node], k: &Authenticated<'_>) -> Result<Dag> {
    Dag::new_tpc_trains(nodes, &[data()], commands(), &[(code(), k)], &pool())
}

#[test]
fn all_widths_match_independently_compiled_contexts_and_dynamic_lists() {
    let k = kernel(&[0; 32]);
    let mut contexts = vec![];
    let mut dynamic = vec![];
    for n in 2..=8 {
        let nodes = ordered(&k, n);
        let d = Dag::new_tpc_trains(
            &nodes,
            &[data()],
            span(0, PAGE as u64),
            &[(code(), &k)],
            &pool(),
        )
        .unwrap();
        assert_eq!(d.tpc_train_lengths(), [n as u8]);
        assert_eq!(d.counters(), [0, 0]);
        let [Dispatch::Single(job, 1, 1)] = d.dispatches[..] else {
            panic!()
        };
        let start = (job.context.unwrap() - BASE) as usize;
        let ecb = (job.ecb - BASE as u32) as usize;
        contexts.extend_from_slice(&d.image[start..start + 88 * n]);
        dynamic.extend_from_slice(&d.image[ecb..ecb + 256]);
        let page = words(&d, 0);
        let list = &page[ecb / 4 + 64..];
        let mut offset = 0;
        for i in 0..n {
            let Operation::Tpc(t) = &nodes[i].op else {
                unreachable!()
            };
            assert_eq!(t.context()[15] & 0xff0000, 0);
            let len = if i == 0 {
                t.program().len() as u32 * 4
            } else {
                48
            };
            assert_eq!(list[i * 2 + 1], 0x2000_fe15 | (len << 16));
            assert_eq!(list[i * 2 + 2], offset);
            if i == 0 {
                assert_eq!(&page[..t.program().len()], t.program());
            } else {
                let update = &page[offset as usize / 4..][..12];
                // Changed tensor addresses always include both halves,
                // upper before lower, then the changed SRF and SWTC.
                for (j, v) in t.views.iter().enumerate() {
                    let addr = v.span.address();
                    let reg = 0xb5dc + 0x50 * j as u32;
                    assert_eq!(
                        update[j * 4..j * 4 + 4],
                        [
                            (addr >> 32) as u32,
                            0x8100_0000 | ((reg + 4) << 8),
                            addr as u32,
                            0x8100_0000 | (reg << 8)
                        ]
                    );
                }
                assert_eq!(
                    update[8..],
                    [
                        if i % 2 == 0 { 0x4000 } else { 0xc080 },
                        0x81bb_2000,
                        0,
                        0xc1bb_a000
                    ]
                );
            }
            offset += len;
        }
        assert_eq!(offset as usize, start);
        assert_eq!(list[2 * n + 1], 0x101);
        let (marked, workers) = d.worker_markers(span(8 << 20, 8192)).unwrap();
        assert_eq!(workers.len(), 24);
        assert_eq!(marked.tpc_train_lengths(), d.tpc_train_lengths());
        assert!(d.marked(span(8 << 20, 4096)).is_ok());
    }
    // SHA-384 over widths 2..=8 in order. Independent compile-only
    // 1.24.2 recipes.
    let digest = |b: &[u8]| {
        sha384(b)
            .iter()
            .map(|v| format!("{v:02x}"))
            .collect::<String>()
    };
    assert_eq!(
        digest(&contexts),
        "165cd319e805a264cb57ef5b077dda77b7903434bef767421640c4eb3fb7d398ff196d159223ad6b2ec588bfde44b6fa"
    );
    assert_eq!(
        digest(&dynamic),
        "c3c2455c8d8a0f9be578135fc0751382499b1136db4f824a354d97e09c1b8ac0f78476e53940771d288513125d8f624b"
    );
}

#[test]
fn every_external_edge_is_covered_by_the_head_relay_or_terminal_signal() {
    let k = kernel(&[0; 32]);
    let mut nodes = [
        product(0, 1, 3, vec![]),
        product(3, 1, 4, vec![0]),
        Node {
            op: add_from(&k, 3, 5, Cache::Prefetch),
            after: vec![0],
        },
        Node {
            op: add_from(&k, 4, 6, Cache::Resident),
            after: vec![1],
        },
        Node {
            op: add_from(&k, 6, 7, Cache::Resident),
            after: vec![2, 3],
        },
        product(5, 7, 8, vec![2, 4]),
    ];
    let d = encode(&nodes, &k).unwrap();
    assert_eq!(d.increments(), 8);
    assert_eq!(d.tpc_train_lengths(), [3]);
    assert_eq!(d.counters(), [4, 24]);
    for engine in 0..2 {
        let relay = words(&d, 4);
        let start = engine * (12 + 12 * 4);
        for i in 0..2 {
            let m = pool()
                .monitor_plan(0, 0, 2 + 2 * i as u32, Group::Mme, None)
                .unwrap();
            let at = start + 6 * i;
            assert_eq!(relay[at..at + 4], pool().arm_message(&m, engine));
            assert_eq!(relay[at + 4..at + 6], qman_fence3());
        }
        for i in 0..12 {
            let at = start + 12 + 4 * i;
            assert_eq!(
                relay[at..at + 4],
                sync::message(sync::fence_address(Group::Tpc, (i * 2 + engine) as u32), 1)
            );
        }
    }
    assert_eq!(words(&d, 5)[..2], qman_fence3());
    assert_eq!(words(&d, 6)[..4], pool().signal(1).unwrap());
    assert_eq!(words(&d, 7)[0], (24 << 17) | 0xfd40);
    assert_eq!(words(&d, 7)[6], 91); // identical outgoing targets coalesce
    nodes[3].after.clear();
    assert!(matches!(encode(&nodes, &k), Err(PacketError::Address)));
    nodes[3].after = vec![1];
    nodes[5].after = vec![2];
    assert!(matches!(encode(&nodes, &k), Err(PacketError::Address)));
}

#[test]
fn train_boundaries_keep_exact_cg_depth_and_reject_stale_code() {
    let k = kernel(&[0; 32]);
    for n in [1usize, 2, 8, 9, 16, 17, 24, 31] {
        let nodes = ordered(&k, n);
        let d = encode(&nodes, &k).unwrap();
        let groups = n.div_ceil(8) as u32;
        assert_eq!(d.increments(), 3 * groups - 2);
        assert!(d.schedule_report().is_none());
        let ids = (0..n).collect::<Vec<_>>();
        for (i, group) in ids.chunks(8).enumerate() {
            assert_eq!(d.dispatch_nodes(3 * i), Some(group));
            let map = d.dispatch_map().unwrap();
            assert_eq!(map[3 * i], DispatchInfo::Work { group: i, tile: 0 });
            if i > 0 {
                assert_eq!(map[3 * i - 2], DispatchInfo::Signal(Group::Tpc));
                assert_eq!(map[3 * i - 1], DispatchInfo::TpcRelay);
                assert_eq!(d.dispatch_nodes(3 * i - 1), None);
                assert_eq!(d.dispatch_nodes(3 * i - 2), None);
            }
        }
        worker_trace::check_streams(&d, 24 * groups as usize);
        assert_eq!(d.counters(), [0, 24 * (groups - 1)]);
        assert_eq!(d.tpc_train_lengths().len(), n / 8 + usize::from(n % 8 >= 2));
        let ccb = |depth| {
            d.enqueue(
                Ccb::new(u32::MAX - 3, 256, 4).unwrap(),
                1,
                CG,
                [4, 24],
                depth,
            )
        };
        assert!(matches!(ccb(d.increments()), Err(PacketError::Completion)));
        assert!(ccb(d.increments() + 1).unwrap().finish().is_ok());
        assert!(
            Dag::new_fused(&nodes, &[data()], commands(), &[(code(), &k)], &pool())
                .unwrap()
                .tpc_train_lengths()
                .is_empty()
        );
    }
    let mut nodes = ordered(&k, 3);
    let alt = span(13 << 20, 65536);
    let bindings = [(code(), &k), (alt, &k)];
    let prepare =
        |nodes: &[Node]| Dag::new_tpc_trains(nodes, &[data()], commands(), &bindings, &pool());
    let Operation::Tpc(t) = &mut nodes[1].op else {
        unreachable!()
    };
    let tensors = t.views.iter().map(|v| v.descriptor).collect::<Vec<_>>();
    let launch = |cache| {
        k.launch(
            &[data(), alt],
            alt,
            &tensors,
            &[0x4000],
            IndexSpace {
                base: [0; 5],
                grid: [1, 94, 1, 1, 1],
                box_size: [1, 4, 1, 1, 1],
                first_tpc: 0,
            },
            cache,
        )
        .unwrap()
    };
    *t = launch(Cache::Resident);
    assert!(matches!(prepare(&nodes), Err(PacketError::Job)));
    nodes[1].op = Operation::Tpc(launch(Cache::Prefetch));
    let d = prepare(&nodes).unwrap();
    let programs = words(&d, 0);
    let mut off = 0;
    for node in nodes {
        let Operation::Tpc(t) = node.op else {
            unreachable!()
        };
        assert_eq!(&programs[off..off + t.program().len()], t.program());
        off += t.program().len();
    }
}

#[test]
fn bound_the_union_of_relay_inputs_before_emitting_a_train() {
    let k = kernel(&[0; 32]);
    let mut nodes = chain(57);
    for (i, after) in [(0..28).collect(), (28..56).collect(), vec![56], vec![56]]
        .into_iter()
        .enumerate()
    {
        nodes.push(Node {
            op: add_from(&k, 1, 100 + i, Cache::Prefetch),
            after,
        });
    }
    let d = encode(&nodes, &k).unwrap();
    assert_eq!(d.tpc_train_lengths(), [2, 2]);
    assert_eq!(d.counters(), [114, 0]);
    assert_eq!(d.increments(), 118);
    // The first relay uses all of the available static program space.
    let Dispatch::Single(relay, ..) = d.dispatches[114] else {
        panic!()
    };
    assert_eq!(relay.program_bytes * 2, CONTEXT as u32);
    // No encoding may silently discard the 57th distinct wait.
    nodes[57].after = (0..57).collect();
    assert!(matches!(encode(&nodes, &k), Err(PacketError::Length)));
}

#[test]
fn full_width_descriptors_and_scalars_fit_only_in_checked_multi_page_storage() {
    use crate::tpc::{KernelSpec, Operand};
    let text = [0u8; 32];
    let mut operands = [Operand::Input(Element::Bf16); 16];
    operands[15] = Operand::Output(Element::Bf16);
    let spec = KernelSpec {
        text_sha384: sha384(&text),
        operands: &operands,
        scalar_words: 32,
        validate: |_, _, _| Ok(()),
    };
    let k = spec.authenticate(Kernel::binary(&text).unwrap()).unwrap();
    let mut nodes = Vec::new();
    let mut expected = Vec::new();
    for i in 0..8 {
        // Force a complete program for each WD. Shrink 15 -> 8 boxes so
        // all eight descriptors can share a list without adding workers.
        let tensors: [_; 16] = std::array::from_fn(|j| {
            Tensor::dense(matrix(i * 16 + j), &[128, 15 - i as u32]).unwrap()
        });
        let t = k
            .launch(
                &[data(), code()],
                code(),
                &tensors,
                &[i as u32; 32],
                IndexSpace {
                    base: [0; 5],
                    grid: [1, 15 - i as u32, 1, 1, 1],
                    box_size: [1; 5],
                    first_tpc: 0,
                },
                Cache::Prefetch,
            )
            .unwrap();
        expected.extend(t.program().iter().flat_map(|v| v.to_le_bytes()));
        nodes.push(Node {
            op: Operation::Tpc(t),
            after: vec![],
        });
    }
    let plan =
        |bytes| Dag::new_tpc_trains(&nodes, &[data()], span(0, bytes), &[(code(), &k)], &pool());
    let d = plan(commands().bytes()).unwrap();
    assert_eq!(d.tpc_train_lengths(), [8]);
    assert_eq!(d.increments(), 1);
    assert_eq!(&d.image[..expected.len()], expected);
    let [Dispatch::Single(job, 1, 1)] = d.dispatches[..] else {
        panic!()
    };
    let contexts = expected.len();
    let lists = (contexts + 8 * 88).next_multiple_of(256);
    assert_eq!(job.context, Some(BASE + contexts as u64));
    assert_eq!(job.ecb, BASE as u32 + lists as u32);
    let required = (lists + 512).next_multiple_of(PAGE) as u64;
    assert!(required > 2 * PAGE as u64);
    assert_eq!(d.image().0.bytes(), required);
    assert_eq!(plan(required).unwrap().image, d.image);
    assert!(matches!(plan(required - 1), Err(PacketError::CommandSpace)));
    let (marked, workers) = d.worker_markers(span(8 << 20, 8192)).unwrap();
    assert_eq!(workers.len(), 24);
    assert_eq!(marked.tpc_train_lengths(), [8]);
}

#[test]
fn rotating_partial_rounds_require_a_separate_prefetch_even_across_a_list_boundary() {
    let k = kernel(&[0; 32]);
    let make = |i: usize, first_tpc, cache| {
        let tensors = [i, i + 1].map(|j| Tensor::dense(matrix(j), &[128, 32]).unwrap());
        Node {
            op: Operation::Tpc(
                k.launch(
                    &[data(), code()],
                    code(),
                    &tensors,
                    &[0x3f80],
                    IndexSpace {
                        base: [0; 5],
                        grid: [1, 32, 1, 1, 1],
                        box_size: [1, 2, 1, 1, 1],
                        first_tpc,
                    },
                    cache,
                )
                .unwrap(),
            ),
            after: i.checked_sub(1).into_iter().collect(),
        }
    };
    for split in [1, 8] {
        let mut nodes: Vec<_> = (0..9)
            .map(|i| {
                make(
                    i,
                    if i < split { 0 } else { 23 },
                    if i == 0 {
                        Cache::Prefetch
                    } else {
                        Cache::Resident
                    },
                )
            })
            .collect();
        for result in [
            encode(&nodes, &k),
            Dag::new(&nodes, &[data()], commands(), &[(code(), &k)], &pool()),
        ] {
            assert!(matches!(result, Err(PacketError::Job)));
        }
        let (Operation::Tpc(a), Operation::Tpc(b)) = (&nodes[split - 1].op, &nodes[split].op)
        else {
            unreachable!()
        };
        assert!(b.starts_list_after(a));
        assert!(matches!(b.program_after(a), Err(PacketError::Job)));
        nodes[split] = make(split, 23, Cache::Prefetch);
        let d = encode(&nodes, &k).unwrap();
        assert_eq!(d.tpc_train_lengths(), [8]);
        let first = words(&d, 0);
        if split == 1 {
            assert_eq!(first[CONTEXT / 4 + 15], 0x100);
        }
    }
    let nodes: Vec<_> = (0..9)
        .map(|i| make(i, (24 - i as u32) % 24, Cache::Prefetch))
        .collect();
    assert!(encode(&nodes, &k).unwrap().tpc_train_lengths().is_empty());
}

#[test]
fn growing_a_partial_round_requires_new_prefetch_even_with_fixed_origin() {
    let k = kernel(&[0; 32]);
    // Only box height changes. Identical shapes previously permitted
    // incremental SRF/address updates even for newly active workers.
    let make = |i: usize, height, first_tpc, cache| Node {
        op: Operation::Tpc(
            k.launch(
                &[data(), code()],
                code(),
                &[i, i + 1].map(|j| Tensor::dense(matrix(j), &[128, 48]).unwrap()),
                &[0x3f80],
                IndexSpace {
                    base: [0; 5],
                    grid: [1, 48, 1, 1, 1],
                    box_size: [1, height, 1, 1, 1],
                    first_tpc,
                },
                cache,
            )
            .unwrap(),
        ),
        after: i.checked_sub(1).into_iter().collect(),
    };
    for first in [0, 23] {
        for (prior, next, grows) in [
            (48, 3, true),
            (48, 2, true),
            (3, 2, true),
            (5, 4, true),
            (2, 3, false),
            (3, 48, false),
            (3, 3, false),
        ] {
            for cache in [Cache::Resident, Cache::Prefetch] {
                let nodes = [
                    make(0, prior, first, Cache::Prefetch),
                    make(1, next, first, cache),
                ];
                let (Operation::Tpc(a), Operation::Tpc(b)) = (&nodes[0].op, &nodes[1].op) else {
                    unreachable!()
                };
                // The public query agrees with every schedule built below.
                assert_eq!(b.starts_list_after(a), grows);
                if grows {
                    assert!(matches!(b.program_after(a), Err(PacketError::Job)));
                } else if prior != next {
                    assert_eq!(b.program_after(a).unwrap(), b.program());
                } else {
                    assert!(b.program_after(a).unwrap().len() < b.program().len());
                }
                for plan in [
                    Dag::new_tpc_trains,
                    Dag::new_fast_sync,
                    Dag::new_pipelined,
                    Dag::new_pipelined_short,
                    Dag::new_long_pipeline,
                ] {
                    let result = plan(&nodes, &[data()], commands(), &[(code(), &k)], &pool());
                    if grows && cache == Cache::Resident {
                        assert!(matches!(result, Err(PacketError::Job)));
                    } else {
                        let d = result.unwrap();
                        assert_eq!(d.tpc_train_lengths().is_empty(), grows);
                    }
                }
            }
        }
    }
    // A fresh list alone cannot prove the extra workers fetched code.
    let mut nodes = vec![
        make(0, 3, 0, Cache::Prefetch),
        product(8, 9, 10, vec![0]),
        make(1, 2, 0, Cache::Resident),
    ];
    nodes[2].after.push(1);
    assert!(matches!(encode(&nodes, &k), Err(PacketError::Job)));
}

#[test]
fn fixed_start_growth_keeps_the_complete_distinct_kernel_prefetch_in_one_list() {
    let a = kernel(&[0; 32]);
    let b = kernel(&[0; 64]);
    let alt = span(13 << 20, 65536);
    let bindings = [(code(), &a), (alt, &b)];
    for (first_height, second_height) in [(48, 2), (48, 3), (24, 6), (6, 3)] {
        let node = |i: usize, height, first_tpc, cache| {
            let (image, k) = bindings[i];
            Node {
                op: Operation::Tpc(
                    k.launch(
                        &[data(), image],
                        image,
                        &[i, i + 1].map(|j| Tensor::dense(matrix(j), &[128, 48]).unwrap()),
                        &[0x3f80],
                        IndexSpace {
                            base: [0; 5],
                            grid: [1, 48, 1, 1, 1],
                            box_size: [1, height, 1, 1, 1],
                            first_tpc,
                        },
                        cache,
                    )
                    .unwrap(),
                ),
                after: i.checked_sub(1).into_iter().collect(),
            }
        };
        for plan in [
            Dag::new_tpc_trains,
            Dag::new_fast_sync,
            Dag::new_pipelined,
            Dag::new_pipelined_short,
            Dag::new_long_pipeline,
        ] {
            let mut nodes = [
                node(0, first_height, 0, Cache::Prefetch),
                node(1, second_height, 0, Cache::Resident),
            ];
            assert!(matches!(
                plan(&nodes, &[data()], commands(), &bindings, &pool()),
                Err(PacketError::Job)
            ));
            nodes[1] = node(1, second_height, 0, Cache::Prefetch);
            let d = plan(&nodes, &[data()], commands(), &bindings, &pool()).unwrap();
            assert_eq!(d.tpc_train_lengths(), [2]);
            let mut offset = 0;
            let program = words(&d, 0);
            for n in &nodes {
                let Operation::Tpc(t) = &n.op else {
                    unreachable!()
                };
                assert_eq!(&program[offset..offset + t.program().len()], t.program());
                offset += t.program().len();
            }
            nodes[1] = node(1, second_height, 23, Cache::Prefetch);
            let d = plan(&nodes, &[data()], commands(), &bindings, &pool()).unwrap();
            assert!(d.tpc_train_lengths().is_empty());
        }
    }
}

#[test]
fn entry_changes_preserve_worker_coverage_and_resident_checks() {
    let a = kernel(&[0; 32]);
    let b = kernel(&[0; 64]);
    let layout = crate::tpc::KernelWindow::new(&[(0, &a), (4096, &b)]).unwrap();
    let first = layout.entry(&a).unwrap();
    let next = layout.entry(&b).unwrap();
    let bindings = [(code(), &first)];
    let node = |i: usize, height, first_tpc, cache| {
        let k = if i == 0 { &first } else { &next };
        Node {
            op: Operation::Tpc(
                k.launch(
                    &[data(), code()],
                    code(),
                    &[i, i + 1].map(|j| Tensor::dense(matrix(j), &[128, 48]).unwrap()),
                    &[0x3f80],
                    IndexSpace {
                        base: [0; 5],
                        grid: [1, 48, 1, 1, 1],
                        box_size: [1, height, 1, 1, 1],
                        first_tpc,
                    },
                    cache,
                )
                .unwrap(),
            ),
            after: i.checked_sub(1).into_iter().collect(),
        }
    };
    for plan in [
        Dag::new_tpc_trains,
        Dag::new_pipelined,
        Dag::new_pipelined_short,
        Dag::new_long_pipeline,
    ] {
        for (h0, h1, start, skip) in [
            (48, 48, 0, true),
            (2, 2, 11, true),
            (2, 6, 0, true),
            (3, 4, 0, true),
            (3, 2, 0, false),
            (48, 2, 0, false),
        ] {
            let mut nodes = [
                node(0, h0, 0, Cache::Prefetch),
                node(1, h1, start, Cache::Resident),
            ];
            assert!(matches!(
                plan(&nodes, &[data()], commands(), &bindings, &pool()),
                Err(PacketError::Job)
            ));
            nodes[1] = node(1, h1, start, Cache::Prefetch);
            let d = plan(&nodes, &[data()], commands(), &bindings, &pool()).unwrap();
            assert_eq!(d.tpc_train_lengths(), [2]);
            let program = words(&d, 0);
            let mut want = Vec::new();
            for (i, n) in nodes.iter().enumerate() {
                let Operation::Tpc(t) = &n.op else {
                    unreachable!()
                };
                let first = if i == 1 && skip { 36 } else { 0 };
                want.extend_from_slice(&t.program()[first..]);
            }
            assert_eq!(&program[..want.len()], want);
            assert!(plan(&nodes, &[data()], commands(), &[(code(), &a)], &pool()).is_err());
        }
        let moved = [
            node(0, 4, 0, Cache::Prefetch),
            node(1, 4, 1, Cache::Prefetch),
        ];
        let d = plan(&moved, &[data()], commands(), &bindings, &pool()).unwrap();
        assert!(d.tpc_train_lengths().is_empty());
    }
}

#[test]
fn growth_reuses_code_but_replays_the_entire_tensor_setup() {
    let a = kernel(&[0; 32]);
    let b = kernel(&[0; 64]);
    let c = kernel(&[0; 96]);
    let window = crate::tpc::KernelWindow::extended(&[(0, &a), (256, &b), (32768, &c)]).unwrap();
    let a = window.entry(&a).unwrap();
    let b = window.entry(&b).unwrap();
    let c = window.entry(&c).unwrap();
    let bindings = [(code(), &a)];
    for (n, reload) in [(2, true), (8, false), (24, false)] {
        let mut want = Vec::new();
        let nodes = [(&a, n), (&b, 1), (&c, 8)]
            .into_iter()
            .enumerate()
            .map(|(i, (k, count))| {
                let t = k
                    .launch(
                        &[data(), code()],
                        code(),
                        &[i, i + 1].map(|j| Tensor::dense(matrix(j), &[128, 48]).unwrap()),
                        &[0x3f80],
                        IndexSpace {
                            base: [0; 5],
                            grid: [1, 48, 1, 1, 1],
                            box_size: [1, 48 / count, 1, 1, 1],
                            first_tpc: 0,
                        },
                        Cache::Prefetch,
                    )
                    .unwrap();
                assert_eq!(t.program()[30], 16);
                let prefix = if i == 0 || (i == 2 && reload) { 0 } else { 36 };
                want.extend_from_slice(&t.program()[prefix..]);
                Node {
                    op: Operation::Tpc(t),
                    after: i.checked_sub(1).into_iter().collect(),
                }
            })
            .collect::<Vec<_>>();
        for plan in [
            Dag::new_tpc_trains,
            Dag::new_pipelined,
            Dag::new_pipelined_short,
            Dag::new_long_pipeline,
        ] {
            let dag = plan(&nodes, &[data()], commands(), &bindings, &pool()).unwrap();
            assert_eq!(dag.tpc_train_lengths(), [3]);
            assert_eq!(words(&dag, 0)[..want.len()], want);
        }
    }
}
