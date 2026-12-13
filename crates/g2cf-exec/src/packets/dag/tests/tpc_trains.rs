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
        // Force a complete program for each WD by changing the shape.
        let tensors: [_; 16] = std::array::from_fn(|j| {
            Tensor::dense(matrix(i * 16 + j), &[128, 8 + i as u32]).unwrap()
        });
        let t = k
            .launch(
                &[data(), code()],
                code(),
                &tensors,
                &[i as u32; 32],
                IndexSpace {
                    base: [0; 5],
                    grid: [1, 8 + i as u32, 1, 1, 1],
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
    assert!(matches!(plan(required - 1), Err(PacketError::Length)));
    let (marked, workers) = d.worker_markers(span(8 << 20, 8192)).unwrap();
    assert_eq!(workers.len(), 24);
    assert_eq!(marked.tpc_train_lengths(), [8]);
}
