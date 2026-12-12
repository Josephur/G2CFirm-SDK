// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use crate::{
    kernel::Kernel,
    tpc::{BF16_ADD, IndexSpace, Tensor},
};
use g2cf_mme_desc::{Bf16Matrix, Fp32Matrix};
use g2cf_proto::crypto::sha384;

const BASE: u64 = 0x1001_6000_5000_0000;
const SM: u64 = 0x1000_007f_fc50_0000;
const CG: Completion = Completion {
    index: 1,
    tdr: true,
    force_order_inc: 1,
};
fn pool() -> SyncPool {
    SyncPool::new(SM, 512, 8, 640, 24).unwrap()
}
fn span(off: u64, len: u64) -> Span {
    Arena::hbm(BASE + off, len).unwrap().backing()
}
fn commands() -> Span {
    span(0, 8 << 20)
}
fn matrix(i: usize) -> Span {
    span((16 << 20) + i as u64 * 16384, 16384)
}
fn bf(i: usize) -> Bf16Matrix {
    Bf16Matrix::new(matrix(i).address(), 8192, 64)
}
fn product(a: usize, b: usize, c: usize, after: Vec<usize>) -> Node {
    Node {
        op: Operation::Gemm(Gemm::bf16(64, 64, 64, bf(a), bf(b), bf(c)).unwrap()),
        after,
    }
}
fn chain(n: usize) -> Vec<Node> {
    (0..n)
        .map(|i| product(i + 1, 0, i + 2, i.checked_sub(1).into_iter().collect()))
        .collect()
}
fn data() -> Span {
    span(16 << 20, 16 << 20)
}
fn build(nodes: &[Node]) -> Result<Dag> {
    Dag::new(nodes, &[data()], commands(), &[], &pool())
}
fn words(d: &Dag, page: usize) -> Vec<u32> {
    d.image().1[page * PAGE..(page + 1) * PAGE]
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}
fn kernel(text: &'static [u8]) -> Authenticated<'static> {
    let mut spec = BF16_ADD;
    spec.text_sha384 = sha384(text);
    spec.authenticate(Kernel::binary(text).unwrap()).unwrap()
}
fn code() -> Span {
    span(12 << 20, 65536)
}
fn add(k: &Authenticated<'_>, dst: usize, cache: Cache) -> Operation {
    Operation::Tpc(
        k.launch(
            &[data(), code()],
            code(),
            &[2, dst].map(|i| Tensor::dense(matrix(i), &[128, 32]).unwrap()),
            &[0x4000],
            IndexSpace {
                base: [0; 5],
                grid: [1, 32, 1, 1, 1],
                box_size: [1, 2, 1, 1, 1],
                first_tpc: 0,
            },
            cache,
        )
        .unwrap(),
    )
}

#[test]
fn diamond_rearms_same_rows_and_releases_each_worker_once() {
    let k = kernel(&[0; 32]);
    let out = Fp32Matrix::new(matrix(5).address(), 16384, 64);
    let mut nodes = [
        Node {
            op: Operation::Fp32(Fp32Gemm::new(64, 64, 64, BLayout::Kn, bf(3), bf(4), out).unwrap()),
            after: vec![1, 2],
        },
        Node {
            op: add(&k, 3, Cache::Prefetch),
            after: vec![3],
        },
        Node {
            op: add(&k, 4, Cache::Resident),
            after: vec![3],
        },
        product(0, 1, 2, vec![]),
    ];
    let make = |nodes: &[Node]| Dag::new(nodes, &[data()], commands(), &[(code(), &k)], &pool());
    let d = make(&nodes).unwrap();
    assert_eq!(d.counters(), [4, 48]);
    assert_eq!(d.increments(), 10);
    assert_eq!(d.configuration().len(), 8);
    assert_eq!(words(&d, 1)[..4], pool().signal(0).unwrap());
    for page in [2, 5] {
        let relay = words(&d, page);
        let mut destinations = Vec::new();
        for engine in 0..2 {
            let at = engine * 54;
            assert_eq!(
                relay[at..at + 6],
                [
                    0x4fe40,
                    0xa3000000,
                    0xfc50ea00 + 4 * engine as u32,
                    0x1000007f,
                    0xc0010001,
                    0x08000000
                ]
            );
            for msg in relay[at + 6..at + 54].chunks_exact(4) {
                assert_eq!([msg[0], msg[1], msg[3]], [1, 0xa3000000, 0x1000007f]);
                destinations.push(msg[2]);
            }
        }
        destinations.sort_unstable();
        assert_eq!(
            destinations,
            (0..24)
                .map(|i| 0xfc00a2dc + (i / 6) * 0x200000 + (i % 6) * 65536)
                .collect::<Vec<u32>>()
        );
        assert_eq!(words(&d, page + 1)[..2], qman_fence3());
        assert_eq!(words(&d, page + 2)[..4], pool().signal(1).unwrap());
    }
    let join = words(&d, 8);
    for i in [0, 196] {
        assert_eq!([join[i], join[i + 6]], [0x30fd40, 0x60fd40]);
        assert_eq!(join[i + 4..i + 6], qman_fence3());
        assert_eq!(join[i + 10..i + 12], qman_fence3());
        assert_eq!(join[i + 12], 91);
    }
    nodes[0].after.pop();
    assert!(make(&nodes).is_err());
    nodes[0].after.push(2);
    nodes[2].op = add(&k, 3, Cache::Resident);
    assert!(make(&nodes).is_err());
}

#[test]
fn thirty_one_edges_two_rows_and_one_sealed_ccb() {
    let d = build(&chain(32)).unwrap();
    assert_eq!(d.counters(), [64, 0]);
    for i in 1..32 {
        let row = words(&d, i * 2);
        for (e, j) in [0, 190].into_iter().enumerate() {
            assert_eq!(row[j], (i as u32) << 18 | 0xfe40);
            assert_eq!(row[j + 2], 0xfc50ea00 + 4 * e as u32);
            assert_eq!(row[j + 4..j + 6], qman_fence3());
        }
    }
    let ccb = || Ccb::new(252, 256, 4).unwrap();
    let mut valid = d.enqueue(ccb(), 1, CG, [4, 24], 65).unwrap();
    assert!(valid.compute(1, CG, &d.jobs[..1]).is_err());
    assert_eq!(valid.finish().unwrap()[0], 5);
    assert!(d.enqueue(ccb(), 1, CG, [4, 24], 64).is_err());
    assert!(d.enqueue(ccb(), 1, CG, [2, 24], 65).is_err());
    assert!(
        d.enqueue(
            ccb(),
            1,
            Completion {
                force_order_inc: 0,
                ..CG
            },
            [4, 24],
            65
        )
        .is_err()
    );
    let mut used = ccb();
    used.compute(1, CG, &d.jobs[..1]).unwrap();
    assert!(d.enqueue(used, 1, CG, [4, 24], 65).is_err());
}

#[test]
fn resource_and_footprint_limits() {
    for (start, sobs, rows) in [(512, 1, 24), (512, 8, 1), (2047, 2, 2)] {
        let pool = SyncPool::new(SM, start, sobs, 640, rows).unwrap();
        assert!(Dag::new(&chain(2), &[data()], commands(), &[], &pool).is_err());
    }
    assert_eq!(advance(32743, Group::Tpc), Ok(32767));
    assert!(advance(32744, Group::Tpc).is_err());
    assert!(advance(u32::MAX, Group::Mme).is_err());
    assert!(Dag::new(&chain(2), &[data()], span(0, 4 * 4096 - 1), &[], &pool()).is_err());
    let mut wide = chain(35);
    wide[34].after = (0..34).collect();
    assert!(matches!(build(&wide), Err(PacketError::Length)));
    wide[34].after = (1..34).collect();
    assert!(build(&wide).is_ok());
    let huge = build(&chain(540)).unwrap();
    assert!(matches!(
        huge.enqueue(Ccb::new(0, 256, 4).unwrap(), 1, CG, [4, 24], 2048),
        Err(PacketError::Length)
    ));
}

#[test]
fn reject_cycles_aliases_bad_bindings_and_implicit_edges() {
    assert!(build(&[]).is_err());
    for deps in [vec![0], vec![1], vec![2], vec![usize::MAX]] {
        let mut nodes = chain(2);
        nodes[0].after = deps;
        assert!(build(&nodes).is_err());
    }
    for deps in [vec![0, 0], vec![]] {
        let mut nodes = chain(2);
        nodes[1].after = deps;
        assert!(build(&nodes).is_err());
    }
    assert!(build(&[product(0, 1, 2, vec![]), product(0, 1, 2, vec![])]).is_err());
    assert!(Dag::new(&chain(2), &[matrix(0)], commands(), &[], &pool()).is_err());
    assert!(Dag::new(&chain(2), &[data(), commands()], commands(), &[], &pool()).is_err());
    let k = kernel(&[0; 32]);
    let other = kernel(&[0; 64]);
    let nodes = [
        product(0, 1, 2, vec![]),
        Node {
            op: add(&k, 3, Cache::Prefetch),
            after: vec![0],
        },
    ];
    for bindings in [
        vec![],
        vec![(code(), &other)],
        vec![(commands(), &k)],
        vec![(code(), &k), (code(), &other)],
    ] {
        assert!(Dag::new(&nodes, &[data()], commands(), &bindings, &pool()).is_err());
    }
    let cold = [Node {
        op: add(&k, 3, Cache::Resident),
        after: vec![],
    }];
    assert!(Dag::new(&cold, &[data()], commands(), &[(code(), &k)], &pool()).is_err());
}

#[test]
fn last_tile_precedes_the_only_signal_and_transitive_edges_are_valid() {
    let wide = Gemm::bf16(
        65,
        64,
        64,
        Bf16Matrix::new(matrix(0).address(), 16384, 64),
        bf(1),
        Bf16Matrix::new(matrix(2).address(), 16384, 64),
    )
    .unwrap();
    let d = build(&[Node {
        op: Operation::Gemm(wide),
        after: vec![],
    }])
    .unwrap();
    assert_eq!(d.increments(), 3);
    assert_eq!(d.counters(), [2, 0]);
    for tile in 0..2 {
        let page = words(&d, tile);
        for engine in 0..2 {
            let at = engine * 184;
            assert_eq!(
                &page[at + 2..at + 184],
                wide.descriptor(tile as u32, engine as u32, 0)
                    .unwrap()
                    .words()
            );
        }
    }
    assert_eq!(words(&d, 2)[..4], pool().signal(0).unwrap());
    let nodes = [
        product(0, 1, 2, vec![]),
        product(0, 1, 3, vec![0]),
        product(2, 3, 4, vec![1]),
    ];
    assert!(build(&nodes).is_ok());
}

#[test]
fn matching_extents_must_preserve_format_and_gaps() {
    let fp = Fp32Gemm::new(
        64,
        64,
        32,
        BLayout::Kn,
        bf(0),
        bf(1),
        Fp32Matrix::new(matrix(2).address(), 8192, 32),
    )
    .unwrap();
    let pitched = Gemm::bf16(
        64,
        64,
        1,
        bf(0),
        bf(1),
        Bf16Matrix::new(matrix(2).address(), 8192, 65),
    )
    .unwrap();
    for op in [Operation::Fp32(fp), Operation::Gemm(pitched)] {
        let nodes = [Node { op, after: vec![] }, product(2, 0, 3, vec![0])];
        assert!(matches!(build(&nodes), Err(PacketError::Address)));
    }
    let partial = Gemm::bf16(32, 64, 64, bf(2), bf(1), bf(3)).unwrap();
    // Dense subview of a dense producer succeeds when ordered.
    assert!(
        build(&[
            product(0, 1, 2, vec![]),
            Node {
                op: Operation::Gemm(partial),
                after: vec![0],
            },
        ])
        .is_ok()
    );
    // Reading past the producer's end (overhang / uncovered hole) fails.
    let overhang = Gemm::bf16(
        65,
        64,
        64,
        Bf16Matrix::new(matrix(2).address(), 16384, 64),
        bf(1),
        Bf16Matrix::new(matrix(3).address(), 16384, 64),
    )
    .unwrap();
    assert!(matches!(
        build(&[
            product(0, 1, 2, vec![]),
            Node {
                op: Operation::Gemm(overhang),
                after: vec![0],
            },
        ]),
        Err(PacketError::Address)
    ));
}

#[test]
fn dense_fan_in_and_fan_out_between_packed_views_and_disjoint_slices() {
    let k = kernel(&[0; 32]);
    // 8 independent 1x64x128 BF16 GEMMs writing 8 adjacent 256-byte rows into
    // matrix(2) ([8, 128] = 2048 bytes), consumed by 1 packed TPC writing
    // matrix(3) ([8, 128] = 2048 bytes), then read as 8 disjoint [1, 128] rows
    // by 8 independent 1x128x64 BF16 GEMMs.
    let mid1 = matrix(2);
    let mid2 = matrix(3);
    let b1 = Bf16Matrix::new(matrix(0).address(), 64 * 128 * 2, 128);
    let b2 = Bf16Matrix::new(matrix(1).address(), 128 * 64 * 2, 64);
    let mut nodes = Vec::new();
    for r in 0..8usize {
        let a = Bf16Matrix::new(matrix(4).address() + r as u64 * 128, 128, 64);
        let c = Bf16Matrix::new(mid1.address() + r as u64 * 256, 256, 128);
        nodes.push(Node {
            op: Operation::Gemm(Gemm::bf16(1, 64, 128, a, b1, c).unwrap()),
            after: vec![],
        });
    }
    let tpc_op = Operation::Tpc(
        k.launch(
            &[data(), code()],
            code(),
            &[
                Tensor::dense(mid1.subspan(0, 2048).unwrap(), &[128, 8]).unwrap(),
                Tensor::dense(mid2.subspan(0, 2048).unwrap(), &[128, 8]).unwrap(),
            ],
            &[0x4000],
            IndexSpace {
                base: [0; 5],
                grid: [1, 8, 1, 1, 1],
                box_size: [1, 1, 1, 1, 1],
                first_tpc: 0,
            },
            Cache::Prefetch,
        )
        .unwrap(),
    );
    nodes.push(Node {
        op: tpc_op,
        after: (0..8).collect(),
    });
    for r in 0..8usize {
        let a = Bf16Matrix::new(mid2.address() + r as u64 * 256, 256, 128);
        let c = Bf16Matrix::new(matrix(5).address() + r as u64 * 128, 128, 64);
        nodes.push(Node {
            op: Operation::Gemm(Gemm::bf16(1, 128, 64, a, b2, c).unwrap()),
            after: vec![8],
        });
    }
    let d = Dag::new(&nodes, &[data()], commands(), &[(code(), &k)], &pool()).unwrap();
    assert_eq!(d.counters(), [32, 24]);
    assert_eq!(d.increments(), 35);
    // Transitive fan-in: chain the 8 producers and connect only the last to TPC.
    let mut chained = Vec::new();
    for r in 0..8usize {
        let a = Bf16Matrix::new(matrix(4).address() + r as u64 * 128, 128, 64);
        let c = Bf16Matrix::new(mid1.address() + r as u64 * 256, 256, 128);
        chained.push(Node {
            op: Operation::Gemm(Gemm::bf16(1, 64, 128, a, b1, c).unwrap()),
            after: r.checked_sub(1).into_iter().collect(),
        });
    }
    chained.push(Node {
        op: Operation::Tpc(
            k.launch(
                &[data(), code()],
                code(),
                &[
                    Tensor::dense(mid1.subspan(0, 2048).unwrap(), &[128, 8]).unwrap(),
                    Tensor::dense(mid2.subspan(0, 2048).unwrap(), &[128, 8]).unwrap(),
                ],
                &[0x4000],
                IndexSpace {
                    base: [0; 5],
                    grid: [1, 8, 1, 1, 1],
                    box_size: [1, 1, 1, 1, 1],
                    first_tpc: 0,
                },
                Cache::Prefetch,
            )
            .unwrap(),
        ),
        after: vec![7],
    });
    assert!(Dag::new(&chained, &[data()], commands(), &[(code(), &k)], &pool()).is_ok());
}

#[test]
fn reject_holes_conflicts_omitted_edges_mismatches_and_races() {
    let k = kernel(&[0; 32]);
    let mid1 = matrix(2);
    let mid2 = matrix(3);
    let b1 = Bf16Matrix::new(matrix(0).address(), 64 * 128 * 2, 128);
    let slice_prod = |off: u64, after: Vec<usize>| Node {
        op: Operation::Gemm(
            Gemm::bf16(
                1,
                64,
                128,
                Bf16Matrix::new(matrix(4).address(), 128, 64),
                b1,
                Bf16Matrix::new(mid1.address() + off, 256, 128),
            )
            .unwrap(),
        ),
        after,
    };
    let packed_tpc = |rows: u32, after: Vec<usize>| Node {
        op: Operation::Tpc(
            k.launch(
                &[data(), code()],
                code(),
                &[
                    Tensor::dense(mid1.subspan(0, u64::from(rows) * 256).unwrap(), &[128, rows])
                        .unwrap(),
                    Tensor::dense(mid2.subspan(0, u64::from(rows) * 256).unwrap(), &[128, rows])
                        .unwrap(),
                ],
                &[0x4000],
                IndexSpace {
                    base: [0; 5],
                    grid: [1, rows, 1, 1, 1],
                    box_size: [1, 1, 1, 1, 1],
                    first_tpc: 0,
                },
                Cache::Prefetch,
            )
            .unwrap(),
        ),
        after,
    };
    let check_err = |nodes: &[Node]| {
        assert!(matches!(
            Dag::new(nodes, &[data()], commands(), &[(code(), &k)], &pool()),
            Err(PacketError::Address)
        ));
    };

    // 1. Holes: middle gap, leading gap, trailing gap.
    check_err(&[
        slice_prod(0, vec![]),
        slice_prod(512, vec![]),
        packed_tpc(3, vec![0, 1]),
    ]);
    check_err(&[
        slice_prod(256, vec![]),
        slice_prod(512, vec![]),
        packed_tpc(3, vec![0, 1]),
    ]);
    check_err(&[
        slice_prod(0, vec![]),
        slice_prod(256, vec![]),
        packed_tpc(3, vec![0, 1]),
    ]);

    // 2. Conflicting / overlapping writers (2-byte overlap and full overwrite,
    //    both concurrent and explicitly ordered — single assignment holds).
    check_err(&[slice_prod(0, vec![]), slice_prod(254, vec![])]);
    check_err(&[slice_prod(0, vec![]), slice_prod(254, vec![0])]);
    check_err(&[slice_prod(0, vec![]), slice_prod(0, vec![0])]);

    // 3. Omitted dependency edges: producer before consumer AND after consumer.
    check_err(&[
        slice_prod(0, vec![]),
        slice_prod(256, vec![]),
        packed_tpc(2, vec![0]),
    ]);
    check_err(&[
        slice_prod(0, vec![]),
        packed_tpc(2, vec![0]),
        slice_prod(256, vec![]),
    ]);
    // Fan-out omitted edge.
    let sub_read = |base: Span, off: u64, after: Vec<usize>| Node {
        op: Operation::Gemm(
            Gemm::bf16(
                1,
                64,
                64,
                Bf16Matrix::new(base.address() + off, 128, 64),
                bf(1),
                Bf16Matrix::new(matrix(5).address(), 128, 64),
            )
            .unwrap(),
        ),
        after,
    };
    assert!(matches!(
        build(&[product(0, 1, 2, vec![]), sub_read(mid1, 0, vec![])]),
        Err(PacketError::Address)
    ));
    // Reader placed before un-edged writer (concurrent race).
    assert!(matches!(
        build(&[sub_read(mid1, 0, vec![]), product(0, 1, 2, vec![])]),
        Err(PacketError::Address)
    ));

    // 4. Out-of-order write / write-after-read against a prior reader.
    assert!(matches!(
        build(&[sub_read(mid1, 0, vec![]), product(0, 1, 2, vec![0])]),
        Err(PacketError::Address)
    ));

    // 5. Element-type mismatch in fan-in and fan-out (FP32 vs BF16, BF16 vs FP8).
    let fp32_slice = Node {
        op: Operation::Fp32(
            Fp32Gemm::new(
                1,
                64,
                64,
                BLayout::Kn,
                Bf16Matrix::new(matrix(4).address(), 128, 64),
                bf(1),
                Fp32Matrix::new(mid1.address() + 256, 256, 64),
            )
            .unwrap(),
        ),
        after: vec![],
    };
    check_err(&[
        slice_prod(0, vec![]),
        fp32_slice,
        packed_tpc(2, vec![0, 1]),
    ]);
    let fp32_full = Node {
        op: Operation::Fp32(
            Fp32Gemm::new(
                64,
                64,
                32,
                BLayout::Kn,
                bf(0),
                bf(1),
                Fp32Matrix::new(mid1.address(), 8192, 32),
            )
            .unwrap(),
        ),
        after: vec![],
    };
    assert!(matches!(
        build(&[fp32_full, sub_read(mid1, 0, vec![0])]),
        Err(PacketError::Address)
    ));
    // BF16 producer feeding FP8-143 subview consumer fails.
    let fp8_b = span(20 << 20, 2 << 20).address();
    let fp8_c = span(24 << 20, 2 << 20).address();
    let fp8_consumer = Node {
        op: Operation::Gemm(
            Gemm::new(
                1,
                Input::Fp8_143 {
                    bias_a: 7,
                    bias_b: 7,
                },
                mid1.address(),
                fp8_b,
                fp8_c,
            )
            .unwrap(),
        ),
        after: vec![0],
    };
    assert!(matches!(
        build(&[product(0, 1, 2, vec![]), fp8_consumer]),
        Err(PacketError::Address)
    ));

    // 6. Padded-stride mismatches: pitched producer -> dense subview,
    //    dense producer -> pitched subview, and pitched slice inside fan-in.
    let pitched_prod = Node {
        op: Operation::Gemm(
            Gemm::bf16(
                4,
                64,
                64,
                bf(0),
                bf(1),
                Bf16Matrix::new(mid1.address(), 4 * 128 * 2, 128),
            )
            .unwrap(),
        ),
        after: vec![],
    };
    assert!(matches!(
        build(&[pitched_prod, sub_read(mid1, 0, vec![0])]),
        Err(PacketError::Address)
    ));
    let pitched_sub_read = Node {
        op: Operation::Gemm(
            Gemm::bf16(
                2,
                64,
                64,
                Bf16Matrix::new(mid1.address(), 4 * 128 * 2, 128),
                bf(1),
                bf(5),
            )
            .unwrap(),
        ),
        after: vec![0],
    };
    assert!(matches!(
        build(&[product(0, 1, 2, vec![]), pitched_sub_read]),
        Err(PacketError::Address)
    ));
    let pitched_fanin_slice = Node {
        op: Operation::Gemm(
            Gemm::bf16(
                2,
                64,
                64,
                bf(0),
                bf(1),
                Bf16Matrix::new(mid1.address() + 256, 3 * 128 * 2, 192),
            )
            .unwrap(),
        ),
        after: vec![],
    };
    check_err(&[
        slice_prod(0, vec![]),
        pitched_fanin_slice,
        packed_tpc(3, vec![0, 1]),
    ]);
}

#[test]
fn lookup_code_requires_a_different_context() {
    // Offline full bundle with GET_LUT_ENTRY_AND_INTERVAL_START.
    let text = [(0x2fu128 << 45).to_le_bytes(), [0; 16]].concat();
    let mut spec = BF16_ADD;
    spec.text_sha384 = sha384(&text);
    let lookup = spec.authenticate(Kernel::binary(&text).unwrap()).unwrap();
    assert!(lookup.needs_h6());
    assert!(matches!(
        Dag::new(
            &chain(1),
            &[data()],
            commands(),
            &[(code(), &lookup)],
            &pool()
        ),
        Err(PacketError::Sync)
    ));
}

#[test]
fn verified_h6_admits_mixed_dag_and_rejects_overlap_or_mismatch() {
    use crate::packets::h6::H6Plan;
    use crate::tpc::H6_BYTES;

    let text = [(0x2fu128 << 45).to_le_bytes(), [0; 16]].concat();
    let mut spec = BF16_ADD;
    spec.text_sha384 = sha384(&text);
    let lookup = spec.authenticate(Kernel::binary(&text).unwrap()).unwrap();
    assert!(lookup.needs_h6());

    let table = span(64 << 20, H6_BYTES);
    let wrong_table = span(68 << 20, H6_BYTES);
    let ids = std::array::from_fn(|i| i as u32 + 6);
    let plan = H6Plan::new(table, ids).unwrap();
    let one: Vec<u8> = [0xb8000u64, 0x9c000, 0x68000, 0]
        .into_iter()
        .flat_map(|off| (table.address() + off).to_le_bytes())
        .collect();
    let proof = plan.verify(&one.repeat(24)).unwrap();

    let launch = lookup
        .bind(
            &[data(), code()],
            code(),
            &[2, 3].map(|i| Tensor::dense(matrix(i), &[128, 32]).unwrap()),
            &[0x4000],
            IndexSpace {
                base: [0; 5],
                grid: [1, 32, 1, 1, 1],
                box_size: [1, 2, 1, 1, 1],
                first_tpc: 0,
            },
            Cache::Prefetch,
        )
        .unwrap();
    assert!(launch.needs_h6());

    let nodes = [
        product(0, 1, 2, vec![]),
        Node {
            op: Operation::Tpc(launch),
            after: vec![0],
        },
        product(3, 1, 4, vec![1]),
    ];
    let binding = KernelBinding::from_authenticated(code(), &lookup);

    // Without H6 proof -> rejected.
    assert!(matches!(
        Dag::new_with_h6(&nodes, &[data()], commands(), &[binding], &pool(), None),
        Err(PacketError::Sync)
    ));
    // With mismatched table VA -> rejected.
    assert!(matches!(
        Dag::new_with_h6(
            &nodes,
            &[data()],
            commands(),
            &[binding],
            &pool(),
            Some((&proof, wrong_table))
        ),
        Err(PacketError::Sync)
    ));
    // Overlapping H6 table and data buffer -> rejected.
    assert!(matches!(
        Dag::new_with_h6(
            &nodes,
            &[data(), table],
            commands(),
            &[binding],
            &pool(),
            Some((&proof, table))
        ),
        Err(PacketError::Address)
    ));
    // Valid verified H6 proof with disjoint table -> admitted!
    let dag = Dag::new_with_h6(
        &nodes,
        &[data()],
        commands(),
        &[binding],
        &pool(),
        Some((&proof, table)),
    )
    .unwrap();
    assert!(dag.needs_h6());
    assert_eq!(dag.counters(), [4, 24]);
    assert_eq!(dag.increments() as usize, Dag::page_count(&nodes).unwrap());
    assert_eq!(dag.image().0.bytes() as usize, Dag::page_count(&nodes).unwrap() * PAGE);
}
