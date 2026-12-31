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
    add_from(k, 2, dst, cache)
}
fn add_from(k: &Authenticated<'_>, src: usize, dst: usize, cache: Cache) -> Operation {
    Operation::Tpc(
        k.launch(
            &[data(), code()],
            code(),
            &[src, dst].map(|i| Tensor::dense(matrix(i), &[128, 32]).unwrap()),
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
    let grouped =
        |nodes: &[Node]| Dag::new_grouped(nodes, &[data()], commands(), &[(code(), &k)], &pool());
    let g = grouped(&nodes).unwrap();
    assert_eq!((g.counters(), g.increments()), ([2, 24], 8));
    // Both consumers still have their own relay and 24-worker fence.
    for (new, old) in [(2, 2), (4, 5)] {
        assert_eq!(&words(&g, new)[..108], &words(&d, old)[..108]);
        assert_eq!(words(&g, new + 1)[..2], qman_fence3());
    }
    assert_eq!(words(&g, 6)[..4], pool().signal(1).unwrap());
    let join = words(&g, 7);
    for i in [0, 190] {
        assert_eq!(join[i], 0x30fd40);
        assert_eq!(join[i + 4..i + 6], qman_fence3());
        assert_eq!(join[i + 6], 91);
    }
    nodes[0].after.pop();
    assert!(grouped(&nodes).is_err());
    assert!(make(&nodes).is_err());
    nodes[0].after.push(2);
    nodes[2].op = add(&k, 3, Cache::Resident);
    assert!(make(&nodes).is_err());
}

#[test]
fn grouping_obeys_control_edges_and_preserves_distinct_thresholds() {
    let grouped = |nodes: &[Node]| Dag::new_grouped(nodes, &[data()], commands(), &[], &pool());
    let nodes = [
        product(0, 1, 2, vec![]),
        product(0, 1, 3, vec![]),
        product(0, 1, 4, vec![0]),
        product(0, 1, 5, vec![2, 1, 0]),
    ];
    let d = grouped(&nodes).unwrap();
    assert_eq!((d.increments(), d.counters()), (6, [4, 0]));
    assert_eq!(words(&d, 2)[..4], pool().signal(0).unwrap());
    assert_eq!(words(&d, 4)[..4], pool().signal(0).unwrap());
    let join = words(&d, 5);
    for i in [0, 196] {
        assert_eq!([join[i], join[i + 6]], [0x8fe40, 0x4fe40]);
        assert_eq!(join[i + 12], 91);
    }
    // Independent sinks need only their normal four physical completions.
    let sinks = grouped(&nodes[..2]).unwrap();
    assert_eq!((sinks.increments(), sinks.counters()), (2, [0, 0]));
    let ccb = || Ccb::new(252, 256, 4).unwrap();
    assert!(sinks.enqueue(ccb(), 1, CG, [2, 24], 3).is_err());
    assert!(sinks.enqueue(ccb(), 1, CG, [4, 24], 2).is_err());
    sinks
        .enqueue(ccb(), 1, CG, [4, 24], 3)
        .unwrap()
        .finish()
        .unwrap();
    let chain = grouped(&chain(32)).unwrap();
    assert_eq!((chain.increments(), chain.counters()), (63, [62, 0]));
    for i in 1..32 {
        assert_eq!(words(&chain, i * 2)[0], (i as u32) << 18 | 0xfe40);
    }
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
    let first_job = match d.dispatches[0] {
        Dispatch::Three(_) => panic!("unexpected eDMA work in two-group fixture"),
        Dispatch::Single(job, _, _)
        | Dispatch::ExternalSignal(job)
        | Dispatch::ExternalWait(job) => job,
        Dispatch::Fused([(job, _, _), _])
        | Dispatch::Independent([(job, _, _), _])
        | Dispatch::Pipeline([(job, _, _), _])
        | Dispatch::Prefixed([(job, _, _), _])
        | Dispatch::Forward([(job, _, _), _]) => job,
    };
    let ccb = || Ccb::new(252, 256, 4).unwrap();
    let mut valid = d.enqueue(ccb(), 1, CG, [4, 24], 65).unwrap();
    assert!(valid.compute(1, CG, &[first_job]).is_err());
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
    used.compute(1, CG, &[first_job]).unwrap();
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
                    Tensor::dense(
                        mid1.subspan(0, u64::from(rows) * 256).unwrap(),
                        &[128, rows],
                    )
                    .unwrap(),
                    Tensor::dense(
                        mid2.subspan(0, u64::from(rows) * 256).unwrap(),
                        &[128, rows],
                    )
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
    check_err(&[slice_prod(0, vec![]), fp32_slice, packed_tpc(2, vec![0, 1])]);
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
    //    and pitched slice inside fan-in.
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
    // The dense producer stored every row and every gap of the view. The
    // same view needs its edge, and may not reach past the last row.
    assert!(build(&[product(0, 1, 2, vec![]), pitched_sub_read.clone()]).is_ok());
    let mut unordered = pitched_sub_read.clone();
    unordered.after.clear();
    assert!(matches!(
        build(&[product(0, 1, 2, vec![]), unordered]),
        Err(PacketError::Address)
    ));
    assert!(matches!(
        build(&[slice_prod(0, vec![]), pitched_sub_read]),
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

    let fast = |h6| {
        Dag::new_with_capabilities(
            &nodes,
            &[data()],
            commands(),
            &[binding],
            &pool(),
            h6,
            Signaling::Fused {
                table: None,
                depth: 0,
                policy: Fusion::FastSync,
            },
        )
    };
    assert!(matches!(fast(None), Err(PacketError::Sync)));
    assert!(matches!(
        fast(Some((&proof, wrong_table))),
        Err(PacketError::Sync)
    ));
    assert!(fast(Some((&proof, table))).unwrap().needs_h6());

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
    assert_eq!(
        dag.image().0.bytes() as usize,
        Dag::page_count(&nodes).unwrap() * PAGE
    );
}

#[test]
fn compact_train_256_bank_both_geometries_and_tpc_producer_fences() {
    use crate::tpc::U32_ROUTE;
    use g2cf_proto::mme_indirect::{
        CTRL_FLAG_COMPACT_BUCKETS, CTRL_FLAG_RESET_ON_DISPATCH_ECB, CTRL_FLAG_WAIT_VIRT_TPC_SOB,
        G2cfMmeCompactRun, G2cfMmeCompactSlot, MODE_BUCKET_V2,
    };

    // Offline placeholder for U32_ROUTE text pin.
    static ROUTE_TEXT: [u8; 32] = [0; 32];
    let mut spec = U32_ROUTE;
    spec.text_sha384 = sha384(&ROUTE_TEXT);
    let route_auth = spec
        .authenticate(Kernel::binary(&ROUTE_TEXT).unwrap())
        .unwrap();
    let route_binding = KernelBinding::from_authenticated(code(), &route_auth);

    // 2 GiB HBM arena above shared HBM (first 256 MiB window holds
    // private compact table + route buffers, followed by 256-matrix weight banks).
    let mut hbm = Arena::hbm(0x1001_6000_8000_0000, 2 << 30).unwrap();
    let compact_table = hbm.persistent(4096, 4096).unwrap();
    let route_src = hbm.persistent(1024, 128).unwrap();
    let route_buf = hbm.persistent(1024, 128).unwrap();
    let a1 = hbm.persistent(64 * 8 * 2048 * 2, 128).unwrap();
    let c1 = hbm.persistent(64 * 8 * 1024 * 2, 128).unwrap();
    let a2 = hbm.persistent(64 * 8 * 512 * 2, 128).unwrap();
    let c2 = hbm.persistent(64 * 8 * 2048 * 2, 128).unwrap();
    let stock_a = hbm.persistent(64 * 64 * 2, 128).unwrap();
    let stock_b = hbm.persistent(64 * 64 * 2, 128).unwrap();
    let stock_c = hbm.persistent(64 * 64 * 2, 128).unwrap();
    // 256-matrix banks: 2048x1024 BF16 (1 GiB) and 512x2048 BF16 (512 MiB).
    let b1 = hbm.persistent(256 * 2048 * 1024 * 2, 4096).unwrap();
    let b2 = hbm.persistent(256 * 512 * 2048 * 2, 4096).unwrap();
    let buffers = [
        route_src, route_buf, a1, c1, a2, c2, stock_a, stock_b, stock_c, b1, b2,
    ];

    let routes_64 = route_buf.subspan(0, 64 * 4).unwrap();
    let routes_64_b = route_buf.subspan(64 * 4, 64 * 4).unwrap();

    // 1. Validate 256-matrix strided bank for both 2048x1024 and 512x2048 (IDs 0, 64, 255 ok; 256 err).
    let train_up = CompactTrain::packed(
        2048,
        1024,
        8,
        64,
        &[(64, Input::Bf16)],
        a1,
        b1,
        256,
        c1,
        routes_64,
    )
    .unwrap();
    let train_down = CompactTrain::packed(
        512,
        2048,
        8,
        64,
        &[(64, Input::Bf16)],
        a2,
        b2,
        256,
        c2,
        routes_64_b,
    )
    .unwrap();
    for id in [0u16, 64, 255] {
        assert!(
            G2cfMmeCompactSlot {
                expert_id: id,
                m_rows: 8
            }
            .validate(&train_up.runs()[0])
            .is_ok()
        );
        assert!(
            G2cfMmeCompactSlot {
                expert_id: id,
                m_rows: 1
            }
            .validate(&train_down.runs()[0])
            .is_ok()
        );
    }
    assert!(
        G2cfMmeCompactSlot {
            expert_id: 256,
            m_rows: 8
        }
        .validate(&train_up.runs()[0])
        .is_err()
    );
    assert!(
        G2cfMmeCompactSlot {
            expert_id: 0,
            m_rows: 0
        }
        .validate(&train_up.runs()[0])
        .is_ok()
    );

    // 2. Single-dispatch TPC -> CompactMme fuses into ONE ALLOC_BARRIER_V2 with VIRTUAL_SOB_INDEX_TPC.
    let mut owned = buffers.to_vec();
    owned.push(code());
    let tpc_1 = route_auth
        .launch(
            &owned,
            code(),
            &[
                Tensor::dense(route_src.subspan(0, 256).unwrap(), &[64, 1]).unwrap(),
                Tensor::dense(routes_64, &[64, 1]).unwrap(),
            ],
            &[64, 255],
            IndexSpace {
                base: [0; 5],
                grid: [1, 1, 1, 1, 1],
                box_size: [1; 5],
                first_tpc: 0,
            },
            Cache::Prefetch,
        )
        .unwrap();
    let fused_nodes = [
        Node {
            op: Operation::Tpc(tpc_1),
            after: vec![],
        },
        Node {
            op: Operation::CompactMme(train_up.clone()),
            after: vec![0],
        },
    ];
    // Capability gating: offline Dag::new and None compact_table reject CompactMme.
    assert!(matches!(
        Dag::new(
            &fused_nodes,
            &buffers,
            commands(),
            &[(code(), &route_auth)],
            &pool()
        ),
        Err(PacketError::Sync)
    ));
    assert!(matches!(
        Dag::new_with_capabilities(
            &fused_nodes,
            &buffers,
            commands(),
            &[route_binding],
            &pool(),
            None,
            Signaling::PerNode,
        ),
        Err(PacketError::Sync)
    ));
    // Omitting the dependency edge from TPC route writer to CompactMme fails closed!
    let tpc_missing_dep = route_auth
        .launch(
            &owned,
            code(),
            &[
                Tensor::dense(route_src.subspan(0, 256).unwrap(), &[64, 1]).unwrap(),
                Tensor::dense(routes_64, &[64, 1]).unwrap(),
            ],
            &[64, 255],
            IndexSpace {
                base: [0; 5],
                grid: [1, 1, 1, 1, 1],
                box_size: [1; 5],
                first_tpc: 0,
            },
            Cache::Prefetch,
        )
        .unwrap();
    let missing_edge = [
        Node {
            op: Operation::Tpc(tpc_missing_dep),
            after: vec![],
        },
        Node {
            op: Operation::CompactMme(train_up.clone()),
            after: vec![],
        },
    ];
    assert!(matches!(
        Dag::new_with_capabilities(
            &missing_edge,
            &buffers,
            commands(),
            &[route_binding],
            &pool(),
            None,
            Signaling::Compact(compact_table),
        ),
        Err(PacketError::Address)
    ));

    // Valid fused TPC -> CompactMme DAG succeeds!
    let fused = Dag::new_with_capabilities(
        &fused_nodes,
        &buffers,
        commands(),
        &[route_binding],
        &pool(),
        None,
        Signaling::Compact(compact_table),
    )
    .unwrap();
    // A single routed dispatch resets its cursor on the final MME
    // signal. Fast synchronization must leave the entire program intact.
    let fast = Dag::new_with_capabilities(
        &fused_nodes,
        &buffers,
        commands(),
        &[route_binding],
        &pool(),
        None,
        Signaling::Fused {
            table: Some(compact_table),
            depth: 128,
            policy: Fusion::FastSync,
        },
    )
    .unwrap();
    assert_eq!(fast.image(), fused.image());
    assert!(fast.compact_plan().unwrap().resets_wd_seq);
    assert_eq!(fast.counters(), [2, 24]);
    assert!(fused.uses_compact_mme());
    assert_eq!(fused.counters(), [2, 24]);
    // 1 fused barrier + 1 TPC signal + 1 MME signal = 3 CG increments!
    assert_eq!(fused.increments(), 3);
    let plan = fused.compact_plan().unwrap();
    assert_eq!(plan.cfg.mode, MODE_BUCKET_V2);
    assert_eq!(
        plan.cfg.flags,
        CTRL_FLAG_COMPACT_BUCKETS | CTRL_FLAG_RESET_ON_DISPATCH_ECB | CTRL_FLAG_WAIT_VIRT_TPC_SOB
    );
    assert_eq!(plan.total_mme_wds, 64);
    assert_eq!(plan.compact_wds, 64);
    assert_eq!(plan.passthrough_wds, 0);
    assert!(plan.resets_wd_seq);
    assert!(plan.passthrough_zero_spans.is_empty());
    // Enqueues into CCB cleanly with target=29 (1 + 24 + 4) and so_set = 3<<23.
    let ccb = fused
        .enqueue(Ccb::new(0, 256, 4).unwrap(), 1, CG, [4, 24], 128)
        .unwrap();
    let ccb_words = ccb.finish().unwrap();
    assert!(ccb_words.contains(&(6 | (1 << 5) | (29 << 9) | (3 << 23) | (2 << 28))));

    // 3. Multi-projection + stock bypass in ONE publication:
    // TPC(128 words) -> CompactMme 2048x1024 + CompactMme 512x2048 + stock Gemm bypass!
    let tpc_128 = route_auth
        .launch(
            &owned,
            code(),
            &[
                Tensor::dense(route_src.subspan(0, 512).unwrap(), &[64, 2]).unwrap(),
                Tensor::dense(route_buf.subspan(0, 512).unwrap(), &[64, 2]).unwrap(),
            ],
            &[0, 255],
            IndexSpace {
                base: [0; 5],
                grid: [1, 2, 1, 1, 1],
                box_size: [1; 5],
                first_tpc: 0,
            },
            Cache::Prefetch,
        )
        .unwrap();
    let stock_gemm = Gemm::bf16(
        64,
        64,
        64,
        Bf16Matrix::new(stock_a.address(), stock_a.bytes(), 64),
        Bf16Matrix::new(stock_b.address(), stock_b.bytes(), 64),
        Bf16Matrix::new(stock_c.address(), stock_c.bytes(), 64),
    )
    .unwrap();
    let multi_nodes = [
        Node {
            op: Operation::Tpc(tpc_128),
            after: vec![],
        },
        Node {
            op: Operation::CompactMme(train_up.clone()),
            after: vec![0],
        },
        Node {
            op: Operation::CompactMme(train_down),
            after: vec![0, 1],
        },
        Node {
            op: Operation::Gemm(stock_gemm),
            after: vec![2],
        },
    ];
    let multi = Dag::new_with_capabilities(
        &multi_nodes,
        &buffers,
        commands(),
        &[route_binding],
        &pool(),
        None,
        Signaling::Compact(compact_table),
    )
    .unwrap();
    let mplan = multi.compact_plan().unwrap();
    assert_eq!(mplan.total_mme_wds, 129);
    assert_eq!(mplan.compact_wds, 128);
    assert_eq!(mplan.passthrough_wds, 1);
    assert!(!mplan.resets_wd_seq);
    assert_eq!(
        mplan.cfg.flags,
        CTRL_FLAG_COMPACT_BUCKETS | CTRL_FLAG_WAIT_VIRT_TPC_SOB
    );
    assert_eq!(mplan.cfg.table_entries, 3);
    assert_eq!(mplan.passthrough_zero_spans.len(), 1);
    assert_eq!(
        mplan.passthrough_zero_spans[0],
        route_buf.subspan(128 * 4, 4).unwrap()
    );
    let r2 = G2cfMmeCompactRun::from_le_bytes(&mplan.table_bytes[128..192]).unwrap();
    assert_eq!(r2, G2cfMmeCompactRun::passthrough(129));
    // Verify page_count upper bound covers the actual encoded image size.
    assert!(multi.image().0.bytes() <= (Dag::page_count(&multi_nodes).unwrap() * PAGE) as u64);

    // 4. Unpairable TPC -> stock MME -> CompactMme (no TPC barrier before Compact) fails closed!
    let tpc_unpairable = route_auth
        .launch(
            &owned,
            code(),
            &[
                Tensor::dense(route_src.subspan(0, 256).unwrap(), &[64, 1]).unwrap(),
                Tensor::dense(routes_64, &[64, 1]).unwrap(),
            ],
            &[0, 255],
            IndexSpace {
                base: [0; 5],
                grid: [1, 1, 1, 1, 1],
                box_size: [1; 5],
                first_tpc: 0,
            },
            Cache::Prefetch,
        )
        .unwrap();
    let unpairable = [
        Node {
            op: Operation::Tpc(tpc_unpairable),
            after: vec![],
        },
        Node {
            op: Operation::Gemm(stock_gemm),
            after: vec![0],
        },
        Node {
            op: Operation::CompactMme(train_up),
            after: vec![1],
        },
    ];
    assert!(matches!(
        Dag::new_with_capabilities(
            &unpairable,
            &buffers,
            commands(),
            &[route_binding],
            &pool(),
            None,
            Signaling::Compact(compact_table),
        ),
        Err(PacketError::Sync)
    ));
}

#[test]
fn reduction_is_one_dispatch_with_two_ordered_wds_and_one_store() {
    let a = span(16 << 20, 8192);
    let b = span(18 << 20, 16 << 20);
    let c = span(35 << 20, 4096);
    let g = Gemm::contiguous(
        1,
        4096,
        2048,
        Input::Bf16,
        a.address(),
        b.address(),
        c.address(),
    )
    .unwrap();
    let r = PairedReduction::bf16(g).unwrap();
    let node = || Node {
        op: Operation::Reduction(r),
        after: vec![],
    };
    let buffers = [a, b, c];
    let build =
        |nodes: &[Node], bufs: &[Span]| Dag::new_grouped(nodes, bufs, commands(), &[], &pool());
    assert!(build(&[node()], &[a, b]).is_err());
    assert!(build(&[node(), node()], &buffers).is_err());
    let d = build(&[node()], &buffers).unwrap();
    assert_eq!(
        (d.increments(), d.stock_mme_wds(), d.counters()),
        (1, 2, [0, 0])
    );
    let [Dispatch::Single(job, 1, 1)] = d.dispatches.as_slice() else {
        panic!()
    };
    let w = words(&d, 0);
    assert_eq!(job.completions, 4);
    assert_eq!(job.context, Some(BASE + 4 * 736));
    assert_eq!(job.ecb, BASE as u32 + 3072);
    assert_eq!(
        &w[736..754],
        &[
            CMD_COMMIT, 1, 0, 0, 0, 0, 0, 0, 0, CMD_COMMIT, 0x101, 0, 0, 0, 0, 0, 0, 0
        ]
    );
    assert_eq!(&w[770..774], &[0x4853, 0, 0x32, 0x812]);
    for engine in 0..2 {
        let list = 832 + engine * 64;
        let pair = r.descriptors(engine as u32).unwrap();
        for (i, desc) in pair.iter().enumerate() {
            let start = (2 * engine + i) * 184;
            assert_eq!(w[list + 2 + 2 * i], start as u32 * 4);
            assert_eq!(w[list + 1 + 2 * i] >> 16 & 0x1fff, 736);
            assert_eq!(&w[start..start + 184], mme_program(desc.words()).unwrap());
        }
    }
    let d = Dag::new(&[node()], &buffers, commands(), &[], &pool()).unwrap();
    assert_eq!((d.increments(), d.counters()), (2, [2, 0]));
    assert!(Train::reduction(span(0, 3839), r, &[vec![], vec![]]).is_err());
    assert!(Train::reduction(commands(), r, &[vec![0; 6], vec![]]).is_err());
    let gated = Train::reduction(commands(), r, &[vec![0; 6 * 64], vec![0; 6 * 64]]).unwrap();
    assert_eq!(gated.image.len().div_ceil(PAGE), 2);
}

#[test]
fn compact_table_tracks_contiguous_stock_positions_across_tpc_work() {
    use g2cf_proto::mme_indirect::{COMPACT_RUN_BYTES, G2cfMmeCompactRun};
    let k = kernel(&[0; 32]);
    let binding = KernelBinding::from_authenticated(code(), &k);
    let table = span(10 << 20, PAGE as u64);
    let routes = matrix(32);
    let build = |nodes: &[Node], table| {
        Dag::new_with_capabilities(
            nodes,
            &[data()],
            commands(),
            &[binding],
            &pool(),
            None,
            Signaling::Compact(table),
        )
    };
    let make = |slots: u32| {
        let mut nodes = Vec::new();
        for i in 0..66 {
            if i == 33 {
                nodes.push(Node {
                    op: add(&k, 6, Cache::Prefetch),
                    after: vec![],
                });
            }
            if i % 2 == 0 {
                nodes.push(product(0, 1, 100 + i, vec![]));
            } else {
                let dst = Fp32Matrix::new(matrix(100 + i).address(), 16384, 64);
                nodes.push(Node {
                    op: Operation::Fp32(
                        Fp32Gemm::new(64, 64, 64, BLayout::Kn, bf(0), bf(1), dst).unwrap(),
                    ),
                    after: vec![],
                });
            }
        }
        // Identical routed runs stay distinct, even when the surrounding
        // stock intervals would otherwise fill more than one table page.
        let runs = (1..=slots)
            .map(|end| (end, Input::Bf16))
            .collect::<Vec<_>>();
        let bytes = u64::from(slots) * 128;
        let train = CompactTrain::packed(
            64,
            64,
            1,
            slots,
            &runs,
            matrix(7).subspan(0, bytes).unwrap(),
            matrix(8),
            1,
            matrix(9).subspan(0, bytes).unwrap(),
            routes.subspan(66 * 4, u64::from(slots) * 4).unwrap(),
        )
        .unwrap();
        nodes.push(Node {
            op: Operation::CompactMme(train),
            after: vec![],
        });
        nodes.extend([product(0, 1, 10, vec![]), product(0, 1, 11, vec![])]);
        nodes
    };
    let small = build(&make(1), table).unwrap();
    assert_eq!(small.compact_plan().unwrap().cfg.table_entries, 3);
    assert_eq!(small.stock_mme_wds(), 68);
    let mut nodes = make(62);
    let d = build(&nodes, table).unwrap();
    let p = d.compact_plan().unwrap();
    assert_eq!((p.cfg.table_entries, p.table_span.bytes()), (64, 4096));
    assert_eq!(
        (p.total_mme_wds, p.passthrough_wds, p.compact_wds),
        (130, 68, 62)
    );
    assert_eq!(d.stock_mme_wds(), 68);
    assert_eq!(
        p.passthrough_zero_spans,
        [
            routes.subspan(0, 66 * 4).unwrap(),
            routes.subspan(128 * 4, 8).unwrap()
        ]
    );
    let runs = p
        .table_bytes
        .chunks_exact(COMPACT_RUN_BYTES)
        .map(|b| G2cfMmeCompactRun::from_le_bytes(b).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(runs[0], G2cfMmeCompactRun::passthrough(66));
    assert_eq!(runs[63], G2cfMmeCompactRun::passthrough(130));
    for (i, r) in runs[1..63].iter().enumerate() {
        assert_eq!((r.flags, r.end), (0, 67 + i as u32));
    }
    // Table capacity and live completion depth are independent limits.
    assert_eq!(d.increments(), 140);
    assert!(matches!(
        d.enqueue(Ccb::new(0, 256, 4).unwrap(), 1, CG, [4, 24], 128),
        Err(PacketError::Completion)
    ));
    assert!(matches!(build(&make(63), table), Err(PacketError::Length)));
    // The coalesced trailing stock interval is the first record on page two.
    let wider = build(&make(63), span(10 << 20, 2 * PAGE as u64)).unwrap();
    let plan = wider.compact_plan().unwrap();
    assert_eq!(plan.cfg.table_entries, 65);
    assert_eq!(plan.table_span.bytes(), 4096 + 64);
    assert_eq!(
        G2cfMmeCompactRun::from_le_bytes(&plan.table_bytes[PAGE..]).unwrap(),
        G2cfMmeCompactRun::passthrough(131)
    );
    assert_eq!(
        plan.passthrough_zero_spans[1],
        routes.subspan(129 * 4, 8).unwrap()
    );
    assert!(matches!(
        build(&nodes, table.subspan(0, 4095).unwrap()),
        Err(PacketError::Length)
    ));
    // A write wholly inside the merged bypass range must still be refused.
    nodes[0].op = Operation::Gemm(
        Gemm::contiguous(
            1,
            64,
            64,
            Input::Bf16,
            matrix(0).address(),
            matrix(1).address(),
            routes.address() + 64,
        )
        .unwrap(),
    );
    assert!(matches!(build(&nodes, table), Err(PacketError::Address)));
}

#[test]
fn partial_route_writers_share_a_descriptor_base_but_keep_exact_edges() {
    use crate::tpc::{KernelSpec, Operand, U32Slice};
    static TEXT: [u8; 32] = [0; 32];
    let slice = U32Slice {
        output: 0,
        offset_scalar: 0,
        words: 16,
    };
    let auth = KernelSpec {
        text_sha384: sha384(&TEXT),
        operands: &[Operand::Output(Element::U32)],
        scalar_words: 1,
        validate: |_, _, _| Ok(()),
    }
    .authenticate_u32_slice(Kernel::binary(&TEXT).unwrap(), slice)
    .unwrap();
    // Reserve an aligned prefix so either one or two bypass words fit.
    let routes = matrix(32).subspan(128, 1024).unwrap();
    let writer = |word: u64| {
        let (dst, off) = slice
            .descriptor(routes, routes.subspan(word * 4, 64).unwrap())
            .unwrap();
        Node {
            op: Operation::Tpc(
                auth.launch(
                    &[data(), code()],
                    code(),
                    &[dst],
                    &[off],
                    IndexSpace {
                        base: [0; 5],
                        grid: [1; 5],
                        box_size: [1; 5],
                        first_tpc: 0,
                    },
                    Cache::Prefetch,
                )
                .unwrap(),
            ),
            after: vec![],
        }
    };
    let train = |i: usize, parent| Node {
        op: Operation::CompactMme(
            CompactTrain::packed(
                64,
                64,
                1,
                8,
                &[(8, Input::Bf16)],
                matrix(7).subspan(0, 1024).unwrap(),
                matrix(8),
                1,
                matrix(9 + i).subspan(0, 1024).unwrap(),
                routes.subspan(4 + i as u64 * 32, 32).unwrap(),
            )
            .unwrap(),
        ),
        after: vec![parent],
    };
    let build = |nodes: &[Node], buffers: &[Span]| {
        Dag::new_with_capabilities(
            nodes,
            buffers,
            commands(),
            &[KernelBinding::from_authenticated(code(), &auth)],
            &pool(),
            None,
            Signaling::Compact(span(10 << 20, 4096)),
        )
    };
    let mut nodes = [
        product(0, 1, 2, vec![]),
        writer(1),
        train(0, 1),
        train(1, 1),
        writer(17),
        train(2, 4),
        train(3, 4),
    ];
    let linked = Dag::with_data_dependencies(
        vec![
            product(0, 1, 2, vec![]),
            writer(1),
            train(0, 1),
            train(1, 1),
            writer(17),
            train(2, 4),
            train(3, 4),
        ]
        .into_iter()
        .map(|mut node| {
            node.after.clear();
            node
        })
        .collect(),
        &[data()],
    )
    .unwrap();
    for (old, new) in nodes.iter().zip(&linked) {
        assert_eq!(old.after, new.after);
    }
    let dag = build(&nodes, &[data()]).unwrap();
    assert_eq!(build(&linked, &[data()]).unwrap().image(), dag.image());
    assert_eq!(
        dag.dispatches
            .iter()
            .filter(|d| matches!(d, Dispatch::Fused(_)))
            .count(),
        2
    );
    assert_eq!(
        dag.compact_plan().unwrap().passthrough_zero_spans,
        [routes.subspan(0, 4).unwrap()]
    );
    // Two independent producers feed a fused writer. Keep the dependent
    // second train, both virtual waits and a terminal stock signal.
    let table = span(10 << 20, 4096);
    let grouped = |nodes: &[Node]| {
        Dag::new_with_capabilities(
            nodes,
            &[data()],
            commands(),
            &[KernelBinding::from_authenticated(code(), &auth)],
            &pool(),
            None,
            Signaling::CompactGrouped(table),
        )
    };
    let mut mixed = [
        product(0, 1, 2, vec![]),
        product(0, 1, 3, vec![]),
        writer(1),
        train(0, 2),
        train(1, 2),
        writer(17),
        train(2, 5),
        train(3, 5),
        product(2, 3, 4, vec![0, 1, 4, 7]),
    ];
    mixed[2].after = vec![0, 1];
    mixed[5].after = vec![4];
    let baseline = build(&mixed, &[data()]).unwrap();
    let optimized = grouped(&mixed).unwrap();
    let planned = Dag::new_with_capabilities(
        &mixed,
        &[data()],
        commands(),
        &[KernelBinding::from_authenticated(code(), &auth)],
        &pool(),
        None,
        Signaling::Fused {
            table: Some(table),
            depth: 5,
            policy: Fusion::Planned,
        },
    )
    .unwrap();
    let report = planned.schedule_report().unwrap();
    assert!(report.order().eq(0..mixed.len()));
    assert_eq!(
        report.blocked_chains,
        [(2, ChainBlock::Publication), (5, ChainBlock::Publication)]
    );
    assert_eq!(
        report
            .groups
            .iter()
            .filter(|g| g.kind == WorkKind::Publication)
            .map(|g| g.nodes.as_slice())
            .collect::<Vec<_>>(),
        [&[2, 3], &[5, 6]]
    );
    assert_eq!(planned.image(), optimized.image());
    assert!(planned.windows.len() >= 3);
    assert_eq!(baseline.increments(), optimized.increments() + 1);
    assert_eq!(optimized.counters(), [12, 48]);
    let before = baseline.compact_plan().unwrap();
    let after = optimized.compact_plan().unwrap();
    assert_eq!(before.table_bytes, after.table_bytes);
    assert_eq!(before.passthrough_zero_spans, after.passthrough_zero_spans);
    assert_eq!(after.total_mme_wds, 35);
    assert_eq!(
        optimized
            .dispatches
            .iter()
            .filter(|d| matches!(d, Dispatch::Fused(_)))
            .count(),
        2
    );
    assert_eq!(
        words(&optimized, optimized.image.len() / PAGE - 1)[..4],
        pool().signal(0).unwrap()
    );
    assert!(optimized.marked(span(8 << 20, 4096)).is_ok());
    // Tiny depth forces cuts at every boundary. The writer relay,
    // fused work and both signals always occupy four credits together.
    let plan = |nodes: &[Node], depth, pair_relays| {
        Dag::new_with_capabilities(
            nodes,
            &[data()],
            commands(),
            &[KernelBinding::from_authenticated(code(), &auth)],
            &pool(),
            None,
            Signaling::CompactWindowed(table, WindowPolicy { depth, pair_relays }),
        )
    };
    let windowed = |nodes: &[Node], depth| plan(nodes, depth, false);
    let mut serial_tpc = [
        writer(100),
        writer(116),
        writer(1),
        train(0, 2),
        train(1, 2),
    ];
    serial_tpc[1].after = vec![0];
    serial_tpc[2].after = vec![1];
    let separate = windowed(&serial_tpc, 128).unwrap();
    let paired = plan(&serial_tpc, 128, true).unwrap();
    assert_eq!(paired.image(), separate.image());
    assert_eq!(paired.counters(), separate.counters());
    assert_eq!((paired.increments(), separate.increments()), (9, 11));
    let jobs = |d: &Dag| {
        d.dispatches
            .iter()
            .flat_map(|dispatch| match *dispatch {
                Dispatch::Three(_) => panic!("unexpected eDMA work in two-group fixture"),
                Dispatch::Single(job, _, _)
                | Dispatch::ExternalSignal(job)
                | Dispatch::ExternalWait(job) => vec![job.ecb],
                Dispatch::Fused(pair)
                | Dispatch::Independent(pair)
                | Dispatch::Pipeline(pair)
                | Dispatch::Prefixed(pair)
                | Dispatch::Forward(pair) => pair.map(|(j, _, _)| j.ecb).to_vec(),
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(jobs(&paired), jobs(&separate));
    check_worker_lists(&paired);
    check_worker_lists(&windowed(&serial_tpc, 5).unwrap());
    let encoded = paired
        .enqueue(Ccb::new(0, 256, 4).unwrap(), 1, CG, [4, 24], 128)
        .unwrap()
        .finish()
        .unwrap();
    let dual = 6 | (1 << 5) | (29 << 9) | (2 << 28);
    assert_eq!(encoded.iter().filter(|&&v| v == dual).count(), 2);
    assert_eq!(
        encoded.iter().filter(|&&v| v == dual | (3 << 23)).count(),
        1
    );
    let narrow = plan(&serial_tpc, 5, true).unwrap();
    assert_eq!(
        narrow.windows.iter().map(|w| w.end).collect::<Vec<_>>(),
        [4, 8, 10]
    );
    // An older threshold cannot stand in for the adjacent signal.
    serial_tpc[2].after = vec![0];
    serial_tpc[4].after = vec![1, 2]; // Keep the second signal live for a later consumer.
    assert_eq!(plan(&serial_tpc, 128, true).unwrap().increments(), 10);
    assert_eq!(
        plan(&mixed, 128, true).unwrap().increments(),
        optimized.increments()
    );
    let fast = |nodes, depth| {
        Dag::new_with_capabilities(
            nodes,
            &[data()],
            commands(),
            &[KernelBinding::from_authenticated(code(), &auth)],
            &pool(),
            None,
            Signaling::Fused {
                table: Some(table),
                depth,
                policy: Fusion::FastSync,
            },
        )
    };
    let hardware = fast(&mixed, 5).unwrap();
    fast_sync::check_publication_windows(&hardware, &optimized);
    assert!(matches!(fast(&mixed, 4), Err(PacketError::Completion)));
    let split = windowed(&mixed, 5).unwrap();
    assert_eq!(split.image(), optimized.image());
    assert_eq!(split.compact_plan().unwrap().table_bytes, after.table_bytes);
    assert_eq!(
        split
            .windows
            .iter()
            .map(|w| (w.end, w.counters, w.stock, w.routed))
            .collect::<Vec<_>>(),
        [
            (3, [2, 0], 2, 0),
            (7, [4, 24], 2, 8),
            (9, [6, 24], 2, 16),
            (13, [8, 48], 2, 24),
            (17, [12, 48], 3, 32)
        ]
    );
    assert!(matches!(windowed(&mixed, 4), Err(PacketError::Completion)));
    assert!(windowed(&mixed, 0).is_err());
    assert!(windowed(&mixed, 18).unwrap().windows.is_empty());
    let marked = split.marked(span(8 << 20, 4096)).unwrap();
    assert_eq!(marked.windows, split.windows);
    for d in [&split, &marked] {
        let ccb = || Ccb::new(0, 256, 4).unwrap();
        assert!(d.enqueue(ccb(), 1, CG, [4, 24], 5).is_err());
        assert!(d.window_ccbs(ccb(), 1, CG, [4, 24], 4).is_err());
        assert!(d.window_ccbs(ccb(), 1, CG, [4, 23], 5).is_err());
        for quantum in [1, 4, 16, 64, 256] {
            for offset in (0..256).step_by(quantum.max(4) as usize) {
                let mut pi = (u32::MAX - 255) + offset;
                let windows = d
                    .window_ccbs(Ccb::new(pi, 256, quantum).unwrap(), 1, CG, [4, 24], 5)
                    .unwrap();
                let mut start = 0;
                for (ccb, w) in windows.into_iter().zip(&d.windows) {
                    let actual = ccb.finish().unwrap();
                    let expected = Dag::encode(
                        &d.dispatches[start..w.end as usize],
                        Ccb::new(pi, 256, quantum).unwrap(),
                        1,
                        CG,
                        [4, 24],
                        5,
                    )
                    .unwrap()
                    .finish()
                    .unwrap();
                    assert_eq!(actual, expected);
                    pi = pi.wrapping_add(4 * actual.len() as u32);
                    start = w.end as usize;
                }
            }
        }
    }
    mixed[1].after.push(0);
    let serial = grouped(&mixed).unwrap();
    assert_eq!(serial.image(), build(&mixed, &[data()]).unwrap().image());
    mixed[7].after.clear();
    assert!(matches!(grouped(&mixed), Err(PacketError::Address)));

    nodes[6].after.clear();
    assert!(matches!(
        build(&nodes, &[data()]),
        Err(PacketError::Address)
    ));
    // The last word of the first writer cannot be overwritten.
    assert!(matches!(
        build(&[writer(1), writer(16)], &[data()]),
        Err(PacketError::Address)
    ));
    // A subrange containing the exact write still lacks the descriptor prefix.
    assert!(matches!(
        build(&[writer(1)], &[routes.subspan(4, 64).unwrap()]),
        Err(PacketError::Address)
    ));
    // A writer touching the stock zero word is invalid even outside the trains.
    assert!(matches!(
        build(
            &[product(0, 1, 2, vec![]), writer(0), train(0, 1)],
            &[data()]
        ),
        Err(PacketError::Address)
    ));
}

// Three broadcast TPC jobs and two dual-rank MME trains.
// Static signals and relays consume no trace space.
fn check_worker_lists(original: &Dag) {
    worker_trace::check_streams(original, 3 * 24 + 2 * 2);
    let scratch = span(8 << 20, 8 * 4096);
    assert_eq!(original.worker_pages(), 8);
    assert!(original.worker_markers(span(8 << 20, 7 * 4096)).is_err());
    assert!(original.worker_markers(span(0, 8 * 4096)).is_err());
    let (marked, slots) = original.worker_markers(scratch).unwrap();
    assert_eq!(marked.windows, original.windows);
    assert_eq!(marked.counters(), original.counters());
    assert_eq!(marked.increments(), original.increments());
    assert_eq!(slots.len(), 3 * 24 + 2 * 2);
    let mut next = 0;
    for slot in slots {
        assert_eq!(slot.offset, next);
        let workers = slot.group.engines() as usize;
        let base = slot.offset - slot.rank as usize * 256;
        let programs = base + workers * 256;
        let job = match marked.dispatches[slot.dispatch] {
            Dispatch::Three(_) => panic!("unexpected eDMA work in two-group fixture"),
            Dispatch::Single(j, ..)
            | Dispatch::ExternalSignal(j)
            | Dispatch::ExternalWait(j) => j,
            Dispatch::Fused(pair)
            | Dispatch::Independent(pair)
            | Dispatch::Pipeline(pair)
            | Dispatch::Prefixed(pair)
            | Dispatch::Forward(pair) => {
                pair.iter().find(|(j, ..)| j.group == slot.group).unwrap().0
            }
        };
        assert!(job.context.is_some());
        let ecb = job.ecb as usize - scratch.address() as u32 as usize;
        let end = base + if workers == 24 { 8192 } else { 4096 };
        let words: Vec<_> = marked.image[ecb + 256..end]
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        for i in 0..2 {
            let packet = programs + slot.rank as usize * 32 + i * 16;
            let rel = (scratch.address() + packet as u64 - job.program) as u32;
            let addr = scratch.address() + slot.offset as u64 + i as u64 * 128;
            let expected = engine::qman_timestamp(addr, i == 1).unwrap();
            assert_eq!(
                marked.image[packet..packet + 16],
                expected.map(u32::to_le_bytes).as_flattened()[..]
            );
            let desc = 0x2010_0005 | (slot.rank << 8);
            assert_eq!(words.windows(2).filter(|w| *w == [desc, rel]).count(), 1);
            assert!(words.chunks_exact(64).all(|c| c[63] != desc));
        }
        next = if slot.rank + 1 == workers as u32 {
            end
        } else {
            next + 256
        };
    }
    assert_eq!(next, marked.image.len());
}

fn triples(k: &Authenticated<'_>, n: usize) -> Vec<Node> {
    let mut nodes = Vec::new();
    for i in 0..n {
        let x = 2 + 3 * i;
        let cache = if i == 0 {
            Cache::Prefetch
        } else {
            Cache::Resident
        };
        // All chains share A and B. Only read-only aliases are legal.
        nodes.extend([
            product(0, 1, x, vec![]),
            Node {
                op: add_from(k, x, x + 1, cache),
                after: vec![3 * i],
            },
            product(x + 1, 1, x + 2, vec![3 * i + 1]),
        ]);
    }
    nodes
}

#[test]
fn stock_chain_batch_preserves_each_barrier_and_both_waits_across_wrap() {
    let k = kernel(&[0; 32]);
    for count in [1, 2, 8, Dag::MAX_CHAINS] {
        let nodes = triples(&k, count);
        let storage = span(0, count as u64 * MmeTpcMme::COMMAND_BYTES);
        let dag =
            Dag::new_chains(&nodes, &[data()], storage, &[(code(), &k)], &pool(), count).unwrap();
        assert_eq!(dag.image().0, storage);
        assert_eq!(dag.increments(), count as u32);
        assert_eq!(dag.stock_mme_wds(), 2 * count as u32);
        assert_eq!(dag.counters(), [0, 0]);
        assert!(dag.windows.is_empty());
        let mut single = Vec::new();
        for (i, triple) in nodes.chunks_exact(3).enumerate() {
            let (Operation::Gemm(a), Operation::Tpc(tpc), Operation::Gemm(b)) =
                (&triple[0].op, &triple[1].op, &triple[2].op)
            else {
                unreachable!()
            };
            let step = MmeTpcMme::COMMAND_BYTES;
            let cmd = storage.subspan(i as u64 * step, step).unwrap();
            let chain = MmeTpcMme::new(&[data(), code(), storage], cmd, a, tpc, b).unwrap();
            assert_eq!(&dag.image().1[i * 8192..][..8192], chain.image().1);
            let mme = words(&dag, 2 * i);
            let t = words(&dag, 2 * i + 1);
            assert_eq!(mme[CONTEXT / 4 + 10], 0x0100_0101);
            assert_eq!(mme[CONTEXT / 4 + 11], 32);
            assert_eq!(t[CONTEXT / 4 + 15], 0x0002_0100);
            assert_eq!(t[CONTEXT / 4 + 17], 1 << 16);
            single.push(chain);
        }
        for pi in (0..256).step_by(4).map(|off| u32::MAX - 255 + off) {
            let mut expected = Vec::new();
            for chain in &single {
                let pos = pi.wrapping_add(4 * expected.len() as u32);
                let mut c = Ccb::new(pos, 256, 4).unwrap();
                chain.enqueue(&mut c, 1, CG, [4, 24]).unwrap();
                expected.extend(c.finish().unwrap());
            }
            let mut ccb = dag
                .enqueue(
                    Ccb::new(pi, 256, 4).unwrap(),
                    1,
                    CG,
                    [4, 24],
                    count as u32 + 1,
                )
                .unwrap();
            assert_eq!(ccb.compute(1, CG, &single[0].jobs), Err(PacketError::Sync));
            assert_eq!(ccb.finish().unwrap(), expected);
        }
        for (cg, counts, depth) in [
            (CG, [4, 24], count as u32),
            (CG, [4, 23], 128),
            (CG, [2, 24], 128),
            (
                Completion {
                    force_order_inc: 0,
                    ..CG
                },
                [4, 24],
                128,
            ),
        ] {
            assert!(matches!(
                dag.enqueue(Ccb::new(0, 256, 4).unwrap(), 1, cg, counts, depth),
                Err(PacketError::Completion)
            ));
        }
        let marked = dag.marked(span(1 << 20, 4096)).unwrap();
        assert_eq!(marked.increments(), dag.increments());
        let (queues, workers) = dag
            .worker_markers(span(1 << 20, count as u64 * 3 * 4096))
            .unwrap();
        assert_eq!(workers.len(), count * 26);
        assert_eq!(queues.increments(), dag.increments());
    }
}

#[test]
fn chain_batch_rejects_unverified_partial_and_cross_chain_aliases() {
    let k = kernel(&[0; 32]);
    let nodes = triples(&k, 2);
    let build = |nodes: &[Node], cmd, bindings: &[(Span, &Authenticated<'_>)]| {
        Dag::new_chains(nodes, &[data()], cmd, bindings, &pool(), Dag::MAX_CHAINS)
    };
    let bindings = [(code(), &k)];
    for sets in [0, 1, Dag::MAX_CHAINS + 1] {
        assert!(Dag::new_chains(&nodes, &[data()], commands(), &bindings, &pool(), sets).is_err());
    }
    let check = |n: &[Node]| build(n, commands(), &bindings);
    assert!(check(&[]).is_err());
    assert!(check(&nodes[..5]).is_err());
    assert!(check(&triples(&k, Dag::MAX_CHAINS + 1)).is_err());
    assert!(build(&nodes, span(0, 4 * 4096 - 1), &bindings).is_err());
    assert!(build(&nodes, data(), &bindings).is_err());
    assert!(build(&nodes, code(), &bindings).is_err());
    assert!(build(&nodes, commands(), &[]).is_err());
    let other = kernel(&[1; 32]);
    assert!(build(&nodes, commands(), &[(code(), &other)]).is_err());
    let mut v = triples(&k, 2);
    v[3].after.push(2);
    assert!(check(&v).is_err());
    v[3] = product(4, 1, 5, vec![]); // second A reads the first result
    assert!(check(&v).is_err());
    v[3] = product(0, 1, 5, vec![]);
    v[5] = product(6, 1, 4, vec![4]); // both results write the same span
    assert!(check(&v).is_err());
    let mut v = triples(&k, 2);
    v[1].op = add_from(&k, 2, 3, Cache::Resident);
    assert!(check(&v).is_err());
    v[1].op = add_from(&k, 2, 3, Cache::Prefetch);
    v[2].op = Operation::Gemm(Gemm::bf16(32, 64, 64, bf(3), bf(1), bf(4)).unwrap());
    // A general dense slice is valid, but a chain requires a full edge.
    assert!(Dag::new_grouped(&v, &[data()], commands(), &bindings, &pool()).is_ok());
    assert!(check(&v).is_err());
    v[2] = product(3, 1, 4, vec![1]);
    v[0] = product(7, 1, 2, vec![]); // a later chain overwrites a prior input
    assert!(check(&v).is_err());
}

#[test]
fn adjacent_chains_preserve_external_gates_fanout_and_topological_order() {
    let k = kernel(&[0; 32]);
    let mut nodes = vec![
        product(6, 1, 7, vec![4]), // consumer appears before both producers
        product(0, 1, 2, vec![]),
        Node {
            op: add_from(&k, 0, 3, Cache::Prefetch),
            after: vec![],
        },
        product(2, 3, 4, vec![1, 2]),
        product(5, 1, 6, vec![5]),
        Node {
            op: add_from(&k, 4, 5, Cache::Resident),
            after: vec![3],
        },
        product(6, 1, 8, vec![4]),
    ];
    let plan =
        |nodes: &[Node]| Dag::new_fused(nodes, &[data()], commands(), &[(code(), &k)], &pool());
    let graph = plan(&nodes).unwrap();
    assert_eq!(graph.fused_chains(), 1);
    assert_eq!(graph.stock_mme_wds(), 5);
    assert_eq!(graph.counters(), [4, 24]);
    assert_eq!(graph.increments(), 8);
    assert_eq!(graph.image().1.len(), 9 * PAGE);
    let mme = words(&graph, 4);
    let stride = 1472 + 2 * 24;
    for engine in 0..2 {
        let start = engine * stride / 4;
        let list = ECB / 4 + (engine + 1) * 64;
        assert_eq!(
            &mme[list + 1..list + 5],
            &[
                0x2310_fe15,
                (engine * stride) as u32,
                0x22e0_fe15,
                (engine * stride + 784) as u32
            ]
        );
        for (i, (sob, target)) in [(0, 2), (1, 24)].into_iter().enumerate() {
            let mon = pool()
                .monitor_plan(sob, 0, target, Group::Mme, None)
                .unwrap();
            let p = start + 6 * i;
            assert_eq!(mme[p..p + 4], pool().arm_message(&mon, engine));
            assert_eq!(mme[p + 4..p + 6], qman_fence3());
        }
        assert_eq!(mme[start + 12], 91);
        assert_eq!(mme[start + 12 + 184], 91);
    }
    assert_eq!(mme[CONTEXT / 4 + 11], 32);
    assert_eq!(words(&graph, 5)[CONTEXT / 4 + 17], 1 << 16);
    assert_eq!(words(&graph, 6)[..4], pool().signal(0).unwrap());
    for i in [7, 8] {
        assert_eq!(words(&graph, i)[0], (4 << 17) | 0xfe40);
    }
    // Dropping the only path from the second input producer is still invalid.
    nodes[3].after.pop();
    assert!(matches!(plan(&nodes), Err(PacketError::Address)));
    nodes[3].after.push(2);
    nodes[2].op = add_from(&k, 0, 3, Cache::Resident);
    assert!(matches!(plan(&nodes), Err(PacketError::Job)));
}

#[test]
fn ineligible_triples_match_grouped_commands_and_invalid_graphs_still_fail() {
    let k = kernel(&[0; 32]);
    let bindings = [(code(), &k)];
    let compile = |nodes: &[Node]| Dag::new_fused(nodes, &[data()], commands(), &bindings, &pool());
    let unchanged = |nodes: &[Node]| {
        let reference = Dag::new_grouped(nodes, &[data()], commands(), &bindings, &pool()).unwrap();
        let graph = compile(nodes).unwrap();
        assert_eq!(graph.fused_chains(), 0);
        assert_eq!(graph.image(), reference.image());
        assert_eq!(graph.counters(), reference.counters());
        for pi in [0, 248, 65532, u32::MAX - 3] {
            let ccb = |d: &Dag| {
                d.enqueue(Ccb::new(pi, 256, 4).unwrap(), 1, CG, [4, 24], 128)
                    .unwrap()
                    .finish()
                    .unwrap()
            };
            assert_eq!(ccb(&graph), ccb(&reference));
        }
    };
    for producer in 0..=1 {
        let mut nodes = triples(&k, 1);
        nodes.push(product(2 + producer, 1, 5, vec![producer]));
        unchanged(&nodes);
    }
    let mut nodes = triples(&k, 1);
    nodes[2].op = Operation::Gemm(Gemm::bf16(32, 64, 64, bf(3), bf(1), bf(4)).unwrap());
    unchanged(&nodes); // dense subview
    nodes[2] = product(0, 1, 4, vec![1]);
    unchanged(&nodes); // control-only edge
    nodes[2] = product(3, 1, 4, vec![0, 1]);
    unchanged(&nodes); // explicit second dependency
    nodes[2] = product(3, 1, 4, vec![1]);
    nodes.extend([
        product(0, 1, 5, vec![]),
        product(0, 1, 6, vec![]),
        product(0, 1, 7, vec![]),
    ]);
    nodes[0].after = vec![3, 4, 5];
    unchanged(&nodes); // exceeds the first program's prefix budget
    nodes[0].after = vec![1];
    assert!(matches!(compile(&nodes), Err(PacketError::Job)));
    nodes[0].after.clear();
    nodes[1].after.clear();
    assert!(matches!(compile(&nodes), Err(PacketError::Address)));
    nodes[1].after = vec![0];
    assert!(Dag::new_fused(&nodes, &[data()], commands(), &[], &pool()).is_err());
    assert!(Dag::new_fused(&nodes, &[data()], span(0, 4 * 4096), &bindings, &pool()).is_err());
}

#[test]
fn connected_chains_rearm_both_workers_and_preserve_the_full_drain() {
    let k = kernel(&[0; 32]);
    let n = Dag::MAX_CHAINS + 1;
    let mut nodes = triples(&k, n);
    for i in 1..n {
        nodes[3 * i] = product(3 * i + 1, 1, 3 * i + 2, vec![3 * i - 1]);
    }
    let graph = Dag::new_fused(&nodes, &[data()], commands(), &[(code(), &k)], &pool()).unwrap();
    assert_eq!(graph.fused_chains(), n);
    assert_eq!(graph.increments(), (2 * n - 1) as u32);
    assert_eq!(graph.counters(), [2 * (n as u32 - 1), 0]);
    assert_eq!(graph.stock_mme_wds(), 2 * n as u32);
    for i in 1..n {
        let mme = words(&graph, 3 * i);
        for engine in 0..2 {
            let offset = engine * (1472 + 24) / 4;
            assert_eq!(mme[offset], ((i as u32) << 18) | 0xfe40);
            assert_eq!(mme[offset + 4..offset + 6], qman_fence3());
            assert_eq!(mme[offset + 6], 91);
        }
    }
    let pi = u32::MAX - 3;
    let encode = |depth| graph.enqueue(Ccb::new(pi, 256, 4).unwrap(), 1, CG, [4, 24], depth);
    assert!(matches!(
        encode(graph.increments()),
        Err(PacketError::Completion)
    ));
    assert!(encode(graph.increments() + 1).unwrap().finish().is_ok());
    let (marked, workers) = graph
        .worker_markers(span(8 << 20, n as u64 * 3 * 4096))
        .unwrap();
    assert_eq!(workers.len(), n * 26);
    assert_eq!(marked.increments(), graph.increments());
    assert_eq!(
        graph.marked(span(8 << 20, 4096)).unwrap().increments(),
        graph.increments()
    );
}

#[test]
fn compact_windows_never_split_a_chain_or_consume_its_route_positions() {
    let k = kernel(&[0; 32]);
    let table = span(10 << 20, 4096);
    let mut nodes = triples(&k, 2);
    let routes = matrix(90);
    nodes.insert(
        3,
        Node {
            op: Operation::CompactMme(
                CompactTrain::packed(
                    64,
                    64,
                    1,
                    8,
                    &[(8, Input::Bf16)],
                    matrix(11).subspan(0, 1024).unwrap(),
                    matrix(12),
                    1,
                    matrix(13).subspan(0, 1024).unwrap(),
                    routes.subspan(8, 32).unwrap(),
                )
                .unwrap(),
            ),
            after: vec![2],
        },
    );
    nodes[4].after = vec![3];
    nodes[5].after = vec![4];
    nodes[6].after = vec![5];
    let build = |signaling| {
        Dag::new_with_capabilities(
            &nodes,
            &[data()],
            commands(),
            &[KernelBinding::from_authenticated(code(), &k)],
            &pool(),
            None,
            signaling,
        )
    };
    let baseline = build(Signaling::CompactGrouped(table)).unwrap();
    let plan = |depth| {
        build(Signaling::Fused {
            table: Some(table),
            depth,
            policy: Fusion::Chains,
        })
    };
    assert!(matches!(plan(2), Err(PacketError::Completion)));
    let fused = plan(3).unwrap();
    assert_eq!(fused.fused_chains(), 2);
    assert_eq!(fused.increments(), 6);
    assert_eq!(fused.counters(), [6, 0]);
    assert_eq!(
        fused.windows,
        [
            Window {
                edma: 0,
                edma_bank: 0,
                end: 2,
                stock: 2,
                routed: 0,
                counters: [2, 0]
            },
            Window {
                edma: 0,
                edma_bank: 0,
                end: 4,
                stock: 2,
                routed: 8,
                counters: [4, 0]
            },
            Window {
                edma: 0,
                edma_bank: 0,
                end: 6,
                stock: 4,
                routed: 8,
                counters: [6, 0]
            },
        ]
    );
    let original = baseline.compact_plan().unwrap();
    let optimized = fused.compact_plan().unwrap();
    assert_eq!(original.table_bytes, optimized.table_bytes);
    assert_eq!(
        original.passthrough_zero_spans,
        optimized.passthrough_zero_spans
    );
    assert_eq!(
        optimized.passthrough_zero_spans,
        [
            routes.subspan(0, 8).unwrap(),
            routes.subspan(40, 8).unwrap()
        ]
    );
    assert_eq!(
        fused
            .window_ccbs(Ccb::new(65532, 256, 4).unwrap(), 1, CG, [4, 24], 3)
            .unwrap()
            .len(),
        3
    );
    assert!(plan(7).unwrap().windows.is_empty());
}

mod split_worker_trace;
mod tpc_trains;
mod worker_trace;

mod independent;

mod planning;

mod branches;
mod capacity;
mod dense_f32;
mod fast_sync;
mod fp32_panels;
mod halves;
mod long_runs;
mod mixed_pipeline;
mod mixed_reuse;
mod parallel_gemms;
mod pipeline;
mod reduction_pipeline;
mod reused_contexts;
mod routed_pipeline;
mod short_programs;
mod stacks;
mod tiled_mixed;
mod wide;
mod wide_compact;

mod edma;
mod effects;
mod edma_pipeline;

mod exchange_nodes;

mod operations;

mod exchange_order;
mod dynamic_bases;
mod sram_footprint;
