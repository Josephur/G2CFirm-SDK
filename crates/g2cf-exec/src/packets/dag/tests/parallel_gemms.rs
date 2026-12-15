// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

fn ordinary(a: usize, b: usize, c: usize) -> Gemm {
    Gemm::bf16(64, 64, 64, bf(a), bf(b), bf(c)).unwrap()
}

fn compile(nodes: &[Node], pairs: &[ParallelGemm]) -> Result<Dag> {
    Dag::new_parallel_gemms(nodes, pairs, &[data()], commands(), &[], &pool())
}

#[test]
fn both_weight_dependencies_and_both_results_are_visible() {
    // Only the second engine consumes the result of 0 and produces the
    // operand for 3. None of these edges are implied by the first GEMM.
    let pair = ParallelGemm {
        node: 1,
        second: ordinary(0, 5, 6),
    };
    let nodes = vec![
        product(0, 1, 5, vec![]),
        product(0, 1, 2, vec![]),
        product(2, 1, 3, vec![]),
        product(6, 1, 4, vec![]),
    ];
    let ordinary = Dag::with_data_dependencies(nodes.clone(), &[data()]).unwrap();
    assert_eq!(
        compile(&ordinary, &[pair]).err(),
        Some(PacketError::Address)
    );
    let plan = Dag::with_parallel_dependencies(nodes, &[pair], &[data()]).unwrap();
    assert_eq!(plan[1].after, [0]);
    assert_eq!(plan[2].after, [1]);
    assert_eq!(plan[3].after, [1]);
    let d = compile(&plan, &[pair]).unwrap();
    assert_eq!(d.stock_mme_wds, 4);
    assert_eq!(d.issued_mme_wds, 4);
    assert!(d.parallel.is_empty());
    assert_eq!(d.increments(), 1);
    assert_eq!(d.dispatch_nodes(0), Some(&[0, 1, 2, 3][..]));
    for edge in [1, 2, 3] {
        let mut bad = plan.clone();
        bad[edge].after.clear();
        assert_eq!(compile(&bad, &[pair]).err(), Some(PacketError::Address));
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let input = GraphNodes::new(&plan, &[pair]).unwrap();
        let access = graph_accesses(&input, &[data()]).unwrap();
        assert_eq!(access.len(), 14);
        assert!(access.contains(&(matrix(6).subspan(0, 8192).unwrap(), true)));
        assert!(access.contains(&(matrix(5).subspan(0, 8192).unwrap(), false)));
    }
}

#[test]
fn companions_require_disjoint_owned_views_and_unique_primary() {
    let single = [product(0, 1, 2, vec![])];
    let pair = ParallelGemm {
        node: 0,
        second: ordinary(0, 3, 4),
    };
    let error = |p| compile(&single, &[p]).err();
    assert!(error(pair).is_none());
    assert_eq!(
        error(ParallelGemm { node: 1, ..pair }),
        Some(PacketError::Job)
    );
    assert_eq!(
        compile(
            &[single[0].clone(), product(0, 1, 5, vec![])],
            &[pair, pair]
        )
        .err(),
        Some(PacketError::Job)
    );
    for second in [
        ordinary(0, 1, 4),
        ordinary(0, 2, 4),
        ordinary(0, 3, 1),
        ordinary(0, 3, 2),
        ordinary(3, 0, 4),
        ordinary(0, 0, 4),
    ] {
        assert_eq!(
            error(ParallelGemm { second, ..pair }),
            Some(PacketError::Address)
        );
    }
    for conflict in [
        product(0, 1, 3, vec![]),
        product(0, 1, 4, vec![]),
        product(0, 4, 1, vec![]),
    ] {
        let mut conflict = conflict;
        conflict.after.push(0);
        assert_eq!(
            compile(&[single[0].clone(), conflict], &[pair]).err(),
            Some(PacketError::Address)
        );
    }
    for missing in 0..5 {
        let mut spans: Vec<_> = (0..5).map(matrix).collect();
        spans.remove(missing);
        assert_eq!(
            Dag::new_parallel_gemms(&single, &[pair], &spans, commands(), &[], &pool()).err(),
            Some(PacketError::Address)
        );
    }
    let k = kernel(&[0; 32]);
    let tpc = Node {
        op: add(&k, 11, Cache::Prefetch),
        after: vec![],
    };
    assert_eq!(compile(&[tpc], &[pair]).err(), Some(PacketError::Job));
}

#[test]
fn only_two_active_narrow_planes_share_a_command() {
    let [a, b, c, x, y] = [0, 1, 2, 3, 4].map(|i| data().address() + i * (3 << 20));
    let make = |m, k, n, b, c| Gemm::contiguous(m, k, n, Input::Bf16, a, b, c).unwrap();
    let run = |left, right| {
        compile(
            &[Node {
                op: Operation::Gemm(left),
                after: vec![],
            }],
            &[ParallelGemm {
                node: 0,
                second: right,
            }],
        )
    };
    for (rows, k, width, tail) in [
        (1, 64, 1, 1),
        (2, 512, 256, 1),
        (3, 64, 129, 73),
        (4, 4096, 128, 4),
        (31, 64, 256, 256),
        (64, 8192, 128, 4),
    ] {
        let g = make(rows, k, width, b, c);
        let h = make(rows, k, tail, x, y);
        for (primary, secondary) in [(g, h), (h, g)] {
            let d = run(primary, secondary).unwrap();
            assert_eq!(d.issued_mme_wds, 1);
            super::mixed_pipeline::check_registers(
                &d,
                &[Node {
                    op: Operation::Gemm(primary),
                    after: vec![],
                }],
                &[ParallelGemm {
                    node: 0,
                    second: secondary,
                }],
            );
            let bytes = d.image().1;
            let mut cursor = 0;
            for p in [primary, secondary] {
                let active = p.descriptor(0, 0, 0).unwrap().to_le_bytes();
                let clipped = p.descriptor(0, 1, 0).unwrap().to_le_bytes();
                let at = bytes[cursor..]
                    .windows(active.len())
                    .position(|q| q == active)
                    .unwrap();
                cursor += at + active.len();
                assert!(!bytes.windows(clipped.len()).any(|q| q == clipped));
            }
        }
    }
    for k in [63, 96, 8256] {
        assert_eq!(
            Gemm::contiguous(1, k, 1, Input::Bf16, a, b, c).err(),
            Some(g2cf_mme_desc::LayoutError::Reduction)
        );
    }
    for (m, k, n) in [(65, 64, 64), (1, 64, 257), (2, 64, 2048)] {
        assert_eq!(
            run(make(m, k, 1, b, c), make(m, k, n, x, y)).err(),
            Some(PacketError::Job)
        );
    }
    let primary = make(1, 64, 64, b, c);
    for bad in [
        make(2, 64, 64, x, y),
        make(1, 128, 64, x, y),
        make(1, 64, 64, x + 2, y),
        make(1, 64, 64, x, y + 2),
    ] {
        assert_eq!(run(primary, bad).err(), Some(PacketError::Address));
    }
    let stride = Gemm::bf16(
        1,
        64,
        64,
        Bf16Matrix::new(a, 8192, 64),
        Bf16Matrix::new(x, 32768, 128),
        Bf16Matrix::new(y, 8192, 64),
    )
    .unwrap();
    assert_eq!(run(primary, stride).err(), Some(PacketError::Job));
    let fp = |p, ld| g2cf_mme_desc::Fp8Matrix::new(p, 8192, ld, 7);
    for layout in [BLayout::Nk, BLayout::Kn] {
        let other = Gemm::fp8_143(
            1,
            128,
            64,
            layout,
            fp(a, 128),
            fp(x, if layout == BLayout::Kn { 64 } else { 128 }),
            Bf16Matrix::new(y, 8192, 64),
        )
        .unwrap();
        assert_eq!(run(primary, other).err(), Some(PacketError::Job));
    }
}

#[test]
fn empty_binding_preserves_every_byte_and_dropped_planes_fail_closed() {
    for n in [1, 2, 63, 64, 65, 129] {
        let nodes = chain(n);
        let control = Dag::new_mixed_pipeline(&nodes, &[data()], commands(), &[], &pool()).unwrap();
        let parallel = compile(&nodes, &[]).unwrap();
        assert_eq!(control.image(), parallel.image());
        assert_eq!(control.counters(), parallel.counters());
    }
    let nodes = [product(0, 1, 2, vec![])];
    let primary = ordinary(0, 1, 2);
    let mut pending = parallel::Plan::new(
        &nodes,
        &[ParallelGemm {
            node: 0,
            second: ordinary(0, 3, 4),
        }],
    )
    .unwrap();
    assert_eq!(pending.finish(), Err(PacketError::Sync));
    pending.descriptor(&primary, 0, 0).unwrap();
    assert_eq!(pending.finish(), Err(PacketError::Sync));
    assert_eq!(
        pending.descriptor(&primary, 0, 0).err(),
        Some(PacketError::Job)
    );
    pending.descriptor(&primary, 0, 1).unwrap();
    pending.finish().unwrap();
}

#[test]
fn parallel_gemm_deltas_survive_adjacent_pairs_and_fresh_lists() {
    for count in [2, 3, 64, 65, 129] {
        let nodes = chain(count);
        let pairs: Vec<_> = (0..count)
            .filter(|id| id % 4 != 2)
            .map(|node| ParallelGemm {
                node,
                second: Gemm::contiguous(
                    64,
                    64,
                    if node % 2 == 0 { 1 } else { 256 },
                    Input::Bf16,
                    matrix(node + 1).address(),
                    matrix(400).address(),
                    matrix(500 + node * 2).address(),
                )
                .unwrap(),
            })
            .collect();
        let d = compile(&nodes, &pairs).unwrap();
        assert_eq!(d.issued_mme_wds, count as u32);
        super::mixed_pipeline::check_registers(&d, &nodes, &pairs);
    }
}
