// SPDX-License-Identifier: MIT OR Apache-2.0
//! Independent replay of all physical MME descriptors and virtual wait thresholds.
use super::long_runs::{
    assert_same_compact_table, check_marked_and_workers, compact_train, prepare_compact,
    route_writer,
};
use super::mixed_pipeline::check_registers;
use super::routed_pipeline::read;
use super::*;
use g2cf_mme_desc::{BLayout, Fp8Matrix, Fp32Gemm};
fn wide(rows: u32, k: u32, n: u32, offset: u64) -> Gemm {
    Gemm::contiguous(
        rows,
        k,
        n,
        Input::Bf16,
        matrix(0).address(),
        BASE + (64 << 20),
        BASE + (1100 << 20) + offset,
    )
    .unwrap()
}
fn buffers() -> [Span; 2] {
    [data(), span(64 << 20, 1160 << 20)]
}
#[test]
fn tiled_mixed_signal_covers_the_entire_interleaved_product() {
    let auth = kernel(&[0; 32]);
    for count in [2, 3, 7, 8, 9, 32, 61, 63, 64] {
        let g = wide(4, 1024, (count - 1) * 4096 + 128, 0);
        assert_eq!(g.tile_count(), count);
        let nodes = [
            Node {
                op: add_from(&auth, 1, 0, Cache::Prefetch),
                after: vec![],
            },
            Node {
                op: Operation::Gemm(g),
                after: vec![0],
            },
            Node {
                op: add_from(&auth, 1, 2, Cache::Resident),
                after: vec![1],
            },
        ];
        let d = Dag::new_tiled_mixed_pipeline(
            &nodes,
            &buffers(),
            commands(),
            &[(code(), &auth)],
            &pool(),
        )
        .unwrap();
        assert_eq!(d.increments(), 1);
        assert_eq!(d.issued_mme_wds, count);
        assert_eq!(d.stock_mme_wds, count);
        assert_eq!(d.dispatch_nodes(0), Some(&[0, 1, 2][..]));
        let Dispatch::Pipeline([m, t]) = d.dispatches[0] else {
            panic!()
        };
        check_registers(&d, &nodes, &[]);
        let mc = read(&d, m.0.context.unwrap(), 9 * count as usize);
        let tc = read(&d, t.0.context.unwrap(), 44);
        for (i, w) in mc.chunks_exact(9).enumerate() {
            let mut expected = mme_context(CMD_COMMIT);
            if i == 0 {
                expected[1] |= 1 << 24;
                expected[2] = 32;
            }
            assert_eq!(w, expected);
        }
        assert_eq!(tc[22 + 15] >> 16 & 3, 2);
        assert_eq!(tc[22 + 17], count << 16);
        let mut bad = nodes.clone();
        bad[1].after.clear();
        assert_eq!(
            Dag::new_tiled_mixed_pipeline(
                &bad,
                &buffers(),
                commands(),
                &[(code(), &auth)],
                &pool()
            )
            .err(),
            Some(PacketError::Address)
        );
    }
}

#[test]
fn tiled_mixed_single_product_uses_one_complete_list() {
    for (m, k, n) in [
        (1, 256, 8192),
        (2, 2048, 12288),
        (4, 2048, 8192),
        (4, 2048, 60 * 4096 + 128),
        (64, 64, 262144),
        (4, 128, 4097),
        (1, 256, 64 * 4096 + 1),
    ] {
        let g = wide(m, k, n, 0);
        let nodes = [Node {
            op: Operation::Gemm(g),
            after: vec![],
        }];
        let d =
            Dag::new_tiled_mixed_pipeline(&nodes, &buffers(), commands(), &[], &pool()).unwrap();
        let old = Dag::new_mixed_pipeline(&nodes, &buffers(), commands(), &[], &pool()).unwrap();
        assert_eq!(d.issued_mme_wds, g.tile_count());
        assert_eq!(d.issued_mme_wds, old.issued_mme_wds);
        if g.tile_count() > 64 {
            assert_eq!(d.image(), old.image());
            assert_eq!(d.dispatch_map(), old.dispatch_map());
        } else {
            assert_eq!(d.increments(), 1);
            assert_eq!(d.dispatch_nodes(0), Some(&[0][..]));
            check_registers(&d, &nodes, &[]);
            check_marked_and_workers(&d, 2);
        }
    }
}

#[test]
fn stock_tiled_windows_resume_packing_after_a_pitched_full_precision_output() {
    let (m, k, n) = (96, 256, 4096);
    let head = Fp32Gemm::new(
        m,
        k,
        n,
        BLayout::Kn,
        Bf16Matrix::new(BASE + (20 << 20), 2 << 20, k),
        Bf16Matrix::new(BASE + (22 << 20), 4 << 20, n + 128),
        Fp32Matrix::new(BASE + (26 << 20), 4 << 20, n),
    )
    .unwrap();
    let head_tiles = head.tile_count();
    assert!(head_tiles > 1);
    for fp8 in [false, true] {
        let nodes = [
            Node {
                op: Operation::Fp32(head),
                after: vec![],
            },
            Node {
                op: Operation::Gemm(nk_tiles(243, fp8)),
                after: vec![0],
            },
        ];
        for (policy, depth) in [
            (Fusion::WindowedTiled, 128),
            (Fusion::WindowedTiled, 5),
            (Fusion::TiledMixed, 128),
        ] {
            let d = Dag::new_with_capabilities(
                &nodes,
                &[data(), span(64 << 20, 3300 << 20)],
                commands(),
                &[],
                &pool(),
                None,
                Signaling::Fused {
                    table: None,
                    depth,
                    policy,
                },
            )
            .unwrap();
            assert_eq!(d.issued_mme_wds, head_tiles + 243);
            let firsts: Vec<_> = d
                .dispatch_map()
                .unwrap()
                .iter()
                .enumerate()
                .filter_map(|(i, rec)| match rec {
                    DispatchInfo::Work { tile, .. } if d.dispatch_nodes(i).unwrap() == [1] => {
                        Some(*tile)
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(firsts, [0, 64, 128, 192]);
            assert_eq!(d.increments(), head_tiles + 4);
            assert_eq!(d.windows.is_empty(), depth > d.increments());
        }
    }
}
#[test]
fn tiled_mixed_multiple_products_never_cut_an_activation_sequence() {
    let a = wide(4, 256, 61 * 4096, 0);
    let b = wide(4, 256, 3 * 4096, 4 << 20);
    let c = wide(4, 256, 8192, 8 << 20);
    let gs = [a, b, c];
    let nodes: Vec<_> = gs
        .iter()
        .enumerate()
        .map(|(i, g)| Node {
            op: Operation::Gemm(*g),
            after: i.checked_sub(1).into_iter().collect(),
        })
        .collect();
    let d = Dag::new_tiled_mixed_pipeline(&nodes, &buffers(), commands(), &[], &pool()).unwrap();
    assert_eq!(d.increments(), 2);
    assert_eq!(d.issued_mme_wds, 66);
    check_registers(&d, &nodes, &[]);
    for (i, (ids, expected)) in [(&[0, 1][..], &gs[..2]), (&[2][..], &gs[2..])]
        .into_iter()
        .enumerate()
    {
        assert_eq!(d.dispatch_nodes(i), Some(ids));
        let Dispatch::Single(m, ..) = d.dispatches[i] else {
            panic!()
        };
        let w = read(
            &d,
            m.context.unwrap(),
            expected.iter().map(|g| g.tile_count() as usize * 9).sum(),
        );
        for (j, x) in w.chunks_exact(9).enumerate() {
            assert_eq!(x[2], if j == 61 { 61 << 16 } else { 0 });
        }
    }
}

#[test]
fn tiled_mixed_compact_cursor_counts_physical_tiles_across_list_boundaries() {
    for count in [2, 3, 58, 59, 60, 61, 62, 63, 64] {
        let g = wide(4, 128, (count - 1) * 4096 + 128, 0);
        let nodes = [
            route_writer(3, 0, vec![]),
            compact_train(3, 0, 10, vec![0]),
            Node {
                op: Operation::Gemm(g),
                after: vec![1],
            },
            route_writer(3, u64::from(count + 3), vec![2]),
            compact_train(3, u64::from(count + 3), 11, vec![3]),
            product(0, 1, 12, vec![4]),
        ];
        let compile = |policy, depth| prepare_compact(&nodes, Some(buffers()[1]), policy, depth);
        let base = compile(Fusion::MixedThroughput, 128).unwrap();
        for depth in [8, 128] {
            let d = compile(Fusion::TiledMixed, depth).unwrap();
            assert_same_compact_table(&base, &d);
            assert_eq!(d.stock_mme_wds, count + 1);
            assert_eq!(d.issued_mme_wds, count + 7);
            assert!(d.increments() < base.increments());
            let mut end = 0;
            for window in &d.windows {
                assert!((1..depth).contains(&(window.end - end)));
                end = window.end;
            }
            if d.windows.is_empty() {
                assert!((1..depth).contains(&d.increments()));
            } else {
                assert_eq!(end, d.increments());
                let last = d.windows.last().unwrap();
                assert_eq!((last.stock, last.routed), (count + 1, 6));
            }
            check_registers(&d, &nodes, &[]);
        }
    }
}

#[test]
fn tiled_mixed_preserves_unqualified_product_layouts() {
    let (m, k, n) = (2, 128, 8192);
    let (a, b, c) = (matrix(0).address(), BASE + (64 << 20), BASE + (1100 << 20));
    let a16 = Bf16Matrix::new(a, 16384, k);
    let c16 = Bf16Matrix::new(c, 1 << 20, n);
    let pitched = Gemm::bf16(m, k, n, a16, Bf16Matrix::new(b, 4 << 20, n + 64), c16).unwrap();
    let fp8 = |m, layout, [lda, ldb, ldc]: [u32; 3]| {
        Gemm::fp8_143(
            m,
            k,
            n,
            layout,
            Fp8Matrix::new(a, 16384, lda, 7),
            Fp8Matrix::new(b, 4 << 20, ldb, 7),
            Bf16Matrix::new(c, 2 << 20, ldc),
        )
        .unwrap()
    };
    let fp32 = Fp32Gemm::new(
        m,
        k,
        n,
        BLayout::Kn,
        a16,
        Bf16Matrix::new(b, 4 << 20, n),
        Fp32Matrix::new(c, 1 << 20, n),
    )
    .unwrap();
    for op in [
        Operation::Gemm(pitched),
        Operation::Gemm(fp8(m, BLayout::Kn, [k, n, n])),
        Operation::Gemm(fp8(m, BLayout::Nk, [k + 128, k, n])),
        Operation::Gemm(fp8(m, BLayout::Nk, [k, k + 128, n])),
        Operation::Gemm(fp8(m, BLayout::Nk, [k, k, n + 64])),
        Operation::Gemm(fp8(65, BLayout::Nk, [k, k, n])),
        Operation::Fp32(fp32),
        Operation::Gemm(wide(65, 64, n, 0)),
    ] {
        let nodes = [Node { op, after: vec![] }];
        let old = Dag::new_mixed_pipeline(&nodes, &buffers(), commands(), &[], &pool()).unwrap();
        let d =
            Dag::new_tiled_mixed_pipeline(&nodes, &buffers(), commands(), &[], &pool()).unwrap();
        assert!(old.increments() > 1);
        assert_eq!(d.image(), old.image());
        assert_eq!(d.dispatch_map(), old.dispatch_map());
    }
}

fn nk_tiles(count: u32, fp8: bool) -> Gemm {
    let (m, k, n) = (1, 4096, count * 1024 - 512);
    let a = matrix(0).address();
    let b = BASE + (64 << 20);
    let c = Bf16Matrix::new(BASE + (3200 << 20), u64::from(2 * n), n);
    if fp8 {
        Gemm::fp8_143_long_nk(
            m,
            k,
            n,
            Fp8Matrix::new(a, u64::from(k), k, 7),
            Fp8Matrix::new(b, u64::from(n) * u64::from(k), k, 7),
            c,
        )
        .unwrap()
    } else {
        Gemm::bf16_long_nk(
            m,
            k,
            n,
            Bf16Matrix::new(a, u64::from(k * 2), k),
            Bf16Matrix::new(b, u64::from(n) * u64::from(k) * 2, k),
            c,
        )
        .unwrap()
    }
}

#[test]
fn tiled_mixed_nk_between_tpc_lists_restarts_the_register_bank_at_each_cut() {
    let auth = kernel(&[0; 32]);
    for count in [2, 63, 64, 65, 66, 127, 128, 129, 193, 243, 256] {
        for fp8 in [false, true] {
            let g = nk_tiles(count, fp8);
            assert_eq!(g.tile_count(), count);
            let nodes = [
                Node {
                    // The add writes BF16. In the FP8 case use an explicit
                    // edge to an independent result and keep A in FP8.
                    op: add_from(&auth, 1, if fp8 { 3 } else { 0 }, Cache::Prefetch),
                    after: vec![],
                },
                Node {
                    op: Operation::Gemm(g),
                    after: vec![0],
                },
                Node {
                    op: add_from(&auth, 1, 2, Cache::Resident),
                    after: vec![1],
                },
            ];
            let d = Dag::new_tiled_mixed_pipeline(
                &nodes,
                &[data(), span(64 << 20, 3300 << 20)],
                commands(),
                &[(code(), &auth)],
                &pool(),
            )
            .unwrap();
            assert_eq!(d.issued_mme_wds, count);
            assert_eq!(d.stock_mme_wds, count);
            let mut starts = vec![];
            for (i, record) in d.dispatch_map().unwrap().iter().enumerate() {
                if let DispatchInfo::Work { tile, .. } = record {
                    if d.dispatch_nodes(i).unwrap().contains(&1) {
                        starts.push(*tile);
                    }
                }
            }
            assert_eq!(starts, (0..count).step_by(64).collect::<Vec<_>>());
            if count > 64 {
                // One TPC signal gates the first MME list. The relay
                // only follows the last MME list, before the TPC consumer.
                assert_eq!(d.counters(), [0, 24]);
                let map = d.dispatch_map().unwrap();
                assert_eq!(map.len(), starts.len() + 4);
                assert_eq!(map[1], DispatchInfo::Signal(Group::Tpc));
                assert_eq!(map[map.len() - 2], DispatchInfo::TpcRelay);
                assert_eq!(d.dispatch_nodes(map.len() - 1), Some([2].as_slice()));
            } else {
                assert_eq!(d.increments(), 1);
            }
            check_registers(&d, &nodes, &[]);
        }
    }
}
#[test]
fn tiled_mixed_multi_list_nk_preserves_compact_slots_and_window_budget() {
    for count in [65, 128, 129, 243, 256] {
        for fp8 in [false, true] {
            let nodes = [
                route_writer(3, 0, vec![]),
                compact_train(3, 0, 10, vec![0]),
                Node {
                    op: Operation::Gemm(nk_tiles(count, fp8)),
                    after: vec![1],
                },
                route_writer(3, u64::from(count + 3), vec![2]),
                compact_train(3, u64::from(count + 3), 11, vec![3]),
                product(0, 1, 12, vec![4]),
            ];
            let d = prepare_compact(
                &nodes,
                Some(span(64 << 20, 3300 << 20)),
                Fusion::TiledMixed,
                8,
            )
            .unwrap();
            assert_eq!(d.stock_mme_wds, count + 1);
            assert_eq!(d.issued_mme_wds, count + 7);
            assert_eq!(d.compact_plan().unwrap().total_mme_wds, count + 7);
            check_registers(&d, &nodes, &[]);
            let mut end = 0;
            for w in &d.windows {
                assert!((1..8).contains(&(w.end - end)));
                end = w.end;
            }
            if let Some(last) = d.windows.last() {
                assert_eq!((last.stock, last.routed), (count + 1, 6));
                assert_eq!(end, d.increments());
            }
        }
    }
}

mod fp8_rows;
mod rows;
