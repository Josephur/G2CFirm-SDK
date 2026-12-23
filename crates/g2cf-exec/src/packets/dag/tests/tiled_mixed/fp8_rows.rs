// SPDX-License-Identifier: MIT OR Apache-2.0
//! Dense FP8-143 products with N×K weights and K below the packed walks.
//! The same products as BF16 K×N are the reference for lists and signals.
use super::*;

const SYNC: std::ops::Range<usize> = 80..85;

fn fp8(m: u32, k: u32, n: u32, c: u64, bias: [u8; 2]) -> Gemm {
    let a = Fp8Matrix::new(matrix(0).address(), u64::from(m * k), k, bias[0]);
    let b = Fp8Matrix::new(BASE + (64 << 20), u64::from(n) * u64::from(k), k, bias[1]);
    let c = Bf16Matrix::new(BASE + (1100 << 20) + c, u64::from(2 * m * n), n);
    Gemm::fp8_143(m, k, n, BLayout::Nk, a, b, c).unwrap()
}

fn gemms(products: &[Gemm], chained: bool) -> Vec<Node> {
    products
        .iter()
        .enumerate()
        .map(|(i, g)| Node {
            op: Operation::Gemm(*g),
            after: i.checked_sub(1).filter(|_| chained).into_iter().collect(),
        })
        .collect()
}

fn build(nodes: &[Node], policy: Fusion, depth: u32) -> Result<Dag> {
    let signaling = Signaling::Fused {
        table: None,
        depth,
        policy,
    };
    Dag::new_with_capabilities(nodes, &buffers(), commands(), &[], &pool(), None, signaling)
}

#[test]
fn fp8_nk_products_take_the_same_lists_as_bf16_kn() {
    for (m, k, n, tiles) in [
        (1, 2048, 12288, 3),
        (1, 2048, 8192, 2),
        (2, 2048, 12288, 3),
        (4, 2048, 8192, 2),
        (8, 2048, 12288, 3),
        (32, 2048, 12288, 3),
        // Above 32 rows each tile covers 1024 columns at this K.
        (33, 2048, 12288, 12),
        (64, 2048, 8192, 8),
        (64, 128, 4096 + 1, 2),
        (3, 3968, 2048 + 384, 3),
        (1, 8192, 1024 + 128, 2),
    ] {
        for chained in [false, true] {
            let products = |fp: bool| -> Vec<Gemm> {
                (0..10)
                    .map(|i| {
                        let c = i * (2 << 20);
                        if fp {
                            fp8(m, k, n, c, [7, 7])
                        } else {
                            wide(m, k, n, c)
                        }
                    })
                    .collect()
            };
            let (quant, dense) = (products(true), products(false));
            let (nodes, reference) = (gemms(&quant, chained), gemms(&dense, chained));
            let policies = [
                (Fusion::TiledMixed, 128),
                (Fusion::WindowedTiled, 128),
                (Fusion::WindowedTiled, 5),
            ];
            for (policy, depth) in policies {
                let d = build(&nodes, policy, depth).unwrap();
                let r = build(&reference, policy, depth).unwrap();
                assert_eq!(d.increments(), r.increments());
                assert_eq!(d.increments(), 10u32.div_ceil(64 / tiles));
                assert_eq!(d.dispatch_map(), r.dispatch_map());
                assert_eq!(d.counters(), r.counters());
                assert_eq!(d.issued_mme_wds, 10 * tiles);
                assert_eq!(d.stock_mme_wds, 10 * tiles);
                check_registers(&d, &nodes, &[]);
                let separate = build(&nodes, Fusion::MixedPipeline, depth).unwrap();
                assert_eq!(separate.issued_mme_wds, 10 * tiles);
                assert!(separate.increments() >= 10 * tiles);
                assert!(d.image().1.len() <= separate.image().1.len());
            }
            // One descriptor per tile on each engine, with the signal
            // fields of the BF16 tile. check_registers compares the
            // emitted programs with these descriptors.
            assert_eq!(quant[0].tile_count(), tiles);
            for tile in 0..tiles {
                for engine in 0..2 {
                    let sync = |g: &Gemm| {
                        let d = g.descriptor(tile, engine, 0).unwrap();
                        <[u32; 5]>::try_from(&d.words()[SYNC]).unwrap()
                    };
                    assert_eq!(sync(&quant[0]), sync(&dense[0]));
                    // Bit 6 signals color 0. Both adds are plus one.
                    let [control, _, slave, _, master] = sync(&quant[0]);
                    assert_eq!(control >> 6 & 1, 1);
                    assert_eq!([slave, master], [1 << 31 | 1; 2]);
                }
            }
        }
    }
}

#[test]
fn fp8_nk_consumer_waits_for_the_last_of_2_to_64_tiles() {
    let auth = kernel(&[0; 32]);
    for (count, bias) in [
        (2, [3, 15]),
        (3, [7, 7]),
        (9, [11, 7]),
        (63, [7, 7]),
        (64, [15, 3]),
    ] {
        let g = fp8(1, 256, (count - 1) * 4096 + 128, 0, bias);
        assert_eq!(g.tile_count(), count);
        let nodes = [
            Node {
                op: add_from(&auth, 1, 3, Cache::Prefetch),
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
        assert_eq!((d.issued_mme_wds, d.stock_mme_wds), (count, count));
        check_registers(&d, &nodes, &[]);
        let Dispatch::Pipeline([m, t]) = d.dispatches[0] else {
            panic!()
        };
        for (i, w) in read(&d, m.0.context.unwrap(), 9 * count as usize)
            .chunks_exact(9)
            .enumerate()
        {
            let mut expected = mme_context(CMD_COMMIT);
            if i == 0 {
                expected[1] |= 1 << 24;
                expected[2] = 32;
            }
            assert_eq!(w, expected);
        }
        // The consumer's MME threshold counts every tile.
        let tc = read(&d, t.0.context.unwrap(), 44);
        assert_eq!(tc[22 + 15] >> 16 & 3, 2);
        assert_eq!(tc[22 + 17], count << 16);
    }
}

#[test]
fn fp8_nk_beyond_the_limits_keeps_one_dispatch_per_tile() {
    // N inside a cache line misses the packed walks, which also take 65
    // tiles or more than 64 rows. So does a base inside a line.
    let shifted = fp8(65, 2048, 12288, 64, [7, 7]);
    for g in [
        fp8(1, 128, 64 * 4096 + 1, 0, [7, 7]),
        fp8(65, 2048, 12288 - 1, 0, [7, 7]),
        shifted,
    ] {
        let nodes = gemms(&[g], false);
        let old = build(&nodes, Fusion::MixedPipeline, 0).unwrap();
        let d = build(&nodes, Fusion::TiledMixed, 0).unwrap();
        assert_eq!(d.increments(), g.tile_count());
        assert_eq!(d.image(), old.image());
        assert_eq!(d.dispatch_map(), old.dispatch_map());
    }
    // A single tile never needed this rule.
    let g = fp8(1, 2048, 4096, 0, [7, 7]);
    let d = build(&gemms(&[g], false), Fusion::TiledMixed, 0).unwrap();
    assert_eq!((g.tile_count(), d.increments()), (1, 1));
    // 61 + 3 tiles fill a list. The next product starts another one.
    let at = |i: u64, tiles: u32| fp8(4, 256, tiles * 4096, i * (4 << 20), [7, 7]);
    let nodes = gemms(&[at(0, 61), at(1, 3), at(2, 2)], true);
    let d = build(&nodes, Fusion::TiledMixed, 0).unwrap();
    assert_eq!((d.increments(), d.issued_mme_wds), (2, 66));
    assert_eq!(d.dispatch_nodes(0), Some(&[0, 1][..]));
    assert_eq!(d.dispatch_nodes(1), Some(&[2][..]));
    check_registers(&d, &nodes, &[]);
}

#[test]
fn fp8_nk_on_whole_lines_packs_more_rows_and_more_tiles() {
    for (m, k, n, tiles) in [
        (65, 2048, 12288, 24),
        (128, 2048, 2560, 6),
        (200, 1536, 1536, 8),
        (256, 3840, 3840, 16),
        (256, 4096, 640, 4),
        // Three and two lists for one product.
        (256, 3840, 32768 + 128, 132),
        (1, 128, 64 * 4096 + 128, 65),
    ] {
        let g = fp8(m, k, n, 0, [7, 7]);
        assert_eq!(g.tile_count(), tiles);
        let nodes = gemms(&[g], false);
        for (policy, depth) in [
            (Fusion::TiledMixed, 0),
            (Fusion::TiledMixed, 128),
            (Fusion::WindowedTiled, 5),
        ] {
            let d = build(&nodes, policy, depth).unwrap();
            assert_eq!(d.increments(), tiles.div_ceil(64));
            assert_eq!((d.issued_mme_wds, d.stock_mme_wds), (tiles, tiles));
            check_registers(&d, &nodes, &[]);
            let old = build(&nodes, Fusion::MixedPipeline, 0).unwrap();
            assert_eq!(old.increments(), tiles);
            assert!(d.image().1.len() <= old.image().1.len());
        }
    }
}

#[test]
fn fp8_nk_reserves_a_compact_word_for_every_tile() {
    for count in [2, 3, 59, 64] {
        let nodes = [
            route_writer(3, 0, vec![]),
            compact_train(3, 0, 10, vec![0]),
            Node {
                op: Operation::Gemm(fp8(4, 128, (count - 1) * 4096 + 128, 0, [7, 7])),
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
            assert_eq!((d.stock_mme_wds, d.issued_mme_wds), (count + 1, count + 7));
            assert!(d.increments() < base.increments());
            check_registers(&d, &nodes, &[]);
        }
    }
}
