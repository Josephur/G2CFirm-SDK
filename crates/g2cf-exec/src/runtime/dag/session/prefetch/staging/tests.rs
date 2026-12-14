// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp8Matrix, Fp32Gemm, Fp32Matrix, Gemm};

const BASE: u64 = 0x1001_6000_5000_0000;
const B: u64 = 8 << 20;

struct Fixture {
    h: Span,
    s: Span,
    pairs: [[Span; 2]; 2],
}

impl Fixture {
    fn new() -> Self {
        let h = Arena::hbm(BASE, 152 << 20).unwrap().backing();
        let s = Arena::sram(crate::arena::SRAM_BYTES).unwrap().backing();
        let pair = |i| [h.subspan(i * B, B).unwrap(), s.subspan(i * B, B).unwrap()];
        Self {
            h,
            s,
            pairs: [pair(0), pair(1)],
        }
    }

    fn graph(&self, uses: usize) -> Vec<Node> {
        (0..=uses)
            .map(|i| {
                let a = self.h.address() + 2 * B + ((i as u64) << 21);
                product(
                    a,
                    self.pairs[usize::from(i > 0)][0].address(),
                    a + (1 << 20),
                )
            })
            .collect()
    }

    fn bind(&self, graph: Vec<Node>, pairs: &[[Span; 2]]) -> Result<Vec<Node>> {
        stage(graph, &[self.h, self.s], self.s, pairs)
    }
}

fn product(a: u64, b: u64, c: u64) -> Node {
    Node {
        op: Operation::Gemm(Gemm::contiguous(24, 2048, 2048, Input::Bf16, a, b, c).unwrap()),
        after: Vec::new(),
    }
}

fn b_address(n: &Node) -> u64 {
    let Operation::Gemm(g) = &n.op else {
        panic!("expected product")
    };
    g.matrix_spans()[1].0
}

#[test]
fn select_by_whole_call_and_favor_direct_on_ties() {
    let f = Fixture::new();
    let dur = Duration::from_nanos;
    let choose = |choices: &[WeightStaging<'_>]| WeightStaging::fastest(dur(10), choices);
    let both = WeightStaging {
        bindings: &f.pairs,
        elapsed: dur(10),
    };
    let second = WeightStaging {
        bindings: &f.pairs[1..],
        elapsed: dur(8),
    };
    assert_eq!(choose(&[]).unwrap(), None);
    assert_eq!(choose(&[both]).unwrap(), None);
    assert_eq!(choose(&[both, second]).unwrap(), Some(1));
    assert_eq!(choose(&[second, second, both]).unwrap(), Some(0));
    assert!(WeightStaging::fastest(Duration::ZERO, &[]).is_err());
    assert!(
        choose(&[
            second,
            WeightStaging {
                elapsed: dur(0),
                ..both
            }
        ])
        .is_err()
    );
    for pairs in [&[][..], &[f.pairs[0]; 3][..]] {
        assert!(
            choose(&[WeightStaging {
                bindings: pairs,
                ..both
            }])
            .is_err()
        );
    }
}

#[test]
fn copy_only_the_selected_b_once_across_all_consumers() {
    let f = Fixture::new();
    let commands = Arena::hbm(BASE + (192 << 20), 8 << 20).unwrap().backing();
    let pool = SyncPool::new(0x1000_007f_fc50_0000, 512, 8, 640, 24).unwrap();
    for uses in (1..=20).chain([31, 40, 62, 63]) {
        let plain = f.bind(f.graph(uses), &[]).unwrap();
        assert_eq!(plain.len(), 1 + uses);
        let direct = Dag::new_long_pipeline(&plain, &[f.h, f.s], commands, &[], &pool).unwrap();
        assert_eq!(direct.increments(), 1);
        if uses <= 19 {
            let short =
                Dag::new_pipelined_short(&plain, &[f.h, f.s], commands, &[], &pool).unwrap();
            assert_eq!(short.image(), direct.image());
        }
        assert_eq!(b_address(&plain[1]), f.pairs[1][0].address());
        for first in 0..=1 {
            let pairs = &f.pairs[first..];
            let nodes = f.bind(f.graph(uses), pairs).unwrap();
            let (copies, products) = nodes.split_at(pairs.len());
            assert!(
                copies
                    .iter()
                    .all(|n| n.after.is_empty() && matches!(n.op, Operation::Edma(_)))
            );
            assert_eq!(b_address(&products[0]), f.pairs[0][1 - first].address());
            assert_eq!(products[0].after.is_empty(), first == 1);
            assert_eq!(products.len(), uses + 1);
            for n in &products[1..] {
                assert_eq!(b_address(n), f.pairs[1][1].address());
                assert_eq!(n.after, [pairs.len() - 1]);
            }
            let dag = Dag::new_edma_retiring(&nodes, &[f.h, f.s], commands, &[], &pool).unwrap();
            assert_eq!(dag.increments(), 1);
            assert_eq!(dag.edma_counters(), [0, 0]);
            let issues = dag.edma_issues().unwrap();
            assert_eq!(issues.len(), 5 * pairs.len());
            assert_eq!(
                issues.iter().map(|x| u64::from(x.bytes)).sum::<u64>(),
                B * pairs.len() as u64
            );
        }
    }
}

#[test]
fn preserve_explicit_edges_and_protect_graph_storage() {
    let f = Fixture::new();
    let [src, dst] = f.pairs[1];
    let mut graph = f.graph(2);
    graph[2].after = vec![0];
    let bound = f.bind(graph.clone(), &f.pairs[1..]).unwrap();
    assert_eq!(bound[3].after, [1, 0]);
    for parents in [vec![0, 0], vec![2], vec![usize::MAX]] {
        graph[2].after = parents;
        assert!(f.bind(graph.clone(), &f.pairs).is_err());
    }
    for (a, c) in [
        (dst.address(), BASE + 3 * B),
        (BASE + 3 * B, dst.address()),
        (BASE + 3 * B, src.address()),
    ] {
        let mut bad = f.graph(1);
        bad[0] = product(a, BASE, c);
        assert!(f.bind(bad, &f.pairs[1..]).is_err());
    }
    for pair in [
        [src, src],
        [src, f.s.subspan(B, 128).unwrap()],
        [f.h.subspan(0, 128).unwrap(), f.s.subspan(0, 128).unwrap()],
    ] {
        assert!(f.bind(f.graph(1), &[pair]).is_err());
    }
    assert!(f.bind(f.graph(1), &[f.pairs[0]; 2]).is_err());
    let explicit = f.bind(f.graph(1), &f.pairs).unwrap();
    assert!(f.bind(explicit, &[]).is_err());
}

#[test]
fn invalid_scratch_fails_even_if_another_option_is_faster() {
    let f = Fixture::new();
    let invalid = [[f.pairs[0][0]; 2]];
    let choices = [
        WeightStaging {
            bindings: &f.pairs,
            elapsed: Duration::from_nanos(1),
        },
        WeightStaging {
            bindings: &invalid,
            elapsed: Duration::from_nanos(2),
        },
    ];
    for winner in [None, Some(0), Some(1)] {
        assert!(select_nodes(f.graph(1), &[f.h, f.s], f.s, &choices, winner).is_err());
    }
}

#[test]
fn moving_b_does_not_redirect_another_products_a() {
    let f = Fixture::new();
    let [src, dst] = f.pairs[1];
    let mut graph = f.graph(1);
    graph[0] = product(src.address(), BASE, BASE + 3 * B);
    let bound = f.bind(graph, &f.pairs[1..]).unwrap();
    let Operation::Gemm(first) = &bound[1].op else {
        panic!("expected the first product after the copy")
    };
    assert_eq!(first.matrix_spans()[0].0, src.address());
    assert_eq!(b_address(&bound[1]), BASE);
    assert!(bound[1].after.is_empty());
    assert_eq!(b_address(&bound[2]), dst.address());
    assert_eq!(bound[2].after, [0]);
}

#[test]
fn pitched_b_is_limited_by_the_copy_shape() {
    let f = Fixture::new();
    let bind = |k: u32, pitch: u32| {
        let bytes = u64::from((k - 1) * pitch + 2048) * 2;
        let g = Gemm::bf16(
            24,
            k,
            2048,
            Bf16Matrix::new(BASE + B, B, k),
            Bf16Matrix::new(BASE, bytes, pitch),
            Bf16Matrix::new(BASE + 2 * B, B, 2048),
        )
        .unwrap();
        let node = Node {
            op: Operation::Gemm(g),
            after: vec![],
        };
        // The original product can be legal even when its copy is not.
        f.bind(vec![node.clone()], &[]).unwrap();
        let pair = [
            f.h.subspan(0, bytes).unwrap(),
            f.s.subspan(0, bytes).unwrap(),
        ];
        f.bind(vec![node], &[pair])
    };
    assert!(bind(1280, 2112).is_ok());
    assert!(bind(1344, 2112).is_err());
    assert!(bind(1344, 2048).is_ok());
    assert!(bind(512, 2080).is_err());
}

#[test]
fn pitched_b_copies_only_the_rows_but_preserves_the_full_span() {
    let f = Fixture::new();
    let k = 512;
    let pitch = 2112;
    let bytes = ((k - 1) * pitch + 2048) as u64 * 2;
    let src = f.h.subspan(0, bytes).unwrap();
    let dst = f.s.subspan(0, bytes).unwrap();
    let g = Gemm::bf16(
        24,
        k,
        2048,
        Bf16Matrix::new(BASE + B, B, k),
        Bf16Matrix::new(BASE, bytes, pitch),
        Bf16Matrix::new(BASE + 2 * B, B, 2048),
    )
    .unwrap();
    let graph = vec![Node {
        op: Operation::Gemm(g),
        after: vec![],
    }];
    let mut fill = graph.clone();
    weight_copies(&mut fill, &[[src, dst]], f.s, CopyScope::Footprint).unwrap();
    let Operation::Edma(copy) = fill[1].op else {
        panic!()
    };
    assert_eq!(copy.bytes(), bytes);

    let staged = f.bind(graph.clone(), &[[src, dst]]).unwrap();
    let Operation::Edma(copy) = staged[0].op else {
        panic!()
    };
    assert_eq!(copy.bytes(), 512 * 2048 * 2);
    let Operation::Gemm(g) = staged[1].op else {
        panic!()
    };
    assert_eq!(g.matrix_spans()[1], (dst.address(), bytes));
    assert_eq!(g.row_strides()[1], pitch);
    assert_eq!(staged[1].after, [0]);
    let commands = Arena::hbm(BASE + (192 << 20), 8 << 20).unwrap().backing();
    let pool = SyncPool::new(0x1000_007f_fc50_0000, 512, 8, 640, 24).unwrap();
    let d = Dag::new_edma_retiring(&staged, &[f.h, f.s], commands, &[], &pool).unwrap();
    assert_eq!(d.increments(), 1);
    assert_eq!(d.edma_issues().unwrap().len(), 512);
    let tight = dst.subspan(0, copy.bytes()).unwrap();
    assert!(f.bind(graph, &[[src, tight]]).is_err());
}

#[test]
fn transposed_fp8_input_and_fp32_output_use_byte_pitches() {
    let f = Fixture::new();
    let bytes = 511 * 2176 + 2048;
    let src = f.h.subspan(0, bytes).unwrap();
    let dst = f.s.subspan(0, bytes).unwrap();
    let g = Fp32Gemm::fp8_143(
        24,
        2048,
        512,
        BLayout::Nk,
        Fp8Matrix::new(BASE + B, B, 2048, 7),
        Fp8Matrix::new(BASE, bytes, 2176, 7),
        Fp32Matrix::new(BASE + 2 * B, B, 512),
    )
    .unwrap();
    let nodes = f
        .bind(
            vec![Node {
                op: Operation::Fp32(g),
                after: vec![],
            }],
            &[[src, dst]],
        )
        .unwrap();
    let Operation::Edma(copy) = nodes[0].op else {
        panic!()
    };
    assert_eq!(copy.element(), Element::Fp8_143);
    assert_eq!(copy.bytes(), 512 * 2048);
    let Operation::Fp32(rebound) = nodes[1].op else {
        panic!()
    };
    assert_eq!(rebound.matrix_spans()[1], (dst.address(), bytes));
    assert_eq!(rebound.b_layout(), BLayout::Nk);
    assert_eq!(rebound.row_strides()[1], 2176);
    assert_eq!(nodes[1].after, [0]);
}
