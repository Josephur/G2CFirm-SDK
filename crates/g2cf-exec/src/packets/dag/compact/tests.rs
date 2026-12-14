// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use crate::{
    arena::Arena,
    packets::{
        SyncPool,
        dag::{Dag, EdmaTransfer, Fusion, Node, Operation, Signaling},
    },
};
use g2cf_mme_desc::{Fp32Gemm, Fp32Matrix};

const BASE: u64 = 0x1001_6000_5000_0000;
const INPUT: Input = Input::Fp8_143 {
    bias_a: 3,
    bias_b: 11,
};

fn hbm(offset: u64, bytes: u64) -> Span {
    Arena::hbm(BASE + offset, bytes).unwrap().backing()
}

fn compile(nodes: &[Node], owned: &[Span], table: Option<Span>) -> Result<Dag> {
    let pool = SyncPool::new(0x1000_007f_fc50_0000, 512, 8, 640, 24).unwrap();
    Dag::new_with_capabilities(
        nodes,
        owned,
        hbm(0, 1 << 20),
        &[],
        &pool,
        None,
        Signaling::Fused {
            table,
            depth: 128,
            policy: Fusion::FastSync,
        },
    )
}

#[test]
fn pitched_sram_b_requires_complete_producer_of_same_type() {
    // Two independent matrices separated by exactly one physical row pitch
    // after the last row starts. The last matrix needs no terminal padding.
    let bank = Arena::sram(g2cf_proto::mem_map::SRAM_SIZE)
        .unwrap()
        .backing();
    let a = hbm(2 << 20, 5 * 131 + 128);
    let c = hbm(3 << 20, 2 * (5 * 22 + 17));
    let src = hbm(4 << 20, 34 * 128);
    let routes = hbm(5 << 20, 8);
    let table = hbm(6 << 20, 4096);
    let b = bank.subspan(0, 33 * 256 + 128).unwrap();
    let owned = [a, bank, c, src, routes];
    let train = |b, stride, biases| {
        CompactTrain::with_layout(
            128,
            17,
            3,
            2,
            &[(2, biases)],
            a,
            b,
            2,
            stride,
            c,
            routes,
            BLayout::Nk,
            [131, 256, 22],
        )
    };
    let good = train(b, 17 * 256, INPUT).unwrap();
    assert_eq!(good.b_accessed(), b);
    assert_eq!(good.runs()[0].reserved, [131, 256, 22, 0]);
    assert_eq!(good.runs()[0].fp8_bias, 0xb3);
    assert_eq!(
        good.runs()[0].flags,
        COMPACT_TRANS_B | COMPACT_FP8 | COMPACT_PITCHED
    );
    assert_eq!(
        good.plans()[1].matrix_spans(),
        [
            (a.address() + 3 * 131, 2 * 131 + 128),
            (b.address(), 16 * 256 + 128),
            (c.address() + 6 * 22, 2 * (2 * 22 + 17))
        ]
    );
    assert_eq!(
        good.plans()[1].descriptor(0, 0, 0).unwrap().words()[164],
        0x77
    );
    assert!(train(b.subspan(0, b.bytes() - 1).unwrap(), 17 * 256, INPUT).is_err());
    assert!(train(b, 16 * 256 + 127, INPUT).is_err());
    assert!(
        train(
            b,
            17 * 256,
            Input::Fp8_143 {
                bias_a: 5,
                bias_b: 7
            }
        )
        .is_err()
    );
    assert!(train(b, 17 * 256, Input::Bf16).is_err());
    let graph = |rows, pitch, kind, after| {
        vec![
            Node {
                op: Operation::Edma(
                    EdmaTransfer::pitched(src, bank, rows, 128, [128, pitch], kind).unwrap(),
                ),
                after: vec![],
            },
            Node {
                op: Operation::CompactMme(good.clone()),
                after,
            },
        ]
    };
    let explicit = graph(34, 256, Element::Fp8_143, vec![0]);
    let missing = graph(34, 256, Element::Fp8_143, vec![]);
    assert!(compile(&missing, &owned, Some(table)).is_err());
    let inferred = Dag::with_data_dependencies(missing, &owned).unwrap();
    assert_eq!(inferred[1].after, [0]);
    let d = compile(&inferred, &owned, Some(table)).unwrap();
    assert_eq!(
        d.image(),
        compile(&explicit, &owned, Some(table)).unwrap().image()
    );
    assert_eq!(d.edma_counter(), 5);
    let sealed = d.compact_plan().unwrap();
    assert_eq!(sealed.validate_caps(KNOWN_CAPS).unwrap(), good.runs());
    assert!(sealed.validate_caps(CAP_ALL | CAP_COMPACT_SRAM_B).is_err());
    assert!(sealed.validate_caps(CAP_ALL | CAP_COMPACT_PITCHES).is_err());
    for nodes in [
        graph(33, 256, Element::Fp8_143, vec![0]),
        graph(34, 128, Element::Fp8_143, vec![0]),
        graph(34, 256, Element::U8, vec![0]),
    ] {
        assert!(compile(&nodes, &owned, Some(table)).is_err());
        assert!(Dag::with_data_dependencies(nodes, &owned).is_err());
    }
}

#[test]
fn pitched_fp8_edges_are_typed_for_both_store_widths() {
    let a = hbm(2 << 20, 3 * 128);
    let b = Arena::sram(g2cf_proto::mem_map::SRAM_SIZE)
        .unwrap()
        .backing()
        .subspan(0, 16 * 256 + 128)
        .unwrap();
    let c = hbm(3 << 20, 4 * 3 * 17);
    let src = hbm(4 << 20, 17 * 128);
    let owned = [a, b, c, src];
    let view = |s: Span, p| Fp8Matrix::new(s.address(), s.bytes(), p, 7);
    let left = view(a, 128);
    let right = view(b, 256);
    let bf = Gemm::fp8_143(
        3,
        128,
        17,
        BLayout::Nk,
        left,
        right,
        Bf16Matrix::new(c.address(), c.bytes(), 17),
    )
    .unwrap();
    let fp = Fp32Gemm::fp8_143(
        3,
        128,
        17,
        BLayout::Nk,
        left,
        right,
        Fp32Matrix::new(c.address(), c.bytes(), 17),
    )
    .unwrap();
    for wide in [false, true] {
        let graph = |ty| {
            vec![
                Node {
                    op: Operation::Edma(
                        EdmaTransfer::pitched(src, b, 17, 128, [128, 256], ty).unwrap(),
                    ),
                    after: vec![],
                },
                Node {
                    op: if wide {
                        Operation::Fp32(fp)
                    } else {
                        Operation::Gemm(bf)
                    },
                    after: vec![],
                },
            ]
        };
        let inferred = Dag::with_data_dependencies(graph(Element::Fp8_143), &owned).unwrap();
        assert_eq!(inferred[1].after, [0]);
        assert!(compile(&inferred, &owned, None).is_ok());
        assert!(Dag::with_data_dependencies(graph(Element::Bf16), &owned).is_err());
    }
}

#[test]
fn packed_fp8_extends_legacy_train_only_within_one_activation() {
    let plan = |k: u32, n: u32| {
        CompactTrain::packed(
            k,
            n,
            3,
            1,
            &[(1, INPUT)],
            hbm(2 << 20, 3 * u64::from(k)),
            hbm(16 << 20, u64::from(k) * u64::from(n)),
            1,
            hbm(3 << 20, 6 * u64::from(n)),
            hbm(4 << 20, 4),
        )
    };
    for (k, n) in [(128, 1), (256, 129), (512, 4095), (8192, 257)] {
        let train = plan(k, n).unwrap();
        let run = train.runs()[0];
        assert_eq!(run.reserved, [0; 4]);
        assert_eq!(run.flags, COMPACT_FP8);
        assert_eq!(validate_compact_runs_with_caps(&[run], 1, CAP_ALL), Ok(()));
    }
    for (k, n) in [(64, 128), (8192, 1025), (256, 4097), (8320, 1)] {
        assert!(plan(k, n).is_err());
    }
}
