// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use crate::{
    arena::Arena,
    packets::{
        SyncPool,
        dag::{Dag, EdmaTransfer, Fusion, Node, Operation, Signaling},
    },
};
use g2cf_proto::mme_indirect::G2cfMmeCompactSlot;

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

/// Bases for A, B, C and the routes, each with room for the largest case.
fn product(
    [m, k, n]: [u32; 3],
    layout: BLayout,
    [lda, ldb, ldc]: [u32; 3],
) -> (Fp32Gemm, Span, Span) {
    let (b_rows, b_width) = if layout == BLayout::Nk {
        (n, k)
    } else {
        (k, n)
    };
    let bytes = |rows: u32, pitch: u32, width: u32, element: u64| {
        (u64::from(rows - 1) * u64::from(pitch) + u64::from(width)) * element
    };
    let a = hbm(256 << 20, bytes(m, lda, k, 2));
    let b = hbm(1 << 30, bytes(b_rows, ldb, b_width, 2));
    let c = hbm(512 << 20, bytes(m, ldc, n, 4));
    let g = Fp32Gemm::new(
        m,
        k,
        n,
        layout,
        Bf16Matrix::new(a.address(), a.bytes(), lda),
        Bf16Matrix::new(b.address(), b.bytes(), ldb),
        Fp32Matrix::new(c.address(), c.bytes(), ldc),
    )
    .unwrap();
    (g, a, c)
}

fn slots(g: &Fp32Gemm) -> Span {
    hbm(2 << 20, 4 * u64::from(g.tile_count()))
}

#[test]
fn fp32_tile_routes_patch_to_the_stock_descriptors() {
    // Descriptor words the firmware writes, from the register base 0xb008.
    const B: usize = 6;
    const A_ROWS: usize = 15;
    const C_ROWS: usize = 59;
    for (dims, pitches, [rows, columns], count) in [
        ([64, 128, 65536], [128, 128, 65536], [64, 4096], 16),
        ([256, 128, 65536], [128, 128, 65536], [64, 4096], 16),
        ([64, 128, 12288], [128, 128, 65536], [64, 4096], 3),
        ([128, 128, 12288], [192, 128, 20000], [64, 1024], 12),
        ([128, 2048, 2048], [2048, 2048, 2049], [64, 1024], 2),
        ([32, 2048, 8192], [2048, 2048, 8192], [32, 4096], 2),
        ([17, 8192, 300], [8192, 8192, 300], [17, 300], 1),
    ] {
        let (g, a, c) = product(dims, BLayout::Nk, pitches);
        let train = CompactTrain::from_fp32(g, slots(&g)).unwrap();
        assert_eq!(
            (train.rows(), train.n(), train.count(), train.slots()),
            (rows, columns, count, g.tile_count())
        );
        assert_eq!(train.row_strides(), pitches);
        assert_eq!(train.b_layout(), BLayout::Nk);
        assert_eq!([train.a(), train.c()], [a, c]);
        assert_eq!(train.b(), train.b_accessed());
        let [run] = train.runs() else {
            panic!("one run covers every slot")
        };
        assert_eq!(run.flags, COMPACT_PITCHED);
        assert_eq!(run.reserved, [pitches[0], columns, pitches[2], 0]);
        assert_eq!(run.stride_bytes, columns * dims[1] * 2);
        for slot in 0..train.slots() {
            let word = (rows << 16) | (slot % count);
            let word = G2cfMmeCompactSlot::from_le_bytes(&word.to_le_bytes()).unwrap();
            assert_eq!(word.validate(run), Ok(()));
            for engine in 0..2 {
                let template = train.plans()[slot as usize];
                let mut words = *template.descriptor(0, engine, 0).unwrap().words();
                let bank = run.b[engine as usize]
                    + u64::from(word.expert_id) * u64::from(run.stride_bytes);
                words[B] = bank as u32;
                words[B + 1] = (bank >> 32) as u32;
                words[A_ROWS] = u32::from(word.m_rows) * run.reserved[0];
                words[C_ROWS] = u32::from(word.m_rows) * run.reserved[2];
                assert_eq!(
                    words,
                    *g.descriptor(slot, engine, 0).unwrap().words(),
                    "{dims:?} slot={slot} engine={engine}"
                );
            }
        }
        // One bank past the last column tile is never selectable.
        let past = G2cfMmeCompactSlot {
            expert_id: count as u16,
            m_rows: 1,
        };
        assert!(past.validate(run).is_err());
    }
}

#[test]
fn fp32_tile_trains_refuse_unsupported_products() {
    let make = |dims, layout, pitches| {
        let (g, ..) = product(dims, layout, pitches);
        CompactTrain::from_fp32(g, slots(&g)).map(|t| t.slots())
    };
    let nk = |dims, pitches| make(dims, BLayout::Nk, pitches);
    assert_eq!(nk([64, 128, 8192], [128, 128, 65536]), Ok(2));
    // The firmware stops at 65,536 elements, although the plan itself fits.
    for pitches in [[128, 128, 65537], [128, 128, 131072], [65600, 128, 8192]] {
        assert_eq!(nk([64, 128, 8192], pitches), Err(PacketError::Pitch));
    }
    assert!(PacketError::Pitch.to_string().contains("65,536"));
    for (dims, pitches) in [
        // Unequal last row block or column tile.
        ([65, 128, 8192], [128, 128, 8192]),
        ([64, 128, 8320], [128, 128, 8320]),
        // Gaps between the rows of B.
        ([64, 128, 8192], [128, 192, 8192]),
        // 80 tiles.
        ([320, 128, 65536], [128, 128, 65536]),
    ] {
        assert_eq!(nk(dims, pitches), Err(PacketError::Job), "{dims:?}");
    }
    let kn = make([64, 128, 4096], BLayout::Kn, [128, 4096, 4096]);
    assert_eq!(kn, Err(PacketError::Job));
    let (tall, ..) = product([128, 256, 512], BLayout::Nk, [256, 256, 512]);
    assert!(CompactTrain::from_fp32(tall, slots(&tall)).is_ok());
    let tall = tall.with_tall_rows().unwrap();
    assert_eq!(
        CompactTrain::from_fp32(tall, slots(&tall)).err(),
        Some(PacketError::Job)
    );
    let view = |offset, bytes| Fp8Matrix::new(hbm(offset, bytes).address(), bytes, 128, 7);
    let c = hbm(512 << 20, 4 * 64 * 4096);
    let byte = Fp32Gemm::fp8_143(
        64,
        128,
        4096,
        BLayout::Nk,
        view(256 << 20, 64 * 128),
        view(1 << 30, 4096 * 128),
        Fp32Matrix::new(c.address(), c.bytes(), 4096),
    )
    .unwrap();
    assert_eq!(
        CompactTrain::from_fp32(byte, slots(&byte)).err(),
        Some(PacketError::Job)
    );
}

#[test]
fn fp32_tile_trains_check_routes_and_every_overlap() {
    let (g, a, c) = product([128, 128, 8192], BLayout::Nk, [128, 128, 65536]);
    let refuse = |g, routes| {
        assert_eq!(
            CompactTrain::from_fp32(g, routes).err(),
            Some(PacketError::Address)
        );
    };
    assert!(CompactTrain::from_fp32(g, hbm(2 << 20, 16)).is_ok());
    refuse(g, hbm(2 << 20, 12));
    refuse(g, hbm(2 << 20, 20));
    refuse(g, hbm((2 << 20) + 2, 16));
    // BASE lies 0x5000_0000 into its 4 GiB, so this crosses a window.
    refuse(g, hbm((256 << 20) - 8, 16));
    let sram = Arena::sram(SRAM_SIZE).unwrap().backing();
    refuse(g, sram.subspan(0, 16).unwrap());
    let b = matrix_span(g.matrix_spans()[1]).unwrap();
    for operand in [a, b] {
        refuse(g, operand.subspan(operand.bytes() - 16, 16).unwrap());
    }
    // A gap between C rows still belongs to C.
    refuse(g, c.subspan(4 * 8192, 16).unwrap());
    // The stock product may share A and B storage, a train may not.
    let shared = Fp32Gemm::new(
        128,
        128,
        8192,
        BLayout::Nk,
        Bf16Matrix::new(b.address(), a.bytes(), 128),
        Bf16Matrix::new(b.address(), b.bytes(), 128),
        Fp32Matrix::new(c.address(), c.bytes(), 65536),
    )
    .unwrap();
    refuse(shared, hbm(2 << 20, 16));
}

#[test]
fn fp32_tile_trains_plan_beside_stock_work_with_typed_edges() {
    let (g, a, c) = product([128, 128, 8192], BLayout::Nk, [128, 128, 8192]);
    let b = matrix_span(g.matrix_spans()[1]).unwrap();
    let table = hbm(6 << 20, 4096);
    let routes = hbm(2 << 20, 4 * 5);
    let small = hbm(8 << 20, 4 * 64 * 4096);
    let copy = hbm(32 << 20, c.bytes());
    let owned = [a, b, c, routes, small, copy];
    let stock = Fp32Gemm::new(
        64,
        128,
        4096,
        BLayout::Nk,
        Bf16Matrix::new(a.address(), 2 * 64 * 128, 128),
        Bf16Matrix::new(b.address(), 2 * 4096 * 128, 128),
        Fp32Matrix::new(small.address(), small.bytes(), 4096),
    )
    .unwrap();
    let train = CompactTrain::from_fp32(g, routes.subspan(4, 16).unwrap()).unwrap();
    let nodes = |kind, after: Vec<usize>| {
        vec![
            Node {
                op: Operation::Fp32(stock),
                after: vec![],
            },
            Node {
                op: Operation::CompactMme(train.clone()),
                after: vec![0],
            },
            Node {
                op: Operation::Edma(
                    EdmaTransfer::pitched(c, copy, 128, 4 * 8192, [4 * 8192; 2], kind).unwrap(),
                ),
                after,
            },
        ]
    };
    let graph = nodes(Element::F32, vec![1]);
    let d = compile(&graph, &owned, Some(table)).unwrap();
    let plan = d.compact_plan().unwrap();
    assert_eq!((plan.passthrough_wds, plan.compact_wds), (1, 4));
    let runs = plan.validate_caps(KNOWN_CAPS).unwrap();
    assert_eq!(runs.len(), 2);
    assert_eq!(runs[0], G2cfMmeCompactRun::passthrough(1));
    assert_eq!(
        runs[1],
        G2cfMmeCompactRun {
            end: 5,
            ..train.runs()[0]
        }
    );
    // Only images with pitched views accept the table.
    assert!(plan.validate_caps(CAP_ALL).is_err());
    assert!(plan.validate_caps(CAP_ALL | CAP_COMPACT_PITCHES).is_ok());
    // C is FP32 for its readers, which need an edge to the train.
    assert!(compile(&nodes(Element::Bf16, vec![1]), &owned, Some(table)).is_err());
    assert!(compile(&nodes(Element::F32, vec![]), &owned, Some(table)).is_err());
    let inferred = Dag::with_data_dependencies(nodes(Element::F32, vec![]), &owned).unwrap();
    assert_eq!(inferred[2].after, [1]);
    assert!(compile(&graph, &owned, None).is_err());
    for missing in 0..4 {
        let mut owned = owned.to_vec();
        owned.remove(missing);
        assert!(compile(&graph, &owned, Some(table)).is_err());
    }
}
