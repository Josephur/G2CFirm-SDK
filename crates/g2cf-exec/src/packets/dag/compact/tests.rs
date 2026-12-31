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

/// A dense or pitched train over its own spans, with two FP8 runs.
fn train(
    [rows, slots]: [u32; 2],
    [k, n]: [u32; 2],
    input: Input,
    layout: BLayout,
    pad: [u32; 3],
) -> Result<CompactTrain> {
    const COUNT: u32 = 5;
    let width = input.bytes();
    let (b_rows, b_width) = if layout == BLayout::Nk {
        (n, k)
    } else {
        (k, n)
    };
    let pitches = [k + pad[0], b_width + pad[1], n + pad[2]];
    let bytes = |rows: u32, pitch: u32, columns: u32, element: u32| {
        (u64::from(rows - 1) * u64::from(pitch) + u64::from(columns)) * u64::from(element)
    };
    let stride = b_rows * pitches[1] * width;
    let bank = u64::from(COUNT - 1) * u64::from(stride);
    let runs = match input {
        Input::Bf16 => vec![(slots, input)],
        Input::Fp8_143 { .. } => vec![
            (slots / 2, input),
            (
                slots,
                Input::Fp8_143 {
                    bias_a: 7,
                    bias_b: 7,
                },
            ),
        ],
    };
    CompactTrain::with_layout(
        k,
        n,
        rows,
        slots,
        &runs,
        hbm(256 << 20, bytes(rows * slots, pitches[0], k, width)),
        hbm(1 << 30, bank + bytes(b_rows, pitches[1], b_width, width)),
        COUNT,
        stride,
        hbm(512 << 20, bytes(rows * slots, pitches[2], n, 2)),
        hbm(2 << 20, 4 * u64::from(slots)),
        layout,
        pitches,
    )
}

#[test]
fn trains_up_to_64_rows_keep_their_bytes() {
    // FNV-1a over run tables and both engines' descriptors, taken from the
    // revision before slots above 64 rows.
    let hash = |train: &CompactTrain| {
        let mut bytes = Vec::new();
        for run in train.runs() {
            bytes.extend(run.to_le_bytes());
        }
        for plan in train.plans() {
            for engine in 0..2 {
                bytes.extend(plan.descriptor(0, engine, 0).unwrap().to_le_bytes());
            }
        }
        bytes.into_iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
        })
    };
    let mut got = Vec::new();
    for (input, layout, pad) in [
        (Input::Bf16, BLayout::Kn, [0; 3]),
        (Input::Bf16, BLayout::Kn, [64, 128, 192]),
        (INPUT, BLayout::Kn, [0; 3]),
        (INPUT, BLayout::Nk, [128, 256, 64]),
    ] {
        let mut all = 0u64;
        for rows in [1, 2, 16, 33, 63, 64] {
            for size in [
                [256, 256],
                [512, 2048],
                [2048, 1024],
                [4096, 512],
                [8192, 700],
            ] {
                // Gaps in A leave one column tile up to N = 1024.
                if pad[0] == 0 || size[1] <= 1024 {
                    let train = train([rows, 8], size, input, layout, pad).unwrap();
                    all = all.rotate_left(5) ^ hash(&train);
                }
            }
        }
        got.push(all);
    }
    let want = [
        0xbe25_c977_81a6_317c,
        0x53d4_45fc_794b_b3e5,
        0x204c_fbba_811e_f758,
        0x8553_15f5_cb98_d6fe,
    ];
    assert_eq!(got, want, "{got:#x?}");
}

#[test]
fn tall_slots_cover_the_buffers_of_two_short_slots() {
    use BLayout::{Kn, Nk};
    for (size, input, layout, pad) in [
        ([256, 256], Input::Bf16, Kn, [0; 3]),
        ([2048, 1024], Input::Bf16, Kn, [0; 3]),
        ([8192, 1024], Input::Bf16, Kn, [64, 128, 192]),
        ([1024, 4096], Input::Bf16, Kn, [0; 3]),
        ([4096, 1024], INPUT, Kn, [0; 3]),
        ([1024, 4096], INPUT, Nk, [0; 3]),
        ([2048, 700], INPUT, Nk, [128, 256, 64]),
    ] {
        let tall = train([128, 32], size, input, layout, pad).unwrap();
        let short = train([64, 64], size, input, layout, pad).unwrap();
        assert_eq!((tall.rows(), tall.slots()), (128, 32));
        assert_eq!([tall.a(), tall.c()], [short.a(), short.c()]);
        assert_eq!(tall.b_accessed(), short.b_accessed());
        for (a, b) in tall.runs().iter().zip(short.runs()) {
            let want = G2cfMmeCompactRun {
                end: b.end / 2,
                max_rows: 128,
                ..*b
            };
            assert_eq!(*a, want);
        }
        for (slot, plan) in tall.plans().iter().enumerate() {
            assert_eq!(plan.tile_count(), 1);
            let [first, second] = [0, 1].map(|i| short.plans()[2 * slot + i].matrix_spans());
            let [a, b, c] = plan.matrix_spans();
            assert_eq!(b, first[1]);
            for (span, i) in [(a, 0), (c, 2)] {
                assert_eq!(span.0, first[i].0);
                assert_eq!(span.0 + span.1, second[i].0 + second[i].1);
            }
        }
        // Only pitched runs need the extended row limit of the firmware.
        let old = KNOWN_CAPS & !CAP_COMPACT_ROWS_128;
        let pitched = pad != [0; 3] || layout == Nk;
        assert_eq!(
            validate_compact_runs_with_caps(tall.runs(), 32, old).is_err(),
            pitched
        );
        assert_eq!(
            validate_compact_runs_with_caps(short.runs(), 64, old),
            Ok(())
        );
        // Any height up to the limit works, and none above it.
        for rows in [65, 100, 127] {
            assert!(train([rows, 4], size, input, layout, pad).is_ok());
        }
        assert!(train([MAX_COMPACT_ROWS + 1, 4], size, input, layout, pad).is_err());
    }
    // Two engines hold 128 rows by 1024 columns in one walk. A K up to 1024
    // without gaps walks wider products in the same activation.
    assert!(train([128, 4], [2048, 1536], Input::Bf16, Kn, [0; 3]).is_err());
    assert!(train([128, 4], [1024, 2048], Input::Bf16, Kn, [64, 0, 0]).is_err());
}

#[test]
fn early_end_only_changes_the_published_flags() {
    use g2cf_proto::mme_indirect::CTRL_FLAG_COMPACT_EARLY_END;
    let train = train([64, 8], [2048, 1024], Input::Bf16, BLayout::Kn, [0; 3]).unwrap();
    let owned = [train.a(), train.b(), train.c(), train.routes()];
    let nodes = [Node {
        op: Operation::CompactMme(train),
        after: vec![],
    }];
    let base = compile(&nodes, &owned, Some(hbm(6 << 20, 4096))).unwrap();
    let mut early = compile(&nodes, &owned, Some(hbm(6 << 20, 4096))).unwrap();
    early.end_trains_early(EarlyEnd::Never);
    assert_eq!(
        early.compact_plan().unwrap().cfg,
        base.compact_plan().unwrap().cfg
    );
    early.end_trains_early(EarlyEnd::WhereFaster);
    let [old, new] = [&base, &early].map(|d| d.compact_plan().unwrap());
    assert_eq!(old.cfg.flags & CTRL_FLAG_COMPACT_EARLY_END, 0);
    assert_eq!(new.cfg.flags, old.cfg.flags | CTRL_FLAG_COMPACT_EARLY_END);
    let mut cfg = new.cfg;
    cfg.flags = old.cfg.flags;
    assert_eq!(cfg, old.cfg);
    assert!(g2cf_proto::mme_indirect::validate_ctrl_config(&new.cfg).is_ok());
}

/// Pure mirror of firmware `compact_view_bytes()` in `firmware/g2cf-arc-mme/compact_views.h`.
fn firmware_compact_view_bytes(run: &G2cfMmeCompactRun, caps: u32) -> Option<u32> {
    let [lda, ldb, ldc, r3] = run.reserved;
    if r3 != 0 {
        return None;
    }
    let bf16 = run.flags == COMPACT_PITCHED;
    let fp8 = COMPACT_PITCHED | COMPACT_FP8;
    let nk = run.flags == (fp8 | COMPACT_TRANS_B);
    let max_rows = if caps & CAP_COMPACT_ROWS_128 != 0 {
        128
    } else {
        64
    };
    if (!bf16 && run.flags != fp8 && !nk)
        || run.k == 0
        || run.k > 8192
        || (run.k & if bf16 { 63 } else { 127 }) != 0
        || run.n == 0
        || run.n > 4096
        || run.max_rows == 0
        || run.max_rows > max_rows
        || lda < run.k
        || ldc < run.n
        || lda > G2CF_MME_MAX_DIM_V2
        || ldb > G2CF_MME_MAX_DIM_V2
        || ldc > G2CF_MME_MAX_DIM_V2
    {
        return None;
    }
    let (width, height) = if nk { (run.k, run.n) } else { (run.n, run.k) };
    if ldb < width {
        return None;
    }
    let elements = (height - 1) * ldb + width;
    Some(if bf16 { 2 * elements } else { elements })
}

/// Simulate firmware `build_compact()` patching on a static descriptor template
/// and assert bit-for-bit equality against a direct stock `Fp32Gemm` descriptor.
fn assert_fp32_descriptor_parity(
    train: &CompactTrain,
    input: Input,
    [lda, ldb, ldc]: [u32; 3],
    b_layout: BLayout,
    expert_id: u32,
) {
    // Register offsets from 0xb008 (MME_REG_BASE_ADDR_B, A/C validElements[1], FP8_BIAS).
    const B: usize = 6;
    const A_ROWS: usize = 15;
    const C_ROWS: usize = 59;
    const FP8_BIAS: usize = 164;

    let width = input.bytes();
    let logical_slots = train.logical_slots();
    let col_tiles = train.col_tiles();
    let rows = train.rows();
    let k = train.k();
    let n = train.n();
    let (b_rows, b_width) = if b_layout == BLayout::Nk {
        (n, k)
    } else {
        (k, n)
    };
    let a_used = (u64::from(rows - 1) * u64::from(lda) + u64::from(k)) * u64::from(width);
    let b_used = (u64::from(b_rows - 1) * u64::from(ldb) + u64::from(b_width)) * u64::from(width);
    let c_used = (u64::from(rows - 1) * u64::from(ldc) + u64::from(n)) * 4;
    let a_step = u64::from(rows) * u64::from(lda) * u64::from(width);
    let c_step = u64::from(rows) * u64::from(ldc) * 4;
    let b_expert = train.b().address() + u64::from(expert_id) * u64::from(train.stride_bytes());

    let word = G2cfMmeCompactSlot {
        expert_id: expert_id as u16,
        m_rows: rows as u16,
    };

    assert_eq!(train.runs().len(), col_tiles as usize);
    assert_eq!(train.plans().len(), train.slots() as usize);
    for (col, run) in train.runs().iter().enumerate() {
        assert_eq!(run.end, (col as u32 + 1) * logical_slots);
        assert_eq!(run.count, train.count());
        assert_eq!(run.stride_bytes, train.stride_bytes());
        assert_eq!(run.k, k);
        assert_eq!(run.max_rows, rows);
        assert_eq!(word.validate(run), Ok(()));

        // Verify exact firmware view byte extent when pitched.
        if run.flags & COMPACT_PITCHED != 0 {
            let view_bytes = firmware_compact_view_bytes(run, KNOWN_CAPS).unwrap();
            assert!(run.stride_bytes >= view_bytes);
            let run_span = u64::from(run.count - 1) * u64::from(run.stride_bytes)
                + u64::from(view_bytes);
            assert!(run.b[0] + run_span <= train.b_accessed().address() + train.b_accessed().bytes());
        } else {
            let dense_bytes = u64::from(k) * u64::from(n) * u64::from(width);
            let run_span =
                u64::from(run.count - 1) * u64::from(run.stride_bytes) + dense_bytes;
            assert!(run.b[0] + run_span <= train.b_accessed().address() + train.b_accessed().bytes());
        }

        let (clip_a, clip_c) = if run.flags & COMPACT_PITCHED != 0 {
            (run.reserved[0], run.reserved[2])
        } else {
            (run.k, run.n)
        };
        assert_eq!((clip_a, clip_c), (lda, ldc));

        for slot in [0, logical_slots - 1] {
            let wd = col as u32 * logical_slots + slot;
            let src = train.a().address() + u64::from(slot) * a_step;
            let dst = train.c().address() + u64::from(slot) * c_step;
            let stock = match input {
                Input::Bf16 => Fp32Gemm::new(
                    rows,
                    k,
                    n,
                    b_layout,
                    Bf16Matrix::new(src, a_used, lda),
                    Bf16Matrix::new(b_expert, b_used, ldb),
                    Fp32Matrix::new(dst, c_used, ldc),
                )
                .unwrap(),
                Input::Fp8_143 { bias_a, bias_b } => Fp32Gemm::fp8_143(
                    rows,
                    k,
                    n,
                    b_layout,
                    Fp8Matrix::new(src, a_used, lda, bias_a),
                    Fp8Matrix::new(b_expert, b_used, ldb, bias_b),
                    Fp32Matrix::new(dst, c_used, ldc),
                )
                .unwrap(),
            };
            // For FP8 short-row (rows == 128) with non-default biases, stock
            // Fp32Gemm only enables or_short_rows() on (7, 7); compare against
            // neutral (7, 7) with patched bias register.
            let stock_ref = match input {
                Input::Fp8_143 { bias_a, bias_b }
                    if rows > 64 && (bias_a != 7 || bias_b != 7) =>
                {
                    Fp32Gemm::fp8_143(
                        rows,
                        k,
                        n,
                        b_layout,
                        Fp8Matrix::new(src, a_used, lda, 7),
                        Fp8Matrix::new(b_expert, b_used, ldb, 7),
                        Fp32Matrix::new(dst, c_used, ldc),
                    )
                    .unwrap()
                }
                _ => stock,
            };
            assert_eq!(stock_ref.tile_count(), col_tiles);

            for engine in 0..2 {
                let template = train.plans()[wd as usize];
                let mut words = *template.descriptor(0, engine, 0).unwrap().words();
                if width == 1 {
                    // Static templates must always keep neutral (7, 7) bias.
                    assert_eq!(words[FP8_BIAS], 0x77);
                }
                let bank = run.b[engine as usize]
                    + u64::from(word.expert_id) * u64::from(run.stride_bytes);
                words[B] = bank as u32;
                words[B + 1] = (bank >> 32) as u32;
                words[A_ROWS] = u32::from(word.m_rows) * clip_a;
                words[C_ROWS] = u32::from(word.m_rows) * clip_c;
                if run.fp8_bias != 0 {
                    words[FP8_BIAS] = run.fp8_bias;
                }
                let mut expected = *stock_ref.descriptor(col as u32, engine, 0).unwrap().words();
                if run.fp8_bias != 0 {
                    expected[FP8_BIAS] = run.fp8_bias;
                }
                assert_eq!(
                    words, expected,
                    "k={k} n={n} rows={rows} layout={b_layout:?} col={col} slot={slot} id={expert_id} eng={engine}"
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn fp32_strided_spans(
    k: u32,
    n: u32,
    rows: u32,
    logical_slots: u32,
    input: Input,
    b_layout: BLayout,
    [lda, ldb, ldc]: [u32; 3],
    count: u32,
    sram_b: bool,
) -> (Span, Span, u32, Span, Span) {
    let width = input.bytes();
    let (b_rows, b_width) = if b_layout == BLayout::Nk {
        (n, k)
    } else {
        (k, n)
    };
    let extent = |h: u32, pitch: u32, cols: u32, elem: u32| {
        (u64::from(h - 1) * u64::from(pitch) + u64::from(cols)) * u64::from(elem)
    };
    let matrix_bytes = extent(b_rows, ldb, b_width, width);
    let stride_bytes = u32::try_from(matrix_bytes.next_multiple_of(128)).unwrap();
    let bank_bytes = u64::from(count - 1) * u64::from(stride_bytes) + matrix_bytes;
    let total_rows = logical_slots * rows;
    let a = hbm(256 << 20, extent(total_rows, lda, k, width));
    let b = if sram_b {
        Arena::sram(SRAM_SIZE)
            .unwrap()
            .backing()
            .subspan(0, bank_bytes)
            .unwrap()
    } else {
        hbm(1 << 30, bank_bytes)
    };
    let c = hbm(512 << 20, extent(total_rows, ldc, n, 4));
    // Route length depends on col_tiles, derived cleanly by a probe Fp32Gemm.
    let probe = match input {
        Input::Bf16 => Fp32Gemm::new(
            rows,
            k,
            n,
            b_layout,
            Bf16Matrix::new(a.address(), extent(rows, lda, k, width), lda),
            Bf16Matrix::new(b.address(), matrix_bytes, ldb),
            Fp32Matrix::new(c.address(), extent(rows, ldc, n, 4), ldc),
        )
        .unwrap(),
        Input::Fp8_143 { .. } => Fp32Gemm::fp8_143(
            rows,
            k,
            n,
            b_layout,
            Fp8Matrix::new(a.address(), extent(rows, lda, k, width), lda, 7),
            Fp8Matrix::new(b.address(), matrix_bytes, ldb, 7),
            Fp32Matrix::new(c.address(), extent(rows, ldc, n, 4), ldc),
        )
        .unwrap(),
    };
    let col_tiles = probe.tile_count();
    let routes = hbm(2 << 20, u64::from(logical_slots * col_tiles) * 4);
    (a, b, stride_bytes, c, routes)
}

#[test]
fn fp32_with_layout_fp8_sram_b_single_and_multi_tile_descriptor_parity() {
    use BLayout::{Kn, Nk};
    let fp8_custom = INPUT; // bias_a = 3, bias_b = 11 -> 0xb3
    let fp8_neutral = Input::Fp8_143 {
        bias_a: 7,
        bias_b: 7,
    };

    type Fp8Case<'a> = ([u32; 3], BLayout, Input, bool, u32, &'a [u32]);
    // Single-tile, exact-multiple multi-tile, and partial tail-tile shapes
    // across rows = 2, 4, 8, 16, 32, 64, 128 in both Kn and Nk.
    let cases: &[Fp8Case<'_>] = &[
        // Small single-tile across all short row heights in SRAM-B.
        ([1536, 256, 2], Kn, fp8_custom, true, 4, &[256]),
        ([1536, 256, 4], Nk, fp8_custom, true, 4, &[256]),
        ([1536, 256, 8], Kn, fp8_neutral, true, 4, &[256]),
        ([1536, 256, 16], Nk, fp8_custom, true, 4, &[256]),
        ([1536, 256, 32], Kn, fp8_custom, true, 4, &[256]),
        ([1536, 256, 64], Nk, fp8_custom, true, 4, &[256]),
        // n = 1536: rows=32 is 1 tile (1536); rows=64 is 2 tiles (1024 + 512 tail);
        // rows=128 Kn dense uses is_short_rows() -> 1 tile (1536).
        ([1536, 1536, 32], Kn, fp8_custom, true, 4, &[1536]),
        ([1536, 1536, 64], Kn, fp8_custom, true, 4, &[1024, 512]),
        ([1536, 1536, 64], Nk, fp8_custom, true, 4, &[1024, 512]),
        ([1536, 1536, 128], Kn, fp8_custom, true, 4, &[1536]),
        // n = 2048: rows=32 -> 1 tile; rows=64 -> 2 x 1024; rows=128 Kn -> 1 tile.
        ([1536, 2048, 32], Nk, fp8_neutral, true, 4, &[2048]),
        ([1536, 2048, 64], Kn, fp8_custom, true, 4, &[1024, 1024]),
        ([1536, 2048, 64], Nk, fp8_custom, true, 4, &[1024, 1024]),
        ([1536, 2048, 128], Kn, fp8_neutral, true, 4, &[2048]),
        // n = 4352 with k = 256: tail-tile 4096 + 256 across both rows=32 and rows=64.
        ([256, 4352, 32], Kn, fp8_custom, true, 4, &[4096, 256]),
        ([256, 4352, 32], Nk, fp8_custom, true, 4, &[4096, 256]),
        ([256, 4352, 64], Kn, fp8_custom, true, 4, &[4096, 256]),
        ([256, 4352, 64], Nk, fp8_custom, true, 4, &[4096, 256]),
        // n = 7168: rows=32 -> 4096 + 3072 tail; rows=64 -> 7 x 1024; rows=128 Kn -> 1 tile.
        ([1536, 7168, 32], Kn, fp8_custom, true, 3, &[4096, 3072]),
        ([1536, 7168, 32], Nk, fp8_custom, true, 3, &[4096, 3072]),
        ([1536, 7168, 64], Kn, fp8_custom, true, 3, &[1024; 7]),
        ([1536, 7168, 64], Nk, fp8_custom, true, 3, &[1024; 7]),
        ([1536, 7168, 128], Kn, fp8_neutral, true, 3, &[7168]),
        // k = 7168, n = 1536: rows=32,64 -> 1024 + 512 tail; rows=128 Kn -> 1 tile.
        ([7168, 1536, 32], Kn, fp8_custom, true, 3, &[1024, 512]),
        ([7168, 1536, 64], Nk, fp8_custom, true, 3, &[1024, 512]),
        ([7168, 1536, 128], Kn, fp8_neutral, true, 3, &[1536]),
        // HBM-B multi-tile bank check as well.
        ([1536, 7168, 64], Nk, fp8_custom, false, 8, &[1024; 7]),
    ];

    for &([k, n, rows], layout, input, sram_b, count, want_tile_ns) in cases {
        let col_tiles = want_tile_ns.len() as u32;
        let max_logical = 64 / col_tiles;
        let ldb = if layout == Nk { k } else { n };
        let pitches = [k, ldb, n];
        for logical_slots in [1, max_logical.min(4), max_logical] {
            let (a, b, stride, c, routes) = fp32_strided_spans(
                k,
                n,
                rows,
                logical_slots,
                input,
                layout,
                pitches,
                count,
                sram_b,
            );
            let train = CompactTrain::fp32_with_layout(
                k,
                n,
                rows,
                logical_slots,
                input,
                a,
                b,
                count,
                stride,
                c,
                routes,
                layout,
                pitches,
            )
            .unwrap();
            assert_eq!(train.k(), k);
            assert_eq!(train.n(), n);
            assert_eq!(train.rows(), rows);
            assert_eq!(train.logical_slots(), logical_slots);
            assert_eq!(train.col_tiles(), col_tiles);
            assert_eq!(train.slots(), logical_slots * col_tiles);
            assert_eq!(train.run_records(), col_tiles as usize);
            assert!(train.stores_fp32());
            assert!(train.product().is_none());
            assert_eq!(train.b_layout(), layout);
            assert_eq!(train.row_strides(), pitches);
            let got_ns: Vec<u32> = train.runs().iter().map(|r| r.n).collect();
            assert_eq!(got_ns, want_tile_ns);
            let pitched = col_tiles > 1 || layout == Nk;
            for (col, run) in train.runs().iter().enumerate() {
                let want_flags = if pitched {
                    COMPACT_FP8
                        | COMPACT_PITCHED
                        | if layout == Nk { COMPACT_TRANS_B } else { 0 }
                } else {
                    COMPACT_FP8
                };
                assert_eq!(run.flags, want_flags);
                let col_start = want_tile_ns[..col].iter().sum::<u32>();
                let want_b_off = if layout == Nk {
                    u64::from(col_start) * u64::from(ldb)
                } else {
                    u64::from(col_start)
                };
                assert_eq!(run.b, [b.address() + want_b_off; 2]);
                assert_eq!(run.b[0] % 128, 0);
                if pitched {
                    assert_eq!(run.reserved, [k, ldb, n, 0]);
                } else {
                    assert_eq!(run.reserved, [0; 4]);
                }
            }
            assert_fp32_descriptor_parity(&train, input, pitches, layout, 0);
            assert_fp32_descriptor_parity(&train, input, pitches, layout, count - 1);
        }
    }

    // Also verify pitched FP8 Kn and Nk with extra row strides in SRAM-B.
    for (layout, pitches) in [
        (Kn, [256 + 128, 1536 + 256, 1536 + 64]),
        (Nk, [256 + 128, 256 + 128, 1536 + 64]),
    ] {
        let (k, n, rows, logical_slots, count) = (256, 1536, 32, 4, 3);
        let (a, b, stride, c, routes) = fp32_strided_spans(
            k,
            n,
            rows,
            logical_slots,
            fp8_custom,
            layout,
            pitches,
            count,
            true,
        );
        let train = CompactTrain::fp32_with_layout(
            k,
            n,
            rows,
            logical_slots,
            fp8_custom,
            a,
            b,
            count,
            stride,
            c,
            routes,
            layout,
            pitches,
        )
        .unwrap();
        assert_eq!(train.col_tiles(), 2); // lda > k drops standard tile_width to 1024 -> 1024 + 512.
        assert_eq!(train.runs()[0].n, 1024);
        assert_eq!(train.runs()[1].n, 512);
        assert_eq!(train.runs()[0].reserved, [pitches[0], pitches[1], pitches[2], 0]);
        assert_fp32_descriptor_parity(&train, fp8_custom, pitches, layout, 2);
    }
}

#[test]
fn fp32_with_layout_bf16_hbm_and_sram_b_kn_and_nk_descriptor_parity() {
    use BLayout::{Kn, Nk};
    type Bf16Case<'a> = ([u32; 3], BLayout, bool, [u32; 3], &'a [u32]);
    let cases: &[Bf16Case<'_>] = &[
        ([256, 256, 16], Kn, false, [256, 256, 256], &[256]),
        ([256, 256, 32], Kn, true, [256, 256, 256], &[256]),
        ([256, 256, 32], Nk, true, [256, 256, 256], &[256]),
        ([1536, 1536, 64], Kn, false, [1536, 1536, 1536], &[1024, 512]),
        ([1536, 1536, 64], Kn, true, [1536, 1536, 1536], &[1024, 512]),
        ([1536, 1536, 64], Nk, false, [1536, 1536, 1536], &[1024, 512]),
        ([1536, 1536, 64], Nk, true, [1536, 1536, 1536], &[1024, 512]),
        ([256, 4352, 32], Kn, true, [256, 4352, 4352], &[4096, 256]),
        ([256, 4352, 32], Nk, false, [256, 256, 4352], &[4096, 256]),
        ([1536, 7168, 32], Nk, false, [1536, 1536, 7168], &[4096, 3072]),
        ([1536, 2048, 128], Kn, true, [1536, 2048, 2048], &[2048]),
        ([1536, 7168, 128], Kn, false, [1536, 7168, 7168], &[7168]),
        // Pitched BF16 Kn (with extra lda, ldb, ldc).
        ([256, 1536, 32], Kn, true, [320, 1664, 1600], &[1024, 512]),
        // BF16 Nk with pitched lda and ldc (ldb == k required by firmware).
        ([256, 1536, 32], Nk, true, [320, 256, 1600], &[1024, 512]),
    ];

    for &([k, n, rows], layout, sram_b, pitches, want_tile_ns) in cases {
        let count = 3;
        let logical_slots = 4;
        let (a, b, stride, c, routes) = fp32_strided_spans(
            k,
            n,
            rows,
            logical_slots,
            Input::Bf16,
            layout,
            pitches,
            count,
            sram_b,
        );
        let train = CompactTrain::fp32_with_layout(
            k,
            n,
            rows,
            logical_slots,
            Input::Bf16,
            a,
            b,
            count,
            stride,
            c,
            routes,
            layout,
            pitches,
        )
        .unwrap();
        let got_ns: Vec<u32> = train.runs().iter().map(|r| r.n).collect();
        assert_eq!(got_ns, want_tile_ns);
        let pitched = want_tile_ns.len() > 1 || layout == Nk || pitches != [k, n, n];
        for (col, run) in train.runs().iter().enumerate() {
            assert_eq!(run.fp8_bias, 0);
            if pitched {
                assert_eq!(run.flags, COMPACT_PITCHED);
                let want_ldb = if layout == Nk { run.n } else { pitches[1] };
                assert_eq!(run.reserved, [pitches[0], want_ldb, pitches[2], 0]);
            } else {
                assert_eq!(run.flags, 0);
                assert_eq!(run.reserved, [0; 4]);
            }
            let col_start = want_tile_ns[..col].iter().sum::<u32>();
            let want_b_off = if layout == Nk {
                u64::from(col_start) * u64::from(pitches[1]) * 2
            } else {
                u64::from(col_start) * 2
            };
            assert_eq!(run.b, [b.address() + want_b_off; 2]);
        }
        assert_fp32_descriptor_parity(&train, Input::Bf16, pitches, layout, 0);
        assert_fp32_descriptor_parity(&train, Input::Bf16, pitches, layout, count - 1);
    }
}

#[test]
fn fp32_with_layout_dag_compilation_dataflow_caps_and_passthrough() {
    let sram = Arena::sram(SRAM_SIZE).unwrap().backing();
    let (k, n, rows, logical_slots, count) = (1536, 1536, 64, 4, 2);
    let pitches = [k, k, n]; // BLayout::Nk
    let b_matrix_bytes = u64::from(n) * u64::from(k);
    let stride = u32::try_from(b_matrix_bytes).unwrap();
    let b_bytes = u64::from(count) * b_matrix_bytes;
    let a = hbm(256 << 20, u64::from(logical_slots * rows) * u64::from(k));
    let b = sram.subspan(0, b_bytes).unwrap();
    let b_src = hbm(320 << 20, b_bytes);
    let c = hbm(512 << 20, u64::from(logical_slots * rows) * u64::from(n) * 4);
    let c_copy = hbm(544 << 20, c.bytes());
    let stock_a = hbm(600 << 20, 2 * 64 * 128);
    let stock_b = hbm(602 << 20, 2 * 128 * 128);
    let stock_c0 = hbm(604 << 20, 4 * 64 * 128);
    let stock_c1 = hbm(606 << 20, 4 * 64 * 128);
    // 1 stock WD before + 8 train WDs (4 logical * 2 col_tiles) + 1 stock WD after = 10 WDs.
    let all_routes = hbm(2 << 20, 10 * 4);
    let train_routes = all_routes.subspan(4, 8 * 4).unwrap();
    let table = hbm(6 << 20, 4096);

    let stock_before = Fp32Gemm::new(
        64,
        128,
        128,
        BLayout::Nk,
        Bf16Matrix::new(stock_a.address(), stock_a.bytes(), 128),
        Bf16Matrix::new(stock_b.address(), stock_b.bytes(), 128),
        Fp32Matrix::new(stock_c0.address(), stock_c0.bytes(), 128),
    )
    .unwrap();
    let stock_after = Fp32Gemm::new(
        64,
        128,
        128,
        BLayout::Nk,
        Bf16Matrix::new(stock_a.address(), stock_a.bytes(), 128),
        Bf16Matrix::new(stock_b.address(), stock_b.bytes(), 128),
        Fp32Matrix::new(stock_c1.address(), stock_c1.bytes(), 128),
    )
    .unwrap();
    let train = CompactTrain::fp32_with_layout(
        k,
        n,
        rows,
        logical_slots,
        INPUT,
        a,
        b,
        count,
        stride,
        c,
        train_routes,
        BLayout::Nk,
        pitches,
    )
    .unwrap();
    assert_eq!(train.slots(), 8);
    assert_eq!(train.col_tiles(), 2);

    let owned = [
        a, sram, b_src, c, c_copy, stock_a, stock_b, stock_c0, stock_c1, all_routes,
    ];
    let make_graph = |c_elem: Element, b_elem: Element, explicit: bool| {
        vec![
            Node {
                op: Operation::Fp32(stock_before),
                after: vec![],
            },
            Node {
                op: Operation::Edma(
                    EdmaTransfer::linear(b_src, b, u32::try_from(b_bytes).unwrap(), b_elem)
                        .unwrap(),
                ),
                after: vec![],
            },
            Node {
                op: Operation::CompactMme(train.clone()),
                after: if explicit { vec![0, 1] } else { vec![0] },
            },
            Node {
                op: Operation::Fp32(stock_after),
                after: vec![2],
            },
            Node {
                op: Operation::Edma(
                    EdmaTransfer::linear(c, c_copy, u32::try_from(c.bytes()).unwrap(), c_elem)
                        .unwrap(),
                ),
                after: if explicit { vec![2] } else { vec![] },
            },
        ]
    };

    // Inferred dependencies catch both SRAM-B producer and 4-byte F32 C consumer.
    let inferred = Dag::with_data_dependencies(
        make_graph(Element::F32, Element::Fp8_143, false),
        &owned,
    )
    .unwrap();
    assert_eq!(inferred[2].after, [0, 1]);
    assert_eq!(inferred[4].after, [2]);
    let dag = compile(&inferred, &owned, Some(table)).unwrap();
    let plan = dag.compact_plan().unwrap();
    assert_eq!(
        (plan.total_mme_wds, plan.compact_wds, plan.passthrough_wds),
        (10, 8, 2)
    );
    assert_eq!(
        plan.cfg.router_hbm_off,
        DagCompactPlan::router_hbm_off(all_routes.address())
    );
    assert!(plan.proves_passthrough(0, 1));
    assert!(!plan.proves_passthrough(1, 8));
    assert!(plan.proves_passthrough(9, 1));

    // Sealed run table matches shifted column-tile runs + passthrough brackets.
    let runs = plan.validate_caps(KNOWN_CAPS).unwrap();
    assert_eq!(runs.len(), 4);
    assert_eq!(runs[0], G2cfMmeCompactRun::passthrough(1));
    assert_eq!(
        runs[1],
        G2cfMmeCompactRun {
            end: 5,
            ..train.runs()[0]
        }
    );
    assert_eq!(
        runs[2],
        G2cfMmeCompactRun {
            end: 9,
            ..train.runs()[1]
        }
    );
    assert_eq!(runs[3], G2cfMmeCompactRun::passthrough(10));

    // Capability gating: requires both CAP_COMPACT_SRAM_B and CAP_COMPACT_PITCHES.
    assert!(plan.validate_caps(CAP_ALL).is_err());
    assert!(plan.validate_caps(KNOWN_CAPS & !CAP_COMPACT_SRAM_B).is_err());
    assert!(plan.validate_caps(KNOWN_CAPS & !CAP_COMPACT_PITCHES).is_err());
    assert!(plan.validate_caps(0x7fff).is_ok());

    // Wrong element type on C (2-byte Bf16 instead of 4-byte F32) or on B fails closed.
    assert!(compile(&make_graph(Element::Bf16, Element::Fp8_143, true), &owned, Some(table)).is_err());
    assert!(compile(&make_graph(Element::F32, Element::U8, true), &owned, Some(table)).is_err());
    // Missing edge from C writer fails closed.
    assert!(compile(&make_graph(Element::F32, Element::Fp8_143, false), &owned, Some(table)).is_err());

    // Dense 128-row short-row train (n = 7168 > 4096) in SRAM-B compiles and
    // validates cleanly under CAP_ALL | CAP_COMPACT_SRAM_B, refusing missing SRAM-B.
    let (a128, b128, s128, c128, r128) = fp32_strided_spans(
        1536,
        7168,
        128,
        2,
        Input::Fp8_143 {
            bias_a: 7,
            bias_b: 7,
        },
        BLayout::Kn,
        [1536, 7168, 7168],
        2,
        true,
    );
    let t128 = CompactTrain::fp32_with_layout(
        1536,
        7168,
        128,
        2,
        Input::Fp8_143 {
            bias_a: 7,
            bias_b: 7,
        },
        a128,
        b128,
        2,
        s128,
        c128,
        r128,
        BLayout::Kn,
        [1536, 7168, 7168],
    )
    .unwrap();
    let d128 = compile(
        &[Node {
            op: Operation::CompactMme(t128),
            after: vec![],
        }],
        &[a128, sram, c128, r128],
        Some(table),
    )
    .unwrap();
    let p128 = d128.compact_plan().unwrap();
    assert!(p128.validate_caps(CAP_ALL).is_err());
    assert!(p128.validate_caps(CAP_ALL | CAP_COMPACT_SRAM_B).is_ok());
    assert!(p128.validate_caps(0x7fff).is_ok());
}

#[test]
fn fp32_with_layout_sram_b_double_buffering_reuse_and_refusals() {
    use crate::packets::dag::CompactOwner;

    let sram = Arena::sram(SRAM_SIZE).unwrap().backing();
    let (k, n, rows, logical_slots, count) = (1536, 1536, 64, 2, 2);
    let pitches = [k, n, n];
    let bank_bytes = u64::from(count) * u64::from(k) * u64::from(n);
    let stride = u32::try_from(u64::from(k) * u64::from(n)).unwrap();
    // Two disjoint SRAM-B ping-pong banks inside the 48 MiB SRAM arena.
    let bank0 = sram.subspan(0, bank_bytes).unwrap();
    let bank1 = sram.subspan(bank_bytes.next_multiple_of(4096), bank_bytes).unwrap();
    let src0 = hbm(128 << 20, bank_bytes);
    let src1 = hbm(144 << 20, bank_bytes);
    let src2 = hbm(160 << 20, bank_bytes);
    let a = hbm(256 << 20, u64::from(logical_slots * rows) * u64::from(k));
    let c0 = hbm(512 << 20, u64::from(logical_slots * rows) * u64::from(n) * 4);
    let c1 = hbm(520 << 20, c0.bytes());
    let c2 = hbm(528 << 20, c0.bytes());
    // 3 waves * (2 logical * 2 col_tiles = 4 WDs) = 12 route words.
    let all_routes = hbm(2 << 20, 12 * 4);
    let make_train = |bank, c, wave: u64| {
        CompactTrain::fp32_with_layout(
            k,
            n,
            rows,
            logical_slots,
            INPUT,
            a,
            bank,
            count,
            stride,
            c,
            all_routes.subspan(wave * 16, 16).unwrap(),
            BLayout::Kn,
            pitches,
        )
        .unwrap()
    };
    let t0 = make_train(bank0, c0, 0);
    let t1 = make_train(bank1, c1, 1);
    let t2 = make_train(bank0, c2, 2);
    assert!(t0.product().is_none());

    let copy_bank = |src, dst| {
        Operation::Edma(
            EdmaTransfer::linear(src, dst, u32::try_from(bank_bytes).unwrap(), Element::Fp8_143)
                .unwrap(),
        )
    };
    let owned = [a, sram, src0, src1, src2, c0, c1, c2, all_routes];
    // Wave 0 fills bank0 -> t0 reads bank0; Wave 1 fills bank1 -> t1 reads bank1;
    // Wave 2 refills bank0 explicitly ordered after t0 (WAR reuse) -> t2 reads bank0.
    let nodes = vec![
        Node { op: copy_bank(src0, bank0), after: vec![] },
        Node { op: Operation::CompactMme(t0.clone()), after: vec![] },
        Node { op: copy_bank(src1, bank1), after: vec![] },
        Node { op: Operation::CompactMme(t1), after: vec![1] },
        Node { op: copy_bank(src2, bank0), after: vec![1] },
        Node { op: Operation::CompactMme(t2), after: vec![3] },
    ];
    let inferred = Dag::with_tiled_reuse(nodes, &owned, &[bank0]).unwrap();
    assert!(inferred[1].after.contains(&0));
    assert!(inferred[3].after.contains(&2));
    assert!(inferred[5].after.contains(&4));

    let pool = SyncPool::new(0x1000_007f_fc50_0000, 512, 8, 640, 24).unwrap();
    let table = hbm(6 << 20, 4096);
    // Refused without reuse declaration!
    assert_eq!(
        compile(&inferred, &owned, Some(table)).err(),
        Some(PacketError::Address)
    );
    // Compiles cleanly with declared SRAM-B reuse.
    let dag = Dag::compile(
        &crate::packets::dag::GraphNodes::plain(&inferred).reusing(&[bank0]),
        &owned,
        hbm(0, 1 << 20),
        &[],
        &pool,
        None,
        Signaling::Fused {
            table: Some(table),
            depth: 128,
            policy: Fusion::FastSync,
        },
    )
    .unwrap();
    assert_eq!(dag.compact_plan().unwrap().compact_wds, 12);

    // Also verify Dag::new_tiled_mixed_routed_reusing with alternating SRAM-B
    // banks written by stock Gemm/Fp32 or TPC-free reuse chains: two Fp32Gemm
    // producers writing SRAM-B? No: test CompactOwner::new_tiled_mixed_routed_reusing
    // with fp32_with_layout directly (without eDMA) to prove TiledMixed compiles
    // multi-tile fp32_with_layout with SRAM-B!
    let owner = CompactOwner {
        table,
        depth: 128,
        caps: KNOWN_CAPS,
    };
    let tiled_only = vec![
        Node { op: Operation::CompactMme(t0.clone()), after: vec![] },
        Node {
            op: Operation::CompactMme(make_train(bank1, c1, 1)),
            after: vec![0],
        },
    ];
    let tiled_dag = Dag::new_tiled_mixed_routed_reusing(
        &tiled_only,
        &[a, sram, c0, c1, all_routes],
        &[bank0],
        hbm(0, 1 << 20),
        &[],
        &pool,
        owner,
    )
    .unwrap();
    assert_eq!(tiled_dag.compact_plan().unwrap().compact_wds, 8);

    // Refusals: reusing C or routes must fail closed with PacketError::RoutedReuse.
    let single = vec![Node {
        op: Operation::CompactMme(t0),
        after: vec![],
    }];
    assert_eq!(
        Dag::with_tiled_reuse(single.clone(), &owned, &[c0]).err(),
        Some(PacketError::RoutedReuse)
    );
    assert_eq!(
        Dag::with_tiled_reuse(single, &owned, &[all_routes.subspan(0, 16).unwrap()]).err(),
        Some(PacketError::RoutedReuse)
    );
}

#[test]
fn fp32_with_layout_fail_closed_negatives() {
    use BLayout::{Kn, Nk};
    let sram = Arena::sram(SRAM_SIZE).unwrap().backing();
    let (k, n, rows, logical_slots, count) = (1536, 1536, 64, 4, 2);
    let pitches = [k, n, n];
    let (a, b, stride, c, routes) = fp32_strided_spans(
        k,
        n,
        rows,
        logical_slots,
        INPUT,
        Kn,
        pitches,
        count,
        true,
    );
    // Baseline succeeds.
    assert!(
        CompactTrain::fp32_with_layout(
            k, n, rows, logical_slots, INPUT, a, b, count, stride, c, routes, Kn, pitches
        )
        .is_ok()
    );

    // 1. Out-of-bounds SRAM-B (1 byte short).
    assert_eq!(
        CompactTrain::fp32_with_layout(
            k,
            n,
            rows,
            logical_slots,
            INPUT,
            a,
            b.subspan(0, b.bytes() - 1).unwrap(),
            count,
            stride,
            c,
            routes,
            Kn,
            pitches,
        )
        .err(),
        Some(PacketError::Address)
    );

    // 2. Out-of-bounds / wrong-size C: explicitly verify 2-byte BF16 C size is refused!
    let c_bf16_size = hbm(512 << 20, c.bytes() / 2);
    for bad_c in [
        c_bf16_size,
        hbm(512 << 20, c.bytes() - 4),
        hbm(512 << 20, c.bytes() + 4),
    ] {
        assert_eq!(
            CompactTrain::fp32_with_layout(
                k, n, rows, logical_slots, INPUT, a, b, count, stride, bad_c, routes, Kn, pitches
            )
            .err(),
            Some(PacketError::Address)
        );
    }

    // 3. Unaligned B base and unaligned stride_bytes.
    let b_unaligned = sram.subspan(64, b.bytes()).unwrap();
    assert_eq!(
        CompactTrain::fp32_with_layout(
            k, n, rows, logical_slots, INPUT, a, b_unaligned, count, stride, c, routes, Kn, pitches
        )
        .err(),
        Some(PacketError::Alignment)
    );
    assert_eq!(
        CompactTrain::fp32_with_layout(
            k,
            n,
            rows,
            logical_slots,
            INPUT,
            a,
            sram.subspan(0, b.bytes() + 128).unwrap(),
            count,
            stride + 64,
            c,
            routes,
            Kn,
            pitches,
        )
        .err(),
        Some(PacketError::Alignment)
    );

    // 4. stride_bytes smaller than one matrix extent.
    assert_eq!(
        CompactTrain::fp32_with_layout(
            k,
            n,
            rows,
            logical_slots,
            INPUT,
            a,
            b,
            count,
            stride - 128,
            c,
            routes,
            Kn,
            pitches,
        )
        .err(),
        Some(PacketError::Alignment)
    );

    // 5. logical_slots * col_tiles > 64 and logical_slots == 0.
    // col_tiles == 2 -> logical_slots == 33 yields 66 > 64 WDs.
    let a33 = hbm(256 << 20, u64::from(33 * rows) * u64::from(k));
    let c33 = hbm(512 << 20, u64::from(33 * rows) * u64::from(n) * 4);
    let r33 = hbm(2 << 20, 66 * 4);
    assert_eq!(
        CompactTrain::fp32_with_layout(
            k, n, rows, 33, INPUT, a33, b, count, stride, c33, r33, Kn, pitches
        )
        .err(),
        Some(PacketError::Job)
    );
    assert_eq!(
        CompactTrain::fp32_with_layout(
            k, n, rows, 0, INPUT, a, b, count, stride, c, routes, Kn, pitches
        )
        .err(),
        Some(PacketError::Job)
    );
    // col_tiles == 7 (k=1536, n=7168, rows=64) -> logical_slots == 10 yields 70 > 64.
    let a10 = hbm(256 << 20, 10u64 * 64 * 1536);
    let b7 = sram.subspan(0, 1536 * 7168).unwrap();
    let c10 = hbm(512 << 20, 10u64 * 64 * 7168 * 4);
    let r10 = hbm(2 << 20, 70 * 4);
    assert_eq!(
        CompactTrain::fp32_with_layout(
            1536,
            7168,
            64,
            10,
            INPUT,
            a10,
            b7,
            1,
            1536 * 7168,
            c10,
            r10,
            Kn,
            [1536, 7168, 7168],
        )
        .err(),
        Some(PacketError::Job)
    );

    // 6. Invalid rows: 0, 65, 100, 127, 129, and 128 when is_short_rows() is false.
    for bad_rows in [0, 65, 100, 127, 129] {
        let rr = bad_rows.max(1);
        let ar = hbm(256 << 20, u64::from(rr) * u64::from(k));
        let cr = hbm(512 << 20, u64::from(rr) * u64::from(n) * 4);
        assert_eq!(
            CompactTrain::fp32_with_layout(
                k, n, bad_rows, 1, INPUT, ar, b, count, stride, cr, hbm(2 << 20, 8), Kn, pitches
            )
            .err(),
            Some(PacketError::Job),
            "rows={bad_rows}"
        );
    }
    // rows=128 in Nk (not short-row eligible), rows=128 with n=256<=512, rows=128 pitched.
    let a128 = hbm(256 << 20, 128 * u64::from(k));
    let c128 = hbm(512 << 20, 128 * u64::from(n) * 4);
    assert_eq!(
        CompactTrain::fp32_with_layout(
            k, n, 128, 1, INPUT, a128, b, count, stride, c128, hbm(2 << 20, 8), Nk, [k, k, n]
        )
        .err(),
        Some(PacketError::Job)
    );
    assert_eq!(
        CompactTrain::fp32_with_layout(
            k,
            256,
            128,
            1,
            INPUT,
            a128,
            sram.subspan(0, u64::from(k) * 256).unwrap(),
            1,
            k * 256,
            hbm(512 << 20, 128 * 256 * 4),
            hbm(2 << 20, 4),
            Kn,
            [k, 256, 256],
        )
        .err(),
        Some(PacketError::Job)
    );
    assert_eq!(
        CompactTrain::fp32_with_layout(
            k,
            n,
            128,
            1,
            INPUT,
            hbm(256 << 20, 127 * (u64::from(k) + 128) + u64::from(k)),
            b,
            count,
            stride,
            c128,
            hbm(2 << 20, 8),
            Kn,
            [k + 128, n, n],
        )
        .err(),
        Some(PacketError::Job)
    );

    // 7. count == 0 and count > G2CF_MME_TABLE_MAX_ENTRIES.
    for bad_count in [0, G2CF_MME_TABLE_MAX_ENTRIES + 1] {
        assert_eq!(
            CompactTrain::fp32_with_layout(
                k, n, rows, logical_slots, INPUT, a, b, bad_count, stride, c, routes, Kn, pitches
            )
            .err(),
            Some(PacketError::Job)
        );
    }

    // 8. routes too short, too long, misaligned, in SRAM, or crossing 256 MiB HBM2 window.
    for bad_routes in [
        hbm(2 << 20, routes.bytes() - 4),
        hbm(2 << 20, routes.bytes() + 4),
        hbm((2 << 20) + 2, routes.bytes()),
        sram.subspan(sram.bytes() - 64, routes.bytes()).unwrap(),
        hbm((256 << 20) - 16, routes.bytes()),
    ] {
        assert_eq!(
            CompactTrain::fp32_with_layout(
                k, n, rows, logical_slots, INPUT, a, b, count, stride, c, bad_routes, Kn, pitches
            )
            .err(),
            Some(PacketError::Address)
        );
    }

    // 9. A or C in SRAM (must be user HBM).
    assert_eq!(
        CompactTrain::fp32_with_layout(
            k,
            n,
            rows,
            logical_slots,
            INPUT,
            sram.subspan(b.bytes().next_multiple_of(4096), a.bytes()).unwrap(),
            b,
            count,
            stride,
            c,
            routes,
            Kn,
            pitches,
        )
        .err(),
        Some(PacketError::Address)
    );
    assert_eq!(
        CompactTrain::fp32_with_layout(
            k,
            n,
            rows,
            logical_slots,
            INPUT,
            a,
            b,
            count,
            stride,
            sram.subspan(b.bytes().next_multiple_of(4096), c.bytes()).unwrap(),
            routes,
            Kn,
            pitches,
        )
        .err(),
        Some(PacketError::Address)
    );

    // 10. BF16 Nk with pitched ldb > k (unsupported by compact_views.h).
    let bf16_k = 256;
    let bf16_n = 256;
    assert_eq!(
        CompactTrain::fp32_with_layout(
            bf16_k,
            bf16_n,
            32,
            1,
            Input::Bf16,
            hbm(256 << 20, 32 * 256 * 2),
            sram.subspan(0, (255 * 320 + 256) * 2).unwrap(),
            1,
            (256 * 320 * 2u32).next_multiple_of(128),
            hbm(512 << 20, 32 * 256 * 4),
            hbm(2 << 20, 4),
            Nk,
            [bf16_k, 320, bf16_n],
        )
        .err(),
        Some(PacketError::Job)
    );

    // 11. Pitch above 65,536 returns PacketError::Pitch.
    assert_eq!(
        CompactTrain::fp32_with_layout(
            256,
            256,
            32,
            1,
            Input::Bf16,
            hbm(256 << 20, (31 * 65537 + 256) * 2),
            sram.subspan(0, 256 * 256 * 2).unwrap(),
            1,
            256 * 256 * 2,
            hbm(512 << 20, 32 * 256 * 4),
            hbm(2 << 20, 4),
            Kn,
            [65537, 256, 256],
        )
        .err(),
        Some(PacketError::Pitch)
    );

    // 12. K > 8192 and invalid FP8 bias fail closed.
    assert_eq!(
        CompactTrain::fp32_with_layout(
            8320,
            256,
            32,
            1,
            Input::Bf16,
            hbm(256 << 20, 32 * 8320 * 2),
            hbm(1 << 30, 8320 * 256 * 2),
            1,
            8320 * 256 * 2,
            hbm(512 << 20, 32 * 256 * 4),
            hbm(2 << 20, 4),
            Kn,
            [8320, 256, 256],
        )
        .err(),
        Some(PacketError::Job)
    );
    assert_eq!(
        CompactTrain::fp32_with_layout(
            k,
            n,
            rows,
            logical_slots,
            Input::Fp8_143 {
                bias_a: 5,
                bias_b: 7
            },
            a,
            b,
            count,
            stride,
            c,
            routes,
            Kn,
            pitches,
        )
        .err(),
        Some(PacketError::Job)
    );

    // 13. Overlapping operands fail closed.
    assert_eq!(
        CompactTrain::fp32_with_layout(
            k,
            n,
            rows,
            logical_slots,
            INPUT,
            a,
            hbm(256 << 20, b.bytes()),
            count,
            stride,
            c,
            routes,
            Kn,
            pitches,
        )
        .err(),
        Some(PacketError::Address)
    );
}

#[test]
fn fp32_with_layout_static_ecb_reloads_only_on_tail_tile_boundary() {
    use crate::packets::train::Train;

    // Equal-width multi-tile (2048 = 1024 + 1024): 1 full reload (WD 0), all
    // other WDs emit 24-byte COUT0/A updates.
    // Tail-width multi-tile (1536 = 1024 + 512): 2 full reloads (WD 0 and WD
    // logical_slots), all other WDs emit 24-byte COUT0/A updates.
    let commands = hbm(0, 64 << 10);
    for (n, want_reloads) in [(2048u32, 1usize), (1536u32, 2usize)] {
        let (k, rows, logical_slots, count) = (1536, 64, 4, 2);
        let pitches = [k, n, n];
        let (a, b, stride, c, routes) = fp32_strided_spans(
            k,
            n,
            rows,
            logical_slots,
            INPUT,
            BLayout::Kn,
            pitches,
            count,
            true,
        );
        let train = CompactTrain::fp32_with_layout(
            k,
            n,
            rows,
            logical_slots,
            INPUT,
            a,
            b,
            count,
            stride,
            c,
            routes,
            BLayout::Kn,
            pitches,
        )
        .unwrap();
        assert_eq!(train.col_tiles(), 2);
        assert_eq!(train.full_reloads(), want_reloads);
        let pages = Train::pages_for(train.slots() as usize, train.full_reloads(), 0, false).unwrap();
        let encoded = Train::new_fenced(
            commands.subspan(0, (pages * 4096) as u64).unwrap(),
            train.plans(),
            None,
            &[Vec::new(), Vec::new()],
            false,
        )
        .unwrap();
        assert_eq!(encoded.image.len().div_ceil(4096), pages);
        let words: Vec<u32> = encoded
            .image
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect();
        let (job, dyn_chunks, st_chunks) = encoded.dispatch();
        let ecb_start = ((job.ecb - commands.address() as u32) / 4) as usize;
        let mut list = &words[ecb_start + dyn_chunks as usize * 64..];
        let mut offset = 0u32;
        for _engine in 0..2 {
            let mut pos = 1usize;
            for wd in 0..train.slots() as usize {
                if pos % 64 == 63 {
                    pos += 1;
                }
                let size = (list[pos] >> 16) & 0x1fff;
                let want_size = if wd == 0 || (want_reloads == 2 && wd == logical_slots as usize) {
                    736
                } else {
                    24
                };
                assert_eq!(size, want_size, "n={n} wd={wd}");
                assert_eq!(list[pos + 1], offset);
                offset += size;
                pos += 2;
            }
            list = &list[st_chunks as usize * 64..];
        }
    }
}
