// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline. Exercise the public lowering with the exact qualification inputs.
use super::*;

const BASE: u64 = 0x1001_6001_5000_0000;
const OPTIONS: Options = Options {
    encoding: Encoding::Graph,
    quota: 3,
    policy: CiPolicy::Drain,
    head: 63,
    eos: 0x1234_5678,
};

fn layout() -> Layout {
    Layout::new(Arena::hbm(BASE, SHARED).unwrap().backing()).unwrap()
}

fn reject(req: Request<'_>, message: &str) {
    let Err(error) = layout().compile(req) else {
        panic!("accepted {message}");
    };
    assert!(
        error.to_string().contains(message),
        "unexpected error {error}"
    );
}

fn product(a: u64, b: u64, c: u64) -> Gemm {
    Gemm::contiguous(3, 1024, 1024, Input::Bf16, a, b, c).unwrap()
}

#[test]
fn address_plan_is_private_and_page_bounded() {
    for (base, size) in [
        (BASE - PAGE, SHARED),
        (BASE + 128, SHARED),
        (BASE + 0x0fff_f000, 2 * PAGE),
        (BASE, SHARED - 1),
        (BASE, 68 * PAGE),
    ] {
        assert!(Layout::new(Arena::hbm(base, size).unwrap().backing()).is_err());
    }
    let l = layout();
    assert!(Span::disjoint(&[
        l.flag, l.ring, l.patch, l.trigger, l.pages, l.code, l.data
    ]));
    let f = Fixture::new(l, Work::Pipeline, 2).unwrap();
    for outputs in [
        [l.code, f.outputs[1]],
        [f.outputs[1]; 2],
        [f.inputs[0], f.outputs[1]],
    ] {
        reject(
            Request {
                outputs: &outputs,
                ..f.request()
            },
            "allocations overlap or escape",
        );
    }
    for inputs in [&f.inputs[1..], &f.inputs[..3]] {
        reject(
            Request {
                inputs,
                ..f.request()
            },
            "undeclared graph operand",
        );
    }
    let [(a, _), (b, _), _] = f.products[0].matrix_spans();
    let products = [product(a, b, f.inputs[2].address() + PAD), f.products[1]];
    reject(
        Request {
            products: &products,
            ..f.request()
        },
        "write to input",
    );
}

#[test]
fn exact_pipeline_preserves_v3_bytes_and_quotas() {
    let l = layout();
    let f = Fixture::new(l, Work::Pipeline, 7).unwrap();
    let p = f.compile(l, Refresh::Resident).unwrap();
    let v3 = p
        .commands(
            41,
            Options {
                encoding: Encoding::Mixed,
                ..OPTIONS
            },
        )
        .unwrap();
    let v4 = p.commands(41, OPTIONS).unwrap();
    assert_eq!(v3.len(), 3);
    assert_eq!(v4.len(), v3.len());
    for (i, (old, new)) in v3.iter().zip(&v4).enumerate() {
        assert_eq!(new[0], wire::GRAPH);
        assert_eq!(&old[1..29], &new[1..29]);
        assert_eq!(old[29..63], [0; 34]);
        assert_eq!(new[29..32], [7, 0x0302_0100, 0x0006_0504]);
        assert_eq!(new[32..63], [0; 31]);
        assert_eq!(
            (new[1], new[28], new[63]),
            (41 + i as u32, 3 * i as u32, 41 + i as u32)
        );
        assert_eq!(old[63], new[63]);
    }
    assert!(p.commands(0, OPTIONS).is_err());
    assert!(p.commands(u32::MAX - 1, OPTIONS).is_err());
    assert!(p.commands(u32::MAX - 2, OPTIONS).is_ok());
    for (quota, head) in [(0, 0), (8, 0), (1, 64), (u32::MAX, u32::MAX)] {
        assert!(
            p.commands(
                1,
                Options {
                    quota,
                    head,
                    ..OPTIONS
                }
            )
            .is_err()
        );
    }
}

#[test]
fn page_reuse_depends_on_the_selected_writer() {
    let l = layout();
    let f = Fixture::new(l, Work::Reuse, 8).unwrap();
    let p = f.compile(l, Refresh::Resident).unwrap();
    assert_eq!(p.pages.len() as u64, 2 * PAGE);
    assert_ne!(&p.pages[..PAGE as usize], &p.pages[PAGE as usize..]);
    let cmds = p.commands(1, OPTIONS).unwrap();
    assert_eq!(cmds[0][29..32], [2, 0x4141_4041, 0x4140_4140]);
    assert_eq!(cmds[0][29..63], cmds[2][29..63]);
    assert!(
        p.commands(
            1,
            Options {
                encoding: Encoding::Mixed,
                ..OPTIONS
            }
        )
        .is_err()
    );
    assert_eq!(p.waves().iter().map(|w| w.mme).collect::<Vec<_>>(), f.order);
    let (_, tokens) = f.oracle(8);
    assert_ne!(tokens[0], tokens[1]);
    assert_eq!(tokens[0], tokens[2]);
}

#[test]
fn different_edges_in_one_schedule() {
    let l = layout();
    let f = Fixture::new(l, Work::Pipeline, 4).unwrap();
    let y = f.inputs[3].address() + PAD;
    let x = f.inputs[2].address() + PAD;
    let b = f.inputs[0].address();
    let products = [
        f.products[0],
        product(y + 2 * STRIDE, b, x + 2 * STRIDE),
        f.products[2],
        product(y + 3 * STRIDE, b, x + 3 * STRIDE),
    ];
    let feedback = Feedback {
        first: f.inputs[1].subspan(0, 128).unwrap(),
        advance: 128,
        ..f.feedback
    };
    let p = l
        .compile(Request {
            products: &products,
            feedback,
            ..f.request()
        })
        .unwrap();
    let edges: Vec<_> = p.waves().iter().map(|w| w.edge).collect();
    assert_eq!(
        edges,
        [
            Edge::Parallel,
            Edge::TpcToMme,
            Edge::Parallel,
            Edge::MmeToTpc
        ]
    );
    assert_eq!(p.commands(9, OPTIONS).unwrap()[0][30], 0x4302_8100);
}

#[test]
fn reject_cycles_partial_alias_and_stale_reads() {
    let f = Fixture::new(layout(), Work::Forward, 2).unwrap();
    let [(a, _), (b, _), (c, _)] = f.products[0].matrix_spans();
    let y1 = a + STRIDE;
    for (g, error) in [
        (product(y1, b, c), "cyclic"),
        (product(a, b, y1), "conflicting"),
        (product(a, b, c + 128), "partial"),
        (product(y1 + STRIDE, b, c), "precedes initialization"),
    ] {
        reject(
            Request {
                products: &[g, f.products[1]],
                ..f.request()
            },
            error,
        );
    }
    // The second wave would read beyond the first launch's exact writer.
    let g = product(y1 + 128, b, c + STRIDE);
    reject(
        Request {
            products: &[f.products[0], g],
            ..f.request()
        },
        "incompatible producer",
    );
}

#[test]
fn exact_bytes_do_not_authorize_type_punning() {
    let f = Fixture::new(layout(), Work::Forward, 2).unwrap();
    // Each U32 launch has the same 6144-byte bounds as the BF16 product.
    let mut bindings = f.bindings;
    for b in &mut bindings {
        b.tensor = Tensor::dense(b.tensor.buffer, &[64, 24]).unwrap();
    }
    reject(
        Request {
            bindings: &bindings,
            kernel: native::Plan {
                kernel: native::Pointwise::U32XorAdd,
                unroll: 1,
            },
            scalars: Scalars::Fixed(&[1, 2]),
            ..f.request()
        },
        "incompatible cross-engine",
    );
}

#[test]
fn pitched_edges_preserve_which_bytes_were_written() {
    use g2cf_mme_desc::Bf16Matrix;

    let l = layout();
    let d = l.data();
    let a = d.subspan(0, PAGE).unwrap();
    let b = d.subspan(PAGE, 512 << 10).unwrap();
    let c = d.subspan(1 << 20, (23 * 192 + 128) * 2).unwrap();
    let y = d.subspan(2 << 20, 24 * 128 * 2).unwrap();
    let pitched = Gemm::bf16(
        24,
        64,
        128,
        Bf16Matrix::new(a.address(), a.bytes(), 64),
        Bf16Matrix::new(b.address(), b.bytes(), 128),
        Bf16Matrix::new(c.address(), c.bytes(), 192),
    )
    .unwrap();
    let mut input = Tensor::dense(c, &[128, 24]).unwrap();
    input.stride[1] = 192;
    let request = Request {
        inputs: &[a, b],
        outputs: &[c, y],
        products: &[pitched],
        order: &[0],
        kernel: native::Plan {
            kernel: native::Pointwise::Bf16Copy,
            unroll: 1,
        },
        rows_per_rank: 1,
        bindings: &[
            TypedBinding {
                tensor: input,
                step: 0,
            },
            TypedBinding {
                tensor: Tensor::dense(y, &[128, 24]).unwrap(),
                step: 0,
            },
        ],
        scalars: Scalars::Fixed(&[]),
        refresh: Refresh::Full,
        feedback: Feedback {
            first: a.subspan(0, 128).unwrap(),
            advance: 0,
            payload: 0,
            stop: None,
        },
    };
    assert_eq!(l.compile(request).unwrap().waves()[0].edge, Edge::MmeToTpc);
    // Identical span, base and element type. A dense view changes the
    // active positions, so it cannot substitute for the pitched producer.
    let dense = Gemm::contiguous(
        2,
        64,
        2272,
        Input::Bf16,
        a.address(),
        b.address(),
        c.address(),
    )
    .unwrap();
    assert_eq!(dense.matrix_spans()[2], pitched.matrix_spans()[2]);
    reject(
        Request {
            products: &[dense],
            ..request
        },
        "incompatible",
    );
    reject(
        Request {
            feedback: Feedback {
                first: c.subspan(0, 384).unwrap(),
                ..request.feedback
            },
            ..request
        },
        "feedback must read",
    );
}

#[test]
fn refresh_changes_only_one_policy_word() {
    let l = layout();
    let f = Fixture::new(l, Work::Pipeline, 64).unwrap();
    let mut full = f.compile(l, Refresh::Full).unwrap();
    let resident = f.compile(l, Refresh::Resident).unwrap();
    // Typed TPC mode 4 metadata starts at offset 1120.
    let policy = 1120 / 4 + 3;
    assert_eq!(full.patch[policy], Refresh::Full as u32);
    full.patch[policy] = Refresh::Resident as u32;
    assert_eq!(full.patch, resident.patch);
    assert_eq!(full.ring(22).unwrap(), resident.ring(22).unwrap());
    assert_eq!(
        full.commands(50, OPTIONS).unwrap(),
        resident.commands(50, OPTIONS).unwrap()
    );
}

#[test]
fn reject_unused_bad_pages_and_incomplete_typed_series() {
    let l = layout();
    let f = Fixture::new(l, Work::Pipeline, 2).unwrap();
    for order in [&[][..], &[0, 2], &[0; 65]] {
        reject(
            Request {
                order,
                ..f.request()
            },
            "length or page",
        );
    }
    let [(a, _), (b, _), (c, _)] = f.products[0].matrix_spans();
    for products in [&[][..], &[f.products[0]; 65]] {
        reject(
            Request {
                products,
                ..f.request()
            },
            "length or page",
        );
    }
    let mut products = f.products.clone();
    products.push(product(a, b, l.code.address()));
    reject(
        Request {
            products: &products,
            ..f.request()
        },
        "MME base",
    );
    products[2] = Gemm::contiguous(
        512,
        1024,
        4096,
        Input::Bf16,
        BASE + 0x0100_0000,
        BASE + 0x0200_0000,
        BASE + 0x0400_0000,
    )
    .unwrap();
    reject(
        Request {
            products: &products,
            ..f.request()
        },
        "exactly one",
    );
    let mut bindings = f.bindings;
    bindings[0].tensor.buffer = l
        .data
        .subspan(c - l.data.address(), (ELEMENTS * 2) as u64)
        .unwrap();
    assert!(
        l.compile(Request {
            bindings: &bindings,
            ..f.request()
        })
        .is_err()
    );
    for req in [
        Request {
            rows_per_rank: 0,
            ..f.request()
        },
        Request {
            bindings: &f.bindings[..1],
            ..f.request()
        },
        Request {
            scalars: Scalars::PerDispatch {
                width: 1,
                words: &[0],
            },
            ..f.request()
        },
        Request {
            kernel: native::Plan {
                kernel: native::Pointwise::Bf16Add,
                unroll: 3,
            },
            ..f.request()
        },
    ] {
        assert!(l.compile(req).is_err());
    }
}

#[test]
fn feedback_checks_every_source_and_keeps_stop_separate() {
    let l = layout();
    let f = Fixture::new(l, Work::Pipeline, 2).unwrap();
    let good = f.feedback;
    for bad in [
        Feedback { advance: 0, ..good },
        Feedback {
            advance: STRIDE as u32 + 128 * 48,
            ..good
        },
        Feedback {
            advance: u32::MAX,
            ..good
        },
        Feedback {
            first: f.inputs[0].subspan(1, 128).unwrap(),
            advance: 128,
            ..good
        },
        Feedback {
            first: l.ring,
            ..good
        },
        Feedback {
            first: f.outputs[0].subspan(PAD, 124).unwrap(),
            ..good
        },
        Feedback {
            first: f.outputs[0].subspan(PAD, PAGE).unwrap(),
            ..good
        },
        Feedback {
            stop: Some(0),
            ..good
        },
        Feedback {
            stop: Some(128),
            ..good
        },
        Feedback { payload: 2, ..good },
        Feedback {
            payload: 128,
            ..good
        },
    ] {
        assert!(
            l.compile(Request {
                feedback: bad,
                ..f.request()
            })
            .is_err(),
            "{bad:?}"
        );
    }
    let ok = Feedback {
        first: f.outputs[0].subspan(PAD, PAGE).unwrap(),
        stop: Some(4092),
        ..good
    };
    assert!(
        l.compile(Request {
            feedback: ok,
            ..f.request()
        })
        .is_ok()
    );
}

#[test]
fn exact_workload_and_oracle_preflight() {
    preflight(None).unwrap();
}
