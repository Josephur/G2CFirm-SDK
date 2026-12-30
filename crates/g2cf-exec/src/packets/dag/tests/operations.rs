// SPDX-License-Identifier: MIT OR Apache-2.0
//! First decisions from the public dependency builder. Each fixture describes
//! inputs to the constructors, never a verdict from a private validator.
use super::*;
use std::io::Write;

fn sub(s: Span, offset: u64, bytes: u64) -> Span {
    s.subspan(offset, bytes).unwrap()
}

fn copy(src: Span, dst: Span, bytes: u32, kind: Element) -> Node {
    Node {
        op: Operation::Edma(EdmaTransfer::linear(src, dst, bytes, kind).unwrap()),
        after: vec![],
    }
}

fn emit(
    out: &mut impl Write,
    question: String,
    mut nodes: Vec<Node>,
    buffers: &[Span],
    reuse: &[Span],
    parents: usize,
) {
    nodes[0].after = vec![0; parents];
    let answer = match Dag::with_tiled_reuse(nodes, buffers, reuse) {
        Ok(_) => "ok",
        Err(PacketError::Address) => "address",
        Err(PacketError::Length) => "length",
        Err(PacketError::Job) => "job",
        Err(PacketError::RoutedReuse) => "routed",
        Err(e) => panic!("unexpected {e:?} for {question}"),
    };
    writeln!(out, "{question} {parents}\t{answer}").unwrap();
}

// Two typed producers at opposite ends of a raw send. A receive feeds
// a typed copy starting inside, at the end or after its raw byte range.
fn raw(out: &mut impl Write) {
    let send = matrix(2);
    let recv = matrix(4);
    let step = ExchangeStepSpec::all_gather(
        vec![send; 2],
        vec![vec![None, Some(recv)], vec![Some(recv), None]],
    );
    let plan = ExchangePlan::build(&[0, 2], &[step], &[matrix(0); 2], &[matrix(1); 2], 0).unwrap();
    let signal = plan.signal_op(0, 0).unwrap();
    let wait = plan.wait_op(0, 0).unwrap();
    assert_eq!(signal.reads, [send]);
    assert_eq!(wait.writes, [recv]);
    let wide = span(recv.address() - BASE, 32768);
    for left in [0, 1, 31, 32, 63, 64] {
        for right in [0, 1, 32, 63, 64, 96, 127, 128] {
            if left + right > 128 {
                continue;
            }
            for sparse in [false, true] {
                if sparse && left < 3 {
                    continue;
                }
                for start in [0, 64, 126, 127, 128, 129] {
                    for len in [1, 2, 64] {
                        for parents in [0, 1, 64, 65] {
                            let mut nodes = Vec::new();
                            if sparse {
                                nodes.push(Node {
                                    op: Operation::Edma(
                                        EdmaTransfer::pitched(
                                            matrix(6),
                                            send,
                                            2,
                                            128,
                                            [128, (left - 1) * 128],
                                            Element::F32,
                                        )
                                        .unwrap(),
                                    ),
                                    after: vec![],
                                });
                            } else if left != 0 {
                                nodes.push(copy(matrix(6), send, left * 128, Element::F32));
                            }
                            if right != 0 {
                                let bytes = right * 128;
                                nodes.push(copy(
                                    matrix(6),
                                    sub(send, 16384 - u64::from(bytes), bytes.into()),
                                    bytes,
                                    Element::Bf16,
                                ));
                            }
                            let id = nodes.len();
                            nodes.push(Node {
                                op: Operation::ExternalSignal(signal.clone()),
                                after: vec![],
                            });
                            nodes.push(Node {
                                op: Operation::ExternalWait(wait.clone()),
                                after: vec![id],
                            });
                            nodes.push(copy(
                                sub(wide, start * 128, u64::from(len) * 128),
                                matrix(7),
                                len * 128,
                                Element::U32,
                            ));
                            emit(
                                out,
                                format!("raw {left} {right} {start} {len} {}", u8::from(sparse)),
                                nodes,
                                &[send, wide, matrix(6), matrix(7)],
                                &[],
                                parents,
                            );
                        }
                    }
                }
            }
        }
    }
}

fn block(index: u64) -> Span {
    span((64 + 2 * index) << 20, 1 << 20)
}

fn compact(out: &mut impl Write) {
    let buffers = [0, 1, 2, 3].map(block);
    for fp32 in [false, true] {
        let [a, b, c, r] = buffers.map(|s| sub(s, 128, s.bytes() - 128));
        let train = if fp32 {
            let g = Fp32Gemm::new(
                64,
                64,
                128,
                BLayout::Nk,
                Bf16Matrix::new(a.address(), 8192, 64),
                Bf16Matrix::new(b.address(), 16384, 64),
                Fp32Matrix::new(c.address(), 32768, 128),
            )
            .unwrap();
            CompactTrain::from_fp32(g, sub(r, 0, u64::from(g.tile_count()) * 4)).unwrap()
        } else {
            CompactTrain::packed(
                64,
                64,
                1,
                4,
                &[(4, Input::Bf16)],
                sub(a, 0, 512),
                sub(b, 0, 8192),
                1,
                sub(c, 0, 512),
                sub(r, 0, 16),
            )
            .unwrap()
        };
        let lengths = if fp32 {
            [8192, 16384, 32768, 4]
        } else {
            [512, 8192, 512, 16]
        };
        assert_eq!(
            [train.a(), train.b_accessed(), train.c(), train.routes()].map(|s| s.bytes()),
            lengths
        );
        for (which, &size) in lengths.iter().enumerate() {
            for at in [0, 124, 127, 128, 129, 127 + size, 128 + size, 129 + size] {
                for len in [1, 4, 128] {
                    for missing in [false, true] {
                        for parents in [0, 1, 64, 65] {
                            let grant = sub(buffers[which], at, len);
                            let own = if missing { &buffers[..3] } else { &buffers[..] };
                            let node = Node {
                                op: Operation::CompactMme(train.clone()),
                                after: vec![],
                            };
                            emit(
                                out,
                                format!(
                                    "compact {} {which} {at} {len} {}",
                                    u8::from(fp32),
                                    u8::from(missing)
                                ),
                                vec![node],
                                own,
                                &[grant],
                                parents,
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "exports operation decisions for offline comparison"]
fn writes_the_cases() {
    let mut out = Vec::new();
    raw(&mut out);
    compact(&mut out);
    seeds(&mut out);
    axes(&mut out);
    let text = std::str::from_utf8(&out).unwrap();
    let mut seen = std::collections::BTreeSet::new();
    let mut totals = [[0; 5]; 4];
    for line in text.lines() {
        let (question, answer) = line.split_once('\t').unwrap();
        assert!(seen.insert(question));
        let family = question.split_whitespace().next().unwrap();
        let row = ["raw", "compact", "seed", "axes"]
            .iter()
            .position(|&v| v == family)
            .unwrap();
        let col = ["ok", "address", "job", "length", "routed"]
            .iter()
            .position(|&v| v == answer)
            .unwrap();
        totals[row][col] += 1;
    }
    assert_eq!(
        totals,
        [
            [75, 987, 2124, 1062, 0],
            [120, 336, 672, 336, 72],
            [56, 2149, 4410, 2205, 0],
            [110, 195, 720, 415, 0],
        ]
    );
    std::fs::write(std::env::var_os("G2CF_CASES").unwrap(), out).unwrap();
}

// A seed occupies sixteen matrices. Each update adds to eight. Keep
// the seed, readers and earlier updates in the same graph.
fn seeds(out: &mut impl Write) {
    let buffers = [0, 1, 2, 3, 4].map(block);
    let [a, b, c, src, dst] = buffers;
    let unit = 128 * 128 * 4;
    let slice = |index: u64, count: u64| sub(c, index * unit, count * unit);
    let update = |index| {
        let mut node = dense_f32::batch(8, [128; 3], BLayout::Kn, [a, b, slice(index, 8)]);
        let Operation::DenseF32(g) = node.op else {
            unreachable!()
        };
        node.op = Operation::DenseF32(g.add_to_output().unwrap());
        node
    };
    for kind in 0..7 {
        for start in 0..=8 {
            for read in [0, 1, 7, 8, 9, 15, 16] {
                for second in [0, 1, 7, 8, 16] {
                    for parents in [0, 1, 64, 65] {
                        let mut nodes = Vec::new();
                        let mut put = |at, len, element| {
                            nodes.push(copy(src, slice(at, len), (len * unit) as u32, element));
                        };
                        match kind {
                            0 => (),
                            1 => put(0, 16, Element::F32),
                            2 => put(0, 8, Element::F32),
                            3 => put(8, 8, Element::F32),
                            4 => {
                                put(0, 8, Element::F32);
                                put(8, 8, Element::F32);
                            }
                            5 => put(0, 16, Element::U32),
                            _ => nodes.push(Node {
                                op: Operation::Edma(
                                    EdmaTransfer::pitched(
                                        src,
                                        c,
                                        2,
                                        128,
                                        [128, (16 * unit - 128) as u32],
                                        Element::F32,
                                    )
                                    .unwrap(),
                                ),
                                after: vec![],
                            }),
                        }
                        if read < 16 {
                            nodes.push(copy(slice(read, 1), dst, 128, Element::F32));
                        }
                        nodes.push(update(start));
                        if second < 16 {
                            nodes.push(update(second));
                        }
                        emit(
                            out,
                            format!("seed {kind} {start} {read} {second}"),
                            nodes,
                            &buffers,
                            &[],
                            parents,
                        );
                    }
                }
            }
        }
    }
}

// The outer axes enumerate separated lines. Distinct eDMA writes
// provide all, some or none of them, with optional type disagreement.
fn axes(out: &mut impl Write) {
    let text = [0; 32];
    let spec = crate::tpc::KernelSpec {
        text_sha384: sha384(&text),
        ..halves::FOLD
    };
    let auth = spec.authenticate(Kernel::binary(&text).unwrap()).unwrap();
    let buffers = [block(0), block(1), span(700 << 20, 1 << 20)];
    // Include exactly 64 (4 x 4 x 4) and 65 (5 x 13) producers.
    for (rank, count, last) in [
        (3, 2u32, 2),
        (3, 3, 3),
        (3, 5, 13),
        (4, 2, 2),
        (4, 3, 3),
        (4, 4, 4),
        (5, 2, 2),
        (5, 3, 3),
    ] {
        for pitch in [1u32, 2, 3, 5, 9] {
            let mut shape = [(1, 0); 5];
            shape[0] = (32, 1);
            let mut lines = 1;
            for (i, axis) in shape[1..rank].iter_mut().enumerate() {
                let count = if i + 2 == rank { last } else { count };
                *axis = (count, lines * pitch * 32);
                lines *= count;
            }
            let len = 128 * ((lines - 1) * pitch + 1);
            let src = sub(buffers[0], 0, len.into());
            for mode in 0..5 {
                for at in [0, lines / 2, lines - 1] {
                    if !matches!(mode, 2 | 3) && at != 0 {
                        continue;
                    }
                    for parents in [0, 1, 64, 65] {
                        let mut nodes = Vec::new();
                        if mode == 4 {
                            nodes.push(copy(buffers[1], src, len, Element::F32));
                        } else if mode != 0 {
                            for row in 0..lines {
                                if mode == 2 && at == row {
                                    continue;
                                }
                                let kind = if mode == 3 && at == row {
                                    Element::U32
                                } else {
                                    Element::F32
                                };
                                nodes.push(copy(
                                    buffers[1],
                                    sub(src, u64::from(128 * row * pitch), 128),
                                    128,
                                    kind,
                                ));
                            }
                        }
                        nodes.push(halves::fold(&auth, src, shape, vec![]));
                        emit(
                            out,
                            format!("axes {rank} {count} {last} {pitch} {mode} {at}"),
                            nodes,
                            &buffers,
                            &[],
                            parents,
                        );
                    }
                }
            }
        }
    }
}
