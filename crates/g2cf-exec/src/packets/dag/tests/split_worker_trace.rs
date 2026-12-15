// SPDX-License-Identifier: MIT OR Apache-2.0
//! Use the exact layout of the HL-225 control graphs with an inert TPC kernel.
//! SHA-384 fixtures cover each concatenation of (command image, scheduler CCB)
//! for the unmarked, two-marker and entry-split plans, in that order.
use super::*;
use crate::{
    arena::{Arena, SRAM_BYTES},
    packets::{
        Completion, SyncPool,
        dag::{Dag, EdmaTransfer, Node, Operation},
    },
    tpc::{Cache, Element, IndexSpace, Tensor},
};
use g2cf_mme_desc::{Gemm, Input};

const K: u32 = 2048;
const M: u32 = 24;
const A: usize = (M * K * 2) as usize;
const B: usize = (K * K * 2) as usize;
const PAD: usize = 4096;

fn gemm(x: Span, w: Span, y: Span) -> Node {
    Node {
        op: Operation::Gemm(
            Gemm::contiguous(M, K, K, Input::Bf16, x.address(), w.address(), y.address()).unwrap(),
        ),
        after: vec![],
    }
}

fn copy(x: Span, y: Span) -> Node {
    Node {
        op: Operation::Edma(
            EdmaTransfer::linear(x, y, u32::try_from(x.bytes()).unwrap(), Element::Bf16).unwrap(),
        ),
        after: vec![],
    }
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[test]
fn qualified_graphs_keep_their_complete_commands() {
    // Preserve the exact 64 KiB commands used for the historical pilot.
    let k = super::kernel(&[0; 256]).with_full_prefetch();
    let mut h = Arena::hbm(0x1001_6000_1000_0000, 64 << 20).unwrap();
    let mut s = Arena::sram(SRAM_BYTES).unwrap();
    let cmd = Arena::hbm(0x1001_6000_5000_0000, 2 << 20)
        .unwrap()
        .backing();
    let code = Arena::hbm(0x1001_6000_5800_0000, 64 << 10)
        .unwrap()
        .backing();
    let pool = SyncPool::new(0x1000_007f_fc50_0000, 512, 8, 640, 24).unwrap();
    let mut buf = |n: usize| -> Span {
        h.persistent((n + 2 * PAD) as u64, PAD as u64)
            .unwrap()
            .subspan(PAD as u64, n as u64)
            .unwrap()
    };
    let x = buf(A);
    let y: Vec<Span> = (0..5).map(|_| buf(A)).collect();
    let w = [buf(B), buf(B)];
    let [a, b] = s
        .pair((B + 2 * PAD) as u64, PAD as u64)
        .unwrap()
        .map(|b| b.subspan(PAD as u64, B as u64).unwrap());
    let bank = [a, b];
    let buffers = [h.backing(), s.backing()];
    let cg = Completion {
        index: 1,
        tdr: true,
        force_order_inc: 1,
    };

    for (case, expected) in [
        (
            "Serial",
            "39f247fab0aa0d1a44f020cffeea7fcd06696838ded0b70968630b63377e601167c0f91054ffd34c77dc19d63b54134b",
        ),
        (
            "One",
            "e7f9e66d9499ae6388bdb48b461346d694cb22b512956017198dd6f34fa46d100ca09c7e08a8b33880f6da0be7f0c857",
        ),
        (
            "Host",
            "eb4614b317ad689513468222b98b7e39ade6bef2c456bab56c173f82adfd9af4d74ce47c13dc89ff0edd36dec0df5a41",
        ),
    ] {
        let mut dag = if case == "Serial" {
            let rows = M * K / 128;
            let t = k
                .launch(
                    &[h.backing(), s.backing(), code],
                    code,
                    &[
                        Tensor::dense(y[0], &[128, rows]).unwrap(),
                        Tensor::dense(y[1], &[128, rows]).unwrap(),
                    ],
                    &[0x4000],
                    IndexSpace {
                        base: [0; 5],
                        grid: [1, rows, 1, 1, 1],
                        box_size: [1, rows / 24, 1, 1, 1],
                        first_tpc: 0,
                    },
                    Cache::Prefetch,
                )
                .unwrap();
            let v = Dag::with_data_dependencies(
                vec![
                    gemm(x, w[0], y[0]),
                    Node {
                        op: Operation::Tpc(t),
                        after: vec![],
                    },
                    gemm(y[1], w[1], y[2]),
                    copy(y[2], y[3]),
                    gemm(y[3], w[1], y[4]),
                ],
                &buffers,
            )
            .unwrap();
            Dag::new(&v, &buffers, cmd, &[(code, &k)], &pool).unwrap()
        } else {
            let v = Dag::with_data_dependencies(
                vec![copy(w[0], bank[0]), gemm(x, bank[0], y[0])],
                &buffers,
            )
            .unwrap();
            if case == "Host" {
                Dag::new_edma_pipeline(&v, &buffers, cmd, &[], &pool).unwrap()
            } else {
                Dag::new_edma_retiring(&v, &buffers, cmd, &[], &pool).unwrap()
            }
        };

        let orig_pages = dag.image().1.len().div_ceil(PAGE);
        let two_pages = dag.worker_layout_pages(true);
        let split_pages = dag.split_queue_trace_pages().unwrap();

        // Reserve both trace layouts after the original, in the same order as the pilot.
        let two_span = cmd
            .subspan((orig_pages * PAGE) as u64, (two_pages * PAGE) as u64)
            .unwrap();
        let split_span = cmd
            .subspan(
                ((orig_pages + two_pages) * PAGE) as u64,
                (split_pages * PAGE) as u64,
            )
            .unwrap();

        let (two_dag, two_slots) = dag.worker_layout(two_span, true).unwrap();
        let (split_dag, split_slots) = dag.split_worker_markers(split_span).unwrap();

        let orig_ccb = dag
            .enqueue(Ccb::new(0, 256, 4).unwrap(), 1, cg, [4, 24], 128)
            .unwrap()
            .finish()
            .unwrap();
        let two_ccb = two_dag
            .enqueue(Ccb::new(0, 256, 4).unwrap(), 1, cg, [4, 24], 128)
            .unwrap()
            .finish()
            .unwrap();
        let split_ccb = split_dag
            .enqueue(Ccb::new(0, 256, 4).unwrap(), 1, cg, [4, 24], 128)
            .unwrap()
            .finish()
            .unwrap();

        let mut bytes = Vec::new();
        for (graph, ccb) in [
            (&dag, &orig_ccb),
            (&two_dag, &two_ccb),
            (&split_dag, &split_ccb),
        ] {
            bytes.extend_from_slice(graph.image().1);
            bytes.extend(words_to_bytes(ccb));
        }
        assert_eq!(
            sha384(&bytes)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>(),
            expected,
            "{case}"
        );
        assert_eq!(split_slots.len(), if case == "Serial" { 35 } else { 7 });
        assert_eq!(split_slots.len(), two_slots.len());
        let mut seen = 0;
        for (slot, other) in split_slots.iter().zip(two_slots) {
            assert_eq!(
                (slot.dispatch, slot.rank, slot.group),
                (other.dispatch, other.rank, other.group)
            );
            for at in [
                Some(slot.pre_offset),
                slot.post_fence_offset,
                Some(slot.end_offset),
            ]
            .into_iter()
            .flatten()
            {
                assert!(at.is_multiple_of(128) && at >= seen);
                let line = &split_dag.image[at..at + 128];
                assert_eq!(&line[4..8], &0x2547_a60bu32.to_le_bytes());
                assert!(line[..4].iter().chain(&line[8..]).all(|&b| b == 0));
                seen = at + 128;
            }
        }
        assert_eq!(
            split_slots
                .iter()
                .filter(|s| s.post_fence_offset.is_some())
                .count(),
            if case == "Serial" { 33 } else { 2 }
        );
        assert_eq!(dag.increments(), split_dag.increments());
        assert_eq!(dag.edma_counters(), split_dag.edma_counters());
        assert_eq!(dag.windows, split_dag.windows);
        assert!(dag.split_worker_markers(dag.storage).is_err());
        if case == "Serial" {
            let Dispatch::Single(t, ..) = dag.dispatches[3] else {
                unreachable!()
            };
            let base = (t.program - dag.storage.address()) as usize;
            let ctx = (t.context.unwrap() - dag.storage.address()) as usize;
            flip(&mut dag, ctx + 15 * 4 + 2);
            flip(&mut dag, ctx + 17 * 4);
            let fetch = base + 8 + 30 * 4;
            assert_eq!(dag.image[fetch], 16);
            dag.image[fetch] = 32;
            assert_eq!(dag.split_queue_trace_pages().unwrap(), split_pages);
            dag.image[fetch] = 16;
            for invalid in [0, 1, 17, 33, 48, 64] {
                replace(&mut dag, fetch, &[invalid]);
            }
            // Substituting another static wait after the prefetch must fail.
            replace(&mut dag, base + 8 + 36 * 4, &qman_fence3());
            // Predicate, list offset, DMA length, WD handoff and padding.
            let e = (t.ecb - dag.storage.address() as u32) as usize;
            for at in [
                e + 8,
                e + 12,
                e + 16,
                e + 256 + 4,
                e + 256 + 8,
                e + 511,
                base + 4,
                base + 8 + 34 * 4,
            ] {
                flip(&mut dag, at);
            }
            let Dispatch::Single(d, ..) = dag.dispatches[7] else {
                unreachable!()
            };
            let at = (d.program - dag.storage.address()) as usize;
            for rank in 0..5 {
                let pos = at + rank * d.program_bytes as usize;
                for ix in [8, 16, 24 + 4, 24 + 24 + 4] {
                    flip(&mut dag, pos + ix);
                }
            }
        } else {
            let Dispatch::Independent(pair) = dag.dispatches[0] else {
                unreachable!()
            };
            let m = pair.iter().find(|v| v.0.group == Group::Mme).unwrap().0;
            let at = (m.program - dag.storage.address()) as usize;
            let ctx = (m.context.unwrap() - dag.storage.address()) as usize;
            flip(&mut dag, ctx + 7);
            for cp in 0..2 {
                let pos = at + cp * m.program_bytes as usize;
                for off in [2, 4, 8, 16, 20, m.program_bytes as usize - 736 + 4] {
                    flip(&mut dag, pos + off);
                }
                if case == "One" {
                    for off in [24, 28, 32] {
                        flip(&mut dag, pos + off);
                    }
                }
            }
        }
    }
}

fn flip(dag: &mut Dag, at: usize) {
    let old = dag.image[at];
    dag.image[at] ^= 1;
    assert!(dag.split_queue_trace_pages().is_err(), "mutation at {at}");
    dag.image[at] = old;
}
fn replace(dag: &mut Dag, at: usize, words: &[u32]) {
    let end = at + 4 * words.len();
    let old = dag.image[at..end].to_vec();
    dag.image[at..end].copy_from_slice(&words_to_bytes(words));
    assert!(dag.split_queue_trace_pages().is_err());
    dag.image[at..end].copy_from_slice(&old);
}

#[test]
fn refuse_hidden_later_dependencies() {
    let mut s = Arena::sram(SRAM_BYTES).unwrap();
    let banks = s.pair(8192, 128).unwrap();
    let buffers = [data(), s.backing()];
    let e = |i: usize| copy(matrix(i).subspan(0, 8192).unwrap(), banks[i]);
    let g = |i: usize, dep: usize| Node {
        op: Operation::Gemm(
            Gemm::bf16(
                64,
                64,
                64,
                bf(2),
                Bf16Matrix::new(banks[i].address(), 8192, 64),
                bf(3 + i),
            )
            .unwrap(),
        ),
        after: vec![dep],
    };
    for graph in [
        vec![e(0), product(2, 1, 4, vec![]), g(0, 0)],
        vec![e(0), e(1), g(0, 0), g(1, 1)],
        vec![
            e(0),
            Node {
                after: vec![0],
                ..e(1)
            },
            g(0, 0),
            g(1, 1),
        ],
    ] {
        let dag = Dag::new_edma_retiring(&graph, &buffers, commands(), &[], &pool()).unwrap();
        assert!(dag.split_queue_trace_pages().is_err());
        assert!(dag.worker_pages() > 0);
    }
    // A dependency chain still emits separate single-WD lists. Two
    // independent siblings fuse into one list with an interior handoff.
    let separate = Dag::new_long_runs(&chain(2), &[data()], commands(), &[], &pool()).unwrap();
    assert!(separate.split_queue_trace_pages().is_ok());
    let siblings = [product(0, 1, 2, vec![]), product(0, 1, 3, vec![])];
    let list = Dag::new_long_runs(&siblings, &[data()], commands(), &[], &pool()).unwrap();
    assert!(list.increments() < separate.increments());
    assert!(list.split_queue_trace_pages().is_err());
    let k = kernel(&[0; 32]);
    let tpc = Node {
        op: add(&k, 3, Cache::Prefetch),
        after: vec![],
    };
    let partial = Dag::new(
        std::slice::from_ref(&tpc),
        &[data()],
        commands(),
        &[(code(), &k)],
        &pool(),
    )
    .unwrap();
    assert!(partial.split_queue_trace_pages().is_err());
}

#[test]
fn require_real_transfers_on_every_rank() {
    for rows in [1, 2, 3, 4, 5, 6, 9, 10, 11, 15, 31, 40] {
        let t = EdmaTransfer::pitched(matrix(0), matrix(1), rows, 128, [256, 256], Element::U8)
            .unwrap();
        let dag = build(&[Node {
            op: Operation::Edma(t),
            after: vec![],
        }])
        .unwrap();
        let admitted = rows % 5 == 0;
        assert_eq!(dag.split_queue_trace_pages().is_ok(), admitted, "{rows}");
        if admitted {
            let pages = dag.split_queue_trace_pages().unwrap();
            let scratch = span(8 << 20, (pages * PAGE) as u64);
            assert_eq!(dag.split_worker_markers(scratch).unwrap().1.len(), 5);
        }
    }
}
