// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use crate::packets::train::MAX_WDS;
use crate::tpc::{KernelSpec, Operand, U32Slice};

fn read_words(d: &Dag, addr: u64, count: usize) -> Vec<u32> {
    let off = (addr - d.storage.address()) as usize;
    d.image[off..off + 4 * count]
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

fn expected_chunks(wds: usize) -> (u32, u32) {
    let dyn_c = (4 + wds).div_ceil(64) as u32;
    let st_c = match wds {
        2..=31 => 1,
        32..=62 => 2,
        63..=64 => 3,
        _ => panic!("unexpected wd count {wds}"),
    };
    (dyn_c, st_c)
}

fn collect_descriptors(nodes: &[Node], members: &[usize]) -> Vec<[[u32; 182]; 2]> {
    let mut out = Vec::new();
    for &id in members {
        match &nodes[id].op {
            Operation::Gemm(g) => {
                for tile in 0..g.tile_count() {
                    out.push([
                        *g.descriptor(tile, 0, 0).unwrap().words(),
                        *g.descriptor(tile, 1, 0).unwrap().words(),
                    ]);
                }
            }
            Operation::Fp32(g) => {
                for tile in 0..g.tile_count() {
                    out.push([
                        *g.descriptor(tile, 0, 0).unwrap().words(),
                        *g.descriptor(tile, 1, 0).unwrap().words(),
                    ]);
                }
            }
            _ => panic!("non-ordinary operation in MatrixRun"),
        }
    }
    out
}

/// Independent byte-level decoder for a multi-chunk stock MatrixRun dispatch.
/// Checks every dynamic word, chunk boundary NOP, static descriptor, program
/// byte (gates + full 184-word WREG_BULK with no shortening), context, and CCB
/// chunk flags without relying on Train's internal helpers.
fn decode_stock_run(
    d: &Dag,
    dispatch_idx: usize,
    gates: &[Vec<u32>; 2],
    expected_descs: &[[[u32; 182]; 2]],
) {
    let wds = expected_descs.len();
    let (exp_d, exp_s) = expected_chunks(wds);
    let Dispatch::Single(job, dyn_c, st_c) = d.dispatches[dispatch_idx] else {
        panic!("expected Dispatch::Single for MatrixRun at {dispatch_idx}");
    };
    assert_eq!((dyn_c, st_c), (exp_d, exp_s));
    assert_eq!(job.group, Group::Mme);
    assert!(job.per_engine);
    assert_eq!(job.program_bytes, 736 + 4 * gates[0].len() as u32);
    let ctx_addr = job.context.expect("MatrixRun requires MME context");
    assert_eq!(read_words(d, ctx_addr, 9), mme_context(CMD_COMMIT));

    let ecb_addr = (job.program & !0xffff_ffff) | u64::from(job.ecb);
    let dyn_words = read_words(d, ecb_addr, dyn_c as usize * 64);
    assert_eq!(dyn_words[0], ((dyn_c * 256) << 8) | (1 << 5));
    assert_eq!(dyn_words[1], 0x101); // NOP | SWITCH
    assert_eq!(dyn_words[2], 3 | (1 << 4) | (2 << 5) | (36 << 8)); // SCHED_DMA 36B
    assert_eq!(dyn_words[3], 0);
    for i in 0..wds {
        let want = 2 | (1 << 4) | (u32::from(i == 0) << 5);
        assert_eq!(dyn_words[4 + i], want, "dynamic WD {i} mismatch");
    }
    let dyn_end = 4 + wds;
    if !dyn_end.is_multiple_of(64) {
        let pad = 64 - dyn_end % 64 - 1;
        assert_eq!(dyn_words[dyn_end], 1 | ((pad as u32) << 9));
        assert!(dyn_words[dyn_end + 1..].iter().all(|&w| w == 0));
    }

    let mut max_offset = 0u32;
    let mut expected_prog_off = 0u32;
    for (cp, gate) in gates.iter().enumerate() {
        let st_addr = ecb_addr + u64::from(dyn_c + st_c * cp as u32) * 256;
        let st_words = read_words(d, st_addr, st_c as usize * 64);
        assert_eq!(st_words[0], ((st_c * 256) << 8) | (1 << 5));
        let mut pos = 1usize;
        let mut seen = 0usize;
        loop {
            let w = st_words[pos];
            if w == 0x101 {
                pos += 1;
                break;
            }
            if w & 0x1ff == 1 {
                let pad = (w >> 9) as usize;
                assert!(
                    st_words[pos + 1..pos + 1 + pad].iter().all(|&z| z == 0),
                    "nonzero static chunk pad"
                );
                pos += 1 + pad;
                continue;
            }
            // No two-word STATIC_DESC_V2 may start on the last word of a 256B chunk.
            assert_ne!(pos % 64, 63, "STATIC_DESC_V2 straddled 256B chunk boundary");
            assert_eq!(w & !(0x1fff << 16), 5 | (1 << 4) | (0xfe << 8) | (1 << 29));
            let bytes = (w >> 16) & 0x1fff;
            let offset = st_words[pos + 1];
            assert_eq!(
                offset, expected_prog_off,
                "program offset cp={cp} wd={seen}"
            );
            max_offset = max_offset.max(offset);
            let want_bytes = 736 + if seen == 0 { 4 * gate.len() as u32 } else { 0 };
            assert_eq!(bytes, want_bytes);
            let prog = read_words(d, job.program + u64::from(offset), (bytes / 4) as usize);
            let mut cursor = 0usize;
            if seen == 0 {
                assert_eq!(&prog[..gate.len()], gate.as_slice());
                cursor = gate.len();
            }
            assert_eq!(
                &prog[cursor..],
                mme_program(&expected_descs[seen][cp]).unwrap().as_slice(),
                "full descriptor mismatch cp={cp} wd={seen}"
            );
            expected_prog_off += bytes;
            seen += 1;
            pos += 2;
        }
        assert_eq!(seen, wds, "static descriptor count cp={cp}");
        let rem = st_words.len() - pos;
        assert!(rem < 64);
        if rem > 0 {
            assert_eq!(st_words[pos], 1 | (((rem - 1) as u32) << 9));
            assert!(st_words[pos + 1..].iter().all(|&z| z == 0));
        }
    }
    assert_eq!(ctx_addr, job.program + u64::from(expected_prog_off));
    if wds >= 46 {
        assert!(
            max_offset >= 65536,
            "expected 64 KiB crossing for wds={wds}, got max_offset={max_offset:#x}"
        );
    } else if wds == 45 {
        assert!(
            max_offset + 736 > 65536,
            "expected 64 KiB crossing mid-descriptor for wds=45"
        );
    }

    // Verify CCB single-chunk bits and chunk counts on a wrapping PI.
    let mut ccb = Ccb::new(u32::MAX - 3, 256, 4).unwrap();
    ccb.compute_lists_dispatch(1, CG, &[(job, dyn_c, st_c)])
        .unwrap();
    let words = ccb.finish().unwrap();
    let single = u32::from(st_c == 1) | (u32::from(dyn_c == 1) << 1);
    let dispatch_dw0 = 7 | (1 << 7) | ((Group::Mme as u32) << 10) | (single << 14);
    let dispatch_dw1 = dyn_c | (st_c << 16);
    assert!(
        words
            .windows(3)
            .any(|w| w == [dispatch_dw0, dispatch_dw1, job.ecb]),
        "missing DISPATCH_COMPUTE_ECB_LIST_V3 for (d={dyn_c}, s={st_c})"
    );
}

fn big_arena() -> Span {
    span(64 << 20, 64 << 20)
}

/// Construct an ordinary BF16 or FP32 product with an exact `tile_count() == tiles`,
/// preserving non-contiguous A stride `128` (`tile_shape = (64, 1024)`).
fn strided_multi_tile(
    arena: Span,
    a_off: u64,
    b_off: u64,
    c_off: u64,
    tiles: u32,
    fp32: Option<BLayout>,
    after: Vec<usize>,
) -> Node {
    let n = 1024 * tiles;
    let a = Bf16Matrix::new(arena.address() + a_off, 256, 128);
    let op = match fp32 {
        None => {
            let b = Bf16Matrix::new(arena.address() + b_off, u64::from(64 * n) * 2, n);
            let c = Bf16Matrix::new(arena.address() + c_off, u64::from(n) * 2, n);
            let g = Gemm::bf16(1, 64, n, a, b, c).unwrap();
            assert_eq!(g.tile_count(), tiles);
            Operation::Gemm(g)
        }
        Some(layout) => {
            let b_stride = if layout == BLayout::Kn { n } else { 64 };
            let b = Bf16Matrix::new(arena.address() + b_off, u64::from(64 * n) * 2, b_stride);
            let c = Fp32Matrix::new(arena.address() + c_off, u64::from(n) * 4, n);
            let g = Fp32Gemm::new(1, 64, n, layout, a, b, c).unwrap();
            assert_eq!(g.tile_count(), tiles);
            Operation::Fp32(g)
        }
    };
    Node { op, after }
}

fn dense_row_multi_tile(
    arena: Span,
    a_off: u64,
    b_off: u64,
    c_off: u64,
    tiles: u32,
    fp32: Option<BLayout>,
    after: Vec<usize>,
) -> Node {
    let m = 64 * tiles;
    let a = Bf16Matrix::new(arena.address() + a_off, u64::from(m * 64) * 2, 64);
    let b = Bf16Matrix::new(arena.address() + b_off, 64 * 64 * 2, 64);
    let op = match fp32 {
        None => {
            let g = Gemm::contiguous(
                m,
                64,
                64,
                Input::Bf16,
                arena.address() + a_off,
                arena.address() + b_off,
                arena.address() + c_off,
            )
            .unwrap();
            assert_eq!(g.tile_count(), tiles);
            Operation::Gemm(g)
        }
        Some(layout) => {
            let c = Fp32Matrix::new(arena.address() + c_off, u64::from(m * 64) * 4, 64);
            let g = Fp32Gemm::new(m, 64, 64, layout, a, b, c).unwrap();
            assert_eq!(g.tile_count(), tiles);
            Operation::Fp32(g)
        }
    };
    Node { op, after }
}

fn tpc_node(k: &Authenticated<'_>, src: usize, dst: usize, after: Vec<usize>) -> Node {
    Node {
        op: add_from(k, src, dst, Cache::Prefetch),
        after,
    }
}

pub(super) fn check_marked_and_workers(d: &Dag, expected_workers: usize) {
    let pages = d.marker_pages();
    assert!((1..=2).contains(&pages));
    let mark_span = span(9 << 20, (pages * PAGE) as u64);
    let marked = d.marked(mark_span).unwrap();
    assert_eq!(marked.increments(), d.increments());
    assert_eq!(marked.counters(), d.counters());
    if pages == 2 {
        // Undersized 1-page marker buffer must be rejected.
        assert!(matches!(
            d.marked(span(9 << 20, PAGE as u64)),
            Err(PacketError::Address)
        ));
    }
    worker_trace::check_streams(d, expected_workers);
}

#[test]
fn all_supported_lengths_2_through_64_and_multi_run_splits_keep_controls_unchanged() {
    let k = kernel(&[0; 32]);
    let mon = pool().monitor_plan(1, 0, 24, Group::Mme, None).unwrap();
    let tpc_gate = [0, 1].map(|cp| {
        let mut g = pool().arm_message(&mon, cp).to_vec();
        g.extend(qman_fence3());
        g
    });

    // Sweep every supported length 2..=64 behind a TPC producer and before a
    // joining TPC consumer.
    for n in 2..=64usize {
        let mut nodes = vec![tpc_node(&k, 0, 2, vec![])];
        for j in 0..n {
            nodes.push(product(2, 1, 3 + j, vec![0]));
        }
        nodes.push(Node {
            op: add_from(&k, 3 + n - 1, 200, Cache::Resident),
            after: (1..=n).collect(),
        });

        let wide =
            Dag::new_wide_pairs(&nodes, &[data()], commands(), &[(code(), &k)], &pool()).unwrap();
        let long =
            Dag::new_long_runs(&nodes, &[data()], commands(), &[(code(), &k)], &pool()).unwrap();

        // Control (wide_pairs) remains unchanged at 31 WDs/list.
        assert_eq!(wide.increments(), 4 + n.div_ceil(31) as u32);
        // Long runs group up to 64 WDs/list into a single MatrixRun.
        assert_eq!(long.increments(), 5);
        assert_eq!(long.counters(), wide.counters());
        assert_eq!(long.stock_mme_wds(), n as u32);
        assert_eq!(long.independent_pairs(), 0);

        let r = long.schedule_report().unwrap();
        assert!(r.order().eq(0..n + 2));
        assert_eq!(r.groups.len(), 3);
        assert_eq!(r.groups[1].nodes.len(), n);
        assert_eq!(r.groups[1].kind, WorkKind::MatrixRun);
        let descs = collect_descriptors(&nodes, &r.groups[1].nodes);
        decode_stock_run(&long, 2, &tpc_gate, &descs);
        if [2, 30, 31, 32, 45, 46, 60, 61, 62, 63, 64].contains(&n) {
            check_marked_and_workers(&long, 48 + 2);
        }
    }

    // Lengths > 64 (65, 124, 127, 128) behind a TPC producer split cleanly at 64 WDs.
    for n in [65usize, 124, 127, 128] {
        let mut nodes = vec![tpc_node(&k, 0, 2, vec![])];
        for j in 0..n {
            nodes.push(product(2, 1, 3 + j, vec![0]));
        }
        let wide =
            Dag::new_wide_pairs(&nodes, &[data()], commands(), &[(code(), &k)], &pool()).unwrap();
        let long =
            Dag::new_long_runs(&nodes, &[data()], commands(), &[(code(), &k)], &pool()).unwrap();
        let runs = n.div_ceil(MAX_WDS);
        assert_eq!(runs, 2);
        assert_eq!(wide.increments(), 2 + n.div_ceil(31) as u32);
        assert_eq!(long.increments(), 2 + runs as u32);
        assert_eq!(long.counters(), wide.counters());
        assert_eq!(long.stock_mme_wds(), n as u32);
        let r = long.schedule_report().unwrap();
        assert_eq!(r.groups.len(), 1 + runs);
        assert_eq!(r.groups[1].nodes.len(), 64);
        assert_eq!(r.groups[1].kind, WorkKind::MatrixRun);
        let tail = n - 64;
        assert_eq!(r.groups[2].nodes.len(), tail);
        assert_eq!(
            r.groups[2].kind,
            if tail == 1 {
                WorkKind::Matrix
            } else {
                WorkKind::MatrixRun
            }
        );
        decode_stock_run(
            &long,
            2,
            &tpc_gate,
            &collect_descriptors(&nodes, &r.groups[1].nodes),
        );
        if tail >= 2 {
            decode_stock_run(
                &long,
                3,
                &[vec![], vec![]],
                &collect_descriptors(&nodes, &r.groups[2].nodes),
            );
        }
        check_marked_and_workers(&long, 24 + 2 * runs);
    }

    // Pure matrix-only 124..=128 tests the exact 1-page vs 2-page sequence marker
    // threshold: 64+60 (3840 B) and 64+61 (4096 B) fit 1 page; 64+62 and 64+64
    // (4608 B) require 2 marker pages and reject undersized 1-page spans.
    for (n, want_pages) in [(124usize, 1usize), (125, 1), (126, 2), (128, 2)] {
        let nodes = (0..n)
            .map(|j| product(0, 1, 2 + j, vec![]))
            .collect::<Vec<_>>();
        let d = Dag::new_long_runs(&nodes, &[data()], commands(), &[], &pool()).unwrap();
        assert_eq!(d.increments(), 2);
        assert_eq!(d.marker_pages(), want_pages);
        let r = d.schedule_report().unwrap();
        assert_eq!(r.groups.len(), 2);
        assert_eq!(r.groups[0].kind, WorkKind::MatrixRun);
        assert_eq!(r.groups[1].kind, WorkKind::MatrixRun);
        decode_stock_run(
            &d,
            0,
            &[vec![], vec![]],
            &collect_descriptors(&nodes, &r.groups[0].nodes),
        );
        decode_stock_run(
            &d,
            1,
            &[vec![], vec![]],
            &collect_descriptors(&nodes, &r.groups[1].nodes),
        );
        check_marked_and_workers(&d, 4);
    }
}

#[test]
fn multi_tile_products_2_through_64_mixed_combinations_and_over_64_fallback() {
    let k = kernel(&[0; 32]);
    let arena = big_arena();
    let buffers = [data(), arena];

    // Single BF16 multi-tile product for every tile count 2..=64 (1 member, 1 dispatch).
    for tiles in 2..=64u32 {
        let nodes = [strided_multi_tile(
            arena,
            0,
            4096,
            16 << 20,
            tiles,
            None,
            vec![],
        )];
        let wide = Dag::new_wide_pairs(&nodes, &buffers, commands(), &[], &pool()).unwrap();
        let long = Dag::new_long_runs(&nodes, &buffers, commands(), &[], &pool()).unwrap();
        assert_eq!(wide.increments(), tiles);
        assert_eq!(
            wide.schedule_report().unwrap().groups[0].kind,
            WorkKind::Matrix
        );
        assert_eq!(long.increments(), 1);
        assert_eq!(long.stock_mme_wds(), tiles);
        let r = long.schedule_report().unwrap();
        assert_eq!(r.groups.len(), 1);
        assert_eq!(r.groups[0].kind, WorkKind::MatrixRun);
        assert_eq!(r.groups[0].nodes, [0]);
        let descs = collect_descriptors(&nodes, &[0]);
        decode_stock_run(&long, 0, &[vec![], vec![]], &descs);
        if [2, 8, 16, 31, 32, 45, 60, 61, 62, 63, 64].contains(&tiles) {
            check_marked_and_workers(&long, 2);
        }
    }

    // Single FP32 multi-tile products in both Kn and Nk layouts across chunk boundaries.
    for layout in [BLayout::Kn, BLayout::Nk] {
        for tiles in [2u32, 16, 31, 32, 60, 61, 62, 63, 64] {
            let nodes = [strided_multi_tile(
                arena,
                0,
                4096,
                16 << 20,
                tiles,
                Some(layout),
                vec![],
            )];
            let wide = Dag::new_wide_pairs(&nodes, &buffers, commands(), &[], &pool()).unwrap();
            let long = Dag::new_long_runs(&nodes, &buffers, commands(), &[], &pool()).unwrap();
            assert_eq!(wide.increments(), tiles);
            assert_eq!(long.increments(), 1);
            assert_eq!(
                long.schedule_report().unwrap().groups[0].kind,
                WorkKind::MatrixRun
            );
            decode_stock_run(
                &long,
                0,
                &[vec![], vec![]],
                &collect_descriptors(&nodes, &[0]),
            );
            check_marked_and_workers(&long, 2);
        }
    }

    // Combined multi-tile BF16 + FP32 Kn + FP32 Nk totaling 64 WDs (16 + 16 + 32)
    // and split check when sum exceeds 64 (32 + 33 = 65 -> two runs, never splitting a product).
    let combined = [
        dense_row_multi_tile(arena, 0, 1 << 20, 4 << 20, 16, None, vec![]),
        dense_row_multi_tile(arena, 0, 1 << 20, 8 << 20, 16, Some(BLayout::Kn), vec![]),
        dense_row_multi_tile(arena, 0, 1 << 20, 12 << 20, 32, Some(BLayout::Nk), vec![]),
    ];
    let d = Dag::new_long_runs(&combined, &buffers, commands(), &[], &pool()).unwrap();
    assert_eq!(d.increments(), 1);
    assert_eq!(d.stock_mme_wds(), 64);
    assert_eq!(d.schedule_report().unwrap().groups[0].nodes, [0, 1, 2]);
    assert_eq!(
        d.schedule_report().unwrap().groups[0].kind,
        WorkKind::MatrixRun
    );
    decode_stock_run(
        &d,
        0,
        &[vec![], vec![]],
        &collect_descriptors(&combined, &[0, 1, 2]),
    );
    check_marked_and_workers(&d, 2);

    let split = [
        strided_multi_tile(arena, 0, 4096, 16 << 20, 32, None, vec![]),
        strided_multi_tile(arena, 0, 4096, 20 << 20, 33, None, vec![]),
    ];
    let d = Dag::new_long_runs(&split, &buffers, commands(), &[], &pool()).unwrap();
    assert_eq!(d.increments(), 2);
    let r = d.schedule_report().unwrap();
    assert_eq!(r.groups.len(), 2);
    assert_eq!(r.groups[0].nodes, [0]);
    assert_eq!(r.groups[1].nodes, [1]);
    assert_eq!(r.groups[0].kind, WorkKind::MatrixRun);
    assert_eq!(r.groups[1].kind, WorkKind::MatrixRun);
    decode_stock_run(&d, 0, &[vec![], vec![]], &collect_descriptors(&split, &[0]));
    decode_stock_run(&d, 1, &[vec![], vec![]], &collect_descriptors(&split, &[1]));

    // Multi-tile > 64 fallback: 65 tiles (BF16 and FP32) falls back to ordinary Matrix.
    for fp32 in [None, Some(BLayout::Kn), Some(BLayout::Nk)] {
        let over = [
            strided_multi_tile(arena, 0, 4096, 16 << 20, 10, None, vec![]),
            strided_multi_tile(arena, 0, 4096, 20 << 20, 65, fp32, vec![]),
            strided_multi_tile(arena, 0, 4096, 28 << 20, 10, None, vec![]),
        ];
        let d = Dag::new_long_runs(&over, &buffers, commands(), &[], &pool()).unwrap();
        assert_eq!(d.increments(), 1 + 65 + 1);
        assert_eq!(d.stock_mme_wds(), 85);
        let r = d.schedule_report().unwrap();
        assert_eq!(r.groups.len(), 3);
        assert_eq!(r.groups[0].kind, WorkKind::MatrixRun);
        assert_eq!(r.groups[1].kind, WorkKind::Matrix);
        assert_eq!(r.groups[2].kind, WorkKind::MatrixRun);
    }

    // Multi-tile > 8 followed by 2-tile + independent TPC preserves the TPC pair!
    let pair_preserve = [
        dense_row_multi_tile(arena, 0, 1 << 20, 4 << 20, 10, None, vec![]),
        dense_row_multi_tile(arena, 0, 1 << 20, 8 << 20, 2, None, vec![]),
        tpc_node(&k, 0, 30, vec![]),
    ];
    let d = Dag::new_long_runs(
        &pair_preserve,
        &buffers,
        commands(),
        &[(code(), &k)],
        &pool(),
    )
    .unwrap();
    assert_eq!(d.increments(), 2);
    assert_eq!(d.independent_pairs(), 1);
    let r = d.schedule_report().unwrap();
    assert_eq!(r.groups[0].kind, WorkKind::MatrixRun);
    assert_eq!(r.groups[0].nodes, [0]);
    assert_eq!(
        r.groups[1].kind,
        WorkKind::IndependentRun {
            first_product: 1,
            products: 1,
            descriptors: 2,
        }
    );
    check_marked_and_workers(&d, 2 + 26);
}

#[test]
fn permuted_predecessor_sets_gate_coverage_and_mandatory_mme_proofs() {
    let k = kernel(&[0; 32]);

    // Permuted identical predecessor sets (including TPC + multiple MME predecessors).
    let nodes = [
        product(0, 1, 2, vec![]),
        tpc_node(&k, 0, 3, vec![]),
        product(0, 1, 4, vec![]),
        product(3, 1, 5, vec![0, 1, 2]),
        product(3, 1, 6, vec![2, 0, 1]),
        product(3, 1, 7, vec![1, 2, 0]),
        // Non-equal predecessor set must NOT join the run.
        product(3, 1, 8, vec![1, 2]),
    ];
    let wide =
        Dag::new_wide_pairs(&nodes, &[data()], commands(), &[(code(), &k)], &pool()).unwrap();
    let long = Dag::new_long_runs(&nodes, &[data()], commands(), &[(code(), &k)], &pool()).unwrap();
    // wide_pairs keeps permuted predecessor sets separate.
    assert!(wide.increments() > long.increments());
    let r = long.schedule_report().unwrap();
    let run_group = r
        .groups
        .iter()
        .find(|g| g.nodes == [3, 4, 5])
        .expect("expected permuted predecessors [3, 4, 5] to form one MatrixRun");
    assert_eq!(run_group.kind, WorkKind::MatrixRun);
    assert!(
        r.groups
            .iter()
            .any(|g| g.nodes == [6] && g.kind == WorkKind::Matrix)
    );
    let run_idx = long
        .dispatches
        .iter()
        .position(|d| matches!(d, Dispatch::Single(j, 1, 1) if j.group == Group::Mme && j.program_bytes == 760))
        .expect("expected gated MatrixRun dispatch");
    let mon = pool().monitor_plan(1, 0, 24, Group::Mme, None).unwrap();
    let gate = [0, 1].map(|cp| {
        let mut g = pool().arm_message(&mon, cp).to_vec();
        g.extend(qman_fence3());
        g
    });
    decode_stock_run(
        &long,
        run_idx,
        &gate,
        &collect_descriptors(&nodes, &[3, 4, 5]),
    );
    check_marked_and_workers(&long, 26 + 2 + 2 + 2);

    // Mandatory MME proof from a shared fork: Chain(0, 1, 2) transfers Node 1's proof
    // to Node 2 (mandatory_mme[1] = true, MME SOB 0 target 2). 32 sibling consumers
    // form one 32-WD MatrixRun under LongRuns (vs 31 + 1 under WidePairs) and keep
    // the exact mandatory MME monitor gate on both CPs.
    let mut fork_nodes = triples(&k, 1);
    for j in 0..32usize {
        fork_nodes.push(product(3, 1, 10 + j, vec![1]));
    }
    let fork_wide =
        Dag::new_wide_pairs(&fork_nodes, &[data()], commands(), &[(code(), &k)], &pool()).unwrap();
    let fork_long =
        Dag::new_long_runs(&fork_nodes, &[data()], commands(), &[(code(), &k)], &pool()).unwrap();
    assert_eq!(fork_wide.increments(), fork_long.increments() + 1);
    assert_eq!(fork_long.counters(), [2, 0]);
    let fork_r = fork_long.schedule_report().unwrap();
    assert_eq!(fork_r.groups.len(), 2);
    assert_eq!(fork_r.groups[0].kind, WorkKind::Chain);
    assert_eq!(fork_r.groups[1].kind, WorkKind::MatrixRun);
    assert_eq!(fork_r.groups[1].nodes.len(), 32);
    let mon_mme = pool().monitor_plan(0, 0, 2, Group::Mme, None).unwrap();
    let mme_gate = [0, 1].map(|cp| {
        let mut g = pool().arm_message(&mon_mme, cp).to_vec();
        g.extend(qman_fence3());
        g
    });
    decode_stock_run(
        &fork_long,
        2,
        &mme_gate,
        &collect_descriptors(&fork_nodes, &fork_r.groups[1].nodes),
    );
    check_marked_and_workers(&fork_long, 26 + 2);

    // High fan-in gates: test 12 (packed first <= 1024), 13 (packed first == 0),
    // and 32 / 64 edges (up to max 384 gate words) across both 31 and 64 WDs.
    for (wds, arms) in [(2usize, 64usize), (29, 13), (30, 12), (31, 13), (64, 64)] {
        let mut nodes = (0..wds)
            .map(|i| product(0, 1, 2 + i, vec![]))
            .collect::<Vec<_>>();
        let mut gates = [Vec::new(), Vec::new()];
        for g in 0..arms {
            let mon = pool()
                .monitor_plan(1, 0, 24 * (g as u32 + 1), Group::Mme, None)
                .unwrap();
            for (cp, buf) in gates.iter_mut().enumerate() {
                buf.extend(pool().arm_message(&mon, cp));
                buf.extend(qman_fence3());
            }
        }
        let mut d = Dag::empty(commands(), false, None, wds as u32);
        let ids = (0..wds).collect::<Vec<_>>();
        let (job, dc, sc) = d.stage_stock_run(&nodes, &ids, &gates).unwrap();
        d.dispatches.push(Dispatch::Single(job, dc, sc));
        decode_stock_run(&d, 0, &gates, &collect_descriptors(&nodes, &ids));
        check_marked_and_workers(&d, 2);
        nodes.clear();
    }
}

#[test]
fn hazards_preserved_paths_64kib_crossings_and_negative_cases() {
    let k = kernel(&[0; 32]);
    let arena = big_arena();
    let buffers = [data(), arena];

    // 1. Data hazards (RAW, WAW, WAR) are rejected.
    let raw = [product(0, 1, 2, vec![]), product(2, 1, 3, vec![])];
    assert!(matches!(
        Dag::new_long_runs(&raw, &[data()], commands(), &[], &pool()),
        Err(PacketError::Address)
    ));
    let waw = [product(0, 1, 2, vec![]), product(0, 1, 2, vec![])];
    assert!(matches!(
        Dag::new_long_runs(&waw, &[data()], commands(), &[], &pool()),
        Err(PacketError::Address)
    ));
    let war = [product(2, 1, 3, vec![]), product(0, 1, 2, vec![])];
    assert!(matches!(
        Dag::new_long_runs(&war, &[data()], commands(), &[], &pool()),
        Err(PacketError::Address)
    ));

    // 2. Control-only hazard between products prevents grouping.
    let ctrl = [
        product(0, 1, 2, vec![]),
        product(0, 1, 3, vec![0]),
        product(0, 1, 4, vec![0]),
    ];
    let d = Dag::new_long_runs(&ctrl, &[data()], commands(), &[], &pool()).unwrap();
    let r = d.schedule_report().unwrap();
    assert_eq!(r.groups.len(), 2);
    assert_eq!(r.groups[0].nodes, [0]);
    assert_eq!(r.groups[0].kind, WorkKind::Matrix);
    assert_eq!(r.groups[1].nodes, [1, 2]);
    assert_eq!(r.groups[1].kind, WorkKind::MatrixRun);

    // 3. Reduction never enters MatrixRun; Chain is never stolen.
    let a = Bf16Matrix::new(arena.address(), 8192, 4096);
    let b = Bf16Matrix::new(arena.address() + (4 << 20), 16 << 20, 2048);
    let c = Bf16Matrix::new(arena.address() + (24 << 20), 4096, 2048);
    let red = PairedReduction::bf16(Gemm::bf16(1, 4096, 2048, a, b, c).unwrap()).unwrap();
    let red_nodes = [
        Node {
            op: Operation::Reduction(red),
            after: vec![],
        },
        product(0, 1, 4, vec![]),
        product(0, 1, 5, vec![]),
    ];
    let d = Dag::new_long_runs(&red_nodes, &buffers, commands(), &[], &pool()).unwrap();
    let r = d.schedule_report().unwrap();
    assert_eq!(r.groups[0].kind, WorkKind::Matrix);
    assert_eq!(r.groups[0].nodes, [0]);
    assert_eq!(r.groups[1].kind, WorkKind::MatrixRun);
    assert_eq!(r.groups[1].nodes, [1, 2]);
    // Verify stage_stock_run itself rejects Reduction directly.
    let mut empty = Dag::empty(commands(), false, None, 2);
    assert!(matches!(
        empty.stage_stock_run(&red_nodes, &[0], &[vec![], vec![]]),
        Err(PacketError::Job)
    ));

    let mut chain_nodes = vec![
        dense_row_multi_tile(arena, 0, 1 << 20, 4 << 20, 4, None, vec![]),
        product(0, 1, 2, vec![]),
        tpc_node(&k, 2, 3, vec![1]),
        product(3, 1, 4, vec![2]),
    ];
    let d =
        Dag::new_long_runs(&chain_nodes, &buffers, commands(), &[(code(), &k)], &pool()).unwrap();
    assert_eq!(d.fused_chains(), 1);
    let r = d.schedule_report().unwrap();
    assert_eq!(r.groups[0].kind, WorkKind::MatrixRun);
    assert_eq!(r.groups[0].nodes, [0]);
    assert_eq!(r.groups[1].kind, WorkKind::Chain);
    assert_eq!(r.groups[1].nodes, [1, 2, 3]);
    chain_nodes.clear();

    // 4. 64 KiB boundary crossing inside commands span (starts 4 KiB before 64 KiB boundary).
    let cross_64k = span(0xf000, 1 << 20);
    let nodes64 = (0..64)
        .map(|i| product(0, 1, 2 + i, vec![]))
        .collect::<Vec<_>>();
    let d = Dag::new_long_runs(&nodes64, &[data()], cross_64k, &[], &pool()).unwrap();
    assert_eq!(d.increments(), 1);
    assert!(d.image().0.bytes() > 65536);
    decode_stock_run(
        &d,
        0,
        &[vec![], vec![]],
        &collect_descriptors(&nodes64, &(0..64).collect::<Vec<_>>()),
    );
    check_marked_and_workers(&d, 2);

    // 5. 256 MiB HBM region boundary crossing fails closed.
    let near_256m = Arena::hbm(0x1001_6000_5fff_0000, 0x20000)
        .unwrap()
        .backing();
    assert!(matches!(
        Dag::new_long_runs(&nodes64, &[data()], near_256m, &[], &pool()),
        Err(PacketError::Address)
    ));

    // 6. Train::stock_pages / Train::stock / stage_stock_run negative bounds.
    for bad_wds in [0, 1, MAX_WDS + 1, usize::MAX] {
        assert!(matches!(
            Train::stock_pages(bad_wds, 0),
            Err(PacketError::Length)
        ));
    }
    for bad_gates in [1, 3, 385, 386, usize::MAX] {
        assert!(matches!(
            Train::stock_pages(2, bad_gates),
            Err(PacketError::Length)
        ));
    }
    let two_pages = span(0, (Train::stock_pages(2, 0).unwrap() * PAGE) as u64);
    assert!(matches!(
        Train::stock(two_pages, 2, &[vec![0; 6], vec![]], |_, _| Ok([0; 182])),
        Err(PacketError::Job)
    ));
    let unaligned = span(256, (Train::stock_pages(2, 0).unwrap() * PAGE) as u64);
    assert!(matches!(
        Train::stock(unaligned, 2, &[vec![], vec![]], |_, _| Ok([0; 182])),
        Err(PacketError::Job)
    ));
    let wrong_len = span(0, ((Train::stock_pages(2, 0).unwrap() + 1) * PAGE) as u64);
    assert!(matches!(
        Train::stock(wrong_len, 2, &[vec![], vec![]], |_, _| Ok([0; 182])),
        Err(PacketError::Job)
    ));
    let mut empty = Dag::empty(commands(), false, None, 65);
    let over_nodes = (0..65)
        .map(|i| product(0, 1, 2 + i, vec![]))
        .collect::<Vec<_>>();
    assert!(matches!(
        empty.stage_stock_run(&over_nodes, &(0..65).collect::<Vec<_>>(), &[vec![], vec![]]),
        Err(PacketError::Length)
    ));
    assert!(matches!(
        empty.stage_stock_run(&over_nodes, &[], &[vec![], vec![]]),
        Err(PacketError::Length)
    ));

    // 7. Insufficient command span fails closed.
    let tiny = span(0, 8 * PAGE as u64);
    assert!(matches!(
        Dag::new_long_runs(&nodes64, &[data()], tiny, &[], &pool()),
        Err(PacketError::CommandSpace)
    ));
}

pub(super) fn pub_code() -> Span {
    span(13 << 20, 65536)
}

pub(super) fn route_writer(words: u32, offset: u64, after: Vec<usize>) -> Node {
    let slice = U32Slice {
        output: 0,
        offset_scalar: 0,
        words,
    };
    let auth = KernelSpec {
        text_sha384: sha384(&[0; 64]),
        operands: &[Operand::Output(Element::U32)],
        scalar_words: 1,
        validate: |_, _, _| Ok(()),
    }
    .authenticate_u32_slice(Kernel::binary(&[0; 64]).unwrap(), slice)
    .unwrap();
    let (dst, off) = slice
        .descriptor(
            matrix(32),
            matrix(32)
                .subspan(4 * offset, 4 * u64::from(words))
                .unwrap(),
        )
        .unwrap();
    Node {
        op: Operation::Tpc(
            auth.launch(
                &[data(), pub_code()],
                pub_code(),
                &[dst],
                &[off],
                IndexSpace {
                    base: [0; 5],
                    grid: [1; 5],
                    box_size: [1; 5],
                    first_tpc: 0,
                },
                Cache::Prefetch,
            )
            .unwrap(),
        ),
        after,
    }
}

pub(super) fn compact_train(slots: u32, offset: u64, dst: usize, after: Vec<usize>) -> Node {
    let len = u64::from(slots) * 128;
    Node {
        op: Operation::CompactMme(
            CompactTrain::packed(
                64,
                64,
                1,
                slots,
                &[(slots, Input::Bf16)],
                matrix(7).subspan(0, len).unwrap(),
                matrix(8),
                1,
                matrix(dst).subspan(0, len).unwrap(),
                matrix(32)
                    .subspan(4 * offset, 4 * u64::from(slots))
                    .unwrap(),
            )
            .unwrap(),
        ),
        after,
    }
}

pub(super) fn prepare_compact(
    nodes: &[Node],
    extra_buf: Option<Span>,
    policy: Fusion,
    depth: u32,
) -> Result<Dag> {
    let pages = Dag::page_count(nodes)?;
    let mut buffers = vec![data()];
    if let Some(b) = extra_buf {
        buffers.push(b);
    }
    Dag::new_with_capabilities(
        nodes,
        &buffers,
        span(0, (pages * PAGE) as u64),
        &[
            KernelBinding::from_authenticated(code(), &kernel(&[0; 32])),
            KernelBinding::from_authenticated(pub_code(), &kernel(&[0; 64])),
        ],
        &pool(),
        None,
        Signaling::Fused {
            table: Some(span(10 << 20, PAGE as u64)),
            depth,
            policy,
        },
    )
}

pub(super) fn assert_same_compact_table(a: &Dag, b: &Dag) {
    let pa = a.compact_plan().unwrap();
    let pb = b.compact_plan().unwrap();
    assert_eq!(pa.table_bytes, pb.table_bytes);
    assert_eq!(pa.passthrough_zero_spans, pb.passthrough_zero_spans);
    assert_eq!(pa.resets_wd_seq, pb.resets_wd_seq);
    assert_eq!(pa.total_mme_wds, pb.total_mme_wds);
    assert_eq!(pa.compact_wds, pb.compact_wds);
    assert_eq!(pa.passthrough_wds, pb.passthrough_wds);
    assert_eq!(a.stock_mme_wds(), b.stock_mme_wds());
    assert_eq!(pa.cfg, pb.cfg);
}

#[test]
fn compact_long_runs_preserve_cursor_lead_reservation_routed_sync_and_windows() {
    let arena = big_arena();

    // 1. 64 single-tile products before a publication: blocked keeps 1 64-WD MatrixRun,
    //    unblocked reserves the 64th as PublicationWithProduct leaving a 63-WD MatrixRun.
    for blocked in [true, false] {
        let mut nodes = (0..64)
            .map(|i| product(0, 1, 40 + i, vec![]))
            .collect::<Vec<_>>();
        let after = if blocked {
            (0..64).collect()
        } else {
            (0..63).collect()
        };
        nodes.push(route_writer(8, 64, after));
        nodes.push(compact_train(8, 64, 9, vec![64]));
        let routed = prepare_compact(&nodes, None, Fusion::RoutedSync, 128).unwrap();
        let long = prepare_compact(&nodes, None, Fusion::LongRuns, 128).unwrap();
        assert_same_compact_table(&routed, &long);
        let r = long.schedule_report().unwrap();
        assert!(r.order().eq(0..66));
        assert_eq!(r.groups.len(), 2);
        assert_eq!(r.groups[0].kind, WorkKind::MatrixRun);
        if blocked {
            assert_eq!(r.groups[0].nodes.len(), 64);
            assert_eq!(r.groups[1].kind, WorkKind::Publication);
            // RoutedSync used 3 lists (31 + 31 + 2), LongRuns uses 1 list (64) -> saves 2 credits.
            assert_eq!(routed.increments(), long.increments() + 2);
        } else {
            assert_eq!(r.groups[0].nodes.len(), 63);
            assert_eq!(
                r.groups[1].kind,
                WorkKind::PublicationWithProduct { product: 63 }
            );
            assert!(r.blocked_compact_pairs.is_empty());
            // RoutedSync used 3 lists (31 + 31 + 1) before the lead; LongRuns uses 1 list (63) -> saves 2 credits.
            assert_eq!(routed.increments(), long.increments() + 2);
        }
        assert_eq!(long.counters(), routed.counters());
        decode_stock_run(
            &long,
            0,
            &[vec![], vec![]],
            &collect_descriptors(&nodes, &r.groups[0].nodes),
        );
        check_marked_and_workers(&long, 2 + 26);
    }

    // 2. [16-tile product, 1-tile eligible lead] before FusedTpcCompact:
    //    lead reservation pops the 1-tile lead AND keeps the 1-member 16-tile MatrixRun!
    let nodes = [
        dense_row_multi_tile(arena, 0, 1 << 20, 4 << 20, 16, None, vec![]),
        product(0, 1, 2, vec![]),
        route_writer(8, 17, vec![0]),
        compact_train(8, 17, 9, vec![2]),
    ];
    let routed = prepare_compact(&nodes, Some(arena), Fusion::RoutedSync, 128).unwrap();
    let long = prepare_compact(&nodes, Some(arena), Fusion::LongRuns, 128).unwrap();
    assert_same_compact_table(&routed, &long);
    let r = long.schedule_report().unwrap();
    assert!(r.blocked_compact_pairs.is_empty());
    assert_eq!(r.groups.len(), 2);
    assert_eq!(r.groups[0].kind, WorkKind::MatrixRun);
    assert_eq!(r.groups[0].nodes, [0]);
    assert_eq!(
        r.groups[1].kind,
        WorkKind::PublicationWithProduct { product: 1 }
    );
    assert_eq!(routed.increments(), long.increments() + 15);
    assert_eq!(long.counters(), routed.counters());
    check_marked_and_workers(&long, 2 + 26);

    // 3. Single 2-tile product alone before FusedTpcCompact:
    //    must record blocked_compact_pairs ONCE (no duplicate) and emit 1 MatrixRun!
    let single_multi = [
        dense_row_multi_tile(arena, 0, 1 << 20, 4 << 20, 2, None, vec![]),
        route_writer(8, 2, vec![]),
        compact_train(8, 2, 9, vec![1]),
    ];
    let routed = prepare_compact(&single_multi, Some(arena), Fusion::RoutedSync, 128).unwrap();
    let long = prepare_compact(&single_multi, Some(arena), Fusion::LongRuns, 128).unwrap();
    assert_same_compact_table(&routed, &long);
    let r = long.schedule_report().unwrap();
    assert_eq!(r.blocked_compact_pairs, [(2, PairBlock::Product(0))]);
    assert_eq!(r.groups.len(), 2);
    assert_eq!(r.groups[0].kind, WorkKind::MatrixRun);
    assert_eq!(r.groups[0].nodes, [0]);
    assert_eq!(r.groups[1].kind, WorkKind::Publication);
    assert_eq!(routed.increments(), long.increments() + 1);
    check_marked_and_workers(&long, 2 + 26);

    // 4. 64-tile single product in a tight Compact window (depth = 4) and CCB wrap.
    let tight = [
        strided_multi_tile(arena, 0, 4096, 16 << 20, 64, None, vec![]),
        route_writer(8, 64, vec![0]),
        compact_train(8, 64, 9, vec![1]),
        product(0, 1, 2, vec![2]),
    ];
    let long = prepare_compact(&tight, Some(arena), Fusion::LongRuns, 4).unwrap();
    assert_eq!(long.compact_plan().unwrap().passthrough_wds, 65);
    assert_eq!(long.compact_plan().unwrap().compact_wds, 8);
    assert!(!long.windows.is_empty());
    let ccbs = long
        .window_ccbs(Ccb::new(u32::MAX - 3, 256, 4).unwrap(), 1, CG, [4, 24], 4)
        .unwrap();
    assert_eq!(ccbs.len(), long.windows.len());
    check_marked_and_workers(&long, 2 + 26 + 2);

    // Depth 2 cannot fit any 2-credit group (fails closed cleanly).
    assert!(matches!(
        prepare_compact(&tight, Some(arena), Fusion::LongRuns, 2),
        Err(PacketError::Tiles {
            node: 0,
            tiles: 64,
            limit: 1,
            ..
        })
    ));
}

#[test]
fn worker_markers_decode_all_lengths_2_through_64_in_packed_and_unpacked_formats() {
    let mon = pool().monitor_plan(1, 0, 24, Group::Mme, None).unwrap();
    let one_gate = [0, 1].map(|cp| {
        let mut g = pool().arm_message(&mon, cp).to_vec();
        g.extend(qman_fence3());
        g
    });
    let nodes = (0..MAX_WDS)
        .map(|i| product(0, 1, 2 + i, vec![]))
        .collect::<Vec<_>>();
    for wds in 2..=MAX_WDS {
        for gates in [&[vec![], vec![]], &one_gate] {
            let mut d = Dag::empty(commands(), false, None, wds as u32);
            let ids = (0..wds).collect::<Vec<_>>();
            let (job, dc, sc) = d.stage_stock_run(&nodes, &ids, gates).unwrap();
            d.dispatches.push(Dispatch::Single(job, dc, sc));
            // Checks both packed=false and packed=true independently, verifying
            // every QMAN byte, start/end timestamp packet, yield boundary, and page bound.
            worker_trace::check_streams(&d, 2);
            let mark_pages = d.marker_pages();
            assert_eq!(mark_pages, 1);
            let marked = d.marked(span(9 << 20, PAGE as u64)).unwrap();
            assert_eq!(marked.increments(), 1);
        }
    }
}

#[test]
fn long_runs_short_sob_overflow_fails_closed() {
    let k = kernel(&[0; 32]);
    // Each TPC -> MME alternation emits a TPC signal (+24).
    // 0x7fff / 24 = 1365 signals fit; 1366 overflows the 15-bit short SOB.
    let limit = (0x7fff / Group::Tpc.engines()) as usize;
    let big = span(64 << 20, 72 << 20);
    let tbl = span(144 << 20, PAGE as u64);
    let tpc_code = span(140 << 20, 65536);
    let mut nodes = Vec::new();
    let route = big.subspan(0, 4).unwrap();
    let a = big.subspan(4096, 128).unwrap();
    let b = big.subspan(8192, 8192).unwrap();
    let c0 = big.subspan(16384, 128).unwrap();
    nodes.push(Node {
        op: Operation::CompactMme(
            CompactTrain::packed(64, 64, 1, 1, &[(1, Input::Bf16)], a, b, 1, c0, route).unwrap(),
        ),
        after: vec![],
    });
    let slot = |idx: usize| big.subspan(32768 + idx as u64 * 16384, 16384).unwrap();
    for i in 0..=limit {
        let prev = nodes.len() - 1;
        let t = k
            .launch(
                &[big, tpc_code],
                tpc_code,
                &[slot(i), slot(i + 1)].map(|s| Tensor::dense(s, &[128, 32]).unwrap()),
                &[0x4000],
                IndexSpace {
                    base: [0; 5],
                    grid: [1, 32, 1, 1, 1],
                    box_size: [1, 2, 1, 1, 1],
                    first_tpc: 0,
                },
                Cache::Prefetch,
            )
            .unwrap();
        nodes.push(Node {
            op: Operation::Tpc(t),
            after: vec![prev],
        });
        let t_id = nodes.len() - 1;
        let dst = slot(1500 + i);
        let m = Gemm::bf16(
            64,
            64,
            64,
            Bf16Matrix::new(slot(i + 1).address(), 8192, 64),
            Bf16Matrix::new(b.address(), 8192, 64),
            Bf16Matrix::new(dst.address(), 8192, 64),
        )
        .unwrap();
        nodes.push(Node {
            op: Operation::Gemm(m),
            after: vec![t_id],
        });
    }
    let build = |pairs: usize| {
        let slice = &nodes[..1 + 2 * pairs];
        let pages = Dag::page_count(slice)?;
        Dag::new_with_capabilities(
            slice,
            &[big],
            span(0, (pages * PAGE) as u64),
            &[KernelBinding::from_authenticated(tpc_code, &k)],
            &pool(),
            None,
            Signaling::Fused {
                table: Some(tbl),
                depth: 128,
                policy: Fusion::LongRuns,
            },
        )
    };
    let ok = build(limit).unwrap();
    assert_eq!(ok.counters()[1], 32760);
    assert!(matches!(build(limit + 1), Err(PacketError::Sync)));
}
