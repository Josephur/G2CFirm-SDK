// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use crate::tpc::Element;
use g2cf_mme_desc::{BLayout, DenseF32Batch, Fp32Gemm, PairedReduction};
use g2cf_proto::qman::{
    MME_ARCH_BASE_ADDR_A, MME_ARCH_BASE_ADDR_B, MME_ARCH_BASE_ADDR_COUT0,
    QMAN_WR64_BASE_ADDR0_LSB, TPC_TENSOR_BASE_ADDR_0, TPC_TENSOR_STRIDE, decode_wreg64,
    encode_wreg64_auto, encode_wreg64_long, encode_wreg64_short, encode_wr64_base_update,
    wr64_base_update_words,
};

const BIG_OFFSET: u64 = 0x8000_0000; // 2 GiB: bit 31 set -> requires WREG64_LONG

fn extract_words(bytes: &[u8], page: usize, start_word: usize, len_words: usize) -> Vec<u32> {
    bytes[page * PAGE..][start_word * 4..(start_word + len_words) * 4]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn extract_nonzero_words(bytes: &[u8], page: usize, max_words: usize) -> Vec<u32> {
    let all = extract_words(bytes, page, 0, max_words);
    let mut end = 0usize;
    while end + 2 <= all.len() {
        let w0 = all[end];
        let ctl = all[end + 1];
        if w0 == 0 && ctl == 0 {
            break;
        }
        let op = (ctl >> 24) & 0x1f;
        let step = match op {
            0x01 | 0x05 | 0x08 | 0x0a | 0x12 => 2,
            0x02 => 2 + (w0 as usize) * 2,
            0x03 | 0x13 => 4,
            0x09 => 6,
            _ => break,
        };
        if end + step > all.len() {
            break;
        }
        end += step;
    }
    all[..end].to_vec()
}

fn split_dynamic_edma_ranks(page_words: &[u32]) -> Vec<&[u32]> {
    let mut ranks = Vec::new();
    let mut cursor = 0usize;
    while cursor + 4 <= page_words.len() {
        if page_words[cursor] == 0 && page_words[cursor + 1] == 0 {
            break;
        }
        let mut end = cursor;
        while end + 2 <= page_words.len() {
            let w0 = page_words[end];
            let ctl = page_words[end + 1];
            let op = (ctl >> 24) & 0x1f;
            let step = match op {
                0x01 | 0x05 | 0x08 | 0x0a | 0x12 => 2,
                0x02 => 2 + (w0 as usize) * 2,
                0x03 | 0x13 => 4,
                0x09 => 6,
                _ => break,
            };
            end += step;
            // Each dynamic eDMA rank finishes with its SOB_INCREMENT (0x8000_0001) MSG_LONG.
            if op == 0x03 && w0 == 0x8000_0001 {
                break;
            }
        }
        if end == cursor {
            break;
        }
        ranks.push(&page_words[cursor..end]);
        cursor = end;
    }
    ranks
}

#[test]
fn wreg64_short_and_long_encoding_boundaries() {
    // Max non-negative 32-bit offset uses WREG_64_SHORT (2 words).
    let short = encode_wreg64_short(0xb010, 3, 0x7fff_ffff, false, false, false).unwrap();
    let dec = decode_wreg64(&short).unwrap();
    assert_eq!(dec.reg_offset, 0xb010);
    assert_eq!(dec.base_slot, 3);
    assert_eq!(dec.offset, 0x7fff_ffff);
    assert_eq!(dec.words, 2);

    // Bit 31 set must be rejected by WREG_64_SHORT to prevent hardware sign extension.
    assert!(encode_wreg64_short(0xb010, 3, BIG_OFFSET as u32, false, false, false).is_err());

    // WREG_64_LONG handles >= 2 GiB and > 4 GiB 64-bit offsets cleanly.
    let long_offset = 0x1_8000_1280u64;
    let long = encode_wreg64_long(0xb5dc, 15, long_offset, 0b11, true, true, false, false).unwrap();
    let dec_long = decode_wreg64(&long).unwrap();
    assert_eq!(dec_long.reg_offset, 0xb5dc);
    assert_eq!(dec_long.base_slot, 15);
    assert_eq!(dec_long.offset, long_offset);
    assert_eq!(dec_long.words, 4);

    // Auto selector picks SHORT up to 0x7fff_ffff and LONG at 0x8000_0000.
    assert_eq!(
        encode_wreg64_auto(0xb010, 0, 0x7fff_ffff, false, false, false)
            .unwrap()
            .words(),
        2
    );
    assert_eq!(
        encode_wreg64_auto(0xb010, 0, BIG_OFFSET, false, false, false)
            .unwrap()
            .words(),
        4
    );
}

#[test]
fn h6_3262_qman_delay_enforced_by_replayer() {
    // Emit WREG_BULK writing WR64_BASE_ADDR0 WITHOUT H6-3262 QmanDelay, then WREG64_SHORT.
    let mut unsafe_prog = Vec::new();
    let base_va = 0x1001_6001_0000_0000u64;
    unsafe_prog.extend(
        g2cf_proto::qman::encode_wreg_bulk_header(QMAN_WR64_BASE_ADDR0_LSB, 1, false, false, false)
            .unwrap(),
    );
    unsafe_prog.push(base_va as u32);
    unsafe_prog.push((base_va >> 32) as u32);
    unsafe_prog.extend(encode_wreg64_short(0xb010, 0, 0x80, false, false, false).unwrap());

    let mut st = QmanReplayState::default();
    assert!(replay_qman_program(&unsafe_prog, &mut st).is_err());

    // Now emit via encode_wr64_base_update (includes mandatory H6-3262 QmanDelay).
    let mut safe_prog = vec![0u32; wr64_base_update_words(1)];
    encode_wr64_base_update(0, &[base_va], &mut safe_prog).unwrap();
    safe_prog.extend(encode_wreg64_short(0xb010, 0, 0x80, false, false, false).unwrap());

    let mut st2 = QmanReplayState::default();
    let ops = replay_qman_program(&safe_prog, &mut st2).unwrap();
    let regs = final_register_state(&ops);
    let expected = base_va + 0x80;
    assert_eq!(regs.get(&0xb010), Some(&(expected as u32)));
    assert_eq!(regs.get(&0xb014), Some(&((expected >> 32) as u32)));
}

#[test]
fn prepare_time_layout_and_bounds_refusals() {
    // 0 slots and > 16 slots fail closed.
    assert!(DynamicBaseLayout::new(&[], &[]).is_err());
    let seventeen = vec![DynamicBaseSlot::hbm_128(4096).unwrap(); MAX_DYNAMIC_BASE_SLOTS + 1];
    assert!(DynamicBaseLayout::new(&seventeen, &[]).is_err());

    // Invalid slot sizes and alignments fail closed.
    assert!(DynamicBaseSlot::new(0, 128).is_err());
    assert!(DynamicBaseSlot::new(4096, 64).is_err());
    assert!(DynamicBaseSlot::new(4096, 192).is_err());

    let layout = DynamicBaseLayout::new(
        &[DynamicBaseSlot::hbm_128(16384).unwrap()],
        &[data(), commands()],
    )
    .unwrap();
    // Out-of-bounds slot index and subspan overflow fail closed.
    assert!(layout.template_span(1).is_err());
    assert!(layout.subspan(0, 16384, 128).is_err());
    assert!(layout.subspan(0, u64::MAX - 64, 128).is_err());
    assert!(layout.subspan(0, 0, 16385).is_err());

    // Insufficient command pages (missing +1 prefix page) fails closed with CommandSpace.
    let a = layout.subspan(0, 0, 8192).unwrap();
    let c = layout.subspan(0, 8192, 8192).unwrap();
    let gemm = Gemm::bf16(
        64,
        64,
        64,
        Bf16Matrix::new(a.address(), 8192, 64),
        bf(0),
        Bf16Matrix::new(c.address(), 8192, 64),
    )
    .unwrap();
    let nodes = [Node {
        op: Operation::Gemm(gemm),
        after: vec![],
    }];
    let static_dag = Dag::new(
        &[product(1, 0, 2, vec![])],
        &[data()],
        commands(),
        &[],
        &pool(),
    )
    .unwrap();
    let static_pages = static_dag.command_pages();
    // Providing only `static_pages` leaves zero room for the +1 prefix page.
    let tight = span(0, (static_pages * PAGE) as u64);
    assert_eq!(
        Dag::new_dynamic(&nodes, &[data()], &layout, tight, &[], &pool()).err(),
        Some(PacketError::CommandSpace)
    );

    // CompactMme referencing a dynamic slot must fail closed.
    let routes = span(64 << 20, 4096);
    let table_pool = span((64 << 20) + 4096, 512 << 10);
    let compact_train = CompactTrain::packed(
        64,
        64,
        1,
        2,
        &[(2, Input::Bf16)],
        a.subspan(0, 256).unwrap(),
        matrix(0).subspan(0, 8192).unwrap(),
        1,
        c.subspan(0, 256).unwrap(),
        routes.subspan(0, 8).unwrap(),
    )
    .unwrap();
    let compact_nodes = [Node {
        op: Operation::CompactMme(compact_train),
        after: vec![],
    }];
    assert!(
        Dag::build_with_dynamic(
            &GraphNodes::plain(&compact_nodes),
            &[data(), routes],
            commands(),
            &[],
            &pool(),
            None,
            Signaling::Compact(table_pool),
            Some(&layout),
        )
        .is_err()
    );

    // ExternalSignal/ExternalWait must fail closed with dynamic layout.
    let ext_nodes = [Node {
        op: Operation::ExternalSignal(ExternalSignal::new(0, 1, [0; 3], vec![])),
        after: vec![],
    }];
    assert_eq!(
        Dag::new_dynamic(&ext_nodes, &[data()], &layout, commands(), &[], &pool()).err(),
        Some(PacketError::UnsupportedExchangePath)
    );
}

#[test]
fn launch_time_span_and_aliasing_refusals() {
    let slots = [
        DynamicBaseSlot::new(8192, 4096).unwrap(),
        DynamicBaseSlot::hbm_128(8192).unwrap(),
        DynamicBaseSlot::hbm_128(8192).unwrap(),
    ];
    let layout = DynamicBaseLayout::new(&slots, &[data(), commands()]).unwrap();
    let s0 = layout.subspan(0, 0, 8192).unwrap();
    let s1 = layout.subspan(1, 0, 8192).unwrap();
    let s2 = layout.subspan(2, 0, 8192).unwrap();
    // Node 0: MME reads slot 0 (A) & slot 1 (B), writes slot 2 (C).
    // Node 1: eDMA reads static matrix(0), writes static matrix(1).
    let nodes = [
        Node {
            op: Operation::Gemm(
                Gemm::bf16(
                    64,
                    64,
                    64,
                    Bf16Matrix::new(s0.address(), 8192, 64),
                    Bf16Matrix::new(s1.address(), 8192, 64),
                    Bf16Matrix::new(s2.address(), 8192, 64),
                )
                .unwrap(),
            ),
            after: vec![],
        },
        Node {
            op: Operation::Edma(
                EdmaTransfer::linear(matrix(0), matrix(1), 8192, Element::U8).unwrap(),
            ),
            after: vec![],
        },
    ];
    let dag = Dag::new_dynamic(&nodes, &[data()], &layout, commands(), &[], &pool()).unwrap();
    let plan = dag.dynamic_bases().unwrap();

    let h0 = Arena::hbm(0x1001_6001_0000_0000, 16384).unwrap().backing();
    let h1 = Arena::hbm(0x1001_6001_0001_0000, 16384).unwrap().backing();
    let h2 = Arena::hbm(0x1001_6001_0002_0000, 16384).unwrap().backing();
    let owned = [data(), h0, h1, h2];

    // Valid distinct bindings pass.
    assert!(plan.validate_launch_bindings(&[h0, h1, h2], Some(&owned)).is_ok());
    // Two READ-ONLY dynamic slots (0 and 1) MAY share/overlap the same concrete buffer!
    assert!(plan.validate_launch_bindings(&[h0, h0, h2], Some(&owned)).is_ok());
    // A READ-ONLY dynamic slot MAY overlap a READ-ONLY static buffer (matrix(0))!
    assert!(
        plan.validate_launch_bindings(&[matrix(0), h1, h2], Some(&owned))
            .is_ok()
    );

    // Wrong slot count rejected.
    assert_eq!(
        plan.validate_launch_bindings(&[h0, h1], Some(&owned)).err(),
        Some(PacketError::Length)
    );
    // Undersized span rejected.
    let small = h0.subspan(0, 4096).unwrap();
    assert_eq!(
        plan.validate_launch_bindings(&[small, h1, h2], Some(&owned))
            .err(),
        Some(PacketError::Length)
    );
    // Misaligned span (slot 0 requires 4096 B align; subspan at +128 is only 128 B aligned).
    let unaligned = h0.subspan(128, 8192).unwrap();
    assert_eq!(
        plan.validate_launch_bindings(&[unaligned, h1, h2], Some(&owned))
            .err(),
        Some(PacketError::Alignment)
    );
    // SRAM span (non-HBM) rejected.
    let sram = Arena::sram(crate::arena::SRAM_BYTES)
        .unwrap()
        .backing()
        .subspan(0, 16384)
        .unwrap();
    assert_eq!(
        plan.validate_launch_bindings(&[h0, h1, sram], None).err(),
        Some(PacketError::Address)
    );
    // Unowned HBM span rejected when owned_data_buffers is supplied.
    let foreign = Arena::hbm(0x1001_6009_0000_0000, 16384).unwrap().backing();
    assert_eq!(
        plan.validate_launch_bindings(&[h0, h1, foreign], Some(&owned))
            .err(),
        Some(PacketError::Address)
    );
    // Dynamic write (slot 2) overlapping dynamic read (slot 0) rejected.
    assert_eq!(
        plan.validate_launch_bindings(&[h0, h1, h0], Some(&owned))
            .err(),
        Some(PacketError::Address)
    );
    // Dynamic read (slot 0) overlapping static write (matrix(1)) rejected.
    assert_eq!(
        plan.validate_launch_bindings(&[matrix(1), h1, h2], Some(&owned))
            .err(),
        Some(PacketError::Address)
    );
    // Dynamic write (slot 2) overlapping static read (matrix(0)) rejected.
    assert_eq!(
        plan.validate_launch_bindings(&[h0, h1, matrix(0)], Some(&owned))
            .err(),
        Some(PacketError::Address)
    );
}

#[test]
fn static_dag_zero_dynamic_slots_bit_exact() {
    let k = kernel(&[0; 32]);
    let nodes = [
        product(0, 1, 2, vec![]),
        Node {
            op: add(&k, 3, Cache::Prefetch),
            after: vec![0],
        },
        Node {
            op: Operation::Edma(
                EdmaTransfer::linear(matrix(3), matrix(4), 8192, Element::Bf16).unwrap(),
            ),
            after: vec![1],
        },
    ];
    let static_a = Dag::new(&nodes, &[data()], commands(), &[(code(), &k)], &pool()).unwrap();
    let kb = [KernelBinding::from_authenticated(code(), &k)];
    let static_b = Dag::build_with_dynamic(
        &GraphNodes::plain(&nodes),
        &[data()],
        commands(),
        &kb,
        &pool(),
        None,
        Signaling::PerNode,
        None,
    )
    .unwrap();
    assert!(static_a.dynamic_bases().is_none());
    assert_eq!(static_a.image().1, static_b.image().1);
    assert_eq!(static_a.increments(), static_b.increments());
    assert_eq!(static_a.command_pages(), static_a.image().1.len() / PAGE);
    assert_eq!(static_a.reserved_bytes(), static_a.image().0.bytes());
}

#[test]
fn mme_tpc_edma_dynamic_dag_replays_identically_to_static_across_lanes() {
    let k = kernel(&[0; 32]);
    let slots = [
        DynamicBaseSlot::hbm_128(16384).unwrap(),
        DynamicBaseSlot::hbm_128(BIG_OFFSET + 16384).unwrap(),
    ];
    let layout = DynamicBaseLayout::new(&slots, &[data(), code(), commands()]).unwrap();

    let build_nodes = |a: Span, c: Span, tpc_out: Span, copy_dst: Span, owned: &[Span]| {
        let mut tpc_owned = owned.to_vec();
        tpc_owned.push(code());
        vec![
            Node {
                op: Operation::Gemm(
                    Gemm::bf16(
                        64,
                        64,
                        64,
                        Bf16Matrix::new(a.address(), 8192, 64),
                        bf(0),
                        Bf16Matrix::new(c.address(), 8192, 64),
                    )
                    .unwrap(),
                ),
                after: vec![],
            },
            Node {
                op: Operation::Tpc(
                    k.launch(
                        &tpc_owned,
                        code(),
                        &[
                            Tensor::dense(c, &[128, 32]).unwrap(),
                            Tensor::dense(tpc_out, &[128, 32]).unwrap(),
                        ],
                        &[0x4000],
                        IndexSpace {
                            base: [0; 5],
                            grid: [1, 32, 1, 1, 1],
                            box_size: [1, 2, 1, 1, 1],
                            first_tpc: 0,
                        },
                        Cache::Prefetch,
                    )
                    .unwrap(),
                ),
                after: vec![0],
            },
            Node {
                op: Operation::Edma(
                    EdmaTransfer::linear(tpc_out, copy_dst, 8192, Element::Bf16).unwrap(),
                ),
                after: vec![1],
            },
        ]
    };

    let mut dyn_owned = vec![data()];
    dyn_owned.extend_from_slice(layout.template_spans());
    let dyn_nodes = build_nodes(
        layout.subspan(0, 0, 8192).unwrap(),
        layout.subspan(0, 8192, 8192).unwrap(),
        layout.subspan(1, BIG_OFFSET, 8192).unwrap(),
        layout.subspan(1, BIG_OFFSET + 8192, 8192).unwrap(),
        &dyn_owned,
    );
    let dyn_dag = Dag::new_dynamic(
        &dyn_nodes,
        &[data()],
        &layout,
        commands(),
        &[(code(), &k)],
        &pool(),
    )
    .unwrap();
    let plan = dyn_dag.dynamic_bases().unwrap();
    assert_eq!(plan.active_groups(), [true, true, true]);
    assert_eq!(plan.prefix_increments(), 1);
    assert_eq!(dyn_dag.command_pages(), dyn_dag.image().1.len() / PAGE + 1);
    assert_eq!(
        plan.prefix_page().address(),
        dyn_dag.image().0.address() + dyn_dag.image().0.bytes()
    );
    // Audit confirms zero template VA leaks anywhere in the compiled image.
    plan.audit_no_template_leaks(dyn_dag.image().1).unwrap();
    // Dynamic eDMA uses CORE_CTX (not static PACKET_LIN_DMA), so edma_issues fails closed.
    assert!(dyn_dag.edma_issues().is_err());

    // Enqueue CCB succeeds cleanly with the +1 prefix dispatch credit.
    let ccb = dyn_dag
        .enqueue(Ccb::new(0, 256, 64).unwrap(), 1, CG, [4, 24], 128)
        .unwrap();
    assert!(!ccb.finish().unwrap().is_empty());

    let lanes = [
        (
            Arena::hbm(0x1001_6001_0000_0000, 32768).unwrap().backing(),
            Arena::hbm(0x1001_6002_0000_0000, BIG_OFFSET + 32768)
                .unwrap()
                .backing(),
        ),
        (
            Arena::hbm(0x1001_6005_0000_0000, 32768).unwrap().backing(),
            Arena::hbm(0x1001_6006_0000_0000, BIG_OFFSET + 32768)
                .unwrap()
                .backing(),
        ),
    ];

    for (s0, s1) in lanes {
        let addrs = plan.validate_launch_bindings(&[s0, s1], None).unwrap();
        let prefix_words = plan.build_prefix_program_words(&addrs).unwrap();

        let static_nodes = build_nodes(
            s0.subspan(0, 8192).unwrap(),
            s0.subspan(8192, 8192).unwrap(),
            s1.subspan(BIG_OFFSET, 8192).unwrap(),
            s1.subspan(BIG_OFFSET + 8192, 8192).unwrap(),
            &[data(), s0, s1],
        );
        let static_dag = Dag::new(
            &static_nodes,
            &[data(), s0, s1],
            commands(),
            &[(code(), &k)],
            &pool(),
        )
        .unwrap();

        // 1. MME CP0 architectural register equivalence (including all base + non-base regs).
        let mut st_dyn = QmanReplayState::default();
        let mut mme_dyn = prefix_words.clone();
        mme_dyn.extend(extract_words(dyn_dag.image().1, 0, 0, 192));
        let ops_dyn = replay_qman_program(&mme_dyn, &mut st_dyn).unwrap();
        let regs_dyn = final_register_state(&ops_dyn);

        let mut st_ref = QmanReplayState::default();
        let mme_ref = extract_words(static_dag.image().1, 0, 0, 184);
        let ops_ref = replay_qman_program(&mme_ref, &mut st_ref).unwrap();
        let regs_ref = final_register_state(&ops_ref);

        for (&reg, &val) in &regs_ref {
            assert_eq!(regs_dyn.get(&reg), Some(&val), "MME reg {reg:#x} mismatch");
        }
        assert_eq!(regs_dyn[&MME_ARCH_BASE_ADDR_A], s0.address() as u32);
        assert_eq!(regs_dyn[&MME_ARCH_BASE_ADDR_B], bf(0).address as u32);
        assert_eq!(
            regs_dyn[&MME_ARCH_BASE_ADDR_COUT0],
            (s0.address() + 8192) as u32
        );

        // 2. TPC tensor base register equivalence (slot 0 via SHORT, slot 1 @ +2 GiB via LONG).
        let mut tpc_st_dyn = QmanReplayState::default();
        let mut tpc_dyn = prefix_words.clone();
        tpc_dyn.extend(extract_nonzero_words(dyn_dag.image().1, 3, 768));
        let tpc_ops_dyn = replay_qman_program(&tpc_dyn, &mut tpc_st_dyn).unwrap();
        let tpc_regs_dyn = final_register_state(&tpc_ops_dyn);

        let mut tpc_st_ref = QmanReplayState::default();
        let tpc_ref = extract_nonzero_words(static_dag.image().1, 3, 768);
        let tpc_ops_ref = replay_qman_program(&tpc_ref, &mut tpc_st_ref).unwrap();
        let tpc_regs_ref = final_register_state(&tpc_ops_ref);

        for (&reg, &val) in &tpc_regs_ref {
            assert_eq!(
                tpc_regs_dyn.get(&reg),
                Some(&val),
                "TPC reg {reg:#x} mismatch"
            );
        }
        let t1_lo = TPC_TENSOR_BASE_ADDR_0 + TPC_TENSOR_STRIDE;
        let expected_t1 = s1.address() + BIG_OFFSET;
        assert_eq!(tpc_regs_dyn[&t1_lo], expected_t1 as u32);
        assert_eq!(tpc_regs_dyn[&(t1_lo + 4)], (expected_t1 >> 32) as u32);

        // 3. eDMA CORE_CTX copy list equivalence vs static PACKET_LIN_DMA stripes.
        let dyn_edma_page = dyn_dag.image().1.len() / PAGE - 1;
        let dyn_page_words = extract_words(dyn_dag.image().1, dyn_edma_page, 0, 768);
        let mut dyn_copies = Vec::new();
        for rank_words in split_dynamic_edma_ranks(&dyn_page_words) {
            let mut st = QmanReplayState::default();
            let mut prog = prefix_words.clone();
            prog.extend_from_slice(rank_words);
            let ops = replay_qman_program(&prog, &mut st).unwrap();
            dyn_copies.extend(replayed_edma_copies(&ops));
        }

        let static_issues = static_dag.edma_issues().unwrap();
        let static_copies: Vec<(u64, u64, u32)> = static_issues
            .iter()
            .map(|iss| (iss.src, iss.dst, iss.bytes))
            .collect();
        assert_eq!(dyn_copies, static_copies);
    }
}

#[test]
fn mme_variants_and_fusions_support_dynamic_bases() {
    let k = kernel(&[0; 32]);
    let slots = [
        DynamicBaseSlot::hbm_128(32 << 20).unwrap(),
        DynamicBaseSlot::hbm_128(4 << 20).unwrap(),
    ];
    let layout = DynamicBaseLayout::new(&slots, &[data(), code(), commands()]).unwrap();
    let s0 = |off: u64, len: u64| layout.subspan(0, off, len).unwrap();
    let s1 = |off: u64, len: u64| layout.subspan(1, off, len).unwrap();

    // 1. Multi-tile Gemm (128x64x256 -> 2 tiles) + Fp32Gemm + PairedReduction under PerNode.
    let multi = Gemm::bf16(
        128,
        64,
        256,
        Bf16Matrix::new(s0(0, 16384).address(), 16384, 64),
        Bf16Matrix::new(s0(16384, 32768).address(), 32768, 256),
        Bf16Matrix::new(s1(0, 65536).address(), 65536, 256),
    )
    .unwrap();
    assert!(multi.tile_count() > 1);
    let fp32 = Fp32Gemm::new(
        64,
        64,
        64,
        BLayout::Kn,
        Bf16Matrix::new(s0(65536, 8192).address(), 8192, 64),
        bf(0),
        Fp32Matrix::new(s1(65536, 16384).address(), 16384, 64),
    )
    .unwrap();
    // PairedReduction requires M in 1..=16, K=4096, N=2048.
    let red_a = s0(1 << 20, 16 * 4096 * 2);
    let red_b = s0(2 << 20, 4096 * 2048 * 2);
    let red_c = s1(1 << 20, 16 * 2048 * 2);
    let red_gemm = Gemm::bf16(
        16,
        4096,
        2048,
        Bf16Matrix::new(red_a.address(), red_a.bytes(), 4096),
        Bf16Matrix::new(red_b.address(), red_b.bytes(), 2048),
        Bf16Matrix::new(red_c.address(), red_c.bytes(), 2048),
    )
    .unwrap();
    let red = PairedReduction::bf16(red_gemm).unwrap();
    let nodes = [
        Node {
            op: Operation::Gemm(multi),
            after: vec![],
        },
        Node {
            op: Operation::Fp32(fp32),
            after: vec![],
        },
        Node {
            op: Operation::Reduction(red),
            after: vec![],
        },
    ];
    let dag = Dag::new_dynamic(&nodes, &[data()], &layout, commands(), &[], &pool()).unwrap();
    let plan = dag.dynamic_bases().unwrap();
    assert_eq!(plan.active_groups(), [true, false, false]);
    plan.audit_no_template_leaks(dag.image().1).unwrap();

    // 2. Trains, ShortPrograms & MixedThroughput on consecutive dynamic MME + TPC nodes.
    let mut owned = vec![data()];
    owned.extend_from_slice(layout.template_spans());
    owned.push(code());
    let g0 = Gemm::bf16(
        64,
        64,
        64,
        Bf16Matrix::new(s0(0, 8192).address(), 8192, 64),
        bf(0),
        Bf16Matrix::new(s1(0, 8192).address(), 8192, 64),
    )
    .unwrap();
    let g1 = Gemm::bf16(
        64,
        64,
        64,
        Bf16Matrix::new(s0(8192, 8192).address(), 8192, 64),
        bf(0),
        Bf16Matrix::new(s1(8192, 8192).address(), 8192, 64),
    )
    .unwrap();
    let t0 = k
        .launch(
            &owned,
            code(),
            &[
                Tensor::dense(s1(0, 8192), &[128, 32]).unwrap(),
                Tensor::dense(s1(16384, 8192), &[128, 32]).unwrap(),
            ],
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
    let t1 = k
        .launch(
            &owned,
            code(),
            &[
                Tensor::dense(s1(16384, 8192), &[128, 32]).unwrap(),
                Tensor::dense(s1(24576, 8192), &[128, 32]).unwrap(),
            ],
            &[0x4000],
            IndexSpace {
                base: [0; 5],
                grid: [1, 32, 1, 1, 1],
                box_size: [1, 2, 1, 1, 1],
                first_tpc: 0,
            },
            Cache::Resident,
        )
        .unwrap();
    let pipe_nodes = [
        Node {
            op: Operation::Gemm(g0),
            after: vec![],
        },
        Node {
            op: Operation::Gemm(g1),
            after: vec![],
        },
        Node {
            op: Operation::Tpc(t0),
            after: vec![0],
        },
        Node {
            op: Operation::Tpc(t1),
            after: vec![2],
        },
    ];
    let kb = [KernelBinding::from_authenticated(code(), &k)];
    for policy in [Fusion::Trains, Fusion::ShortPrograms, Fusion::MixedThroughput] {
        let d = Dag::build_with_dynamic(
            &GraphNodes::plain(&pipe_nodes),
            &[data()],
            commands(),
            &kb,
            &pool(),
            None,
            Signaling::Fused {
                table: None,
                depth: 128,
                policy,
            },
            Some(&layout),
        )
        .unwrap();
        let p = d.dynamic_bases().unwrap();
        assert_eq!(p.active_groups(), [true, true, false]);
        p.audit_no_template_leaks(d.image().1).unwrap();
        d.enqueue(Ccb::new(0, 256, 64).unwrap(), 1, CG, [4, 24], 128)
            .unwrap();
    }

    // 3. DenseF32Batch under tiled_windows with dynamic bases.
    let da = s0(0, 16384);
    let db = s0(16384, 16384);
    let dc = s1(0, 16384);
    let dense = DenseF32Batch::new(
        1,
        [64, 64, 64],
        BLayout::Kn,
        Fp32Matrix::new(da.address(), da.bytes(), 64),
        Fp32Matrix::new(db.address(), db.bytes(), 64),
        Fp32Matrix::new(dc.address(), dc.bytes(), 64),
    )
    .unwrap();
    let dense_nodes = [Node {
        op: Operation::DenseF32(dense),
        after: vec![],
    }];
    let d_dense = Dag::build_with_dynamic(
        &GraphNodes::plain(&dense_nodes),
        &[data()],
        commands(),
        &[],
        &pool(),
        None,
        Signaling::tiled_windows(128),
        Some(&layout),
    )
    .unwrap();
    d_dense
        .dynamic_bases()
        .unwrap()
        .audit_no_template_leaks(d_dense.image().1)
        .unwrap();
}

#[test]
fn edma_pipeline_and_pitched_edma_support_dynamic_bases() {
    let slots = [
        DynamicBaseSlot::hbm_128(1 << 20).unwrap(),
        DynamicBaseSlot::hbm_128(1 << 20).unwrap(),
    ];
    let layout = DynamicBaseLayout::new(&slots, &[data(), commands()]).unwrap();

    // Pitched 2D eDMA copy with dynamic source & destination.
    let src = layout.subspan(0, 0, 16384).unwrap();
    let dst = layout.subspan(1, 4096, 16384).unwrap();
    let pitched = EdmaTransfer::pitched(src, dst, 32, 128, [256, 256], Element::U8).unwrap();
    let d_pitched = Dag::new_dynamic(
        &[Node {
            op: Operation::Edma(pitched),
            after: vec![],
        }],
        &[data()],
        &layout,
        commands(),
        &[],
        &pool(),
    )
    .unwrap();
    let plan_p = d_pitched.dynamic_bases().unwrap();
    assert_eq!(plan_p.active_groups(), [false, false, true]);
    plan_p.audit_no_template_leaks(d_pitched.image().1).unwrap();

    // Single-barrier EdmaRetire pipeline: eDMA copy -> MME GEMM.
    let copy_src = layout.subspan(0, 0, 8192).unwrap();
    let copy_dst = layout.subspan(1, 0, 8192).unwrap();
    let gemm_out = layout.subspan(1, 8192, 8192).unwrap();
    let pipe_nodes = [
        Node {
            op: Operation::Edma(
                EdmaTransfer::linear(copy_src, copy_dst, 8192, Element::Bf16).unwrap(),
            ),
            after: vec![],
        },
        Node {
            op: Operation::Gemm(
                Gemm::bf16(
                    64,
                    64,
                    64,
                    Bf16Matrix::new(copy_dst.address(), 8192, 64),
                    bf(0),
                    Bf16Matrix::new(gemm_out.address(), 8192, 64),
                )
                .unwrap(),
            ),
            after: vec![0],
        },
    ];
    let d_pipe = Dag::build_with_dynamic(
        &GraphNodes::plain(&pipe_nodes),
        &[data()],
        commands(),
        &[],
        &pool(),
        None,
        Signaling::Fused {
            table: None,
            depth: 128,
            policy: Fusion::EdmaRetire,
        },
        Some(&layout),
    )
    .unwrap();
    let plan = d_pipe.dynamic_bases().unwrap();
    assert_eq!(plan.active_groups(), [true, false, true]);
    plan.audit_no_template_leaks(d_pipe.image().1).unwrap();
    d_pipe
        .enqueue(Ccb::new(0, 256, 64).unwrap(), 1, CG, [4, 24], 128)
        .unwrap();
}

#[test]
fn windowed_tiled_dynamic_dag_reserves_window0_prefix_credit() {
    let slots = [DynamicBaseSlot::hbm_128(4 << 20).unwrap()];
    let layout = DynamicBaseLayout::new(&slots, &[data(), commands()]).unwrap();
    // 200 single-tile GEMMs exceed three 64-WD MME lists, forcing 4 body lists + signals.
    // Under depth = 5, window 0 must reserve 1 credit for the dynamic prefix
    // dispatch (1 prefix + <=3 body credits = <=4 < 5), splitting into multiple windows.
    let mut nodes = Vec::new();
    for step in 0..200u64 {
        let a = layout.subspan(0, step * 8192, 8192).unwrap();
        let c = layout.subspan(0, (step + 1) * 8192, 8192).unwrap();
        nodes.push(Node {
            op: Operation::Gemm(
                Gemm::bf16(
                    64,
                    64,
                    64,
                    Bf16Matrix::new(a.address(), 8192, 64),
                    bf(0),
                    Bf16Matrix::new(c.address(), 8192, 64),
                )
                .unwrap(),
            ),
            after: if step == 0 {
                vec![]
            } else {
                vec![(step - 1) as usize]
            },
        });
    }
    let depth = 5u32;
    let dag = Dag::build_with_dynamic(
        &GraphNodes::plain(&nodes),
        &[data()],
        commands(),
        &[],
        &pool(),
        None,
        Signaling::tiled_windows(depth),
        Some(&layout),
    )
    .unwrap();
    let cuts = dag.window_increments();
    assert!(cuts.len() >= 2, "expected multiple windows, got {cuts:?}");
    assert!(cuts.iter().all(|&c| c > 0 && c < depth));
    assert_eq!(cuts.iter().sum::<u32>(), dag.increments());
    let ccbs = dag
        .window_ccbs(Ccb::new(0, 256, 64).unwrap(), 1, CG, [4, 24], depth)
        .unwrap();
    assert_eq!(ccbs.len(), cuts.len());
}

#[test]
fn all_16_dynamic_base_slots_roundtrip() {
    let slots = [DynamicBaseSlot::hbm_128(16384).unwrap(); MAX_DYNAMIC_BASE_SLOTS];
    let layout = DynamicBaseLayout::new(&slots, &[data(), commands()]).unwrap();
    let a = layout.subspan(0, 0, 8192).unwrap();
    let b = layout.subspan(7, 4096, 8192).unwrap();
    let c = layout.subspan(15, 8192, 8192).unwrap();
    let nodes = [Node {
        op: Operation::Gemm(
            Gemm::bf16(
                64,
                64,
                64,
                Bf16Matrix::new(a.address(), 8192, 64),
                Bf16Matrix::new(b.address(), 8192, 64),
                Bf16Matrix::new(c.address(), 8192, 64),
            )
            .unwrap(),
        ),
        after: vec![],
    }];
    let dag = Dag::new_dynamic(&nodes, &[data()], &layout, commands(), &[], &pool()).unwrap();
    let plan = dag.dynamic_bases().unwrap();
    assert_eq!(plan.prefix_program_bytes(), 152);
    let concrete: Vec<Span> = (0..MAX_DYNAMIC_BASE_SLOTS)
        .map(|i| {
            Arena::hbm(0x1001_6002_0000_0000 + (i as u64) * 65536, 16384)
                .unwrap()
                .backing()
        })
        .collect();
    let addrs = plan.validate_launch_bindings(&concrete, None).unwrap();
    let (upload_span, upload_bytes) = plan.build_prefix_upload(&addrs).unwrap();
    assert_eq!(upload_span.address(), plan.prefix_page().address());
    assert_eq!(upload_bytes.len(), 152);

    let prefix_words = plan.build_prefix_program_words(&addrs).unwrap();
    let mut st = QmanReplayState::default();
    let mut prog = prefix_words;
    prog.extend(extract_words(dag.image().1, 0, 0, 192));
    let ops = replay_qman_program(&prog, &mut st).unwrap();
    let regs = final_register_state(&ops);
    assert_eq!(regs[&MME_ARCH_BASE_ADDR_A], concrete[0].address() as u32);
    assert_eq!(
        regs[&MME_ARCH_BASE_ADDR_B],
        (concrete[7].address() + 4096) as u32
    );
    assert_eq!(
        regs[&MME_ARCH_BASE_ADDR_COUT0],
        (concrete[15].address() + 8192) as u32
    );
}
