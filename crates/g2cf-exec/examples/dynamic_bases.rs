// SPDX-License-Identifier: MIT OR Apache-2.0
//! Self-contained offline verifier and optional `--live` 1-card self-test for
//! per-launch dynamic base registers (`QMAN_WR64_BASE_ADDR0..15` +
//! `PACKET_WREG_64_SHORT` / `PACKET_WREG_64_LONG`) on `PreparedDag`.
//!
//! Offline mode (default, zero hardware access):
//!   cargo run --locked -p g2cf-exec --example dynamic_bases
//!
//! Live 1-card mode (requires an exclusive Gaudi 2 card):
//!   cargo run --locked -p g2cf-exec --example dynamic_bases -- --live

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod demo {
    use g2cf_exec::{
        arena::Arena,
        kernel::Kernel,
        packets::{
            SyncPool,
            dag::{
                Dag, DynamicBaseLayout, DynamicBaseSlot, EdmaTransfer, Node, Operation,
                QmanReplayState, final_register_state, replay_qman_program, replayed_edma_copies,
            },
        },
        runtime::dag::{DagConfig, DagSession},
        tpc::{BF16_ADD, Cache, Element, IndexSpace, Tensor},
    };
    use g2cf_mme_desc::{Bf16Matrix, Gemm};
    use g2cf_proto::{
        crypto::sha384,
        qman::{
            MME_ARCH_BASE_ADDR_A, MME_ARCH_BASE_ADDR_B, MME_ARCH_BASE_ADDR_COUT0,
            TPC_TENSOR_BASE_ADDR_0, TPC_TENSOR_STRIDE,
        },
    };

    type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

    const SM_BASE: u64 = 0x1000_007f_fc50_0000;
    const MATRIX_BYTES: u64 = 64 * 64 * 2; // 64x64 BF16 = 8192 bytes
    const BIG_OFFSET: u64 = 0x8000_0000; // 2 GiB: forces PACKET_WREG_64_LONG

    fn bf16_bits(val: f32) -> [u8; 2] {
        let bytes = val.to_le_bytes();
        [bytes[2], bytes[3]]
    }

    fn fill_bf16_matrix(rows: usize, cols: usize, f: impl Fn(usize, usize) -> f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(rows * cols * 2);
        for r in 0..rows {
            for c in 0..cols {
                out.extend_from_slice(&bf16_bits(f(r, c)));
            }
        }
        out
    }

    fn extract_page_words(image: &[u8], page: usize, start_word: usize, len_words: usize) -> Vec<u32> {
        image[page * 4096..][start_word * 4..(start_word + len_words) * 4]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn extract_nonzero_words(image: &[u8], page: usize, max_words: usize) -> Vec<u32> {
        let all = extract_page_words(image, page, 0, max_words);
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

    pub fn offline() -> Result<()> {
        let pool = SyncPool::new(SM_BASE, 512, 8, 640, 24)?;
        let weights = Arena::hbm(0x1001_6000_5100_0000, 64 << 10)?.backing();
        let code = Arena::hbm(0x1001_6000_50c0_0000, 64 << 10)?.backing();
        let commands = Arena::hbm(0x1001_6000_5000_0000, 2 << 20)?.backing();

        static TEXT: [u8; 32] = [0u8; 32];
        let mut spec = BF16_ADD;
        spec.text_sha384 = sha384(&TEXT);
        let kernel = spec.authenticate(Kernel::binary(&TEXT)?)?;

        // Slot 0: 16 KiB (input A at +0, MME output C at +8 KiB) -> WREG64_SHORT
        // Slot 1: 2 GiB + 16 KiB (TPC output at +2 GiB, eDMA copy at +2 GiB + 8 KiB) -> WREG64_LONG
        let slots = [
            DynamicBaseSlot::hbm_128(16 << 10)?,
            DynamicBaseSlot::hbm_128(BIG_OFFSET + (16 << 10))?,
        ];
        let layout = DynamicBaseLayout::new(&slots, &[weights, code, commands])?;

        let build_nodes = |a_span: g2cf_exec::arena::Span,
                           c_span: g2cf_exec::arena::Span,
                           tpc_out: g2cf_exec::arena::Span,
                           copy_dst: g2cf_exec::arena::Span,
                           all_bufs: &[g2cf_exec::arena::Span]|
         -> Result<Vec<Node>> {
            let gemm = Gemm::bf16(
                64,
                64,
                64,
                Bf16Matrix::new(a_span.address(), MATRIX_BYTES, 64),
                Bf16Matrix::new(weights.address(), MATRIX_BYTES, 64),
                Bf16Matrix::new(c_span.address(), MATRIX_BYTES, 64),
            )?;
            let mut owned = all_bufs.to_vec();
            owned.push(code);
            let tpc = kernel.launch(
                &owned,
                code,
                &[
                    Tensor::dense(c_span, &[128, 32])?,
                    Tensor::dense(tpc_out, &[128, 32])?,
                ],
                &[0x4000],
                IndexSpace {
                    base: [0; 5],
                    grid: [1, 32, 1, 1, 1],
                    box_size: [1, 2, 1, 1, 1],
                    first_tpc: 0,
                },
                Cache::Prefetch,
            )?;
            let copy = EdmaTransfer::linear(tpc_out, copy_dst, MATRIX_BYTES as u32, Element::Bf16)?;
            Ok(vec![
                Node {
                    op: Operation::Gemm(gemm),
                    after: vec![],
                },
                Node {
                    op: Operation::Tpc(tpc),
                    after: vec![0],
                },
                Node {
                    op: Operation::Edma(copy),
                    after: vec![1],
                },
            ])
        };

        let mut dyn_owned = vec![weights];
        dyn_owned.extend_from_slice(layout.template_spans());
        let dyn_nodes = build_nodes(
            layout.subspan(0, 0, MATRIX_BYTES)?,
            layout.subspan(0, MATRIX_BYTES, MATRIX_BYTES)?,
            layout.subspan(1, BIG_OFFSET, MATRIX_BYTES)?,
            layout.subspan(1, BIG_OFFSET + MATRIX_BYTES, MATRIX_BYTES)?,
            &dyn_owned,
        )?;
        let dyn_dag = Dag::new_dynamic(
            &dyn_nodes,
            &[weights],
            &layout,
            commands,
            &[(code, &kernel)],
            &pool,
        )?;
        let plan = dyn_dag
            .dynamic_bases()
            .ok_or("missing dynamic base plan on dynamic DAG")?;
        assert_eq!(plan.active_groups(), [true, true, true]);
        assert_eq!(plan.prefix_increments(), 1);

        // Two completely distinct concrete HBM lane allocations.
        let lanes = [
            (
                Arena::hbm(0x1001_6001_0000_0000, 64 << 10)?.backing(),
                Arena::hbm(0x1001_6002_0000_0000, BIG_OFFSET + (64 << 10))?.backing(),
            ),
            (
                Arena::hbm(0x1001_6004_0000_0000, 64 << 10)?.backing(),
                Arena::hbm(0x1001_6005_0000_0000, BIG_OFFSET + (64 << 10))?.backing(),
            ),
        ];

        for (lane_idx, &(slot0, slot1)) in lanes.iter().enumerate() {
            let addrs = plan.validate_launch_bindings(&[slot0, slot1], None)?;
            let prefix_words = plan.build_prefix_program_words(&addrs)?;

            // Compile a reference static DAG for this exact lane.
            let static_nodes = build_nodes(
                slot0.subspan(0, MATRIX_BYTES)?,
                slot0.subspan(MATRIX_BYTES, MATRIX_BYTES)?,
                slot1.subspan(BIG_OFFSET, MATRIX_BYTES)?,
                slot1.subspan(BIG_OFFSET + MATRIX_BYTES, MATRIX_BYTES)?,
                &[weights, slot0, slot1],
            )?;
            let static_dag = Dag::new(
                &static_nodes,
                &[weights, slot0, slot1],
                commands,
                &[(code, &kernel)],
                &pool,
            )?;

            // Replay prefix + MME page 0 (CP0: 192 words covers dynamic WREG64 program).
            let mut mme_dyn = QmanReplayState::default();
            let dyn_mme_words = extract_page_words(dyn_dag.image().1, 0, 0, 192);
            let mut combined_mme = prefix_words.clone();
            combined_mme.extend_from_slice(&dyn_mme_words);
            let mme_ops = replay_qman_program(&combined_mme, &mut mme_dyn)?;
            let mme_regs = final_register_state(&mme_ops);

            let mut mme_static = QmanReplayState::default();
            let static_mme_words = extract_page_words(static_dag.image().1, 0, 0, 184);
            let static_mme_ops = replay_qman_program(&static_mme_words, &mut mme_static)?;
            let static_mme_regs = final_register_state(&static_mme_ops);

            for base_reg in [
                MME_ARCH_BASE_ADDR_COUT0,
                MME_ARCH_BASE_ADDR_A,
                MME_ARCH_BASE_ADDR_B,
            ] {
                assert_eq!(mme_regs.get(&base_reg), static_mme_regs.get(&base_reg));
                assert_eq!(
                    mme_regs.get(&(base_reg + 4)),
                    static_mme_regs.get(&(base_reg + 4))
                );
            }

            // Replay prefix + TPC page 3 (after MME page 0, MME signal page 1, relay page 2).
            let mut tpc_dyn = QmanReplayState::default();
            let dyn_tpc_words = extract_nonzero_words(dyn_dag.image().1, 3, 768);
            let mut combined_tpc = prefix_words.clone();
            combined_tpc.extend_from_slice(&dyn_tpc_words);
            let tpc_ops = replay_qman_program(&combined_tpc, &mut tpc_dyn)?;
            let tpc_regs = final_register_state(&tpc_ops);

            for (tensor_idx, expected_va) in [
                (0u16, slot0.address() + MATRIX_BYTES),
                (1u16, slot1.address() + BIG_OFFSET),
            ] {
                let reg_lo = TPC_TENSOR_BASE_ADDR_0 + tensor_idx * TPC_TENSOR_STRIDE;
                assert_eq!(tpc_regs.get(&reg_lo).copied(), Some(expected_va as u32));
                assert_eq!(
                    tpc_regs.get(&(reg_lo + 4)).copied(),
                    Some((expected_va >> 32) as u32)
                );
            }

            // Verify eDMA CORE_CTX replay produces exact byte-range copy sum.
            let dyn_edma_page = dyn_dag.image().1.len() / 4096 - 1;
            let mut total_copied = 0u64;
            let mut seen_src = Vec::new();
            let mut seen_dst = Vec::new();
            let dyn_edma_words = extract_page_words(dyn_dag.image().1, dyn_edma_page, 0, 768);
            // Five compute eDMA ranks are packed sequentially inside the page.
            let mut cursor = 0usize;
            while cursor + 4 <= dyn_edma_words.len() {
                if dyn_edma_words[cursor] == 0 && dyn_edma_words[cursor + 1] == 0 {
                    break;
                }
                // Find the next rank's end: the trailing SOB MSG_LONG has EB=1 (bit 29).
                let mut rank_end = cursor;
                while rank_end + 2 <= dyn_edma_words.len() {
                    let w0 = dyn_edma_words[rank_end];
                    let ctl = dyn_edma_words[rank_end + 1];
                    let op = (ctl >> 24) & 0x1f;
                    let step = match op {
                        0x01 | 0x05 | 0x08 | 0x0a | 0x12 => 2,
                        0x02 => 2 + (w0 as usize) * 2,
                        0x03 | 0x13 => 4,
                        0x09 => 6,
                        _ => break,
                    };
                    rank_end += step;
                    if op == 0x03 && w0 == 0x8000_0001 {
                        break;
                    }
                }
                if rank_end == cursor {
                    break;
                }
                let mut st = QmanReplayState::default();
                let mut prog = prefix_words.clone();
                prog.extend_from_slice(&dyn_edma_words[cursor..rank_end]);
                let ops = replay_qman_program(&prog, &mut st)?;
                for (s, d, n) in replayed_edma_copies(&ops) {
                    total_copied += u64::from(n);
                    seen_src.push(s);
                    seen_dst.push(d);
                }
                cursor = rank_end;
            }
            assert_eq!(total_copied, MATRIX_BYTES);
            assert_eq!(seen_src[0], slot1.address() + BIG_OFFSET);
            assert_eq!(seen_dst[0], slot1.address() + BIG_OFFSET + MATRIX_BYTES);
            println!(
                "offline lane {lane_idx}: verified MME (WREG64_SHORT) + TPC (WREG64_LONG @ +2 GiB) + eDMA ({} stripes, {} B)",
                seen_src.len(),
                total_copied
            );
        }

        // Verify fail-closed launch refusals.
        assert!(plan.validate_launch_bindings(&[lanes[0].0], None).is_err());
        assert!(
            plan.validate_launch_bindings(&[lanes[0].0, lanes[0].0], None)
                .is_err()
        );
        println!(
            "PASS offline dynamic_bases: pages={} (incl. 1 prefix page) increments={} active_groups={:?}",
            dyn_dag.command_pages(),
            dyn_dag.increments(),
            plan.active_groups()
        );
        Ok(())
    }

    pub fn live() -> Result<()> {
        let mut session = DagSession::open(DagConfig {
            hbm_bytes: 64 << 20,
            shared_bytes: 4 << 20,
        })?;

        // Static shared identity weight matrix B (64x64 BF16).
        let weights = session.alloc_hbm(MATRIX_BYTES)?;
        let identity_b = fill_bf16_matrix(64, 64, |r, c| if r == c { 1.0 } else { 0.0 });
        session.upload(weights, &identity_b)?;

        // Two distinct per-launch lanes: each owns input A (8 KiB) and output C+D (16 KiB).
        let lane_a_in = session.alloc_hbm(MATRIX_BYTES)?;
        let lane_a_out = session.alloc_hbm(2 * MATRIX_BYTES)?;
        let lane_b_in = session.alloc_hbm(MATRIX_BYTES)?;
        let lane_b_out = session.alloc_hbm(2 * MATRIX_BYTES)?;

        let input_a = fill_bf16_matrix(64, 64, |r, c| ((r + c) % 13 + 1) as f32);
        let input_b = fill_bf16_matrix(64, 64, |r, c| (((r * 3 + c) % 11) + 20) as f32);
        session.upload(lane_a_in, &input_a)?;
        session.upload(lane_b_in, &input_b)?;
        session.upload(lane_a_out, &vec![0u8; (2 * MATRIX_BYTES) as usize])?;
        session.upload(lane_b_out, &vec![0u8; (2 * MATRIX_BYTES) as usize])?;

        let slots = [
            DynamicBaseSlot::hbm_128(MATRIX_BYTES)?,
            DynamicBaseSlot::hbm_128(2 * MATRIX_BYTES)?,
        ];
        // Prepare ONE immutable PreparedDag covering MME GEMM + eDMA copy.
        let program = session.prepare_dynamic(&slots, |b| {
            let a = b.dynamic_subspan(0, 0, MATRIX_BYTES)?;
            let c = b.dynamic_subspan(1, 0, MATRIX_BYTES)?;
            let d = b.dynamic_subspan(1, MATRIX_BYTES, MATRIX_BYTES)?;
            let gemm = Gemm::bf16(
                64,
                64,
                64,
                Bf16Matrix::new(a.address(), MATRIX_BYTES, 64),
                Bf16Matrix::new(weights.address(), MATRIX_BYTES, 64),
                Bf16Matrix::new(c.address(), MATRIX_BYTES, 64),
            )?;
            let copy = EdmaTransfer::linear(c, d, MATRIX_BYTES as u32, Element::Bf16)?;
            b.with_data_dependencies(vec![
                Node {
                    op: Operation::Gemm(gemm),
                    after: vec![],
                },
                Node {
                    op: Operation::Edma(copy),
                    after: vec![],
                },
            ])
        })?;

        // Fail closed if launched without dynamic base bindings.
        if session.run(&program).is_ok() {
            return Err("expected run() without bases to fail closed on dynamic PreparedDag".into());
        }

        let reports = session.run_sequence_with_bases(&[
            (&program, &[lane_a_in.span(), lane_a_out.span()]),
            (&program, &[lane_b_in.span(), lane_b_out.span()]),
        ])?;
        session.verify_program(&program)?;

        let out_a = session.download(lane_a_out)?;
        let out_b = session.download(lane_b_out)?;
        let half = MATRIX_BYTES as usize;
        if &out_a[..half] != input_a.as_slice() || &out_a[half..] != input_a.as_slice() {
            return Err("lane A MME/eDMA dynamic base output mismatch".into());
        }
        if &out_b[..half] != input_b.as_slice() || &out_b[half..] != input_b.as_slice() {
            return Err("lane B MME/eDMA dynamic base output mismatch".into());
        }

        println!(
            "PASS live dynamic_bases: 1 PreparedDag ({} pages), lane_a={:?}, lane_b={:?}",
            program.command_pages(),
            reports[0].submit_to_drain,
            reports[1].submit_to_drain
        );
        session.close()
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        if std::env::args().any(|arg| arg == "--live") {
            demo::live()
        } else {
            demo::offline()
        }
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        Err("dynamic_bases example requires linux x86_64".into())
    }
}
