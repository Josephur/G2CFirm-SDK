// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

fn read_words_at(d: &Dag, addr: u64, count: usize) -> Vec<u32> {
    let off = (addr - d.storage.address()) as usize;
    d.image().1[off..off + count * 4]
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

fn copy_span(src: Span, dst: Span, after: Vec<usize>) -> Node {
    Node {
        op: Operation::Edma(
            EdmaTransfer::linear(src, dst, src.bytes() as u32, Element::Bf16).unwrap(),
        ),
        after,
    }
}

fn sram_arena() -> Span {
    Arena::sram(crate::arena::SRAM_BYTES).unwrap().backing()
}

#[test]
fn two_bank_stock_arm2_exact_single_barrier_encoding() {
    // Exact arm=2 geometry from bin/edma/pipeline.rs: M=24, K=2048, N=2048,
    // two 8 MiB SRAM weight banks, independent TPC add feeding MME1.
    const M: u32 = 24;
    const K: u32 = 2048;
    const N: u32 = 2048;
    const A_BYTES: u64 = (2 * M * K) as u64;
    const B_BYTES: u64 = (2 * K * N) as u64;
    const C_BYTES: u64 = (2 * M * N) as u64;

    let k = kernel(&[0; 32]);
    let hbm = span(16 << 20, 32 << 20);
    let sram = sram_arena();
    let x0 = hbm.subspan(0, A_BYTES).unwrap();
    let x1 = hbm.subspan(256 << 10, A_BYTES).unwrap();
    let y = hbm.subspan(512 << 10, A_BYTES).unwrap();
    let c0 = hbm.subspan(768 << 10, C_BYTES).unwrap();
    let c1 = hbm.subspan(1024 << 10, C_BYTES).unwrap();
    let w0 = hbm.subspan(2 << 20, B_BYTES).unwrap();
    let w1 = hbm.subspan(12 << 20, B_BYTES).unwrap();
    let bank0 = sram.subspan(4096, B_BYTES).unwrap();
    let bank1 = sram.subspan((10 << 20) + 4096, B_BYTES).unwrap();

    let rows = M * K / 128;
    let tpc_op = Operation::Tpc(
        k.launch(
            &[hbm, sram, code()],
            code(),
            &[
                Tensor::dense(x1, &[128, rows]).unwrap(),
                Tensor::dense(y, &[128, rows]).unwrap(),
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
        .unwrap(),
    );
    let gemm0 = Gemm::contiguous(
        M,
        K,
        N,
        Input::Bf16,
        x0.address(),
        bank0.address(),
        c0.address(),
    )
    .unwrap();
    let gemm1 = Gemm::contiguous(
        M,
        K,
        N,
        Input::Bf16,
        y.address(),
        bank1.address(),
        c1.address(),
    )
    .unwrap();

    let nodes = Dag::with_data_dependencies(
        vec![
            copy_span(w0, bank0, vec![]),
            Node {
                op: Operation::Gemm(gemm0),
                after: vec![],
            },
            Node {
                op: tpc_op,
                after: vec![],
            },
            copy_span(w1, bank1, vec![]),
            Node {
                op: Operation::Gemm(gemm1),
                after: vec![],
            },
        ],
        &[hbm, sram],
    )
    .unwrap();
    assert_eq!(nodes[1].after, [0]);
    assert_eq!(nodes[2].after, [] as [usize; 0]);
    assert_eq!(nodes[3].after, [] as [usize; 0]);
    assert_eq!(nodes[4].after, [2, 3]);

    let p = pool();
    let d = Dag::new_edma_pipeline(&nodes, &[hbm, sram], commands(), &[(code(), &k)], &p).unwrap();

    // Single outer scheduler barrier, zero static MME/TPC signals, distinct per-bank SOBs.
    assert_eq!(d.increments(), 1);
    assert_eq!(d.three_way_dispatches(), 1);
    assert_eq!(d.counters(), [0, 0]);
    assert_eq!(d.edma_counter(), 5);
    assert_eq!(d.edma_counters(), [5, 5]);
    assert_eq!(d.configuration().len(), 28);
    assert_eq!(
        d.dispatch_map(),
        Some([DispatchInfo::Work { group: 0, tile: 0 }].as_slice())
    );
    assert_eq!(d.dispatch_nodes(0), Some([0, 1, 2, 3, 4].as_slice()));
    // 1 eDMA page + 1 MME page + 1 TPC page = 3 command pages total.
    assert_eq!(d.image().0.bytes(), 3 * PAGE as u64);

    // Verify CCB encoding: ALLOC_BARRIER_V2 allocates virtual SO set and puts Edma first.
    let ccb = d
        .enqueue(Ccb::new(0, 256, 4).unwrap(), 1, CG, [4, 24], 128)
        .unwrap()
        .finish()
        .unwrap();
    let alloc = ccb
        .iter()
        .position(|w| w & 31 == 6 && (w >> 28) == 3)
        .unwrap();
    assert_eq!((ccb[alloc] >> 23) & 3, 3, "must allocate+release SO set");
    assert_eq!(
        (ccb[alloc] >> 9) & 0x3fff,
        34,
        "1 force_order + 5 eDMA + 24 TPC + 4 MME"
    );
    assert_eq!(ccb[alloc + 1], 0x00_00_01_02, "Edma(2), Tpc(1), Mme(0)");
    let dispatches: Vec<u32> = ccb
        .windows(3)
        .filter_map(|w| ((w[0] & 31) == 7).then_some((w[0] >> 10) & 7))
        .collect();
    assert_eq!(
        dispatches,
        [2, 1, 0],
        "eDMA dispatched first on critical path"
    );

    // Inspect the three jobs inside Dispatch::Three.
    let Dispatch::Three([(edma_job, 1, 1), (tpc_job, 1, 1), (mme_job, 1, 1)]) = d.dispatches[0]
    else {
        panic!("expected single 3-way dispatch");
    };
    assert_eq!(edma_job.group, Group::Edma);
    assert_eq!(tpc_job.group, Group::Tpc);
    assert_eq!(mme_job.group, Group::Mme);

    // Verify all 5 eDMA ranks: 80 B/rank = [LIN_DMA bank0, signal(SOB 2), LIN_DMA bank1, signal(SOB 3)].
    assert_eq!(edma_job.program_bytes, 80);
    let sig_bank0 = p.signal(2).unwrap();
    let sig_bank1 = p.signal(3).unwrap();
    let mut covered0 = 0u64;
    let mut covered1 = 0u64;
    for rank in 0..5usize {
        let prog = read_words_at(&d, edma_job.program + (rank * 80) as u64, 20);
        // Bank 0 stripe
        let len0 = prog[0];
        assert_eq!(prog[1], 0x8900_0000);
        let src0 = u64::from(prog[2]) | (u64::from(prog[3]) << 32);
        let dst0 = u64::from(prog[4]) | (u64::from(prog[5]) << 32);
        assert_eq!(src0, w0.address() + covered0);
        assert_eq!(dst0, bank0.address() + covered0);
        covered0 += u64::from(len0);
        assert_eq!(prog[6..10], sig_bank0);
        // Bank 1 stripe
        let len1 = prog[10];
        assert_eq!(prog[11], 0x8900_0000);
        let src1 = u64::from(prog[12]) | (u64::from(prog[13]) << 32);
        let dst1 = u64::from(prog[14]) | (u64::from(prog[15]) << 32);
        assert_eq!(src1, w1.address() + covered1);
        assert_eq!(dst1, bank1.address() + covered1);
        covered1 += u64::from(len1);
        assert_eq!(prog[16..20], sig_bank1);
    }
    assert_eq!(covered0, B_BYTES);
    assert_eq!(covered1, B_BYTES);

    // Verify MME dynamic contexts (WD 0 plain, WD 1 waits on VIRTUAL_SOB_INDEX_TPC = 32).
    let ctx_addr = mme_job.context.unwrap();
    let ctx = read_words_at(&d, ctx_addr, 18);
    assert_eq!(&ctx[0..9], &mme_context(CMD_COMMIT));
    let mut want_wd1 = mme_context(CMD_COMMIT);
    want_wd1[1] |= 1 << 24;
    want_wd1[2] = 32;
    assert_eq!(&ctx[9..18], &want_wd1);
    let dma_stats = d.mme_context_dma_stats().unwrap();
    assert_eq!(dma_stats.wds, 2);
    assert_eq!(dma_stats.sched_dmas, 2);

    // Verify both MME CPs' static lists: Entry 0 waits on SOB 2 >= 5 (EB=1) + full desc0 (reading bank0);
    // Entry 1 waits on SOB 3 >= 5 (EB=0) + short delta desc1 (reading y and bank1).
    let mon_b0 = p.monitor_plan(2, 0, 5, Group::Mme, None).unwrap();
    let mon_b1 = p.monitor_plan(3, 0, 5, Group::Mme, None).unwrap();
    let ecb_base = d.storage.address() + u64::from(mme_job.ecb - d.storage.address() as u32);
    for cp in 0..2usize {
        let st = read_words_at(&d, ecb_base + ((1 + cp) * 256) as u64, 64);
        let len0 = ((st[1] >> 16) & 0x1fff) as usize;
        let off0 = st[2] as u64;
        let len1 = ((st[3] >> 16) & 0x1fff) as usize;
        let off1 = st[4] as u64;
        assert_eq!(st[5], engine::NOP | engine::SWITCH);

        let desc0 = gemm0.descriptor(0, cp as u32, 0).unwrap();
        let desc1 = gemm1.descriptor(0, cp as u32, 0).unwrap();
        let prog0 = read_words_at(&d, mme_job.program + off0, len0 / 4);
        assert_eq!(prog0[0..4], p.arm_message(&mon_b0, cp));
        assert_eq!(prog0[4..6], qman_fence3());
        assert_eq!(&prog0[6..], &mme_program(desc0.words()).unwrap());

        let prog1 = read_words_at(&d, mme_job.program + off1, len1 / 4);
        assert_eq!(prog1[0..4], p.arm_message_nowait(&mon_b1, cp));
        assert_eq!(prog1[1], 0x8300_0000, "mid-list MON_ARM uses MB=1, EB=0");
        assert_eq!(prog1[4..6], qman_fence3());
        let expected_delta = mme_program_after(desc0.words(), desc1.words()).unwrap();
        assert_eq!(&prog1[6..], &expected_delta);
        assert!(expected_delta.len() < 184, "stock WD 1 uses short delta");
    }

    // The balanced variant keeps each EB and uses a distinct CP1
    // acknowledgment. CP0 can only subtract after the first fence.
    let balanced =
        Dag::new_edma_retiring(&nodes, &[hbm, sram], commands(), &[(code(), &k)], &p).unwrap();
    assert_eq!(balanced.edma_workers(), 5);
    let issued = balanced.edma_issues().unwrap();
    assert_eq!(issued, d.edma_issues().unwrap());
    assert_eq!(issued.len(), 10);
    assert_eq!(issued.iter().map(|x| x.bytes).sum::<u32>(), 16 << 20);
    assert_eq!(balanced.edma_counters(), [0, 0]);
    assert_eq!(balanced.increments(), 1);
    assert_eq!(balanced.counters(), [0, 0]);
    let Dispatch::Three([(e, 1, 1), _, (m, 1, 1)]) = balanced.dispatches[0] else {
        panic!()
    };
    assert_eq!(
        read_words_at(&balanced, e.program, 100),
        read_words_at(&d, edma_job.program, 100)
    );
    let base = balanced.storage.address() + u64::from(m.ecb - balanced.storage.address() as u32);
    for cp in 0..2usize {
        let st = read_words_at(&balanced, base + ((1 + cp) * 256) as u64, 64);
        for bank in 0..2usize {
            let gate = read_words_at(&balanced, m.program + u64::from(st[2 + 2 * bank]), 10);
            let target = if cp == 0 { 261 } else { 5 };
            let sob = 2 + bank as u32;
            let plan = p.monitor_plan(sob, 0, target, Group::Mme, None).unwrap();
            let address = p.sob_address(sob).unwrap();
            assert_eq!(
                &gate[0..4],
                if bank == 0 {
                    p.arm_message(&plan, cp)
                } else {
                    p.arm_message_nowait(&plan, cp)
                }
            );
            assert_eq!(&gate[4..6], qman_fence3());
            let delta = if cp == 0 { 0x8000_fefb } else { 0x8000_0100 };
            assert_eq!(
                &gate[6..],
                [delta, 0x8300_0000, address as u32, (address >> 32) as u32]
            );
        }
    }
    for packed in [true, false] {
        let pages = balanced.worker_layout_pages(packed);
        let (instrumented, slots) = balanced
            .worker_layout(span(4 << 20, (pages * PAGE) as u64), packed)
            .unwrap();
        assert_eq!(slots.len(), 31);
        assert_eq!(instrumented.edma_workers(), 5);
        assert_eq!(instrumented.edma_counters(), [0; 2]);
    }
    // Verify TPC context signals VIRTUAL_SOB_INDEX_TPC ordinal 1 (32) with no waits.
    let tpc_ctx = read_words_at(&d, tpc_job.context.unwrap(), 22);
    assert_eq!(tpc_ctx[16], 32 << 16);
    assert_eq!(tpc_ctx[17], 0);

    // Verify full per-worker queue tracing works on both unpacked and packed layouts.
    for packed in [false, true] {
        let pages = d.worker_layout_pages(packed);
        let scratch = span(4 << 20, (pages * PAGE) as u64);
        let (marked, slots) = d.worker_layout(scratch, packed).unwrap();
        assert_eq!(slots.len(), 5 + 24 + 2);
        assert_eq!(marked.edma_counters(), [5, 5]);
        let Dispatch::Three([(me, 1, 1), ..]) = marked.dispatches[0] else {
            panic!("expected marked 3-way dispatch");
        };
        assert_eq!(me.program_bytes, 112, "80 B + 32 B start/end timestamps");
        for rank in 0..5usize {
            let w = read_words_at(&marked, me.program + (rank * 112) as u64, 28);
            assert_eq!(w[1], 0x8310_0000, "start timestamp EB=0");
            assert_eq!(w[10..14], sig_bank0, "bank 0 EB=1 signal preserved");
            assert_eq!(w[21], 0xa310_0000, "end timestamp EB=1 before final signal");
            assert_eq!(w[24..28], sig_bank1, "bank 1 EB=1 signal preserved");
        }
    }
}

#[test]
fn skewed_rank_simulation_proves_no_early_signal() {
    // Decode actual emitted QMAN packets and adversarially advance ranks 0..3
    // through BOTH banks while rank 4 is still running bank 0.
    let k = kernel(&[0; 32]);
    let sram = sram_arena();
    let bank0 = sram.subspan(0, 16384).unwrap();
    let bank1 = sram.subspan(16384, 16384).unwrap();
    let b0 = Bf16Matrix::new(bank0.address(), 8192, 64);
    let b1 = Bf16Matrix::new(bank1.address(), 8192, 64);
    let nodes = [
        copy_span(
            matrix(0).subspan(0, 8192).unwrap(),
            bank0.subspan(0, 8192).unwrap(),
            vec![],
        ),
        Node {
            op: Operation::Gemm(Gemm::bf16(64, 64, 64, bf(1), b0, bf(2)).unwrap()),
            after: vec![0],
        },
        Node {
            op: add_from(&k, 3, 4, Cache::Prefetch),
            after: vec![],
        },
        copy_span(
            matrix(5).subspan(0, 8192).unwrap(),
            bank1.subspan(0, 8192).unwrap(),
            vec![],
        ),
        Node {
            op: Operation::Gemm(Gemm::bf16(64, 64, 64, bf(4), b1, bf(6)).unwrap()),
            after: vec![2, 3],
        },
    ];
    let p = pool();
    let d =
        Dag::new_edma_pipeline(&nodes, &[data(), sram], commands(), &[(code(), &k)], &p).unwrap();
    let Dispatch::Three([(edma_job, 1, 1), _, (mme_job, 1, 1)]) = d.dispatches[0] else {
        panic!("expected 3-way dispatch");
    };

    // Extract the SOB addresses and targets actually watched by MME CP0 Entry 0 and Entry 1.
    let ecb_base = d.storage.address() + u64::from(mme_job.ecb - d.storage.address() as u32);
    let st = read_words_at(&d, ecb_base + 256, 64);
    let mme_p0 = read_words_at(&d, mme_job.program + st[2] as u64, 6);
    let mme_p1 = read_words_at(&d, mme_job.program + st[4] as u64, 6);
    let decode_arm = |arm_word: u32| -> (u32, u32) {
        let group = arm_word & 0xff;
        let mask = (arm_word >> 8) & 0xff;
        let bit = (!mask & 0xff).trailing_zeros();
        let sob_id = (group << 3) | bit;
        let target = arm_word >> 17;
        (sob_id, target)
    };
    let (mme0_sob, mme0_thr) = decode_arm(mme_p0[0]);
    let (mme1_sob, mme1_thr) = decode_arm(mme_p1[0]);
    assert_eq!((mme0_sob, mme0_thr), (514, 5));
    assert_eq!((mme1_sob, mme1_thr), (515, 5));

    // Decode each eDMA rank's two signal packets from the actual command image.
    let mut rank_sigs: [[(u32, bool); 2]; 5] = [[(0, false); 2]; 5];
    for (rank, sigs) in rank_sigs.iter_mut().enumerate() {
        let prog = read_words_at(&d, edma_job.program + (rank * 80) as u64, 20);
        for (bank, start) in [6usize, 16usize].into_iter().enumerate() {
            assert_eq!(prog[start], 0x8000_0001, "SOB += 1");
            let eb = (prog[start + 1] & (1 << 29)) != 0;
            let addr = u64::from(prog[start + 2]) | (u64::from(prog[start + 3]) << 32);
            let sob_id = ((addr - SM) / 4) as u32;
            sigs[bank] = (sob_id, eb);
        }
    }

    // Simulate adversarial skew: ranks 0..3 finish BOTH bank 0 AND bank 1 completely
    // before rank 4 finishes bank 0.
    let mut sobs = std::collections::BTreeMap::<u32, u32>::new();
    for sigs in rank_sigs.iter().take(4) {
        for &(sob, eb) in sigs {
            assert!(eb, "every eDMA bank signal must carry EB=1");
            *sobs.entry(sob).or_insert(0) += 1;
        }
    }
    // 8 total eDMA signals have fired, yet NEITHER MME0 nor MME1 may unblock!
    assert_eq!(sobs.get(&mme0_sob).copied().unwrap_or(0), 4);
    assert_eq!(sobs.get(&mme1_sob).copied().unwrap_or(0), 4);
    assert!(sobs[&mme0_sob] < mme0_thr, "MME0 must NOT unblock early");
    assert!(sobs[&mme1_sob] < mme1_thr, "MME1 must NOT unblock early");

    // Rank 4 finishes bank 0 -> MME0 unblocks, MME1 STILL blocked!
    *sobs.entry(rank_sigs[4][0].0).or_insert(0) += 1;
    assert_eq!(sobs[&mme0_sob], mme0_thr);
    assert!(sobs[&mme1_sob] < mme1_thr, "MME1 must wait for bank 1");

    // Rank 4 finishes bank 1 -> MME1 unblocks!
    *sobs.entry(rank_sigs[4][1].0).or_insert(0) += 1;
    assert_eq!(sobs[&mme1_sob], mme1_thr);
}

#[test]
fn permuted_schedules_dependent_chains_pitched_and_subset_patterns() {
    let k = kernel(&[0; 32]);
    let sram = sram_arena();
    let bank0 = sram.subspan(0, 16384).unwrap();
    let bank1 = sram.subspan(16384, 16384).unwrap();
    let b0 = Bf16Matrix::new(bank0.address(), 8192, 64);
    let b1 = Bf16Matrix::new(bank1.address(), 8192, 64);
    let p = pool();

    // 1. Permuted order: [TPC, eDMA0, eDMA1, MME0, MME1]
    let perm = [
        Node {
            op: add_from(&k, 3, 4, Cache::Prefetch),
            after: vec![],
        },
        copy_span(
            matrix(0).subspan(0, 8192).unwrap(),
            bank0.subspan(0, 8192).unwrap(),
            vec![],
        ),
        copy_span(
            matrix(5).subspan(0, 8192).unwrap(),
            bank1.subspan(0, 8192).unwrap(),
            vec![],
        ),
        Node {
            op: Operation::Gemm(Gemm::bf16(64, 64, 64, bf(1), b0, bf(2)).unwrap()),
            after: vec![1],
        },
        Node {
            op: Operation::Gemm(Gemm::bf16(64, 64, 64, bf(4), b1, bf(6)).unwrap()),
            after: vec![0, 2],
        },
    ];
    let d_perm =
        Dag::new_edma_pipeline(&perm, &[data(), sram], commands(), &[(code(), &k)], &p).unwrap();
    assert_eq!(d_perm.increments(), 1);
    assert_eq!(d_perm.edma_counters(), [5, 5]);
    assert_eq!(d_perm.dispatch_nodes(0), Some([0, 1, 2, 3, 4].as_slice()));

    // 2. Dependent MME0 -> TPC -> MME1 + eDMA0 -> MME0, eDMA1 -> MME1
    let dep_tpc = [
        copy_span(
            matrix(0).subspan(0, 8192).unwrap(),
            bank0.subspan(0, 8192).unwrap(),
            vec![],
        ),
        Node {
            op: Operation::Gemm(Gemm::bf16(64, 64, 64, bf(1), b0, bf(2)).unwrap()),
            after: vec![0],
        },
        Node {
            op: add_from(&k, 2, 4, Cache::Prefetch),
            after: vec![1],
        },
        copy_span(
            matrix(5).subspan(0, 8192).unwrap(),
            bank1.subspan(0, 8192).unwrap(),
            vec![],
        ),
        Node {
            op: Operation::Gemm(Gemm::bf16(64, 64, 64, bf(4), b1, bf(6)).unwrap()),
            after: vec![2, 3],
        },
    ];
    let d_dep =
        Dag::new_edma_pipeline(&dep_tpc, &[data(), sram], commands(), &[(code(), &k)], &p).unwrap();
    assert_eq!(d_dep.increments(), 1);
    let Dispatch::Three([_, (tpc_job, 1, 1), (mme_job, 1, 1)]) = d_dep.dispatches[0] else {
        panic!("expected 3-way dispatch");
    };
    let tpc_ctx = read_words_at(&d_dep, tpc_job.context.unwrap(), 22);
    assert_eq!(
        (tpc_ctx[15] >> 16) & 3,
        2,
        "TPC waits on VIRTUAL_SOB_INDEX_MME"
    );
    assert_eq!(tpc_ctx[17], 1 << 16, "TPC waits for MME ordinal 1");
    let mme_ctx = read_words_at(&d_dep, mme_job.context.unwrap(), 18);
    assert_eq!(
        (mme_ctx[10] >> 24) & 3,
        1,
        "MME1 waits on VIRTUAL_SOB_INDEX_TPC"
    );
    assert_eq!(mme_ctx[11], 32);

    // 3. Direct MME0 -> MME1 + eDMA0 -> MME0 + eDMA1 -> MME1 (no TPC: 2-way dispatch)
    let mme_chain = [
        copy_span(
            matrix(0).subspan(0, 8192).unwrap(),
            bank0.subspan(0, 8192).unwrap(),
            vec![],
        ),
        Node {
            op: Operation::Gemm(Gemm::bf16(64, 64, 64, bf(1), b0, bf(2)).unwrap()),
            after: vec![0],
        },
        copy_span(
            matrix(5).subspan(0, 8192).unwrap(),
            bank1.subspan(0, 8192).unwrap(),
            vec![],
        ),
        Node {
            op: Operation::Gemm(Gemm::bf16(64, 64, 64, bf(2), b1, bf(6)).unwrap()),
            after: vec![1, 2],
        },
    ];
    let d_chain = Dag::new_edma_pipeline(&mme_chain, &[data(), sram], commands(), &[], &p).unwrap();
    assert_eq!(d_chain.increments(), 1);
    assert_eq!(d_chain.edma_counters(), [5, 5]);
    assert_eq!(d_chain.edma_issues().unwrap().len(), 10);
    let Dispatch::Independent([(ej, 1, 1), (mj, 1, 1)]) = d_chain.dispatches[0] else {
        panic!("expected 2-way eDMA+MME dispatch");
    };
    assert_eq!((ej.group, mj.group), (Group::Edma, Group::Mme));
    let mme_ctx = read_words_at(&d_chain, mj.context.unwrap(), 18);
    assert_eq!(
        (mme_ctx[10] >> 24) & 3,
        2,
        "MME1 waits on VIRTUAL_SOB_INDEX_MME"
    );
    assert_eq!(mme_ctx[11], 1 << 16);

    // 4. Intra-eDMA dependency: eDMA0 -> eDMA1 -> MME0 (eDMA1 waits on SOB 2 >= 5 on all 5 ranks)
    let edma_chain = [
        copy_span(
            matrix(0).subspan(0, 8192).unwrap(),
            bank0.subspan(0, 8192).unwrap(),
            vec![],
        ),
        copy_span(
            bank0.subspan(0, 8192).unwrap(),
            bank1.subspan(0, 8192).unwrap(),
            vec![0],
        ),
        Node {
            op: Operation::Gemm(Gemm::bf16(64, 64, 64, bf(1), b1, bf(2)).unwrap()),
            after: vec![1],
        },
    ];
    let d_ec = Dag::new_edma_pipeline(&edma_chain, &[data(), sram], commands(), &[], &p).unwrap();
    assert_eq!(d_ec.increments(), 1);
    let issues = d_ec.edma_issues().unwrap();
    assert_eq!(issues.len(), 10);
    for (a, b) in issues[..5].iter().zip(&issues[5..]) {
        assert_eq!((a.ordinal, b.ordinal), (0, 1));
        assert_eq!((a.rank, a.dst, a.bytes), (b.rank, b.src, b.bytes));
    }
    let Dispatch::Independent([(ej, 1, 1), _]) = d_ec.dispatches[0] else {
        panic!("expected 2-way dispatch");
    };
    // 80 B + 24 B (arm + fence3 before bank 1) = 104 B/rank.
    assert_eq!(ej.program_bytes, 104);
    let mon_e = p.monitor_plan(2, 2, 5, Group::Edma, None).unwrap();
    for rank in 0..5usize {
        let prog = read_words_at(&d_ec, ej.program + (rank * 104) as u64, 26);
        assert_eq!(prog[6..10], p.signal(2).unwrap());
        assert_eq!(prog[10..14], p.arm_message(&mon_e, rank));
        assert_eq!(prog[14..16], qman_fence3());
        assert_eq!(prog[22..26], p.signal(3).unwrap());
    }

    // 5. Pitched two-bank copy (partial-rank 3 rows + 7 rows) + standalone 2-bank copy fusion.
    let p0 = EdmaTransfer::pitched(matrix(0), bank0, 3, 256, [384, 512], Element::Bf16).unwrap();
    let p1 = EdmaTransfer::pitched(matrix(1), bank1, 7, 256, [384, 512], Element::Bf16).unwrap();
    let mut d_pitched = Dag::new_edma_pipeline(
        &[
            Node {
                op: Operation::Edma(p0),
                after: vec![],
            },
            Node {
                op: Operation::Edma(p1),
                after: vec![],
            },
        ],
        &[data(), sram],
        commands(),
        &[],
        &p,
    )
    .unwrap();
    assert_eq!(d_pitched.increments(), 1);
    assert_eq!(d_pitched.edma_counters(), [5, 5]);
    assert_eq!(d_pitched.dispatch_nodes(0), Some([0, 1].as_slice()));
    let Dispatch::Single(ej, 1, 1) = d_pitched.dispatches[0] else {
        panic!("expected single fused eDMA dispatch");
    };
    // Bank 0: 1 pkt/rank (24 B) + 16 B sig = 40 B; Bank 1: 2 pkts/rank (48 B) + 16 B sig = 64 B -> 104 B.
    assert_eq!(ej.program_bytes, 104);
    // Rank 4 has 0 rows in bank 0 (3 NOPs) and 1 row + 1 NOP-triple in bank 1, still signals both SOBs.
    let r4 = read_words_at(&d_pitched, ej.program + 4 * 104, 26);
    assert_eq!(r4[0..6], qman_nop().repeat(3));
    assert_eq!(r4[6..10], p.signal(2).unwrap());
    assert_eq!(r4[10], 256);
    assert_eq!(r4[16..22], qman_nop().repeat(3));
    assert_eq!(r4[22..26], p.signal(3).unwrap());
    let issues = d_pitched.edma_issues().unwrap();
    assert_eq!(issues.len(), 10);
    for (i, x) in issues.iter().enumerate() {
        let (slot, row, bank) = if i < 3 {
            (0, i, bank0)
        } else {
            (1, i - 3, bank1)
        };
        assert_eq!(
            (x.ordinal as usize, x.rank as usize),
            (slot + row / 5, row % 5)
        );
        assert_eq!(x.dst, bank.address() + 512 * row as u64);
    }
    for count in [0, 4, 10] {
        d_pitched.edma_bank_counter = count;
        assert!(d_pitched.edma_issues().is_err());
    }
}

#[test]
fn compact_mme_sram_b_and_reports_two_bank_pipeline() {
    const M: u32 = 24;
    const K: u32 = 2048;
    const N: u32 = 2048;
    const A_BYTES: u64 = (2 * M * K) as u64;
    const B_BYTES: u64 = (2 * K * N) as u64;
    const C_BYTES: u64 = (2 * M * N) as u64;

    let k = kernel(&[0; 32]);
    let hbm = span(16 << 20, 32 << 20);
    let table = span(64 << 20, 4096);
    let routes = hbm.subspan(0, 128).unwrap();
    let x0 = hbm.subspan(4096, A_BYTES).unwrap();
    let x1 = hbm.subspan(256 << 10, A_BYTES).unwrap();
    let y = hbm.subspan(512 << 10, A_BYTES).unwrap();
    let c0 = hbm.subspan(768 << 10, C_BYTES).unwrap();
    let c1 = hbm.subspan(1024 << 10, C_BYTES).unwrap();
    let w0 = hbm.subspan(2 << 20, B_BYTES).unwrap();
    let w1 = hbm.subspan(12 << 20, B_BYTES).unwrap();
    let sram = sram_arena();
    let bank0 = sram.subspan(4096, B_BYTES).unwrap();
    let bank1 = sram.subspan((10 << 20) + 4096, B_BYTES).unwrap();

    let rows = M * K / 128;
    let make_tpc = || {
        Operation::Tpc(
            k.launch(
                &[hbm, sram, code()],
                code(),
                &[
                    Tensor::dense(x1, &[128, rows]).unwrap(),
                    Tensor::dense(y, &[128, rows]).unwrap(),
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
            .unwrap(),
        )
    };
    let make_compact = |a: Span, b: Span, c: Span, idx: u64| {
        Operation::CompactMme(
            CompactTrain::with_layout(
                K,
                N,
                M,
                1,
                &[(1, Input::Bf16)],
                a,
                b,
                1,
                B_BYTES as u32,
                c,
                routes.subspan(4 * idx, 4).unwrap(),
                BLayout::Kn,
                [K, N, N],
            )
            .unwrap(),
        )
    };

    let p = pool();
    let kb = [KernelBinding::from_authenticated(code(), &k)];
    let signaling = Signaling::Fused {
        table: Some(table),
        depth: 128,
        policy: Fusion::EdmaPipeline,
    };

    // Case A: Compact SRAM B (tpc -> mme1, edma0 -> mme0, edma1 -> mme1).
    let sram_b_nodes = Dag::with_data_dependencies(
        vec![
            copy_span(w0, bank0, vec![]),
            Node {
                op: make_compact(x0, bank0, c0, 0),
                after: vec![],
            },
            Node {
                op: make_tpc(),
                after: vec![],
            },
            copy_span(w1, bank1, vec![]),
            Node {
                op: make_compact(y, bank1, c1, 1),
                after: vec![],
            },
        ],
        &[hbm, sram],
    )
    .unwrap();
    let d_sb = Dag::new_with_capabilities(
        &sram_b_nodes,
        &[hbm, sram],
        commands(),
        &kb,
        &p,
        None,
        signaling,
    )
    .unwrap();
    // 1 three-way work dispatch + 1 Compact terminal static MME signal (down from 6 CGs).
    assert_eq!(d_sb.increments(), 2);
    assert_eq!(d_sb.three_way_dispatches(), 1);
    assert_eq!(d_sb.counters(), [2, 0]);
    assert_eq!(d_sb.edma_counters(), [5, 5]);
    let issues = d_sb.edma_issues().unwrap();
    assert_eq!(issues.len(), 10);
    assert_eq!(
        issues.iter().map(|i| u64::from(i.bytes)).sum::<u64>(),
        2 * B_BYTES
    );
    let plan = d_sb.compact_plan().unwrap();
    assert_eq!(
        (plan.total_mme_wds, plan.compact_wds, plan.resets_wd_seq),
        (2, 2, false)
    );
    assert_eq!(
        d_sb.dispatch_map(),
        Some(
            [
                DispatchInfo::Work { group: 0, tile: 0 },
                DispatchInfo::Signal(Group::Mme)
            ]
            .as_slice()
        )
    );
    assert_eq!(d_sb.dispatch_nodes(0), Some([0, 1, 2, 3, 4].as_slice()));
    // Worker markers succeed on Compact SRAM B.
    let pages = d_sb.worker_pages();
    let scratch = span(4 << 20, (pages * PAGE) as u64);
    assert_eq!(d_sb.worker_markers(scratch).unwrap().1.len(), 31);

    // Case B: Compact Reports (A banks staged in SRAM; TPC independent of MME1).
    let a_bank0 = sram.subspan(4096, A_BYTES).unwrap();
    let a_bank1 = sram.subspan((2 << 20) + 4096, A_BYTES).unwrap();
    let reports_nodes = Dag::with_data_dependencies(
        vec![
            copy_span(x0, a_bank0, vec![]),
            Node {
                op: make_compact(a_bank0, w0, c0, 0),
                after: vec![],
            },
            Node {
                op: make_tpc(),
                after: vec![],
            },
            copy_span(x1, a_bank1, vec![]),
            Node {
                op: make_compact(a_bank1, w1, c1, 1),
                after: vec![],
            },
        ],
        &[hbm, sram],
    )
    .unwrap();
    let d_rep = Dag::new_with_capabilities(
        &reports_nodes,
        &[hbm, sram],
        commands(),
        &kb,
        &p,
        None,
        signaling,
    )
    .unwrap();
    assert_eq!(d_rep.increments(), 2);
    assert_eq!(d_rep.three_way_dispatches(), 1);
    assert_eq!(d_rep.counters(), [2, 0]);
    assert_eq!(d_rep.edma_counters(), [5, 5]);
    let issues = d_rep.edma_issues().unwrap();
    assert_eq!(issues.len(), 10);
    assert_eq!(
        issues.iter().map(|i| u64::from(i.bytes)).sum::<u64>(),
        2 * A_BYTES
    );
    // Verify Reports WD 1 has NO TPC wait (only static SOB 3 >= 5 gate).
    let Dispatch::Three([_, _, (mme_job, 1, 1)]) = d_rep.dispatches[0] else {
        panic!("expected 3-way dispatch");
    };
    let ctx = read_words_at(&d_rep, mme_job.context.unwrap(), 18);
    assert_eq!(&ctx[0..9], &mme_context(CMD_COMMIT));
    assert_eq!(&ctx[9..18], &mme_context(CMD_COMMIT));
}

#[test]
fn rejects_all_unsupported_schedules_fail_closed() {
    let k = kernel(&[0; 32]);
    let sram = sram_arena();
    let bank0 = sram.subspan(0, 16384).unwrap();
    let bank1 = sram.subspan(16384, 16384).unwrap();
    let bank2 = sram.subspan(32768, 16384).unwrap();
    let b0 = Bf16Matrix::new(bank0.address(), 8192, 64);
    let p = pool();

    // 1. Zero eDMA nodes rejected (no silent fallback on direct HBM graph).
    assert_eq!(
        Dag::new_edma_pipeline(&[product(0, 1, 2, vec![])], &[data()], commands(), &[], &p).err(),
        Some(PacketError::Job)
    );

    // 2. Three eDMA transfers rejected (> 2 dedicated per-bank SOBs).
    let three_copies = [
        copy_span(
            matrix(0).subspan(0, 8192).unwrap(),
            bank0.subspan(0, 8192).unwrap(),
            vec![],
        ),
        copy_span(
            matrix(1).subspan(0, 8192).unwrap(),
            bank1.subspan(0, 8192).unwrap(),
            vec![],
        ),
        copy_span(
            matrix(2).subspan(0, 8192).unwrap(),
            bank2.subspan(0, 8192).unwrap(),
            vec![],
        ),
    ];
    assert_eq!(
        Dag::new_edma_pipeline(&three_copies, &[data(), sram], commands(), &[], &p).err(),
        Some(PacketError::Job)
    );

    // 3. MME -> eDMA dependency rejected (eDMA cannot wait on virtual MME SOB).
    let mme_to_edma = [
        product(0, 1, 2, vec![]),
        copy_span(
            matrix(2).subspan(0, 8192).unwrap(),
            bank0.subspan(0, 8192).unwrap(),
            vec![0],
        ),
    ];
    assert_eq!(
        Dag::new_edma_pipeline(&mme_to_edma, &[data(), sram], commands(), &[], &p).err(),
        Some(PacketError::Sync)
    );

    // 4. TPC -> eDMA dependency rejected (eDMA cannot wait on virtual TPC SOB).
    let tpc_to_edma = [
        Node {
            op: add_from(&k, 0, 2, Cache::Prefetch),
            after: vec![],
        },
        copy_span(
            matrix(2).subspan(0, 8192).unwrap(),
            bank0.subspan(0, 8192).unwrap(),
            vec![0],
        ),
    ];
    assert_eq!(
        Dag::new_edma_pipeline(
            &tpc_to_edma,
            &[data(), sram],
            commands(),
            &[(code(), &k)],
            &p
        )
        .err(),
        Some(PacketError::Sync)
    );

    // 5. Direct eDMA -> TPC dependency rejected (TPC has no private SM2 monitor rows).
    let edma_to_tpc = [
        copy_span(
            matrix(0).subspan(0, 8192).unwrap(),
            matrix(1).subspan(0, 8192).unwrap(),
            vec![],
        ),
        Node {
            op: add_from(&k, 1, 2, Cache::Prefetch),
            after: vec![0],
        },
    ];
    assert_eq!(
        Dag::new_edma_pipeline(&edma_to_tpc, &[data()], commands(), &[(code(), &k)], &p).err(),
        Some(PacketError::Sync)
    );

    // 6. Multi-tile stock GEMM rejected.
    let big_hbm = span(16 << 20, 32 << 20);
    let a = big_hbm.subspan(0, 2 * 512 * 64).unwrap();
    let b = big_hbm.subspan(256 << 10, 2 * 64 * 512).unwrap();
    let c = big_hbm.subspan(512 << 10, 2 * 512 * 512).unwrap();
    let multi = Gemm::contiguous(
        512,
        64,
        512,
        Input::Bf16,
        a.address(),
        b.address(),
        c.address(),
    )
    .unwrap();
    assert!(multi.tile_count() > 1);
    let multi_nodes = [
        copy_span(
            big_hbm.subspan(2 << 20, 8192).unwrap(),
            bank0.subspan(0, 8192).unwrap(),
            vec![],
        ),
        Node {
            op: Operation::Gemm(multi),
            after: vec![0],
        },
    ];
    assert_eq!(
        Dag::new_edma_pipeline(&multi_nodes, &[big_hbm, sram], commands(), &[], &p).err(),
        Some(PacketError::Job)
    );

    // 7. Pool with only 3 SOBs rejects 2-bank pipeline (no SOB offset 3), while admitting 1-bank.
    let small_pool = SyncPool::new(SM, 512, 3, 640, 24).unwrap();
    let two_banks = [
        copy_span(
            matrix(0).subspan(0, 8192).unwrap(),
            bank0.subspan(0, 8192).unwrap(),
            vec![],
        ),
        copy_span(
            matrix(1).subspan(0, 8192).unwrap(),
            bank1.subspan(0, 8192).unwrap(),
            vec![],
        ),
    ];
    assert_eq!(
        Dag::new_edma_pipeline(&two_banks, &[data(), sram], commands(), &[], &small_pool).err(),
        Some(PacketError::Sync)
    );
    let one_bank = [
        copy_span(
            matrix(0).subspan(0, 8192).unwrap(),
            bank0.subspan(0, 8192).unwrap(),
            vec![],
        ),
        Node {
            op: Operation::Gemm(Gemm::bf16(64, 64, 64, bf(1), b0, bf(2)).unwrap()),
            after: vec![0],
        },
    ];
    let d1 =
        Dag::new_edma_pipeline(&one_bank, &[data(), sram], commands(), &[], &small_pool).unwrap();
    assert_eq!(d1.edma_counters(), [5, 0]);

    // 8. Pool straddling 2048 MSB_SID boundary at SOB offset 3 (2045 + 3 == 2048) rejected.
    let split_msb_pool = SyncPool::new(SM, 2045, 4, 640, 24).unwrap();
    assert_eq!(
        Dag::new_edma_pipeline(
            &two_banks,
            &[data(), sram],
            commands(),
            &[],
            &split_msb_pool
        )
        .err(),
        Some(PacketError::Sync)
    );

    // 9. Two partial-round TPC launches changing start rank (`requires_fresh_list`) rejected.
    let partial_tpc = |src: usize, dst: usize, first_tpc: u32| {
        Operation::Tpc(
            k.launch(
                &[data(), code()],
                code(),
                &[src, dst].map(|i| Tensor::dense(matrix(i), &[128, 32]).unwrap()),
                &[0x4000],
                IndexSpace {
                    base: [0; 5],
                    grid: [1, 32, 1, 1, 1],
                    box_size: [1, 2, 1, 1, 1],
                    first_tpc,
                },
                Cache::Prefetch,
            )
            .unwrap(),
        )
    };
    let split_tpc = [
        copy_span(
            matrix(0).subspan(0, 8192).unwrap(),
            bank0.subspan(0, 8192).unwrap(),
            vec![],
        ),
        Node {
            op: partial_tpc(1, 2, 0),
            after: vec![],
        },
        Node {
            op: partial_tpc(4, 5, 1),
            after: vec![1],
        },
    ];
    assert_eq!(
        Dag::new_edma_pipeline(&split_tpc, &[data(), sram], commands(), &[(code(), &k)], &p).err(),
        Some(PacketError::Job)
    );

    // 10. Unordered SRAM read without producer edge fails closed in validator.
    let missing_edge = [
        copy_span(
            matrix(0).subspan(0, 8192).unwrap(),
            bank0.subspan(0, 8192).unwrap(),
            vec![],
        ),
        Node {
            op: Operation::Gemm(Gemm::bf16(64, 64, 64, bf(1), b0, bf(2)).unwrap()),
            after: vec![],
        },
    ];
    assert_eq!(
        Dag::new_edma_pipeline(&missing_edge, &[data(), sram], commands(), &[], &p).err(),
        Some(PacketError::Address)
    );

    // 11. Endpoint-only rank-0 tracing (`marked`) stays rejected on eDMA pipelines.
    let d_two = Dag::new_edma_pipeline(&two_banks, &[data(), sram], commands(), &[], &p).unwrap();
    let scratch = span(4 << 20, PAGE as u64);
    assert_eq!(d_two.marked(scratch).err(), Some(PacketError::Job));
}

#[test]
fn shared_bank_dedup_two_bank_fanin_and_compact_depth_guard() {
    let sram = sram_arena();
    let bank0 = sram.subspan(0, 16384).unwrap();
    let bank1 = sram.subspan(16384, 16384).unwrap();
    let b0 = Bf16Matrix::new(bank0.address(), 8192, 64);
    let b1 = Bf16Matrix::new(bank1.address(), 8192, 64);
    let p = pool();

    // 1. Shared bank0 consumed by BOTH mme0 and mme1, plus bank1 consumed by mme1:
    //    mme0 waits on SOB 2, mme1 waits ONLY on SOB 3 (deduplicated SOB 2).
    let shared = [
        copy_span(
            matrix(0).subspan(0, 8192).unwrap(),
            bank0.subspan(0, 8192).unwrap(),
            vec![],
        ),
        copy_span(
            matrix(1).subspan(0, 8192).unwrap(),
            bank1.subspan(0, 8192).unwrap(),
            vec![],
        ),
        Node {
            op: Operation::Gemm(Gemm::bf16(64, 64, 64, bf(2), b0, bf(3)).unwrap()),
            after: vec![0],
        },
        Node {
            op: Operation::Gemm(Gemm::bf16(64, 64, 64, b0, b1, bf(4)).unwrap()),
            after: vec![0, 1],
        },
    ];
    let d_sh = Dag::new_edma_pipeline(&shared, &[data(), sram], commands(), &[], &p).unwrap();
    assert_eq!(d_sh.increments(), 1);
    let Dispatch::Independent([_, (mj, 1, 1)]) = d_sh.dispatches[0] else {
        panic!("expected 2-way dispatch");
    };
    let ecb_base = d_sh.storage.address() + u64::from(mj.ecb - d_sh.storage.address() as u32);
    let st = read_words_at(&d_sh, ecb_base + 256, 64);
    let p0 = read_words_at(&d_sh, mj.program + st[2] as u64, 6);
    let p1 = read_words_at(&d_sh, mj.program + st[4] as u64, 12);
    let mon0 = p.monitor_plan(2, 0, 5, Group::Mme, None).unwrap();
    let mon1 = p.monitor_plan(3, 0, 5, Group::Mme, None).unwrap();
    assert_eq!(p0[0..4], p.arm_message(&mon0, 0));
    assert_eq!(p0[4..6], qman_fence3());
    // Entry 1 has ONLY mon1 (SOB 3 >= 5), immediately followed by descriptor delta (not a second fence3).
    assert_eq!(p1[0..4], p.arm_message_nowait(&mon1, 0));
    assert_eq!(p1[4..6], qman_fence3());
    assert_ne!(p1[6..10], p.arm_message_nowait(&mon0, 0));

    // 2. Two-bank fan-in to a single MME node: Entry 0 waits sequentially on SOB 2 then SOB 3.
    let fanin = [
        copy_span(
            matrix(0).subspan(0, 8192).unwrap(),
            bank0.subspan(0, 8192).unwrap(),
            vec![],
        ),
        copy_span(
            matrix(1).subspan(0, 8192).unwrap(),
            bank1.subspan(0, 8192).unwrap(),
            vec![],
        ),
        Node {
            op: Operation::Gemm(Gemm::bf16(64, 64, 64, b0, b1, bf(4)).unwrap()),
            after: vec![1, 0],
        },
    ];
    let d_fi = Dag::new_edma_pipeline(&fanin, &[data(), sram], commands(), &[], &p).unwrap();
    assert_eq!(d_fi.increments(), 1);
    let Dispatch::Independent([_, (mj, 1, 1)]) = d_fi.dispatches[0] else {
        panic!("expected 2-way dispatch");
    };
    assert_eq!(mj.program_bytes, 736 + 2 * 24);
    let ecb_base = d_fi.storage.address() + u64::from(mj.ecb - d_fi.storage.address() as u32);
    let st = read_words_at(&d_fi, ecb_base + 256, 64);
    let p0 = read_words_at(&d_fi, mj.program + st[2] as u64, 12);
    assert_eq!(p0[0..4], p.arm_message(&mon0, 0));
    assert_eq!(p0[4..6], qman_fence3());
    assert_eq!(p0[6..10], p.arm_message(&mon1, 0));
    assert_eq!(p0[10..12], qman_fence3());

    // 3. Compact depth guard: depth=2 rejects (1 work + 1 terminal signal >= 2); depth=3 admits.
    let table = span(64 << 20, 4096);
    let routes = data().subspan(0, 128).unwrap();
    let compact_node = |a: Span, b: Span, c: Span, idx: u64, after: Vec<usize>| Node {
        op: Operation::CompactMme(
            CompactTrain::with_layout(
                64,
                64,
                64,
                1,
                &[(1, Input::Bf16)],
                a,
                b,
                1,
                8192,
                c,
                routes.subspan(4 * idx, 4).unwrap(),
                BLayout::Kn,
                [64, 64, 64],
            )
            .unwrap(),
        ),
        after,
    };
    let cnodes = [
        copy_span(
            matrix(1).subspan(0, 8192).unwrap(),
            bank0.subspan(0, 8192).unwrap(),
            vec![],
        ),
        copy_span(
            matrix(2).subspan(0, 8192).unwrap(),
            bank1.subspan(0, 8192).unwrap(),
            vec![],
        ),
        compact_node(
            matrix(3).subspan(0, 8192).unwrap(),
            bank0.subspan(0, 8192).unwrap(),
            matrix(4).subspan(0, 8192).unwrap(),
            0,
            vec![0],
        ),
        compact_node(
            matrix(5).subspan(0, 8192).unwrap(),
            bank1.subspan(0, 8192).unwrap(),
            matrix(6).subspan(0, 8192).unwrap(),
            1,
            vec![1],
        ),
    ];
    let try_depth = |depth| {
        Dag::new_with_capabilities(
            &cnodes,
            &[data(), sram],
            commands(),
            &[],
            &p,
            None,
            Signaling::Fused {
                table: Some(table),
                depth,
                policy: Fusion::EdmaPipeline,
            },
        )
    };
    assert_eq!(try_depth(2).err(), Some(PacketError::Completion));
    let ok = try_depth(3).unwrap();
    assert_eq!(ok.increments(), 2);
    assert_eq!(ok.edma_counters(), [5, 5]);

    // The final copy is independent of both Compact WDs. Its five
    // receipts can never discharge the outstanding MME publication.
    let [copy0, copy1, first, _] = cnodes;
    let second = compact_node(
        matrix(5).subspan(0, 8192).unwrap(),
        bank0.subspan(0, 8192).unwrap(),
        matrix(6).subspan(0, 8192).unwrap(),
        1,
        vec![0],
    );
    let trailing = [copy0, first, second, copy1];
    for policy in [Fusion::EdmaPipeline, Fusion::EdmaRetire] {
        let build = |depth| {
            Dag::new_with_capabilities(
                &trailing,
                &[data(), sram],
                commands(),
                &[],
                &p,
                None,
                Signaling::Fused {
                    table: Some(table),
                    depth,
                    policy,
                },
            )
        };
        assert_eq!(build(2).err(), Some(PacketError::Completion));
        let d = build(3).unwrap();
        assert_eq!(d.increments(), 2);
        assert_eq!(d.counters(), [2, 0]);
        assert_eq!(d.edma_counters(), [5, 5]);
        assert_eq!(d.dispatch_nodes(0).unwrap(), &[0, 1, 2, 3]);
    }
}

#[test]
fn device_retirement_decodes_late_reversed_and_shared_bank_gates() {
    let p = pool();
    assert_eq!(p.adjust_after_wait(2, 0), Err(PacketError::Sync));
    assert_eq!(p.adjust_after_wait(2, i16::MIN), Err(PacketError::Sync));
    assert_eq!(p.adjust_after_wait(8, 1), Err(PacketError::Sync));
    let sram = sram_arena();
    let bank = |b: u64| sram.subspan(b * 8192, 8192).unwrap();
    let copy = |b| {
        copy_span(
            matrix(b as usize).subspan(0, 8192).unwrap(),
            bank(b),
            vec![],
        )
    };
    let input = |b| Bf16Matrix::new(bank(b).address(), 8192, 64);
    let gemm = |a, b, c, after| Node {
        op: Operation::Gemm(Gemm::bf16(64, 64, 64, a, b, bf(c)).unwrap()),
        after,
    };
    let new = |nodes: &[Node]| {
        Dag::new_edma_retiring(nodes, &[data(), sram], commands(), &[], &p).unwrap()
    };
    let late = new(&[
        copy(0),
        product(3, 4, 5, vec![]),
        gemm(bf(6), input(0), 7, vec![0]),
    ]);
    let reversed = new(&[
        copy(0),
        copy(1),
        gemm(bf(2), input(1), 3, vec![1]),
        gemm(bf(4), input(0), 5, vec![0]),
    ]);
    let fanin = new(&[copy(0), copy(1), gemm(input(0), input(1), 4, vec![1, 0])]);
    for (d, order) in [
        (&late, &[vec![], vec![2]][..]),
        (&reversed, &[vec![3], vec![2]][..]),
        (&fanin, &[vec![2, 3]][..]),
    ] {
        assert_eq!(d.edma_workers(), 5);
        assert_eq!(d.increments(), 1);
        assert_eq!(d.edma_counters(), [0; 2]);
        let Dispatch::Independent([_, (m, 1, 1)]) = d.dispatches[0] else {
            panic!()
        };
        let base = d.storage.address() + u64::from(m.ecb - d.storage.address() as u32);
        for (wd, sobs) in order.iter().enumerate() {
            for (j, &sob) in sobs.iter().enumerate() {
                let mut adjustments = [0; 2];
                for (cp, delta) in adjustments.iter_mut().enumerate() {
                    let st = read_words_at(d, base + (cp as u64 + 1) * 256, 64);
                    let gate = read_words_at(
                        d,
                        m.program + u64::from(st[2 + 2 * wd]) + (40 * j) as u64,
                        10,
                    );
                    let threshold = if cp == 0 { 261 } else { 5 };
                    let plan = p.monitor_plan(sob, 0, threshold, Group::Mme, None).unwrap();
                    let arm = if wd == 0 {
                        p.arm_message(&plan, cp)
                    } else {
                        p.arm_message_nowait(&plan, cp)
                    };
                    assert_eq!(gate[..4], arm);
                    assert_eq!(gate[4..6], qman_fence3());
                    assert_eq!(gate[6] >> 16, 0x8000);
                    assert_eq!(gate[7], 0x8300_0000);
                    assert_eq!(
                        u64::from(gate[8]) | u64::from(gate[9]) << 32,
                        p.sob_address(sob).unwrap()
                    );
                    *delta = i32::from(gate[6] as i16);
                }
                assert_eq!(adjustments, [-261, 256]);
                // With fewer than five arrivals neither CP can pass. A
                // surplus cannot satisfy CP0 before the CP1 acknowledgment.
                for arrivals in 0..=260 {
                    if arrivals < 5 {
                        assert!(arrivals + adjustments[1] < 261);
                        continue;
                    }
                    let acked = arrivals + adjustments[1];
                    assert!(acked >= 261);
                    assert_eq!(acked + adjustments[0], arrivals - 5);
                }
            }
        }
    }
    // Unconsumed banks and copy-to-copy dependencies retain the two
    // host-checked physical counts. No CP may retire such a bank early.
    let mut chained = copy(1);
    chained.after.push(0);
    for nodes in [
        vec![copy(0), copy(1), gemm(bf(2), input(0), 3, vec![0])],
        vec![copy(0), chained, gemm(input(0), input(1), 4, vec![1, 0])],
    ] {
        assert_eq!(new(&nodes).edma_counters(), [5, 5]);
    }
}

#[test]
fn device_retirement_gates_paired_reduction_only_on_its_first_wd() {
    let hbm = span(16 << 20, 32 << 20);
    let sram = sram_arena();
    let a = hbm.subspan(0, 8192).unwrap();
    let b = hbm.subspan(16 << 20, 16 << 20).unwrap();
    let c = hbm.subspan(16384, 4096).unwrap();
    let staged = sram.subspan(0, 8192).unwrap();
    let g = Gemm::bf16(
        1,
        4096,
        2048,
        Bf16Matrix::new(staged.address(), staged.bytes(), 4096),
        Bf16Matrix::new(b.address(), b.bytes(), 2048),
        Bf16Matrix::new(c.address(), c.bytes(), 2048),
    )
    .unwrap();
    let nodes = [
        copy_span(a, staged, vec![]),
        Node {
            op: Operation::Reduction(PairedReduction::bf16(g).unwrap()),
            after: vec![0],
        },
    ];
    let p = pool();
    let d = Dag::new_edma_retiring(&nodes, &[hbm, sram], commands(), &[], &p).unwrap();
    assert_eq!(d.edma_counters(), [0; 2]);
    let Dispatch::Independent([_, (m, 1, 1)]) = d.dispatches[0] else {
        panic!()
    };
    let base = d.storage.address() + u64::from(m.ecb - d.storage.address() as u32);
    for cp in 0..2 {
        let st = read_words_at(&d, base + (cp as u64 + 1) * 256, 64);
        let plan = p
            .monitor_plan(2, 0, if cp == 0 { 261 } else { 5 }, Group::Mme, None)
            .unwrap();
        let first = read_words_at(&d, m.program + u64::from(st[2]), 10);
        let second = read_words_at(&d, m.program + u64::from(st[4]), 4);
        assert_eq!(first[..4], p.arm_message(&plan, cp));
        assert_eq!(first[4..6], qman_fence3());
        assert_ne!(second, p.arm_message(&plan, cp));
        assert_ne!(second, p.arm_message_nowait(&plan, cp));
    }
}

// Every possible switch point including both ends and the ECB chunk
// crossings. Reconstruct the programs in *physical* order on both CPs.
// A descriptor uses HBM until the one retired wait, then SRAM throughout.
#[test]
fn delayed_staging_fences_the_first_sram_reader_in_physical_order() {
    const WDS: usize = 64;
    let p = pool();
    let src = matrix(0).subspan(0, 8192).unwrap();
    let bank = sram_arena().subspan(0, 8192).unwrap();
    let buffers = [data(), sram_arena()];
    for first in 0..WDS {
        let mut nodes = vec![copy_span(src, bank, vec![])];
        let mut products = Vec::new();
        for i in 0..WDS {
            let weight = if i < first { src } else { bank };
            let g = Gemm::bf16(
                64,
                64,
                64,
                bf(1 + 2 * i),
                Bf16Matrix::new(weight.address(), 8192, 64),
                bf(2 + 2 * i),
            )
            .unwrap();
            products.push(g);
            nodes.push(Node {
                op: Operation::Gemm(g),
                after: Vec::new(),
            });
        }
        let wired = Dag::with_data_dependencies(nodes, &buffers).unwrap();
        let d = Dag::new_edma_retiring(&wired, &buffers, commands(), &[], &p).unwrap();
        let Dispatch::Independent([_, (job, dynamic, stride)]) = d.dispatches[0] else {
            panic!()
        };
        assert_eq!(d.edma_counters(), [0; 2]);
        assert_eq!(d.increments(), 1);
        let base = (job.ecb - d.storage.address() as u32) as usize;
        for cp in 0..2 {
            let start = base + (dynamic as usize + cp * stride as usize) * 256;
            let mut spans = Vec::new();
            markers::walk_static(
                &d.image[start..start + stride as usize * 256],
                |word, off| {
                    assert_ne!(word & engine::YIELD, 0);
                    spans.push((u64::from(off), ((word >> 16) & 0x1fff) as usize / 4));
                },
            )
            .unwrap();
            assert_eq!(spans.len(), WDS);
            let mut prev = None;
            for (wd, (off, len)) in spans.into_iter().enumerate() {
                let mut expected = Vec::new();
                if wd == first {
                    let target = if cp == 0 { 261 } else { 5 };
                    let plan = p.monitor_plan(2, 0, target, Group::Mme, None).unwrap();
                    expected.extend(if wd == 0 {
                        p.arm_message(&plan, cp)
                    } else {
                        p.arm_message_nowait(&plan, cp)
                    });
                    expected.extend(qman_fence3());
                    expected.extend(
                        p.adjust_after_wait(2, if cp == 0 { -261 } else { 256 })
                            .unwrap(),
                    );
                }
                let desc = products[wd].descriptor(0, cp as u32, 0).unwrap();
                expected.extend(
                    match &prev {
                        None => mme_program(desc.words()),
                        Some(prior) => mme_program_after(prior, desc.words()),
                    }
                    .unwrap(),
                );
                let actual = read_words_at(&d, job.program + off, len);
                assert_eq!(expected, actual, "switch={first}, cp={cp}, wd={wd}");
                prev = Some(*desc.words());
            }
        }
    }
}
