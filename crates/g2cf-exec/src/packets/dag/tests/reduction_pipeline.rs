// SPDX-License-Identifier: MIT OR Apache-2.0
//! Independent per-engine register replay, exact virtual-delta / signal-vs-WD
//! auditing, boundary, Compact window, and negative gate tests for
//! `Fusion::ReductionPipeline` (`Dag::new_reduction_pipeline`).

use super::*;
use crate::packets::engine::{ALL, CHUNK_WORDS, NOP, SWITCH, YIELD};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Gemm, PairedReduction};

const MME_DESC_BASE: u32 = 0xb008;
const MME_DESC_END: u32 = 0xb2e0;
const MME_SYNC_ADDR0_WORD: usize = 81;
const MME_SYNC_ADDR1_WORD: usize = 83;
// Tier B specs/gaudi2/mme.h descriptor word indices (relative to 0xb008):
// BRAINS = 8 (0xb028), HEADER = 10 (0xb030), SYNC = 80 (0xb148).
const REG_BRAINS_WORD: usize = 8;
const REG_HEADER_WORD: usize = 10;
const REG_SYNC_WORD: usize = 80;

fn big_arena() -> Span {
    Arena::hbm(BASE + (64 << 20), 64 << 20).unwrap().backing()
}

fn read_words(d: &Dag, addr: u64, len: usize) -> Vec<u32> {
    let pos = (addr - d.storage.address()) as usize;
    d.image[pos..pos + len * 4]
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

fn jobs(d: &Dag, i: usize) -> Vec<(Job, u32, u32)> {
    match d.dispatches[i] {
        Dispatch::Three(_) => panic!("unexpected eDMA work in two-group fixture"),
        Dispatch::Single(j, dc, sc) => vec![(j, dc, sc)],
        Dispatch::ExternalSignal(j) | Dispatch::ExternalWait(j) => vec![(j, 1, 1)],
        Dispatch::Pipeline(pair)
        | Dispatch::Fused(pair)
        | Dispatch::Independent(pair)
        | Dispatch::Prefixed(pair)
        | Dispatch::Forward(pair) => pair.to_vec(),
    }
}

/// Fixture arenas for mixed Gemm, Fp32, BF16/FP32 PairedReduction, and TPC nodes.
struct MixArena {
    arena: Span,
    b_red: Span,
    b_small: Span,
    b_wide: Span,
}

impl MixArena {
    fn new() -> Self {
        let arena = big_arena();
        // B for 4096x2048 BF16 reduction = 16 MiB at offset 0.
        let b_red = arena.subspan(0, 16 << 20).unwrap();
        // B for 64x64 BF16/FP32 gemm = 8 KiB at offset 16 MiB.
        let b_small = arena.subspan(16 << 20, 16384).unwrap();
        // B for multi-tile 1x4096x2048 BF16 = 16 MiB (reuses b_red read-only!).
        let b_wide = b_red;
        Self {
            arena,
            b_red,
            b_small,
            b_wide,
        }
    }

    // Distinct 256 KiB slot starting at offset 20 MiB (supports up to 176 slots).
    fn slot(&self, idx: usize) -> Span {
        self.arena
            .subspan((20 << 20) + (idx as u64) * (256 << 10), 256 << 10)
            .unwrap()
    }

    fn bf16_reduction(&self, m: u32, a_slot: usize, c_slot: usize, after: Vec<usize>) -> Node {
        let a = self.slot(a_slot);
        let c = self.slot(c_slot);
        let g = Gemm::bf16(
            m,
            4096,
            2048,
            Bf16Matrix::new(a.address(), u64::from(m) * 4096 * 2, 4096),
            Bf16Matrix::new(self.b_red.address(), self.b_red.bytes(), 2048),
            Bf16Matrix::new(c.address(), u64::from(m) * 2048 * 2, 2048),
        )
        .unwrap();
        Node {
            op: Operation::Reduction(PairedReduction::bf16(g).unwrap()),
            after,
        }
    }

    fn fp32_reduction(&self, m: u32, a_slot: usize, c_slot: usize, after: Vec<usize>) -> Node {
        let a = self.slot(a_slot);
        let c = self.slot(c_slot);
        let g = Fp32Gemm::new(
            m,
            4096,
            2048,
            BLayout::Kn,
            Bf16Matrix::new(a.address(), u64::from(m) * 4096 * 2, 4096),
            Bf16Matrix::new(self.b_red.address(), self.b_red.bytes(), 2048),
            Fp32Matrix::new(c.address(), u64::from(m) * 2048 * 4, 2048),
        )
        .unwrap();
        Node {
            op: Operation::Reduction(PairedReduction::fp32(g).unwrap()),
            after,
        }
    }

    fn gemm64(&self, a_slot: usize, c_slot: usize, after: Vec<usize>) -> Node {
        let a = self.slot(a_slot);
        let c = self.slot(c_slot);
        let g = Gemm::bf16(
            64,
            64,
            64,
            Bf16Matrix::new(a.address(), 8192, 64),
            Bf16Matrix::new(self.b_small.address(), 8192, 64),
            Bf16Matrix::new(c.address(), 8192, 64),
        )
        .unwrap();
        assert_eq!(g.tile_count(), 1);
        Node {
            op: Operation::Gemm(g),
            after,
        }
    }

    fn fp32_gemm64(&self, a_slot: usize, c_slot: usize, after: Vec<usize>) -> Node {
        let a = self.slot(a_slot);
        let c = self.slot(c_slot);
        let g = Fp32Gemm::new(
            64,
            64,
            64,
            BLayout::Kn,
            Bf16Matrix::new(a.address(), 8192, 64),
            Bf16Matrix::new(self.b_small.address(), 8192, 64),
            Fp32Matrix::new(c.address(), 16384, 64),
        )
        .unwrap();
        assert_eq!(g.tile_count(), 1);
        Node {
            op: Operation::Fp32(g),
            after,
        }
    }

    /// Two-tile ordinary GEMM (1x4096x2048 without PairedReduction).
    fn multi_tile_gemm(&self, a_slot: usize, c_slot: usize, after: Vec<usize>) -> Node {
        let a = self.slot(a_slot);
        let c = self.slot(c_slot);
        let g = Gemm::bf16(
            1,
            4096,
            2048,
            Bf16Matrix::new(a.address(), 8192, 4096),
            Bf16Matrix::new(self.b_wide.address(), self.b_wide.bytes(), 2048),
            Bf16Matrix::new(c.address(), 4096, 2048),
        )
        .unwrap();
        assert_eq!(g.tile_count(), 2);
        Node {
            op: Operation::Gemm(g),
            after,
        }
    }

    /// BF16_ADD on 4096 BF16 elements (matches [1, 4096] reduction input or 64x64 gemm).
    fn tpc_add4096(
        &self,
        k: &Authenticated<'_>,
        src_slot: usize,
        dst_slot: usize,
        cache: Cache,
        after: Vec<usize>,
    ) -> Node {
        let src = self.slot(src_slot).subspan(0, 8192).unwrap();
        let dst = self.slot(dst_slot).subspan(0, 8192).unwrap();
        let launch = k
            .launch(
                &[self.arena, code()],
                code(),
                &[
                    Tensor::dense(src, &[128, 32]).unwrap(),
                    Tensor::dense(dst, &[128, 32]).unwrap(),
                ],
                &[0x3f80],
                IndexSpace {
                    base: [0; 5],
                    grid: [1, 32, 1, 1, 1],
                    box_size: [1, 2, 1, 1, 1],
                    first_tpc: 0,
                },
                cache,
            )
            .unwrap();
        Node {
            op: Operation::Tpc(launch),
            after,
        }
    }

    /// BF16_ADD on 2048 BF16 elements (matches [1, 2048] reduction BF16 output).
    fn tpc_add2048(
        &self,
        k: &Authenticated<'_>,
        src_slot: usize,
        dst_slot: usize,
        cache: Cache,
        after: Vec<usize>,
    ) -> Node {
        let src = self.slot(src_slot).subspan(0, 4096).unwrap();
        let dst = self.slot(dst_slot).subspan(0, 4096).unwrap();
        let launch = k
            .launch(
                &[self.arena, code()],
                code(),
                &[
                    Tensor::dense(src, &[128, 16]).unwrap(),
                    Tensor::dense(dst, &[128, 16]).unwrap(),
                ],
                &[0x4000],
                IndexSpace {
                    base: [0; 5],
                    grid: [1, 16, 1, 1, 1],
                    box_size: [1, 1, 1, 1, 1],
                    first_tpc: 0,
                },
                cache,
            )
            .unwrap();
        Node {
            op: Operation::Tpc(launch),
            after,
        }
    }
}

fn compile_red(a: &MixArena, nodes: &[Node], k: &Authenticated<'_>) -> Result<Dag> {
    Dag::new_reduction_pipeline(nodes, &[a.arena], commands(), &[(code(), k)], &pool())
}

fn compile_short(a: &MixArena, nodes: &[Node], k: &Authenticated<'_>) -> Result<Dag> {
    Dag::new_pipelined_short(nodes, &[a.arena], commands(), &[(code(), k)], &pool())
}

fn compile_pipelined(a: &MixArena, nodes: &[Node], k: &Authenticated<'_>) -> Result<Dag> {
    Dag::new_pipelined(nodes, &[a.arena], commands(), &[(code(), k)], &pool())
}

/// Decoded physical WD from an MME list on one CP.
#[derive(Clone, Debug)]
struct ReplayedMmeWd {
    gates: Vec<u32>,
    full_reload: bool,
    static_bytes: u32,
    regs: [u32; 182],
}

/// Independently decode and replay every QMAN packet, static/dynamic ECB chunk,
/// per-engine 182-dword register bank (from poisoned state), virtual SOB delta,
/// and SM2 gate in `d`. Distinguishes physical MME WDs from virtual MME signals
/// everywhere and proves exact dependency coverage.
fn audit_reduction_pipeline(d: &Dag, nodes: &[Node]) -> [u64; 2] {
    let mut done = [0u128; 2];
    let mut relayed = None;
    let mut signals = Vec::new();
    let mut all = 0u128;
    let mut total_mme_bytes = [0u64; 2];
    let mut total_mme_wds = 0u32;

    for (dispatch_idx, info) in d.dispatch_map().unwrap().iter().enumerate() {
        let lists = jobs(d, dispatch_idx);
        match info {
            DispatchInfo::Signal(Group::Tpc) => {
                let (j, _, _) = lists[0];
                assert_eq!(j.context, None);
                assert_eq!(read_words(d, j.program, 4), pool().signal(1).unwrap());
                signals.push(done[1]);
                continue;
            }
            DispatchInfo::Signal(Group::Mme) => {
                let (j, _, _) = lists[0];
                assert_eq!(j.context, None);
                assert_eq!(read_words(d, j.program, 4), pool().signal(0).unwrap());
                continue;
            }
            DispatchInfo::TpcRelay => {
                let (j, _, _) = lists[0];
                assert_eq!(j.context, None);
                assert_eq!(j.program_bytes, 192);
                for cp in 0..2 {
                    for r in 0..12 {
                        let reg = sync::fence_address(Group::Tpc, cp + 2 * r);
                        let at = j.program + u64::from(cp * 192 + r * 16);
                        assert_eq!(read_words(d, at, 4), sync::message(reg, 1));
                    }
                }
                assert!(relayed.replace(done[0]).is_none());
                continue;
            }
            DispatchInfo::Work { tile, .. } => {
                // Multi-tile ordinary GEMMs have tile > 0; check those too!
                let _ = tile;
            }
            other => panic!("unexpected dispatch info {other:?}"),
        }

        let ids = d.dispatch_nodes(dispatch_idx).unwrap();
        let tile = match *info {
            DispatchInfo::Work { tile, .. } => tile,
            _ => unreachable!(),
        };
        let mut dyn_contexts: [Vec<Vec<u32>>; 2] = [Vec::new(), Vec::new()];
        let mut mme_replayed: Option<[Vec<ReplayedMmeWd>; 2]> = None;

        for (job, dyn_chunks, st_chunks) in lists {
            let group = job.group as usize;
            let ecb_addr = (d.storage.address() & !0xffff_ffff) | u64::from(job.ecb);
            let dyn_words = read_words(d, ecb_addr, dyn_chunks as usize * CHUNK_WORDS);
            assert_eq!(
                dyn_words[0],
                ((dyn_chunks * 256) << 8) | (1 << 5),
                "dynamic LIST_SIZE mismatch"
            );
            assert_eq!(dyn_words[1], NOP | SWITCH);

            // Replay dynamic ECB 8-slot context ring.
            let stride_bytes = [36usize, 88][group];
            let mut ctx_slots: [Option<Vec<u32>>; 8] = Default::default();
            let mut pending = std::collections::VecDeque::new();
            let mut pos = 2usize;
            while pos < dyn_words.len() {
                let cmd = dyn_words[pos];
                let op = cmd & 0x1f;
                if op == NOP {
                    let pad = (cmd >> 9) as usize;
                    assert!(dyn_words[pos + 1..pos + 1 + pad].iter().all(|&z| z == 0));
                    pos += 1 + pad;
                    continue;
                }
                pos += 1;
                match cmd & 0x0f {
                    3 => {
                        let bytes = ((cmd >> 8) & 0x3ff) as usize;
                        let dst = ((cmd >> 18) & 0x1fff) as usize;
                        assert_eq!(bytes % stride_bytes, 0);
                        assert_eq!(dst % stride_bytes, 0);
                        let src_off = dyn_words[pos];
                        pos += 1;
                        let raw =
                            read_words(d, job.context.unwrap() + u64::from(src_off), bytes / 4);
                        for (k, chunk) in raw.chunks_exact(stride_bytes / 4).enumerate() {
                            let slot = dst / stride_bytes + k;
                            assert!(
                                ctx_slots[slot].replace(chunk.to_vec()).is_none(),
                                "dynamic ring overwrote unconsumed slot {slot}"
                            );
                            pending.push_back(slot);
                        }
                    }
                    2 => {
                        let dma_comp = (cmd >> 5) & 7;
                        let slot = ((cmd >> 11) & 7) as usize;
                        assert!(dma_comp <= 1);
                        if dma_comp == 1 {
                            assert_eq!(pending.pop_front(), Some(slot));
                            // Standalone reduction packs 2 contexts in one 72B DMA (dma_comp=1 on WD 0, 0 on WD 1).
                            if group == 0
                                && pending.len() == 1
                                && dyn_words.get(pos).copied() == Some(2 | YIELD | (1 << 11))
                            {
                                // Allowed for standalone Train::reduction.
                            }
                        } else {
                            // Standalone Train::reduction WD 1 consumes slot 1 without extra DMA completion.
                            assert_eq!(pending.pop_front(), Some(slot));
                        }
                        dyn_contexts[group].push(
                            ctx_slots[slot]
                                .take()
                                .expect("WD executed uninitialized context slot"),
                        );
                    }
                    other => panic!("unexpected dynamic ECB op {other}"),
                }
            }
            assert!(pending.is_empty(), "unconsumed context DMA left in ring");

            if group == 1 {
                // Check TPC fence3 if relayed.
                if read_words(d, job.program, 2) == qman_fence3() {
                    done[1] |= relayed.take().expect("TPC fence3 without prior relay");
                }
                continue;
            }

            // Replay MME static ECB and QMAN packets from a POISONED bank on both CPs.
            assert!(job.per_engine);
            let mut per_cp: [Vec<ReplayedMmeWd>; 2] = [Vec::new(), Vec::new()];
            for cp in 0..2usize {
                let mut regs: [Option<u32>; 182] = [None; 182];
                let st_addr =
                    ecb_addr + u64::from(dyn_chunks * 256) + (cp * st_chunks as usize * 256) as u64;
                let st_words = read_words(d, st_addr, st_chunks as usize * CHUNK_WORDS);
                assert_eq!(st_words[0], ((st_chunks * 256) << 8) | (1 << 5));
                let mut sp = 1usize;
                let mut saw_switch = false;
                while sp < st_words.len() {
                    let w = st_words[sp];
                    if w == (NOP | SWITCH) {
                        saw_switch = true;
                        break;
                    }
                    if w & 0x1f == NOP {
                        sp += 1 + (w >> 9) as usize;
                        continue;
                    }
                    assert_eq!(w & 0x1f, 5 | YIELD);
                    assert_eq!((w >> 8) & 0xff, ALL);
                    assert_eq!((w >> 29) & 7, 1);
                    let size = (w >> 16) & 0x1fff;
                    let prog_off = st_words[sp + 1];
                    sp += 2;
                    total_mme_bytes[cp] += u64::from(size);

                    let prog = read_words(d, job.program + u64::from(prog_off), size as usize / 4);
                    let mut gates = Vec::new();
                    let mut saw_reg = false;
                    let mut full_reload = false;
                    let mut qp = 0usize;
                    while qp < prog.len() {
                        let dw0 = prog[qp];
                        let ctl = prog[qp + 1];
                        let opcode = (ctl >> 24) & 0x1f;
                        let swtc = (ctl >> 30) & 1;
                        let next_qp = match opcode {
                            1 => {
                                saw_reg = true;
                                let reg = (ctl >> 8) & 0xffff;
                                assert!((MME_DESC_BASE..MME_DESC_END).contains(&reg));
                                let idx = ((reg - MME_DESC_BASE) / 4) as usize;
                                regs[idx] = Some(dw0);
                                qp + 2
                            }
                            2 => {
                                saw_reg = true;
                                let size64 = dw0 as usize;
                                let reg = (ctl >> 8) & 0xffff;
                                assert!(
                                    reg >= MME_DESC_BASE && reg + 8 * size64 as u32 <= MME_DESC_END
                                );
                                if reg == MME_DESC_BASE && size64 == 91 {
                                    full_reload = true;
                                }
                                let start_idx = ((reg - MME_DESC_BASE) / 4) as usize;
                                for k in 0..2 * size64 {
                                    regs[start_idx + k] = Some(prog[qp + 2 + k]);
                                }
                                qp + 2 + 2 * size64
                            }
                            0x0a => {
                                saw_reg = true;
                                qp + 2
                            }
                            3 => {
                                assert!(!saw_reg);
                                gates.extend_from_slice(&prog[qp..qp + 4]);
                                qp + 4
                            }
                            8 => {
                                assert!(!saw_reg);
                                assert_eq!([dw0, ctl], qman_fence3());
                                gates.extend_from_slice(&prog[qp..qp + 2]);
                                qp + 2
                            }
                            other => panic!("unexpected MME QMAN opcode {other:#x}"),
                        };
                        assert_eq!(swtc == 1, next_qp == prog.len());
                        qp = next_qp;
                    }
                    let committed: [u32; 182] =
                        std::array::from_fn(|k| regs[k].expect("uninitialized MME register word"));
                    // Words 81 and 83 must remain zero placeholders for ARC patching.
                    assert_eq!(committed[MME_SYNC_ADDR0_WORD], 0);
                    assert_eq!(committed[MME_SYNC_ADDR1_WORD], 0);
                    per_cp[cp].push(ReplayedMmeWd {
                        gates,
                        full_reload,
                        static_bytes: size,
                        regs: committed,
                    });
                }
                assert!(saw_switch);
                assert_eq!(per_cp[cp].len(), dyn_contexts[0].len());
            }

            // Apply external SM2 TPC gate on WD 0 (both CPs must agree).
            if !per_cp[0][0].gates.is_empty() {
                assert_eq!(per_cp[0][0].gates.len(), per_cp[1][0].gates.len());
                assert_eq!(per_cp[0][0].gates.len() % 6, 0);
                for chunk_idx in 0..per_cp[0][0].gates.len() / 6 {
                    let g0 = &per_cp[0][0].gates[chunk_idx * 6..chunk_idx * 6 + 6];
                    let g1 = &per_cp[1][0].gates[chunk_idx * 6..chunk_idx * 6 + 6];
                    let target = g0[0] >> 17;
                    assert!(target > 0 && target.is_multiple_of(24));
                    let plan = pool().monitor_plan(1, 0, target, Group::Mme, None).unwrap();
                    assert_eq!(&g0[..4], &pool().arm_message(&plan, 0));
                    assert_eq!(&g1[..4], &pool().arm_message(&plan, 1));
                    assert_eq!(&g0[4..6], &qman_fence3());
                    assert_eq!(&g1[4..6], &qman_fence3());
                    done[0] |= signals[target as usize / 24 - 1];
                }
            }
            for wds in &per_cp {
                for wd in &wds[1..] {
                    assert!(wd.gates.is_empty(), "non-WD0 must have no SM2 gates");
                }
            }
            total_mme_wds += dyn_contexts[0].len() as u32;
            mme_replayed = Some(per_cp);
        }

        // Now walk logical nodes in `ids`, tracking physical WD index AND virtual
        // signal count separately, verifying descriptors + virtual deltas!
        let mut waited = done;
        let mut target = [[0usize; 2]; 2];
        let mut complete: [Vec<u128>; 2] = [Vec::new(), Vec::new()];
        let mut mme_wd_cursor = 0usize;
        let mut tpc_wd_cursor = 0usize;
        let mut mme_virt_signals = 0usize;
        let mut prev_was_reduction = false;

        for &id in ids {
            match &nodes[id].op {
                Operation::DenseF32(_) => panic!("unexpected native batch in reduction fixture"),
                Operation::Edma(_) => panic!("unexpected eDMA work in two-group fixture"),
                Operation::Tpc(_) => {
                    let wd = &dyn_contexts[1][tpc_wd_cursor];
                    tpc_wd_cursor += 1;
                    assert_eq!(
                        wd[16],
                        if complete[1].is_empty() {
                            32 << 16
                        } else {
                            1 << 16
                        }
                    );
                    let mask = wd[15] >> 16;
                    let delta = wd[17];
                    assert!(mask <= 3);
                    for bit in 0..2 {
                        let p = 1 - bit;
                        let inc = (delta >> (bit * 16)) & 0xffff;
                        assert_eq!(inc > 0, mask & (1 << bit) != 0);
                        if inc != 0 {
                            target[1][p] += inc as usize;
                            let index = target[1][p].checked_sub([1, 32][p]).unwrap();
                            waited[1] |= complete[p][index];
                        }
                    }
                    for &parent in &nodes[id].after {
                        assert_ne!(waited[1] & (1u128 << parent), 0, "missing {parent} -> {id}");
                    }
                    assert_eq!(waited[1] & done[1], done[1], "TPC cache sequence");
                    assert_eq!(all & (1u128 << id), 0);
                    all |= 1u128 << id;
                    done[1] |= waited[1] | (1u128 << id);
                    complete[1].push(done[1]);
                }
                Operation::Reduction(r) => {
                    let per_cp = mme_replayed.as_ref().expect("missing MME list");
                    // Physical WD 0 of pair: partial (sig_inc=0, carries incoming waits).
                    let wd_part = &dyn_contexts[0][mme_wd_cursor];
                    // Physical WD 1 of pair: final (sig_inc=1, zero incoming waits).
                    let wd_fin = &dyn_contexts[0][mme_wd_cursor + 1];
                    assert_eq!(wd_part[0], CMD_COMMIT);
                    assert_eq!(wd_part[3..], [0; 6]);
                    assert_eq!(
                        wd_part[1] & 0x00ff_ffff,
                        1,
                        "partial reduction WD must have swtc=1, sig_inc=0"
                    );
                    assert_eq!(wd_fin[0], CMD_COMMIT);
                    assert_eq!(
                        wd_fin[1], 0x101,
                        "final reduction WD must have swtc=1, sig_inc=1, vsob_bm=0"
                    );
                    assert_eq!(
                        wd_fin[2], 0,
                        "final reduction WD must have zero virtual wait delta"
                    );
                    assert_eq!(wd_fin[3..], [0; 6]);

                    // Verify both physical descriptors on BOTH CPs are complete 736B reloads
                    // matching PairedReduction::descriptors(cp) word-for-word.
                    for (cp, cp_wds) in per_cp.iter().enumerate() {
                        let expected_pair = r.descriptors(cp as u32).unwrap();
                        let got_part = &cp_wds[mme_wd_cursor];
                        let got_fin = &cp_wds[mme_wd_cursor + 1];
                        assert!(
                            got_part.full_reload,
                            "partial reduction WD on CP{cp} must be a complete 736B reload"
                        );
                        assert!(
                            got_fin.full_reload,
                            "final reduction WD on CP{cp} must be a complete 736B reload"
                        );
                        assert_eq!(
                            got_part.static_bytes,
                            736 + (got_part.gates.len() * 4) as u32
                        );
                        assert_eq!(got_fin.static_bytes, 736);
                        assert_eq!(got_part.regs, *expected_pair[0].words());
                        assert_eq!(got_fin.regs, *expected_pair[1].words());
                        // Explicit Tier B hardware bit checks on partial vs final:
                        // partial: output AGU brains=0, storeEn0=0, rollAccums=4, accumEn=0, signalEn0=0.
                        // final: output AGU brains!=0, storeEn0=1, accumEn=1, rollAccums=0, signalEn0=1.
                        assert_eq!(
                            got_part.regs[REG_BRAINS_WORD] & 0xffff_0000,
                            0,
                            "partial must disable output AGUs"
                        );
                        assert_ne!(
                            got_fin.regs[REG_BRAINS_WORD] & 0xffff_0000,
                            0,
                            "final must enable output AGUs"
                        );
                        assert_eq!(
                            got_part.regs[REG_SYNC_WORD] & (1 << 6),
                            0,
                            "partial must suppress color-0 signal"
                        );
                        assert_ne!(
                            got_fin.regs[REG_SYNC_WORD] & (1 << 6),
                            0,
                            "final must enable color-0 signal"
                        );
                        assert_eq!(
                            got_part.regs[REG_HEADER_WORD] & (1 << 22),
                            0,
                            "partial must disable storeEn0"
                        );
                        assert_ne!(
                            got_fin.regs[REG_HEADER_WORD] & (1 << 22),
                            0,
                            "final must enable storeEn0"
                        );
                        assert_eq!(
                            (got_part.regs[REG_HEADER_WORD] >> 8) & 7,
                            4,
                            "partial must set rollAccums=4"
                        );
                        assert_eq!(
                            (got_fin.regs[REG_HEADER_WORD] >> 8) & 7,
                            0,
                            "final must clear rollAccums"
                        );
                        assert_eq!(
                            got_part.regs[REG_HEADER_WORD] & (1 << 7),
                            0,
                            "partial must clear accumEn"
                        );
                        assert_ne!(
                            got_fin.regs[REG_HEADER_WORD] & (1 << 7),
                            0,
                            "final must set accumEn"
                        );
                    }

                    // Process incoming virtual waits on the partial WD.
                    let mask = wd_part[1] >> 24;
                    let delta = wd_part[2];
                    assert!(mask <= 3);
                    for bit in 0..2 {
                        let p = 1 - bit;
                        let inc = (delta >> (bit * 16)) & 0xffff;
                        assert_eq!(inc > 0, mask & (1 << bit) != 0);
                        if inc != 0 {
                            target[0][p] += inc as usize;
                            let index = target[0][p].checked_sub([1, 32][p]).unwrap();
                            waited[0] |= complete[p][index];
                        }
                    }
                    for &parent in &nodes[id].after {
                        assert_ne!(waited[0] & (1u128 << parent), 0, "missing {parent} -> {id}");
                    }
                    assert_eq!(all & (1u128 << id), 0);
                    all |= 1u128 << id;
                    done[0] |= waited[0] | (1u128 << id);
                    // Only the final WD emits 1 virtual MME signal!
                    mme_wd_cursor += 2;
                    mme_virt_signals += 1;
                    complete[0].push(done[0]);
                    assert_eq!(complete[0].len(), mme_virt_signals);
                    prev_was_reduction = true;
                }
                op @ (Operation::Gemm(_) | Operation::Fp32(_)) => {
                    let per_cp = mme_replayed.as_ref().expect("missing MME list");
                    let wd = &dyn_contexts[0][mme_wd_cursor];
                    assert_eq!(wd[0], CMD_COMMIT);
                    assert_eq!(wd[1] & 0x00ff_ffff, 0x101);
                    assert_eq!(wd[3..], [0; 6]);
                    for (cp, cp_wds) in per_cp.iter().enumerate() {
                        let expected = match op {
                            Operation::Gemm(g) => {
                                *g.descriptor(tile, cp as u32, 0).unwrap().words()
                            }
                            Operation::Fp32(g) => {
                                *g.descriptor(tile, cp as u32, 0).unwrap().words()
                            }
                            _ => unreachable!(),
                        };
                        let got = &cp_wds[mme_wd_cursor];
                        assert_eq!(
                            got.regs, expected,
                            "CP{cp} MME descriptor mismatch at node {id}"
                        );
                        if mme_wd_cursor == 0 || prev_was_reduction {
                            assert!(
                                got.full_reload,
                                "WD 0 or first ordinary WD after reduction must do a complete 736B reload"
                            );
                        }
                    }
                    let mask = wd[1] >> 24;
                    let delta = wd[2];
                    assert!(mask <= 3);
                    for bit in 0..2 {
                        let p = 1 - bit;
                        let inc = (delta >> (bit * 16)) & 0xffff;
                        assert_eq!(inc > 0, mask & (1 << bit) != 0);
                        if inc != 0 {
                            target[0][p] += inc as usize;
                            let index = target[0][p].checked_sub([1, 32][p]).unwrap();
                            waited[0] |= complete[p][index];
                        }
                    }
                    let tiles = validate::stock_counts(op).1;
                    if tile == 0 {
                        for &parent in &nodes[id].after {
                            assert_ne!(
                                waited[0] & (1u128 << parent),
                                0,
                                "missing {parent} -> {id}"
                            );
                        }
                    }
                    if tile + 1 == tiles {
                        assert_eq!(all & (1u128 << id), 0);
                        all |= 1u128 << id;
                        done[0] |= waited[0] | (1u128 << id);
                    }
                    mme_wd_cursor += 1;
                    mme_virt_signals += 1;
                    complete[0].push(done[0]);
                    prev_was_reduction = false;
                }
                Operation::CompactMme(_) => panic!("use compact auditor for CompactMme"),
                Operation::ExternalSignal(_) | Operation::ExternalWait(_) => {
                    panic!("unexpected external exchange op in two-group fixture")
                }
            }
        }
        assert_eq!(mme_wd_cursor, dyn_contexts[0].len());
        assert_eq!(tpc_wd_cursor, dyn_contexts[1].len());
    }

    assert_eq!(all, (1u128 << nodes.len()) - 1);
    assert_eq!(d.counters()[1], signals.len() as u32 * 24);
    assert!(relayed.is_none());
    assert_eq!(total_mme_wds, d.stock_mme_wds());
    assert_eq!(d.mme_static_program_bytes().unwrap(), total_mme_bytes);
    total_mme_bytes
}

#[test]
fn waits_before_and_after_reduction_pairs_distinguish_physical_wds_from_virtual_signals() {
    let a = MixArena::new();
    let k = kernel(&[0; 32]);

    // Graph:
    // 0: Gemm64 (slot 0 -> 1)            [MME phys WD 0, virt sig 1]
    // 1: TpcAdd4096 (slot 1 -> 2, after [0]) [TPC phys WD 0, virt sig 1 (32)]
    // 2: BF16 Reduction (slot 2 -> 3, after [0, 1]) [MME phys WDs 1..2, virt sig 2]
    // 3: TpcAdd2048 (slot 3 -> 4, after [2]) [TPC phys WD 1, virt sig 2 (+1)]
    // 4: FP32 Reduction (slot 2 -> 5, after [2, 3]) [MME phys WDs 3..4, virt sig 3]
    // 5: Gemm64 (slot 0 -> 6, after [4]) [MME phys WD 5, virt sig 4]
    // 6: Gemm64 (slot 0 -> 7, after [])  [MME phys WD 6, virt sig 5 -> delta encoded!]
    // 7: TpcAdd4096 (slot 6 -> 8, after [5]) [TPC phys WD 2, virt sig 3 (+1)]
    let nodes = vec![
        a.gemm64(0, 1, vec![]),
        a.tpc_add4096(&k, 1, 2, Cache::Prefetch, vec![0]),
        a.bf16_reduction(1, 2, 3, vec![0, 1]),
        a.tpc_add2048(&k, 3, 4, Cache::Resident, vec![2]),
        a.fp32_reduction(1, 2, 5, vec![2, 3]),
        a.gemm64(0, 6, vec![4]),
        a.gemm64(0, 7, vec![]),
        a.tpc_add4096(&k, 6, 8, Cache::Resident, vec![5]),
    ];

    let d = compile_red(&a, &nodes, &k).unwrap();
    // Entire 8-node graph packs into ONE pipeline dispatch!
    assert_eq!(d.increments(), 1);
    assert_eq!(d.counters(), [0, 0]);
    assert_eq!(d.stock_mme_wds(), 7); // 1 + 2 + 2 + 1 + 1 = 7 physical WDs!
    assert_eq!(d.dispatch_nodes(0).unwrap(), &[0, 1, 2, 3, 4, 5, 6, 7]);
    let bytes = audit_reduction_pipeline(&d, &nodes);

    // Check exact virtual deltas in the MME and TPC contexts:
    let Dispatch::Pipeline([(m_job, 1, 1), (t_job, 1, 1)]) = d.dispatches[0] else {
        panic!("expected paired pipeline dispatch");
    };
    let m_ctxs = read_words(&d, m_job.context.unwrap(), 7 * 9);
    let t_ctxs = read_words(&d, t_job.context.unwrap(), 3 * 22);
    // MME WD 0 (node 0 Gemm): no waits, sig_inc=1
    assert_eq!((m_ctxs[1], m_ctxs[2]), (0x101, 0));
    // MME WD 1 (node 2 BF16 Red partial): waits on TPC=32 (node 1 covers node 0 transitively!), sig_inc=0!
    assert_eq!((m_ctxs[9 + 1], m_ctxs[9 + 2]), (1 | (1 << 24), 32));
    // MME WD 2 (node 2 BF16 Red final): no waits, sig_inc=1 (virtual MME sig -> 2!)
    assert_eq!((m_ctxs[18 + 1], m_ctxs[18 + 2]), (0x101, 0));
    // MME WD 3 (node 4 FP32 Red partial): waits on TPC +1 (node 3 covers node 2 transitively!), sig_inc=0!
    assert_eq!((m_ctxs[27 + 1], m_ctxs[27 + 2]), (1 | (1 << 24), 1));
    // MME WD 4 (node 4 FP32 Red final): no waits, sig_inc=1 (virtual MME sig -> 3!)
    assert_eq!((m_ctxs[36 + 1], m_ctxs[36 + 2]), (0x101, 0));
    // MME WD 5 (node 5 Gemm after node 4 FP32 Red): waits on MME virtual signal 3 (NOT physical WD 5!)
    assert_eq!(
        (m_ctxs[45 + 1], m_ctxs[45 + 2]),
        (0x101 | (2 << 24), 3 << 16)
    );
    // MME WD 6 (node 6 Gemm): no new waits, sig_inc=1
    assert_eq!((m_ctxs[54 + 1], m_ctxs[54 + 2]), (0x101, 0));

    // TPC WD 0 (node 1 after node 0 Gemm): waits on MME virtual signal 1
    assert_eq!((t_ctxs[15] >> 16, t_ctxs[17]), (2, 1 << 16));
    // TPC WD 1 (node 3 after node 2 BF16 Red): waits on MME virtual signal +1 (cumulative 2, NOT 3!)
    assert_eq!((t_ctxs[22 + 15] >> 16, t_ctxs[22 + 17]), (2, 1 << 16));
    // TPC WD 2 (node 7 after node 5 Gemm): waits on MME virtual signal +2 (cumulative 4, NOT 6!)
    assert_eq!((t_ctxs[44 + 15] >> 16, t_ctxs[44 + 17]), (2, 2 << 16));

    // Short programs still saved bytes on node 6 (delta off node 5), while keeping
    // node 0, both halves of node 2, both halves of node 4, and node 5 full 736B:
    assert!(bytes[0] < 7 * 736);
    assert!(bytes[1] < 7 * 736);

    // Backward compatibility: PipelinedShort & Pipelined MUST split on both Reductions!
    let ctrl_short = compile_short(&a, &nodes, &k).unwrap();
    let ctrl_piped = compile_pipelined(&a, &nodes, &k).unwrap();
    assert!(ctrl_short.increments() > d.increments());
    assert_eq!(ctrl_short.increments(), ctrl_piped.increments());
    assert_eq!(ctrl_short.stock_mme_wds(), d.stock_mme_wds());
    audit_reduction_pipeline(&ctrl_short, &nodes);

    // Marked & worker traces work offline on the reduction pipeline DAG!
    worker_trace::check_streams(&d, 26);
    let marked = d
        .marked(span(8 << 20, (d.marker_pages() * PAGE) as u64))
        .unwrap();
    assert_eq!(marked.increments(), 1);
    let (packed_w, packed_slots) = d
        .worker_layout(
            span(9 << 20, (d.worker_layout_pages(true) * PAGE) as u64),
            true,
        )
        .unwrap();
    assert_eq!(packed_w.increments(), 1);
    assert_eq!(packed_slots.len(), 26);
}

#[test]
fn reduction_pair_waits_on_both_mme_and_tpc_simultaneously_and_supports_all_heights() {
    let a = MixArena::new();
    let k = kernel(&[0; 32]);

    // Test heights 1, 2, 16 for both BF16 and FP32 reductions with dual (MME + TPC) virtual waits
    // on the partial WD, and direct MME->Reduction + Reduction->Reduction self-waits.
    for m in [1u32, 2, 16] {
        let nodes = vec![
            a.gemm64(0, 1, vec![]),                            // MME virt 1
            a.tpc_add4096(&k, 0, 2, Cache::Prefetch, vec![]),  // TPC virt 1 (32)
            a.bf16_reduction(m, 3, 4, vec![0, 1]),             // waits on BOTH MME=1 and TPC=32!
            a.fp32_reduction(m, 3, 5, vec![2]),                // waits on MME +1 (virt 2)!
            a.gemm64(0, 6, vec![3]),                           // waits on MME +1 (virt 3)!
            a.tpc_add4096(&k, 0, 7, Cache::Resident, vec![3]), // waits on MME virt 3!
        ];
        let d = compile_red(&a, &nodes, &k).unwrap();
        assert_eq!(d.increments(), 1, "m={m}");
        assert_eq!(d.stock_mme_wds(), 6, "m={m}");
        audit_reduction_pipeline(&d, &nodes);

        let Dispatch::Pipeline([(m_job, 1, 1), _]) = d.dispatches[0] else {
            panic!("expected pipeline");
        };
        let m_ctxs = read_words(&d, m_job.context.unwrap(), 6 * 9);
        // Node 2 (BF16 Red partial) at physical WD 1 must wait on BOTH TPC(bit 0)=32 and MME(bit 1)=1!
        assert_eq!(m_ctxs[9 + 1], 1 | (3 << 24));
        assert_eq!(m_ctxs[9 + 2], 32 | (1 << 16));
        // Node 2 final at physical WD 2: no wait, sig_inc=1
        assert_eq!((m_ctxs[18 + 1], m_ctxs[18 + 2]), (0x101, 0));
        // Node 3 (FP32 Red partial) at physical WD 3: MME delta = +1 (virt 1 -> 2), sig_inc=0!
        assert_eq!(m_ctxs[27 + 1], 1 | (2 << 24));
        assert_eq!(m_ctxs[27 + 2], 1 << 16);
        // Node 4 (Gemm) at physical WD 5: MME delta = +1 (virt 2 -> 3), sig_inc=1!
        assert_eq!(m_ctxs[45 + 1], 0x101 | (2 << 24));
        assert_eq!(m_ctxs[45 + 2], 1 << 16);
    }
}

#[test]
fn lane_cap_ring_wrap_multi_tile_and_external_gate_boundaries() {
    let a = MixArena::new();
    let k = kernel(&[0; 32]);

    // 1. 1..=10 consecutive reductions fit in 1 batch (2..=20 physical WDs);
    //    11 reductions split into 10 (20 WDs) + 1 singleton (2 WDs).
    for count in 1usize..=11 {
        let nodes: Vec<Node> = (0..count)
            .map(|i| {
                let after = i.checked_sub(1).into_iter().collect();
                if i % 2 == 0 {
                    a.bf16_reduction(1, 0, i + 1, after)
                } else {
                    a.fp32_reduction(1, 0, i + 1, after)
                }
            })
            .collect();
        let d = compile_red(&a, &nodes, &k).unwrap();
        let expected_inc = if count <= 10 { 1 } else { 2 };
        assert_eq!(d.increments(), expected_inc, "count={count}");
        assert_eq!(d.stock_mme_wds(), (2 * count) as u32);
        audit_reduction_pipeline(&d, &nodes);
        worker_trace::check_streams(&d, expected_inc as usize * 2);
    }

    // 2. 18 Gemms + 1 Reduction = 20 WDs -> 1 batch!
    //    19 Gemms + 1 Reduction = 21 WDs -> 2 batches (19 + 1)!
    for gemms in [18usize, 19] {
        let mut nodes: Vec<Node> = (0..gemms)
            .map(|i| a.gemm64(0, i + 1, i.checked_sub(1).into_iter().collect()))
            .collect();
        nodes.push(a.bf16_reduction(1, 0, gemms + 1, vec![gemms - 1]));
        let d = compile_red(&a, &nodes, &k).unwrap();
        assert_eq!(
            d.increments(),
            if gemms == 18 { 1 } else { 2 },
            "gemms={gemms}"
        );
        assert_eq!(d.stock_mme_wds(), (gemms + 2) as u32);
        audit_reduction_pipeline(&d, &nodes);
    }

    // 3. Reduction at WD 0 + 18 Gemms = 20 WDs -> 1 batch!
    //    Reduction at WD 0 + 19 Gemms = 21 WDs -> 2 batches (19 nodes / 20 WDs + 1 node / 1 WD)!
    for gemms in [18usize, 19] {
        let mut nodes = vec![a.bf16_reduction(1, 0, 1, vec![])];
        for i in 0..gemms {
            nodes.push(a.gemm64(0, i + 2, vec![i]));
        }
        let d = compile_red(&a, &nodes, &k).unwrap();
        assert_eq!(
            d.increments(),
            if gemms == 18 { 1 } else { 2 },
            "after_red={gemms}"
        );
        assert_eq!(d.stock_mme_wds(), (gemms + 2) as u32);
        audit_reduction_pipeline(&d, &nodes);
    }

    // 4. 8-slot context ring straddle: 7 Gemms (WDs 0..6) + Reduction (WDs 7 & 8 -> slots 7 & 0!)
    //    + Gemm (WD 9 -> slot 1), plus TPC waiting on Reduction (virt MME sig 8, NOT 9!).
    let mut nodes: Vec<Node> = (0..7)
        .map(|i| a.gemm64(0, i + 1, i.checked_sub(1).into_iter().collect()))
        .collect();
    nodes.push(a.bf16_reduction(1, 0, 8, vec![6])); // WDs 7..8 -> slots 7 & 0, virt sig 8
    nodes.push(a.tpc_add2048(&k, 8, 9, Cache::Prefetch, vec![7])); // waits MME virt 8!
    nodes.push(a.gemm64(0, 10, vec![8])); // WD 9 -> slot 1, waits TPC 32
    let d = compile_red(&a, &nodes, &k).unwrap();
    assert_eq!(d.increments(), 1);
    assert_eq!(d.stock_mme_wds(), 10);
    audit_reduction_pipeline(&d, &nodes);
    let Dispatch::Pipeline([_, (t_job, 1, 1)]) = d.dispatches[0] else {
        panic!("expected pipeline");
    };
    let t_ctx = read_words(&d, t_job.context.unwrap(), 22);
    assert_eq!((t_ctx[15] >> 16, t_ctx[17]), (2, 8 << 16));

    // 5. External SM2 TPC gate on Reduction at WD 0 (batch 0 fills 20 TPCs, batch 1 starts with Reduction
    //    depending on TPC 19, followed by TPC 20 depending on Reduction).
    let mut nodes = Vec::new();
    for i in 0..20 {
        nodes.push(a.tpc_add4096(
            &k,
            0,
            i + 1,
            if i == 0 {
                Cache::Prefetch
            } else {
                Cache::Resident
            },
            i.checked_sub(1).into_iter().collect(),
        ));
    }
    // Batch 0 already has 20 TPCs; push a 21st TPC to force a split, wait—Reduction can join batch 0
    // if it comes right after TPC 19! Instead put 19 Gemms + TPCs so Reduction is forced into batch 1
    // at WD 0 with an external SM2 TPC gate!
    nodes.clear();
    for i in 0..19 {
        nodes.push(a.gemm64(0, i + 1, vec![]));
    }
    nodes.push(a.tpc_add4096(&k, 0, 20, Cache::Prefetch, vec![]));
    // MME lane has 19 WDs -> Reduction (2 WDs) forces batch 1 at WD 0 with external TPC dep 19!
    nodes.push(a.bf16_reduction(1, 20, 21, vec![19]));
    nodes.push(a.tpc_add2048(&k, 21, 22, Cache::Resident, vec![20]));
    let d = compile_red(&a, &nodes, &k).unwrap();
    assert_eq!(d.counters(), [0, 24]); // static TPC signal after batch 0 for Reduction at batch 1 WD 0!
    assert_eq!(d.increments(), 3); // batch 0 + TPC signal + batch 1
    audit_reduction_pipeline(&d, &nodes);
    worker_trace::check_streams(&d, 26 + 26);

    // 6. Multi-tile Gemm (tile_count = 2) is NEVER absorbed into a pipeline batch!
    let nodes = vec![
        a.bf16_reduction(1, 0, 1, vec![]),
        a.tpc_add2048(&k, 1, 2, Cache::Prefetch, vec![0]),
        a.multi_tile_gemm(0, 3, vec![0]), // 2-tile ordinary Gemm splits!
        a.fp32_reduction(1, 0, 4, vec![2]),
        a.tpc_add4096(&k, 0, 5, Cache::Resident, vec![3]),
    ];
    let d = compile_red(&a, &nodes, &k).unwrap();
    // Batch 0: [0, 1] (1 credit) + multi-tile Gemm: 2 tile credits + Batch 1: [3, 4] (1 credit) = 4 credits!
    assert_eq!(d.increments(), 4);
    assert_eq!(d.dispatch_nodes(0).unwrap(), &[0, 1]);
    assert_eq!(d.dispatch_nodes(1).unwrap(), &[2]);
    assert_eq!(d.dispatch_nodes(2).unwrap(), &[2]);
    assert_eq!(d.dispatch_nodes(3).unwrap(), &[3, 4]);
    audit_reduction_pipeline(&d, &nodes);
}

#[test]
fn compact_mode3_boundaries_and_small_windows_with_packed_reductions() {
    use super::long_runs::{
        assert_same_compact_table, check_marked_and_workers, compact_train, prepare_compact,
        route_writer,
    };
    let a = MixArena::new();
    let k = kernel(&[0; 32]);

    // Build a Compact graph with reductions packed alongside ordinary Gemm/TPC
    // both BEFORE and AFTER a fused TPC route publisher + CompactMme train.
    // Route words: 2 (red0) + 1 (gemm) + 2 (red1) = 5 passthrough WDs,
    // then 8 routed WDs, then 2 (red2) + 1 (gemm) = 3 passthrough WDs.
    let mut nodes = vec![
        a.bf16_reduction(1, 0, 1, vec![]),
        a.tpc_add2048(&k, 1, 2, Cache::Prefetch, vec![0]),
        a.gemm64(0, 3, vec![1]),
        a.fp32_reduction(1, 0, 4, vec![2]),
        // Fused route writer + Compact train (must NOT merge with preceding or following batch!)
        route_writer(8, 5, vec![3]),
        compact_train(8, 5, 10, vec![4]),
        // Following ordinary section with another packed reduction + gemm + tpc
        // (Cache::Prefetch required after switching back from route_writer kernel).
        a.bf16_reduction(1, 0, 5, vec![5]),
        a.tpc_add2048(&k, 5, 6, Cache::Prefetch, vec![6]),
        a.gemm64(0, 7, vec![6]),
    ];
    // Note: compact_train uses `data()` (16..32 MiB) and route_writer uses `data()`,
    // so pass `a.arena` as extra_arena to `prepare_compact`!
    let ctrl = prepare_compact(&nodes, Some(a.arena), Fusion::PipelinedShort, 128).unwrap();
    let cand = prepare_compact(&nodes, Some(a.arena), Fusion::ReductionPipeline, 128).unwrap();
    assert_same_compact_table(&ctrl, &cand);
    assert!(cand.increments() < ctrl.increments());
    // Exact WD totals: 5 + 3 = 8 stock passthrough WDs, 8 compact WDs -> 16 total!
    assert_eq!(cand.stock_mme_wds(), 8);
    assert_eq!(cand.compact_plan().unwrap().passthrough_wds, 8);
    assert_eq!(cand.compact_plan().unwrap().compact_wds, 8);
    assert_eq!(cand.compact_plan().unwrap().total_mme_wds, 16);

    // Check dispatch groupings: no cross-Compact merging!
    let work_groups: Vec<&[usize]> = (0..cand.increments() as usize)
        .filter_map(|i| cand.dispatch_nodes(i))
        .collect();
    assert_eq!(
        work_groups,
        vec![&[0, 1, 2, 3][..], &[4, 5][..], &[6, 7, 8][..]]
    );

    // Small completion window boundaries (depth = 3, 4, 5, 6).
    for depth in [3u32, 4, 5, 6] {
        let w = prepare_compact(&nodes, Some(a.arena), Fusion::ReductionPipeline, depth).unwrap();
        assert_same_compact_table(&ctrl, &w);
        if w.increments() < depth {
            assert!(w.windows.is_empty(), "depth={depth} fits in one window");
        } else {
            let mut prev = 0;
            for win in &w.windows {
                assert!((1..depth).contains(&(win.end - prev)), "depth={depth}");
                prev = win.end;
            }
            let end = w.windows.last().unwrap();
            assert_eq!(end.end, w.increments());
            assert_eq!((end.stock, end.routed), (8, 8));
            assert_eq!(end.counters, w.counters());
        }
        let expected_workers: usize = (0..w.increments() as usize)
            .filter_map(|i| w.dispatch_nodes(i))
            .map(|ids| {
                let has_mme = ids
                    .iter()
                    .any(|&id| !matches!(nodes[id].op, Operation::Tpc(_)));
                let has_tpc = ids
                    .iter()
                    .any(|&id| matches!(nodes[id].op, Operation::Tpc(_)));
                usize::from(has_mme) * 2 + usize::from(has_tpc) * 24
            })
            .sum();
        check_marked_and_workers(&w, expected_workers);
    }

    // Also test a two-train Compact graph that crosses multiple windows at depth = 6.
    let multi_stage = vec![
        a.bf16_reduction(1, 0, 1, vec![]),
        a.tpc_add2048(&k, 1, 2, Cache::Prefetch, vec![0]),
        a.gemm64(0, 3, vec![1]),
        route_writer(8, 3, vec![2]),
        compact_train(8, 3, 10, vec![3]),
        a.fp32_reduction(1, 0, 4, vec![4]),
        a.tpc_add4096(&k, 0, 5, Cache::Prefetch, vec![5]),
        a.bf16_reduction(1, 5, 6, vec![6]),
        route_writer(8, 15, vec![7]),
        compact_train(8, 15, 11, vec![8]),
        a.gemm64(0, 7, vec![9]),
        a.bf16_reduction(1, 0, 8, vec![10]),
    ];
    let ctrl_ms = prepare_compact(&multi_stage, Some(a.arena), Fusion::PipelinedShort, 6).unwrap();
    let cand_ms =
        prepare_compact(&multi_stage, Some(a.arena), Fusion::ReductionPipeline, 6).unwrap();
    assert_same_compact_table(&ctrl_ms, &cand_ms);
    assert!(cand_ms.increments() < ctrl_ms.increments());
    assert!(cand_ms.windows.len() >= 2);
    let end_ms = cand_ms.windows.last().unwrap();
    assert_eq!(end_ms.end, cand_ms.increments());
    assert_eq!((end_ms.stock, end_ms.routed), (10, 16));
    assert_eq!(end_ms.counters, cand_ms.counters());

    // Depth = 2 fails closed (a terminal Compact step needs >= 2 credits, leaving no free CG slot).
    assert!(matches!(
        prepare_compact(&nodes, Some(a.arena), Fusion::ReductionPipeline, 2),
        Err(PacketError::Completion)
    ));
    nodes.clear();
}

#[test]
fn negative_gates_fail_closed() {
    let a = MixArena::new();
    let k = kernel(&[0; 32]);

    // 1. Missing dependency edge from TPC -> Reduction (data hazard).
    let hazard1 = vec![
        a.tpc_add4096(&k, 0, 1, Cache::Prefetch, vec![]),
        a.bf16_reduction(1, 1, 2, vec![]), // reads slot 1 without after=[0]
    ];
    assert!(matches!(
        compile_red(&a, &hazard1, &k),
        Err(PacketError::Address)
    ));

    // 2. Missing dependency edge from Reduction -> TPC (data hazard).
    let hazard2 = vec![
        a.bf16_reduction(1, 0, 1, vec![]),
        a.tpc_add2048(&k, 1, 2, Cache::Prefetch, vec![]), // reads slot 1 without after=[0]
    ];
    assert!(matches!(
        compile_red(&a, &hazard2, &k),
        Err(PacketError::Address)
    ));

    // 3. Conflicting writers (two reductions writing the same output buffer).
    let conflict = vec![
        a.bf16_reduction(1, 0, 1, vec![]),
        a.bf16_reduction(1, 0, 1, vec![0]),
    ];
    assert!(matches!(
        compile_red(&a, &conflict, &k),
        Err(PacketError::Address)
    ));

    // 4. Duplicate predecessor edge on Reduction.
    let dup = vec![
        a.gemm64(0, 1, vec![]),
        a.bf16_reduction(1, 0, 2, vec![0, 0]),
    ];
    assert!(matches!(compile_red(&a, &dup, &k), Err(PacketError::Job)));

    // 5. Short command span fails closed.
    let ok_nodes = vec![
        a.bf16_reduction(1, 0, 1, vec![]),
        a.fp32_reduction(1, 0, 2, vec![0]),
        a.tpc_add2048(&k, 1, 3, Cache::Prefetch, vec![0]),
    ];
    let good = compile_red(&a, &ok_nodes, &k).unwrap();
    let short_cmd = span(0, good.image().0.bytes() - PAGE as u64);
    assert!(matches!(
        Dag::new_reduction_pipeline(&ok_nodes, &[a.arena], short_cmd, &[(code(), &k)], &pool()),
        Err(PacketError::CommandSpace)
    ));

    // 6. TPC partial-round active-box growth still forces a fresh list even around Reduction!
    let tpc_16 = a.tpc_add2048(&k, 1, 2, Cache::Prefetch, vec![0]); // 16 boxes
    let src_24 = a.slot(0).subspan(0, 24 * 256).unwrap();
    let dst_24 = a.slot(3).subspan(0, 24 * 256).unwrap();
    let tpc_24 = Node {
        op: Operation::Tpc(
            k.launch(
                &[a.arena, code()],
                code(),
                &[
                    Tensor::dense(src_24, &[128, 24]).unwrap(),
                    Tensor::dense(dst_24, &[128, 24]).unwrap(),
                ],
                &[0x3f80],
                IndexSpace {
                    base: [0; 5],
                    grid: [1, 24, 1, 1, 1],
                    box_size: [1, 1, 1, 1, 1],
                    first_tpc: 0,
                },
                Cache::Prefetch,
            )
            .unwrap(),
        ),
        after: vec![1],
    };
    let split_nodes = vec![a.bf16_reduction(1, 0, 1, vec![]), tpc_16, tpc_24];
    let d = compile_red(&a, &split_nodes, &k).unwrap();
    assert_eq!(d.increments(), 2);
    assert_eq!(d.dispatch_nodes(0).unwrap(), &[0, 1]);
    assert_eq!(d.dispatch_nodes(1).unwrap(), &[2]);
    audit_reduction_pipeline(&d, &split_nodes);
}

#[test]
fn seeded_mixed_dags_pass_independent_virtual_and_register_replay() {
    let a = MixArena::new();
    let k = kernel(&[0; 32]);
    let mut state = 0x5eed_cafeu32;
    let mut next = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        state >> 16
    };

    for seed in 0..48u32 {
        let mut nodes = Vec::new();
        let mut seen_tpc = false;
        let len = 36usize;
        for i in 0..len {
            let mut after = Vec::new();
            for dep in (0..i).rev() {
                if next() % 11 == 0 {
                    after.push(dep);
                }
            }
            let kind = next() % 5;
            let node = match kind {
                0 => a.bf16_reduction(1 + (seed % 3), 0, i + 1, after),
                1 => a.fp32_reduction(1 + (seed % 3), 0, i + 1, after),
                2 => a.gemm64(0, i + 1, after),
                3 => a.fp32_gemm64(0, i + 1, after),
                _ => {
                    let cache = if seen_tpc {
                        Cache::Resident
                    } else {
                        seen_tpc = true;
                        Cache::Prefetch
                    };
                    a.tpc_add4096(&k, 0, i + 1, cache, after)
                }
            };
            nodes.push(node);
        }
        let d = compile_red(&a, &nodes, &k).unwrap();
        let ctrl = compile_short(&a, &nodes, &k).unwrap();
        assert_eq!(d.stock_mme_wds(), ctrl.stock_mme_wds(), "seed={seed}");
        assert!(d.increments() <= ctrl.increments(), "seed={seed}");
        audit_reduction_pipeline(&d, &nodes);
    }
}
