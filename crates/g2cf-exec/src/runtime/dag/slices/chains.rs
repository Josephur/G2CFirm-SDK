// SPDX-License-Identifier: MIT OR Apache-2.0
//! Same eight independent chains, same checked pages, two publication policies.
use super::*;
use crate::{packets::MmeTpcMme, trace};
use std::time::Instant;

const WARM: usize = 2;
const TIMED: usize = 63;
const WIDTHS: [usize; 4] = [K1, N1, K2, N2];

// Each row has an independent pair of 4 KiB guards, including the two
// intermediate edges. Use one staging transfer per role and trial.
fn stride(width: usize) -> usize {
    2 * (width + GUARD)
}

fn repack(data: &[u8], width: usize) -> Vec<u8> {
    let mut guarded = vec![0xa5; ROWS * stride(width)];
    for (src, dst) in data[GUARD..data.len() - GUARD]
        .chunks_exact(2 * width)
        .zip(guarded.chunks_exact_mut(stride(width)))
    {
        dst[GUARD..GUARD + src.len()].copy_from_slice(src);
    }
    guarded
}

struct Layout {
    rows: [ResidentBuffer; 4],
    first: ResidentBuffer,
    last: ResidentBuffer,
}

impl Layout {
    fn allocate_rows(s: &mut DagSession) -> Result<[ResidentBuffer; 4]> {
        let mut allocate = |width| s.alloc_sram((ROWS * stride(width)) as u64);
        Ok([allocate(K1)?, allocate(N1)?, allocate(K2)?, allocate(N2)?])
    }

    fn bind(
        &self,
        binder: &DagBinder<'_>,
        kernel: &Authenticated<'_>,
        code: StagedKernel,
    ) -> Result<Vec<Node>> {
        let matrix = |s: Span, n: usize| Bf16Matrix::new(s.address(), s.bytes(), n as u32);
        let mut nodes = Vec::with_capacity(ROWS * 3);
        for r in 0..ROWS {
            let row = |i: usize| {
                let width = WIDTHS[i];
                self.rows[i].subspan((r * stride(width) + GUARD) as u64, (2 * width) as u64)
            };
            let [a, x, y, z] = [row(0)?, row(1)?, row(2)?, row(3)?];
            let bank = |b: ResidentBuffer, k: usize, n: usize| -> Result<_> {
                let bytes = k * n * 2;
                Ok(matrix(
                    b.subspan((GUARD + r * bytes) as u64, bytes as u64)?,
                    n,
                ))
            };
            let first = Gemm::bf16(
                1,
                K1 as u32,
                N1 as u32,
                matrix(a, K1),
                bank(self.first, K1, N1)?,
                matrix(x, N1),
            )?;
            let last = Gemm::bf16(
                1,
                K2 as u32,
                N2 as u32,
                matrix(y, K2),
                bank(self.last, K2, N2)?,
                matrix(z, N2),
            )?;
            let chunks = (K2 / 128) as u32;
            let tpc = binder.tpc_launch(
                code,
                kernel,
                &[
                    Tensor::dense(x, &[128, chunks, 2, 1])?,
                    Tensor::dense(y, &[128, chunks, 1])?,
                ],
                &[BIAS_BF16],
                IndexSpace {
                    base: [0; 5],
                    grid: [1, chunks, 1, 1, 1],
                    box_size: [1; 5],
                    first_tpc: 0,
                },
                if r == 0 {
                    Cache::Prefetch
                } else {
                    Cache::Resident
                },
            )?;
            let i = nodes.len();
            nodes.extend([
                Node {
                    op: Operation::Gemm(first),
                    after: vec![],
                },
                Node {
                    op: Operation::Tpc(tpc),
                    after: vec![i],
                },
                Node {
                    op: Operation::Gemm(last),
                    after: vec![i + 1],
                },
            ]);
        }
        Ok(nodes)
    }

    fn prepare(
        &self,
        session: &mut DagSession,
        kernel: &Authenticated<'_>,
        code: StagedKernel,
    ) -> Result<(PreparedDag, Vec<MmeTpcMme>)> {
        let mut nodes = Vec::new();
        let batch = session.prepare_chains(|b| {
            nodes = self.bind(b, kernel, code)?;
            self.bind(b, kernel, code)
        })?;
        if batch.window_increments() != [ROWS as u32]
            || batch.command_pages() != ROWS * 2
            || batch.counters() != [0; 2]
        {
            return Err("unexpected chain batch footprint".into());
        }
        let commands = batch.command_span();
        let mut owned = self.rows.map(ResidentBuffer::span).to_vec();
        owned.extend([self.first.span(), self.last.span(), code.span(), commands]);
        // Rebuild all three descriptors for the single-chain control.
        // Its image must match the uploaded group byte for byte.
        let mut control = Vec::new();
        for (i, triple) in nodes.chunks_exact(3).enumerate() {
            let (Operation::Gemm(a), Operation::Tpc(t), Operation::Gemm(b)) =
                (&triple[0].op, &triple[1].op, &triple[2].op)
            else {
                return Err("bad ordered chain".into());
            };
            let len = MmeTpcMme::COMMAND_BYTES;
            let span = commands.subspan(i as u64 * len, len)?;
            control.push(MmeTpcMme::new(&owned, span, a, t, b)?);
        }
        Ok((batch, control))
    }

    fn reset(&self, s: &mut DagSession, expected: &[Vec<u8>; 4]) -> Result<()> {
        s.upload(self.rows[0], &expected[0])?;
        for row in &self.rows[1..] {
            s.upload(*row, &vec![0xa5; row.bytes() as usize])?;
        }
        Ok(())
    }

    fn check(&self, s: &mut DagSession, expected: &[Vec<u8>; 4]) -> Result<()> {
        for (i, (&row, want)) in self.rows.iter().zip(expected).enumerate() {
            let got = s.download(row)?;
            if got != *want {
                let offset = got.iter().zip(want).position(|(x, y)| x != y);
                return Err(format!("chain tensor {i} differs at byte {offset:?}").into());
            }
        }
        Ok(())
    }

    // Use all SO sets in one CCB, sharing only the two read-only banks.
    fn full_capacity(
        &self,
        s: &mut DagSession,
        banks: &Banks,
        code: StagedKernel,
        kernel: &Authenticated<'_>,
    ) -> Result<()> {
        let other = Self {
            rows: Self::allocate_rows(s)?,
            ..*self
        };
        let want = expected(&banks.reference(WARM + TIMED + 1));
        let next = expected(&banks.reference(WARM + TIMED + 2));
        self.reset(s, &want)?;
        other.reset(s, &next)?;
        let batch = s.prepare_chains(|b| {
            let mut nodes = self.bind(b, kernel, code)?;
            let mut more = other.bind(b, kernel, code)?;
            for n in &mut more {
                for dep in &mut n.after {
                    *dep += nodes.len();
                }
            }
            nodes.extend(more);
            Ok(nodes)
        })?;
        if batch.window_increments() != [Dag::MAX_CHAINS as u32] {
            return Err("expected one full SO set window".into());
        }
        check_batch(&s.run(&batch)?, Dag::MAX_CHAINS)?;
        self.check(s, &want)?;
        other.check(s, &next)?;
        s.verify_program(&batch)?;
        s.release(batch)
    }
}

fn expected(t: &TrialBuffers) -> [Vec<u8>; 4] {
    [
        repack(&t.a, K1),
        repack(&t.mid1_expected, N1),
        repack(&t.mid2_expected, K2),
        repack(&t.out_expected, N2),
    ]
}

fn check_batch(r: &RunReport, count: usize) -> Result<()> {
    if r.compute_increments != count as u32
        || r.mme_passthrough != 2 * count as u32
        || r.sobs != [0; 8]
        || r.mme_patched != 0
        || r.mme_skipped != 0
    {
        return Err("unexpected chain progress".into());
    }
    Ok(())
}

/// Matched single-chain versus batched publications. Reverse both placement
/// and trial order on the second lease. All host samples are uninstrumented.
pub fn chain_sweep(path: &Path, reverse: bool) -> Result<()> {
    with_pair(path, |kernel| {
        let banks = Banks::new();
        let mut s = DagSession::open(DagConfig {
            hbm_bytes: HBM_POOL,
            ..Default::default()
        })?;
        let code = s.stage_kernel(kernel)?;
        let rows = Layout::allocate_rows(&mut s)?;
        let first_bytes = banks.b1_bytes.len() as u64;
        let last = s.alloc_hbm(banks.b2_bytes.len() as u64)?;
        let mut placements = [
            ("SRAM", s.alloc_sram(first_bytes)?),
            ("HBM", s.alloc_hbm(first_bytes)?),
        ];
        if reverse {
            placements.reverse();
        }
        for (label, first) in placements {
            let layout = Layout { rows, first, last };
            let before = s.completions();
            let pi = s.compute_pi();
            s.upload(first, &banks.b1_bytes)?;
            s.upload(last, &banks.b2_bytes)?;
            let verify_banks = |s: &mut DagSession| -> Result<()> {
                if s.download(first)? != banks.b1_bytes || s.download(last)? != banks.b2_bytes {
                    return Err("chain weight bank or guard mismatch".into());
                }
                Ok(())
            };
            verify_banks(&mut s)?;
            let (batch, control) = layout.prepare(&mut s, kernel, code)?;
            let mut wall = [Vec::new(), Vec::new()];
            let mut submit = [Vec::new(), Vec::new()];
            let mut wins = 0;
            let mut wraps = [0; 2];
            for i in 0..WARM + TIMED {
                let want = expected(&banks.reference(i));
                let first_batch = (i % 2 == 1) ^ reverse;
                for grouped in [first_batch, !first_batch] {
                    layout.reset(&mut s, &want)?;
                    let start = s.completions();
                    let at = s.compute_pi();
                    let (elapsed, drained) = if grouped {
                        let t = Instant::now();
                        let report = s.run(&batch)?;
                        let elapsed = t.elapsed();
                        check_batch(&report, ROWS)?;
                        (elapsed, report.submit_to_drain)
                    } else {
                        s.ordered_control(&batch, &control)?
                    };
                    if delta(s.completions(), start) != [ROWS as u64, 0, 0] {
                        return Err("chain trial completion counts changed".into());
                    }
                    let arm = usize::from(grouped);
                    if at / CCB as u32 != s.compute_pi() / CCB as u32 {
                        wraps[arm] += 1;
                    }
                    if i >= WARM {
                        wall[arm].push(elapsed);
                        submit[arm].push(drained);
                    }
                    layout.check(&mut s, &want)?;
                    if i == 0 {
                        verify_banks(&mut s)?;
                    }
                }
                if i >= WARM && wall[1].last() < wall[0].last() {
                    wins += 1;
                }
            }
            // Run both trace encoders separately so their packets, staging
            // transfers and extra clock reads never enter the comparison.
            let want = expected(&banks.reference(WARM + TIMED));
            layout.reset(&mut s, &want)?;
            let traced = s.run_sequence_traced(&[&batch])?;
            check_batch(&traced.runs[0].report, ROWS)?;
            let ticks = traced.runs[0]
                .device
                .ok_or("missing chain markers")?
                .span_ticks;
            layout.check(&mut s, &want)?;
            layout.reset(&mut s, &want)?;
            let queues = s.run_sequence_queues(&[&batch])?;
            check_batch(&queues.profile.runs[0].report, ROWS)?;
            if queues.workers.len() != ROWS * 26 {
                return Err("incomplete chain queue trace".into());
            }
            layout.check(&mut s, &want)?;
            layout.full_capacity(&mut s, &banks, code, kernel)?;
            verify_banks(&mut s)?;
            s.verify_program(&batch)?;
            s.check_kernel_image(code, &kernel.image())?;
            s.release(batch)?;
            let counts = delta(s.completions(), before);
            let advance = s.compute_pi().wrapping_sub(pi);
            let count = |bytes| first_bytes.div_ceil(bytes) + last.bytes().div_ceil(bytes);
            let (bank_copies, bank_reads) = (
                count(DagSession::UPLOAD_PIECE_BYTES),
                count(DagSession::READ_PIECE_BYTES),
            );
            let executions = 2 * (WARM + TIMED + 1) as u64;
            // Four rows per trial, one program, two trace images (read back
            // before and after), four bank checks and two final image checks.
            // The full-capacity control adds two sets of rows, a command
            // upload and its two readbacks.
            let expected = [
                ROWS as u64 * executions + Dag::MAX_CHAINS as u64,
                4 * executions + bank_copies + 3 + 9,
                4 * executions + 4 * bank_reads + 7 + 10,
            ];
            if counts != expected || u64::from(advance) <= CCB {
                return Err(format!(
                    "unexpected chain counts {counts:?} vs {expected:?}, PI+{advance}"
                )
                .into());
            }
            for ((arm, w), t) in ["ordered", "batch"].into_iter().zip(wall).zip(submit) {
                compute::report_distribution(&format!("{label} {arm} host"), w);
                compute::report_distribution(&format!("{label} {arm} summed submit-to-drain"), t);
            }
            println!(
                "PASS {label} {wins}/{TIMED} batch wins, {} exact BF16 per trial + guards, PI+{advance} wraps {wraps:?}, CG {counts:?}, separate rank-zero {:?} / queue span {:?}",
                ROWS * (N1 + K2 + N2),
                trace::duration(ticks, 50_000_000).unwrap(),
                trace::duration(queues.coverage.span_ticks, 50_000_000).unwrap()
            );
        }
        println!("PASS all chain trials, cumulative {:?}", s.completions());
        s.close()
    })
}
