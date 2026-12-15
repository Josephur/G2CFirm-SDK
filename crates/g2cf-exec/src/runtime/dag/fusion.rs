// SPDX-License-Identifier: MIT OR Apache-2.0
//! Cross-chain data dependencies. Each matrix rotates the input by one
//! column, so every store has a different, independently predictable value.
mod adjacent;
pub use adjacent::adjacent_sweep;
pub(super) mod branches;
pub use branches::branch_sweep;
mod independent;
mod long_runs;
mod matrices;
mod pipeline;
mod reduction_pipeline;
mod short_programs;
pub use long_runs::long_run_sweep;
pub use matrices::matrix_run_sweep;
pub use pipeline::{long_pipeline_sweep, pipeline_sweep};
pub use reduction_pipeline::reduction_pipeline_sweep;
pub use short_programs::short_program_sweep;
mod planning;
mod wide;
pub use independent::{fast_sync_sweep, independent_sweep};
pub(super) use planning::Matchup;
pub use planning::{planned_sweep, planned_sync_sweep};
pub use wide::wide_pair_sweep;

use super::comparison::Comparison;
use super::*;
use crate::{
    kernel::Kernel,
    packets::dag::Operation,
    tpc::{BF16_ADD, Cache, IndexSpace, Tensor},
};
use g2cf_mme_desc::{Gemm, Input};

const COLS: usize = 512;
const WORDS: usize = 8 * COLS;
const GUARD: usize = 4096;
const PITCH: usize = 2 * (GUARD + WORDS);
const N: usize = Dag::MAX_CHAINS + 1;

fn bits(i: usize) -> u16 {
    ((i as f32).to_bits() >> 16) as u16
}

struct Fixture<'a> {
    kernel: &'a Authenticated<'a>,
    code: StagedKernel,
    matrix: ResidentBuffer,
    rows: ResidentBuffer,
}

impl Fixture<'_> {
    fn row(&self, i: usize) -> Result<crate::arena::Span> {
        Ok(self
            .rows
            .subspan((i * PITCH + GUARD) as u64, (2 * WORDS) as u64)?)
    }

    fn add(
        &self,
        b: &DagBinder<'_>,
        src: usize,
        dst: usize,
        bias: usize,
        first: bool,
    ) -> Result<Operation> {
        Ok(Operation::Tpc(b.tpc_launch(
            self.code,
            self.kernel,
            &[
                Tensor::dense(self.row(src)?, &[128, 32])?,
                Tensor::dense(self.row(dst)?, &[128, 32])?,
            ],
            &[u32::from(bits(bias))],
            IndexSpace {
                base: [0; 5],
                grid: [1, 32, 1, 1, 1],
                box_size: [1, 2, 1, 1, 1],
                first_tpc: 0,
            },
            if first {
                Cache::Prefetch
            } else {
                Cache::Resident
            },
        )?))
    }

    fn product(&self, src: usize, dst: usize) -> Result<Operation> {
        Ok(Operation::Gemm(Gemm::contiguous(
            8,
            512,
            512,
            Input::Bf16,
            self.row(src)?.address(),
            self.matrix.address(),
            self.row(dst)?.address(),
        )?))
    }

    fn bind(&self, b: &DagBinder<'_>, n: usize) -> Result<Vec<Node>> {
        let mut nodes = Vec::new();
        for i in 0..3 * n {
            let op = if i % 3 == 1 {
                self.add(b, i, i + 1, 1 + (i / 3) % 3, i == 1)?
            } else {
                self.product(i, i + 1)?
            };
            nodes.push(Node {
                op,
                after: i.checked_sub(1).into_iter().collect(),
            });
        }
        Ok(nodes)
    }

    fn trial(&self, n: usize, seed: usize) -> (Vec<u8>, Vec<u8>) {
        let mut reference = vec![0xa5; self.rows.bytes() as usize];
        let mut bias = 0;
        let mut shift = 0;
        for (i, row) in reference
            .chunks_exact_mut(PITCH)
            .take(3 * n + 1)
            .enumerate()
        {
            if i % 3 == 2 {
                bias += 1 + (i / 3) % 3;
            } else if i != 0 {
                shift += 1;
            }
            for (j, v) in row[GUARD..PITCH - GUARD].chunks_exact_mut(2).enumerate() {
                let col = (j + shift) % COLS;
                let input = 1 + (seed * 7 + j / COLS * 13 + col * 31) % 97;
                v.copy_from_slice(&bits(input + bias).to_le_bytes());
            }
        }
        let mut poisoned = reference.clone();
        poisoned[PITCH..].fill(0xa5);
        (poisoned, reference)
    }
}

/// Compare two single-publication plans on the same guarded SRAM views.
pub fn fusion_sweep(path: &Path, reverse: bool) -> Result<()> {
    sweep(path, DagConfig::default(), 3 * N + 1, |s, f| {
        for n in [1, 2, N] {
            let bind = |b: &DagBinder<'_>| f.bind(b, n);
            let plans = [s.prepare_grouped(bind)?, s.prepare_fused(bind)?];
            for (i, p) in plans.iter().enumerate() {
                if p.fused_chains() != i * n
                    || p.window_increments() != [((7 - 5 * i) * n - 1) as u32]
                {
                    return Err("unexpected stock fusion plan".into());
                }
            }
            Comparison {
                labels: ["grouped", "fused"],
                rows: f.rows,
                pitch: PITCH,
                workers: [28 * n, 26 * n],
                mme_wds: 2 * n as u32,
                timed: n == N,
                reverse,
            }
            .run(s, &plans, |step| f.trial(n, step))?;
            for p in plans {
                println!(
                    "PASS n={n} fused={} CG={} SOB={:?} pages={}",
                    p.fused_chains(),
                    p.increments(),
                    p.counters(),
                    p.command_pages()
                );
                s.verify_program(&p)?;
                s.release(p)?;
            }
        }
        Ok(())
    })
}

fn sweep(
    path: &Path,
    config: DagConfig,
    rows: usize,
    run: impl FnOnce(&mut DagSession, &Fixture<'_>) -> Result<()>,
) -> Result<()> {
    let text = fs::read(path)?;
    let kernel = BF16_ADD.authenticate(Kernel::binary(&text)?)?;
    let mut s = DagSession::open(config)?;
    let f = Fixture {
        kernel: &kernel,
        code: s.stage_kernel(&kernel)?,
        matrix: s.alloc_hbm((2 * COLS * COLS) as u64)?,
        rows: s.alloc_sram((rows * PITCH) as u64)?,
    };
    let mut bank = vec![0; f.matrix.bytes() as usize];
    for c in 0..COLS {
        let i = ((c + 1) % COLS * COLS + c) * 2;
        bank[i..i + 2].copy_from_slice(&bits(1).to_le_bytes());
    }
    s.upload(f.matrix, &bank)?;
    if s.download(f.matrix)? != bank {
        return Err("rotation matrix upload mismatch".into());
    }
    let free = s.free_command_pages();
    let pi = s.compute_pi();
    run(&mut s, &f)?;
    let bytes = s.compute_pi().wrapping_sub(pi);
    if u64::from(bytes) <= CCB || s.free_command_pages() != free || s.download(f.matrix)? != bank {
        return Err("fusion rollover or readback failure".into());
    }
    s.check_kernel_image(f.code, &kernel.image())?;
    println!("PASS stock fusion PI+{bytes}, CG {:?}", s.completions());
    s.close()
}
