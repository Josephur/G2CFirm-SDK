// SPDX-License-Identifier: MIT OR Apache-2.0
//! Consecutive stock TPC launches. Retain all intermediate results and
//! compare against both a CPU reference and the one-WD scheduler.
use super::comparison::Comparison;
use super::*;
use crate::{
    kernel::Kernel,
    packets::dag::Operation,
    tpc::{BF16_ADD, Cache, IndexSpace, Tensor, U32_ROUTE},
};

mod fetch;
pub use fetch::{tpc_coverage_sweep, tpc_fetch_sweep, tpc_packing_sweep, tpc_window_sweep};

const ROWS: u32 = 94;
const BYTES: usize = ROWS as usize * 256;
const GUARD: usize = 4096;
const PITCH: usize = BYTES + 2 * GUARD;
const N: usize = 24;
const GROW_HEIGHTS: [u32; 8] = [4, 12, ROWS, ROWS, 4, ROWS, 8, 4];

fn bits(value: usize) -> u16 {
    ((value as f32).to_bits() >> 16) as u16
}

struct Fixture<'a> {
    kernels: [(StagedKernel, &'a Authenticated<'a>); 2],
    rows: ResidentBuffer,
    alternate: bool,
}

#[derive(Clone, Copy, Debug)]
enum Grid {
    One,
    All,
    Resize,
    Partial,
    Varying,
    Grow,
}

impl Fixture<'_> {
    fn bind(&self, b: &DagBinder<'_>, n: usize) -> Result<Vec<Node>> {
        self.bind_grid(b, n, Grid::All, None)
    }

    fn bind_grid(
        &self,
        b: &DagBinder<'_>,
        n: usize,
        workers: Grid,
        first: Option<(StagedKernel, &Authenticated<'_>)>,
    ) -> Result<Vec<Node>> {
        let mut nodes = Vec::new();
        for i in 0..n {
            let (height, first_tpc) = match workers {
                Grid::One => (ROWS, 0),
                Grid::All => (4, ((24 - i % 24) % 24) as u32),
                // Shrink 24 -> 12 -> 6 -> 1, then grow to a full grid.
                Grid::Resize => ([4, 8, 16, ROWS][i % 4], 0),
                // Partial covers only ranks 0..8, including a short last box.
                Grid::Partial => ([12, ROWS, 12, 12, ROWS, ROWS, 12, ROWS][i % 8], 0),
                Grid::Varying => ([4, 32, 4, ROWS, 8, ROWS, 4, 4][i % 8], 0),
                // Prime all ranks from a different slot. Start the measured
                // window on eight workers, then require 24 after shrinking.
                Grid::Grow => (GROW_HEIGHTS[i % 8], 0),
            };
            let route = self.alternate && i % 2 == 1;
            let subtract = matches!(workers, Grid::Grow) && i % 8 == 0;
            let (code, kernel) = if subtract {
                first.ok_or("missing coverage primer")?
            } else if i == 0 {
                first.unwrap_or(self.kernels[0])
            } else {
                self.kernels[usize::from(route)]
            };
            let tensor = |j: usize| -> Result<Tensor> {
                let span = self
                    .rows
                    .subspan((j * PITCH + GUARD) as u64, BYTES as u64)?;
                Ok(Tensor::dense(span, &[if route { 64 } else { 128 }, ROWS])?)
            };
            // x - (-bias) == x + bias. On a later add, stale code at
            // the same offset in the previous slot would subtract instead.
            let sign = if subtract { 0x8000 } else { 0 };
            let bias = [u32::from(bits(1 + i % 3)) | sign];
            let args = [i as u32 + 7, 0xff >> (i % 3)];
            let t = b.tpc_launch(
                code,
                kernel,
                &[tensor(i + usize::from(!self.alternate))?, tensor(i + 2)?],
                if route { &args } else { &bias },
                IndexSpace {
                    base: [0; 5],
                    grid: [1, ROWS, 1, 1, 1],
                    box_size: [1, height, 1, 1, 1],
                    first_tpc,
                },
                if i == 0 || self.alternate {
                    Cache::Prefetch
                } else {
                    Cache::Resident
                },
            )?;
            nodes.push(Node {
                op: Operation::Tpc(t),
                after: i.checked_sub(1).into_iter().collect(),
            });
        }
        Ok(nodes)
    }

    fn trial(&self, n: usize, seed: usize) -> (Vec<u8>, Vec<u8>) {
        let mut expected = vec![0xa5; self.rows.bytes() as usize];
        let mut values: Vec<_> = (0..BYTES / 2)
            .map(|j| 1 + (seed * 13 + j * 17) % 97)
            .collect();
        let mut routes: Vec<_> = (0..BYTES / 4)
            .map(|j| (((j + seed) % 9) << 16) | ((j * 17 + seed) % 256))
            .collect();
        for (row, buf) in expected.chunks_exact_mut(PITCH).take(n + 2).enumerate() {
            let dst = &mut buf[GUARD..PITCH - GUARD];
            if self.alternate && row % 2 == 1 {
                for (v, word) in routes.iter_mut().zip(dst.chunks_exact_mut(4)) {
                    if row >= 2 {
                        let hi = *v & 0xffff_0000;
                        let id = (*v + row - 2 + 7) & (0xff >> ((row - 2) % 3));
                        *v = if hi == 0 { 0 } else { hi | id };
                    }
                    word.copy_from_slice(&(*v as u32).to_le_bytes());
                }
            } else if row != 0 || self.alternate {
                for (v, word) in values.iter_mut().zip(dst.chunks_exact_mut(2)) {
                    if row >= 2 {
                        *v += 1 + (row - 2) % 3;
                    }
                    word.copy_from_slice(&bits(*v).to_le_bytes());
                }
            }
        }
        let mut input = expected.clone();
        input[2 * PITCH..].fill(0xa5);
        (input, expected)
    }
}

/// Compare repeated and alternating authenticated kernels, one publication
/// per arm, with a short final box and a different first TPC on each WD.
pub fn tpc_train_sweep(add: &Path, route: &Path, reverse: bool) -> Result<()> {
    sweep(add, route, reverse, false)
}

/// Compare the same authenticated kernels against the trained control,
/// preserving the established fully populated rotating grid.
pub fn tpc_fast_sync_sweep(add: &Path, route: &Path, reverse: bool) -> Result<()> {
    sweep(add, route, reverse, true)
}

fn sweep(add: &Path, route: &Path, reverse: bool, fast: bool) -> Result<()> {
    let (a, r) = (fs::read(add)?, fs::read(route)?);
    let add = BF16_ADD.authenticate(Kernel::binary(&a)?)?;
    let route = U32_ROUTE.authenticate(Kernel::binary(&r)?)?;
    let mut s = DagSession::open(DagConfig::default())?;
    let kernels = [
        (s.stage_kernel(&add)?, &add),
        (s.stage_kernel(&route)?, &route),
    ];
    let free = s.free_command_pages();
    let pi = s.compute_pi();
    let bytes = ((N + 2) * PITCH) as u64;
    for alternate in [false, true] {
        let rows = if alternate {
            s.alloc_hbm(bytes)?
        } else {
            s.alloc_sram(bytes)?
        };
        let f = Fixture {
            kernels,
            rows,
            alternate,
        };
        for n in [2usize, 3, 4, 5, 6, 7, 8, 17, N] {
            let bind = |b: &DagBinder<'_>| f.bind(b, n);
            if fast {
                if n == 8 || n == 17 || n == N {
                    println!("TPC alternate={alternate} n={n}");
                    fast_sync::compare_rows(
                        &mut s,
                        rows,
                        PITCH,
                        fast_sync::Benchmark {
                            independent: false,
                            reverse,
                            timed: n == N,
                            workers: n.div_ceil(8) * 24,
                            stock: 0,
                            routed: 0,
                        },
                        bind,
                        |seed| f.trial(n, seed),
                    )?;
                }
                continue;
            }
            let plans = [s.prepare_fused(bind)?, s.prepare_tpc_trains(bind)?];
            let lists = [n, n.div_ceil(8)];
            let widths: Vec<_> = (0..n)
                .step_by(8)
                .map(|i| (n - i).min(8) as u8)
                .filter(|&w| w > 1)
                .collect();
            for (arm, p) in plans.iter().enumerate() {
                let count = lists[arm] as u32;
                if p.tpc_train_lengths() != if arm == 0 { &[][..] } else { &widths }
                    || p.window_increments() != [3 * count - 2]
                    || p.counters() != [0, 24 * (count - 1)]
                {
                    return Err("unexpected TPC train plan".into());
                }
            }
            Comparison {
                labels: ["single", "train"],
                rows,
                pitch: PITCH,
                workers: lists.map(|count| count * 24),
                mme_wds: 0,
                timed: n == N,
                reverse,
            }
            .run(&mut s, &plans, |seed| f.trial(n, seed))?;
            println!(
                "PASS alternate={alternate} n={n} trains={widths:?} CG={:?} pages={:?}",
                plans.each_ref().map(PreparedDag::increments),
                plans.each_ref().map(PreparedDag::command_pages)
            );
            for p in plans {
                s.verify_program(&p)?;
                s.release(p)?;
            }
        }
    }
    let bytes = s.compute_pi().wrapping_sub(pi);
    if u64::from(bytes) <= CCB || s.free_command_pages() != free {
        return Err("TPC train rollover or release failure".into());
    }
    for (code, auth) in kernels {
        s.check_kernel_image(code, &auth.image())?;
    }
    println!("PASS stock TPC lists PI+{bytes}, CG {:?}", s.completions());
    s.close()
}
