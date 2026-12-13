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

const ROWS: u32 = 94;
const BYTES: usize = ROWS as usize * 256;
const GUARD: usize = 4096;
const PITCH: usize = BYTES + 2 * GUARD;
const N: usize = 24;

fn bits(value: usize) -> u16 {
    ((value as f32).to_bits() >> 16) as u16
}

struct Fixture<'a> {
    kernels: [(StagedKernel, &'a Authenticated<'a>); 2],
    rows: ResidentBuffer,
    alternate: bool,
}

impl Fixture<'_> {
    fn bind(&self, b: &DagBinder<'_>, n: usize) -> Result<Vec<Node>> {
        let mut nodes = Vec::new();
        for i in 0..n {
            let route = self.alternate && i % 2 == 1;
            let (code, kernel) = self.kernels[usize::from(route)];
            let tensor = |j: usize| -> Result<Tensor> {
                let span = self
                    .rows
                    .subspan((j * PITCH + GUARD) as u64, BYTES as u64)?;
                Ok(Tensor::dense(span, &[if route { 64 } else { 128 }, ROWS])?)
            };
            let bias = [u32::from(bits(1 + i % 3))];
            let args = [i as u32 + 7, 0xff >> (i % 3)];
            let t = b.tpc_launch(
                code,
                kernel,
                &[tensor(i + usize::from(!self.alternate))?, tensor(i + 2)?],
                if route { &args } else { &bias },
                IndexSpace {
                    base: [0; 5],
                    grid: [1, ROWS, 1, 1, 1],
                    box_size: [1, 4, 1, 1, 1],
                    first_tpc: ((24 - i % 24) % 24) as u32,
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
