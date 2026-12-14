// SPDX-License-Identifier: MIT OR Apache-2.0
//! Compact N=1 BF16 projection. One live FP32 output per row for both
//! engines. Compare an unchanged packed TPC reduction against a stock MME.
use super::*;
use crate::{golden::bf16, runtime::Fp32Binding};
use g2cf_mme_desc::BLayout;
use std::ops::Range;

fn plans() -> impl Iterator<Item = Plan> {
    Plan::supported().filter(|p| p.kernel == Operation::Dot)
}

fn layouts(plan: Plan) -> impl Iterator<Item = Trial> {
    matrix_cases(plan, false).map(|mut t| {
        t.scalar = true;
        if !t.pitched {
            t.rows = 768;
        }
        t
    })
}

struct Comparison {
    plan: Plan,
    rows: u32,
    a: Range<usize>,
    b: Range<usize>,
    c: Range<usize>,
    bytes: usize,
}

fn comparisons() -> impl Iterator<Item = Comparison> {
    [24, 192, 768, 1536].into_iter().flat_map(|rows| {
        plans()
            .filter(move |p| p.unroll == 8 && 2 * p.lanes * (rows + 1) < 4 << 20)
            .map(move |p| Comparison::new(p, rows))
    })
}

impl Comparison {
    fn new(plan: Plan, rows: u32) -> Self {
        let k = plan.lanes as usize;
        let m = rows as usize;
        let a = data::PAD..data::PAD + 2 * m * k;
        let b = a.end + data::PAD..a.end + data::PAD + 2 * k;
        let c = b.end + data::PAD..b.end + data::PAD + 4 * m;
        let bytes = (c.end + data::PAD).next_multiple_of(128);
        Self {
            plan,
            rows,
            a,
            b,
            c,
            bytes,
        }
    }

    fn grid(&self) -> IndexSpace {
        // Disjoint 128-byte output lines at rank boundaries. Small dense
        // products therefore use fewer than 24 active TPC boxes.
        let box_rows = self.rows.div_ceil(24).next_multiple_of(32).min(self.rows);
        IndexSpace {
            base: [0; 5],
            grid: [1, self.rows, 1, 1, 1],
            box_size: [1, box_rows, 1, 1, 1],
            first_tpc: 0,
        }
    }

    fn tensors(&self, pool: Span) -> Result<[Tensor; 3]> {
        pool.subspan(0, self.bytes as u64)?;
        let view = |range: &Range<usize>, dims: &[u32]| -> Result<Tensor> {
            let span = pool.subspan(range.start as u64, range.len() as u64)?;
            Ok(Tensor::dense(span, dims)?)
        };
        let k = self.plan.lanes;
        Ok([
            view(&self.a, &[k, self.rows])?,
            view(&self.b, &[k])?,
            view(&self.c, &[1, self.rows])?,
        ])
    }

    fn mme(&self, tensors: &[Tensor; 3]) -> Result<Work> {
        let k = self.plan.lanes;
        let binding = Fp32Binding {
            dimensions: [self.rows, k, 1],
            b_layout: BLayout::Nk,
            offsets: [0; 3],
            row_strides: [k, k, 1],
        };
        Ok(Work::Fp32(binding.bind(tensors.map(|v| v.buffer))?))
    }

    // Integers in [-16,16] scaled by 1/16 give dyadic products. The
    // largest absolute integer sum is 2048*256 and fits in 24 bits.
    // Consequently no reduction order can change the exact FP32 result.
    fn images(&self) -> (Vec<u8>, Vec<u8>) {
        let mut input = vec![0xa5; self.bytes];
        let mut fill = |range: Range<usize>, seed: u32| -> Vec<i32> {
            input[range]
                .chunks_exact_mut(2)
                .enumerate()
                .map(|(i, dst)| {
                    let q = (data::hash(i as u32 + seed) % 33) as i32 - 16;
                    dst.copy_from_slice(&bf16(q as f32 / 16.0).to_le_bytes());
                    q
                })
                .collect()
        };
        let a = fill(self.a.clone(), 13);
        let b = fill(self.b.clone(), 457);
        let mut expected = input.clone();
        let output = &mut expected[self.c.clone()];
        for (dst, row) in output.chunks_exact_mut(4).zip(a.chunks_exact(b.len())) {
            let q: i32 = row.iter().zip(&b).map(|(x, w)| x * w).sum();
            dst.copy_from_slice(&(q as f32 / 256.0).to_le_bytes());
        }
        for (dst, &want) in input[self.c.clone()].iter_mut().zip(output.iter()) {
            *dst = !want;
        }
        (input, expected)
    }

    fn run(
        &self,
        s: &mut DagSession,
        buffer: ResidentBuffer,
        reverse: bool,
        timed: bool,
    ) -> Result<()> {
        let text = self.plan.emit()?;
        let kernel = self.plan.authenticate_scalar(Kernel::binary(&text)?)?;
        let staged = s.stage_kernel(&kernel)?;
        let tensors = self.tensors(buffer.span())?;
        let (input, expected) = self.images();
        let grid = self.grid();
        let workers = self.rows.div_ceil(grid.box_size[1]);
        for tpc in [reverse, !reverse] {
            let free = s.free_command_pages();
            let graph = s.prepare(|b| {
                let op = if tpc {
                    Work::Tpc(b.tpc_launch(
                        staged,
                        &kernel,
                        &tensors,
                        &[],
                        grid,
                        Cache::Prefetch,
                    )?)
                } else {
                    self.mme(&tensors)?
                };
                Ok(vec![Node { op, after: vec![] }])
            })?;
            s.upload_range(buffer, 0, &input)?;
            let timing = if timed {
                let [median, p95] = measured(s, &graph, !tpc)?;
                format!(" warm={WARM} samples={SAMPLES} median_us={median:.3} p95_us={p95:.3}")
            } else {
                checked_run(s, &graph, !tpc)?;
                String::new()
            };
            let actual = s.download_range(buffer, 0, self.bytes as u64)?;
            if actual.len() != expected.len() {
                return Err("short dot readback".into());
            }
            if let Some(i) = actual.iter().zip(&expected).position(|(a, b)| a != b) {
                return Err(format!(
                    "N=1 m={} k={} tpc={tpc} byte={i} actual={:#04x} expected={:#04x}",
                    self.rows, self.plan.lanes, actual[i], expected[i]
                )
                .into());
            }
            s.release(graph)?;
            if s.free_command_pages() != free {
                return Err("dot command pages leaked".into());
            }
            println!(
                "PASS narrow m={} k={} n=1 input_bytes={} output_bytes={} tpc={tpc} workers={} unroll={} exact guards{timing}",
                self.rows,
                self.plan.lanes,
                self.a.len() + self.b.len(),
                self.c.len(),
                if tpc { workers } else { 0 },
                if tpc { self.plan.unroll } else { 0 },
            );
        }
        Ok(())
    }
}

/// Check the compact descriptors and both equivalent graph constructions.
pub fn audit() -> Result<()> {
    let pool = offline_pools()?[0];
    let code = Arena::hbm(OFFLINE + HBM, KERNEL_BYTES)?.backing();
    let mut count = 0;
    for p in plans() {
        let text = p.emit()?;
        let kernel = p.authenticate_scalar(Kernel::binary(&text)?)?;
        for trial in layouts(p) {
            audit_trial(trial, &kernel)?;
            count += 1;
        }
    }
    let mut pairs = 0;
    for c in comparisons() {
        let text = c.plan.emit()?;
        let kernel = c.plan.authenticate_scalar(Kernel::binary(&text)?)?;
        let t = c.tensors(pool)?;
        let launch = kernel.launch(&[pool, code], code, &t, &[], c.grid(), Cache::Prefetch)?;
        let schedule = |op| [Node { op, after: vec![] }];
        offline_dag(&schedule(c.mme(&t)?), &[pool], &[])?;
        offline_dag(&schedule(Work::Tpc(launch)), &[pool], &[(code, &kernel)])?;
        pairs += 1;
    }
    println!(
        "PASS offline compact dot images={} layouts={count} pairs={pairs}",
        plans().count()
    );
    Ok(())
}

/// Check one 128-element plan and both engines first, or every compact
/// layout with finite and exceptional inputs and all 24 TPC workers.
pub fn qualify(smoke: bool) -> Result<()> {
    let (mut s, pools) = open()?;
    for p in plans().filter(|p| !smoke || p.lanes == 128 && p.unroll == 1) {
        let text = p.emit()?;
        let kernel = p.authenticate_scalar(Kernel::binary(&text)?)?;
        let staged = s.stage_kernel(&kernel)?;
        for t in layouts(p).take(if smoke { 1 } else { 4 }) {
            run_case(&mut s, pools, &kernel, staged, t, false)?;
        }
    }
    if smoke {
        let case = comparisons()
            .find(|c| c.rows == 768 && c.plan.lanes == 128)
            .ok_or("missing small dot control")?;
        case.run(&mut s, pools[0], false, false)?;
    }
    s.close()
}

/// Run both arms with the same dyadic input and four output bytes per row.
pub fn bench(reverse: bool) -> Result<()> {
    let (mut s, pools) = open()?;
    let mut cases = comparisons().collect::<Vec<_>>();
    if reverse {
        cases.reverse();
    }
    for c in cases {
        c.run(&mut s, pools[0], reverse, true)?;
    }
    s.close()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_engines_preflight_with_identical_extents_and_scalar_outputs() {
        audit().unwrap();
        assert_eq!(comparisons().count(), 19);
        for c in comparisons() {
            assert!(c.a.len() + c.b.len() < 4 << 20);
            assert_eq!(c.c.len(), c.rows as usize * 4);
            assert!(c.c.end + data::PAD <= c.bytes);
            let (seed, expected) = c.images();
            assert!(
                seed[c.c.clone()]
                    .iter()
                    .zip(&expected[c.c.clone()])
                    .all(|(&x, &y)| x == !y)
            );
            let bytes = c.b.len();
            for row in [0, c.rows as usize - 1] {
                let start = c.a.start + row * bytes;
                let bits =
                    reference::dot_scalar(c.plan, &seed[start..start + bytes], &seed[c.b.clone()])
                        .unwrap();
                assert_eq!(
                    &expected[c.c.start + 4 * row..c.c.start + 4 * row + 4],
                    &bits.to_le_bytes()
                );
            }
        }
    }

    #[test]
    fn the_full_final_vector_is_inside_the_checked_guard_for_both_placements() {
        let p = plans().next().unwrap();
        let pools = offline_pools().unwrap();
        for trial in layouts(p) {
            let layout = trial.layout(pools).unwrap();
            let index = usize::from(matches!(trial.placement, Placement::Sram));
            let dst = layout.tensors[2].buffer;
            let end = (dst.address() + dst.bytes() - pools[index].address()) as usize;
            let expected = layout.images(Pattern::Finite).unwrap().expected;
            assert!(end + data::PAD <= expected[index].len());
            let mut got = expected[index].clone();
            for i in [end - 1, end, end + 251, end + data::PAD - 1] {
                got[i] ^= 1;
                assert!(
                    layout
                        .compare(index, &got, &expected[index], Pattern::Finite)
                        .is_err()
                );
                got[i] ^= 1;
            }
        }
    }
}
