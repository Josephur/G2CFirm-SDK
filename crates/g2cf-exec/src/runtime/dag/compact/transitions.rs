// SPDX-License-Identifier: MIT OR Apache-2.0
//! Distinct resident run tables with varying stock prefixes and live routes.
use super::*;

const COUNT: usize = 40;
const WIDTH: u32 = 8;
const ROUTE_PITCH: usize = 512;
const F32_BYTES: usize = 24 * 64 * 4;
const F32_PITCH: usize = F32_BYTES + 2 * GUARD;

fn prefix(i: usize) -> usize {
    1 + (i / 2) % 2
}

pub(super) struct Fixture<'a> {
    pub route: (StagedKernel, &'a Authenticated<'a>),
    pub special: (StagedKernel, &'a Authenticated<'a>),
    pub stock_inputs: [ResidentBuffer; 2],
    pub stock_reference: &'a [f32],
    pub projections: [(ShapeSpec, &'a ExactDataset, Span, ResidentBuffer); 2],
}

impl Fixture<'_> {
    pub(super) fn run(&self, session: &mut DagSession) -> Result<()> {
        let free = session.free_command_pages();
        let source = session.alloc_hbm(256)?;
        let routes = session.alloc_compact_routes((COUNT * ROUTE_PITCH) as u64)?;
        let route_words: Vec<_> = (0..64)
            .map(|i| G2cfMmeCompactSlot {
                expert_id: i,
                m_rows: ROWS as u16,
            })
            .collect();
        session.upload(source, &encode_slots(&route_words))?;
        session.upload(routes, &vec![0; COUNT * ROUTE_PITCH])?;

        let pitch = self
            .projections
            .map(|(s, ..)| (WIDTH * ROWS * s.n * 2) as usize + 2 * GUARD);
        let outputs = [
            session.alloc_hbm((COUNT * pitch[0]) as u64)?,
            session.alloc_hbm((COUNT * pitch[1]) as u64)?,
        ];
        // Separate guarded SRAM outputs for both stock projections and
        // the three H6 functions. Reuse the same storage across parities.
        let scratch = session.alloc_sram(((COUNT * 5 + 1) * F32_PITCH) as u64)?;
        let fp = |i: usize, j: usize| {
            scratch.subspan(((5 * i + j) * F32_PITCH + GUARD) as u64, F32_BYTES as u64)
        };
        let [a, b] = self.stock_inputs;
        let stock = |dst: Span| -> Result<Node> {
            Ok(Node {
                op: Operation::Fp32(Fp32Gemm::new(
                    24,
                    64,
                    64,
                    BLayout::Kn,
                    Bf16Matrix::new(a.address(), a.bytes(), 64),
                    Bf16Matrix::new(b.address(), b.bytes(), 64),
                    Fp32Matrix::new(dst.address(), dst.bytes(), 64),
                )?),
                after: vec![],
            })
        };
        let head = session.prepare_grouped(|_| Ok(vec![stock(fp(COUNT, 0)?)?]))?;
        let mut programs = Vec::new();
        for index in 0..2 * COUNT {
            let i = index % COUNT;
            let target = routes.subspan((i * ROUTE_PITCH + 128) as u64, 256)?;
            let program = session.prepare(|binder| {
                let mut nodes = (0..prefix(i))
                    .map(|j| stock(fp(i, j)?))
                    .collect::<Result<Vec<_>>>()?;
                // The prefix lands in the untouched zeros immediately before
                // the aligned TPC output. Publish both eight-word slices together.
                let writer = nodes.len();
                nodes.push(Node {
                    op: Operation::Tpc(binder.tpc_launch(
                        self.route.0,
                        self.route.1,
                        &[
                            Tensor::dense(source.span(), &[64, 1])?,
                            Tensor::dense(target, &[64, 1])?,
                        ],
                        &[index as u32, 127],
                        IndexSpace {
                            base: [0; 5],
                            grid: [1; 5],
                            box_size: [1; 5],
                            first_tpc: 0,
                        },
                        Cache::Prefetch,
                    )?),
                    after: (0..writer).collect(),
                });
                for (j, &(spec, _, input, bank)) in self.projections.iter().enumerate() {
                    if j == 1 {
                        let tensors = [0, 2, 3, 4]
                            .map(|slot| -> Result<_> {
                                Ok(Tensor::dense(fp(i, slot)?, &[64, 24])?)
                            })
                            .into_iter()
                            .collect::<Result<Vec<_>>>()?;
                        let special = binder.tpc_launch(
                            self.special.0,
                            self.special.1,
                            &tensors,
                            &[],
                            IndexSpace {
                                base: [0; 5],
                                grid: [1, 24, 1, 1, 1],
                                box_size: [1; 5],
                                first_tpc: 0,
                            },
                            Cache::Prefetch,
                        )?;
                        nodes.push(Node {
                            op: Operation::Tpc(special),
                            after: vec![0, writer + 1],
                        });
                    }
                    let stride = spec.stride() as u64;
                    let train = binder.compact_train(
                        spec.k,
                        spec.n,
                        ROWS,
                        WIDTH,
                        &[(WIDTH, spec.input)],
                        input.subspan(0, u64::from(WIDTH * ROWS * spec.k * 2))?,
                        bank.subspan(index as u64 * stride, 128 * stride)?,
                        128,
                        stride as u32,
                        outputs[j].subspan(
                            (i * pitch[j] + GUARD) as u64,
                            (pitch[j] - 2 * GUARD) as u64,
                        )?,
                        target.subspan(j as u64 * 32, 32)?,
                    )?;
                    nodes.push(Node {
                        op: Operation::CompactMme(train),
                        after: if j == 0 {
                            vec![writer]
                        } else {
                            vec![writer, nodes.len() - 1]
                        },
                    });
                }
                Ok(nodes)
            })?;
            programs.push(program);
        }
        let mut samples = Measurements::default();
        let fp_ref: Vec<_> = self
            .stock_reference
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        for step in 0..38 {
            let parity = step % 2;
            let mut seq: Vec<_> = programs[parity * COUNT..(parity + 1) * COUNT]
                .iter()
                .collect();
            seq.push(&head);
            for buf in [outputs[0], outputs[1], scratch] {
                session.upload(buf, &vec![POISON; buf.bytes() as usize])?;
            }
            samples.execute(session, &seq, step)?;

            let actual_routes = session.download(routes)?;
            let actual = [session.download(outputs[0])?, session.download(outputs[1])?];
            let sram = session.download(scratch)?;
            check_guarded(&sram[5 * COUNT * F32_PITCH..], &fp_ref, "stock head")?;
            for i in 0..COUNT {
                let index = parity * COUNT + i;
                let mut words = transform_routes(&route_words, index as u32, 127);
                let mut expected = [0; ROUTE_PITCH];
                expected[128..384].copy_from_slice(&encode_slots(&words));
                if actual_routes[i * ROUTE_PITCH..(i + 1) * ROUTE_PITCH] != expected {
                    return Err("published route or passthrough zero changed".into());
                }
                for w in &mut words {
                    w.expert_id += index as u16;
                }
                for (j, &(spec, ds, ..)) in self.projections.iter().enumerate() {
                    let output = ds.expected_c(
                        spec,
                        ROWS,
                        &[(WIDTH, spec.input)],
                        &words[j * WIDTH as usize..(j + 1) * WIDTH as usize],
                    );
                    check_guarded(
                        &actual[j][i * pitch[j]..(i + 1) * pitch[j]],
                        &output,
                        spec.label,
                    )?;
                }
                let buf = |j: usize| &sram[(5 * i + j) * F32_PITCH..(5 * i + j + 1) * F32_PITCH];
                for j in 0..prefix(i) {
                    check_guarded(buf(j), &fp_ref, "stock prefix")?;
                }
                if prefix(i) == 1 && buf(1).iter().any(|&v| v != POISON) {
                    return Err("unused stock output changed".into());
                }
                for (j, f) in [f64::tanh as fn(f64) -> f64, |x| x.sqrt().recip(), f64::sqrt]
                    .into_iter()
                    .enumerate()
                {
                    if resident::check_h6_output(
                        "transition H6",
                        buf(2 + j),
                        self.stock_reference,
                        f,
                    )? > 2
                    {
                        return Err("transition H6 exceeds two ULP".into());
                    }
                }
            }
        }
        for p in programs.into_iter().chain([head]) {
            session.verify_program(&p)?;
            session.release(p)?;
        }
        if session.free_command_pages() != free {
            return Err("transition pages leaked".into());
        }
        samples.report();
        Ok(())
    }
}

#[derive(Default)]
struct Measurements {
    plain: Vec<Duration>,
    drains: [Vec<Duration>; 3],
    phases: Vec<[f64; 8]>,
}

impl Measurements {
    fn execute(
        &mut self,
        session: &mut DagSession,
        seq: &[&PreparedDag],
        step: usize,
    ) -> Result<()> {
        // Balance both input parities across plain and profiled calls.
        // Four warmups, 16 of each arm and finally a trace for each parity.
        let plain = matches!(step % 4, 0 | 3) && step < 36;
        let traced = step >= 36;
        let before = session.completions();
        let mut metrics = [0.; 8];
        let us = |d: Duration| d.as_secs_f64() * 1e6;
        let reports = if plain {
            let t = Instant::now();
            let reports = session.run_sequence(seq)?;
            if step >= 4 {
                self.plain.push(t.elapsed());
            }
            reports
        } else {
            let profile = if traced {
                session.run_sequence_traced(seq)?
            } else {
                session.run_sequence_profiled(seq)?
            };
            metrics[0] = us(profile.wall);
            for run in &profile.runs {
                metrics[1] += us(run.report.submit_to_drain);
                metrics[2] += us(run.host.mme_apply);
                metrics[3] += us(run.host.mme_reset);
                metrics[4] += us(run.host.mme_check);
                metrics[5] += f64::from(!run.host.mme_reset.is_zero());
                metrics[6] += us(run.host.reset_submit_to_drain);
                metrics[7] += us(run.host.preflight + run.host.counters + run.host.clear_readback);
            }
            if traced {
                let ticks = profile
                    .runs
                    .iter()
                    .filter_map(|r| r.device?.gap_ticks)
                    .sum::<u64>();
                println!(
                    "TRANSITIONS traced parity={} gap_us={:.3}",
                    step % 2,
                    ticks as f64 / 50.
                );
            } else if step >= 4 {
                self.phases.push(metrics);
            }
            profile.runs.into_iter().map(|r| r.report).collect()
        };
        let mut credits = 0;
        let mut resets = 0;
        for (i, (r, p)) in reports.iter().zip(seq).enumerate() {
            let (patch, pass, kind) = if i == COUNT {
                (0, 1, 0)
            } else {
                (2 * WIDTH, prefix(i) as u32, prefix(i))
            };
            let extra = r
                .compute_increments
                .checked_sub(p.increments())
                .ok_or("missing transition credit")?;
            if extra > 1
                || (i == COUNT && extra != 0)
                || (r.mme_patched, r.mme_skipped, r.mme_passthrough) != (patch, 0, pass)
                || r.sobs[..2] != p.counters()
            {
                return Err(format!("transition report mismatch at {step}/{i}: {r:?}").into());
            }
            resets += extra;
            credits += u64::from(r.compute_increments);
            if plain && step >= 4 {
                self.drains[kind].push(r.submit_to_drain);
            }
        }
        let tx = u64::from(traced);
        if reports.len() != seq.len()
            || (!plain && metrics[5] != f64::from(resets))
            || session.completions() != [before[0] + credits, before[1] + tx, before[2] + 2 * tx]
        {
            return Err("transition credit mismatch".into());
        }
        Ok(())
    }

    fn report(mut self) {
        let medians: [f64; 8] = std::array::from_fn(|i| {
            self.phases.sort_by(|a, b| a[i].total_cmp(&b[i]));
            let mid = self.phases.len() / 2;
            (self.phases[mid - 1][i] + self.phases[mid][i]) / 2.
        });
        let plain = percentiles(&mut self.plain);
        let drains = self.drains.map(|mut v| percentiles(&mut v).0);
        println!(
            "TRANSITIONS plain wall p50/p95 us {:.3}/{:.3}, drain p50 us [stock, one prefix WD, two prefix WDs]={drains:.3?}",
            plain.0, plain.1
        );
        println!(
            "PASS TRANSITIONS 16 steps x 41 programs p50 us [wall, drain, apply, reset, ARC check, reset count, reset drain, SOB]={medians:.3?}"
        );
    }
}
