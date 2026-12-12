// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pair an unchanged mixed graph with two signal policies on one owner.
use super::*;
use g2cf_mme_desc::PairedReduction;

const PREFIX: usize = 16;
const F32_BYTES: usize = 24 * 64 * 4;
const PITCH: usize = 2 * GUARD + F32_BYTES;
const FIRST: ShapeSpec = ShapeSpec {
    label: "first train",
    k: 2048,
    n: 1024,
    input: Input::Bf16,
};
const SECOND: ShapeSpec = ShapeSpec {
    label: "second train",
    ..SHAPE
};

struct Projection {
    spec: ShapeSpec,
    data: ExactDataset,
    a: ResidentBuffer,
    b: ResidentBuffer,
    c: ResidentBuffer,
}

fn body(buf: ResidentBuffer) -> Result<Span> {
    Ok(buf.subspan(GUARD as u64, buf.bytes() - 2 * GUARD as u64)?)
}

impl Projection {
    fn new(s: &mut DagSession, spec: ShapeSpec) -> Result<Self> {
        let data = build_dataset(spec);
        let a = s.alloc_sram(u64::from(8 * spec.k * 2))?;
        s.upload(a, &data.build_a(spec, 8, 1))?;
        let b = s.alloc_hbm(16 * spec.stride() as u64)?;
        data.upload_bank(s, b, spec, 16)?;
        let c = s.alloc_sram(u64::from(8 * spec.n * 2) + 2 * GUARD as u64)?;
        Ok(Self {
            spec,
            data,
            a,
            b,
            c,
        })
    }
    fn train(&self, binder: &DagBinder<'_>, routes: Span) -> Result<Operation> {
        Ok(Operation::CompactMme(binder.compact_train(
            self.spec.k,
            self.spec.n,
            1,
            8,
            &[(8, self.spec.input)],
            self.a.span(),
            self.b.span(),
            16,
            self.spec.stride() as u32,
            body(self.c)?,
            routes,
        )?))
    }
    fn check(&self, s: &mut DagSession, routes: &[G2cfMmeCompactSlot]) -> Result<Vec<u8>> {
        let expected = self
            .data
            .expected_c(self.spec, 1, &[(8, self.spec.input)], routes);
        check_guarded(&s.download(self.c)?, &expected, self.spec.label)?;
        Ok(expected)
    }
}

/// Compare physical work and host phases, checking every result on every call.
pub fn grouped_sweep(path: &Path, special: &Path, h6: &Path) -> Result<()> {
    let raw = fs::read(path)?;
    let kernel = SPEC.authenticate_u32_slice(Kernel::binary(&raw)?, SLICE)?;
    let special = fs::read(special)?;
    let auth = compute::special::authenticate_special(&special)?;
    let raw_h6 = fs::read(h6)?;
    let coeff = Coefficients::verify(H6_VERSION, &raw_h6)?;
    let mut s = DagSession::open_compact_mme(DagConfig {
        hbm_bytes: 160 << 20,
        shared_bytes: 4 << 20,
    })?;
    s.install_h6(&coeff)?;
    let special = s.stage_kernel(&auth)?;
    let w = Writer {
        kernel: &kernel,
        code: s.stage_kernel(&kernel)?,
        source: s.alloc_hbm(256)?,
        routes: s.alloc_compact_routes(BYTES as u64)?,
    };
    let free = s.free_command_pages();
    check_offsets(&mut s, &w)?;
    let (av, bv, x) = resident::mix_inputs();
    let a = s.alloc_hbm(av.len() as u64)?;
    let b = s.alloc_hbm(bv.len() as u64)?;
    s.upload(a, &av)?;
    s.upload(b, &bv)?;
    let scratch = s.alloc_sram(((PREFIX + 6) * PITCH) as u64)?;
    let fp = |i: usize| scratch.subspan((i * PITCH + GUARD) as u64, F32_BYTES as u64);
    let first = Projection::new(&mut s, FIRST)?;
    let second = Projection::new(&mut s, SECOND)?;
    // Reduce the first two rows of the second train with two stacked identities.
    let mut identity = vec![0u8; 4096 * 2048 * 2];
    for i in 0..4096 {
        let off = (i * 2048 + i % 2048) * 2;
        identity[off..off + 2].copy_from_slice(&bf16_exact_i32(1));
    }
    let weights = s.alloc_hbm(identity.len() as u64)?;
    s.upload(weights, &identity)?;
    let result = s.alloc_sram((2 * GUARD + ROW_BYTES) as u64)?;
    let reduction = PairedReduction::bf16(Gemm::contiguous(
        1,
        4096,
        2048,
        Input::Bf16,
        body(second.c)?.address(),
        weights.address(),
        body(result)?.address(),
    )?)
    .ok_or("pair geometry")?;
    let mut routes = vec![POISON; BYTES];
    let start = GUARD + 4 * (9 + PREFIX);
    routes[start - 4 * PREFIX..start + 64 + 8].fill(0);
    s.upload(w.routes, &routes)?;
    let target = w.routes.subspan(start as u64, 64)?;
    let bind = |binder: &DagBinder<'_>| -> Result<Vec<Node>> {
        let mut nodes = Vec::new();
        for i in 0..PREFIX {
            nodes.push(Node {
                op: Operation::Fp32(Fp32Gemm::new(
                    24,
                    64,
                    64,
                    BLayout::Kn,
                    Bf16Matrix::new(a.address(), a.bytes(), 64),
                    Bf16Matrix::new(b.address(), b.bytes(), 64),
                    Fp32Matrix::new(fp(i)?.address(), F32_BYTES as u64, 64),
                )?),
                after: vec![],
            });
        }
        nodes.push(Node {
            op: w.publish(binder, target, 3)?,
            after: (0..PREFIX).collect(),
        });
        nodes.push(Node {
            op: first.train(binder, target.subspan(0, 32)?)?,
            after: vec![PREFIX],
        });
        for j in 0..2 {
            let base = PREFIX + 3 * j;
            let tensor = |i| -> Result<Tensor> { Ok(Tensor::dense(fp(i)?, &[64, 24])?) };
            let t = binder.tpc_launch(
                special,
                &auth,
                &[
                    tensor(j)?,
                    tensor(base)?,
                    tensor(base + 1)?,
                    tensor(base + 2)?,
                ],
                &[],
                IndexSpace {
                    grid: [1, 24, 1, 1, 1],
                    ..POINT
                },
                Cache::Prefetch,
            )?;
            nodes.push(Node {
                op: Operation::Tpc(t),
                after: vec![j, PREFIX + 1],
            });
        }
        nodes.push(Node {
            op: second.train(binder, target.subspan(32, 32)?)?,
            after: vec![PREFIX, PREFIX + 2, PREFIX + 3],
        });
        nodes.push(Node {
            op: Operation::Reduction(reduction),
            after: vec![PREFIX + 4],
        });
        Ok(nodes)
    };
    let plans = [s.prepare(bind)?, s.prepare_grouped(bind)?];
    if plans.each_ref().map(PreparedDag::increments) != [46, 30]
        || plans.each_ref().map(PreparedDag::counters) != [[38, 72], [8, 48]]
    {
        return Err("unexpected mixed signal schedule".into());
    }
    let stock: Vec<_> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut samples = [Metrics::default(), Metrics::default()];
    let pi = s.compute_pi();
    for step in 0..52 {
        // Switch tables on every call. Both arms see every permutation
        // equally often in the timed set and none repeats its predecessor.
        for arm in 0..2 {
            let input = source(step + 8 * arm as u32);
            s.upload(w.source, &encode_slots(&input))?;
            for buf in [scratch, first.c, second.c, result] {
                s.upload(buf, &vec![POISON; buf.bytes() as usize])?;
            }
            samples[arm].run(&mut s, &plans[arm], step)?;
            let words = transform_routes(&input[..16], 3, 15);
            routes[start..start + 64].copy_from_slice(&encode_slots(&words));
            if s.download(w.routes)? != routes || s.download(w.source)? != encode_slots(&input) {
                return Err("route data or guard changed".into());
            }
            let actual = s.download(scratch)?;
            let part = |i: usize| &actual[i * PITCH..(i + 1) * PITCH];
            for i in 0..PREFIX {
                check_guarded(part(i), &stock, "stock projection")?;
            }
            for j in 0..6 {
                let f: [fn(f64) -> f64; 3] = [f64::tanh, |v| v.sqrt().recip(), f64::sqrt];
                if resident::check_h6_output("activation", part(PREFIX + j), &x, f[j % 3])? > 2 {
                    return Err("activation exceeds two ULP".into());
                }
            }
            first.check(&mut s, &words[..8])?;
            let expected = second.check(&mut s, &words[8..])?;
            let (left, right) = expected.split_at(ROW_BYTES);
            let bf = |w: &[u8]| f32::from_le_bytes([0, 0, w[0], w[1]]) as i32;
            let sum: Vec<_> = left
                .chunks_exact(2)
                .zip(right.chunks_exact(2))
                .flat_map(|(a, b)| bf16_exact_i32(bf(a) + bf(b)))
                .collect();
            check_guarded(&s.download(result)?, &sum, "paired reduction")?;
        }
    }
    let bytes = s.compute_pi().wrapping_sub(pi);
    if u64::from(bytes) < 2 * CCB {
        return Err("insufficient ring rollover".into());
    }
    for (arm, p) in plans.into_iter().enumerate() {
        samples[arm].report(arm, &p);
        s.verify_program(&p)?;
        s.release(p)?;
    }
    s.restore_mme_passthrough()?;
    if s.free_command_pages() != free
        || s.mme_counters()?
            .ok_or("missing MME")?
            .iter()
            .any(|c| c.mode != 0 || c.flags != 0 || c.fault_code != 0)
    {
        return Err("grouped cleanup failed".into());
    }
    println!("PASS mixed grouping CCB bytes={bytes}");
    s.close()
}

#[derive(Default)]
struct Metrics {
    phases: Vec<[Duration; 6]>,
    ticks: Vec<u64>,
}

impl Metrics {
    fn run(&mut self, s: &mut DagSession, p: &PreparedDag, step: u32) -> Result<()> {
        let before = s.completions();
        let traced = step >= 36;
        let profile = if traced {
            s.run_sequence_traced(&[p])?
        } else {
            s.run_sequence_profiled(&[p])?
        };
        let run = &profile.runs[0];
        let r = run.report;
        let tx = u64::from(traced);
        if (r.mme_patched, r.mme_skipped, r.mme_passthrough) != (16, 0, PREFIX as u32 + 2)
            || r.sobs[..2] != p.counters()
            || r.compute_increments != p.increments()
            || s.completions()
                != [
                    before[0] + u64::from(r.compute_increments),
                    before[1] + tx,
                    before[2] + 2 * tx,
                ]
        {
            return Err(format!("grouping counter mismatch {r:?}").into());
        }
        if traced {
            self.ticks
                .push(run.device.ok_or("missing device markers")?.span_ticks);
        } else if step >= 4 {
            self.phases.push([
                profile.wall,
                r.submit_to_drain,
                run.host.mme_setup,
                run.host.mme_apply,
                run.host.mme_reset,
                run.host.mme_check,
            ]);
        }
        Ok(())
    }
    fn report(&mut self, arm: usize, p: &PreparedDag) {
        let medians: [f64; 6] = std::array::from_fn(|i| {
            percentiles(&mut self.phases.iter().map(|r| r[i]).collect::<Vec<_>>()).0
        });
        self.ticks.sort_unstable();
        let mid = self.ticks.len() / 2;
        let span = (self.ticks[mid] + self.ticks[mid - 1]) as f64 / 100.;
        println!(
            "GROUPED arm={arm} credits={} SOB={:?} marker_us={span:.3} host p50 us [wall,drain,setup,apply,reset,check]={medians:.3?}",
            p.increments(),
            p.counters()
        );
    }
}
