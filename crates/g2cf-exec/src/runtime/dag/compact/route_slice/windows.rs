// SPDX-License-Identifier: MIT OR Apache-2.0
//! Mixed precision control chains with a data edge across every stage.
use super::*;
use std::ops::Range;
mod snapshots;

const STAGES: usize = 20;
const ORIGIN: usize = GUARD + 14 * 4;
const STOCK_STRIDE: usize = 23 * 256;
const AUX_STRIDE: usize = 20 * 128;
const OUTPUT_STRIDE: usize = 2 * TRAIN_PITCH;

fn prefix(i: usize) -> usize {
    [18, 21, 18, 23][i % 4]
}
fn extra(i: usize) -> usize {
    [14, 19, 16, 18][i % 4] + usize::from(i >= 15)
}
fn target(i: usize) -> usize {
    ORIGIN + 4 * ((0..i).map(|j| prefix(j) + 16).sum::<usize>() + prefix(i))
}

struct Data<'a> {
    additions: fn(usize) -> usize,
    writer: Writer<'a>,
    aux: Writer<'a>,
    a: ResidentBuffer,
    bank: ResidentBuffer,
    identity: ResidentBuffer,
    stock: ResidentBuffer,
    out: ResidentBuffer,
    ds: ExactDataset,
}

impl Data<'_> {
    fn train_output(&self, i: usize, j: usize) -> Result<Span> {
        Ok(self.out.subspan(
            (i * OUTPUT_STRIDE + j * TRAIN_PITCH + GUARD) as u64,
            (8 * ROW_BYTES) as u64,
        )?)
    }

    fn bind(&self, b: &DagBinder<'_>, range: Range<usize>) -> Result<Vec<Node>> {
        let mut nodes = Vec::new();
        for i in range {
            // Every stage after the first reads the first row of the preceding
            // second train. A separate graph relies on the prior exact drain.
            let input = if i == 0 {
                self.a.span()
            } else {
                self.train_output(i - 1, 1)?
            };
            for j in 0..prefix(i) {
                let dst = self
                    .stock
                    .subspan((GUARD + i * STOCK_STRIDE + j * 256) as u64, 256)?;
                nodes.push(Node {
                    op: Operation::Fp32(Fp32Gemm::new(
                        1,
                        64,
                        64,
                        BLayout::Kn,
                        Bf16Matrix::new(input.address(), 128, 64),
                        Bf16Matrix::new(self.identity.address(), 8192, 64),
                        Fp32Matrix::new(dst.address(), 256, 64),
                    )?),
                    after: nodes.len().checked_sub(1).into_iter().collect(),
                });
            }
            // Independent aligned outputs with explicit ordering edges stress
            // short SOB thresholds and complete TPC relays across drains.
            for j in 0..(self.additions)(i) {
                let dst = self
                    .aux
                    .routes
                    .subspan((GUARD + i * AUX_STRIDE + j * 128) as u64, 64)?;
                nodes.push(Node {
                    op: self.aux.publish(b, dst, (i + j) as u32)?,
                    after: vec![nodes.len() - 1],
                });
            }
            let dst = self.writer.routes.subspan(target(i) as u64, 64)?;
            let writer = nodes.len();
            nodes.push(Node {
                op: self.writer.publish(b, dst, i as u32)?,
                after: vec![writer - 1],
            });
            for j in 0..2 {
                let train = b.compact_train(
                    SHAPE.k,
                    SHAPE.n,
                    1,
                    8,
                    &[(8, SHAPE.input)],
                    self.a.span(),
                    self.bank.span(),
                    16,
                    SHAPE.stride() as u32,
                    self.train_output(i, j)?,
                    dst.subspan(32 * j as u64, 32)?,
                )?;
                nodes.push(Node {
                    op: Operation::CompactMme(train),
                    after: (writer..nodes.len()).collect(),
                });
            }
        }
        Ok(nodes)
    }

    fn check(&self, s: &mut DagSession, src: &[G2cfMmeCompactSlot], n: usize) -> Result<()> {
        let mut expected_routes = vec![POISON; self.writer.routes.bytes() as usize];
        expected_routes[ORIGIN..target(STAGES - 1) + 64].fill(0);
        let mut expected_aux = vec![POISON; self.aux.routes.bytes() as usize];
        let mut expected_stock = vec![POISON; self.stock.bytes() as usize];
        let mut expected_out = vec![POISON; self.out.bytes() as usize];
        let mut row = self.ds.a_rows[..128].to_vec();
        for i in 0..n {
            let values: Vec<_> = row
                .chunks_exact(2)
                .flat_map(|v| [0, 0, v[0], v[1]])
                .collect();
            for j in 0..prefix(i) {
                let off = GUARD + i * STOCK_STRIDE + j * 256;
                expected_stock[off..off + 256].copy_from_slice(&values);
            }
            for j in 0..(self.additions)(i) {
                let off = GUARD + i * AUX_STRIDE + j * 128;
                expected_aux[off..off + 64].copy_from_slice(&encode_slots(&transform_routes(
                    &src[..16],
                    (i + j) as u32,
                    15,
                )));
            }
            let routes = transform_routes(&src[..16], i as u32, 15);
            expected_routes[target(i)..target(i) + 64].copy_from_slice(&encode_slots(&routes));
            for j in 0..2 {
                let expected =
                    self.ds
                        .expected_c(SHAPE, 1, &[(8, SHAPE.input)], &routes[j * 8..j * 8 + 8]);
                let off = i * OUTPUT_STRIDE + j * TRAIN_PITCH + GUARD;
                expected_out[off..off + expected.len()].copy_from_slice(&expected);
                row.copy_from_slice(&expected[..128]);
            }
        }
        for (buf, expected, label) in [
            (self.writer.routes, expected_routes, "routes"),
            (self.aux.routes, expected_aux, "aux"),
            (self.stock, expected_stock, "FP32"),
            (self.out, expected_out, "BF16"),
            (self.writer.source, encode_slots(src), "source"),
        ] {
            let got = s.download(buf)?;
            if let Some(pos) = got.iter().zip(&expected).position(|(a, b)| a != b) {
                return Err(format!(
                    "window {label} byte {pos} got {} expected {}",
                    got[pos], expected[pos]
                )
                .into());
            }
        }
        Ok(())
    }
}

/// Compare individual stages, distinct four-stage tables and one long table.
pub fn window_sweep(path: &Path) -> Result<()> {
    sweep(path, Sweep::Windows)
}

/// Compare unmarked execution against coverage of all MME and TPC queues.
pub fn queue_sweep(path: &Path) -> Result<()> {
    sweep(path, Sweep::Queues)
}

/// Compare serial and concurrent readback of both ARC controls at each drain.
pub fn snapshot_sweep(path: &Path) -> Result<()> {
    sweep(path, Sweep::Snapshots)
}

/// Compare parallel MMIO and G2R1 at identical boundaries, auditing
/// both sources in the warmups before measuring each independently.
pub fn report_sweep(path: &Path, reverse: bool) -> Result<()> {
    sweep(path, Sweep::Reports(reverse))
}

enum Sweep {
    Windows,
    Queues,
    Snapshots,
    Reports(bool),
}

fn sweep(path: &Path, mode: Sweep) -> Result<()> {
    let queues = matches!(mode, Sweep::Queues);
    let raw = fs::read(path)?;
    let kernel = SPEC.authenticate_u32_slice(Kernel::binary(&raw)?, SLICE)?;
    let config = DagConfig {
        hbm_bytes: if matches!(mode, Sweep::Snapshots | Sweep::Reports(_)) {
            96 << 20
        } else {
            64 << 20
        },
        shared_bytes: 48 << 20,
    };
    let mut s = if matches!(mode, Sweep::Reports(_)) {
        let mut owner = DagSession::open_compact_mme_reports(config)?;
        owner.configure_reports(true, true)?;
        if owner.set_parallel_mme_readback(true).is_ok() {
            return Err("concurrent MME readback modes accepted".into());
        }
        owner
    } else {
        DagSession::open_compact_mme(config)?
    };
    let code = s.stage_kernel(&kernel)?;
    let source_buf = s.alloc_hbm(256)?;
    let mut writer = Writer {
        kernel: &kernel,
        code,
        source: source_buf,
        routes: s.alloc_compact_routes(BYTES as u64)?,
    };
    let free = s.free_command_pages();
    check_offsets(&mut s, &writer)?;
    writer.routes = s.alloc_compact_routes((2 * GUARD + 4096) as u64)?;
    let mut initial = vec![POISON; writer.routes.bytes() as usize];
    initial[ORIGIN..target(STAGES - 1) + 64].fill(0);
    s.upload(writer.routes, &initial)?;
    let aux = Writer {
        kernel: &kernel,
        code,
        source: source_buf,
        routes: s.alloc_hbm((2 * GUARD + STAGES * AUX_STRIDE) as u64)?,
    };
    let ds = build_dataset(SHAPE);
    let a = s.alloc_sram(8 * u64::from(SHAPE.k) * 2)?;
    s.upload(a, &ds.build_a(SHAPE, 8, 1))?;
    let bank = s.alloc_hbm((16 * SHAPE.stride()) as u64)?;
    ds.upload_bank(&mut s, bank, SHAPE, 16)?;
    let identity = s.alloc_hbm(8192)?;
    let mut weights = vec![0; 8192];
    for i in 0..64 {
        weights[130 * i..130 * i + 2].copy_from_slice(&bf16_exact_i32(1));
    }
    s.upload(identity, &weights)?;
    let data = Data {
        additions: extra,
        writer,
        aux,
        a,
        bank,
        identity,
        ds,
        stock: s.alloc_sram((2 * GUARD + STAGES * STOCK_STRIDE) as u64)?,
        out: s.alloc_sram((STAGES * OUTPUT_STRIDE) as u64)?,
    };
    match mode {
        Sweep::Snapshots => return snapshots::compare(s, data, free, None),
        Sweep::Reports(reverse) => return snapshots::compare(s, data, free, Some(reverse)),
        _ => {}
    }
    let before = s.completions();
    let err = s
        .prepare_grouped(|b| data.bind(b, 0..4))
        .err()
        .ok_or("oversized graph accepted")?;
    if !matches!(
        err.downcast_ref::<crate::packets::PacketError>(),
        Some(crate::packets::PacketError::Completion)
    ) {
        return Err(err);
    }
    if before != s.completions() || s.free_command_pages() != free {
        return Err("single-publication refusal consumed resources".into());
    }
    let mut sets = Vec::new();
    for size in [1, 4, STAGES] {
        let mut plans = Vec::new();
        for start in (0..STAGES).step_by(size) {
            let bind = |b: &DagBinder<'_>| data.bind(b, start..start + size);
            let p = if size == 1 {
                s.prepare_grouped(bind)?
            } else {
                s.prepare_windowed(bind)?
            };
            let credits = p.window_increments();
            if credits.iter().any(|&x| x == 0 || x >= 128)
                || credits.iter().sum::<u32>() != p.increments()
            {
                return Err("window depth mismatch".into());
            }
            plans.push(p);
        }
        println!(
            "WINDOW stages={size} first credits={:?} SOB={:?} pages={}",
            plans[0].window_increments(),
            plans[0].counters(),
            plans.iter().map(PreparedDag::command_pages).sum::<usize>()
        );
        sets.push(plans);
    }
    if sets[2][0].increments() < 1700
        || sets.iter().any(|plans| {
            plans.iter().map(PreparedDag::increments).sum::<u32>() != sets[2][0].increments()
        })
    {
        return Err("insufficient or inconsistent cumulative credits".into());
    }
    let pi = s.compute_pi();
    let mut samples: [Samples; 3] = Default::default();
    let mut worker_samples: [WorkerSamples; 3] = Default::default();
    // First qualify a single four-stage table and its separate controls.
    for step in 0..24 {
        for (arm, plans) in sets.iter().enumerate() {
            let n = if step == 0 { 4 } else { STAGES };
            if step == 0 && arm == 2 {
                continue;
            }
            let size = [1, 4, STAGES][arm];
            let seq: Vec<_> = plans[..n / size].iter().collect();
            let input = source(step + arm as u32 * 5);
            s.upload(source_buf, &encode_slots(&input))?;
            for buf in [data.stock, data.aux.routes, data.out] {
                s.upload(buf, &vec![POISON; buf.bytes() as usize])?;
            }
            if queues {
                worker_samples[arm].run(&mut s, &seq, n, step)?;
            } else if step == 1 {
                // Exercise the uninstrumented paths as well as both profiling modes.
                let reports = if seq.len() == 1 {
                    vec![s.run(seq[0])?]
                } else {
                    s.run_sequence(&seq)?
                };
                if reports.len() != seq.len()
                    || reports.iter().zip(&seq).any(|(r, p)| {
                        r.sobs[..2] != p.counters()
                            || !(p.increments()..=p.increments() + 1)
                                .contains(&r.compute_increments)
                    })
                {
                    return Err("plain window counters".into());
                }
            } else {
                samples[arm].run(&mut s, &seq, size, step)?;
            }
            data.check(&mut s, &input, n)?;
        }
        if step == 0 {
            println!("PASS four-stage 159 nodes 144 WDs");
        }
    }
    for (arm, plans) in sets.into_iter().enumerate() {
        if queues {
            worker_samples[arm].report(plans.len())?;
        } else {
            samples[arm].report(arm);
        }
        for p in plans {
            s.verify_program(&p)?;
            s.release(p)?;
        }
    }
    let bytes = s.compute_pi().wrapping_sub(pi);
    s.restore_mme_passthrough()?;
    if u64::from(bytes) < 2 * CCB
        || s.free_command_pages() != free
        || s.mme_counters()?
            .ok_or("missing MME")?
            .iter()
            .any(|c| c.mode != 0 || c.flags != 0 || c.fault_code != 0)
    {
        return Err("window cleanup or rollover failed".into());
    }
    println!("PASS 800 nodes 720 WDs, compute CCB bytes={bytes}");
    s.close()
}

#[derive(Default)]
struct Samples {
    times: Vec<[Duration; 7]>,
    traces: Vec<[u64; 2]>,
}
impl Samples {
    fn run(
        &mut self,
        s: &mut DagSession,
        seq: &[&PreparedDag],
        size: usize,
        step: u32,
    ) -> Result<()> {
        let before = s.completions();
        let traced = step >= 20;
        let profile = if traced {
            s.run_sequence_traced(seq)?
        } else {
            s.run_sequence_profiled(seq)?
        };
        let mut phases = [Duration::ZERO; 7];
        phases[0] = profile.wall;
        let mut ticks = [0; 2];
        let mut credits = 0;
        for (i, (run, p)) in profile.runs.iter().zip(seq).enumerate() {
            let r = run.report;
            let stock = (i * size..(i + 1) * size).map(prefix).sum::<usize>();
            let extra = u32::from(!run.host.mme_reset.is_zero());
            if r.compute_increments != p.increments() + extra
                || r.sobs[..2] != p.counters()
                || (r.mme_patched, r.mme_skipped, r.mme_passthrough)
                    != (16 * size as u32, 0, stock as u32)
            {
                return Err(format!("window counter mismatch {r:?}").into());
            }
            credits += u64::from(r.compute_increments);
            phases[1] += r.submit_to_drain;
            phases[2] += run.host.mme_apply;
            phases[3] += run.host.mme_reset;
            phases[4] += run.host.mme_check;
            phases[5] += run.host.mme_readback;
            phases[6] += run.host.mme_check - run.host.mme_readback;
            if traced {
                let dev = run.device.ok_or("no window marker")?;
                ticks[0] += dev.span_ticks;
                ticks[1] += dev.gap_ticks.unwrap_or(0);
            }
        }
        let tx = u64::from(traced);
        if seq.len() != profile.runs.len()
            || s.completions() != [before[0] + credits, before[1] + tx, before[2] + 2 * tx]
        {
            return Err("window completions".into());
        }
        if traced {
            self.traces.push(ticks);
        } else if step >= 4 {
            self.times.push(phases);
        }
        Ok(())
    }
    fn report(&mut self, arm: usize) {
        let medians: [f64; 7] = std::array::from_fn(|i| {
            percentiles(&mut self.times.iter().map(|r| r[i]).collect::<Vec<_>>()).0
        });
        let markers: [f64; 2] = std::array::from_fn(|i| {
            self.traces.sort_by_key(|r| r[i]);
            (self.traces[1][i] + self.traces[2][i]) as f64 / 100.
        });
        println!(
            "WINDOW arm={arm} host us [wall, drains, apply, reset, checks, readback, validation]={medians:.3?} device us [spans,gaps]={markers:.3?}"
        );
    }
}

#[derive(Default)]
struct WorkerSamples {
    plain: Vec<Duration>,
    timed: Vec<Duration>,
    ticks: Vec<[u64; 5]>,
    anchor: Option<(Instant, u64)>,
    mhz: f64,
}

impl WorkerSamples {
    fn run(&mut self, s: &mut DagSession, seq: &[&PreparedDag], n: usize, step: u32) -> Result<()> {
        use crate::trace::Engine;
        let before = s.completions();
        let marked = step.is_multiple_of(2);
        let reports = if marked {
            let q = s.run_sequence_queues(seq)?;
            let c = q.coverage;
            let mme: usize = (0..n).map(|i| 2 * (prefix(i) + 2)).sum();
            let tpc: usize = (0..n).map(|i| 24 * (extra(i) + 1)).sum();
            if q.workers.len() != mme + tpc
                || q.workers
                    .iter()
                    .filter(|w| w.interval.engine == Engine::Mme)
                    .count()
                    != mme
                || c.ticks[..4].iter().sum::<u64>() != c.span_ticks
            {
                return Err("incomplete worker trace".into());
            }
            if step >= 4 {
                if let Some((start, tick)) = self.anchor {
                    self.mhz = c.origin.wrapping_sub(tick) as f64
                        / q.profile.started.duration_since(start).as_secs_f64()
                        / 1e6;
                } else {
                    self.anchor = Some((q.profile.started, c.origin));
                }
                self.timed.push(q.profile.wall);
                self.ticks.push([
                    c.span_ticks,
                    c.union_ticks(Engine::Mme),
                    c.union_ticks(Engine::Tpc),
                    c.ticks[3],
                    c.ticks[0],
                ]);
            }
            q.profile.runs.iter().map(|r| r.report).collect::<Vec<_>>()
        } else {
            let start = Instant::now();
            let reports = s.run_sequence(seq)?;
            if step >= 4 {
                self.plain.push(start.elapsed());
            }
            reports
        };
        let mut credits = 0;
        for (r, p) in reports.iter().zip(seq) {
            if r.sobs[..2] != p.counters()
                || !(p.increments()..=p.increments() + 1).contains(&r.compute_increments)
            {
                return Err("worker trace credit or SOB mismatch".into());
            }
            credits += u64::from(r.compute_increments);
        }
        let transfers = u64::from(marked);
        if reports.len() != seq.len()
            || s.completions()
                != [
                    before[0] + credits,
                    before[1] + transfers,
                    before[2] + 2 * transfers,
                ]
        {
            return Err("worker trace transfer or completion mismatch".into());
        }
        Ok(())
    }

    fn report(&mut self, tables: usize) -> Result<()> {
        if self.ticks.len() != 10 || self.plain.len() != 10 || !(49.5..50.5).contains(&self.mhz) {
            return Err(format!("worker trace sample count or clock {} MHz", self.mhz).into());
        }
        let metrics: [f64; 5] = std::array::from_fn(|i| {
            self.ticks.sort_unstable_by_key(|r| r[i]);
            (self.ticks[4][i] + self.ticks[5][i]) as f64 / 100.
        });
        println!(
            "QUEUES tables={tables} MHz={:.4} host us plain={:.3} instrumented={:.3} QMAN us [span, MME, TPC, both, uncovered]={metrics:.3?}",
            self.mhz,
            percentiles(&mut self.plain).0,
            percentiles(&mut self.timed).0
        );
        Ok(())
    }
}
