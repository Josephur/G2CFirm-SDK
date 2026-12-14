// SPDX-License-Identifier: MIT OR Apache-2.0
//! Two independent, full-size Compact tables followed by a stock projection.
use super::*;

pub(super) fn compare(
    mut s: DagSession,
    mut first: Data<'_>,
    free: usize,
    reports: Option<bool>,
    streaming: bool,
) -> Result<()> {
    if streaming {
        println!("STREAM arm 0 per-window G2R1, arm 1 credit-paced G2R1, reverse={reports:?}");
    } else if let Some(reverse) = reports {
        println!("G2R1 arm 0 parallel MMIO, arm 1 guarded reports, reverse={reverse}");
    } else if s.set_mme_completion_reports(true).is_ok() {
        return Err("expected legacy Compact image to refuse G2R1".into());
    }
    // Keep both programs live. Vary only the number of auxiliary producers
    // to change the natural cuts without changing WD counts or bypass slots.
    first.additions = |i| 12 + usize::from(i.is_multiple_of(4));
    // Shift the second bank by one column, distinct from any route's
    // four-column rotation. A stale table would select the wrong weights.
    let bank = s.alloc_hbm(first.bank.bytes())?;
    let mut ds = build_dataset(SHAPE);
    for row in ds.b_base.chunks_exact_mut(SHAPE.n as usize * 2) {
        row.rotate_left(2);
    }
    for row in ds.c_base.chunks_exact_mut(SHAPE.n as usize) {
        row.rotate_left(1);
    }
    ds.upload_bank(&mut s, bank, SHAPE, 16)?;
    let source_buf = s.alloc_hbm(256)?;
    let second = Data {
        additions: |_| 11,
        route_end: first.route_end,
        writer: Writer {
            source: source_buf,
            routes: s.alloc_compact_routes(first.writer.routes.bytes())?,
            ..first.writer
        },
        aux: Writer {
            source: source_buf,
            routes: s.alloc_hbm(first.aux.routes.bytes())?,
            ..first.aux
        },
        ds,
        stock: s.alloc_sram(first.stock.bytes())?,
        out: s.alloc_sram(first.out.bytes())?,
        a: first.a,
        bank,
        identity: first.identity,
    };
    let initial = second.initial_routes();
    s.upload(second.writer.routes, &initial)?;
    let data = [first, second];
    let dst = s.alloc_sram((2 * GUARD + 256) as u64)?;
    if streaming {
        // The same valid multi-window graph must fail as a single flight,
        // before its command/table uploads or an MME activation.
        use crate::packets::PacketError;
        use crate::runtime::dag::FlightBank;
        let snapshot = |s: &DagSession| -> Result<_> {
            let cores = s.mme_counters()?.ok_or("missing MME controls")?;
            Ok((
                s.free_command_pages(),
                s.compute_pi(),
                s.completions(),
                cores.map(|c| (c.mode, c.cfg_seq, c.wd_seq, c.fault_code)),
            ))
        };
        let before = snapshot(&s)?;
        for bank in [FlightBank::A, FlightBank::B] {
            match s.prepare_flight_independent(bank, |b| data[0].bind(b, 0..STAGES)) {
                Err(e) if e.downcast_ref::<PacketError>() == Some(&PacketError::Completion) => {}
                Err(e) => {
                    return Err(format!("unexpected flight rejection on {bank:?}: {e}").into());
                }
                Ok(_) => return Err("multi-window flight admitted".into()),
            }
            if snapshot(&s)? != before {
                return Err("oversized flight changed command or worker state".into());
            }
        }
        println!("PASS rejected oversized flights on both banks with no uploads or ARC setup");
    }
    let mut plans = Vec::new();
    for (i, d) in data.iter().enumerate() {
        let p = s.prepare_windowed(|b| d.bind(b, 0..STAGES))?;
        let windows = p.window_increments();
        println!("SNAPSHOT windows={windows:?} CG={}", p.increments());
        if windows.len() != 14 - i || p.compact_records() != Some(60) {
            return Err("unexpected window or record count".into());
        }
        plans.push((p, s.prepare(|_| Ok(vec![d.tail(STAGES, dst, vec![])?]))?));
    }
    let pi = s.compute_pi();
    let mut samples: [Samples; 2] = Default::default();
    for step in 0..36u32 {
        let parity = (step as usize / 2) % 2;
        let seq = [&plans[parity].0, &plans[1 - parity].0, &plans[1 - parity].1];
        let inputs = [source(step), source(step + 7)];
        let profiled = step % 2 == 1;
        let order = ((step as usize / 4) % 2) ^ usize::from(reports.unwrap_or(false));
        for arm in [0, 1].map(|i| i ^ order) {
            let hbm = reports.is_some() && (streaming || arm == 1);
            if hbm {
                s.set_parallel_mme_readback(false)?;
                s.configure_reports(true, step < 4)?;
            } else if reports.is_some() {
                s.set_mme_completion_reports(false)?;
                s.set_parallel_mme_readback(true)?;
                if step == 0 && s.set_mme_completion_reports(true).is_ok() {
                    return Err("MME reports accepted with a parallel reader".into());
                }
            } else {
                s.set_parallel_mme_readback(arm == 1)?;
            }
            for (d, src) in data.iter().zip(&inputs) {
                // Both arms start from zeros, even for the same input IDs.
                // A missed publication cannot inherit the prior arm's words.
                s.upload(d.writer.routes, &initial)?;
                s.upload(d.writer.source, &encode_slots(src))?;
                for buf in [d.stock, d.out, d.aux.routes] {
                    s.upload(buf, &vec![POISON; buf.bytes() as usize])?;
                }
            }
            let mut want = vec![POISON; dst.bytes() as usize];
            s.upload(dst, &want)?;
            samples[arm].run(
                &mut s,
                &seq,
                profiled || streaming,
                step >= 4,
                hbm,
                streaming && arm == 1,
            )?;
            if streaming && step >= 4 {
                let phases = samples[arm]
                    .profiled
                    .last()
                    .ok_or("missing window sample")?;
                println!(
                    "WINDOW step={step} arm={arm} phases_ns={:?}",
                    phases.map(|d| d.as_nanos())
                );
            }
            for (d, src) in data.iter().zip(&inputs) {
                d.check(&mut s, src, STAGES)?;
            }
            let d = &data[1 - parity];
            let offset = d.train_output(STAGES - 1, 1)?.address() - d.out.address();
            let row = s.download_range(d.out, offset, 128)?;
            for (v, chunk) in row.chunks_exact(2).zip(want[GUARD..].chunks_exact_mut(4)) {
                chunk.copy_from_slice(&[0, 0, v[0], v[1]]);
            }
            if s.download(dst)? != want {
                return Err("stock projection or guard mismatch".into());
            }
        }
    }
    s.set_parallel_mme_readback(false)?;
    if reports.is_some() {
        s.set_mme_completion_reports(false)?;
        for (kind, a, b) in [
            ("plain", samples[0].plain.clone(), samples[1].plain.clone()),
            (
                "profiled",
                samples[0].profiled.iter().map(|v| v[0]).collect(),
                samples[1].profiled.iter().map(|v| v[0]).collect(),
            ),
        ] {
            if a.is_empty() {
                continue;
            }
            let wins = a.iter().zip(&b).filter(|(x, y)| y < x).count();
            println!("G2R1 {kind} wins={wins}/{}", a.len());
        }
    }
    for (i, a) in samples.iter_mut().enumerate() {
        a.report(i);
    }
    for (p, t) in plans {
        for program in [p, t] {
            s.verify_program(&program)?;
            s.release(program)?;
        }
    }
    let bytes = s.compute_pi().wrapping_sub(pi);
    if u64::from(bytes) < 2 * CCB
        || s.free_command_pages() != free
        || s.mme_counters()?
            .ok_or("missing ARC pair")?
            .iter()
            .any(|c| c.mode != 0 || c.flags != 0 || c.fault_code != 0)
    {
        return Err("snapshot cleanup or ring rollover".into());
    }
    println!("PASS alternating snapshots CCB bytes={bytes}");
    s.close()
}

#[derive(Default)]
struct Samples {
    plain: Vec<Duration>,
    profiled: Vec<[Duration; 10]>,
}

impl Samples {
    fn run(
        &mut self,
        s: &mut DagSession,
        seq: &[&PreparedDag],
        profiled: bool,
        measure: bool,
        hbm: bool,
        streamed: bool,
    ) -> Result<()> {
        let cursor = s.mme_counters()?.ok_or("missing ARC pair")?[0].wd_seq;
        let reset = !cursor.is_multiple_of(720);
        if measure && !reset {
            return Err("stock tail did not require a cursor reset".into());
        }
        let extra_rx = if streamed {
            seq.len() as u64
        } else if hbm {
            seq.iter().map(|p| p.window_increments().len() as u64).sum()
        } else {
            0
        };
        let before = s.completions();
        let reports = if profiled {
            let p = if streamed {
                s.run_sequence_streamed(seq)?
            } else {
                s.run_sequence_profiled(seq)?
            };
            let mut a = [Duration::ZERO; 10];
            a[0] = p.wall;
            for r in &p.runs {
                a[1] += r.host.mme_check;
                a[2] += r.host.mme_readback;
                a[3] += r.host.mme_check - r.host.mme_readback;
                a[4] += r.host.counters;
                a[5] += r.host.clear_readback;
                a[6] += r.report.submit_to_drain;
                a[7] += r.host.inter_window_gap;
                a[8] += r.report.doorbell;
                if let Some(stats) = r.host.streaming {
                    if stats.full_drains != 0
                        || stats.peak_credits > 127
                        || stats.peak_ring_bytes > 65536 - 256
                    {
                        return Err(format!("unexpected streaming credit state {stats:?}").into());
                    }
                    a[9] += stats.credit_wait;
                    if !measure {
                        println!("STREAM {stats:?}");
                    }
                }
                if r.host.streaming.is_some() != streamed {
                    return Err("stream mode mismatch".into());
                }
            }
            if measure {
                self.profiled.push(a);
            }
            p.runs.into_iter().map(|r| r.report).collect()
        } else {
            let start = Instant::now();
            let reports = s.run_sequence(seq)?;
            if measure {
                self.plain.push(start.elapsed());
            }
            reports
        };
        let mut credits = 0;
        for (i, (r, p)) in reports.iter().zip(seq).enumerate() {
            let totals = if i == 2 { (0, 0, 1) } else { (320, 0, 400) };
            if r.sobs[..2] != p.counters()
                || (r.mme_patched, r.mme_skipped, r.mme_passthrough) != totals
                || r.compute_increments != p.increments() + u32::from(i == 0 && reset)
            {
                return Err(format!("snapshot report {i} {r:?}").into());
            }
            credits += u64::from(r.compute_increments);
        }
        if reports.len() != seq.len()
            || s.completions() != [before[0] + credits, before[1], before[2] + extra_rx]
        {
            return Err("snapshot credit mismatch".into());
        }
        Ok(())
    }
    fn report(&mut self, arm: usize) {
        let medians: [f64; 10] = std::array::from_fn(|i| {
            percentiles(&mut self.profiled.iter().map(|a| a[i]).collect::<Vec<_>>()).0
        });
        if !self.plain.is_empty() {
            println!(
                "SNAPSHOT arm={arm} us plain={:.3}",
                percentiles(&mut self.plain).0
            );
        }
        println!(
            "SNAPSHOT arm={arm} n={} us [profiled, checks, readback, validation, counters, clear, drain, inter_window_gap, doorbell, credit_wait]={medians:.3?}",
            self.profiled.len()
        );
    }
}
