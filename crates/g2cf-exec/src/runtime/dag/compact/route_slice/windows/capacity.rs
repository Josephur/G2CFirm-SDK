// SPDX-License-Identifier: MIT OR Apache-2.0
//! One complete mixed chain, including the stock consumer. Both arms use
//! the same resident buffers, changing route IDs and audited G2R1 reader.
use super::*;

pub(super) mod pairs;

const FULL: usize = 2 * STAGES;

pub(super) fn compare(mut s: DagSession, d: Data<'_>, free: usize, reverse: bool) -> Result<()> {
    // The weight uploader only writes matrix payloads. Poison every stride
    // gap and keep the full read-only inputs for a final byte comparison.
    for i in 1..=16 {
        s.upload_range(
            d.bank,
            (i * SHAPE.stride() - GUARD) as u64,
            &[POISON; GUARD],
        )?;
    }
    let bank = s.download(d.bank)?;
    let identity = s.download(d.identity)?;
    let dst = s.alloc_sram((2 * GUARD + 256) as u64)?;
    let split = [
        s.prepare_windowed(|b| d.bind(b, 0..STAGES))?,
        s.prepare_windowed(|b| d.bind(b, STAGES..FULL))?,
        // As a standalone stock graph, keep the same final static signal
        // that a Compact graph requires after its last product.
        s.prepare(|_| Ok(vec![d.tail(FULL, dst, vec![])?]))?,
    ];
    let whole = s.prepare_windowed(|b| {
        let mut nodes = d.bind(b, 0..FULL)?;
        nodes.push(d.tail(FULL, dst, vec![nodes.len() - 1])?);
        println!(
            "CAPACITY stages={FULL} nodes={} reverse={reverse}",
            nodes.len()
        );
        Ok(nodes)
    })?;
    let parts = split.each_ref();
    let one = [&whole];
    let arms = [&parts[..], &one[..]];
    if parts.map(PreparedDag::compact_records) != [Some(60), Some(60), None]
        || whole.compact_records() != Some(121)
        || whole.increments() != parts.iter().map(|p| p.increments()).sum::<u32>()
        || whole.counters() != std::array::from_fn(|i| parts.iter().map(|p| p.counters()[i]).sum())
    {
        return Err("capacity table, signal or credit mismatch".into());
    }
    for p in parts.into_iter().chain(one) {
        println!(
            "CAPACITY records={:?} pages={} credits={} SOB={:?} windows={:?}",
            p.compact_records(),
            p.command_pages(),
            p.increments(),
            p.counters(),
            p.window_increments()
        );
    }
    let routes = d.initial_routes();
    let pi = s.compute_pi();
    let mut samples: [[Samples; 2]; 2] = Default::default();
    for step in 0..36 {
        // Cross-check every warmup window with independent serial MMIO.
        if step == 4 {
            s.set_mme_completion_reports(true)?;
        }
        for arm in [0, 1].map(|i| i ^ usize::from(reverse)) {
            // Measure the first call after a switch and an immediate replay
            // separately. Both arms get the same fresh input on each call.
            for (repeat, pair) in samples.iter_mut().enumerate() {
                let input = source(step + 7 * repeat as u32);
                s.upload(d.writer.routes, &routes)?;
                s.upload(d.writer.source, &encode_slots(&input))?;
                for buf in [d.stock, d.aux.routes, d.out, dst] {
                    s.upload(buf, &vec![POISON; buf.bytes() as usize])?;
                }
                pair[arm].run(&mut s, arms[arm], step)?;
                let row = d.check(&mut s, &input, FULL)?;
                let mut want = vec![POISON; dst.bytes() as usize];
                for (v, chunk) in row.chunks_exact(2).zip(want[GUARD..].chunks_exact_mut(4)) {
                    chunk.copy_from_slice(&[0, 0, v[0], v[1]]);
                }
                if s.download(dst)? != want || s.download(d.a)? != d.ds.build_a(SHAPE, 8, 1) {
                    return Err("capacity input, stock tail or guard mismatch".into());
                }
            }
        }
    }
    if s.download(d.bank)? != bank || s.download(d.identity)? != identity {
        return Err("capacity weights or guards changed".into());
    }
    for (repeat, pair) in samples.iter_mut().enumerate() {
        let wins = pair[0]
            .plain
            .iter()
            .zip(&pair[1].plain)
            .filter(|(a, b)| b < a)
            .count();
        println!("CAPACITY replay={repeat} unified wins={wins}/16");
        for (arm, sample) in pair.iter_mut().enumerate() {
            sample.print(arm);
        }
    }
    for p in split.into_iter().chain([whole]) {
        s.verify_program(&p)?;
        s.release(p)?;
    }
    s.check_kernel_image(d.writer.code, &d.writer.kernel.image())?;
    s.restore_mme_passthrough()?;
    let bytes = s.compute_pi().wrapping_sub(pi);
    if u64::from(bytes) < 2 * CCB
        || s.free_command_pages() != free
        || s.mme_counters()?
            .ok_or("missing MME pair")?
            .iter()
            .any(|c| c.mode != 0 || c.flags != 0 || c.fault_code != 0)
    {
        return Err("capacity cleanup or ring rollover".into());
    }
    s.close()?;
    println!("PASS capacity CCB bytes={bytes} mode zero");
    Ok(())
}

#[derive(Default)]
struct Samples {
    plain: Vec<Duration>,
    profiled: Vec<[Duration; 7]>,
}

impl Samples {
    fn run(&mut self, s: &mut DagSession, seq: &[&PreparedDag], step: u32) -> Result<()> {
        let unified = seq.len() == 1;
        let cursor = s.mme_counters()?.ok_or("missing MME pair")?[0].wd_seq;
        let reset = !cursor.is_multiple_of(if unified { 1441 } else { 720 });
        let windows = seq
            .iter()
            .map(|p| p.window_increments().len() as u64)
            .sum::<u64>();
        let before = s.completions();
        let reports = if step % 2 == 1 {
            let p = s.run_sequence_profiled(seq)?;
            let mut a = [Duration::ZERO; 7];
            a[0] = p.wall;
            for r in &p.runs {
                a[1] += r.host.mme_setup;
                a[2] += r.host.mme_apply;
                a[3] += r.host.mme_reset;
                a[4] += r.report.submit_to_drain;
                a[5] += r.host.reset_submit_to_drain;
                a[6] += r.host.mme_check;
            }
            if step >= 4 {
                self.profiled.push(a);
            }
            p.runs.into_iter().map(|r| r.report).collect()
        } else {
            let start = Instant::now();
            let reports = s.run_sequence(seq)?;
            if step >= 4 {
                self.plain.push(start.elapsed());
            }
            reports
        };
        let mut credits = 0;
        for (i, (r, p)) in reports.iter().zip(seq).enumerate() {
            let counts = if unified {
                (640, 0, 801)
            } else if i == 2 {
                (0, 0, 1)
            } else {
                (320, 0, 400)
            };
            if r.sobs[..2] != p.counters()
                || r.sobs[2..] != [0; 6]
                || (r.mme_patched, r.mme_skipped, r.mme_passthrough) != counts
                || r.compute_increments != p.increments() + u32::from(i == 0 && reset)
            {
                return Err(format!("capacity report {i} {r:?}").into());
            }
            credits += u64::from(r.compute_increments);
        }
        if reports.len() != seq.len() || delta(s.completions(), before) != [credits, 0, windows] {
            return Err("capacity completion mismatch".into());
        }
        Ok(())
    }

    fn print(&mut self, arm: usize) {
        let medians: [f64; 7] = std::array::from_fn(|i| {
            percentiles(&mut self.profiled.iter().map(|a| a[i]).collect::<Vec<_>>()).0
        });
        let (plain, p95, _) = percentiles(&mut self.plain);
        println!(
            "CAPACITY arm={arm} us plain={plain:.3} p95={p95:.3} [profiled, setup, apply, reset, drain, reset drain, checks]={medians:.3?}"
        );
    }
}
