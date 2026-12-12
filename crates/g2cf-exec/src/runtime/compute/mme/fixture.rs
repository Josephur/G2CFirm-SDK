// SPDX-License-Identifier: MIT OR Apache-2.0
//! Opt-in HL-225 qualification. The reference uses dense dot products and
//! rotates the columns of B to distinguish every selected bank member.
use super::*;
use std::time::Instant;

const TIMED: u32 = 128;
const FP8: Input = Input::Fp8_143 {
    bias_a: 7,
    bias_b: 7,
};

/// Run exact sweeps and resident trains. Trace uses separate instrumented lists.
pub fn mme_check(layout: MmeLayout, trace: bool) -> Result<()> {
    with_images(Images::Mme(layout), |s| {
        let mut pair = Pair::open(&s.dev, layout)?;
        for input in [
            Input::Bf16,
            FP8,
            Input::Fp8_143 {
                bias_a: 7,
                bias_b: 11,
            },
            Input::Fp8_143 {
                bias_a: 3,
                bias_b: 7,
            },
        ] {
            let benchmark = matches!(input, Input::Bf16 | FP8);
            if trace && !benchmark {
                continue;
            }
            let gold = Golden::new(input);
            if !trace {
                let heights = (0..=16).collect::<Vec<_>>();
                case(s, &mut pair, layout, input, &gold, &heights, 16, false)?;
            }
            if benchmark {
                for mixed in [false, true] {
                    let heights = (0..64)
                        .map(|i| match (i, (13 * i) % 35) {
                            (35.., _) => 0,
                            _ if !mixed => 8,
                            (_, v @ 0..=6) => 8 - v,
                            (_, 7) => 2,
                            _ => 1,
                        })
                        .collect::<Vec<_>>();
                    case(s, &mut pair, layout, input, &gold, &heights, 8, trace)?;
                }
            }
        }
        // Prove that an ordinary full descriptor still works after the
        // final reconfiguration. Check both ARC counters as well as C.
        let before = pair.read()?;
        s.gemms(true)?;
        for (a,b) in before.iter().zip(pair.read()?) {
            if b.wd_seq != a.wd_seq.wrapping_add(1)
                || b.passthrough_count != a.passthrough_count.wrapping_add(1)
                || b.patched_count != a.patched_count || b.skipped_count != a.skipped_count {
                return Err(format!("mode 0 canary counters {b:?}").into());
            }
        }
        println!("PASS both MME ARCs restored mode 0 and original HBM windows");
        Ok(())
    })
}

#[allow(clippy::too_many_arguments)]
fn case(
    s: &mut Session,
    pair: &mut Pair,
    layout: MmeLayout,
    input: Input,
    gold: &Golden,
    heights: &[u16],
    rows: u32,
    trace: bool,
) -> Result<()> {
    let width = input.bytes() as usize;
    let active = heights.iter().filter(|&&h| h != 0).count();
    let timed = heights.len() == 64;
    let count = if timed { active } else { 2 };
    let mut b = Vec::with_capacity(count * gold.b.len());
    for id in 0..count {
        for row in gold.b.chunks_exact(N as usize * width) {
            let (head, tail) = row.split_at(id * width);
            b.extend(tail);
            b.extend(head);
        }
    }
    let mut a = Vec::new();
    let mut expected = Vec::new();
    let mut routes = Vec::new();
    for (i, &h) in heights.iter().enumerate() {
        let id = if h == 0 { 0 } else { i % count };
        routes.push(G2cfMmeCompactSlot {
            expert_id: id as u16,
            m_rows: h,
        });
        for r in 0..rows as usize {
            let row = (i + r) % 16;
            let len = K as usize * width;
            a.extend(&gold.a[row * len..(row + 1) * len]);
            let size = GUARD as usize;
            if r < h as usize {
                let (head, tail) = gold.c[row * size..(row + 1) * size].split_at(id * 2);
                expected.extend(tail);
                expected.extend(head);
            } else {
                expected.resize(expected.len() + size, POISON);
            }
        }
    }
    let end = routes.len() as u32;
    let runs = if timed {
        vec![(end, input)]
    } else {
        vec![(7, input), (end, input)]
    };
    let request = MmeTrain {
        rows,
        runs: &runs,
        routes: &routes,
        a: &a,
        b: &b,
    };
    let stamps = trace
        .then(|| -> Result<Span> { s.shared_span()?.subspan(34 * PAGE, 512).map_err(Into::into) })
        .transpose()?;
    let plan = request.prepare(s, layout, stamps)?;
    let check = |s: &mut Session| -> Result<()> {
        let actual = plan.output(s, &request)?;
        if let Some(i) = expected.iter().zip(&actual.c).position(|(x, y)| x != y) {
            return Err(format!(
                "MME C byte {i}: got {}, expected {}",
                actual.c[i], expected[i]
            )
            .into());
        }
        Ok(())
    };
    eprintln!(
        "checking {layout:?} {input:?} slots={end} active={active} rows={}",
        heights.iter().sum::<u16>()
    );
    pair.configured(plan.cfg, |pair, before| {
        plan.launch(s, 1)?;
        plan.verify(pair, before, 1)?;
        check(s)?;
        if let Some(dst) = stamps {
            profile(s, pair, &plan, dst)?;
        } else if timed {
            let batch = (s.compute.state.sos_num - 1).min(64);
            let before = pair.read()?;
            let mut bells = Vec::new();
            let start = Instant::now();
            let mut left = TIMED;
            while left > 0 {
                let n = left.min(batch);
                bells.push(plan.launch(s, n)?.doorbell);
                left -= n;
            }
            let elapsed = start.elapsed().as_secs_f64();
            plan.verify(pair, before, TIMED)?;
            report_distribution("SCAL doorbell", bells);
            println!(
                "trains={TIMED} batch={batch} wall_us/WD={:.5} GB/s={:.2} patch={} skip={} per ARC",
                elapsed * 1e6 / f64::from(TIMED * end),
                (active * gold.b.len()) as f64 * f64::from(TIMED) / elapsed / 1e9,
                TIMED * active as u32,
                TIMED * (end - active as u32)
            );
        }
        check(s)
    })?;
    println!("PASS {layout:?} {input:?} exact + guards, counters, faults=0, mode=0");
    Ok(())
}

fn profile(s: &mut Session, pair: &Pair, plan: &Plan, dst: Span) -> Result<()> {
    let sample = |s: &mut Session| -> Result<_> {
        s.upload(dst, &[0; 512])?;
        let before = pair.read()?;
        let timing = plan.launch(s, 1)?;
        plan.verify(pair, before, 1)?;
        let data = s.download(dst)?;
        let ticks =
            [0, 128, 256, 384].map(|i| u64::from_le_bytes(data[i..i + 8].try_into().unwrap()));
        if ticks.contains(&0) || ticks[0] >= ticks[1] || ticks[2] >= ticks[3] {
            return Err(format!("invalid QMAN timestamps {ticks:?}").into());
        }
        Ok((timing.submitted, ticks))
    };
    let (start, first) = sample(s)?;
    std::thread::sleep(Duration::from_millis(50));
    let (end, last) = sample(s)?;
    let elapsed = last[0].checked_sub(first[0]).filter(|&v|v>0).ok_or("QMAN clock did not advance")?;
    let hz = elapsed as f64 / end.duration_since(start).as_secs_f64();
    let mut total = 0u64;
    for _ in 0..16 {
        let (_, t) = sample(s)?;
        total = total.checked_add(t[1].min(t[3]) - t[0].min(t[2])).ok_or("QMAN span overflow")?;
    }
    println!(
        "QMAN measured MHz={:.3} mean first-to-last start span us={:.5}",
        hz / 1e6,
        total as f64 * 1e6 / 16. / hz
    );
    Ok(())
}
