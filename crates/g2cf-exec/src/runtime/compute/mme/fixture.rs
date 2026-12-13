// SPDX-License-Identifier: MIT OR Apache-2.0
//! Opt-in HL-225 qualification. The reference uses dense dot products and
//! rotates the columns of B to distinguish every selected bank member.
use super::*;
use crate::runtime::clock::{Bracket, read_clock};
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
        for (a, b) in before.iter().zip(pair.read()?) {
            if b.wd_seq != a.wd_seq.wrapping_add(1)
                || b.passthrough_count != a.passthrough_count.wrapping_add(1)
                || b.patched_count != a.patched_count
                || b.skipped_count != a.skipped_count
            {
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

fn train_markers(data: &[u8], clock: Bracket) -> Result<[u64; 4]> {
    if data.len() != 512 {
        return Err("incorrect MME trace size".into());
    }
    let mut ticks = [0u64; 4];
    for (tick, line) in ticks.iter_mut().zip(data.chunks_exact(128)) {
        if line[4..].iter().any(|&b| b != 0) {
            return Err("MME timestamp guard changed".into());
        }
        *tick = clock.lift(u32::from_le_bytes(line[..4].try_into()?))?;
    }
    for pair in ticks.chunks_exact(2) {
        let gap = pair[1].wrapping_sub(pair[0]);
        if gap == 0 || gap >= 1 << 63 {
            return Err(format!("invalid QMAN timestamps {ticks:?}").into());
        }
    }
    Ok(ticks)
}

fn train_delta(t: [u64; 4]) -> u64 {
    let earlier = |a: u64, b: u64| if b.wrapping_sub(a) < 1 << 63 { a } else { b };
    earlier(t[1], t[3]).wrapping_sub(earlier(t[0], t[2]))
}

fn profile(s: &mut Session, pair: &Pair, plan: &Plan, dst: Span) -> Result<()> {
    let sample = |s: &mut Session| -> Result<_> {
        s.upload(dst, &[0; 512])?;
        let before = pair.read()?;
        let start = read_clock(s)?;
        let timing = plan.launch(s, 1)?;
        let clock = Bracket::new(&start, &read_clock(s)?)?;
        plan.verify(pair, before, 1)?;
        let ticks = train_markers(&s.download(dst)?, clock)?;
        Ok((timing.submitted, ticks))
    };
    let (start, first) = sample(s)?;
    std::thread::sleep(Duration::from_millis(50));
    let (end, last) = sample(s)?;
    let hz = crate::trace::calibrate(first[0], last[0], end.duration_since(start))? as f64;
    if !(49_500_000.0..=50_500_000.0).contains(&hz) {
        return Err("invalid MME trace clock".into());
    }
    let mut total = 0u64;
    for _ in 0..16 {
        let (_, t) = sample(s)?;
        total = total
            .checked_add(train_delta(t))
            .ok_or("QMAN span overflow")?;
    }
    println!(
        "QMAN measured MHz={:.3} mean first-to-last start span us={:.5}",
        hz / 1e6,
        total as f64 * 1e6 / 16. / hz
    );
    Ok(())
}

#[cfg(test)]
mod trace_tests {
    use super::*;
    #[test]
    fn train_wrap_and_neighbor_guards() {
        let mut page = [0; 512];
        let read = |data: &[u8]| train_markers(data, Bracket::wrap_fixture());
        for (line, v) in page
            .chunks_exact_mut(128)
            .zip([u32::MAX - 2, 4, u32::MAX - 3, 7])
        {
            line[..4].copy_from_slice(&v.to_le_bytes());
        }
        assert_eq!(train_delta(read(&page).unwrap()), 8);
        assert!(read(&page[..511]).is_err());
        for index in [4, 127, 132, 260, 388, 511] {
            page[index] = 1;
            assert!(read(&page).is_err());
            page[index] = 0;
        }
        page[128..132].copy_from_slice(&(u32::MAX - 4).to_le_bytes());
        assert!(read(&page).is_err());
    }
}
