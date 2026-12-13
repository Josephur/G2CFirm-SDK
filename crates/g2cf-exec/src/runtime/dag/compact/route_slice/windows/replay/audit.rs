// SPDX-License-Identifier: MIT OR Apache-2.0
//! Independent fixture checks, outside the three measured calls.
use super::*;

// Derive counts from the operations in each stage, independent of the
// marker layout. Every work list must have all ranks in the original order.
pub(super) fn check(q: &QueueProfile) -> Result<()> {
    let tables = q.profile.runs.len();
    if !matches!(tables, 1 | 5 | 20) {
        return Err("unexpected table count".into());
    }
    let stages = STAGES / tables;
    check_lists(
        q,
        (0..tables).map(|program| {
            let range = program * stages..(program + 1) * stages;
            [
                range.clone().map(|i| prefix(i) + 2).sum::<usize>(),
                range.map(|i| extra(i) + 1).sum::<usize>(),
            ]
        }),
    )
}

pub(in super::super) fn check_lists(
    q: &QueueProfile,
    programs: impl ExactSizeIterator<Item = [usize; 2]>,
) -> Result<()> {
    if programs.len() != q.profile.runs.len() {
        return Err("queue program count".into());
    }
    let mut remaining = q.workers.as_slice();
    for (program, expected) in programs.enumerate() {
        let mut counts = [0usize; 2];
        let mut last = [None; 2];
        while let Some(w) = remaining.first().filter(|w| w.program == program) {
            let engine = w.interval.engine;
            let ranks = match engine {
                Engine::Mme => 2,
                Engine::Tpc => 24,
                _ => return Err("unexpected DMA sample".into()),
            };
            let group = engine as usize;
            if last[group].is_some_and(|d| d >= w.dispatch)
                || remaining.len() < ranks
                || remaining[..ranks].iter().enumerate().any(|(rank, r)| {
                    r.program != program
                        || r.dispatch != w.dispatch
                        || r.interval.engine != engine
                        || r.rank != rank as u32
                })
            {
                return Err("missing, duplicate or reordered worker".into());
            }
            last[group] = Some(w.dispatch);
            counts[group] += 1;
            remaining = &remaining[ranks..];
        }
        if counts != expected {
            return Err(
                format!("program {program} lists {counts:?}, expected {expected:?}").into(),
            );
        }
    }
    if !remaining.is_empty() {
        return Err("extra worker samples".into());
    }
    check_coverage(&q.workers, &q.coverage)
}

// Merge whole ranges by start. This uses neither endpoint events nor
// the accelerated coalescer. Inclusion-exclusion gives all four bins.
fn check_coverage(workers: &[WorkerInterval], c: &trace::Coverage) -> Result<()> {
    let union = |group: Option<Engine>| -> Result<Vec<Range<u64>>> {
        let mut intervals = Vec::new();
        for t in workers.iter().map(|w| w.interval) {
            if group.is_some_and(|g| g != t.engine) {
                continue;
            }
            let a = t.start.wrapping_sub(c.origin);
            let b = t.end.wrapping_sub(c.origin);
            if a >= b || b > c.span_ticks || c.span_ticks >= 1 << 63 {
                return Err("worker outside reported span".into());
            }
            intervals.push((a, b));
        }
        intervals.sort_unstable();
        let mut merged: Vec<Range<u64>> = Vec::new();
        for (a, b) in intervals {
            if let Some(prev) = merged.last_mut().filter(|r| r.end >= a) {
                prev.end = prev.end.max(b);
            } else {
                merged.push(a..b);
            }
        }
        Ok(merged)
    };
    let total = |ranges: &[Range<u64>]| ranges.iter().map(|r| r.end - r.start).sum::<u64>();
    let all = union(None)?;
    let covered = total(&all);
    let mme = total(&union(Some(Engine::Mme))?);
    let tpc = total(&union(Some(Engine::Tpc))?);
    let gaps = all.windows(2).map(|pair| pair[0].end..pair[1].start);
    if all.first().is_none_or(|r| r.start != 0)
        || all.last().is_none_or(|r| r.end != c.span_ticks)
        || !gaps.eq(c.gaps.iter().cloned())
        || c.ticks[..4]
            != [
                c.span_ticks - covered,
                covered - tpc,
                covered - mme,
                mme + tpc - covered,
            ]
        || c.ticks[4..].iter().any(|&n| n != 0)
    {
        return Err("queue masks or gaps differ from independent range unions".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independent_masks_and_gap_endpoints_across_wrap() {
        let start = u64::MAX - 3;
        let input = [
            (Engine::Tpc, 2, 7),
            (Engine::Mme, 0, 4),
            (Engine::Mme, 8, 12),
            (Engine::Mme, 0, 3),
        ];
        let workers = input.map(|(engine, a, b)| WorkerInterval {
            program: 0,
            dispatch: 0,
            rank: 0,
            interval: trace::Interval {
                engine,
                start: start.wrapping_add(a),
                end: start.wrapping_add(b),
            },
        });
        let mut c = trace::analyze(&workers.map(|w| w.interval)).unwrap();
        check_coverage(&workers, &c).unwrap();
        for i in 0..16 {
            c.ticks[i] += 1;
            assert!(check_coverage(&workers, &c).is_err());
            c.ticks[i] -= 1;
        }
        c.gaps[0] = 6..7;
        assert!(check_coverage(&workers, &c).is_err());
    }
}
