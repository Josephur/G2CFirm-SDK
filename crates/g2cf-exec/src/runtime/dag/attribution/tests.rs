// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use crate::{
    runtime::dag::{QueueProfile, SequenceProfile},
    trace::{self, Interval},
};
use std::time::{Duration, Instant};

const ZERO: u64 = u64::MAX - 12;

fn loc(program: usize, window: usize, dispatch: usize) -> Location<'static> {
    Location {
        program,
        window,
        dispatch,
        group: dispatch,
        tile: 0,
        nodes: &[4, 6],
    }
}

fn add(
    w: &mut Vec<WorkerInterval>,
    l: Location<'_>,
    engine: Engine,
    range: impl Fn(u32) -> (u64, u64),
) {
    let ranks = match engine {
        Engine::Mme => 2,
        Engine::Tpc => 24,
        Engine::Edma => 5,
        Engine::Pdma => unreachable!(),
    };
    for rank in 0..ranks {
        let (a, b) = range(rank);
        w.push(WorkerInterval {
            program: l.program,
            dispatch: l.dispatch,
            rank,
            interval: Interval {
                engine,
                start: ZERO.wrapping_add(a),
                end: ZERO.wrapping_add(b),
            },
        });
    }
}

#[test]
fn three_group_pairing_includes_copy_overlap_and_requires_all_five_ranks() {
    let labels = vec![loc(0, 0, 0), loc(0, 0, 1)];
    let mut w = vec![];
    add(&mut w, labels[0], Engine::Edma, |_| (3, 8));
    add(&mut w, labels[0], Engine::Mme, |_| (1, 10));
    add(&mut w, labels[0], Engine::Tpc, |_| (2, 11));
    add(&mut w, labels[1], Engine::Edma, |_| (9, 15));
    let c = coverage(&w);
    assert_eq!(c.union_ticks(Engine::Edma), 11);
    assert_eq!(c.ticks[7], 6);
    let (rows, shared, gaps) = account(labels.clone(), &w, &c).unwrap();
    assert!(gaps.is_empty());
    assert_eq!(rows[0].workers, 0..31);
    assert_eq!(rows[0].paired_ticks, 8);
    assert_eq!(rows[0].exclusive_ticks, 8);
    assert_eq!(rows[1].paired_ticks, 0);
    assert_eq!(rows[1].exclusive_ticks, 4);
    assert_eq!(shared, 2);
    for rank in 0..5 {
        let mut incomplete = w.clone();
        incomplete.remove(rank);
        assert!(account(labels.clone(), &incomplete, &coverage(&incomplete)).is_err());
    }
    for engine in [Engine::Pdma, Engine::Mme, Engine::Tpc] {
        let mut changed = w.clone();
        changed[0].interval.engine = engine;
        assert!(account(labels.clone(), &changed, &coverage(&changed)).is_err());
    }
}

fn coverage(w: &[WorkerInterval]) -> Coverage {
    trace::analyze(&w.iter().map(|w| w.interval).collect::<Vec<_>>()).unwrap()
}

#[test]
fn holes_shared_time_repeated_programs_and_raw_export() {
    let labels = vec![loc(0, 0, 0), loc(0, 0, 2), loc(0, 1, 3), loc(1, 0, 0)];
    let mut w = vec![];
    add(&mut w, labels[0], Engine::Mme, |r| {
        if r == 0 { (0, 2) } else { (3, 8) }
    });
    add(&mut w, labels[1], Engine::Tpc, |_| (5, 8));
    add(&mut w, labels[2], Engine::Mme, |_| (10, 14));
    add(&mut w, labels[2], Engine::Tpc, |_| (11, 15));
    add(&mut w, labels[3], Engine::Mme, |_| (17, 20));
    let c = coverage(&w);
    let (dispatches, shared_ticks, gaps) = account(labels, &w, &c).unwrap();
    assert_eq!(shared_ticks, 3);
    assert_eq!(dispatches[0].span, 0..8);
    assert_eq!(dispatches[0].covered_ticks, 7);
    assert_eq!(dispatches[0].exclusive_ticks, 4);
    assert_eq!(dispatches[1].exclusive_ticks, 0);
    assert_eq!(dispatches[2].paired_ticks, 3);
    assert_eq!(dispatches[2].exclusive_ticks, 5);
    assert_eq!(dispatches[2].workers, 26..52);
    assert_eq!(
        gaps,
        [
            QueueGap {
                boundary: Boundary::WithinWindow,
                ticks: 2..3,
                before: vec![0],
                after: vec![0]
            },
            QueueGap {
                boundary: Boundary::BetweenWindows,
                ticks: 8..10,
                before: vec![0, 1],
                after: vec![2]
            },
            QueueGap {
                boundary: Boundary::BetweenPrograms,
                ticks: 15..17,
                before: vec![2],
                after: vec![3]
            },
        ]
    );
    let capture = QueueCapture {
        device_ticks: [ZERO - 1, 10],
        host_ns: [1, 2],
        queues: QueueProfile {
            profile: SequenceProfile {
                started: Instant::now(),
                wall: Duration::ZERO,
                validation: Duration::ZERO,
                runs: vec![],
            },
            workers: w,
            coverage: c,
        },
    };
    let a = AttributedQueues {
        capture,
        dispatches,
        shared_ticks,
        gaps,
    };
    let mut output = Vec::new();
    a.write_workers_tsv(&mut output).unwrap();
    let data = String::from_utf8(output).unwrap();
    assert_eq!(data.lines().count(), 55);
    assert!(
        data.lines()
            .skip(1)
            .all(|row| row.split('\t').count() == 10)
    );
    assert!(data.ends_with("1\t0\t0\t0\t0\t4,6\tMme\t1\t4\t7\n"));
}

#[test]
fn tie_at_drain_is_allowed_overlap_and_invalid_inputs_are_rejected() {
    let l = vec![loc(0, 0, 0), loc(0, 1, 2)];
    let mut w = vec![];
    add(&mut w, l[0], Engine::Mme, |_| (1, 5));
    add(&mut w, l[1], Engine::Tpc, |_| (5, 9));
    let c = coverage(&w);
    assert!(account(l.clone(), &w, &c).unwrap().2.is_empty());
    assert!(account(l.clone(), &w[1..], &c).is_err());
    assert!(account(l.clone(), &w[..25], &c).is_err());
    assert!(account(vec![l[0]], &w, &c).is_err());
    let mut changed = w.clone();
    changed[2].interval.start = ZERO + 4;
    assert!(account(l.clone(), &changed, &coverage(&changed)).is_err());
    let mut changed = w.clone();
    changed[2].rank = 1;
    assert!(account(l.clone(), &changed, &c).is_err());
    let mut changed = w.clone();
    changed[1].interval.engine = Engine::Edma;
    assert!(account(l.clone(), &changed, &c).is_err());
    let mut bad = c;
    bad.ticks[1] += 1;
    assert!(account(l, &w, &bad).is_err());
}

#[test]
fn per_tick_oracle_for_nested_ranks_simultaneous_starts_and_wraps() {
    // Independent reference paints one bitmap per dispatch per clock tick.
    for seed in 0..97u64 {
        let mut state = seed;
        let mut w = vec![];
        let ids = (0..9).map(|i| loc(0, 0, 2 * i)).collect::<Vec<_>>();
        let mut oracle = [[0usize; 72]; 9];
        for (i, &label) in ids.iter().enumerate() {
            for (e, count) in [(Engine::Mme, 2), (Engine::Tpc, 24), (Engine::Edma, 5)] {
                if (1 + i % 7) & e.mask() == 0 {
                    continue;
                }
                for rank in 0..count {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let start = 6 * i + ((state >> 32) % 9) as usize;
                    let end = start + 1 + ((state >> 48) % 12) as usize;
                    for mask in &mut oracle[i][start..end] {
                        *mask |= e.mask();
                    }
                    w.push(WorkerInterval {
                        program: 0,
                        dispatch: label.dispatch,
                        rank,
                        interval: Interval {
                            engine: e,
                            start: ZERO.wrapping_add(start as u64),
                            end: ZERO.wrapping_add(end as u64),
                        },
                    })
                }
            }
        }
        let (d, shared, _) = account(ids, &w, &coverage(&w)).unwrap();
        let owners = |t: usize| oracle.iter().filter(|r| r[t] != 0).count();
        assert_eq!(shared, (0..72).filter(|&t| owners(t) > 1).count() as u64);
        for (row, refdata) in d.iter().zip(oracle.iter()) {
            assert_eq!(
                row.covered_ticks,
                refdata.iter().filter(|&&v| v != 0).count() as u64
            );
            assert_eq!(
                row.paired_ticks,
                refdata.iter().filter(|&&v| v & 3 == 3).count() as u64
            );
            assert_eq!(
                row.exclusive_ticks,
                (0..72)
                    .filter(|&t| refdata[t] != 0 && owners(t) == 1)
                    .count() as u64
            );
        }
    }
}
