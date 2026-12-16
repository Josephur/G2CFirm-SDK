// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

fn ns(n: u64) -> Duration {
    Duration::from_nanos(n)
}

fn fixture() -> (SequenceProfile, Vec<(u32, Timing)>) {
    let started = Instant::now();
    let event = |end: u32, t: u64, len: u64| {
        (
            end,
            Timing {
                submitted: started + ns(t),
                completed: started + ns(t + len),
                drained: ns(len),
                doorbell: ns(3),
            },
        )
    };
    let calls = vec![
        event(4, 10, 10),
        event(6, 27, 33),
        event(4, 91, 10),
        event(6, 108, 33),
    ];
    let run = ProfiledRun {
        report: RunReport {
            sobs: [0; 8],
            compute_increments: 6,
            doorbell: ns(6),
            submit_to_drain: ns(43),
            mme_patched: 0,
            mme_skipped: 0,
            mme_passthrough: 0,
        },
        host: RunProfile {
            inter_window_gap: ns(7),
            ..Default::default()
        },
        device: None,
    };
    let mut runs = vec![run, run];
    // Cursor reset belongs to setup, not to the second program's dispatch range.
    runs[1].report.compute_increments += 1;
    runs[1].host.mme_reset = ns(11);
    (
        SequenceProfile {
            started,
            wall: ns(142),
            validation: ns(1),
            runs,
        },
        calls,
    )
}

#[test]
fn occurrence_cuts_reset_and_handoffs() {
    let (p, events) = fixture();
    let v = collect([vec![4, 2], vec![4, 2]].into_iter(), &p, &events).unwrap();
    assert_eq!(v.len(), 4);
    assert_eq!(v[1].dispatches, 4..6);
    assert_eq!(v[2].dispatches, 0..4);
    assert_eq!((v[3].program, v[3].window), (1, 1));
    assert_eq!(v[2].submitted - v[1].completed, ns(31));
    assert_eq!(v[3].submitted - v[2].completed, ns(7));
    assert_eq!(p.wall - v[3].completed, ns(1));
    assert_eq!(v[3].doorbell, ns(3));
}

#[test]
fn missing_extra_reordered_or_misattributed_records_fail() {
    let (p, mut e) = fixture();
    let normal = || [vec![4, 2], vec![4, 2]].into_iter();
    assert!(collect(normal(), &p, &e[..3]).is_err());
    assert!(collect([vec![4, 2]].into_iter(), &p, &e).is_err());
    assert!(collect([vec![2, 4], vec![4, 2]].into_iter(), &p, &e).is_err());
    assert!(collect([vec![0, 6], vec![4, 2]].into_iter(), &p, &e).is_err());
    e.push(e[0]);
    assert!(collect(normal(), &p, &e).is_err());
    e.pop();
    e.swap(0, 2);
    assert!(collect(normal(), &p, &e).is_err());
}

#[test]
fn bounds_doorbell_and_all_totals_are_independent_checks() {
    let normal = || [vec![4, 2], vec![4, 2]].into_iter();
    for case in 0..9 {
        let (mut p, mut e) = fixture();
        match case {
            0 => p.started += ns(11),
            1 => p.wall = ns(140),
            2 => e[1].1.completed -= ns(1),
            3 => {
                e[0].1.doorbell = ns(11);
                p.runs[0].report.doorbell = ns(14);
            }
            4 => p.runs[0].report.doorbell += ns(1),
            5 => p.runs[1].host.inter_window_gap += ns(1),
            6 => p.runs[1].report.submit_to_drain += ns(1),
            7 => {
                for (_, t) in &mut e[2..] {
                    t.submitted -= ns(32);
                    t.completed -= ns(32);
                }
            }
            _ => e[3].1.completed = e[3].1.submitted - ns(1),
        }
        assert!(collect(normal(), &p, &e).is_err(), "case {case}");
    }
}
