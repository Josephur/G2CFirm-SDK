// SPDX-License-Identifier: MIT OR Apache-2.0
//! Every order in which a late or absent contribution can meet the deadline and
//! the teardown of a four-card exchange.
//!
//! One exchange, one attempt. Card 3 is the slow one. The packet replay in
//! `prog_exchange/tests/missing_sender.rs` runs real encodings on a few orders.
//! This model drops the encodings and visits all orders. Two rules are assumed,
//! not shown: a destroyed QP delivers nothing, and a disarmed NIC monitor starts
//! no send. Both need evidence from cards.
use std::collections::{BTreeSet, VecDeque};

const CARDS: usize = 4;
const SLOW: usize = 3;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Sender {
    /// The send was issued. It may or may not be delivered.
    Wire,
    /// Compute has stopped before the trigger. It may or may not continue.
    Compute,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Bug {
    None,
    NoDeadline,
    /// Clear the counters while the connections still deliver.
    KeepQps,
    /// Clear the counters although one queue is still open.
    ClearUndrained,
    /// Take the drained queues for a finished exchange.
    DrainIsSuccess,
    /// Release waiting readers by hand without giving up on the exchange.
    ReleaseWhileRunning,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Owner { Running, Halted, QpsDead, Disarmed, Released, Success, Drained, NotDrained }

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Reader { Waiting, Valid, Discard }

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct State {
    owner: Owner,
    /// Card 3 has raised its trigger.
    signaled: bool,
    /// Bitmask of senders that reached each card.
    arrived: [u8; CARDS],
    reader: [Reader; CARDS],
    cleared: bool,
}

#[derive(Debug, Eq, PartialEq)]
enum Violation {
    /// An attempt ended with a success although data was missing or discarded.
    FalseSuccess,
    /// A reader took incomplete data while the exchange was still live.
    PartialRead,
    /// A write reached counters that a later owner takes to be zero.
    ArrivalAfterClear,
    /// A queue subtracts from a cleared counter, which resets the card.
    Underflow,
    /// The attempt never ends.
    Hang(Owner),
}

#[derive(Debug, Default, Eq, PartialEq)]
struct Outcomes { success: bool, drained: bool, not_drained: bool }

fn complete(s: &State, c: usize) -> bool { s.arrived[c] == 0b1111 & !(1 << c) }

fn next(s: &State, sender: Sender, absent: bool, bug: Bug) -> Result<Vec<State>, Violation> {
    let mut out = Vec::new();
    let mut step = |f: &dyn Fn(&mut State)| { let mut n = s.clone(); f(&mut n); out.push(n); };
    let qps = s.owner < Owner::QpsDead || bug == Bug::KeepQps;
    let armed = s.owner < Owner::Disarmed;

    // The slow card may continue at any time, also after teardown.
    if sender == Sender::Compute && !absent && !s.signaled {
        step(&|n| n.signaled = true);
    }
    for dst in 0..CARDS {
        for src in (0..CARDS).filter(|&src| src != dst && s.arrived[dst] & 1 << src == 0) {
            let sent = src != SLOW || !absent && s.signaled && (armed || sender == Sender::Wire);
            if sent && qps {
                if s.cleared { return Err(Violation::ArrivalAfterClear); }
                step(&|n| n.arrived[dst] |= 1 << src);
            }
        }
        // A stopped sender does not reach its own wait.
        if s.reader[dst] == Reader::Waiting && (dst != SLOW || s.signaled) {
            let by_hand = s.owner >= Owner::Released && s.owner != Owner::Success;
            if by_hand && s.cleared { return Err(Violation::Underflow); }
            if complete(s, dst) && s.owner < Owner::Released {
                step(&|n| n.reader[dst] = Reader::Valid);
            } else if by_hand {
                step(&|n| n.reader[dst] = Reader::Discard);
            } else if bug == Bug::ReleaseWhileRunning && s.owner == Owner::Running {
                return Err(Violation::PartialRead);
            }
        }
    }

    let all_read = s.reader.iter().all(|&r| r != Reader::Waiting);
    match s.owner {
        Owner::Running => {
            if all_read { step(&|n| n.owner = Owner::Success); }
            // The clock is free, so the deadline can fall between any two steps.
            if bug != Bug::NoDeadline { step(&|n| n.owner = Owner::Halted); }
        }
        Owner::Halted => step(&|n| n.owner = Owner::QpsDead),
        Owner::QpsDead => step(&|n| n.owner = Owner::Disarmed),
        Owner::Disarmed => step(&|n| n.owner = Owner::Released),
        Owner::Released => {
            if all_read {
                let end = if bug == Bug::DrainIsSuccess { Owner::Success } else { Owner::Drained };
                step(&|n| { n.owner = end; n.cleared = true; });
            }
            // The drain limit can expire on any queue that is still open.
            if !all_read {
                step(&|n| { n.owner = Owner::NotDrained; n.cleared = bug == Bug::ClearUndrained; });
            }
        }
        Owner::Success | Owner::Drained | Owner::NotDrained => {}
    }
    Ok(out)
}

fn explore(sender: Sender, absent: bool, bug: Bug) -> Result<(Outcomes, usize), Violation> {
    let first = State {
        owner: Owner::Running,
        signaled: sender == Sender::Wire,
        arrived: [0; CARDS],
        reader: [Reader::Waiting; CARDS],
        cleared: false,
    };
    let mut seen = BTreeSet::from([first.clone()]);
    let mut queue = VecDeque::from([first]);
    let mut outcomes = Outcomes::default();
    while let Some(s) = queue.pop_front() {
        match s.owner {
            Owner::Success => {
                if s.reader.iter().any(|&r| r != Reader::Valid) || (0..CARDS).any(|c| !complete(&s, c)) {
                    return Err(Violation::FalseSuccess);
                }
                outcomes.success = true;
            }
            Owner::Drained => outcomes.drained = true,
            Owner::NotDrained => outcomes.not_drained = true,
            _ => {}
        }
        let after = next(&s, sender, absent, bug)?;
        if after.is_empty() && s.owner < Owner::Success { return Err(Violation::Hang(s.owner)); }
        for n in after {
            // A verdict is final, whatever arrives or wakes up later.
            assert!(s.owner < Owner::Success || n.owner == s.owner);
            if seen.insert(n.clone()) { queue.push_back(n); }
        }
    }
    Ok((outcomes, seen.len()))
}

#[test]
fn every_order_of_late_or_absent_data_ends_safely() {
    for sender in [Sender::Wire, Sender::Compute] {
        let (late, states) = explore(sender, false, Bug::None).unwrap();
        println!("{sender:?} late: {states} states {late:?}");
        assert!(late.success && late.drained && late.not_drained);
        let (absent, states) = explore(sender, true, Bug::None).unwrap();
        println!("{sender:?} absent: {states} states {absent:?}");
        assert!(!absent.success && absent.not_drained);
        // Opening its fence frees a waiting card, but not one stopped earlier.
        assert_eq!(absent.drained, sender == Sender::Wire);
    }
}

#[test]
fn each_missing_safeguard_is_caught() {
    for (sender, absent, bug, expected) in [
        (Sender::Wire, true, Bug::NoDeadline, Violation::Hang(Owner::Running)),
        (Sender::Wire, false, Bug::KeepQps, Violation::ArrivalAfterClear),
        (Sender::Compute, false, Bug::ClearUndrained, Violation::Underflow),
        (Sender::Wire, true, Bug::DrainIsSuccess, Violation::FalseSuccess),
        (Sender::Wire, true, Bug::ReleaseWhileRunning, Violation::PartialRead),
    ] {
        assert_eq!(explore(sender, absent, bug), Err(expected), "{bug:?}");
    }
}
