// SPDX-License-Identifier: MIT OR Apache-2.0
//! Run both local validators on one exchange schedule. No device or transport.
use super::*;
use std::io::Write;

fn tx(k: usize) -> Span {
    matrix(2 + 2 * k)
}
fn rx(k: usize) -> Span {
    matrix(3 + 2 * k)
}

fn schedule(count: usize, pair: bool, varied: bool) -> (ExchangePlan, Vec<Node>) {
    let steps: Vec<_> = (0..count)
        .map(|k| {
            ExchangeStepSpec::all_gather(
                vec![tx(k); 2],
                vec![vec![None, Some(rx(k))], vec![Some(rx(k)), None]],
            )
            .with_active_lanes(if varied {
                [7, 1, 6, 3, 4, 2, 5, 7][k]
            } else {
                7
            })
        })
        .collect();
    let mut plan =
        ExchangePlan::build(&[0, 2], &steps, &[matrix(0); 2], &[matrix(1); 2], 0).unwrap();
    if pair {
        plan = plan.with_two_in_flight().unwrap();
    }
    let mut nodes = Vec::new();
    for i in 0..count * 2 {
        let (signal, k) = if pair {
            (i < 2, i % 2)
        } else {
            (i % 2 == 0, i / 2)
        };
        let op = if signal {
            Operation::ExternalSignal(plan.signal_op(0, k).unwrap())
        } else {
            Operation::ExternalWait(plan.wait_op(0, k).unwrap())
        };
        nodes.push(Node {
            op,
            after: i.checked_sub(1).into_iter().collect(),
        });
    }
    (plan, nodes)
}

fn label(error: ExchangeError) -> String {
    use ExchangeError::*;
    let (tag, id) = match error {
        BadExchangeCount { count } => return format!("count{count}"),
        ExchangeOrder { exchange_id } => ("order", exchange_id),
        BadExchangeBank { exchange_id } => ("bank", exchange_id),
        BadExpectedArrivals { exchange_id } => ("arrivals", exchange_id),
        SendBufferReuseBeforeComplete { exchange_id } => ("send", exchange_id),
        ReceiveBufferReadBeforeWait { exchange_id } => ("read", exchange_id),
        ReceiveBufferReuseBeforeReaders { exchange_id } => ("receive", exchange_id),
        DagPlanMismatch { exchange_id } => ("plan", exchange_id),
        e => panic!("unexpected exchange result {e:?}"),
    };
    format!("{tag}{id}")
}

fn emit(out: &mut impl Write, input: &str, plan: &ExchangePlan, nodes: &[Node]) {
    let grants = [data()];
    let graph = GraphNodes::plain(nodes).reusing(&grants);
    let ordered = match validate::order(&graph, &[data()], commands(), &[], None, None, false, None) {
        Ok(_) => "ok".into(),
        Err(PacketError::Exchange(e)) => label(e),
        Err(e) => panic!("unexpected {e:?} for {input}"),
    };
    let matched = match plan.validate_dag(0, nodes) {
        Ok(()) => "ok".into(),
        Err(e) => label(e),
    };
    writeln!(out, "{input}\t{ordered}+{matched}").unwrap();
}

// A copy follows the first lo events and precedes all events from hi
// onwards. It is unordered with every event in [lo, hi).
fn matrix_cases(out: &mut impl Write, count: usize, pair: bool) {
    let (plan, events) = schedule(count, pair, false);
    let n = events.len();
    for k in 0..count {
        for (which, span) in [tx(k), rx(k)].into_iter().enumerate() {
            for write in [false, true] {
                let (from, to) = if write {
                    (matrix(40), span)
                } else {
                    (span, matrix(40))
                };
                let op =
                    Operation::Edma(EdmaTransfer::linear(from, to, 16384, Element::U32).unwrap());
                for lo in 0..=n {
                    for hi in lo..=n {
                        let mut nodes = events.clone();
                        if hi < n {
                            nodes[hi].after.push(n);
                        }
                        nodes.push(Node {
                            op: op.clone(),
                            after: lo.checked_sub(1).into_iter().collect(),
                        });
                        let row = format!(
                            "exchange {count} {} {k} {which} {} {lo} {hi}",
                            u8::from(pair),
                            u8::from(write)
                        );
                        emit(out, &row, &plan, &nodes);
                    }
                }
            }
        }
    }
}

// Each input carries the actual parent bits and signal/wait metadata.
// Only the plan's lane mask is supplied. Recompute its banks and counts.
fn protocol(out: &mut impl Write, count: usize, pair: bool, varied: bool) {
    use std::fmt::Write as _;
    let (plan, events) = schedule(count, pair, varied);
    let mut seen = std::collections::BTreeSet::new();
    let mut check = |p: &ExchangePlan, paired: bool, nodes: &[Node]| {
        let mut q = format!("protocol {count} {} {}", u8::from(paired), nodes.len());
        for (i, node) in nodes.iter().enumerate() {
            let parents = node.after.iter().fold(0usize, |v, &j| v | (1 << j));
            assert!(parents < (1 << i));
            match &node.op {
                Operation::ExternalSignal(s) => {
                    let [x, y, z] = s.trig_banks;
                    write!(
                        q,
                        " s {parents} {} {} {x} {y} {z}",
                        s.exchange_id, s.active_lanes
                    )
                    .unwrap();
                }
                Operation::ExternalWait(w) => {
                    write!(
                        q,
                        " w {parents} {} {} {}",
                        w.exchange_id, w.arr_bank, w.expected_arrivals
                    )
                    .unwrap();
                }
                _ => unreachable!(),
            }
        }
        for k in 0..count {
            write!(q, " {}", p.signal_op(0, k).unwrap().active_lanes).unwrap();
        }
        if seen.insert(q.clone()) {
            emit(out, &q, p, nodes);
        }
    };
    check(&plan, pair, &events);
    check(&plan, pair, &events[..events.len() - 1]);
    // An invalid wait ID is found before any per-step checks, even
    // with an invalid lane mask on the very first signal.
    let mut both = events.clone();
    let Operation::ExternalSignal(first) = &mut both[0].op else {
        unreachable!()
    };
    first.active_lanes = 0;
    let Operation::ExternalWait(last) = &mut both.last_mut().unwrap().op else {
        unreachable!()
    };
    last.exchange_id = count as u16;
    check(&plan, pair, &both);
    if count == 4 && !varied {
        // S0, S1, W0, W1 is a legal prefix only for a two-step pair.
        let mut reversed = events.clone();
        reversed.swap(1, 2);
        reversed[1].after = vec![0];
        reversed[2].after = vec![1];
        check(&plan, pair, &reversed);

        // Exchange IDs only. S0 and S3 have the same trigger banks,
        // W0 and W2 the same arrival bank. Only the buffer spans
        // distinguish the expected and supplied operations in the plan.
        let mut sends = events.clone();
        for (i, id) in [(0, 3), (6, 0)] {
            let Operation::ExternalSignal(s) = &mut sends[i].op else {
                unreachable!()
            };
            s.exchange_id = id;
        }
        check(&plan, pair, &sends);
        let mut receives = events.clone();
        for (i, id) in [(1, 2), (5, 0)] {
            let Operation::ExternalWait(w) = &mut receives[i].op else {
                unreachable!()
            };
            w.exchange_id = id;
        }
        check(&plan, pair, &receives);
    }
    if count == 2 {
        let (other, _) = schedule(count, !pair, varied);
        check(&other, !pair, &events);
        // Every forward edge subset on the four events, including
        // an absent path in each direction between S1 and W0.
        for edges in 0..64 {
            let mut nodes = events.clone();
            for (i, node) in nodes.iter_mut().enumerate().skip(1) {
                node.after = (0..i)
                    .filter(|j| edges & (1 << (i * (i - 1) / 2 + j)) != 0)
                    .collect();
            }
            check(&plan, pair, &nodes);
        }
    }
    for i in 0..events.len() {
        let mut nodes = events.clone();
        nodes[i].after.clear();
        check(&plan, pair, &nodes);
        let mut change = |op| {
            let mut nodes = events.clone();
            nodes[i].op = op;
            check(&plan, pair, &nodes);
        };
        match &events[i].op {
            Operation::ExternalSignal(s) => {
                for id in 0..=count as u16 {
                    change(Operation::ExternalSignal(ExternalSignal {
                        exchange_id: id,
                        ..s.clone()
                    }));
                }
                for mask in 0..=8 {
                    change(Operation::ExternalSignal(ExternalSignal {
                        active_lanes: mask,
                        ..s.clone()
                    }));
                }
                for lane in 0..3 {
                    for bank in 0..=3 {
                        let mut changed = s.clone();
                        changed.trig_banks[lane] = bank;
                        change(Operation::ExternalSignal(changed));
                    }
                }
            }
            Operation::ExternalWait(w) => {
                for id in 0..=count as u16 {
                    change(Operation::ExternalWait(ExternalWait {
                        exchange_id: id,
                        ..w.clone()
                    }));
                }
                for bank in 0..=2 {
                    change(Operation::ExternalWait(ExternalWait {
                        arr_bank: bank,
                        ..w.clone()
                    }));
                }
                for expected in [0, 1, 2, 3, 32767, 32768, 65535] {
                    change(Operation::ExternalWait(ExternalWait {
                        expected_arrivals: expected,
                        ..w.clone()
                    }));
                }
            }
            _ => unreachable!(),
        }
    }
}

#[test]
#[ignore = "exports local exchange order and plan decisions"]
fn writes_the_cases() {
    let mut out = Vec::new();
    for (count, pair) in [(2, false), (2, true), (4, false), (8, false)] {
        matrix_cases(&mut out, count, pair);
        for varied in [false, true] {
            protocol(&mut out, count, pair, varied);
        }
    }
    let mut questions = std::collections::BTreeSet::new();
    let mut placements = [0; 4];
    let mut graph = [0; 4];
    let mut plan = [0; 3];
    for line in std::str::from_utf8(&out).unwrap().lines() {
        let (q, answers) = line.split_once('\t').unwrap();
        assert!(questions.insert(q));
        let (g, p) = answers.split_once('+').unwrap();
        let class = |v: &str, tags: &[&str]| {
            tags.iter()
                .position(|&tag| v.trim_end_matches(char::is_numeric) == tag)
                .unwrap()
        };
        if q.starts_with("exchange ") {
            assert_eq!(p, "ok");
            placements[class(g, &["ok", "send", "read", "receive"])] += 1;
        } else {
            graph[class(g, &["ok", "order", "bank", "arrivals"])] += 1;
            plan[class(p, &["ok", "plan", "count"])] += 1;
        }
    }
    assert_eq!(placements, [3155, 756, 1031, 914]);
    assert_eq!(graph, [148, 639, 596, 96]);
    assert_eq!(plan, [177, 1294, 8]);
    std::fs::write(std::env::var_os("G2CF_CASES").unwrap(), out).unwrap();
}
