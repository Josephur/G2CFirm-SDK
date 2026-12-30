// SPDX-License-Identifier: MIT OR Apache-2.0
//! No device or fake pointers. Use real resident slots, eDMA programs and
//! queue decisions. The adapter supplies borrow scope, credit targets,
//! device results and the routing of failures. See docs/results/dag-session.md.
use super::super::tests::{make_state, prepare_offline};
use super::*;
use crate::{packets::dag::EdmaTransfer, tpc::Element};
use std::fmt::Write;
use std::io::Write as _;

#[derive(Clone, Copy)]
struct Request {
    op: u64,
    owner: u64,
    generation: u64,
    id: u64,
    slot: usize,
    bank: FlightBank,
    src: usize,
    dst: usize,
    target: u64,
    fail: u64,
    callback_error: bool,
}

struct Trace {
    state: ResidentState,
    buffers: [ResidentBuffer; 8],
    programs: [Option<PreparedFlight>; 2],
    invalid: PreparedDag,
    queue: VecDeque<(usize, Flight)>,
    opened: bool,
    closing: bool,
    closed: bool,
    failed: bool,
    last: u64,
    input: String,
    output: String,
    count: usize,
}

fn copy(src: Span, dst: Span) -> Node {
    let copy = EdmaTransfer::linear(src, dst, 128, Element::U8).unwrap();
    Node {
        op: Operation::Edma(copy),
        after: vec![],
    }
}

fn refusal(error: Box<dyn std::error::Error>) -> u64 {
    match error.to_string().as_str() {
        "outside borrow" => 1,
        "DAG session tainted by previous hardware or transfer error" => 2,
        "foreign PreparedDag handle" | "foreign resident buffer handle" => 3,
        "stale PreparedDag from prior command-pool generation" => 4,
        "released or invalid PreparedDag command slot" | "occupied" => 5,
        "two outstanding flights" => 6,
        "flight SOB bank already in use" => 7,
        "in-flight memory dependency" | "host transfer overlaps in-flight access" => 8,
        "slot id overflow" | "program generation overflow" | "CG wrap" => 9,
        "foreign, stale or out-of-order flight" => 10,
        "device" => 11,
        "preflight" => 12,
        "callback" => 13,
        other => panic!("unexpected refusal {other}"),
    }
}

impl Trace {
    fn new(generation: u64, next: u64, last: u64) -> Self {
        let mut state = make_state(4 << 20, MIN_SHARED_BYTES);
        // Use a deterministic owner regardless of test order.
        state.owner_id = 7;
        let buffers =
            std::array::from_fn(|_| state.alloc_data(Memory::Hbm, 128, CACHE_LINE).unwrap());
        let mut invalid =
            prepare_offline(&mut state, &[copy(buffers[0].span(), buffers[1].span())]).unwrap();
        state.reset_programs().unwrap();
        invalid.pages = 0;
        state.generation = generation;
        state.next_slot_id = next;
        Self {
            state,
            buffers,
            programs: [None, None],
            invalid,
            queue: VecDeque::new(),
            opened: false,
            closing: false,
            closed: false,
            failed: false,
            last,
            input: format!("7 {generation} {next} {last}"),
            output: String::new(),
            count: 0,
        }
    }

    fn request(&self, op: u64, slot: usize) -> Request {
        let slot_id = self.programs[slot]
            .as_ref()
            .map_or(0, |p| p.program.slot_id);
        Request {
            op,
            slot,
            owner: self.state.owner_id,
            generation: self.state.generation,
            id: slot_id,
            bank: if slot == 0 {
                FlightBank::A
            } else {
                FlightBank::B
            },
            src: slot * 2,
            dst: slot * 2 + 1,
            target: if op == 5 {
                self.queue.front().map_or(0, |q| q.1.target)
            } else {
                self.last.saturating_add(1)
            },
            fail: 0,
            callback_error: false,
        }
    }

    fn phase(&self) -> u64 {
        if self.closed {
            5
        } else if !self.opened {
            0
        } else if self.closing {
            3
        } else if self.state.tainted {
            4
        } else if !self.queue.is_empty() {
            2
        } else {
            1
        }
    }

    fn pending(&self) -> VecDeque<Pending<'_>> {
        self.queue
            .iter()
            .map(|&(slot, flight)| Pending {
                plan: self.programs[slot].as_ref().unwrap(),
                flight,
                submitted: Instant::now(),
                doorbell: Duration::ZERO,
            })
            .collect()
    }

    // Present even stale handles to the shipped checks, without leaking
    // the forged fields into the next request or the command-page ledger.
    fn validate(&mut self, e: Request) -> Result<()> {
        let p = self.programs[e.slot]
            .as_mut()
            .map_or(&mut self.invalid, |p| &mut p.program);
        let saved = (p.owner_id, p.generation, p.slot_id);
        (p.owner_id, p.generation, p.slot_id) = (e.owner, e.generation, e.id);
        let result = self.state.validate_sequence(&[p]).and_then(|()| {
            if e.op == 4 || e.op == 11 {
                self.state.check_replay_writes(&[p])
            } else {
                Ok(())
            }
        });
        (p.owner_id, p.generation, p.slot_id) = saved;
        result
    }

    // A failed operation enters abort. Keep the projected queue until
    // each completion has been observed, even on a late drain.
    fn fault(&mut self) -> Result<()> {
        self.closing = !self.queue.is_empty();
        self.failed = true;
        self.state.taint();
        Err("device".into())
    }

    fn apply(&mut self, e: Request) -> Result<()> {
        // Index relative to this operation. An earlier refusal skips all
        // calls, even when the request includes a fault.
        let calls = sites(e.op, self.queue.len());
        let fault = || {
            if e.fail == 0 {
                None
            } else {
                Some(calls[e.fail as usize - 1])
            }
        };
        if self.closed {
            return Err("outside borrow".into());
        }
        if !self.opened {
            if e.op != 0 {
                return Err("outside borrow".into());
            }
            if fault().is_some() {
                self.closed = true;
                return Err("device".into());
            }
            self.opened = true;
            return Ok(());
        }
        if e.op == 10 && self.queue.is_empty() {
            self.closed = true;
            return if fault().is_none() {
                Ok(())
            } else {
                Err("device".into())
            };
        }
        let callback = || {
            if e.callback_error {
                Err("callback".into())
            } else {
                Ok(())
            }
        };
        if e.op == 9 && self.queue.is_empty() {
            return scope_result(callback(), self.state.check_healthy());
        }
        // Prepared handles, waits, transfers and reset have their own
        // shipped health checks. Do not mask their first refusal.
        if !self.closing && !matches!(e.op, 2..=5 | 7 | 8 | 11 | 12) {
            self.state.check_healthy()?;
        }
        if e.op == 6 {
            return Ok(());
        }
        if self.closing {
            if e.op != 14 {
                return Err("outside borrow".into());
            }
            let front = self.queue.front().unwrap().1;
            if !self.state.tainted {
                check_wait(&self.state, &self.pending(), front)?;
            }
            self.queue.pop_front();
            self.closing = !self.queue.is_empty();
            let drain = if fault().is_some() {
                self.fault()
            } else {
                Ok(())
            };
            if self.closing {
                return drain;
            }
            return scope_result(callback(), drain.and_then(|()| self.state.check_healthy()));
        }
        // Only operations on the scoped FlightQueue can run while it holds
        // the owner. Rust excludes the other calls at compile time.
        if !self.queue.is_empty() && !matches!(e.op, 4..=9) {
            return Err("outside borrow".into());
        }
        match e.op {
            1 => {
                if self.programs[e.slot].is_some() {
                    return Err("occupied".into());
                }
                if matches!(fault(), Some("verify cluster" | "encode")) {
                    return Err("preflight".into());
                }
                if fault().is_some() {
                    return self.fault();
                }
                let node = copy(self.buffers[e.src].span(), self.buffers[e.dst].span());
                let accesses = packets::dag::flight_accesses(
                    std::slice::from_ref(&node),
                    &self.state.data_buffers,
                )?;
                let program = prepare_offline(&mut self.state, &[node])?;
                self.programs[e.slot] = Some(PreparedFlight {
                    bank: e.bank,
                    program,
                    accesses,
                });
            }
            2 => {
                self.validate(e)?;
                self.state
                    .release_prepared(self.programs[e.slot].take().unwrap().program)?;
            }
            3 => {
                self.state.reset_programs()?;
                self.programs = [None, None];
            }
            4 => {
                self.validate(e)?;
                let plan = self.programs[e.slot].as_ref().unwrap();
                let how = admit(&self.pending(), plan, 128)?;
                assert_eq!(matches!(how, Admission::Begin), self.queue.is_empty());
                if e.target <= self.last {
                    return Err("CG wrap".into());
                }
                if matches!(fault(), Some("verify cluster" | "encode")) {
                    return Err("preflight".into());
                }
                if fault().is_some() {
                    return self.fault();
                }
                self.queue.push_back((
                    e.slot,
                    Flight {
                        owner: e.owner,
                        target: e.target,
                    },
                ));
                self.last = e.target;
            }
            5 => {
                let flight = Flight {
                    owner: e.owner,
                    target: e.target,
                };
                check_wait(&self.state, &self.pending(), flight)?;
                if fault().is_some() {
                    return self.fault();
                }
                self.queue.pop_front();
            }
            7 | 8 => {
                let mut buffer = self.buffers[e.src];
                buffer.owner_id = e.owner;
                let span = self.state.check_data_transfer(buffer, 0, 128)?;
                check_transfer(&self.pending(), span, e.op == 7)?;
                if fault().is_some() {
                    return self.fault();
                }
            }
            9 => self.closing = !self.queue.is_empty(),
            11 | 12 => {
                self.validate(e)?;
                if fault().is_some() {
                    return self.fault();
                }
            }
            13 => {
                if fault().is_some() {
                    return self.fault();
                }
            }
            _ => return Err("outside borrow".into()),
        }
        Ok(())
    }

    fn push(&mut self, e: Request) -> u64 {
        let answer = self.apply(e).err().map_or(0, refusal);
        // False until a device call fails, then true for good.
        assert_eq!(self.state.is_tainted(), self.failed);
        let id = |i: usize| self.programs[i].as_ref().map_or(0, |p| p.program.slot_id);
        let target = |i: usize| self.queue.get(i).map_or(0, |q| q.1.target);
        write!(
            self.input,
            " {} {} {} {} {} {} {} {} {} {} {}",
            e.op,
            e.owner,
            e.generation,
            e.id,
            e.slot,
            e.bank as u8,
            e.src,
            e.dst,
            e.target,
            e.fail,
            e.callback_error as u8
        )
        .unwrap();
        write!(
            self.output,
            "{answer} {} {} {} {} {} {} {} {} {}|",
            self.phase(),
            self.state.generation,
            self.state.next_slot_id,
            id(0),
            id(1),
            target(0),
            target(1),
            self.last,
            self.state.tainted as u8
        )
        .unwrap();
        self.count += 1;
        answer
    }

    fn send(&mut self, op: u64, slot: usize) -> u64 {
        self.push(self.request(op, slot))
    }

    fn finish(self, out: &mut impl std::io::Write) -> usize {
        let (header, events) = self
            .input
            .split_at(self.input.match_indices(' ').nth(3).unwrap().0);
        writeln!(out, "{header} {}{events}\t{}", self.count, self.output).unwrap();
        self.count
    }
}

// Each row is a sequence of fallible boundaries at the session layer.
// A failed preflight returns before publication. An admitted device error
// taints the owner. The driver never opens a device.
fn sites(op: u64, pending: usize) -> &'static [&'static str] {
    match op {
        0 => &["acquire", "initialize"],
        1 => &[
            "verify cluster",
            "configure bank",
            "upload image",
            "read image",
            "upload table",
            "read table",
            "read passthrough zero",
        ],
        4 if pending == 0 => &["read counters", "prepare MME", "encode", "issue"],
        4 => &["encode", "credit wait", "issue"],
        5 if pending == 2 => &["wait", "read bank", "clear bank"],
        5 => &[
            "wait",
            "read bank",
            "clear bank",
            "verify boundary",
            "check progress",
        ],
        7 => &["upload pieces"],
        8 => &["read pieces"],
        10 => &[
            "end uploads",
            "poll report",
            "evict profiles",
            "restore",
            "close",
            "unload",
        ],
        11 => &[
            "finish uploads",
            "read counters",
            "prepare MME",
            "encode sequence",
            "submit prefix",
            "check prefix window",
            "check prefix progress",
            "submit",
            "verify boundary",
            "check progress",
        ],
        12 => &["read image", "read table"],
        13 => &["finish uploads", "audit"],
        14 => &["settle"],
        _ => &[],
    }
}

fn faults(mut emit: impl FnMut(Trace)) {
    for op in [0, 1, 4, 5, 7, 8, 10, 11, 12, 13, 14] {
        let depths: &[usize] = match op {
            4 => &[0, 1],
            5 | 14 => &[1, 2],
            7 | 8 => &[0, 1, 2],
            _ => &[0],
        };
        for &depth in depths {
            for at in 0..sites(op, depth).len() {
                let mut t = Trace::new(1, 1, 0);
                if op != 0 {
                    assert_eq!(t.send(0, 0), 0);
                    if op != 1 {
                        assert_eq!(t.send(1, 0), 0);
                        assert_eq!(t.send(1, 1), 0);
                    }
                    for i in 0..depth {
                        assert_eq!(t.send(4, i), 0);
                    }
                    if op == 14 {
                        assert_eq!(t.send(9, 0), 0);
                    }
                }
                let mut e = t.request(op, usize::from(op == 4 && depth == 1));
                if matches!(op, 7 | 8) {
                    e.src = 7;
                }
                e.fail = (at + 1) as u64;
                assert!(
                    matches!(t.push(e), 11 | 12),
                    "site {}",
                    sites(op, depth)[at]
                );
                t.send(6, 0);
                t.send(2, 0);
                t.send(9, 0);
                while t.closing {
                    let code = t.send(14, 0);
                    assert_eq!(code, if t.state.tainted && !t.closing { 2 } else { 0 });
                }
                if t.state.tainted && !t.closed {
                    for op in [2, 3, 4, 5, 7, 8, 11, 12] {
                        assert_eq!(t.send(op, 0), 2);
                    }
                }
                t.send(4, 0);
                t.send(10, 0);
                t.send(0, 0);
                emit(t);
            }
        }
    }
}

fn generate(mut emit: impl FnMut(Trace)) {
    faults(&mut emit);
    // Even an empty borrow reports the first error. If the callback
    // swallowed a failed upload, the final health check still refuses.
    for failed in [false, true] {
        let mut t = Trace::new(1, 1, 0);
        assert_eq!(t.send(0, 0), 0);
        let mut upload = t.request(7, 0);
        upload.fail = u64::from(failed);
        assert_eq!(t.push(upload), if failed { 11 } else { 0 });
        assert_eq!(t.send(9, 0), if failed { 2 } else { 0 });
        let mut end = t.request(9, 0);
        end.callback_error = true;
        assert_eq!(t.push(end), 13);
        t.send(10, 0);
        emit(t);
    }
    for failed in [false, true] {
        let mut t = Trace::new(1, 1, 0);
        for op in [0, 1, 4, 9] {
            assert_eq!(t.send(op, 0), 0);
        }
        let mut e = t.request(14, 0);
        e.callback_error = true;
        e.fail = u64::from(failed);
        assert_eq!(t.push(e), 13);
        assert_eq!(t.state.tainted, failed);
        t.send(2, 0);
        t.send(10, 0);
        emit(t);
    }
    // Lose the first ticket, try a foreign handle and an out-of-order
    // wait before a selected device failure, then settle both in order.
    let mut t = Trace::new(1, 1, 0);
    for (op, slot) in [(0, 0), (1, 0), (1, 1), (4, 0), (6, 0), (4, 1)] {
        assert_eq!(t.send(op, slot), 0);
    }
    let mut e = t.request(4, 0);
    e.owner += 1;
    e.generation = 0;
    e.fail = 1;
    assert_eq!(t.push(e), 3);
    let mut e = t.request(5, 0);
    e.target = t.last;
    e.fail = 1;
    assert_eq!(t.push(e), 10);
    assert_eq!(t.send(9, 0), 0);
    assert_eq!(t.send(14, 0), 0);
    assert_eq!(t.send(14, 0), 0);
    assert_eq!(t.send(10, 0), 0);
    emit(t);
    for (generation, next, last) in [
        (1, 1, 0),
        (u64::MAX - 1, 1, 0),
        (1, u64::MAX - 1, 0),
        (1, 1, u64::MAX - 1),
    ] {
        let mut t = Trace::new(generation, next, last);
        for (op, slot) in [
            (0, 0),
            (1, 0),
            (1, 1),
            (4, 0),
            (4, 1),
            (6, 0),
            (2, 0),
            (3, 0),
            (10, 0),
            (9, 0),
            (14, 0),
            (14, 0),
            (3, 0),
            (3, 0),
            (10, 0),
        ] {
            t.send(op, slot);
        }
        emit(t);
    }
    let mut seed = 0x420e_89db_2064_3c1du64;
    let mut pick = |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    for _ in 0..64 {
        let mut t = Trace::new(1, 1, 0);
        t.send(0, 0);
        for _ in 0..2048 {
            let i = pick(2) as usize;
            let op = if t.closing {
                if pick(3) == 0 { 4 } else { 14 }
            } else if t.queue.is_empty() && t.programs[i].is_none() && pick(4) != 0 {
                1
            } else {
                let ops = [1, 2, 3, 4, 4, 4, 4, 4, 5, 5, 5, 6, 7, 8, 9, 10, 11, 12, 13];
                let op = ops[pick(ops.len() as u64) as usize];
                if op == 10 && t.queue.is_empty() {
                    11
                } else {
                    op
                }
            };
            let mut e = t.request(op, i);
            if pick(7) == 0 {
                e.owner = u64::MAX;
            }
            if pick(6) == 0 {
                e.generation -= 1;
            }
            if pick(8) == 0 {
                e.id = t.state.next_slot_id;
            }
            if pick(4) == 0 {
                e.bank = FlightBank::A;
            }
            e.src = pick(8) as usize;
            e.dst = (e.src + 1 + pick(7) as usize) % 8;
            if op == 5 && pick(3) == 0 {
                e.target = t.last;
            }
            if pick(9) == 0 {
                e.target = 0;
            }
            t.push(e);
        }
        t.send(9, 0);
        while t.closing {
            t.send(14, 0);
        }
        t.send(10, 0);
        emit(t);
    }
}

// Every push compares the predicate with the injected faults.
#[test]
fn every_device_fault_taints_its_session_for_good() {
    let (mut tainted, mut other) = (0, 0);
    faults(|t| {
        if t.state.is_tainted() {
            tainted += 1;
        } else {
            other += 1;
        }
    });
    // The other faults: two before a session exists, three in checks before
    // the first device write, and six in a close, which ends the session.
    assert_eq!((tainted, other), (41, 11));
}

#[test]
#[ignore = "writes offline inputs for the checked session model"]
fn writes_the_cases() {
    let file = std::fs::File::create(std::env::var_os("G2CF_CASES").unwrap()).unwrap();
    let mut out = std::io::BufWriter::new(file);
    let (mut count, mut steps) = (0, 0);
    let mut answers = [0; 14];
    let mut inputs = std::collections::HashSet::new();
    generate(|t| {
        count += 1;
        assert!(inputs.insert(t.input.clone()), "repeated trace {count}");
        for answer in t.output.split_terminator('|') {
            answers[answer.split(' ').next().unwrap().parse::<usize>().unwrap()] += 1;
        }
        steps += t.finish(&mut out);
    });
    out.flush().unwrap();
    println!("{count} traces, {steps} transitions, answers {answers:?}");
    assert_eq!((count, steps), (125, 132_264));
    // Success, every refusal, 50 device errors, 3 preflights, 4 callback errors.
    assert!(answers.iter().all(|&n| n > 0));
    assert_eq!(answers[11..], [50, 3, 4]);
}
