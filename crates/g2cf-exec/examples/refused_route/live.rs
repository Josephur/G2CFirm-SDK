// SPDX-License-Identifier: MIT OR Apache-2.0
use g2cf_exec::{
    kernel::Kernel,
    packets::dag::{CompactTrain, Node, Operation},
    runtime::{
        dag::{
            DagBinder, DagConfig, DagSession, FlightBank, MmeReportPending, PreparedDag,
            ResidentBuffer, RouteFault, RouteRefusal, StagedKernel,
        },
        dag_report_preflight, dag_sram_b_preflight,
    },
    tpc::{
        Authenticated, Cache, IndexSpace, Tensor,
        native::{Plan, Pointwise},
    },
};
use g2cf_mme_desc::{Gemm, Input};
use std::{
    cell::Cell,
    ops::Range,
    time::{Duration, Instant},
};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const DIM: usize = 256;
const ROWS: usize = 8;
const SLOTS: usize = 64;
const EXPERTS: usize = 4;
const TRAIN: usize = 2 * SLOTS * ROWS * DIM;
const MATRIX: usize = 2 * DIM * DIM;
/// Trains of the program with several completion windows.
const TRAINS: usize = 160;
const LIST: usize = 4 * SLOTS;
const FILL: u8 = 0xa5;

/// Finite BF16 values.
fn input() -> Vec<u8> {
    (0..TRAIN / 2)
        .flat_map(|i| {
            let v = (i as u32).wrapping_mul(0x9e37_79b9) >> 8;
            ((v & 0x807f | (120 + (v >> 16) % 12) << 7) as u16).to_le_bytes()
        })
        .collect()
}

/// Matrix `e` scales by a power of two, so each product is exact.
fn weights() -> Vec<u8> {
    let mut out = vec![0; EXPERTS * MATRIX];
    for e in 0..EXPERTS {
        for i in 0..DIM {
            let at = e * MATRIX + 2 * i * (DIM + 1);
            out[at..at + 2].copy_from_slice(&((127 + e as u16) << 7).to_le_bytes());
        }
    }
    out
}

/// Rows and matrix of a slot. Every fifth slot has no work.
fn route(train: usize, slot: usize) -> (usize, usize) {
    let v = train * 7 + slot;
    let rows = if v.is_multiple_of(5) { 0 } else { 1 + v % ROWS };
    (rows, v % EXPERTS)
}

fn words(trains: Range<usize>) -> Vec<u8> {
    trains
        .flat_map(|t| (0..SLOTS).map(move |s| route(t, s)))
        .flat_map(|(rows, e)| {
            let word = if rows == 0 { 0 } else { rows << 16 | e };
            (word as u32).to_le_bytes()
        })
        .collect()
}

/// Output of one train over a buffer full of [FILL].
fn output(a: &[u8], train: usize) -> Vec<u8> {
    let mut out = vec![FILL; TRAIN];
    for slot in 0..SLOTS {
        let (rows, e) = route(train, slot);
        let start = 2 * slot * ROWS * DIM;
        for at in (start..start + 2 * rows * DIM).step_by(2) {
            let v = u16::from_le_bytes([a[at], a[at + 1]]) + ((e as u16) << 7);
            out[at..at + 2].copy_from_slice(&v.to_le_bytes());
        }
    }
    out
}

fn need(ok: bool, what: impl Into<String>) -> Result<()> {
    if ok { Ok(()) } else { Err(what.into().into()) }
}

/// `(x ^ 0) + 0` on 64 words per row.
fn copy_plan() -> Plan {
    Plan {
        kernel: Pointwise::U32XorAdd,
        unroll: 1,
    }
}

pub fn offline() -> Result<()> {
    let a = input();
    need(words(0..TRAINS).len() == TRAINS * LIST, "route list size")?;
    for t in 0..8 {
        let out = output(&a, t);
        need(out != a && out.contains(&FILL), "unsuitable route list")?;
    }
    for case in CASES {
        let rows = case.word >> 16;
        let refused = match case.fault {
            RouteFault::Matrix => (1..=ROWS).contains(&rows) && case.word & 0xffff >= EXPERTS,
            RouteFault::Rows => case.word != 0 && !(1..=ROWS).contains(&rows),
        };
        need(refused, format!("{}: a valid word", case.name))?;
    }
    copy_plan().authenticate(Kernel::binary(&copy_plan().emit()?)?)?;
    println!("PASS offline fixture");
    Ok(())
}

/// Check the image and the SCAL override without opening the device.
pub fn preflight(pitched: bool) -> Result<()> {
    if pitched {
        dag_sram_b_preflight()?;
    } else {
        dag_report_preflight()?;
    }
    println!("PASS preflight");
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Call {
    Run,
    Sequence,
    Profiled,
    Streamed,
    /// Two retained tables.
    Profiles,
    /// A TPC program writes the route words, an ordinary product follows.
    Published,
    /// A program with several completion windows.
    Windows,
    Flight,
    /// Two flights at once on one table, with outputs of their own.
    Flights,
}

struct Case {
    name: &'static str,
    call: Call,
    reports: bool,
    /// Where the refused word goes.
    at: (usize, usize),
    word: usize,
    fault: RouteFault,
    program: Option<usize>,
}

const fn case(name: &'static str, call: Call, at: (usize, usize), program: Option<usize>) -> Case {
    Case {
        name,
        call,
        reports: true,
        at,
        word: 1 << 16 | EXPERTS,
        fault: RouteFault::Matrix,
        program,
    }
}

const CASES: [Case; 14] = [
    case("matrix", Call::Run, (0, 20), Some(0)),
    Case {
        reports: false,
        word: ROWS << 16 | 0xffff,
        ..case("largest matrix", Call::Run, (1, 63), Some(0))
    },
    Case {
        word: (ROWS + 1) << 16,
        fault: RouteFault::Rows,
        ..case("too many rows", Call::Run, (0, 0), Some(0))
    },
    Case {
        reports: false,
        word: 1,
        fault: RouteFault::Rows,
        ..case("no rows", Call::Run, (1, 5), Some(0))
    },
    case("sequence", Call::Sequence, (3, 9), Some(1)),
    case("profiled sequence", Call::Profiled, (2, 9), Some(1)),
    case("streamed sequence", Call::Streamed, (1, 9), Some(0)),
    case("retained tables", Call::Profiles, (2, 40), Some(1)),
    case("published words", Call::Published, (0, 33), Some(0)),
    Case {
        reports: false,
        ..case(
            "published words, no reports",
            Call::Published,
            (1, 1),
            Some(0),
        )
    },
    case("first window", Call::Windows, (2, 11), Some(0)),
    case("last window", Call::Windows, (TRAINS - 1, 62), Some(0)),
    case("flight", Call::Flight, (1, 30), None),
    case("two flights", Call::Flights, (0, 7), None),
];

struct Fixture<'a> {
    kernel: &'a Authenticated<'a>,
    code: StagedKernel,
    a: ResidentBuffer,
    b: ResidentBuffer,
    c: ResidentBuffer,
    stock: ResidentBuffer,
    routes: ResidentBuffer,
    /// Route words for the TPC program to publish.
    next: ResidentBuffer,
    input: Vec<u8>,
}

impl<'a> Fixture<'a> {
    fn new(s: &mut DagSession, kernel: &'a Authenticated<'a>) -> Result<Self> {
        let mut hbm = |bytes: usize| s.alloc_hbm_aligned(bytes as u64, 4096);
        let (a, b, c) = (hbm(TRAIN)?, hbm(EXPERTS * MATRIX)?, hbm(TRAINS * TRAIN)?);
        let (stock, next) = (hbm(TRAIN)?, hbm(2 * LIST)?);
        let f = Self {
            kernel,
            code: s.stage_kernel(kernel)?,
            a,
            b,
            c,
            stock,
            routes: s.alloc_compact_routes((TRAINS * LIST) as u64)?,
            next,
            input: input(),
        };
        s.upload(f.a, &f.input)?;
        s.upload(f.b, &weights())?;
        s.upload(f.routes, &words(0..TRAINS))?;
        s.upload(f.next, &words(0..2))?;
        Ok(f)
    }

    /// One dispatch per train, each after the one before.
    fn trains(&self, range: Range<usize>) -> Result<Vec<Node>> {
        self.trains_to(range, 0)
    }

    /// Store the output `shift` trains behind the usual place.
    fn trains_to(&self, range: Range<usize>, shift: usize) -> Result<Vec<Node>> {
        let first = range.start;
        range
            .map(|t| {
                Ok(Node {
                    op: Operation::CompactMme(CompactTrain::new(
                        DIM as u32,
                        DIM as u32,
                        ROWS as u32,
                        SLOTS as u32,
                        &[(SLOTS as u32, Input::Bf16)],
                        self.a.span(),
                        self.b.span(),
                        EXPERTS as u32,
                        MATRIX as u32,
                        self.c.subspan(((t + shift) * TRAIN) as u64, TRAIN as u64)?,
                        self.routes.subspan((t * LIST) as u64, LIST as u64)?,
                    )?),
                    after: (t - first).checked_sub(1).into_iter().collect(),
                })
            })
            .collect()
    }

    fn published(&self, b: &DagBinder<'_>) -> Result<Vec<Node>> {
        let bytes = 2 * LIST as u64;
        let tensors = [self.next.span(), self.routes.subspan(0, bytes)?]
            .into_iter()
            .map(|v| Ok(Tensor::dense(v, &[64, 2])?))
            .collect::<Result<Vec<_>>>()?;
        let space = IndexSpace {
            base: [0; 5],
            grid: [1, 2, 1, 1, 1],
            box_size: [1; 5],
            first_tpc: 0,
        };
        let launch = b.tpc_launch(
            self.code,
            self.kernel,
            &tensors,
            &[0, 0],
            space,
            Cache::Prefetch,
        )?;
        let mut nodes = vec![Node {
            op: Operation::Tpc(launch),
            after: vec![],
        }];
        for (i, mut node) in self.trains(0..2)?.into_iter().enumerate() {
            node.after = vec![i];
            nodes.push(node);
        }
        nodes.push(Node {
            op: Operation::Gemm(Gemm::contiguous(
                64,
                DIM as u32,
                DIM as u32,
                Input::Bf16,
                self.a.address(),
                self.b.address(),
                self.stock.address(),
            )?),
            after: vec![2],
        });
        Ok(nodes)
    }

    /// Poison the outputs, make the call and return the trains it ran, in
    /// the order of their outputs.
    fn call(&self, s: &mut DagSession, call: Call) -> Result<Vec<usize>> {
        s.upload(self.c, &vec![FILL; TRAINS * TRAIN])?;
        match call {
            Call::Run => {
                let p = s.prepare(|_| self.trains(0..2))?;
                s.run(&p)?;
                Ok(vec![0, 1])
            }
            Call::Sequence | Call::Profiled | Call::Streamed | Call::Profiles => {
                let p = s.prepare(|_| self.trains(0..2))?;
                let q = s.prepare(|_| self.trains(2..4))?;
                let list: [&PreparedDag; 2] = [&p, &q];
                match call {
                    Call::Profiled => drop(s.run_sequence_profiled(&list)?),
                    Call::Streamed => drop(s.run_sequence_streamed(&list)?),
                    Call::Profiles => {
                        s.install_compact_profiles(&list)?;
                        s.run_sequence(&list)?;
                        s.evict_compact_profiles()?;
                    }
                    _ => drop(s.run_sequence(&list)?),
                }
                Ok((0..4).collect())
            }
            Call::Published => {
                // The ordinary product takes the slots after both trains.
                s.upload_range(self.routes, 2 * LIST as u64, &[0; LIST])?;
                let p = s.prepare(|b| self.published(b))?;
                s.run(&p)?;
                Ok(vec![0, 1])
            }
            Call::Windows => {
                let p = s.prepare_windowed(|_| self.trains(0..TRAINS))?;
                s.run(&p)?;
                Ok((0..TRAINS).collect())
            }
            Call::Flight => {
                let p = s.prepare_flight(FlightBank::A, |_| self.trains(0..2))?;
                s.with_flights(|q| {
                    let x = q.submit_inflight(&p)?;
                    q.wait_flight(x)
                })?;
                Ok(vec![0, 1])
            }
            Call::Flights => {
                let x = s.prepare_flight(FlightBank::A, |_| self.trains(0..2))?;
                let y = s.prepare_flight(FlightBank::B, |_| self.trains_to(0..2, 2))?;
                s.with_flights(|q| {
                    let first = q.submit_inflight(&x)?;
                    let second = q.submit_inflight(&y)?;
                    // Its own counters are right even after a refused word.
                    q.wait_flight(first)
                        .map_err(|e| format!("first flight: {e}"))?;
                    q.wait_flight(second)
                })?;
                Ok(vec![0, 1, 0, 1])
            }
        }
    }

    /// The call works and every byte of the output is right.
    fn works(&self, s: &mut DagSession, call: Call, name: &str) -> Result<()> {
        let ran = self.call(s, call)?;
        let got = s.download(self.c)?;
        for (t, got) in got.chunks_exact(TRAIN).enumerate() {
            let ok = match ran.get(t) {
                Some(&t) => got == output(&self.input, t),
                None => got.iter().all(|&b| b == FILL),
            };
            need(ok, format!("{name}: wrong output of train {t}"))?;
        }
        Ok(())
    }

    fn refuses(&self, s: &mut DagSession, case: &Case) -> Result<()> {
        let name = case.name;
        let at = 4 * (case.at.0 * SLOTS + case.at.1);
        let source = if case.call == Call::Published {
            self.next
        } else {
            self.routes
        };
        s.upload_range(source, at as u64, &(case.word as u32).to_le_bytes())?;
        let Err(error) = self.call(s, case.call) else {
            return Err(format!("{name}: the word was accepted").into());
        };
        let Some(refusal) = error.downcast_ref::<RouteRefusal>() else {
            return Err(format!("{name}: another error: {error}").into());
        };
        let code = match case.fault {
            RouteFault::Matrix => 4,
            RouteFault::Rows => 9,
        };
        let text = if case.reports {
            format!(", fault {code}")
        } else {
            format!("MME negotiation fault {code}: ")
        };
        let window = refusal.window();
        let expected = match (case.call, case.at.0) {
            (Call::Windows, 2) => window == 0,
            (Call::Windows, _) => window > 0,
            _ => window == 0,
        };
        need(
            refusal.engines() == [Some(case.fault); 2]
                && refusal.program() == case.program
                && expected
                && error.to_string().contains(&text),
            format!(
                "{name}: {:?} program {:?} window {window}: {error}",
                refusal.engines(),
                refusal.program()
            ),
        )?;
        // The session stays closed for work, with a plain error.
        let Err(error) = s.download(self.stock) else {
            return Err(format!("{name}: the session went on").into());
        };
        need(!error.is::<RouteRefusal>(), format!("{name}: {error}"))?;
        println!(
            "CHECK {name}: {:?} program {:?} window {window}",
            case.fault, case.program
        );
        Ok(())
    }
}

/// Calls whose reports are awaited with a limit of zero. `None` is the probe
/// of the first enable.
const LATE: [(&str, Option<Call>); 7] = [
    ("probe", None),
    ("run", Some(Call::Run)),
    ("sequence", Some(Call::Sequence)),
    ("profiled sequence", Some(Call::Profiled)),
    ("streamed sequence", Some(Call::Streamed)),
    ("retained tables", Some(Call::Profiles)),
    ("flight", Some(Call::Flight)),
];

/// Give up on a report that is still on its way. The engines answer shortly
/// afterwards, so the session then closes and the next one opens.
fn late_report(
    s: &mut DagSession,
    f: &Fixture<'_>,
    name: &str,
    call: Option<Call>,
) -> Result<bool> {
    if let Some(call) = call {
        s.set_mme_completion_reports(true)?;
        f.works(s, call, name)?;
    }
    let left = s.mme_reports_left().ok_or("no reports")?;
    s.set_mme_report_limit(Duration::ZERO)?;
    // An engine can answer while the host still reads the counters.
    let mut tries = 0;
    let error = loop {
        tries += 1;
        let result = match call {
            Some(call) => f.works(s, call, name),
            None => s.set_mme_completion_reports(true),
        };
        match result {
            Err(e) => break e,
            Ok(()) if call.is_some() && tries < 16 => {}
            Ok(()) => {
                println!("NOT LATE {name}: every report came in time in {tries} calls");
                return Ok(false);
            }
        }
    };
    let Some(pending) = error.downcast_ref::<MmeReportPending>() else {
        return Err(format!("{name}: another error: {error}").into());
    };
    need(pending.engines() != [false; 2], format!("{name}: {error}"))?;
    let Err(refused) = s.download(f.stock) else {
        return Err(format!("{name}: the session went on").into());
    };
    need(
        !refused.is::<MmeReportPending>(),
        format!("{name}: {refused}"),
    )?;
    let start = Instant::now();
    let mut polls = 0;
    while let Some(e) = s.pending_mme_report() {
        need(
            e.request() == pending.request(),
            format!("{name}: other request"),
        )?;
        need(start.elapsed() < Duration::from_secs(2), e.to_string())?;
        polls += 1;
    }
    let used = left - s.mme_reports_left().ok_or("no reports")?;
    need(used >= 1, format!("{name}: no request was counted"))?;
    println!(
        "LATE {name}: call {tries}, request {} missing from {:?} after {:?}, there after {polls} polls in {:?}",
        pending.request(),
        pending.engines(),
        pending.waited(),
        start.elapsed()
    );
    Ok(true)
}

/// Each case opens the card, runs the call with good words, then with one
/// refused word, and closes. The next open must find both engines idle.
pub fn check(pitched: bool, late: bool) -> Result<()> {
    offline()?;
    preflight(pitched)?;
    let text = copy_plan().emit()?;
    let kernel = copy_plan().authenticate(Kernel::binary(&text)?)?;
    let start = Instant::now();
    let open = |name: &str, f: &dyn Fn(&mut DagSession, &Fixture<'_>) -> Result<()>| {
        let config = DagConfig {
            hbm_bytes: 64 << 20,
            shared_bytes: 8 << 20,
        };
        let mut s = if pitched {
            DagSession::open_compact_mme_sram_b(config)?
        } else {
            DagSession::open_compact_mme_reports(config)?
        };
        let result = Fixture::new(&mut s, &kernel).and_then(|x| f(&mut s, &x));
        let closed = s.close();
        result?;
        closed.map_err(|e| format!("{name}: close: {e}"))?;
        println!("OPENED {name} at {:.1} s", start.elapsed().as_secs_f64());
        Result::Ok(())
    };
    if late {
        let seen = Cell::new(0);
        for (name, call) in LATE {
            open(name, &|s, f| {
                seen.set(seen.get() + usize::from(late_report(s, f, name, call)?));
                Ok(())
            })?;
            open("the next session", &|s, f| {
                s.set_mme_completion_reports(true)?;
                f.works(s, Call::Run, "the next session")
            })?;
        }
        need(seen.get() > 0, "every report came in time")?;
        println!(
            "PASS {} of {} calls saw a late report",
            seen.get(),
            LATE.len()
        );
        return Ok(());
    }
    for case in &CASES {
        open(case.name, &|s, f| {
            s.set_mme_completion_reports(case.reports)?;
            f.works(s, case.call, case.name)?;
            f.refuses(s, case)
        })?;
    }
    open("after the last refusal", &|s, f| {
        f.works(s, Call::Run, "after the last refusal")
    })?;
    println!("PASS {} refused words", CASES.len());
    Ok(())
}
