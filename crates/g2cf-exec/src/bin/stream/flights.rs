// SPDX-License-Identifier: MIT OR Apache-2.0
//! Alternating resident inputs and guarded outputs, immutable identity weights.
use g2cf_exec::packets::dag::{Node, Operation};
use g2cf_exec::runtime::dag::{
    DagBinder, DagConfig, DagSession, FlightBank, FlightProfile, FlightReport, ResidentBuffer,
};
use g2cf_mme_desc::{Gemm, Input};
use g2cf_proto::mme_indirect::G2cfMmeCompactSlot;
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const GUARD: usize = 128;
const BODY: usize = 8 * 64 * 2;
const LEN: usize = BODY + 2 * GUARD;

#[derive(Default)]
struct Phases {
    last: Option<Instant>,
    span: Duration,
    counters: Duration,
    clear: Duration,
    mme: Duration,
    doorbell: Duration,
    wait: Duration,
}

impl Phases {
    fn record(&mut self, p: FlightProfile) -> FlightReport {
        // FIFO observations span overlapping flights. Count each host
        // interval just once, including intervening transfers and checks.
        let start = self.last.map_or(p.submitted, |t| t.max(p.submitted));
        self.span += p.observed.duration_since(start);
        self.last = Some(p.observed);
        self.counters += p.counters;
        self.clear += p.clear_readback;
        self.mme += p.mme_check;
        self.doorbell += p.report.doorbell;
        self.wait += p.wait;
        p.report
    }
}

struct Data {
    a: ResidentBuffer,
    b: ResidentBuffer,
    c: ResidentBuffer,
    routes: Option<ResidentBuffer>,
}

impl Data {
    fn nodes(&self, binder: &DagBinder<'_>) -> Result<Vec<Node>> {
        let a = self.a.subspan(GUARD as u64, BODY as u64)?;
        let c = self.c.subspan(GUARD as u64, BODY as u64)?;
        let op = if let Some(r) = self.routes {
            Operation::CompactMme(binder.compact_train(
                64,
                64,
                8,
                1,
                &[(1, Input::Bf16)],
                a,
                self.b.span(),
                1,
                8192,
                c,
                r.subspan(0, 4)?,
            )?)
        } else {
            Operation::Gemm(Gemm::contiguous(
                8,
                64,
                64,
                Input::Bf16,
                a.address(),
                self.b.address(),
                c.address(),
            )?)
        };
        Ok(vec![Node { op, after: vec![] }])
    }
}

fn input(i: usize) -> Vec<u8> {
    let mut bytes = vec![0xa5; LEN];
    for (j, value) in bytes[GUARD..GUARD + BODY].chunks_exact_mut(2).enumerate() {
        let x = ((i * 7 + j * 17 + 3) % 127 + 1) as f32;
        value.copy_from_slice(&x.to_le_bytes()[2..]);
    }
    bytes
}

pub(super) fn run(compact: bool, count: usize) -> Result<()> {
    exercise(compact, count, false)
}

pub(super) fn retained(count: usize) -> Result<()> {
    exercise(true, count, true)
}

fn exercise(compact: bool, count: usize, retained: bool) -> Result<()> {
    let mut s = if compact {
        let mut owner = DagSession::open_compact_mme_reports(DagConfig::default())?;
        owner.set_mme_completion_reports(true)?;
        owner
    } else {
        DagSession::open(DagConfig::default())?
    };
    let free = s.free_command_pages();
    let b = s.alloc_hbm(8192)?;
    let mut identity = vec![0; 8192];
    for i in 0..64 {
        identity[130 * i..130 * i + 2].copy_from_slice(&1f32.to_le_bytes()[2..]);
    }
    s.upload(b, &identity)?;
    let mut words = [0u8; 128];
    words[..4].copy_from_slice(
        &G2cfMmeCompactSlot {
            expert_id: 0,
            m_rows: 8,
        }
        .to_le_bytes(),
    );
    let routes = if compact {
        let r = s.alloc_compact_routes(128)?;
        s.upload(r, &words)?;
        Some(r)
    } else {
        None
    };
    let mut rows = Vec::new();
    for bank in [FlightBank::A, FlightBank::B] {
        let d = Data {
            a: s.alloc_hbm(LEN as u64)?,
            b,
            c: s.alloc_sram(LEN as u64)?,
            routes,
        };
        let serial = s.prepare(|binder| d.nodes(binder))?;
        let flight = if retained {
            s.prepare_flight_independent(bank, |binder| d.nodes(binder))?
        } else {
            s.prepare_flight(bank, |binder| d.nodes(binder))?
        };
        rows.push((d, serial, flight));
    }
    let samples: Vec<_> = (0..count).map(input).collect();
    if retained {
        let a = &rows[0].2;
        let b = &rows[1].2;
        if s.install_flight_profiles(&[a, a]).is_ok() {
            return Err("duplicate retained flight admitted".into());
        }
        s.install_flight_profiles(&[a])?;
        s.with_flights(|q| {
            if q.submit_inflight(b).is_ok() {
                return Err("unregistered Compact flight admitted".into());
            }
            Ok(())
        })?;
        s.evict_compact_profiles()?;
    }
    let rounds = if count > 4 { 10 } else { 1 };
    let mut wall = [Vec::new(), Vec::new()];
    let poison = vec![0xa5; LEN];
    for round in 0..rounds {
        for arm in [round % 2, 1 - round % 2] {
            if retained {
                if arm == 0 {
                    s.install_compact_profiles(&[&rows[0].1, &rows[1].1])?;
                } else {
                    s.install_flight_profiles(&[&rows[0].2, &rows[1].2])?;
                }
            }
            let before = s.completions();
            let start = Instant::now();
            let mut phases = Phases::default();
            if arm == 0 {
                for (i, expected) in samples.iter().enumerate() {
                    let (d, program, _) = &rows[i % 2];
                    s.upload(d.a, expected)?;
                    s.upload(d.c, &poison)?;
                    let p = s.run_sequence_profiled(&[program])?;
                    let run = p.runs.first().ok_or("missing serial report")?;
                    let r = run.report;
                    phases.span += r.submit_to_drain;
                    phases.doorbell += r.doorbell;
                    phases.mme += run.host.mme_check;
                    phases.counters += run.host.counters;
                    phases.clear += run.host.clear_readback;
                    if r.sobs[..2] != program.counters() || s.download(d.c)? != *expected {
                        return Err("serial flight control mismatch".into());
                    }
                }
            } else {
                s.with_flights(|q| {
                    let mut prev = None;
                    for (i, data) in samples.iter().enumerate() {
                        let (d, _, plan) = &rows[i % 2];
                        q.upload_range(d.a, 0, data)?;
                        q.upload_range(d.c, 0, &poison)?;
                        let flight = q.submit_inflight(plan)?;
                        if round == 0
                            && i == 0
                            && (q.submit_inflight(plan).is_ok()
                                || q.upload_range(d.a, GUARD as u64, &[0; 2]).is_ok()
                                || d.routes
                                    .is_some_and(|r| q.upload_range(r, 0, &[0; 4]).is_ok())
                                || q.download_range(d.c, GUARD as u64, 2).is_ok())
                        {
                            return Err("accepted a busy bank or memory conflict".into());
                        }
                        if let Some(ticket) = prev.replace(flight) {
                            if round == 0
                                && i == 1
                                && (q.wait_flight(flight).is_ok()
                                    || q.submit_inflight(plan).is_ok())
                            {
                                return Err("accepted a reordered wait or third flight".into());
                            }
                            let r = phases.record(q.wait_flight_profiled(ticket)?);
                            let (old, _, p) = &rows[1 - i % 2];
                            if r.counters != p.counters()
                                || r.mme_totals.is_some()
                                || q.download_range(old.c, 0, LEN as u64)? != samples[i - 1]
                            {
                                return Err("queued flight result or guard mismatch".into());
                            }
                        }
                    }
                    let r = phases
                        .record(q.wait_flight_profiled(prev.ok_or("empty flight sequence")?)?);
                    let (last, _, plan) = &rows[(count - 1) % 2];
                    if r.counters != plan.counters()
                        || r.mme_totals != compact.then_some((count as u32, 0, 0))
                        || q.download_range(last.c, 0, LEN as u64)? != samples[count - 1]
                    {
                        return Err(
                            format!("final flight result or ARC totals mismatch {r:?}").into()
                        );
                    }
                    Ok(())
                })?;
            }
            let dt = start.elapsed();
            let after = s.completions();
            let delta: [u64; 3] = std::array::from_fn(|i| after[i] - before[i]);
            let extra = if compact {
                if arm == 0 { count } else { 1 }
            } else {
                0
            };
            let cg: u64 = (0..count)
                .map(|i| u64::from(rows[i % 2].2.increments()))
                .sum();
            if delta != [cg, 2 * count as u64, (count + extra) as u64] {
                return Err(format!("flight CG mismatch {delta:?} expected compute {cg}").into());
            }
            if retained {
                s.evict_compact_profiles()?;
            }
            if round >= 2 {
                wall[arm].push(dt);
            }
            if phases.span > dt || phases.doorbell > phases.span {
                return Err("inconsistent compute observation span".into());
            }
            let wait = if arm == 0 {
                "na".into()
            } else {
                phases.wait.as_nanos().to_string()
            };
            println!(
                "FLIGHT round={round} depth={} count={count} wall_ns={} cg={delta:?} submit_union_ns={} doorbell_ns={} wait_ns={wait} counters_ns={} clear_ns={} mme_check_ns={}",
                1 + arm,
                dt.as_nanos(),
                phases.span.as_nanos(),
                phases.doorbell.as_nanos(),
                phases.counters.as_nanos(),
                phases.clear.as_nanos(),
                phases.mme.as_nanos()
            );
        }
    }
    if count > 4 {
        let wins = wall[0].iter().zip(&wall[1]).filter(|(a, b)| b < a).count();
        let med = wall.map(|mut times| {
            times.sort_unstable();
            (times[3] + times[4]).as_secs_f64() * 5e5
        });
        println!("FLIGHT depth 1/2 median_us={med:.3?} wins={wins}/8");
    }
    for (i, (d, p, f)) in rows.into_iter().enumerate() {
        if s.download(d.a)? != samples[count - 2 + i] {
            return Err("flight input changed".into());
        }
        s.verify_program(&p)?;
        s.verify_flight(&f)?;
        s.release(p)?;
        s.release_flight(f)?;
    }
    if s.download(b)? != identity || s.free_command_pages() != free {
        return Err("flight weights changed or command leak".into());
    }
    if let Some(r) = routes {
        if s.download(r)? != words {
            return Err("route bytes changed".into());
        }
        s.restore_mme_passthrough()?;
        if s.mme_counters()?
            .ok_or("missing MME controls")?
            .iter()
            .any(|c| c.mode != 0 || c.fault_code != 0 || c.flags != 0)
        {
            return Err("MME restoration failed".into());
        }
    }
    s.close()?;
    println!(
        "PASS {count} steps, exact output, guards and completion counts, compact={compact} retained={retained}"
    );
    Ok(())
}
