// SPDX-License-Identifier: MIT OR Apache-2.0
//! Cold two-in-flight full-copy compute eDMA vs direct HBM benchmark on stock
//! Gaudi 2 (`M = 24`, `K = N = 2048` BF16, two 8 MiB weights + 24-worker add).
//!
//! Each submitted staged flight copies two full 8 MiB BF16 weights into its
//! own private pair of SRAM banks (`4 x 8 MiB + 4 KiB guards ~ 32 MiB`) before
//! its MME consumers read them. Consecutive requests on the same bank flip
//! weight order `[W0, W1] <-> [W1, W0]` and each Bank A/B pair carries opposite
//! orders alongside distinct inputs. Each result detects reuse of the
//! previous matrix. Only the final bank contents are inspected directly.
//! Poisoning and downloads happen outside the timed interval.
use g2cf_exec::{
    arena::Span,
    kernel::Kernel,
    packets::dag::{EdmaTransfer, Node, Operation},
    runtime::dag::{
        DagBinder, DagConfig, DagSession, FlightBank, FlightProfile, FlightReport, PreparedDag,
        PreparedFlight, ResidentBuffer, StagedKernel,
    },
    tpc::{Authenticated, BF16_ADD, Cache, Element, IndexSpace, Tensor},
    trace::Engine,
};
use g2cf_mme_desc::{Gemm, Input};
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const M: u32 = 24;
const K: u32 = 2048;
const N: u32 = 2048;
const A: usize = (2 * M * K) as usize;
const B: usize = (2 * K * N) as usize;
const C: usize = (2 * M * N) as usize;
const PAD: usize = 4096;
const GUARD: u8 = 0xa5;

const PAIR: usize = 2;
const BURST: usize = 32;
const WARMUP: usize = 2;
const MEASURED: usize = 16;
const HBM_BYTES: u64 = 64 << 20;
const SHARED_BYTES: u64 = 4 << 20;
const SPIN_LIMIT: Duration = Duration::from_micros(100);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    DirectSeq,
    StagedRetire,
    DirectD1,
    StagedD1,
    DirectFlight,
    StagedFlight,
}

impl Arm {
    const SINGLE: [Self; 2] = [Self::DirectSeq, Self::StagedRetire];
    const ALL: [Self; 6] = [
        Self::DirectSeq,
        Self::StagedRetire,
        Self::DirectD1,
        Self::StagedD1,
        Self::DirectFlight,
        Self::StagedFlight,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::DirectSeq => "direct_seq",
            Self::StagedRetire => "staged_retire",
            Self::DirectD1 => "direct_d1",
            Self::StagedD1 => "staged_d1",
            Self::DirectFlight => "direct_flight",
            Self::StagedFlight => "staged_flight",
        }
    }

    fn staged(self) -> bool {
        matches!(
            self,
            Self::StagedRetire | Self::StagedD1 | Self::StagedFlight
        )
    }

    fn depth(self) -> usize {
        match self {
            Self::DirectFlight | Self::StagedFlight => 2,
            _ => 1,
        }
    }
}

fn guarded(bytes: usize) -> Vec<u8> {
    vec![GUARD; bytes + 2 * PAD]
}

fn body(buf: ResidentBuffer) -> Result<Span> {
    Ok(buf.subspan(PAD as u64, buf.bytes() - (2 * PAD) as u64)?)
}

fn load(s: &mut DagSession, data: &[u8]) -> Result<ResidentBuffer> {
    let buf = s.alloc_hbm(data.len() as u64)?;
    s.upload(buf, data)?;
    Ok(buf)
}

fn check(s: &mut DagSession, buf: ResidentBuffer, data: &[u8], name: &str) -> Result<()> {
    let got = s.download(buf)?;
    if got != data {
        let at = got.iter().zip(data).position(|(x, y)| x != y);
        return Err(format!("{name} changed or incorrect, first differing byte {at:?}").into());
    }
    Ok(())
}

fn weights(i: usize) -> Vec<u8> {
    let mut bank = guarded(B);
    bank[PAD..PAD + B].fill(0);
    for n in 0..N as usize {
        let k = if i == 0 { n } else { K as usize - 1 - n };
        let byte = PAD + 2 * (k * N as usize + n);
        bank[byte..byte + 2].copy_from_slice(&[0x80, 0x3f]);
    }
    bank
}

fn inputs(i: usize, step: usize, add: usize, rev: bool) -> Vec<u8> {
    let mut v = guarded(A);
    for (j, out) in v[PAD..PAD + A].chunks_exact_mut(2).enumerate() {
        let col = if rev {
            K as usize - 1 - (j % K as usize)
        } else {
            j % K as usize
        };
        let x = ((col * 13 + j / K as usize * 17 + step * 7 + i * 31) % 107 + 1 + add) as f32;
        out.copy_from_slice(&x.to_le_bytes()[2..]);
    }
    v
}

/// Bank assignment for request index `k`: even requests own Bank A, odd Bank B.
fn bank_for(k: usize) -> FlightBank {
    if k.is_multiple_of(2) {
        FlightBank::A
    } else {
        FlightBank::B
    }
}

/// Weight assignment `[product0_reversed, product1_reversed]` for request `k`.
///
/// Request `0` matches `--pipeline` (`[W0, W1]`). Each `(2j, 2j+1)` Bank A/B
/// pair carries opposite weight orders, and every consecutive request on the
/// same bank `(k, k+2)` flips both 8 MiB SRAM banks between `W0` and `W1`,
/// exposing a missed refresh of either matrix in the MME output.
fn weight_reversed(k: usize) -> [bool; 2] {
    let slot = k % 2;
    let flip = ((k / 2) + slot) % 2 == 1;
    if flip { [true, false] } else { [false, true] }
}

/// Counterbalanced arm ordering for `round` within a series.
///
/// Each pair of consecutive rounds `(2r, 2r+1)` forms a mirrored ABBA pair
/// rotated by `r`. Passing `reverse = true` inverts every round's direction
/// for an independent matched BAAB leg across separate exclusive leases.
fn arm_order<const K_ARMS: usize>(
    arms: [Arm; K_ARMS],
    round: usize,
    reverse: bool,
) -> [Arm; K_ARMS] {
    let shift = (round / 2) % K_ARMS;
    let flip = (round % 2 == 1) ^ reverse;
    std::array::from_fn(|pos| {
        let idx = if flip { K_ARMS - 1 - pos } else { pos };
        arms[(shift + idx) % K_ARMS]
    })
}

struct Patterns {
    w: [Vec<u8>; 2],
    poison_sram: Vec<u8>,
    poison_a: Vec<u8>,
    poison_c: Vec<u8>,
}

impl Patterns {
    fn new() -> Self {
        Self {
            w: [weights(0), weights(1)],
            poison_sram: guarded(B),
            poison_a: guarded(A),
            poison_c: guarded(C),
        }
    }
}

struct RequestBufs {
    x: [ResidentBuffer; 2],
    y: ResidentBuffer,
    c: [ResidentBuffer; 2],
}

struct RequestData {
    x: [Vec<u8>; 2],
    y: Vec<u8>,
    c: [Vec<u8>; 2],
}

impl RequestData {
    fn build(k: usize, step: usize) -> Self {
        let rev = weight_reversed(k);
        let x0 = inputs(0, step, 0, false);
        let x1 = inputs(1, step, 0, false);
        let y = inputs(1, step, 2, false);
        let c0 = inputs(0, step, 0, rev[0]);
        let c1 = inputs(1, step, 2, rev[1]);
        Self {
            x: [x0, x1],
            y,
            c: [c0, c1],
        }
    }
}

struct Fixture {
    /// Four distinct immutable HBM weight banks: `w[slot][0] = W0`, `w[slot][1] = W1`.
    w: [[ResidentBuffer; 2]; 2],
    /// Four distinct guarded 8 MiB SRAM banks: `banks[0]` for Bank A, `banks[1]` for Bank B.
    banks: [[ResidentBuffer; 2]; 2],
    /// Distinct per-request HBM inputs, TPC scratch, and MME outputs for up to `BURST` requests.
    reqs: Vec<RequestBufs>,
}

impl Fixture {
    fn new(s: &mut DagSession, w_bytes: &[Vec<u8>; 2], bank_bytes: u64) -> Result<Self> {
        let w = [
            [load(s, &w_bytes[0])?, load(s, &w_bytes[1])?],
            [load(s, &w_bytes[0])?, load(s, &w_bytes[1])?],
        ];
        let banks = [
            [s.alloc_sram(bank_bytes)?, s.alloc_sram(bank_bytes)?],
            [s.alloc_sram(bank_bytes)?, s.alloc_sram(bank_bytes)?],
        ];
        let mut reqs = Vec::with_capacity(BURST);
        for _ in 0..BURST {
            reqs.push(RequestBufs {
                x: [
                    s.alloc_hbm((A + 2 * PAD) as u64)?,
                    s.alloc_hbm((A + 2 * PAD) as u64)?,
                ],
                y: s.alloc_hbm((A + 2 * PAD) as u64)?,
                c: [
                    s.alloc_hbm((C + 2 * PAD) as u64)?,
                    s.alloc_hbm((C + 2 * PAD) as u64)?,
                ],
            });
        }
        Ok(Self { w, banks, reqs })
    }

    fn graph(
        &self,
        b: &DagBinder<'_>,
        code: StagedKernel,
        kernel: &Authenticated<'_>,
        k: usize,
        staged: bool,
    ) -> Result<Vec<Node>> {
        self.graph_on_slot(b, code, kernel, k, k % 2, staged)
    }

    fn graph_on_slot(
        &self,
        b: &DagBinder<'_>,
        code: StagedKernel,
        kernel: &Authenticated<'_>,
        k: usize,
        sram_slot: usize,
        staged: bool,
    ) -> Result<Vec<Node>> {
        let slot = k % 2;
        let rev = weight_reversed(k);
        let req = &self.reqs[k];
        let w_src = [
            self.w[slot][usize::from(rev[0])],
            self.w[slot][usize::from(rev[1])],
        ];
        let sram = self.banks[sram_slot];
        let copy = |i: usize| -> Result<Operation> {
            let src = body(w_src[i])?;
            Ok(Operation::Edma(EdmaTransfer::linear(
                src,
                body(sram[i])?,
                src.bytes() as u32,
                Element::Bf16,
            )?))
        };
        let product = |i: usize| -> Result<Operation> {
            let a = body(if i == 0 { req.x[0] } else { req.y })?;
            let w = body(if staged { sram[i] } else { w_src[i] })?;
            let c = body(req.c[i])?;
            Ok(Operation::Gemm(Gemm::contiguous(
                M,
                K,
                N,
                Input::Bf16,
                a.address(),
                w.address(),
                c.address(),
            )?))
        };
        let rows = M * K / 128;
        let add = b.tpc_launch(
            code,
            kernel,
            &[
                Tensor::dense(body(req.x[1])?, &[128, rows])?,
                Tensor::dense(body(req.y)?, &[128, rows])?,
            ],
            &[0x4000],
            IndexSpace {
                base: [0; 5],
                grid: [1, rows, 1, 1, 1],
                box_size: [1, rows / 24, 1, 1, 1],
                first_tpc: 0,
            },
            Cache::Prefetch,
        )?;
        let mut nodes = Vec::with_capacity(if staged { 5 } else { 3 });
        if staged {
            nodes.push(Node {
                op: copy(0)?,
                after: vec![],
            });
        }
        nodes.push(Node {
            op: product(0)?,
            after: vec![],
        });
        nodes.push(Node {
            op: Operation::Tpc(add),
            after: vec![],
        });
        if staged {
            nodes.push(Node {
                op: copy(1)?,
                after: vec![],
            });
        }
        nodes.push(Node {
            op: product(1)?,
            after: vec![],
        });
        b.with_data_dependencies(nodes)
    }

    fn stage_inputs_and_poison(
        &self,
        s: &mut DagSession,
        data: &[RequestData],
        pat: &Patterns,
    ) -> Result<()> {
        for (req, d) in self.reqs.iter().zip(data) {
            s.upload(req.x[0], &d.x[0])?;
            s.upload(req.x[1], &d.x[1])?;
            s.upload(req.y, &pat.poison_a)?;
            s.upload(req.c[0], &pat.poison_c)?;
            s.upload(req.c[1], &pat.poison_c)?;
        }
        for pair in self.banks {
            for bank in pair {
                s.upload(bank, &pat.poison_sram)?;
            }
        }
        Ok(())
    }

    fn verify_outputs(
        &self,
        s: &mut DagSession,
        data: &[RequestData],
        pat: &Patterns,
        staged: bool,
    ) -> Result<()> {
        let count = data.len();
        for (k, (req, d)) in self.reqs.iter().zip(data).enumerate() {
            check(s, req.y, &d.y, &format!("req[{k}] TPC y"))?;
            check(s, req.c[0], &d.c[0], &format!("req[{k}] MME c0"))?;
            check(s, req.c[1], &d.c[1], &format!("req[{k}] MME c1"))?;
            check(s, req.x[0], &d.x[0], &format!("req[{k}] input x0"))?;
            check(s, req.x[1], &d.x[1], &format!("req[{k}] input x1"))?;
        }
        for (slot, pair) in self.banks.iter().enumerate() {
            let last_k = (0..count).rev().find(|&k| k % 2 == slot);
            for (i, &bank) in pair.iter().enumerate() {
                let expected: &[u8] = match last_k {
                    Some(k) if staged => &pat.w[usize::from(weight_reversed(k)[i])],
                    _ => &pat.poison_sram,
                };
                check(s, bank, expected, &format!("SRAM slot={slot} bank={i}"))?;
            }
        }
        Ok(())
    }
}

#[derive(Default)]
struct Phases {
    last: Option<Instant>,
    span: Duration,
    doorbell: Duration,
    wait: Option<Duration>,
    counters: Duration,
    clear: Duration,
}

impl Phases {
    fn record_flight(&mut self, p: FlightProfile) {
        let start = self.last.map_or(p.submitted, |t| t.max(p.submitted));
        self.span += p.observed.duration_since(start);
        self.last = Some(p.observed);
        self.doorbell += p.report.doorbell;
        *self.wait.get_or_insert(Duration::ZERO) += p.wait;
        self.counters += p.counters;
        self.clear += p.clear_readback;
    }
}

fn check_flight_report(r: FlightReport, plan: &PreparedFlight) -> Result<()> {
    if r.bank != plan.bank()
        || r.counters != plan.counters()
        || r.edma_counter != plan.edma_counter()
        || r.edma_counters != plan.edma_counters()
        || r.mme_totals.is_some()
    {
        return Err(format!("unexpected flight report {r:?}").into());
    }
    Ok(())
}

struct Plans {
    direct_seq: Vec<PreparedDag>,
    staged_retire: Vec<PreparedDag>,
    direct_flight: Vec<PreparedFlight>,
    staged_flight: Vec<PreparedFlight>,
}

impl Plans {
    fn prepare(
        s: &mut DagSession,
        fx: &Fixture,
        code: StagedKernel,
        kernel: &Authenticated<'_>,
    ) -> Result<Self> {
        let mut direct_seq = Vec::with_capacity(BURST);
        let mut staged_retire = Vec::with_capacity(BURST);
        let mut direct_flight = Vec::with_capacity(BURST);
        let mut staged_flight = Vec::with_capacity(BURST);

        for k in 0..BURST {
            let bank = bank_for(k);
            let ds = s.prepare_pipelined_short(|b| fx.graph(b, code, kernel, k, false))?;
            if ds.increments() != 1
                || ds.counters() != [0, 0]
                || ds.edma_counters() != [0, 0]
                || ds.edma_workers() != 0
                || !ds.edma_issues()?.is_empty()
                || ds.three_way_dispatches() != 0
            {
                return Err(format!("unexpected direct_seq[{k}] plan").into());
            }
            s.verify_program(&ds)?;
            direct_seq.push(ds);

            let sr = s.prepare_edma_pipeline(|b| fx.graph(b, code, kernel, k, true))?;
            let copies = sr.edma_issues()?;
            if sr.increments() != 1
                || copies.len() != 10
                || copies.iter().map(|i| u64::from(i.bytes)).sum::<u64>() != 2 * B as u64
                || sr.counters() != [0, 0]
                || sr.edma_counters() != [0, 0]
                || sr.edma_workers() != 5
                || sr.three_way_dispatches() != 1
            {
                return Err(format!("unexpected staged_retire[{k}] plan").into());
            }
            s.verify_program(&sr)?;
            staged_retire.push(sr);

            let df =
                s.prepare_flight_pipelined_short(bank, |b| fx.graph(b, code, kernel, k, false))?;
            if df.bank() != bank
                || df.increments() != 1
                || df.counters() != [0, 0]
                || df.edma_counters() != [0, 0]
                || df.edma_counter() != 0
                || !df.edma_issues()?.is_empty()
            {
                return Err(format!("unexpected direct_flight[{k}] plan").into());
            }
            s.verify_flight(&df)?;
            direct_flight.push(df);

            let sf =
                s.prepare_flight_edma_pipeline(bank, |b| fx.graph(b, code, kernel, k, true))?;
            if sf.bank() != bank
                || sf.increments() != 1
                || sf.counters() != [0, 0]
                || sf.edma_counters() != [5, 5]
                || sf.edma_counter() != 5
                || sf.edma_issues()? != copies
            {
                return Err(format!("unexpected staged_flight[{k}] plan").into());
            }
            s.verify_flight(&sf)?;
            staged_flight.push(sf);
        }

        println!(
            "PLAN arm=direct_seq count={BURST} cg=1 sobs=[0, 0]+[0, 0] edma_workers=0 triples=0"
        );
        println!(
            "PLAN arm=staged_retire count={BURST} cg=1 sobs=[0, 0]+[0, 0] edma_workers=5 triples=1"
        );
        println!("PLAN arm=direct_flight count={BURST} banks=A/B cg=1 sobs=[0, 0]+[0, 0]");
        println!("PLAN arm=staged_flight count={BURST} banks=A/B cg=1 sobs=[0, 0]+[5, 5]");
        Ok(Self {
            direct_seq,
            staged_retire,
            direct_flight,
            staged_flight,
        })
    }

    fn verify_and_release(self, s: &mut DagSession) -> Result<()> {
        for p in self.direct_seq {
            s.verify_program(&p)?;
            s.release(p)?;
        }
        for p in self.staged_retire {
            s.verify_program(&p)?;
            s.release(p)?;
        }
        for p in self.direct_flight {
            s.verify_flight(&p)?;
            s.release_flight(p)?;
        }
        for p in self.staged_flight {
            s.verify_flight(&p)?;
            s.release_flight(p)?;
        }
        Ok(())
    }
}

fn queue_probe(
    s: &mut DagSession,
    fx: &Fixture,
    code: StagedKernel,
    kernel: &Authenticated<'_>,
    plans: &Plans,
    pat: &Patterns,
) -> Result<()> {
    let staged_hc = s.prepare_edma_pipeline_host_clear(|b| fx.graph(b, code, kernel, 0, true))?;
    if staged_hc.increments() != 1
        || staged_hc.counters() != [0, 0]
        || staged_hc.edma_counters() != [5, 5]
        || staged_hc.edma_workers() != 5
        || staged_hc.three_way_dispatches() != 1
        || staged_hc.edma_issues()? != plans.staged_retire[0].edma_issues()?
    {
        s.release(staged_hc)?;
        return Err("unexpected staged_hc probe plan".into());
    }
    s.verify_program(&staged_hc)?;
    let probe_data = [RequestData::build(0, 9001)];
    let probes = [
        (
            "direct_seq",
            &plans.direct_seq[0],
            false,
            [2u32, 24, 0],
            [0, 0],
        ),
        ("staged_hc", &staged_hc, true, [2, 24, 5], [5, 5]),
        (
            "staged_retire",
            &plans.staged_retire[0],
            true,
            [2, 24, 5],
            [0, 0],
        ),
    ];
    let result = (|| -> Result<()> {
        for (name, prog, staged, want_ranks, want_edma) in probes {
            fx.stage_inputs_and_poison(s, &probe_data, pat)?;
            let before = s.completions();
            let q = s.run_sequence_queues(&[prog])?;
            let after = s.completions();
            let delta: [u64; 3] = std::array::from_fn(|i| after[i] - before[i]);
            let mut ranks = [0u32; 3];
            for w in &q.workers {
                *ranks
                    .get_mut(w.interval.engine as usize)
                    .ok_or("unexpected queue engine")? += 1;
            }
            let r = q.profile.runs[0].report;
            if ranks != want_ranks
                || r.sobs != [0, 0, want_edma[0], want_edma[1], 0, 0, 0, 0]
                || r.compute_increments != 1
                || (r.mme_patched, r.mme_skipped, r.mme_passthrough) != (0, 0, 2)
                || delta != [1, 1, 2]
            {
                return Err(format!(
                    "queue probe {name} mismatch ranks={ranks:?} report={r:?} delta={delta:?}"
                )
                .into());
            }
            fx.verify_outputs(s, &probe_data, pat, staged)?;
            let cov = &q.coverage;
            println!(
                "QUEUE probe={name} workers={} ranks={ranks:?} ticks={} mme={} tpc={} edma={} mt={} me={} te={} mte={} uncovered={}",
                q.workers.len(),
                cov.span_ticks,
                cov.union_ticks(Engine::Mme),
                cov.union_ticks(Engine::Tpc),
                cov.union_ticks(Engine::Edma),
                cov.ticks[3],
                cov.ticks[5],
                cov.ticks[6],
                cov.ticks[7],
                cov.ticks[0],
            );
        }
        Ok(())
    })();
    s.verify_program(&staged_hc)?;
    s.release(staged_hc)?;
    result
}

fn negative_checks(
    s: &mut DagSession,
    fx: &Fixture,
    code: StagedKernel,
    kernel: &Authenticated<'_>,
    plans: &Plans,
    pat: &Patterns,
) -> Result<()> {
    // Prepare a deliberately conflicting Bank B plan that writes Bank A's SRAM.
    let sram_conflict = s.prepare_flight_edma_pipeline(FlightBank::B, |b| {
        fx.graph_on_slot(b, code, kernel, 1, 0, true)
    })?;
    let data = [RequestData::build(0, 9100), RequestData::build(1, 9101)];
    let check_result = (|| -> Result<()> {
        fx.stage_inputs_and_poison(s, &data, pat)?;
        let before = s.completions();
        s.with_flights(|q| {
            let t0 = q.submit_inflight(&plans.staged_flight[0])?;
            if q.submit_inflight(&plans.staged_flight[2]).is_ok() {
                return Err("admitted busy Bank A flight".into());
            }
            if q.submit_inflight(&sram_conflict).is_ok() {
                return Err("admitted cross-bank SRAM conflict".into());
            }
            if q.upload_range(fx.reqs[0].x[0], PAD as u64, &[0; 4]).is_ok()
                || q.upload_range(fx.banks[0][0], PAD as u64, &[0; 4]).is_ok()
                || q.download_range(fx.reqs[0].c[0], PAD as u64, 4).is_ok()
                || q.download_range(fx.banks[0][0], PAD as u64, 4).is_ok()
            {
                return Err("admitted conflicting host transfer".into());
            }
            let t1 = q.submit_inflight(&plans.staged_flight[1])?;
            if q.submit_inflight(&plans.staged_flight[2]).is_ok() {
                return Err("admitted third outstanding flight".into());
            }
            if q.wait_flight(t1).is_ok() {
                return Err("admitted out-of-order flight wait".into());
            }
            let r0 = q.wait_flight(t0)?;
            check_flight_report(r0, &plans.staged_flight[0])?;
            let r1 = q.wait_flight(t1)?;
            check_flight_report(r1, &plans.staged_flight[1])?;
            Ok(())
        })?;
        let after = s.completions();
        if [
            after[0] - before[0],
            after[1] - before[1],
            after[2] - before[2],
        ] != [2, 0, 0]
        {
            return Err("negative check pair CG mismatch".into());
        }
        fx.verify_outputs(s, &data, pat, true)?;

        // Verify early closure return drains and leaves the session idle.
        let one = [RequestData::build(0, 9102)];
        fx.stage_inputs_and_poison(s, &one, pat)?;
        let before = s.completions();
        let err: Result<()> = s.with_flights(|q| {
            let _ = q.submit_inflight(&plans.staged_flight[0])?;
            Err("early closure return".into())
        });
        if err.unwrap_err().to_string() != "early closure return"
            || s.completions()[0] != before[0] + 1
        {
            return Err("early return failed to settle staged flight".into());
        }
        fx.verify_outputs(s, &one, pat, true)?;
        Ok(())
    })();
    s.verify_flight(&sram_conflict)?;
    s.release_flight(sram_conflict)?;
    check_result?;
    println!(
        "PASS negative_checks busy_bank third_flight out_of_order_wait host_conflict cross_bank_sram_conflict early_return"
    );
    Ok(())
}

fn execute_arm(
    s: &mut DagSession,
    plans: &Plans,
    arm: Arm,
    count: usize,
) -> Result<(Duration, Phases)> {
    let before = s.completions();
    let start = Instant::now();
    let phases = match arm {
        Arm::DirectSeq | Arm::StagedRetire => {
            let list = if arm == Arm::DirectSeq {
                &plans.direct_seq[..count]
            } else {
                &plans.staged_retire[..count]
            };
            let refs: Vec<&PreparedDag> = list.iter().collect();
            let profile = s.run_sequence_profiled(&refs)?;
            if profile.runs.len() != count {
                return Err("unexpected sequence profile length".into());
            }
            let mut phases = Phases::default();
            for run in &profile.runs {
                let r = run.report;
                if r.compute_increments != 1
                    || r.sobs != [0; 8]
                    || (r.mme_patched, r.mme_skipped, r.mme_passthrough) != (0, 0, 2)
                {
                    return Err(format!("unexpected {} run report {r:?}", arm.name()).into());
                }
                phases.span += r.submit_to_drain;
                phases.doorbell += r.doorbell;
                phases.counters += run.host.preflight + run.host.counters;
                phases.clear += run.host.clear_readback;
            }
            phases
        }
        Arm::DirectD1 | Arm::StagedD1 => {
            let list = if arm == Arm::DirectD1 {
                &plans.direct_flight[..count]
            } else {
                &plans.staged_flight[..count]
            };
            s.with_flights(|q| {
                let mut phases = Phases::default();
                for plan in list {
                    let ticket = q.submit_inflight(plan)?;
                    let p = q.wait_flight_profiled(ticket)?;
                    check_flight_report(p.report, plan)?;
                    phases.record_flight(p);
                }
                Ok(phases)
            })?
        }
        Arm::DirectFlight | Arm::StagedFlight => {
            if count < 2 {
                return Err("depth-2 flight requires at least two requests".into());
            }
            let list = if arm == Arm::DirectFlight {
                &plans.direct_flight[..count]
            } else {
                &plans.staged_flight[..count]
            };
            s.with_flights(|q| {
                let mut phases = Phases::default();
                let mut prev: Option<(g2cf_exec::runtime::dag::Flight, &PreparedFlight)> = None;
                for plan in list {
                    let ticket = q.submit_inflight(plan)?;
                    if let Some((old, old_plan)) = prev.replace((ticket, plan)) {
                        let p = q.wait_flight_profiled(old)?;
                        check_flight_report(p.report, old_plan)?;
                        phases.record_flight(p);
                    }
                }
                let (last, last_plan) = prev.ok_or("empty depth-2 burst")?;
                let p = q.wait_flight_profiled(last)?;
                check_flight_report(p.report, last_plan)?;
                phases.record_flight(p);
                Ok(phases)
            })?
        }
    };
    let wall = start.elapsed();
    let after = s.completions();
    let delta: [u64; 3] = std::array::from_fn(|i| after[i] - before[i]);
    if delta != [count as u64, 0, 0] {
        return Err(format!(
            "{} CG delta mismatch {delta:?}, expected [{count}, 0, 0]",
            arm.name()
        )
        .into());
    }
    if phases.span > wall || phases.doorbell > phases.span {
        return Err(format!(
            "{} inconsistent timing span={:?} doorbell={:?} wall={wall:?}",
            arm.name(),
            phases.span,
            phases.doorbell
        )
        .into());
    }
    Ok((wall, phases))
}

#[derive(Clone, Copy)]
struct Sample {
    wall_ns: u128,
    span_ns: u128,
}

fn median_u128(values: &[u128]) -> u128 {
    let mut s = values.to_vec();
    s.sort_unstable();
    let n = s.len();
    (s[(n - 1) / 2] + s[n / 2]) / 2
}

fn p95_u128(values: &[u128]) -> u128 {
    let mut s = values.to_vec();
    s.sort_unstable();
    let rank = (95 * s.len()).div_ceil(100).saturating_sub(1);
    s[rank.min(s.len() - 1)]
}

struct SeriesSpec<'a, const K_ARMS: usize> {
    name: &'a str,
    count: usize,
    arms: [Arm; K_ARMS],
    seed: usize,
    reverse: bool,
    contrasts: &'a [(Arm, Arm)],
}

fn run_series<const K_ARMS: usize>(
    s: &mut DagSession,
    fx: &Fixture,
    plans: &Plans,
    pat: &Patterns,
    spec: SeriesSpec<'_, K_ARMS>,
) -> Result<()> {
    let SeriesSpec {
        name: series,
        count,
        arms,
        seed,
        reverse,
        contrasts,
    } = spec;
    let mut samples: [Vec<Sample>; K_ARMS] = std::array::from_fn(|_| Vec::with_capacity(MEASURED));
    for round in 0..(WARMUP + MEASURED) {
        let measured = round >= WARMUP;
        let data: Vec<RequestData> = (0..count)
            .map(|k| RequestData::build(k, seed + round * BURST + k))
            .collect();
        let order = arm_order(arms, round, reverse);
        for (pos, arm) in order.into_iter().enumerate() {
            fx.stage_inputs_and_poison(s, &data, pat)?;
            let (wall, phases) = execute_arm(s, plans, arm, count)?;
            fx.verify_outputs(s, &data, pat, arm.staged())?;
            let wall_ns = wall.as_nanos();
            let per_req_ns = wall_ns / count as u128;
            let span_ns = phases.span.as_nanos();
            let wait_str = phases
                .wait
                .map_or_else(|| "na".to_string(), |d| d.as_nanos().to_string());
            println!(
                "TRIAL series={series} round={round} measured={measured} order={pos} arm={} depth={} count={count} cg={count} wall_ns={wall_ns} per_req_ns={per_req_ns} submit_union_ns={span_ns} doorbell_ns={} wait_ns={wait_str} counters_ns={} clear_ns={} exact_guards",
                arm.name(),
                arm.depth(),
                phases.doorbell.as_nanos(),
                phases.counters.as_nanos(),
                phases.clear.as_nanos(),
            );
            if measured {
                let idx = arms
                    .iter()
                    .position(|&a| a == arm)
                    .ok_or("missing arm index")?;
                samples[idx].push(Sample { wall_ns, span_ns });
            }
        }
    }

    for (idx, &arm) in arms.iter().enumerate() {
        let walls: Vec<u128> = samples[idx].iter().map(|v| v.wall_ns).collect();
        let spans: Vec<u128> = samples[idx].iter().map(|v| v.span_ns).collect();
        let med_wall = median_u128(&walls);
        let p95_wall = p95_u128(&walls);
        let med_span = median_u128(&spans);
        let per_req_ns = med_wall / count as u128;
        println!(
            "MEDIAN series={series} arm={} depth={} count={count} n={} wall_ns={med_wall} per_req_ns={per_req_ns} per_req_us={:.3} submit_union_ns={med_span} p95_wall_ns={p95_wall}",
            arm.name(),
            arm.depth(),
            walls.len(),
            med_wall as f64 / count as f64 / 1e3,
        );
    }

    for &(lhs, rhs) in contrasts {
        let li = arms
            .iter()
            .position(|&a| a == lhs)
            .ok_or("missing lhs contrast arm")?;
        let ri = arms
            .iter()
            .position(|&a| a == rhs)
            .ok_or("missing rhs contrast arm")?;
        let l_walls: Vec<u128> = samples[li].iter().map(|v| v.wall_ns).collect();
        let r_walls: Vec<u128> = samples[ri].iter().map(|v| v.wall_ns).collect();
        let wins = l_walls.iter().zip(&r_walls).filter(|(a, b)| a < b).count();
        let l_med = median_u128(&l_walls) as f64 / count as f64 / 1e3;
        let r_med = median_u128(&r_walls) as f64 / count as f64 / 1e3;
        let delta = l_med - r_med;
        let ratio = if r_med > 0.0 { l_med / r_med } else { 0.0 };
        println!(
            "CONTRAST series={series} lhs={} rhs={} n={} lhs_wins={wins} lhs_med_per_req_us={l_med:.3} rhs_med_per_req_us={r_med:.3} delta_per_req_us={delta:+.3} ratio={ratio:.4}",
            lhs.name(),
            rhs.name(),
            l_walls.len(),
        );
    }
    Ok(())
}

pub(super) fn run(path: &str, spin: bool, reverse: bool, selective: bool) -> Result<()> {
    let text = std::fs::read(path)?;
    let kernel = BF16_ADD.authenticate(Kernel::binary(&text)?)?;
    let mut s = DagSession::open(DagConfig {
        hbm_bytes: HBM_BYTES,
        shared_bytes: SHARED_BYTES,
    })?;
    s.set_selective_clear(selective)?;
    if s.selective_clear() != selective {
        return Err("unexpected SOB readback policy".into());
    }
    if spin {
        s.set_completion_spin_limit(SPIN_LIMIT)?;
    }
    let code = s.stage_kernel(&kernel)?;
    let free = s.free_command_pages();

    let pat = Patterns::new();
    let fx = Fixture::new(&mut s, &pat.w, pat.poison_sram.len() as u64)?;

    println!(
        "FLIGHTS_SETUP M={M} K={K} N={N} weight_bytes={B} sram_banks=4 guard_bytes={PAD} pair={PAIR} burst={BURST} warmup={WARMUP} measured={MEASURED} spin={spin} spin_limit_us={} reverse={reverse} selective={selective}",
        if spin { SPIN_LIMIT.as_micros() } else { 0 },
    );
    println!(
        "FLIGHTS_TIMING wall_includes=submit+wait+sob_check+clear+final_drain out_of_band=input_upload+sram_poison+output_poison+result_download+guard_check+queue_probe"
    );

    let plans = Plans::prepare(&mut s, &fx, code, &kernel)?;
    queue_probe(&mut s, &fx, code, &kernel, &plans, &pat)?;
    negative_checks(&mut s, &fx, code, &kernel, &plans, &pat)?;

    run_series(
        &mut s,
        &fx,
        &plans,
        &pat,
        SeriesSpec {
            name: "single",
            count: 1,
            arms: Arm::SINGLE,
            seed: 100,
            reverse,
            contrasts: &[(Arm::StagedRetire, Arm::DirectSeq)],
        },
    )?;
    let multi_contrasts = [
        (Arm::StagedFlight, Arm::DirectFlight),
        (Arm::StagedFlight, Arm::StagedD1),
        (Arm::StagedFlight, Arm::StagedRetire),
        (Arm::DirectFlight, Arm::DirectD1),
        (Arm::DirectFlight, Arm::DirectSeq),
    ];
    run_series(
        &mut s,
        &fx,
        &plans,
        &pat,
        SeriesSpec {
            name: "pair",
            count: PAIR,
            arms: Arm::ALL,
            seed: 10_000,
            reverse,
            contrasts: &multi_contrasts,
        },
    )?;
    run_series(
        &mut s,
        &fx,
        &plans,
        &pat,
        SeriesSpec {
            name: "burst",
            count: BURST,
            arms: Arm::ALL,
            seed: 50_000,
            reverse,
            contrasts: &multi_contrasts,
        },
    )?;

    plans.verify_and_release(&mut s)?;
    for (slot, pair) in fx.w.into_iter().enumerate() {
        for (i, buf) in pair.into_iter().enumerate() {
            check(
                &mut s,
                buf,
                &pat.w[i],
                &format!("HBM weight slot={slot} bank={i}"),
            )?;
        }
    }
    if free != s.free_command_pages() {
        return Err("flights command pages leaked".into());
    }
    s.close()?;
    println!(
        "PASS flights M={M} K={K} N={N} pair={PAIR} burst={BURST} rounds={MEASURED} spin={spin} reverse={reverse} selective={selective} exact outputs, 4 SRAM banks, weights, guards, counters, command pages and teardown"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::{
        arena::{Arena, SRAM_BYTES},
        packets::{SyncPool, dag::Dag},
    };

    const HBM_BASE: u64 = 0x1001_6000_6000_0000;
    const SHARED_BASE: u64 = 0x1001_6000_5000_0000;
    const SM2_BASE: u64 = 0x1000_007f_fc50_0000;

    fn all_disjoint(spans: &[Span]) -> bool {
        spans
            .iter()
            .enumerate()
            .all(|(i, &span)| spans[..i].iter().all(|&other| !span.overlaps(other)))
    }

    fn bf16_to_f32(lo: u8, hi: u8) -> f32 {
        f32::from_le_bytes([0, 0, lo, hi])
    }

    #[test]
    fn weight_alternation_flips_same_bank_and_opposes_concurrent_bank() {
        assert_eq!(weight_reversed(0), [false, true]);
        assert_eq!(weight_reversed(1), [true, false]);
        assert_eq!(weight_reversed(2), [true, false]);
        assert_eq!(weight_reversed(3), [false, true]);
        for k in 0..BURST {
            assert_eq!(
                bank_for(k),
                if k % 2 == 0 {
                    FlightBank::A
                } else {
                    FlightBank::B
                }
            );
            if k + 1 < BURST {
                assert_ne!(bank_for(k), bank_for(k + 1));
                if k % 2 == 0 {
                    assert_ne!(weight_reversed(k), weight_reversed(k + 1));
                }
            }
            if k + 2 < BURST {
                assert_eq!(bank_for(k), bank_for(k + 2));
                assert_ne!(weight_reversed(k), weight_reversed(k + 2));
            }
            let r = weight_reversed(k);
            assert_ne!(r[0], r[1]);
        }
    }

    #[test]
    fn bf16_numerical_oracle_matches_identity_reverse_and_add() {
        let w0 = weights(0);
        let w1 = weights(1);
        assert_eq!(w0.len(), B + 2 * PAD);
        assert!(w0[..PAD].iter().all(|&b| b == GUARD));
        assert!(w0[PAD + B..].iter().all(|&b| b == GUARD));
        let d = RequestData::build(0, 17);
        assert_eq!(d.c[0], d.x[0]);
        for row in 0..M as usize {
            for col in 0..K as usize {
                let idx = PAD + 2 * (row * K as usize + col);
                let rev_idx = PAD + 2 * (row * K as usize + (K as usize - 1 - col));
                let x1 = bf16_to_f32(d.x[1][idx], d.x[1][idx + 1]);
                let y = bf16_to_f32(d.y[idx], d.y[idx + 1]);
                assert_eq!(y, x1 + 2.0);
                assert_eq!(&d.c[1][idx..idx + 2], &d.y[rev_idx..rev_idx + 2]);
            }
        }
        // Request 1 reverses product 0 and uses identity on product 1.
        let d1 = RequestData::build(1, 18);
        assert_eq!(d1.c[1], d1.y);
        assert_ne!(d1.c[0], d1.x[0]);
        // Verify weights matrices have 1.0 on diagonal (W0) and anti-diagonal (W1).
        for col in [0usize, 1, 1023, 2047] {
            let p0 = PAD + 2 * (col * N as usize + col);
            let p1 = PAD + 2 * ((K as usize - 1 - col) * N as usize + col);
            assert_eq!(bf16_to_f32(w0[p0], w0[p0 + 1]), 1.0);
            assert_eq!(bf16_to_f32(w1[p1], w1[p1 + 1]), 1.0);
        }
    }

    #[test]
    fn abba_schedule_is_balanced_and_reversed_by_flag() {
        for r in 0..MEASURED {
            let fwd = arm_order(Arm::ALL, r, false);
            let rev = arm_order(Arm::ALL, r, true);
            let mut rev_rev = rev;
            rev_rev.reverse();
            assert_eq!(fwd, rev_rev);
            if r % 2 == 0 {
                let next = arm_order(Arm::ALL, r + 1, false);
                let mut next_rev = next;
                next_rev.reverse();
                assert_eq!(fwd, next_rev);
            }
        }
        // Check single-series exact ABBA balance.
        assert_eq!(
            arm_order(Arm::SINGLE, 0, false),
            [Arm::DirectSeq, Arm::StagedRetire]
        );
        assert_eq!(
            arm_order(Arm::SINGLE, 1, false),
            [Arm::StagedRetire, Arm::DirectSeq]
        );
        assert_eq!(
            arm_order(Arm::SINGLE, 0, true),
            [Arm::StagedRetire, Arm::DirectSeq]
        );
        assert_eq!(
            arm_order(Arm::SINGLE, 1, true),
            [Arm::DirectSeq, Arm::StagedRetire]
        );
    }

    #[test]
    fn statistics_median_and_p95() {
        assert_eq!(median_u128(&[40, 10, 30, 20]), 25);
        assert_eq!(median_u128(&[30, 10, 20]), 20);
        let vals: Vec<u128> = (1..=16).map(|i| i * 100).collect();
        assert_eq!(median_u128(&vals), 850);
        assert_eq!(p95_u128(&vals), 1600);
    }

    #[test]
    fn offline_all_32_plans_fit_pools_and_satisfy_flight_invariants() {
        let mut hbm = Arena::hbm(HBM_BASE, HBM_BYTES).unwrap();
        let mut sram = Arena::sram(SRAM_BYTES).unwrap();
        let mut shared = Arena::hbm(SHARED_BASE, SHARED_BYTES).unwrap();

        let _setup_pages = shared.persistent(8192, 4096).unwrap();
        let code_span = shared.persistent(65536, 65536).unwrap();
        let mut spec = BF16_ADD;
        spec.text_sha384 = g2cf_proto::crypto::sha384(&[0u8; 64]);
        let kernel = spec
            .authenticate(Kernel::binary(&[0u8; 64]).unwrap())
            .unwrap();

        let w_len = (B + 2 * PAD) as u64;
        let a_len = (A + 2 * PAD) as u64;
        let c_len = (C + 2 * PAD) as u64;

        let w = [
            [
                hbm.persistent(w_len, 128).unwrap(),
                hbm.persistent(w_len, 128).unwrap(),
            ],
            [
                hbm.persistent(w_len, 128).unwrap(),
                hbm.persistent(w_len, 128).unwrap(),
            ],
        ];
        let banks = [
            [
                sram.persistent(w_len, 128).unwrap(),
                sram.persistent(w_len, 128).unwrap(),
            ],
            [
                sram.persistent(w_len, 128).unwrap(),
                sram.persistent(w_len, 128).unwrap(),
            ],
        ];
        let mut buffers = vec![
            w[0][0],
            w[0][1],
            w[1][0],
            w[1][1],
            banks[0][0],
            banks[0][1],
            banks[1][0],
            banks[1][1],
        ];
        let mut reqs = Vec::with_capacity(BURST);
        for _ in 0..BURST {
            let x0 = hbm.persistent(a_len, 128).unwrap();
            let x1 = hbm.persistent(a_len, 128).unwrap();
            let y = hbm.persistent(a_len, 128).unwrap();
            let c0 = hbm.persistent(c_len, 128).unwrap();
            let c1 = hbm.persistent(c_len, 128).unwrap();
            buffers.extend([x0, x1, y, c0, c1]);
            reqs.push(([x0, x1], y, [c0, c1]));
        }
        assert!(all_disjoint(&buffers));

        let pool_a = SyncPool::new(SM2_BASE, 512, 8, 640, 24).unwrap();
        let pool_b = SyncPool::new(SM2_BASE, 516, 4, 648, 8).unwrap();
        let rows = M * K / 128;

        let mut total_cmd_bytes = 0u64;
        for (k, &([x0, x1], y, [c0, c1])) in reqs.iter().enumerate() {
            let slot = k % 2;
            let rev = weight_reversed(k);
            let pool = if slot == 0 { &pool_a } else { &pool_b };
            let sub = |s: Span| s.subspan(PAD as u64, s.bytes() - (2 * PAD) as u64).unwrap();
            let w0 = sub(w[slot][usize::from(rev[0])]);
            let w1 = sub(w[slot][usize::from(rev[1])]);
            let b0 = sub(banks[slot][0]);
            let b1 = sub(banks[slot][1]);
            let mut tpc_buffers = buffers.clone();
            tpc_buffers.push(code_span);
            let add = kernel
                .launch(
                    &tpc_buffers,
                    code_span,
                    &[
                        Tensor::dense(sub(x1), &[128, rows]).unwrap(),
                        Tensor::dense(sub(y), &[128, rows]).unwrap(),
                    ],
                    &[0x4000],
                    IndexSpace {
                        base: [0; 5],
                        grid: [1, rows, 1, 1, 1],
                        box_size: [1, rows / 24, 1, 1, 1],
                        first_tpc: 0,
                    },
                    Cache::Prefetch,
                )
                .unwrap();

            let staged_nodes = vec![
                Node {
                    op: Operation::Edma(
                        EdmaTransfer::linear(w0, b0, B as u32, Element::Bf16).unwrap(),
                    ),
                    after: vec![],
                },
                Node {
                    op: Operation::Gemm(
                        Gemm::contiguous(
                            M,
                            K,
                            N,
                            Input::Bf16,
                            sub(x0).address(),
                            b0.address(),
                            sub(c0).address(),
                        )
                        .unwrap(),
                    ),
                    after: vec![0],
                },
                Node {
                    op: Operation::Tpc(add.clone()),
                    after: vec![],
                },
                Node {
                    op: Operation::Edma(
                        EdmaTransfer::linear(w1, b1, B as u32, Element::Bf16).unwrap(),
                    ),
                    after: vec![],
                },
                Node {
                    op: Operation::Gemm(
                        Gemm::contiguous(
                            M,
                            K,
                            N,
                            Input::Bf16,
                            sub(y).address(),
                            b1.address(),
                            sub(c1).address(),
                        )
                        .unwrap(),
                    ),
                    after: vec![2, 3],
                },
            ];
            let direct_nodes = vec![
                Node {
                    op: Operation::Gemm(
                        Gemm::contiguous(
                            M,
                            K,
                            N,
                            Input::Bf16,
                            sub(x0).address(),
                            w0.address(),
                            sub(c0).address(),
                        )
                        .unwrap(),
                    ),
                    after: vec![],
                },
                Node {
                    op: Operation::Tpc(add),
                    after: vec![],
                },
                Node {
                    op: Operation::Gemm(
                        Gemm::contiguous(
                            M,
                            K,
                            N,
                            Input::Bf16,
                            sub(y).address(),
                            w1.address(),
                            sub(c1).address(),
                        )
                        .unwrap(),
                    ),
                    after: vec![1],
                },
            ];

            let cmd_sf = shared.persistent(65536, 4096).unwrap();
            let sf = Dag::new_edma_pipeline(
                &staged_nodes,
                &buffers,
                cmd_sf,
                &[(code_span, &kernel)],
                pool,
            )
            .unwrap();
            assert_eq!(sf.increments(), 1);
            assert_eq!(sf.counters(), [0, 0]);
            assert_eq!(sf.edma_counters(), [5, 5]);
            assert_eq!(sf.edma_workers(), 5);
            assert_eq!(sf.three_way_dispatches(), 1);
            total_cmd_bytes += sf.image().1.len() as u64;

            let sr = Dag::new_edma_retiring(
                &staged_nodes,
                &buffers,
                cmd_sf,
                &[(code_span, &kernel)],
                &pool_a,
            )
            .unwrap();
            assert_eq!(sr.increments(), 1);
            assert_eq!(sr.counters(), [0, 0]);
            assert_eq!(sr.edma_counters(), [0, 0]);
            assert_eq!(sr.edma_workers(), 5);
            assert_eq!(sr.three_way_dispatches(), 1);
            total_cmd_bytes += sr.image().1.len() as u64;

            let df = Dag::new_pipelined_short(
                &direct_nodes,
                &buffers,
                cmd_sf,
                &[(code_span, &kernel)],
                pool,
            )
            .unwrap();
            assert_eq!(df.increments(), 1);
            assert_eq!(df.counters(), [0, 0]);
            assert_eq!(df.edma_counters(), [0, 0]);
            assert_eq!(df.edma_workers(), 0);
            assert_eq!(df.three_way_dispatches(), 0);
            // Both direct_flight and direct_seq use the same command footprint.
            total_cmd_bytes += 2 * df.image().1.len() as u64;
        }
        // Must leave ample command-pool headroom for queue probes and negative checks.
        assert!(
            total_cmd_bytes + (512 << 10) < SHARED_BYTES,
            "command pool footprint {total_cmd_bytes} too close to {SHARED_BYTES}"
        );
    }
}
