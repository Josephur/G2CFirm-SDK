// SPDX-License-Identifier: MIT OR Apache-2.0
use g2cf_exec::{
    kernel::Kernel,
    packets::dag::{CompactTrain, Node, Operation},
    runtime::{
        dag::{
            CompactSetupPolicy, DagConfig, DagSession, FlightBank, PreparedDag, ResidentBuffer,
            StagedKernel,
        },
        dag_report_preflight,
    },
    tpc::{
        Authenticated, Cache, IndexSpace, Tensor,
        native::{Plan, Pointwise},
    },
};
use g2cf_mme_desc::{Gemm, Input};
use g2cf_proto::mme_indirect::G2cfMmeCtrlV1;
use std::time::Instant;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Cores = [G2cfMmeCtrlV1; 2];

const DIM: usize = 256;
const ROWS: usize = 8;
/// Descriptors of one train. The longer program runs two trains.
const SLOTS: usize = 64;
const EXPERTS: usize = 4;
const TRAIN: usize = 2 * SLOTS * ROWS * DIM;
const MATRIX: usize = 2 * DIM * DIM;
const PAD: usize = 4096;
const FILL: u8 = 0xa5;
const WARMUPS: usize = 8;
const ROUNDS: usize = 200;

fn mix(mut v: u32) -> u32 {
    v = v.wrapping_add(0x9e37_79b9);
    v ^= v >> 16;
    v = v.wrapping_mul(0x7feb_352d);
    v ^= v >> 15;
    v = v.wrapping_mul(0x846c_a68b);
    v ^ (v >> 16)
}

/// Finite BF16 values with every fraction bit in use.
fn input() -> Vec<u8> {
    (0..TRAIN / 2)
        .flat_map(|i| {
            let v = mix(i as u32);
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

/// Rows and matrix of each slot in both trains. Some slots have no work.
fn pattern(step: usize) -> Vec<(usize, usize)> {
    (0..2 * SLOTS)
        .map(|slot| {
            let v = mix((step * 1000 + slot) as u32) as usize;
            let rows = if v.is_multiple_of(5) {
                0
            } else {
                1 + (v >> 8) % ROWS
            };
            (rows, (v >> 16) % EXPERTS)
        })
        .collect()
}

fn words(routes: &[(usize, usize)]) -> Vec<u8> {
    routes
        .iter()
        .flat_map(|&(rows, e)| {
            let word = if rows == 0 { 0 } else { rows << 16 | e };
            (word as u32).to_le_bytes()
        })
        .collect()
}

/// Store the routed rows of one train and leave the other bytes alone.
fn apply(out: &mut [u8], a: &[u8], routes: &[(usize, usize)]) {
    for (slot, &(rows, e)) in routes.iter().enumerate() {
        let start = 2 * slot * ROWS * DIM;
        let range = start..start + 2 * rows * DIM;
        for (d, s) in out[range.clone()]
            .chunks_exact_mut(2)
            .zip(a[range].chunks_exact(2))
        {
            let v = u16::from_le_bytes([s[0], s[1]]) + ((e as u16) << 7);
            d.copy_from_slice(&v.to_le_bytes());
        }
    }
}

pub fn offline() -> Result<()> {
    let a = input();
    for step in 0..32 {
        let routes = pattern(step);
        let idle = routes.iter().filter(|r| r.0 == 0).count();
        if !(8..64).contains(&idle) || words(&routes) == words(&pattern(step + 1)) {
            return Err("unsuitable route list".into());
        }
        let mut out = vec![FILL; TRAIN];
        apply(&mut out, &a, &routes[..SLOTS]);
        for (slot, &(rows, _)) in routes[..SLOTS].iter().enumerate() {
            let slot = &out[2 * slot * ROWS * DIM..][..2 * ROWS * DIM];
            if slot[2 * rows * DIM..].iter().any(|&b| b != FILL) {
                return Err("a skipped row was written".into());
            }
        }
    }
    let text = copy_plan().emit()?;
    copy_plan().authenticate(Kernel::binary(&text)?)?;
    println!("PASS offline fixture");
    Ok(())
}

/// Check the image and the SCAL override without opening the device.
pub fn preflight() -> Result<()> {
    dag_report_preflight()?;
    println!("PASS preflight");
    Ok(())
}

/// `(x ^ 0) + 0` on 64 words per row.
fn copy_plan() -> Plan {
    Plan {
        kernel: Pointwise::U32XorAdd,
        unroll: 1,
    }
}

struct Fixture<'a> {
    kernel: &'a Authenticated<'a>,
    code: StagedKernel,
    a: ResidentBuffer,
    b: ResidentBuffer,
    /// Two trains with a guard after each.
    c: ResidentBuffer,
    stock: ResidentBuffer,
    routes: ResidentBuffer,
    /// Route words for the TPC program to publish.
    next: ResidentBuffer,
    input: Vec<u8>,
}

const C_BYTES: usize = 2 * (TRAIN + PAD);
const LIST: usize = 4 * 2 * SLOTS;

impl<'a> Fixture<'a> {
    fn new(s: &mut DagSession, kernel: &'a Authenticated<'a>) -> Result<Self> {
        let mut hbm = |bytes: usize| s.alloc_hbm_aligned(bytes as u64, PAD as u64);
        let (a, b) = (hbm(TRAIN)?, hbm(EXPERTS * MATRIX)?);
        let (c, stock, next) = (hbm(C_BYTES)?, hbm(TRAIN + PAD)?, hbm(LIST)?);
        let f = Self {
            kernel,
            code: s.stage_kernel(kernel)?,
            a,
            b,
            c,
            stock,
            routes: s.alloc_compact_routes(LIST as u64)?,
            next,
            input: input(),
        };
        s.upload(f.a, &f.input)?;
        s.upload(f.b, &weights())?;
        Ok(f)
    }

    /// One dispatch per train. A single one resets its cursor every time.
    fn trains(&self, count: usize) -> Result<Vec<Node>> {
        (0..count)
            .map(|i| {
                let list = (LIST / 2) as u64;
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
                        self.c.subspan((i * (TRAIN + PAD)) as u64, TRAIN as u64)?,
                        self.routes.subspan(i as u64 * list, list)?,
                    )?),
                    after: i.checked_sub(1).into_iter().collect(),
                })
            })
            .collect()
    }

    /// Copy the next route words over the live ones.
    fn publish(&self, b: &g2cf_exec::runtime::dag::DagBinder<'_>) -> Result<Vec<Node>> {
        let tensors = [self.next, self.routes]
            .iter()
            .map(|v| Ok(Tensor::dense(v.span(), &[64, 2])?))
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
        Ok(vec![Node {
            op: Operation::Tpc(launch),
            after: vec![],
        }])
    }

    /// One ordinary product with the identity matrix.
    fn product(&self) -> Result<Vec<Node>> {
        Ok(vec![Node {
            op: Operation::Gemm(Gemm::contiguous(
                64,
                DIM as u32,
                DIM as u32,
                Input::Bf16,
                self.a.address(),
                self.b.address(),
                self.stock.address(),
            )?),
            after: vec![],
        }])
    }

    fn check_product(&self, s: &mut DagSession, label: &str) -> Result<()> {
        let mut want = vec![FILL; TRAIN + PAD];
        let bytes = 2 * 64 * DIM;
        want[..bytes].copy_from_slice(&self.input[..bytes]);
        same(&s.download(self.stock)?, &want, label)
    }

    fn poison(&self, s: &mut DagSession) -> Result<()> {
        s.upload(self.c, &vec![FILL; C_BYTES])?;
        s.upload(self.stock, &vec![FILL; TRAIN + PAD])
    }

    /// Every byte of C after running the given route lists in order.
    fn check(&self, s: &mut DagSession, trains: usize, steps: &[usize], label: &str) -> Result<()> {
        let mut want = vec![FILL; C_BYTES];
        for &step in steps {
            for (i, routes) in pattern(step).chunks(SLOTS).take(trains).enumerate() {
                apply(&mut want[i * (TRAIN + PAD)..][..TRAIN], &self.input, routes);
            }
        }
        same(&s.download(self.c)?, &want, label)?;
        let last = words(&pattern(*steps.last().ok_or("no route list")?));
        same(&s.download(self.routes)?, &last, "routes")
    }
}

fn same(got: &[u8], want: &[u8], label: &str) -> Result<()> {
    if got == want {
        return Ok(());
    }
    let bad = got.iter().zip(want).filter(|(a, b)| a != b).count();
    let at = got.iter().zip(want).position(|(a, b)| a != b);
    Err(format!("{label}: {bad} bytes differ, first {at:?}").into())
}

fn cores(s: &DagSession) -> Result<Cores> {
    let cores = s.mme_counters()?.ok_or("no Compact MME pair")?;
    if cores.iter().any(|c| c.fault_code != 0 || c.ack_status != 0) {
        return Err(format!("MME fault {cores:?}").into());
    }
    Ok(cores)
}

/// Require identical control blocks on both cores, except for the heartbeat.
fn untouched(before: Cores, after: Cores, label: &str) -> Result<()> {
    for (mut x, y) in before.into_iter().zip(after) {
        x.heartbeat = y.heartbeat;
        if x != y {
            return Err(format!("{label}: control block changed {x:?} -> {y:?}").into());
        }
    }
    Ok(())
}

fn need(ok: bool, what: impl Into<String>) -> Result<()> {
    if ok { Ok(()) } else { Err(what.into().into()) }
}

/// Compact, TPC-only, Compact with new routes from the TPC program.
fn check_kept(
    s: &mut DagSession,
    f: &Fixture<'_>,
    compact: [&PreparedDag; 2],
    tpc: &PreparedDag,
    trains: usize,
    step: usize,
    label: &str,
) -> Result<()> {
    let [first, second] = compact;
    s.upload(f.routes, &words(&pattern(step)))?;
    s.upload(f.next, &words(&pattern(step + 1)))?;
    f.poison(s)?;
    s.run(first)?;
    f.check(s, trains, &[step], label)?;
    let before = cores(s)?;
    need(before[0].mode != 0, format!("{label}: no active table"))?;
    let r = s.run(tpc)?;
    need(
        [r.mme_patched, r.mme_skipped, r.mme_passthrough] == [0; 3]
            && r.compute_increments == tpc.increments(),
        format!("{label}: TPC-only report {r:?}"),
    )?;
    untouched(before, cores(s)?, label)?;
    f.poison(s)?;
    let r = s.run(second)?;
    f.check(s, trains, &[step + 1], label)?;
    let after = cores(s)?;
    need(
        after[0].cfg_seq == before[0].cfg_seq && r.compute_increments == second.increments(),
        format!("{label}: handshake or reset {before:?} -> {after:?}"),
    )?;

    // The same within one call, which also reports the time of a handshake.
    s.upload(f.routes, &words(&pattern(step)))?;
    f.poison(s)?;
    let p = s.run_sequence_profiled(&[first, tpc, second])?;
    need(
        p.runs
            .iter()
            .all(|r| r.host.mme_apply.is_zero() && r.host.mme_reset.is_zero()),
        format!("{label}: handshake inside a sequence"),
    )?;
    f.check(s, trains, &[step, step + 1], label)
}

/// Programs with stock descriptors, released tables and flights still run
/// in passthrough, and the Compact program works again afterwards.
fn check_restored(
    s: &mut DagSession,
    f: &Fixture<'_>,
    compact: &PreparedDag,
    tpc: &PreparedDag,
    trains: usize,
    label: &str,
) -> Result<()> {
    let stock = s.prepare(|_| f.product())?;
    let mixed = s.prepare(|b| {
        let mut nodes = f.publish(b)?;
        nodes.extend(f.product()?);
        Ok(nodes)
    })?;
    let publish = s.prepare_flight(FlightBank::A, |b| f.publish(b))?;
    let product = s.prepare_flight(FlightBank::B, |_| f.product())?;
    s.upload(f.next, &words(&pattern(9)))?;
    for (name, program) in [
        ("stock", Some(&stock)),
        ("mixed", Some(&mixed)),
        ("flight", None),
    ] {
        let label = format!("{label} {name}");
        s.upload(f.routes, &words(&pattern(9)))?;
        f.poison(s)?;
        s.run(compact)?;
        let before = cores(s)?;
        need(before[0].mode != 0, format!("{label}: no active table"))?;
        if let Some(program) = program {
            s.run(tpc)?;
            let r = s.run(program)?;
            need(
                r.mme_passthrough != 0 && r.mme_patched + r.mme_skipped == 0,
                format!("{label}: {r:?}"),
            )?;
        } else {
            // A TPC-only flight, joined by one with a stock product.
            s.with_flights(|q| {
                let x = q.submit_inflight(&publish)?;
                let y = q.submit_inflight(&product)?;
                q.wait_flight(x)?;
                q.wait_flight(y)
            })?;
        }
        let after = cores(s)?;
        for (x, y) in before.iter().zip(&after) {
            need(
                y.mode == 0
                    && y.flags == 0
                    && y.passthrough_count != x.passthrough_count
                    && [y.patched_count, y.skipped_count] == [x.patched_count, x.skipped_count],
                format!("{label}: not passthrough {x:?} -> {y:?}"),
            )?;
        }
        f.check_product(s, &label)?;
        f.check(s, trains, &[9], &label)?;
        f.poison(s)?;
        s.run(compact)?;
        f.check(s, trains, &[9], &label)?;
    }
    // An explicit restore is the way back to passthrough for a TPC program.
    s.restore_mme_passthrough()?;
    s.run(tpc)?;
    need(cores(s)?[0].mode == 0, "TPC program left passthrough")?;
    s.release_flight(product)?;
    s.release_flight(publish)?;
    s.release(mixed)?;
    s.release(stock)
}

fn checks(s: &mut DagSession, f: &Fixture<'_>) -> Result<()> {
    let default = CompactSetupPolicy::default();
    let policies = [
        ("default", default),
        ("none", CompactSetupPolicy::NONE),
        (
            "no-share",
            CompactSetupPolicy {
                share_identical_tables: false,
                ..default
            },
        ),
        (
            "no-carry",
            CompactSetupPolicy {
                carry_verified_idle_state: false,
                ..default
            },
        ),
    ];
    let mut step = 0;
    for reports in [false, true] {
        s.set_mme_completion_reports(reports)?;
        for (name, policy) in policies {
            s.set_compact_setup_policy(policy)?;
            for trains in [1, 2] {
                let label = format!("policy={name} reports={reports} trains={trains}");
                let compact = s.prepare(|_| f.trains(trains))?;
                let twin = s.prepare(|_| f.trains(trains))?;
                let tpc = s.prepare(|b| f.publish(b))?;
                let shared = compact.shares_compact_table(&twin);
                need(
                    shared == policy.share_identical_tables,
                    format!("{label}: unexpected table sharing"),
                )?;
                for i in 0..4 {
                    // A second program may continue on a shared table.
                    let second = if shared && i % 2 == 1 {
                        &twin
                    } else {
                        &compact
                    };
                    check_kept(s, f, [&compact, second], &tpc, trains, step, &label)?;
                    step += 2;
                }
                if name == "default" || name == "none" {
                    check_restored(s, f, &compact, &tpc, trains, &label)?;
                }

                // Two retained profiles. The TPC program must not deselect.
                let other = s.prepare(|_| f.trains(3 - trains))?;
                s.install_compact_profiles(&[&compact, &other])?;
                let label = format!("{label} profiles");
                for _ in 0..2 {
                    s.run(&other)?;
                    s.run(&compact)?;
                    check_kept(s, f, [&compact; 2], &tpc, trains, step, &label)?;
                    step += 2;
                }
                if name == "default" || name == "none" {
                    // A stock program still deselects.
                    let stock = s.prepare(|_| f.product())?;
                    f.poison(s)?;
                    s.run(&tpc)?;
                    s.run(&stock)?;
                    need(cores(s)?[0].mode == 0, "profile kept for stock work")?;
                    f.check_product(s, &label)?;
                    s.release(stock)?;
                    check_kept(s, f, [&compact; 2], &tpc, trains, step, &label)?;
                    step += 2;
                }
                s.evict_compact_profiles()?;

                // Releasing the active program drops its table.
                s.run(&twin)?;
                s.release(twin)?;
                s.release(compact)?;
                s.run(&tpc)?;
                need(cores(s)?[0].mode == 0, "kept a released table")?;
                s.verify_program(&tpc)?;
                s.release(other)?;
                s.release(tpc)?;
                println!("CHECK {label} kept and restored");
            }
        }
    }
    s.set_compact_setup_policy(default)?;
    println!("CHECKED {step} route lists");
    Ok(())
}

const BETWEEN: [&str; 3] = ["nothing", "tpc", "stock"];

fn timing(s: &mut DagSession, f: &Fixture<'_>, build: &str, reverse: bool) -> Result<()> {
    s.set_mme_completion_reports(true)?;
    let list = words(&pattern(3));
    s.upload(f.routes, &list)?;
    s.upload(f.next, &list)?;
    let tpc = s.prepare(|b| f.publish(b))?;
    let stock = s.prepare(|_| f.product())?;
    let order = if reverse { "reverse" } else { "forward" };
    for trains in [1, 2] {
        let compact = s.prepare(|_| f.trains(trains))?;
        for profiles in [false, true] {
            if profiles {
                s.install_compact_profiles(&[&compact])?;
            }
            f.poison(s)?;
            for round in 0..WARMUPS + ROUNDS {
                for pos in 0..3 {
                    let turn = (round + pos) % 3;
                    let arm = if reverse { 2 - turn } else { turn };
                    let between = [None, Some(&tpc), Some(&stock)][arm];
                    // Enter each arm with the table active and aligned.
                    s.run(&compact)?;
                    s.run(&compact)?;
                    let seq = cores(s)?[0].cfg_seq;
                    // The read above is untimed and changes no state.
                    let start = Instant::now();
                    let first = between.map(|p| s.run(p)).transpose()?;
                    let middle = start.elapsed();
                    let last = s.run(&compact)?;
                    let total = start.elapsed();
                    if round < WARMUPS {
                        continue;
                    }
                    let drains = first.map_or(0, |r| r.submit_to_drain.as_nanos())
                        + last.submit_to_drain.as_nanos();
                    println!(
                        "ROW {build},{order},{},{trains},{},{pos},{},{},{},{},{drains}",
                        if profiles { "profiles" } else { "table" },
                        round - WARMUPS,
                        BETWEEN[arm],
                        cores(s)?[0].cfg_seq - seq,
                        middle.as_nanos(),
                        total.as_nanos()
                    );
                }
            }
            f.check(s, trains, &[3], "timed outputs")?;
            f.check_product(s, "timed product")?;
        }
        s.evict_compact_profiles()?;
        s.verify_program(&compact)?;
        s.release(compact)?;
    }
    s.release(tpc)?;
    s.release(stock)
}

/// Check every case, or time one build in either order.
pub fn run(timed: Option<(&str, bool)>) -> Result<()> {
    offline()?;
    preflight()?;
    let text = copy_plan().emit()?;
    let kernel = copy_plan().authenticate(Kernel::binary(&text)?)?;
    let mut s = DagSession::open_compact_mme_reports(DagConfig {
        hbm_bytes: 64 << 20,
        shared_bytes: 8 << 20,
    })?;
    let result = Fixture::new(&mut s, &kernel).and_then(|f| match timed {
        None => checks(&mut s, &f),
        Some((build, reverse)) => timing(&mut s, &f, build, reverse),
    });
    s.close()?;
    result?;
    println!("PASS {timed:?}");
    Ok(())
}
