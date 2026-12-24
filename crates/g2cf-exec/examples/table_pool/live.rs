// SPDX-License-Identifier: MIT OR Apache-2.0
//! Programs, host reference and the timing of table switches. This file uses
//! no call that is newer than the shared pages, so it also builds against an
//! earlier revision for comparison.
use g2cf_exec::{
    arena::Arena,
    packets::dag::{CompactTrain, Node, Operation},
    runtime::{
        dag::{DagConfig, DagSession, PreparedDag, ResidentBuffer, SequenceProfile},
        dag_report_preflight,
    },
};
use g2cf_mme_desc::Input;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const K: usize = 64;
const N: usize = 64;
const ROWS: usize = 8;
const MATRICES: usize = 4;
pub const SLOTS: usize = 64;
const PAD: usize = 4096;
const A_BYTES: usize = 2 * SLOTS * ROWS * K;
const BANK_BYTES: usize = 2 * MATRICES * K * N;
const C_BYTES: usize = 2 * PAD + 2 * SLOTS * ROWS * N;
/// Banks and outputs, so that any live program can have its own.
pub const BANKS: usize = 16;

fn mix(mut v: u32) -> u32 {
    v = v.wrapping_add(0x9e37_79b9);
    v ^= v >> 16;
    v = v.wrapping_mul(0x7feb_352d);
    v ^= v >> 15;
    v = v.wrapping_mul(0x846c_a68b);
    v ^ (v >> 16)
}

/// Values up to 1 in A and 2 in B keep every sum within 128, exact in BF16.
fn integers(len: usize, limit: i32, seed: u32) -> Vec<i32> {
    (0..len as u32)
        .map(|i| (mix(i ^ mix(seed)) % (2 * limit as u32 + 1)) as i32 - limit)
        .collect()
}

fn bf16(values: &[i32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&v| (((v as f32).to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn matrix(slot: usize) -> usize {
    (3 * slot + 1) % MATRICES
}

fn canary() -> Vec<u8> {
    (0..C_BYTES as u32).map(|i| mix(i) as u8).collect()
}

/// The whole output buffer after a run of `slots` slots on one bank.
fn reference(bank: usize, slots: usize) -> Vec<u8> {
    let a = integers(SLOTS * ROWS * K, 1, 1);
    let b = integers(MATRICES * K * N, 2, 100 + bank as u32);
    let mut out = canary();
    for row in 0..slots * ROWS {
        let b = &b[matrix(row / ROWS) * K * N..][..K * N];
        let sums: Vec<i32> = (0..N)
            .map(|n| (0..K).map(|k| a[row * K + k] * b[k * N + n]).sum())
            .collect();
        out[PAD + 2 * row * N..][..2 * N].copy_from_slice(&bf16(&sums));
    }
    out
}

/// One record per slot, so a program of `slots` slots has that many runs.
fn train(
    [a, b, c]: [&g2cf_exec::arena::Span; 3],
    routes: g2cf_exec::arena::Span,
    slots: usize,
) -> Result<CompactTrain> {
    let runs: Vec<_> = (1..=slots as u32).map(|end| (end, Input::Bf16)).collect();
    let bytes = |width: usize| (2 * slots * ROWS * width) as u64;
    Ok(CompactTrain::packed(
        K as u32,
        N as u32,
        ROWS as u32,
        slots as u32,
        &runs,
        a.subspan(0, bytes(K))?,
        *b,
        MATRICES as u32,
        c.subspan(PAD as u64, bytes(N))?,
        routes.subspan(0, 4 * slots as u64)?,
    )?)
}

pub struct Data {
    a: ResidentBuffer,
    banks: Vec<ResidentBuffer>,
    c: Vec<ResidentBuffer>,
    routes: ResidentBuffer,
    want: Vec<Vec<u8>>,
}

pub struct Program {
    pub dag: PreparedDag,
    pub bank: usize,
    pub slots: usize,
}

impl Data {
    fn new(s: &mut DagSession) -> Result<Self> {
        let a = s.alloc_hbm(A_BYTES as u64)?;
        s.upload(a, &bf16(&integers(SLOTS * ROWS * K, 1, 1)))?;
        let mut banks = vec![];
        let mut c = vec![];
        for i in 0..BANKS {
            let bank = s.alloc_hbm(BANK_BYTES as u64)?;
            let values = integers(MATRICES * K * N, 2, 100 + i as u32);
            s.upload(bank, &bf16(&values))?;
            banks.push(bank);
            c.push(s.alloc_hbm(C_BYTES as u64)?);
        }
        let routes = s.alloc_compact_routes(4 * SLOTS as u64)?;
        let words: Vec<u8> = (0..SLOTS)
            .flat_map(|i| ((ROWS << 16 | matrix(i)) as u32).to_le_bytes())
            .collect();
        s.upload(routes, &words)?;
        let want = (0..BANKS).map(|b| reference(b, SLOTS)).collect();
        Ok(Self {
            a,
            banks,
            c,
            routes,
            want,
        })
    }

    pub fn prepare(&self, s: &mut DagSession, bank: usize, slots: usize) -> Result<Program> {
        let spans = [&self.a, &self.banks[bank], &self.c[bank]].map(|b| b.span());
        let [a, b, c] = &spans;
        let train = train([a, b, c], self.routes.span(), slots)?;
        let nodes = vec![Node {
            op: Operation::CompactMme(train),
            after: vec![],
        }];
        let dag = s.prepare(|_| Ok(nodes.clone()))?;
        if dag.compact_records() != Some(slots as u32) {
            return Err("unexpected run table".into());
        }
        Ok(Program { dag, bank, slots })
    }

    /// Run over a canary. A table of another program would use another bank.
    pub fn check(&self, s: &mut DagSession, p: &Program) -> Result<()> {
        let fill = canary();
        s.upload(self.c[p.bank], &fill)?;
        let r = s.run(&p.dag)?;
        if [r.mme_patched, r.mme_skipped, r.mme_passthrough] != [p.slots as u32, 0, 0] {
            return Err(format!("unexpected completion {r:?}").into());
        }
        self.compare(s, p)
    }

    pub fn compare(&self, s: &mut DagSession, p: &Program) -> Result<()> {
        let got = s.download(self.c[p.bank])?;
        let split = PAD + 2 * p.slots * ROWS * N;
        if got[..split] != self.want[p.bank][..split] || got[split..] != canary()[split..] {
            return Err(format!("bank {} with {} runs differs", p.bank, p.slots).into());
        }
        Ok(())
    }
}

pub fn offline() -> Result<()> {
    let arena = Arena::hbm(0x1001_6000_0000_0000, 1 << 20)?.backing();
    let part = |i: u64| arena.subspan(i << 18, 1 << 18);
    let [a, b, c, r] = [part(0)?, part(1)?, part(2)?, part(3)?];
    let b = b.subspan(0, BANK_BYTES as u64)?;
    for slots in 1..=SLOTS {
        train([&a, &b, &c], r, slots)?;
    }
    // Any two banks give other outputs, already in the first slot.
    for i in 0..BANKS {
        let first = reference(i, 1);
        if (0..i).any(|j| first == reference(j, 1)) {
            return Err("two banks share an output".into());
        }
    }
    println!("PASS offline plans");
    Ok(())
}

/// Check the image and the SCAL override without opening the device.
pub fn preflight() -> Result<()> {
    dag_report_preflight()?;
    println!("PASS preflight");
    Ok(())
}

pub fn with_session(f: impl FnOnce(&mut DagSession) -> Result<()>) -> Result<()> {
    preflight()?;
    let mut s = DagSession::open_compact_mme_reports(DagConfig {
        hbm_bytes: 32 << 20,
        shared_bytes: 16 << 20,
    })?;
    let result = f(&mut s);
    s.close()?;
    result?;
    println!("PASS closed");
    Ok(())
}

pub fn data(s: &mut DagSession) -> Result<Data> {
    Data::new(s)
}

/// Mean time to install the next table, without the first run of the call,
/// which leaves another set of programs.
pub fn switch_ns(r: &SequenceProfile) -> u128 {
    let runs = &r.runs[1..];
    let sum: u128 = runs.iter().map(|r| r.host.mme_apply.as_nanos()).sum();
    sum / runs.len() as u128
}

/// Lengths of the two tables that take turns.
const PAIRS: [usize; 4] = [1, 20, 34, 64];
const ROUNDS: usize = 30;
const TURNS: usize = 8;

/// Time every switch between two tables, by configuration and by profile.
pub fn time(s: &mut DagSession, label: &str) -> Result<()> {
    let data = data(s)?;
    // Moves all later tables off the page start where tables share pages.
    let first = data.prepare(s, 0, 3)?;
    let mut pairs = vec![];
    for (i, slots) in PAIRS.into_iter().enumerate() {
        pairs.push([1, 2].map(|j| data.prepare(s, 2 * i + j, slots)));
    }
    let mut programs = vec![];
    for [x, y] in pairs {
        programs.push([x?, y?]);
    }
    for profiles in [false, true] {
        if profiles {
            let all: Vec<_> = programs.iter().flatten().map(|p| &p.dag).collect();
            s.install_compact_profiles(&all)?;
        }
        let kind = if profiles { "profile" } else { "handshake" };
        for round in 0..ROUNDS {
            for i in 0..PAIRS.len() {
                let i = if round % 2 == 0 {
                    i
                } else {
                    PAIRS.len() - 1 - i
                };
                let [x, y] = &programs[i];
                let turns: Vec<_> = (0..TURNS)
                    .map(|t| if t % 2 == 0 { &x.dag } else { &y.dag })
                    .collect();
                let r = s.run_sequence_profiled(&turns)?;
                println!(
                    "TIME {label},{kind},{},{round},{},{},{}",
                    PAIRS[i],
                    switch_ns(&r),
                    r.wall.as_nanos(),
                    r.validation.as_nanos()
                );
            }
        }
        for p in programs.iter().flatten() {
            data.check(s, p)?;
        }
    }
    s.evict_compact_profiles()?;
    data.check(s, &first)?;
    for p in programs.into_iter().flatten().chain([first]) {
        s.verify_program(&p.dag)?;
        s.release(p.dag)?;
    }
    s.restore_mme_passthrough()?;
    println!("TIMED {label} outputs match");
    Ok(())
}
