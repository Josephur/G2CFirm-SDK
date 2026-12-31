// SPDX-License-Identifier: MIT OR Apache-2.0
//! Data-dependent exchange chains. Each send is computed on the card from
//! bytes that the previous exchange delivered. Two fixed send buffers and
//! two fixed receive slots alternate for the whole program, and the same
//! resident programs repeat for many launches of one joined session.
use super::*;
use crate::packets::dag::{Dag, MAX_RESIDENT_PROGRAMS};
use session::model::History;
use std::collections::BTreeMap;

const WORDS: Plan = Plan { kernel: Pointwise::U32XorAdd, unroll: 1 };
const CODE_BYTES: u64 = 2 * KERNEL_BYTES;
/// Host comparison unit. Witnesses of several steps share one transfer.
const CHUNK: u64 = 8 << 20;
/// Replay at most this many launches of each size in a dry run.
const REPLAY_LAUNCHES: u32 = 200;
/// Skip the packet replay above this total of synthetic card memory.
const REPLAY_BYTES: u64 = 1 << 30;
const TICKS_PER_US: f64 = 50.0;

pub const CHAIN_DEFAULT_SIZES: [u32; 3] = [2048, 8192, 35840];
pub const CHAIN_DEFAULT_STEPS: u32 = 200;
pub const CHAIN_MAX_LAUNCHES: u32 = 100_000;
pub const CHAIN_MAX_SOAK_SECS: u64 = 6 * 3600;

/// Options of one chain qualification. `cfg.timeout_secs` limits a single
/// launch. `soak_secs` is the time during which new launches may start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChainOptions {
    /// Compute the next send on the MME. The per-step witness stays on TPC.
    pub mme: bool,
    /// Place an independent 8 MiB TPC copy between each signal and wait.
    pub load: bool,
    /// Launches of every size, in turn, within one session.
    pub launches: u32,
    pub soak_secs: u64,
}

impl Default for ChainOptions {
    fn default() -> Self {
        Self { mme: false, load: false, launches: 100, soak_secs: 120 }
    }
}

fn mix(mut x: u32) -> u32 {
    x = (x ^ (x >> 16)).wrapping_mul(0x85eb_ca6b);
    x = (x ^ (x >> 13)).wrapping_mul(0xc2b2_ae35);
    x ^ (x >> 16)
}

/// Both transforms permute the values of a shard, so that one wrong byte
/// remains visible in every later send computed from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Transform {
    /// `(x ^ mask) + bias` on 32-bit words, different in each step.
    Tpc,
    /// Rotate each row of 64 BF16 values by one column.
    Mme,
}

impl Transform {
    fn scalars(stage: usize) -> [u32; 2] {
        let k = stage as u32;
        [mix(2 * k + 1), mix(2 * k + 2) | 1]
    }

    fn apply(self, stage: usize, src: &[u8]) -> Vec<u8> {
        match self {
            Self::Tpc => {
                let [mask, bias] = Self::scalars(stage);
                src.chunks_exact(4)
                    .flat_map(|w| {
                        let x = u32::from_le_bytes(w.try_into().unwrap());
                        (x ^ mask).wrapping_add(bias).to_le_bytes()
                    })
                    .collect()
            }
            Self::Mme => src.chunks_exact(128).flat_map(|row| [&row[2..], &row[..2]].concat()).collect(),
        }
    }

    /// Adjacent launches differ in every word of every shard, so output or
    /// receive data left over from the previous launch cannot pass.
    fn input(self, launch: u32, card: usize, bytes: usize) -> Vec<u8> {
        match self {
            Self::Tpc => {
                let tag = (launch.wrapping_mul(8) + card as u32).wrapping_mul(0x9e37_79b1);
                (0..bytes as u32 / 4)
                    .flat_map(|i| mix(i.wrapping_mul(0x27d4_eb2f).wrapping_add(tag)).to_le_bytes())
                    .collect()
            }
            // Finite normal BF16. The row offset of a sender and launch is
            // a multiple of 64 columns, which no rotation within a row
            // reaches. 37 is a unit modulo 28672 = 64 * 448.
            Self::Mme => {
                let row = card + 4 * (launch as usize % 112);
                (0..bytes / 2)
                    .flat_map(|i| (0x0800 + (37 * (i + 64 * row) % 28672) as u16).to_le_bytes())
                    .collect()
            }
        }
    }
}

/// `B[(j + 1) % 64][j] = 1`. Each output is one input times one.
fn rotation() -> Vec<u8> {
    let mut b = vec![0; mme::TILE as usize];
    for j in 0..64 {
        let at = (((j + 1) % 64) * 64 + j) * 2;
        b[at..at + 2].copy_from_slice(&0x3f80u16.to_le_bytes());
    }
    b
}

/// The peer whose shard feeds the next send. Every link takes a turn.
fn source(card: usize, step: usize, n: usize) -> usize {
    (card + 1 + step % (n - 1)) % n
}

struct Buffers {
    input: Span,
    tx: [Span; 2],
    /// All peer shards of one slot are adjacent, in card order.
    rx: [Span; 2],
    /// One copy of the whole receive slot per step, never overwritten.
    witness: Span,
    ticks: Span,
    rotation: Option<Span>,
    load: Option<(Span, Span)>,
}

struct Program {
    bytes: u64,
    transform: Transform,
    plan: ExchangePlan,
    cards: Vec<Buffers>,
}

struct Kernels<'a> {
    copy: &'a Authenticated<'a>,
    words: &'a Authenticated<'a>,
}

#[derive(Clone, Copy)]
struct Code {
    copy: Span,
    words: Span,
}

struct Sizes {
    wire: u64,
    data: u64,
}

impl Sizes {
    fn new(cfg: &ProgExchangeConfig, opts: ChainOptions) -> Self {
        let n = cfg.modules.len() as u64;
        let steps = u64::from(cfg.steps);
        let mut out = Self { wire: 0, data: 0 };
        for &bytes in &cfg.sizes {
            let bytes = u64::from(bytes);
            out.wire += 2 * n * bytes;
            out.data += bytes * (1 + steps * (n - 1)) + 256 * steps;
            out.data += if opts.mme { mme::TILE } else { 0 };
            out.data += if opts.load { 2 * LOAD_BYTES } else { 0 };
        }
        out.wire = out.wire.next_multiple_of(4096);
        out.data = out.data.next_multiple_of(1 << 20);
        out
    }
}

/// Lay out every size in the same order on each card.
fn programs(cfg: &ProgExchangeConfig, opts: ChainOptions, memory: &[ExchangeMemory], data: &[Span]) -> Result<Vec<Program>> {
    let n = cfg.modules.len();
    let steps = u64::from(cfg.steps);
    let mut arenas = memory
        .iter()
        .zip(data)
        .map(|(m, d)| {
            Ok((Arena::hbm(m.hbm.address(), m.hbm.bytes())?, Arena::hbm(d.address(), d.bytes())?))
        })
        .collect::<Result<Vec<_>>>()?;
    let dummy_tx: Vec<_> = memory.iter().map(|m| m.dummy_tx).collect();
    let dummy_rx: Vec<_> = memory.iter().map(|m| m.dummy_rx).collect();
    let mut out = vec![];
    for &bytes in &cfg.sizes {
        let bytes = u64::from(bytes);
        let slot = bytes * (n as u64 - 1);
        let mut cards = vec![];
        for (wire, h) in &mut arenas {
            cards.push(Buffers {
                input: h.persistent(bytes, 128)?,
                tx: [wire.persistent(bytes, 128)?, wire.persistent(bytes, 128)?],
                rx: [wire.persistent(slot, 128)?, wire.persistent(slot, 128)?],
                witness: h.persistent(slot * steps, 128)?,
                ticks: h.persistent(256 * steps, 128)?,
                rotation: if opts.mme { Some(h.persistent(mme::TILE, 128)?) } else { None },
                load: if opts.load {
                    Some((h.persistent(LOAD_BYTES, 128)?, h.persistent(LOAD_BYTES, 128)?))
                } else {
                    None
                },
            });
        }
        let mut specs = vec![];
        for k in 0..cfg.steps as usize {
            let tx = cards.iter().map(|b| b.tx[k % 2]).collect();
            let mut rx = vec![vec![None; n]; n];
            for (dst, row) in rx.iter_mut().enumerate() {
                for (i, src) in (0..n).filter(|&src| src != dst).enumerate() {
                    row[src] = Some(at(cards[dst].rx[k % 2], i, bytes)?);
                }
            }
            specs.push(ExchangeStepSpec::all_gather(tx, rx).with_active_lanes(7));
        }
        let plan = ExchangePlan::build(&cfg.modules, &specs, &dummy_tx, &dummy_rx, 0)?.with_inter_step_barrier(true);
        let transform = if opts.mme { Transform::Mme } else { Transform::Tpc };
        out.push(Program { bytes, transform, plan, cards });
    }
    Ok(out)
}

impl Program {
    fn steps(&self) -> usize {
        self.plan.user_exchange_count()
    }

    fn slot(&self) -> u64 {
        self.bytes * (self.cards.len() as u64 - 1)
    }

    // One operation writes the whole shard. A rewrite of a send buffer must
    // cover everything that the earlier signal read from it.
    fn advance(&self, b: &Buffers, stage: usize, src: Span, dst: Span, code: Code, kernels: &Kernels<'_>) -> Result<Operation> {
        if self.transform == Transform::Tpc {
            return tile(kernels.words, code.words, 64, src, dst, &Transform::scalars(stage));
        }
        let matrix = |s: Span| g2cf_mme_desc::Bf16Matrix::new(s.address(), s.bytes(), 64);
        let rotation = b.rotation.ok_or("missing rotation matrix")?;
        Ok(Operation::Gemm(g2cf_mme_desc::Gemm::bf16(u32::try_from(src.bytes() / 128)?, 64, 64,
            matrix(src), matrix(rotation), matrix(dst)).map_err(|e| format!("BF16 rotation geometry {e:?}"))?))
    }

    fn graph<'a>(&'a self, card: usize, code: Code, kernels: &Kernels<'a>) -> Result<ExchangeGraph<'a>> {
        let n = self.cards.len();
        let steps = self.steps();
        let b = &self.cards[card];
        let mut nodes = vec![Node { op: self.advance(b, 0, b.input, b.tx[0], code, kernels)?, after: vec![] }];
        let mut prev = vec![0];
        let mut last_load = None;
        for k in 0..steps {
            let stamp = |i| at(b.ticks, i, 128);
            let signal = self.plan.signal_op(card, k)?.with_timestamp(stamp(2 * k)?);
            nodes.push(Node { op: Operation::ExternalSignal(signal), after: prev });
            let sent = nodes.len() - 1;
            if let Some((src, dst)) = b.load {
                let after = [sent].into_iter().chain(last_load).collect();
                nodes.push(Node { op: tile(kernels.copy, code.copy, 128, src, dst, &[])?, after });
                last_load = Some(nodes.len() - 1);
            }
            let wait = self.plan.wait_op(card, k)?.with_timestamp(stamp(2 * k + 1)?);
            nodes.push(Node { op: Operation::ExternalWait(wait), after: vec![sent] });
            let arrived = nodes.len() - 1;
            // All readers gate the next signal, which permits the peers to
            // overwrite the other slot and later this one.
            let slot = b.rx[k % 2];
            prev = vec![];
            for i in 0..n - 1 {
                let out = at(at(b.witness, k, self.slot())?, i, self.bytes)?;
                nodes.push(Node {
                    op: tile(kernels.copy, code.copy, 128, at(slot, i, self.bytes)?, out, &[])?,
                    after: vec![arrived],
                });
                prev.push(nodes.len() - 1);
            }
            let src = source(card, k, n);
            let shard = at(slot, src - usize::from(src > card), self.bytes)?;
            let op = self.advance(b, k + 1, shard, b.tx[(k + 1) % 2], code, kernels)?;
            nodes.push(Node { op, after: vec![arrived] });
            prev.push(nodes.len() - 1);
        }
        prev.extend(last_load);
        self.plan.append_closing_nodes(card, &mut nodes, prev)?;
        let mut buffers = vec![b.input, b.witness, b.ticks];
        buffers.extend(b.tx.iter().chain(&b.rx).copied());
        buffers.extend(b.rotation);
        let mut reuse = b.tx.to_vec();
        for slot in b.rx {
            for i in 0..n - 1 {
                reuse.push(at(slot, i, self.bytes)?);
            }
        }
        if let Some((src, dst)) = b.load {
            buffers.extend([src, dst]);
            reuse.push(dst);
        }
        let mut windows = vec![(code.copy, kernels.copy)];
        if self.transform == Transform::Tpc {
            windows.push((code.words, kernels.words));
        }
        Ok(ExchangeGraph { plan: &self.plan, nodes, buffers, reuse, kernels: windows })
    }

    /// Recompute the chain on the host and compare every delivered byte of
    /// every step, then both send buffers. Returns the bytes compared.
    fn verify(&self, launch: u32, mut read: impl FnMut(usize, Span) -> Result<Vec<u8>>) -> Result<u64> {
        let n = self.cards.len();
        let steps = self.steps();
        let mut state: Vec<_> = (0..n)
            .map(|c| self.transform.apply(0, &self.transform.input(launch, c, self.bytes as usize)))
            .collect();
        // Sends of the last two steps. The older one filled this slot before.
        let mut old: Vec<Vec<Vec<u8>>> = vec![];
        let mut checked = 0;
        let per = (CHUNK / self.slot()).max(1) as usize;
        for base in (0..steps).step_by(per) {
            let count = per.min(steps - base);
            let got = (0..n)
                .map(|c| {
                    let part = self.cards[c].witness.subspan(base as u64 * self.slot(), count as u64 * self.slot())?;
                    let bytes = read(c, part)?;
                    if bytes.len() as u64 != part.bytes() {
                        return Err("short witness read".into());
                    }
                    Ok(bytes)
                })
                .collect::<Result<Vec<_>>>()?;
            for k in base..base + count {
                for (c, bytes) in got.iter().enumerate() {
                    let row = &bytes[(k - base) * self.slot() as usize..][..self.slot() as usize];
                    for (src, part) in (0..n).filter(|&src| src != c).zip(row.chunks_exact(self.bytes as usize)) {
                        let stale = (old.len() == 2).then(|| old[0][src].as_slice());
                        compare(part, &state[src], stale).map_err(|e| {
                            format!("chain mismatch bytes={} launch={launch} step={k} card={c} peer={src} {e}", self.bytes)
                        })?;
                        checked += self.bytes;
                    }
                }
                let next = (0..n).map(|c| self.transform.apply(k + 1, &state[source(c, k, n)])).collect();
                old.push(std::mem::replace(&mut state, next));
                if old.len() > 2 {
                    old.remove(0);
                }
            }
        }
        for (c, b) in self.cards.iter().enumerate() {
            for (tx, want) in [(b.tx[steps % 2], &state[c]), (b.tx[(steps - 1) % 2], &old[1][c])] {
                compare(&read(c, tx)?, want, None)
                    .map_err(|e| format!("chain mismatch bytes={} launch={launch} final send card={c} {e}", self.bytes))?;
                checked += self.bytes;
            }
        }
        Ok(checked)
    }
}

fn compare(got: &[u8], want: &[u8], stale: Option<&[u8]>) -> Result<()> {
    if got == want {
        return Ok(());
    }
    if got.len() != want.len() {
        return Err("length differs".into());
    }
    let wrong: Vec<_> = (0..got.len()).filter(|&i| got[i] != want[i]).collect();
    // Contents of the previous use of the slot point at an early release.
    let earlier = stale.map_or(0, |s| wrong.iter().filter(|&&i| got[i] == s[i]).count());
    Err(format!("first_byte={} wrong={} equal_to_previous_slot_use={earlier}", wrong[0], wrong.len()).into())
}

fn tile(kernel: &Authenticated<'_>, code: Span, lanes: u32, src: Span, dst: Span, scalars: &[u32]) -> Result<Operation> {
    let rows = u32::try_from(src.bytes() / 256)?;
    Ok(Operation::Tpc(kernel.launch(
        &[src, dst, code],
        code,
        &[Tensor::dense(src, &[lanes, rows])?, Tensor::dense(dst, &[lanes, rows])?],
        scalars,
        IndexSpace { base: [0; 5], grid: [1, rows, 1, 1, 1], box_size: [1, rows.div_ceil(24), 1, 1, 1], first_tpc: 0 },
        Cache::Prefetch,
    )?))
}

/// Exact tick counts. A 20 ns clock leaves few distinct values, so millions
/// of samples stay small and files of several jobs can be added up.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Dist {
    bins: BTreeMap<u32, u64>,
    count: u64,
}

impl Dist {
    fn add(&mut self, ticks: u32) {
        *self.bins.entry(ticks).or_default() += 1;
        self.count += 1;
    }

    /// Nearest rank, as in [`TickSummary`](prog_check::TickSummary).
    fn rank(&self, per_mille: u64) -> u32 {
        let want = (u128::from(self.count) * u128::from(per_mille)).div_ceil(1000).max(1);
        let mut seen = 0u128;
        for (&ticks, &n) in &self.bins {
            seen += u128::from(n);
            if seen >= want {
                return ticks;
            }
        }
        0
    }

    fn within(&self, ticks: u32) -> u64 {
        self.bins.range(..=ticks).map(|(_, n)| n).sum()
    }

    fn line(&self, label: &str) -> String {
        let us = |ticks: u32| f64::from(ticks) / TICKS_PER_US;
        format!(
            "DIST {label} count={} min_p50_p90_p99_p999_max_us={:.2}/{:.2}/{:.2}/{:.2}/{:.2}/{:.2} within_5us={} within_10us={}",
            self.count, us(self.rank(0)), us(self.rank(500)), us(self.rank(900)), us(self.rank(990)),
            us(self.rank(999)), us(self.rank(1000)), self.within(250), self.within(500)
        )
    }

    fn histogram(&self, label: &str) -> String {
        let bins: Vec<_> = self.bins.iter().map(|(t, n)| format!("{t}:{n}")).collect();
        format!("HIST {label} ticks={}", bins.join(","))
    }
}

#[derive(Default)]
struct Timing {
    /// First exchange of each launch, reported apart from the others.
    first: Dist,
    rest: Dist,
    /// Release to the next signal: the consumers and the next producer.
    compute: Dist,
    worst: Vec<(u32, u32, usize)>,
}

impl Timing {
    fn record(&mut self, launch: u32, waits: &[u32], gaps: &[u32]) {
        for (k, &ticks) in waits.iter().enumerate() {
            if k == 0 { self.first.add(ticks) } else { self.rest.add(ticks) }
            if self.worst.len() < 10 || self.worst.last().is_some_and(|w| ticks > w.0) {
                self.worst.push((ticks, launch, k));
                self.worst.sort_by_key(|w| std::cmp::Reverse(w.0));
                self.worst.truncate(10);
            }
        }
        for &ticks in gaps {
            self.compute.add(ticks);
        }
    }

    fn print(&self, label: &str) {
        for (phase, dist) in [("first", &self.first), ("rest", &self.rest), ("compute", &self.compute)] {
            if dist.count != 0 {
                println!("{}", dist.line(&format!("{label} phase={phase}")));
                println!("{}", dist.histogram(&format!("{label} phase={phase}")));
            }
        }
        let worst: Vec<_> = self.worst.iter()
            .map(|(t, launch, k)| format!("{:.2}us@launch{launch}/step{k}", f64::from(*t) / TICKS_PER_US)).collect();
        println!("WORST {label} {}", worst.join(" "));
    }
}

/// Everything observed for one size, on each card and for the group.
struct Record {
    launches: u32,
    checked: u64,
    windows: u64,
    empty_refills: u64,
    /// One entry per card. The last holds the slowest card of each exchange.
    timing: Vec<Timing>,
}

impl Record {
    fn new(cards: usize) -> Self {
        Self { launches: 0, checked: 0, windows: 0, empty_refills: 0, timing: (0..=cards).map(|_| Timing::default()).collect() }
    }

    fn time(&mut self, launch: u32, raw: &[Vec<u8>], steps: usize) -> Result<()> {
        let mut slowest = vec![0; steps];
        for (raw, timing) in raw.iter().zip(&mut self.timing) {
            let (waits, gaps) = decode_card_clock_samples_with_gaps(raw, steps)?;
            timing.record(launch, &waits, &gaps);
            for (max, t) in slowest.iter_mut().zip(waits) {
                *max = t.max(*max);
            }
        }
        self.timing.last_mut().unwrap().record(launch, &slowest, &[]);
        Ok(())
    }

    fn print(&self, cfg: &ProgExchangeConfig, opts: ChainOptions, bytes: u64) {
        let load = if opts.load { "tpc_copy" } else { "idle" };
        println!("CHAIN bytes={bytes} load={load} launches={} steps={} exchanges={} compared_bytes={} mismatches=0 windows={} empty_refills={}",
            self.launches, cfg.steps, u64::from(self.launches) * u64::from(cfg.steps), self.checked, self.windows, self.empty_refills);
        let names = cfg.modules.iter().map(|m| format!("mod={m}")).chain(["mod=slowest".into()]);
        for (name, timing) in names.zip(&self.timing) {
            if self.launches != 0 {
                timing.print(&format!("{name} bytes={bytes} load={load}"));
            }
        }
    }
}

fn wire_total(programs: &[Program], launches: u32) -> Result<u32> {
    let steps: usize = programs.iter().map(|p| p.plan.total_exchange_count()).sum();
    Ok(u32::try_from(steps as u64 * u64::from(launches)).map_err(|_| "chain needs fewer exchanges per port")?)
}

fn kernels_text() -> Result<(Vec<u8>, Vec<u8>)> {
    Ok((COPY.emit()?, WORDS.emit()?))
}

fn live(s: &mut ExchangeSession, locals: &mut [Local], cfg: &ProgExchangeConfig, opts: ChainOptions, stop: Instant) -> Result<()> {
    let n = cfg.modules.len();
    let sizes = Sizes::new(cfg, opts);
    let (copy, words) = kernels_text()?;
    let copy = COPY.authenticate(Kernel::binary(&copy)?)?;
    let words = WORDS.authenticate(Kernel::binary(&words)?)?;
    let kernels = Kernels { copy: &copy, words: &words };
    let mut data = vec![];
    let mut code = vec![];
    for (c, local) in locals.iter().enumerate() {
        data.push(s.alloc_hbm(c, sizes.data)?.span());
        code.push(Code { copy: local.code.span(), words: s.stage_kernel(c, &words)?.span() });
    }
    let memory = s.memory().to_vec();
    let programs = programs(cfg, opts, &memory, &data)?;
    for (id, p) in programs.iter().enumerate() {
        for (c, b) in p.cards.iter().enumerate() {
            // Poison once. Later launches must replace the previous data,
            // which differs from theirs in every word.
            for span in b.tx.iter().chain(&b.rx).chain([&b.witness]) {
                fill(s, c, *span, 0xa5)?;
            }
            if let Some(r) = b.rotation { s.upload(c, r, &rotation())?; }
            if let Some((src, dst)) = b.load {
                fill(s, c, src, 0x37)?;
                fill(s, c, dst, 0xd3)?;
            }
        }
        let graphs = (0..n).map(|c| p.graph(c, code[c], &kernels)).collect::<Result<Vec<_>>>()?;
        s.register_tiled(id as u8, &graphs)?;
    }
    for (c, work) in locals.iter_mut().enumerate() { work.run_joined(s, c)?; }
    let before = s.port_snapshot(programs.len(), 1)?;
    let mut records: Vec<_> = programs.iter().map(|_| Record::new(n)).collect();
    let start = Instant::now();
    let result = (|| -> Result<()> {
        let checkpoint = opts.launches.div_ceil(16);
        for launch in 0..opts.launches {
            for (id, (p, record)) in programs.iter().zip(&mut records).enumerate() {
                check_not_stopped()?;
                if Instant::now() >= stop {
                    return Err(format!("INCOMPLETE time budget ended before launch {launch} of {} at {} bytes",
                        opts.launches, p.bytes).into());
                }
                for (c, b) in p.cards.iter().enumerate() {
                    let input = p.transform.input(launch, c, p.bytes as usize);
                    for (i, part) in input.chunks(CHUNK as usize).enumerate() {
                        s.upload(c, b.input.subspan(i as u64 * CHUNK, part.len() as u64)?, part)?;
                    }
                    fill(s, c, b.ticks, 0xa5)?;
                }
                let report = s.run_report(id as u8)?;
                record.checked += p.verify(launch, |c, span| fetch(s, c, span))?;
                let raw = p.cards.iter().enumerate().map(|(c, b)| s.download(c, b.ticks)).collect::<Result<Vec<_>>>()?;
                record.time(launch, &raw, p.steps())?;
                for q in &report.queue_stats {
                    record.windows += u64::from(q.submissions);
                    record.empty_refills += u64::from(q.empty_refills);
                }
                record.launches += 1;
            }
            if (launch + 1) % checkpoint == 0 || launch + 1 == opts.launches {
                for (c, work) in locals.iter_mut().enumerate() { work.run_joined(s, c)?; }
                for p in &programs {
                    for (c, b) in p.cards.iter().enumerate() {
                        if let Some((_, dst)) = b.load {
                            if s.download(c, dst)?.iter().any(|&x| x != 0x37) {
                                return Err(format!("load mismatch card={c} launch={launch}").into());
                            }
                            fill(s, c, dst, 0xd3)?;
                        }
                    }
                }
                println!("PROGRESS launches={}/{} elapsed_s={:.1} mismatches=0", launch + 1, opts.launches, start.elapsed().as_secs_f64());
            }
        }
        Ok(())
    })();
    // Keep the evidence of the verified launches when a later one fails.
    for (p, record) in programs.iter().zip(&records) { record.print(cfg, opts, p.bytes); }
    result?;
    let ports = 3 * n * (n - 1);
    let total = wire_total(&programs, opts.launches)?;
    let runs = opts.launches * programs.len() as u32;
    endurance::audit(&before, &s.port_snapshot(programs.len(), 1)?, ports, runs, total)?;
    println!("AUDIT ports={ports} slots={} launches={runs} exchanges_per_port={total} past_32767={} counters=zero markers=zero elapsed_s={:.1}",
        programs.len(), total > 32767, start.elapsed().as_secs_f64());
    Ok(())
}

fn fetch(s: &mut ExchangeSession, card: usize, span: Span) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(usize::try_from(span.bytes())?);
    while (out.len() as u64) < span.bytes() {
        let off = out.len() as u64;
        out.extend(s.download(card, span.subspan(off, CHUNK.min(span.bytes() - off))?)?);
    }
    Ok(out)
}

fn fill(s: &mut ExchangeSession, card: usize, span: Span, byte: u8) -> Result<()> {
    let mut off = 0;
    while off < span.bytes() {
        let len = CHUNK.min(span.bytes() - off);
        s.upload(card, span.subspan(off, len)?, &vec![byte; len as usize])?;
        off += len;
    }
    Ok(())
}

/// Lower every size on synthetic addresses. In a dry run also execute the
/// encoded lists and NIC slots. This checks bytes, order and counters. It
/// has no notion of time and yields no latency.
fn offline(cfg: &ProgExchangeConfig, opts: ChainOptions, config: DagConfig, stop: Instant) -> Result<()> {
    let n = cfg.modules.len();
    let sizes = Sizes::new(cfg, opts);
    let window = Arena::hbm(0x1001_6000_5900_0000, CODE_BYTES)?.backing();
    let code = Code { copy: window.subspan(0, KERNEL_BYTES)?, words: window.subspan(KERNEL_BYTES, KERNEL_BYTES)? };
    let m = ExchangeMemory::offline(Arena::hbm(0x1001_6001_8000_0000, sizes.wire + session::PREFIX)?.backing())?;
    let data = Arena::hbm(0x1001_6004_8000_0000, sizes.data)?.backing();
    let memory = vec![m; n];
    let (copy, words) = kernels_text()?;
    let copy = COPY.authenticate(Kernel::binary(&copy)?)?;
    let words = WORDS.authenticate(Kernel::binary(&words)?)?;
    let kernels = Kernels { copy: &copy, words: &words };
    let programs = programs(cfg, opts, &memory, &vec![data; n])?;
    let commands = session::model::commands(n)?;
    let mut used = 0;
    let mut images: Vec<(Vec<ExchangeGraph<'_>>, Vec<Dag>)> = vec![];
    for p in &programs {
        let room = commands.subspan(used, commands.bytes() - used)?;
        let graphs = (0..n).map(|c| p.graph(c, code, &kernels)).collect::<Result<Vec<_>>>()?;
        let dags = graphs.iter().enumerate().map(|(c, g)| g.compile_in(c, m, room, data, window, true)).collect::<Result<Vec<_>>>()?;
        let pages = dags.iter().map(Dag::command_pages).max().unwrap();
        used += pages as u64 * 4096;
        if cfg.dry_run {
            for (module, dag) in cfg.modules.iter().zip(&dags) {
                println!("DRY_RUN chain card={module} bytes={} steps={} credits={} windows={} pages={} digest={:016x}", p.bytes, cfg.steps,
                    dag.increments(), dag.exchange_window_increments(128)?.len(), dag.command_pages(), p.plan.schedule_digest());
            }
        }
        images.push((graphs, dags));
    }
    // All programs stay resident together, beside the second kernel.
    DagSession::check_qualification_pages(config, &[((used + KERNEL_BYTES).div_ceil(4096) as usize, 0)])?;
    if !cfg.dry_run {
        return Ok(());
    }
    let resident = n as u64 * (m.hbm.bytes() + data.bytes());
    if resident > REPLAY_BYTES {
        println!("DRY_RUN chain status=LOWERED replay=skipped synthetic_bytes={resident}");
        return Ok(());
    }
    let launches = opts.launches.min(REPLAY_LAUNCHES);
    let peak = replay(&programs, &images, &memory, data, launches, stop)?;
    println!("DRY_RUN chain status=REPLAYED launches={launches}/{} exchanges_per_port={} past_32767={} peak_tpc_edma_ack_trigger_arrival={peak:?} residual=0 mismatches=0 timing=none",
        opts.launches, wire_total(&programs, launches)?, wire_total(&programs, launches)? > 32767);
    Ok(())
}

/// A replay that ran out of time has the same exit code as a live job.
fn replay_code(result: Result<()>) -> Result<u8> {
    match result {
        Err(e) if e.to_string().starts_with("INCOMPLETE") => {
            println!("DRY_RUN chain status=INCOMPLETE {e}");
            Ok(EXIT_INCOMPLETE)
        }
        other => other.map(|()| EXIT_PASS),
    }
}

fn replay(programs: &[Program], images: &[(Vec<ExchangeGraph<'_>>, Vec<Dag>)], memory: &[ExchangeMemory],
    data: Span, launches: u32, stop: Instant) -> Result<[u16; 5]> {
    let n = memory.len();
    let mut wire: Vec<_> = memory.iter().map(|m| vec![0xa5; m.hbm.bytes() as usize]).collect();
    let mut resident = vec![vec![(data, vec![0xa5; data.bytes() as usize])]; n];
    let slice = |arena: Span, s: Span| {
        let start = (s.address() - arena.address()) as usize;
        start..start + s.bytes() as usize
    };
    for b in programs.iter().flat_map(|p| p.cards.iter().enumerate()) {
        let (c, b) = b;
        let bytes = &mut resident[c][0].1;
        if let Some(r) = b.rotation { bytes[slice(data, r)].copy_from_slice(&rotation()); }
        if let Some((src, _)) = b.load { bytes[slice(data, src)].fill(0x37); }
    }
    let mut history = History::default();
    for launch in 0..launches {
        for (p, (graphs, dags)) in programs.iter().zip(images) {
            check_not_stopped()?;
            if Instant::now() >= stop {
                return Err(format!("INCOMPLETE replay time budget ended before launch {launch} of {launches}").into());
            }
            for (c, b) in p.cards.iter().enumerate() {
                resident[c][0].1[slice(data, b.input)].copy_from_slice(&p.transform.input(launch, c, p.bytes as usize));
            }
            ExchangeGraph::replay_session(graphs, memory, &mut wire, dags, &mut resident, &mut history)?;
            p.verify(launch, |c, span| {
                Ok(if memory[c].hbm.contains(span) {
                    wire[c][slice(memory[c].hbm, span)].to_vec()
                } else {
                    resident[c][0].1[slice(data, span)].to_vec()
                })
            })?;
            for (c, b) in p.cards.iter().enumerate() {
                if let Some((_, dst)) = b.load
                    && resident[c][0].1[slice(data, dst)].iter().any(|&x| x != 0x37) {
                    return Err(format!("load mismatch card={c} launch={launch}").into());
                }
            }
        }
    }
    history.audit(3 * n * (n - 1), wire_total(programs, launches)?)?;
    Ok(history.peak)
}

/// Repeat chained exchanges whose sends depend on earlier receives. Every
/// size keeps its own resident slot and the sizes take turns.
pub fn run_chain(cfg: ProgExchangeConfig, opts: ChainOptions) -> Result<u8> {
    if cfg.mode != ExchangeMode::AllToAll || !cfg.wait_armed || cfg.pace_us != 0 || cfg.prog_sha.is_some() {
        return Err("chain requires all-to-all, pre-arm, pinned images and zero pacing".into());
    }
    // An odd count would add a closing exchange on one lane only.
    if !(4..=512).contains(&cfg.steps) || !cfg.steps.is_multiple_of(2) {
        return Err("chain needs an even count of 4..=512 steps, so that every slot is reused".into());
    }
    if !(1..=CHAIN_MAX_LAUNCHES).contains(&opts.launches) || !(5..=CHAIN_MAX_SOAK_SECS).contains(&opts.soak_secs) {
        return Err(format!("chain needs 1..={CHAIN_MAX_LAUNCHES} launches and a time budget of 5..={CHAIN_MAX_SOAK_SECS} s").into());
    }
    let limit = if opts.mme { 65536 } else { MAX_EXCHANGE_BYTES };
    let distinct: std::collections::BTreeSet<_> = cfg.sizes.iter().collect();
    if cfg.sizes.is_empty() || cfg.sizes.len() > MAX_RESIDENT_PROGRAMS || distinct.len() != cfg.sizes.len()
        || cfg.sizes.iter().any(|&b| !(256..=limit).contains(&b) || !b.is_multiple_of(256)) {
        return Err(format!("chain sizes must be up to {MAX_RESIDENT_PROGRAMS} distinct multiples of 256 up to {limit}").into());
    }
    ProgExchangePlan::build(&ProgExchangeConfig { sizes: vec![4096], ..cfg.clone() })?;
    let sizes = Sizes::new(&cfg, opts);
    let budget = u32::try_from(sizes.wire).map_err(|_| "wire buffers exceed 32-bit per-card lease")?;
    let config = DagConfig { hbm_bytes: sizes.data + (1 << 20), ..Default::default() };
    DagSession::check_exchange_capacity(config, budget, false, ExchangeScale::Standard)?;
    let stop = Instant::now() + Duration::from_secs(opts.soak_secs);
    let checked = offline(&cfg, opts, config, stop);
    if cfg.dry_run {
        return replay_code(checked);
    }
    checked?;
    // No launch starts after `stop`. The last one still has its own limit,
    // so that the end of the budget never interrupts an armed program.
    let stop = Instant::now() + Duration::from_secs(opts.soak_secs);
    let deadline = stop + Duration::from_secs(2 * cfg.timeout_secs);
    let name = if opts.mme { "chain-mme" } else { "chain-tpc" };
    joined(&cfg, name, budget, (config, ExchangeScale::Standard), deadline, false, |s, local| live(s, local, &cfg, opts, stop))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(cards: u8, sizes: &[u32], steps: u32) -> ProgExchangeConfig {
        ProgExchangeConfig {
            mode: ExchangeMode::AllToAll,
            modules: (0..cards).collect(),
            sizes: sizes.to_vec(),
            steps,
            dry_run: true,
            ..Default::default()
        }
    }

    // Synthetic layout with the real spans, for the host-side checks.
    fn layout(cfg: &ProgExchangeConfig, opts: ChainOptions) -> Result<Vec<Program>> {
        let sizes = Sizes::new(cfg, opts);
        let m = ExchangeMemory::offline(Arena::hbm(0x1001_6001_8000_0000, sizes.wire + session::PREFIX)?.backing())?;
        let data = Arena::hbm(0x1001_6004_8000_0000, sizes.data)?.backing();
        programs(cfg, opts, &vec![m; cfg.modules.len()], &vec![data; cfg.modules.len()])
    }

    // Shards sent at every step, computed only from the documented rule.
    fn sends(p: &Program, launch: u32) -> Vec<Vec<Vec<u8>>> {
        let n = p.cards.len();
        let mut all = vec![(0..n).map(|c| p.transform.apply(0, &p.transform.input(launch, c, p.bytes as usize))).collect::<Vec<_>>()];
        for k in 0..p.steps() {
            let next = (0..n).map(|c| p.transform.apply(k + 1, &all[k][source(c, k, n)])).collect();
            all.push(next);
        }
        all
    }

    fn correct(p: &Program, launch: u32, c: usize, span: Span) -> Vec<u8> {
        let all = sends(p, launch);
        let b = &p.cards[c];
        let steps = p.steps();
        if span == b.tx[steps % 2] { return all[steps][c].clone(); }
        if span == b.tx[(steps - 1) % 2] { return all[steps - 1][c].clone(); }
        let first = ((span.address() - b.witness.address()) / p.slot()) as usize;
        (first..first + (span.bytes() / p.slot()) as usize)
            .flat_map(|k| (0..p.cards.len()).filter(|&s| s != c).flat_map(|s| all[k][s].clone()).collect::<Vec<_>>())
            .collect()
    }

    #[test]
    fn chains_replay_on_two_to_four_cards_with_load_and_several_sizes() -> Result<()> {
        for (cards, mme, load, steps, sizes, launches) in [
            (2, false, false, 200, &[256, 2048][..], 3),
            (3, false, false, 6, &[256, 8192, 35840], 2),
            (4, false, false, 200, &[2048], 2),
            (2, true, false, 200, &[256, 2048], 3),
            (3, true, false, 8, &[256, 14336], 2),
            (4, true, false, 200, &[8192], 1),
            // Longer than one compute queue while the copies run.
            (2, false, true, 48, &[2048], 2),
            (2, true, true, 48, &[8192], 2),
        ] {
            let opts = ChainOptions { mme, load, launches, soak_secs: 3600 };
            assert_eq!(run_chain(config(cards, sizes, steps), opts)?, EXIT_PASS);
        }
        Ok(())
    }

    #[test]
    fn one_session_passes_the_signed_counter_limit_on_every_port() -> Result<()> {
        let cfg = config(2, &[256], 512);
        let opts = ChainOptions { launches: 65, ..Default::default() };
        assert!(wire_total(&layout(&cfg, opts)?, opts.launches)? > 32767);
        assert_eq!(run_chain(cfg, opts)?, EXIT_PASS);
        Ok(())
    }

    #[test]
    fn every_word_changes_between_uses_of_a_slot_and_between_launches() -> Result<()> {
        for cards in 2..=4 {
            for mme in [false, true] {
                let opts = ChainOptions { mme, ..Default::default() };
                let p = layout(&config(cards, &[512], 200), opts)?.remove(0);
                let width = if mme { 2 } else { 4 };
                let differs = |a: &[u8], b: &[u8]| a.chunks_exact(width).zip(b.chunks_exact(width)).all(|(x, y)| x != y);
                for launch in [0, 111] {
                    let old = sends(&p, launch);
                    let new = sends(&p, launch + 1);
                    for k in 0..200 {
                        for c in 0..usize::from(cards) {
                            assert!(differs(&old[k][c], &new[k][c]));
                            if k >= 2 { assert!(differs(&old[k][c], &old[k - 2][c])); }
                            else { assert!(differs(&new[k][c], &old[198 + k][c])); }
                            if mme {
                                assert!(old[k][c].chunks_exact(2).all(|x| {
                                    let e = u16::from_le_bytes([x[0], x[1]]) & 0x7f80;
                                    e != 0 && e != 0x7f80
                                }));
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn verification_rejects_stale_flipped_and_previous_launch_bytes() -> Result<()> {
        for mme in [false, true] {
            let opts = ChainOptions { mme, ..Default::default() };
            let p = layout(&config(4, &[512], 10), opts)?.remove(0);
            let bytes = 10 * 4 * 3 * 512 + 2 * 4 * 512;
            assert_eq!(p.verify(5, |c, s| Ok(correct(&p, 5, c, s)))?, bytes);
            // The shard of step 6 still holds step 4, as after an early release.
            let shard = 512;
            let at = |k: usize, i: usize| k * 3 * shard + i * shard;
            let error = p.verify(5, |c, s| {
                let mut v = correct(&p, 5, c, s);
                if c == 2 && s == p.cards[2].witness {
                    let old = v[at(4, 1)..][..shard].to_vec();
                    v[at(6, 1)..][..shard].copy_from_slice(&old);
                }
                Ok(v)
            }).unwrap_err().to_string();
            assert!(error.contains("step=6 card=2 peer=1"), "{error}");
            let count = |key: &str| error.split(key).nth(1).unwrap().split(' ').next().unwrap().to_owned();
            assert_eq!(count("wrong="), count("equal_to_previous_slot_use="));
            // One flipped bit in a shard that does not feed the next send.
            assert!(p.verify(5, |c, s| {
                let mut v = correct(&p, 5, c, s);
                if c == 0 && s == p.cards[0].witness { v[at(8, 2) + 511] ^= 1; }
                Ok(v)
            }).unwrap_err().to_string().contains("step=8 card=0 peer=3 first_byte=511 wrong=1 "));
            for wrong in [0, 1] {
                assert!(p.verify(5, |c, s| {
                    let mut v = correct(&p, 5, c, s);
                    if s == p.cards[3].tx[wrong] && c == 3 { v[0] ^= 1; }
                    Ok(v)
                }).is_err());
            }
            assert!(p.verify(5, |c, s| Ok(correct(&p, 4, c, s))).is_err());
            assert!(p.verify(5, |c, s| Ok(correct(&p, 5, c, s)[1..].to_vec())).is_err());
        }
        Ok(())
    }

    #[test]
    fn a_consumer_that_skips_the_arrival_is_refused() -> Result<()> {
        let cfg = config(2, &[256], 4);
        let p = layout(&cfg, ChainOptions::default())?.remove(0);
        let (copy, words) = kernels_text()?;
        let copy = COPY.authenticate(Kernel::binary(&copy)?)?;
        let words = WORDS.authenticate(Kernel::binary(&words)?)?;
        let window = Arena::hbm(0x1001_6000_5900_0000, CODE_BYTES)?.backing();
        let code = Code { copy: window.subspan(0, KERNEL_BYTES)?, words: window.subspan(KERNEL_BYTES, KERNEL_BYTES)? };
        let g = p.graph(0, code, &Kernels { copy: &copy, words: &words })?;
        p.plan.validate_dag(0, &g.nodes)?;
        // Nodes: producer, then signal, wait, witness, next send per step.
        // Reading or refilling before the wait, or not finishing the reads
        // before the next signal, would race with the peers.
        for (node, after) in [(3, vec![1]), (4, vec![1]), (7, vec![5]), (8, vec![5])] {
            let mut bad = p.graph(0, code, &Kernels { copy: &copy, words: &words })?;
            bad.nodes[node].after = after;
            assert!(bad.compile_in(0, layout_memory(&cfg)?, session::model::commands(2)?, data_span(&cfg)?, window, true).is_err());
        }
        for drop in [3, 4] {
            let mut bad = p.graph(0, code, &Kernels { copy: &copy, words: &words })?;
            bad.nodes[5].after.retain(|&i| i != drop);
            assert!(bad.compile_in(0, layout_memory(&cfg)?, session::model::commands(2)?, data_span(&cfg)?, window, true).is_err());
        }
        g.compile_in(0, layout_memory(&cfg)?, session::model::commands(2)?, data_span(&cfg)?, window, true)?;
        Ok(())
    }

    fn layout_memory(cfg: &ProgExchangeConfig) -> Result<ExchangeMemory> {
        let wire = Sizes::new(cfg, ChainOptions::default()).wire + session::PREFIX;
        ExchangeMemory::offline(Arena::hbm(0x1001_6001_8000_0000, wire)?.backing())
    }

    fn data_span(cfg: &ProgExchangeConfig) -> Result<Span> {
        Ok(Arena::hbm(0x1001_6004_8000_0000, Sizes::new(cfg, ChainOptions::default()).data)?.backing())
    }

    #[test]
    fn pooled_percentiles_match_the_per_program_summary() -> Result<()> {
        use crate::runtime::collective::prog_check::TickSummary;
        for n in [1usize, 2, 3, 99, 100, 101, 1000, 4321] {
            let ticks: Vec<_> = (0..n as u32).map(|i| 200 + mix(i) % 700).collect();
            let mut d = Dist::default();
            ticks.iter().for_each(|&t| d.add(t));
            let s = TickSummary::from_unsorted(ticks.clone())?;
            assert_eq!((d.rank(0), d.rank(500), d.rank(990), d.rank(1000)), (s.min_ticks, s.p50_ticks, s.p99_ticks, s.max_ticks));
            assert_eq!(d.within(500), ticks.iter().filter(|&&t| t <= 500).count() as u64);
            assert_eq!(d.bins.values().sum::<u64>(), n as u64);
        }
        Ok(())
    }

    #[test]
    fn timing_separates_the_first_step_and_takes_the_slowest_card() -> Result<()> {
        // Start and release per step on each of two cards, across the
        // wrap of the 32-bit clock. Unwritten upper words stay poisoned.
        let raw = |steps: &[(u32, u32)]| {
            let mut raw = vec![0xa5u8; steps.len() * 256];
            for (row, (a, b)) in raw.chunks_exact_mut(256).zip(steps) {
                row[..4].copy_from_slice(&a.to_le_bytes());
                row[128..132].copy_from_slice(&b.to_le_bytes());
            }
            raw
        };
        let mut r = Record::new(2);
        let a = raw(&[(u32::MAX - 99, 700), (750, 1050), (1100, 1500)]);
        let b = raw(&[(10, 410), (460, 1060), (1110, 1160)]);
        r.time(7, &[a, b], 3)?;
        let bins = |d: &Dist| d.bins.iter().map(|(&t, &n)| (t, n)).collect::<Vec<_>>();
        assert_eq!(bins(&r.timing[0].first), [(800, 1)]);
        assert_eq!(bins(&r.timing[1].rest), [(50, 1), (600, 1)]);
        assert_eq!(bins(&r.timing[2].rest), [(400, 1), (600, 1)]);
        assert_eq!(bins(&r.timing[0].compute), [(50, 2)]);
        assert_eq!(r.timing[2].worst, [(800, 7, 0), (600, 7, 1), (400, 7, 2)]);
        assert!(r.time(8, &[raw(&[(1, 2); 3]), vec![0xa5; 768]], 3).is_err());
        Ok(())
    }

    #[test]
    fn unsupported_requests_are_refused_and_an_early_end_is_not_a_pass() {
        let opts = ChainOptions::default();
        for steps in [0, 2, 5, 514] { assert!(run_chain(config(2, &[256], steps), opts).is_err()); }
        for sizes in [&[][..], &[300], &[256, 256], &[MAX_EXCHANGE_BYTES + 256]] {
            assert!(run_chain(config(2, sizes, 8), opts).is_err());
        }
        assert!(run_chain(config(2, &[65792], 8), ChainOptions { mme: true, ..opts }).is_err());
        for cards in [1, 5] { assert!(run_chain(config(cards, &[256], 8), opts).is_err()); }
        for launches in [0, CHAIN_MAX_LAUNCHES + 1] {
            assert!(run_chain(config(2, &[256], 8), ChainOptions { launches, ..opts }).is_err());
        }
        for soak_secs in [4, CHAIN_MAX_SOAK_SECS + 1] {
            assert!(run_chain(config(2, &[256], 8), ChainOptions { soak_secs, ..opts }).is_err());
        }
        let cfg = config(2, &[256], 8);
        let ended = DagConfig { hbm_bytes: 2 << 20, ..Default::default() };
        assert_eq!(replay_code(offline(&cfg, opts, ended, Instant::now())).unwrap(), EXIT_INCOMPLETE);
        assert_eq!(replay_code(Ok(())).unwrap(), EXIT_PASS);
        assert!(replay_code(Err("chain mismatch".into())).is_err());
    }
}
