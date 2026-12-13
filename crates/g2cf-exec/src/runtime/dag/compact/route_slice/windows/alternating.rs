// SPDX-License-Identifier: MIT OR Apache-2.0
//! Engine-neutral alternating-program qualification and benchmark fixture.
//!
//! Compares two prepared mixed programs (`prepare_mixed_pipeline`) of identical
//! CLI-configured shape over two completely disjoint alternating buffer sets
//! (each containing Compact MME trains, ordinary FP32 MME products, and TPC
//! route/auxiliary steps), called alternately with an exact byte-for-byte
//! output check on every call across up to six arms:
//!
//! 1. `handshake` — separate tables, `CompactSetupPolicy::NONE` (baseline).
//! 2. `profile_select` — G2P1 profile select with full post-select readback.
//! 3. `profile_fast` — G2P1 profile select + `fast_profile_select`.
//! 4. `shared_table` — opt-in `share_identical_tables` (no profiles).
//! 5. `shared_carried` — shared table + opt-in `carry_verified_idle_state`.
//! 6. `shared_carried_spin` — shared table + carried idle state + opt-in
//!    bounded completion-group spin-poll.
//!
//! Arms 2 and 3 require a G2P1-capable image and combined Compact run records
//! within the 512-record DCCM profile budget; on non-G2P1 images (such as the
//! paired G2R1 image), the four non-profile arms run in a balanced 4×4 rotation.

use super::*;
use g2cf_proto::mme_indirect::COMPACT_MAX_RUNS;

const BANK_EXPERTS: u32 = 16;
const ROUTE_MASK: u32 = BANK_EXPERTS - 1;
const ROUTE_ORIGIN_WORDS: usize = 14;
const MAX_SRAM_BUDGET: usize = 40 << 20;

/// CLI-configured geometry and sweep parameters for `--dag-compact-alternating`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlternatingConfig {
    pub stages: usize,
    pub products: usize,
    pub aux: usize,
    pub trains: usize,
    pub slots: u32,
    pub rows: u32,
    pub calls: usize,
    pub rounds: usize,
    pub spin_us: u64,
    pub smoke: bool,
    pub reverse: bool,
}

impl AlternatingConfig {
    /// Parse CLI arguments following `--dag-compact-alternating SLICE.bin`.
    pub fn parse(args: &[String]) -> Result<Self> {
        let mut stages: usize = 8;
        let mut products: usize = 8;
        let mut aux: usize = 2;
        let mut trains: usize = 2;
        let mut slots: u32 = 16;
        let mut rows: u32 = 4;
        let mut calls: Option<usize> = None;
        let mut rounds: Option<usize> = None;
        let mut spin_us: u64 = 10_000;
        let mut smoke = false;
        let mut reverse = false;

        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--smoke" => {
                    smoke = true;
                    i += 1;
                }
                "--reverse" => {
                    reverse = true;
                    i += 1;
                }
                flag @ ("--stages" | "--products" | "--aux" | "--trains" | "--slots" | "--rows"
                | "--calls" | "--rounds" | "--spin-us") => {
                    let val = args
                        .get(i + 1)
                        .ok_or_else(|| format!("missing value for {flag}"))?;
                    match flag {
                        "--stages" => stages = val.parse()?,
                        "--products" => products = val.parse()?,
                        "--aux" => aux = val.parse()?,
                        "--trains" => trains = val.parse()?,
                        "--slots" => slots = val.parse()?,
                        "--rows" => rows = val.parse()?,
                        "--calls" => calls = Some(val.parse()?),
                        "--rounds" => rounds = Some(val.parse()?),
                        "--spin-us" => spin_us = val.parse()?,
                        _ => unreachable!(),
                    }
                    i += 2;
                }
                other => {
                    return Err(format!(
                        "unknown --dag-compact-alternating flag {other:?}; expected [--stages N] [--products N] [--aux N] [--trains N] [--slots N] [--rows N] [--calls N] [--rounds N] [--spin-us N] [--smoke] [--reverse]"
                    )
                    .into());
                }
            }
        }

        let cfg = Self {
            stages,
            products,
            aux,
            trains,
            slots,
            rows,
            calls: calls.unwrap_or(if smoke { 4 } else { 8 }),
            rounds: rounds.unwrap_or(if smoke { 6 } else { 12 }),
            spin_us,
            smoke,
            reverse,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if self.stages == 0
            || self.products == 0
            || self.aux == 0
            || self.trains == 0
            || self.slots == 0
            || !self.slots.is_multiple_of(16)
            || self.slots > 64
            || self.trains > self.slots as usize
            || !(1..=16).contains(&self.rows)
            || self.calls < 2
            || !self.calls.is_multiple_of(2)
            || self.rounds == 0
            || self.spin_us == 0
            || Duration::from_micros(self.spin_us) > MAX_COMPLETION_SPIN
        {
            return Err(format!("invalid alternating fixture config: {self:?}").into());
        }
        let records = self.expected_records()?;
        if records > COMPACT_MAX_RUNS {
            return Err(format!(
                "alternating fixture records {records} exceed firmware limit {COMPACT_MAX_RUNS}"
            )
            .into());
        }
        // Two disjoint parity buffer sets + tail output must fit within 48 MiB SRAM.
        let sram_need = 2
            * (self.a_alloc_bytes() + self.stock_alloc_bytes() + self.out_alloc_bytes())
            + 2 * GUARD
            + 256;
        if sram_need > MAX_SRAM_BUDGET {
            return Err(format!(
                "alternating fixture SRAM requirement {sram_need} exceeds budget {MAX_SRAM_BUDGET}"
            )
            .into());
        }
        Ok(())
    }

    fn slot_splits(&self) -> Vec<u32> {
        let base = self.slots / self.trains as u32;
        let rem = self.slots % self.trains as u32;
        (0..self.trains as u32)
            .map(|t| base + u32::from(t < rem))
            .collect()
    }

    fn publishers_per_stage(&self) -> usize {
        (self.slots / 16) as usize
    }

    fn stock_wds(&self) -> u32 {
        (self.stages * self.products) as u32
    }

    fn routed_wds(&self) -> u32 {
        self.stages as u32 * self.slots
    }

    fn total_mme_wds(&self) -> u32 {
        self.stock_wds() + self.routed_wds()
    }

    fn expected_records(&self) -> Result<u32> {
        let per_stage = 1usize
            .checked_add(self.trains)
            .ok_or("record count overflow")?;
        let total = self
            .stages
            .checked_mul(per_stage)
            .ok_or("record count overflow")?;
        Ok(u32::try_from(total)?)
    }

    fn expected_nodes(&self) -> usize {
        self.stages * (self.products + self.aux + self.publishers_per_stage() + self.trains)
    }

    fn route_origin_bytes(&self) -> usize {
        GUARD + ROUTE_ORIGIN_WORDS * 4
    }

    fn stage_route_target(&self, stage: usize) -> usize {
        let per_stage_wds = self.products + self.slots as usize;
        self.route_origin_bytes() + 4 * (stage * per_stage_wds + self.products)
    }

    fn route_end_bytes(&self) -> usize {
        self.route_origin_bytes() + 4 * self.total_mme_wds() as usize
    }

    fn routes_alloc_bytes(&self) -> usize {
        (self.route_end_bytes() + GUARD).next_multiple_of(GUARD)
    }

    fn stock_alloc_bytes(&self) -> usize {
        2 * GUARD + self.stock_wds() as usize * 256
    }

    fn aux_alloc_bytes(&self) -> usize {
        2 * GUARD + self.stages * self.aux * 128
    }

    fn train_body_bytes(&self, slots: u32) -> usize {
        slots as usize * self.rows as usize * ROW_BYTES
    }

    fn train_pitch_bytes(&self, slots: u32) -> usize {
        self.train_body_bytes(slots) + 2 * GUARD
    }

    fn stage_out_bytes(&self) -> usize {
        self.slot_splits()
            .into_iter()
            .map(|s| self.train_pitch_bytes(s))
            .sum()
    }

    fn out_alloc_bytes(&self) -> usize {
        self.stages * self.stage_out_bytes()
    }

    fn train_out_offset(&self, stage: usize, train: usize) -> usize {
        let splits = self.slot_splits();
        let in_stage: usize = splits[..train]
            .iter()
            .map(|&s| self.train_pitch_bytes(s))
            .sum();
        stage * self.stage_out_bytes() + in_stage + GUARD
    }

    fn train_slot_offset(&self, train: usize) -> usize {
        self.slot_splits()[..train].iter().copied().sum::<u32>() as usize
    }

    fn last_train_idx(&self) -> usize {
        self.trains - 1
    }

    fn last_train_slot_start(&self) -> usize {
        self.train_slot_offset(self.last_train_idx())
    }

    fn a_alloc_bytes(&self) -> usize {
        self.slots as usize * self.rows as usize * SHAPE.k as usize * 2
    }

    fn train_a_bytes(&self, slots: u32) -> usize {
        slots as usize * self.rows as usize * SHAPE.k as usize * 2
    }

    fn stage_delta(stage: usize) -> u32 {
        (stage as u32) * 3 + 1
    }

    fn initial_routes(&self) -> Vec<u8> {
        let mut buf = vec![POISON; self.routes_alloc_bytes()];
        buf[self.route_origin_bytes()..self.route_end_bytes()].fill(0);
        buf
    }

    fn spin_limit(&self) -> Duration {
        Duration::from_micros(self.spin_us)
    }
}

// ---------------------------------------------------------------------------
// Deterministic step/parity source generation and independent CPU reference
// ---------------------------------------------------------------------------

fn alternating_source(cfg: AlternatingConfig, parity: usize, step: u32) -> Vec<G2cfMmeCompactSlot> {
    let anchor = cfg.last_train_slot_start();
    let max_rows = cfg.rows as usize;
    let active_slots = cfg.slots as usize;
    (0..64)
        .map(|slot| {
            let phase = slot + step as usize * 2 + parity * 7;
            let skip = slot < active_slots
                && slot != anchor
                && ((slot + 1).is_multiple_of(7)
                    || (slot != 0
                        && phase.is_multiple_of(11)
                        && slot != (anchor + 1) % active_slots));
            if skip {
                G2cfMmeCompactSlot::default()
            } else {
                let m_rows = if slot == anchor {
                    ((step as usize + parity) % max_rows) + 1
                } else {
                    (phase % max_rows) + 1
                };
                G2cfMmeCompactSlot {
                    expert_id: ((slot + step as usize * 3 + parity * 5) % BANK_EXPERTS as usize)
                        as u16,
                    m_rows: m_rows as u16,
                }
            }
        })
        .collect()
}

fn expected_mme_counts(cfg: AlternatingConfig, src: &[G2cfMmeCompactSlot]) -> (u32, u32, u32) {
    // Each SLICE publisher transforms the first 16 words of `src` with an
    // expert-id delta while preserving `m_rows`.
    let active_chunk = src[..16].iter().filter(|s| s.m_rows != 0).count() as u32;
    let active_stage = active_chunk * cfg.publishers_per_stage() as u32;
    let skipped_stage = cfg.slots - active_stage;
    (
        cfg.stages as u32 * active_stage,
        cfg.stages as u32 * skipped_stage,
        cfg.stock_wds(),
    )
}

struct ExpectedOutputs {
    routes: Vec<u8>,
    aux: Vec<u8>,
    stock: Vec<u8>,
    out: Vec<u8>,
    source: Vec<u8>,
    final_row: Vec<u8>,
}

fn expected_alternating_outputs(
    cfg: AlternatingConfig,
    ds: &ExactDataset,
    src: &[G2cfMmeCompactSlot],
) -> ExpectedOutputs {
    let splits = cfg.slot_splits();
    let mut routes = cfg.initial_routes();
    let mut aux = vec![POISON; cfg.aux_alloc_bytes()];
    let mut stock = vec![POISON; cfg.stock_alloc_bytes()];
    let mut out = vec![POISON; cfg.out_alloc_bytes()];
    let mut row = ds.a_rows[..128].to_vec();
    let mut stock_idx = 0usize;
    let mut aux_idx = 0usize;

    for stage in 0..cfg.stages {
        let values: Vec<u8> = row
            .chunks_exact(2)
            .flat_map(|v| [0, 0, v[0], v[1]])
            .collect();
        for _ in 0..cfg.products {
            let off = GUARD + stock_idx * 256;
            stock[off..off + 256].copy_from_slice(&values);
            stock_idx += 1;
        }
        let base_delta = AlternatingConfig::stage_delta(stage);
        for j in 0..cfg.aux {
            let off = GUARD + aux_idx * 128;
            let words = transform_routes(&src[..16], base_delta + j as u32 + 1, ROUTE_MASK);
            aux[off..off + 64].copy_from_slice(&encode_slots(&words));
            aux_idx += 1;
        }
        let mut stage_routes = Vec::with_capacity(cfg.slots as usize);
        let r_base = cfg.stage_route_target(stage);
        for p in 0..cfg.publishers_per_stage() {
            let part = transform_routes(&src[..16], base_delta + (p as u32) * 17, ROUTE_MASK);
            let r_off = r_base + p * 64;
            routes[r_off..r_off + 64].copy_from_slice(&encode_slots(&part));
            stage_routes.extend_from_slice(&part);
        }
        for (t, &slots) in splits.iter().enumerate() {
            let slot_start = cfg.train_slot_offset(t);
            let slice = &stage_routes[slot_start..slot_start + slots as usize];
            let expected = ds.expected_c(SHAPE, cfg.rows, &[(slots, SHAPE.input)], slice);
            let o_off = cfg.train_out_offset(stage, t);
            out[o_off..o_off + expected.len()].copy_from_slice(&expected);
            if t == cfg.last_train_idx() {
                row.copy_from_slice(&expected[..128]);
            }
        }
    }
    ExpectedOutputs {
        routes,
        aux,
        stock,
        out,
        source: encode_slots(src),
        final_row: row,
    }
}

fn expected_tail_bytes(final_row: &[u8], dst_bytes: usize) -> Vec<u8> {
    let mut want = vec![POISON; dst_bytes];
    for (v, chunk) in final_row
        .chunks_exact(2)
        .zip(want[GUARD..GUARD + 256].chunks_exact_mut(4))
    {
        chunk.copy_from_slice(&[0, 0, v[0], v[1]]);
    }
    want
}

// ---------------------------------------------------------------------------
// Disjoint per-parity buffer bindings
// ---------------------------------------------------------------------------

struct ParityBuffers<'a> {
    parity: usize,
    cfg: AlternatingConfig,
    writer: Writer<'a>,
    aux: Writer<'a>,
    a: ResidentBuffer,
    bank: ResidentBuffer,
    identity: ResidentBuffer,
    stock: ResidentBuffer,
    out: ResidentBuffer,
    a_bytes: Vec<u8>,
}

impl ParityBuffers<'_> {
    fn train_output(&self, stage: usize, train: usize) -> Result<Span> {
        let slots = self.cfg.slot_splits()[train];
        Ok(self.out.subspan(
            self.cfg.train_out_offset(stage, train) as u64,
            self.cfg.train_body_bytes(slots) as u64,
        )?)
    }

    fn tail_node(&self, dst: ResidentBuffer) -> Result<Node> {
        let input = self.train_output(self.cfg.stages - 1, self.cfg.last_train_idx())?;
        Ok(Node {
            op: Operation::Fp32(Fp32Gemm::new(
                1,
                64,
                64,
                BLayout::Kn,
                Bf16Matrix::new(input.address(), 128, 64),
                Bf16Matrix::new(self.identity.address(), 8192, 64),
                Fp32Matrix::new(dst.address() + GUARD as u64, 256, 64),
            )?),
            after: vec![],
        })
    }

    fn bind(&self, b: &DagBinder<'_>) -> Result<Vec<Node>> {
        let splits = self.cfg.slot_splits();
        let mut nodes = Vec::with_capacity(self.cfg.expected_nodes());
        let mut stock_idx = 0usize;
        let mut aux_idx = 0usize;

        for stage in 0..self.cfg.stages {
            let input = if stage == 0 {
                self.a.span()
            } else {
                self.train_output(stage - 1, self.cfg.last_train_idx())?
            };
            for _ in 0..self.cfg.products {
                let dst = self.stock.subspan((GUARD + stock_idx * 256) as u64, 256)?;
                stock_idx += 1;
                nodes.push(Node {
                    op: Operation::Fp32(Fp32Gemm::new(
                        1,
                        64,
                        64,
                        BLayout::Kn,
                        Bf16Matrix::new(input.address(), 128, 64),
                        Bf16Matrix::new(self.identity.address(), 8192, 64),
                        Fp32Matrix::new(dst.address(), 256, 64),
                    )?),
                    after: nodes.len().checked_sub(1).into_iter().collect(),
                });
            }
            let base_delta = AlternatingConfig::stage_delta(stage);
            for j in 0..self.cfg.aux {
                let dst = self
                    .aux
                    .routes
                    .subspan((GUARD + aux_idx * 128) as u64, 64)?;
                aux_idx += 1;
                nodes.push(Node {
                    op: self.aux.publish(b, dst, base_delta + j as u32 + 1)?,
                    after: vec![nodes.len() - 1],
                });
            }
            let route_stage_base = self.cfg.stage_route_target(stage);
            let route_stage_span = self
                .writer
                .routes
                .subspan(route_stage_base as u64, u64::from(self.cfg.slots) * 4)?;
            let first_pub = nodes.len();
            for p in 0..self.cfg.publishers_per_stage() {
                let dst = self
                    .writer
                    .routes
                    .subspan((route_stage_base + p * 64) as u64, 64)?;
                nodes.push(Node {
                    op: self.writer.publish(b, dst, base_delta + (p as u32) * 17)?,
                    after: vec![nodes.len() - 1],
                });
            }
            let pub_end = nodes.len();
            for (t, &slots) in splits.iter().enumerate() {
                let slot_off = self.cfg.train_slot_offset(t);
                let train = b.compact_train(
                    SHAPE.k,
                    SHAPE.n,
                    self.cfg.rows,
                    slots,
                    &[(slots, SHAPE.input)],
                    self.a.subspan(0, self.cfg.train_a_bytes(slots) as u64)?,
                    self.bank.span(),
                    BANK_EXPERTS,
                    SHAPE.stride() as u32,
                    self.train_output(stage, t)?,
                    route_stage_span.subspan((slot_off * 4) as u64, u64::from(slots) * 4)?,
                )?;
                let mut deps: Vec<usize> = (first_pub..pub_end).collect();
                if t > 0 {
                    deps.push(nodes.len() - 1);
                }
                nodes.push(Node {
                    op: Operation::CompactMme(train),
                    after: deps,
                });
            }
        }
        Ok(nodes)
    }

    fn stage(&self, s: &mut DagSession, src: &[G2cfMmeCompactSlot]) -> Result<()> {
        s.upload(self.writer.source, &encode_slots(src))?;
        for buf in [self.stock, self.out, self.aux.routes] {
            s.upload(buf, &vec![POISON; buf.bytes() as usize])?;
        }
        Ok(())
    }

    fn check(
        &self,
        s: &mut DagSession,
        ds: &ExactDataset,
        src: &[G2cfMmeCompactSlot],
    ) -> Result<Vec<u8>> {
        let exp = expected_alternating_outputs(self.cfg, ds, src);
        for (buf, want, label) in [
            (self.writer.routes, exp.routes.as_slice(), "routes"),
            (self.aux.routes, exp.aux.as_slice(), "aux"),
            (self.stock, exp.stock.as_slice(), "FP32"),
            (self.out, exp.out.as_slice(), "BF16"),
            (self.writer.source, exp.source.as_slice(), "source"),
            (self.a, self.a_bytes.as_slice(), "input_a"),
        ] {
            let got = s.download(buf)?;
            if let Some(pos) = got.iter().zip(want).position(|(a, b)| a != b) {
                return Err(format!(
                    "parity {} {label} byte {pos} got {:#x} expected {:#x}",
                    self.parity, got[pos], want[pos]
                )
                .into());
            }
        }
        Ok(exp.final_row)
    }
}

// ---------------------------------------------------------------------------
// Arm definitions and balanced Latin-square schedule
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AltArm {
    Handshake = 0,
    ProfileSelect = 1,
    ProfileFast = 2,
    SharedTable = 3,
    SharedCarried = 4,
    SharedCarriedSpin = 5,
}

impl AltArm {
    const ALL: [Self; 6] = [
        Self::Handshake,
        Self::ProfileSelect,
        Self::ProfileFast,
        Self::SharedTable,
        Self::SharedCarried,
        Self::SharedCarriedSpin,
    ];

    const NON_PROFILE: [Self; 4] = [
        Self::Handshake,
        Self::SharedTable,
        Self::SharedCarried,
        Self::SharedCarriedSpin,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Handshake => "handshake",
            Self::ProfileSelect => "profile_select",
            Self::ProfileFast => "profile_fast",
            Self::SharedTable => "shared_table",
            Self::SharedCarried => "shared_carried",
            Self::SharedCarriedSpin => "shared_carried_spin",
        }
    }

    fn uses_profiles(self) -> bool {
        matches!(self, Self::ProfileSelect | Self::ProfileFast)
    }

    fn uses_shared_table(self) -> bool {
        matches!(
            self,
            Self::SharedTable | Self::SharedCarried | Self::SharedCarriedSpin
        )
    }

    fn policy(self) -> CompactSetupPolicy {
        match self {
            Self::Handshake | Self::ProfileSelect => CompactSetupPolicy::NONE,
            Self::ProfileFast => CompactSetupPolicy {
                fast_profile_select: true,
                ..CompactSetupPolicy::NONE
            },
            Self::SharedTable => CompactSetupPolicy {
                share_identical_tables: true,
                ..CompactSetupPolicy::NONE
            },
            Self::SharedCarried | Self::SharedCarriedSpin => CompactSetupPolicy {
                share_identical_tables: true,
                carry_verified_idle_state: true,
                ..CompactSetupPolicy::NONE
            },
        }
    }

    fn spin(self, cfg: AlternatingConfig) -> Duration {
        match self {
            Self::SharedCarriedSpin => cfg.spin_limit(),
            _ => Duration::ZERO,
        }
    }
}

fn rotated_order(arms: &[AltArm], round: usize, reverse: bool) -> Vec<AltArm> {
    let n = arms.len();
    let shift = round % n;
    let mut order = Vec::with_capacity(n);
    for i in 0..n {
        order.push(arms[(i + shift) % n]);
    }
    if reverse {
        order.reverse();
    }
    order
}

// ---------------------------------------------------------------------------
// Per-call sample storage and reporting
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct CallSample {
    setup: Duration,
    drain: Duration,
    check: Duration,
    total: Duration,
    preflight: Duration,
    mme_setup: Duration,
    mme_apply: Duration,
    mme_readback: Duration,
}

#[derive(Default)]
struct ArmSamples {
    profiled: Vec<CallSample>,
    plain: Vec<Duration>,
}

fn check_no_arc_fault(s: &DagSession, tag: &str) -> Result<()> {
    let cores = s.mme_counters()?.ok_or("missing MME ARC pair")?;
    for c in cores {
        if c.fault_code != 0 || c.ack_status != 0 {
            return Err(format!(
                "MME ARC {} fault during {tag}: fault={:#x} ack_status={:#x}",
                c.arc_num, c.fault_code, c.ack_status
            )
            .into());
        }
    }
    Ok(())
}

fn verify_run_report(
    report: RunReport,
    prog: &PreparedDag,
    expected_counts: (u32, u32, u32),
    comp_delta: [u64; 3],
    tag: &str,
) -> Result<()> {
    let windows = prog.window_increments().len() as u64;
    if report.sobs[..2] != prog.counters()
        || report.sobs[2..] != [0; 6]
        || (
            report.mme_patched,
            report.mme_skipped,
            report.mme_passthrough,
        ) != expected_counts
        || report.compute_increments != prog.increments()
        || comp_delta != [u64::from(prog.increments()), 0, windows]
    {
        return Err(format!(
            "alternating report mismatch ({tag}): report={report:?} expected_counts={expected_counts:?} comp_delta={comp_delta:?}"
        )
        .into());
    }
    Ok(())
}

fn count_wins(cand: &[Duration], base: &[Duration]) -> usize {
    cand.iter().zip(base).filter(|(c, b)| c < b).count()
}

fn med_us(values: &[Duration]) -> f64 {
    let mut v = values.to_vec();
    percentiles(&mut v).0
}

fn p95_us(values: &[Duration]) -> f64 {
    let mut v = values.to_vec();
    percentiles(&mut v).1
}

fn print_summary(active: &[AltArm], samples: &[ArmSamples; 6]) {
    for &arm in active {
        let s = &samples[arm as usize];
        let setups: Vec<_> = s.profiled.iter().map(|c| c.setup).collect();
        let drains: Vec<_> = s.profiled.iter().map(|c| c.drain).collect();
        let checks: Vec<_> = s.profiled.iter().map(|c| c.check).collect();
        let totals: Vec<_> = s.profiled.iter().map(|c| c.total).collect();
        let prefs: Vec<_> = s.profiled.iter().map(|c| c.preflight).collect();
        let mset: Vec<_> = s.profiled.iter().map(|c| c.mme_setup).collect();
        let mapp: Vec<_> = s.profiled.iter().map(|c| c.mme_apply).collect();
        let mrb: Vec<_> = s.profiled.iter().map(|c| c.mme_readback).collect();
        println!(
            "ALT_ARM arm={}({}) n_profiled={} n_plain={} us setup_p50={:.3} drain_p50={:.3} check_p50={:.3} total_p50={:.3} plain_p50={:.3} preflight_p50={:.3} mme_setup_p50={:.3} mme_apply_p50={:.3} mme_readback_p50={:.3} total_p95={:.3} plain_p95={:.3}",
            arm as usize,
            arm.name(),
            s.profiled.len(),
            s.plain.len(),
            med_us(&setups),
            med_us(&drains),
            med_us(&checks),
            med_us(&totals),
            med_us(&s.plain),
            med_us(&prefs),
            med_us(&mset),
            med_us(&mapp),
            med_us(&mrb),
            p95_us(&totals),
            p95_us(&s.plain),
        );
    }

    let pairs: &[(AltArm, AltArm)] = &[
        (AltArm::ProfileSelect, AltArm::Handshake),
        (AltArm::ProfileFast, AltArm::Handshake),
        (AltArm::ProfileFast, AltArm::ProfileSelect),
        (AltArm::SharedTable, AltArm::Handshake),
        (AltArm::SharedTable, AltArm::ProfileSelect),
        (AltArm::SharedTable, AltArm::ProfileFast),
        (AltArm::SharedCarried, AltArm::Handshake),
        (AltArm::SharedCarried, AltArm::SharedTable),
        (AltArm::SharedCarriedSpin, AltArm::Handshake),
        (AltArm::SharedCarriedSpin, AltArm::SharedTable),
        (AltArm::SharedCarriedSpin, AltArm::SharedCarried),
    ];
    for &(cand, base) in pairs {
        if !active.contains(&cand) || !active.contains(&base) {
            continue;
        }
        let c = &samples[cand as usize];
        let b = &samples[base as usize];
        let n = c.profiled.len().min(b.profiled.len());
        let np = c.plain.len().min(b.plain.len());
        let c_tot: Vec<_> = c.profiled.iter().map(|x| x.total).collect();
        let b_tot: Vec<_> = b.profiled.iter().map(|x| x.total).collect();
        let c_set: Vec<_> = c.profiled.iter().map(|x| x.setup).collect();
        let b_set: Vec<_> = b.profiled.iter().map(|x| x.setup).collect();
        let c_drn: Vec<_> = c.profiled.iter().map(|x| x.drain).collect();
        let b_drn: Vec<_> = b.profiled.iter().map(|x| x.drain).collect();
        let c_chk: Vec<_> = c.profiled.iter().map(|x| x.check).collect();
        let b_chk: Vec<_> = b.profiled.iter().map(|x| x.check).collect();
        println!(
            "ALT_WINS {}_vs_{} total={}/{n} plain={}/{np} setup={}/{n} drain={}/{n} check={}/{n}",
            cand.name(),
            base.name(),
            count_wins(&c_tot, &b_tot),
            count_wins(&c.plain, &b.plain),
            count_wins(&c_set, &b_set),
            count_wins(&c_drn, &b_drn),
            count_wins(&c_chk, &b_chk),
        );
    }
}

// ---------------------------------------------------------------------------
// Live HL-225 entry point
// ---------------------------------------------------------------------------

/// Run the engine-neutral alternating-program qualification and sweep on HL-225.
pub fn compact_alternating_sweep(path: &Path, cfg: AlternatingConfig) -> Result<()> {
    cfg.validate()?;
    let raw = fs::read(path)?;
    let kernel = SPEC.authenticate_u32_slice(Kernel::binary(&raw)?, SLICE)?;
    let session_cfg = DagConfig {
        hbm_bytes: 256 << 20,
        shared_bytes: 32 << 20,
    };
    let mut s = DagSession::open_compact_mme_reports(session_cfg)?;
    let supports_profiles = s.supports_compact_profiles();
    // Cold qualification starts with G2R1 audit enabled (comparing every G2R1
    // record against serial MMIO readback).
    s.configure_reports(true, true)?;

    let code = s.stage_kernel(&kernel)?;
    let ds = build_dataset(SHAPE);

    // Shared read-only weight bank, identity matrix, and caller route region.
    let bank = s.alloc_hbm((BANK_EXPERTS as usize * SHAPE.stride()) as u64)?;
    ds.upload_bank(&mut s, bank, SHAPE, BANK_EXPERTS)?;
    let identity = s.alloc_hbm(8192)?;
    let mut id_weights = vec![0u8; 8192];
    for i in 0..64 {
        id_weights[130 * i..130 * i + 2].copy_from_slice(&bf16_exact_i32(1));
    }
    s.upload(identity, &id_weights)?;

    let routes = s.alloc_compact_routes(cfg.routes_alloc_bytes() as u64)?;
    let initial_routes = cfg.initial_routes();
    s.upload(routes, &initial_routes)?;
    if s.download(routes)? != initial_routes {
        return Err("initial alternating route buffer readback mismatch".into());
    }

    // Two completely disjoint alternating buffer sets of identical shape.
    let a_bytes = ds.build_a(SHAPE, cfg.slots, cfg.rows);
    if a_bytes.len() != cfg.a_alloc_bytes() {
        return Err("unexpected alternating A buffer byte length".into());
    }
    let mut parities = Vec::with_capacity(2);
    for parity in 0..2 {
        let a = s.alloc_sram(a_bytes.len() as u64)?;
        s.upload(a, &a_bytes)?;
        let source = s.alloc_hbm(256)?;
        let aux_routes = s.alloc_hbm(cfg.aux_alloc_bytes() as u64)?;
        let stock = s.alloc_sram(cfg.stock_alloc_bytes() as u64)?;
        let out = s.alloc_sram(cfg.out_alloc_bytes() as u64)?;
        parities.push(ParityBuffers {
            parity,
            cfg,
            writer: Writer {
                kernel: &kernel,
                code,
                source,
                routes,
            },
            aux: Writer {
                kernel: &kernel,
                code,
                source,
                routes: aux_routes,
            },
            a,
            bank,
            identity,
            stock,
            out,
            a_bytes: a_bytes.clone(),
        });
    }
    let tail_dst = s.alloc_sram((2 * GUARD + 256) as u64)?;

    // Prepare separate-table pair (share_identical_tables off).
    s.set_compact_setup_policy(CompactSetupPolicy::NONE)?;
    let p0_sep = s.prepare_mixed_pipeline(|b| parities[0].bind(b))?;
    let p1_sep = s.prepare_mixed_pipeline(|b| parities[1].bind(b))?;
    let expected_records = cfg.expected_records()?;
    if p0_sep.compact_records() != Some(expected_records)
        || p1_sep.compact_records() != Some(expected_records)
    {
        return Err(format!(
            "unexpected compact_records {:?} / {:?}, expected {expected_records}",
            p0_sep.compact_records(),
            p1_sep.compact_records()
        )
        .into());
    }
    if p0_sep.shares_compact_table(&p1_sep) {
        return Err("separate-table pair unexpectedly shared a Compact table".into());
    }

    // Prepare shared-table pair (opt-in share_identical_tables = true).
    s.set_compact_setup_policy(CompactSetupPolicy {
        share_identical_tables: true,
        ..CompactSetupPolicy::NONE
    })?;
    let p0_shr = s.prepare_mixed_pipeline(|b| parities[0].bind(b))?;
    let p1_shr = s.prepare_mixed_pipeline(|b| parities[1].bind(b))?;
    if p0_shr.compact_records() != Some(expected_records)
        || p1_shr.compact_records() != Some(expected_records)
        || !p0_shr.shares_compact_table(&p1_shr)
        || p0_shr.image_bytes() == p1_shr.image_bytes()
    {
        return Err("shared-table pair failed sharing or distinct-command invariant".into());
    }
    let stock_tail = s.prepare_mixed_pipeline(|_| Ok(vec![parities[1].tail_node(tail_dst)?]))?;
    s.set_compact_setup_policy(CompactSetupPolicy::NONE)?;

    let use_profiles = supports_profiles && 2 * expected_records <= COMPACT_MAX_RUNS;
    let active_arms: &[AltArm] = if use_profiles {
        &AltArm::ALL
    } else {
        &AltArm::NON_PROFILE
    };
    println!(
        "ALT_CFG stages={} products={} aux={} trains={} slots={} rows={} records={} mme_wds={} nodes={} pages={} credits={} windows={:?} rounds={} calls={} spin_us={} reverse={} smoke={} profiles={use_profiles}",
        cfg.stages,
        cfg.products,
        cfg.aux,
        cfg.trains,
        cfg.slots,
        cfg.rows,
        expected_records,
        cfg.total_mme_wds(),
        cfg.expected_nodes(),
        p0_shr.command_pages(),
        p0_shr.increments(),
        p0_shr.window_increments(),
        cfg.rounds,
        cfg.calls,
        cfg.spin_us,
        cfg.reverse,
        cfg.smoke,
    );

    // -----------------------------------------------------------------------
    // Cold qualification with G2R1 audit enabled
    // -----------------------------------------------------------------------

    // 1. Spin-limit admission bounds and live short-spin fallback to blocking wait.
    if s.set_completion_spin_limit(MAX_COMPLETION_SPIN + Duration::from_nanos(1))
        .is_ok()
        || s.completion_spin_limit() != Duration::ZERO
    {
        return Err("oversized completion spin limit was not rejected cleanly".into());
    }
    s.set_completion_spin_limit(Duration::from_micros(1))?;
    let src_cold = alternating_source(cfg, 0, 1);
    parities[0].stage(&mut s, &src_cold)?;
    let before = s.completions();
    let rep = s.run(&p0_shr)?;
    verify_run_report(
        rep,
        &p0_shr,
        expected_mme_counts(cfg, &src_cold),
        delta(s.completions(), before),
        "cold-spin-fallback",
    )?;
    parities[0].check(&mut s, &ds, &src_cold)?;
    s.set_completion_spin_limit(Duration::ZERO)?;

    // 2. Carried idle state + shared-table switch + passthrough invalidation.
    s.set_compact_setup_policy(CompactSetupPolicy {
        share_identical_tables: true,
        carry_verified_idle_state: true,
        ..CompactSetupPolicy::NONE
    })?;
    let src_c0 = alternating_source(cfg, 0, 2);
    parities[0].stage(&mut s, &src_c0)?;
    let prof_c0 = s.run_sequence_profiled(&[&p0_shr])?;
    if prof_c0.runs[0].host.mme_apply.is_zero() && !prof_c0.runs[0].host.mme_setup.is_zero() {
        // Active table already matched p0_shr from step 1; fine either way.
    }
    parities[0].check(&mut s, &ds, &src_c0)?;

    let src_c1 = alternating_source(cfg, 1, 3);
    parities[1].stage(&mut s, &src_c1)?;
    let prof_c1 = s.run_sequence_profiled(&[&p1_shr])?;
    if !prof_c1.runs[0].host.mme_apply.is_zero() || !prof_c1.runs[0].host.mme_reset.is_zero() {
        return Err(format!(
            "shared-table carried switch unexpectedly re-applied or reset: {:?}",
            prof_c1.runs[0].host
        )
        .into());
    }
    parities[1].check(&mut s, &ds, &src_c1)?;

    // Invalidating carried state via restore_mme_passthrough forces clean re-apply.
    s.restore_mme_passthrough()?;
    let src_c2 = alternating_source(cfg, 0, 4);
    parities[0].stage(&mut s, &src_c2)?;
    let prof_c2 = s.run_sequence_profiled(&[&p0_shr])?;
    if prof_c2.runs[0].host.mme_apply.is_zero() {
        return Err("expected fresh apply after restore_mme_passthrough".into());
    }
    parities[0].check(&mut s, &ds, &src_c2)?;
    s.set_compact_setup_policy(CompactSetupPolicy::NONE)?;

    // 3. Cold G2P1 fast_profile_select qualification (SELECT, switch, DESELECT to stock, reselect, EVICT).
    if use_profiles {
        s.restore_mme_passthrough()?;
        s.set_compact_setup_policy(CompactSetupPolicy {
            fast_profile_select: true,
            ..CompactSetupPolicy::NONE
        })?;
        s.install_compact_profiles(&[&p0_sep, &p1_sep])?;
        let fast_res = (|| -> Result<()> {
            for (step_i, parity) in [(5u32, 0usize), (6, 1)] {
                let prog = if parity == 0 { &p0_sep } else { &p1_sep };
                let src = alternating_source(cfg, parity, step_i);
                parities[parity].stage(&mut s, &src)?;
                let before = s.completions();
                let prof = s.run_sequence_profiled(&[prog])?;
                verify_run_report(
                    prof.runs[0].report,
                    prog,
                    expected_mme_counts(cfg, &src),
                    delta(s.completions(), before),
                    "cold-fast-select",
                )?;
                let final_row = parities[parity].check(&mut s, &ds, &src)?;
                if parity == 1 {
                    // Warm fast DESELECT for mid-run stock tail.
                    s.upload(tail_dst, &vec![POISON; tail_dst.bytes() as usize])?;
                    let before_t = s.completions();
                    let prof_t = s.run_sequence_profiled(&[&stock_tail])?;
                    verify_run_report(
                        prof_t.runs[0].report,
                        &stock_tail,
                        (0, 0, 1),
                        delta(s.completions(), before_t),
                        "cold-fast-deselect-tail",
                    )?;
                    let want_tail = expected_tail_bytes(&final_row, tail_dst.bytes() as usize);
                    if s.download(tail_dst)? != want_tail {
                        return Err("cold fast-deselect stock tail output mismatch".into());
                    }
                }
            }
            // Warm fast re-SELECT after stock tail.
            let src_re = alternating_source(cfg, 0, 7);
            parities[0].stage(&mut s, &src_re)?;
            let before = s.completions();
            let rep = s.run(&p0_sep)?;
            verify_run_report(
                rep,
                &p0_sep,
                expected_mme_counts(cfg, &src_re),
                delta(s.completions(), before),
                "cold-fast-reselect",
            )?;
            parities[0].check(&mut s, &ds, &src_re)?;
            Ok(())
        })();
        let ev_res = s.evict_compact_profiles();
        fast_res?;
        ev_res?;
        s.set_compact_setup_policy(CompactSetupPolicy::NONE)?;
    }
    check_no_arc_fault(&s, "cold-qualification")?;
    println!(
        "PASS cold alternating qualification (spin fallback, shared table, carried idle, fast select={use_profiles})"
    );

    // Switch G2R1 to normal non-audit mode for matched timed sweep.
    s.configure_reports(true, false)?;

    // -----------------------------------------------------------------------
    // Balanced Latin-square timed sweep across all active arms
    // -----------------------------------------------------------------------
    let mut samples: [ArmSamples; 6] = Default::default();
    let mut step_counter: u32 = 100;

    for round in 0..cfg.rounds {
        let order = rotated_order(active_arms, round, cfg.reverse);
        for arm in order {
            // Reset session cleanly between arms outside timing.
            s.set_completion_spin_limit(Duration::ZERO)?;
            s.evict_compact_profiles()?;
            s.restore_mme_passthrough()?;
            // Re-align wd_seq to 0 via one passthrough reset if misaligned
            // (after cold stock tail, etc.) so every arm starts from an
            // aligned cursor and measures pure switching/entry/drain costs.
            s.set_compact_setup_policy(arm.policy())?;
            if arm.uses_profiles() {
                s.install_compact_profiles(&[&p0_sep, &p1_sep])?;
            }
            s.set_completion_spin_limit(arm.spin(cfg))?;

            let pair_progs: [&PreparedDag; 2] = if arm.uses_shared_table() {
                [&p0_shr, &p1_shr]
            } else {
                [&p0_sep, &p1_sep]
            };

            // Two priming calls (parity 0 then parity 1) put every arm into
            // steady state: shared table active, carried idle populated,
            // profile slot 1 active so the first timed call (parity 0) switches.
            for parity in 0..2 {
                step_counter = step_counter.wrapping_add(1);
                let src = alternating_source(cfg, parity, step_counter);
                parities[parity].stage(&mut s, &src)?;
                let prog = pair_progs[parity];
                let before = s.completions();
                let rep = s.run(prog)?;
                let windows = prog.window_increments().len() as u64;
                // First priming call after an unaligned stock tail may include 1 reset credit.
                let delta_c = delta(s.completions(), before);
                if rep.sobs[..2] != prog.counters()
                    || rep.sobs[2..] != [0; 6]
                    || (rep.mme_patched, rep.mme_skipped, rep.mme_passthrough)
                        != expected_mme_counts(cfg, &src)
                    || delta_c[1] != 0
                    || delta_c[2] != windows
                    || !(prog.increments()..=prog.increments() + 1)
                        .contains(&rep.compute_increments)
                    || delta_c[0] != u64::from(rep.compute_increments)
                {
                    return Err(format!("priming mismatch in arm {}: {rep:?}", arm.name()).into());
                }
                parities[parity].check(&mut s, &ds, &src)?;
            }

            // Profiled alternating calls (exact per-phase breakdown + exact output check every call).
            for call_idx in 0..cfg.calls {
                let parity = call_idx & 1;
                step_counter = step_counter.wrapping_add(1);
                let src = alternating_source(cfg, parity, step_counter);
                parities[parity].stage(&mut s, &src)?;
                let prog = pair_progs[parity];
                let before = s.completions();
                let prof = s.run_sequence_profiled(&[prog])?;
                let r = prof.runs[0];
                verify_run_report(
                    r.report,
                    prog,
                    expected_mme_counts(cfg, &src),
                    delta(s.completions(), before),
                    arm.name(),
                )?;
                if !r.host.mme_reset.is_zero() {
                    return Err(format!(
                        "unexpected cursor reset in steady state arm {}: {:?}",
                        arm.name(),
                        r.host
                    )
                    .into());
                }
                if arm.uses_shared_table() && !r.host.mme_apply.is_zero() {
                    return Err(format!(
                        "shared-table arm {} unexpectedly ran apply_setup: {:?}",
                        arm.name(),
                        r.host
                    )
                    .into());
                }
                if !arm.uses_shared_table() && r.host.mme_apply.is_zero() {
                    return Err(format!(
                        "non-shared arm {} unexpectedly skipped apply/select: {:?}",
                        arm.name(),
                        r.host
                    )
                    .into());
                }
                parities[parity].check(&mut s, &ds, &src)?;
                let setup = prof.validation + r.host.preflight + r.host.mme_setup;
                let drain = r.report.submit_to_drain;
                let check = r.host.counters + r.host.clear_readback + r.host.mme_check;
                samples[arm as usize].profiled.push(CallSample {
                    setup,
                    drain,
                    check,
                    total: prof.wall,
                    preflight: r.host.preflight,
                    mme_setup: r.host.mme_setup,
                    mme_apply: r.host.mme_apply,
                    mme_readback: r.host.mme_readback,
                });
            }

            // Plain `DagSession::run` alternating calls (no profiling clock overhead, exact output check every call).
            for call_idx in 0..cfg.calls {
                let parity = call_idx & 1;
                step_counter = step_counter.wrapping_add(1);
                let src = alternating_source(cfg, parity, step_counter);
                parities[parity].stage(&mut s, &src)?;
                let prog = pair_progs[parity];
                let before = s.completions();
                let t0 = Instant::now();
                let rep = s.run(prog)?;
                let wall = t0.elapsed();
                verify_run_report(
                    rep,
                    prog,
                    expected_mme_counts(cfg, &src),
                    delta(s.completions(), before),
                    arm.name(),
                )?;
                parities[parity].check(&mut s, &ds, &src)?;
                samples[arm as usize].plain.push(wall);
            }

            check_no_arc_fault(&s, arm.name())?;
        }
    }

    s.set_completion_spin_limit(Duration::ZERO)?;
    s.evict_compact_profiles()?;
    s.restore_mme_passthrough()?;
    s.set_compact_setup_policy(CompactSetupPolicy::NONE)?;
    check_no_arc_fault(&s, "teardown")?;

    print_summary(active_arms, &samples);
    s.close()?;
    println!("PASS alternating mixed-program qualification and sweep");
    Ok(())
}

// ---------------------------------------------------------------------------
// Offline unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::dag::session::tests::OfflineCompactState;

    fn args(raw: &[&str]) -> Vec<String> {
        raw.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn alternating_cli_parse_and_validation() {
        let def = AlternatingConfig::parse(&[]).unwrap();
        assert_eq!(def.stages, 8);
        assert_eq!(def.calls, 8);
        assert_eq!(def.rounds, 12);
        assert!(!def.smoke && !def.reverse);

        let custom = AlternatingConfig::parse(&args(&[
            "--stages",
            "12",
            "--products",
            "10",
            "--aux",
            "3",
            "--trains",
            "2",
            "--slots",
            "16",
            "--rows",
            "4",
            "--calls",
            "6",
            "--rounds",
            "6",
            "--spin-us",
            "2500",
            "--smoke",
            "--reverse",
        ]))
        .unwrap();
        assert_eq!(custom.stages, 12);
        assert_eq!(custom.products, 10);
        assert_eq!(custom.aux, 3);
        assert_eq!(custom.trains, 2);
        assert_eq!(custom.slots, 16);
        assert_eq!(custom.rows, 4);
        assert_eq!(custom.calls, 6);
        assert_eq!(custom.rounds, 6);
        assert_eq!(custom.spin_us, 2500);
        assert!(custom.smoke && custom.reverse);
        assert_eq!(custom.expected_records().unwrap(), 36);
        assert_eq!(custom.total_mme_wds(), 12 * 26);

        // Reject invalid parameters.
        for bad in [
            &["--stages", "0"][..],
            &["--slots", "12"][..],
            &["--slots", "16", "--trains", "17"][..],
            &["--rows", "0"][..],
            &["--rows", "17"][..],
            &["--calls", "3"][..],
            &["--calls", "0"][..],
            &["--rounds", "0"][..],
            &["--spin-us", "0"][..],
            &["--spin-us", "1000001"][..],
            &["--stages", "300", "--trains", "2"][..],
            &["--unknown"][..],
            &["--stages"][..],
        ] {
            assert!(AlternatingConfig::parse(&args(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn latin_square_arm_rotation_balances_positions_in_both_orders() {
        for arms in [AltArm::ALL.as_slice(), AltArm::NON_PROFILE.as_slice()] {
            let n = arms.len();
            for reverse in [false, true] {
                let mut counts = vec![vec![0usize; n]; n];
                for round in 0..n {
                    let order = rotated_order(arms, round, reverse);
                    assert_eq!(order.len(), n);
                    for (pos, &arm) in order.iter().enumerate() {
                        let idx = arms.iter().position(|&a| a == arm).unwrap();
                        counts[idx][pos] += 1;
                    }
                }
                for row in counts {
                    assert!(row.iter().all(|&c| c == 1), "unbalanced rotation: {row:?}");
                }
            }
        }
    }

    #[test]
    fn offline_alternating_mixed_programs_share_table_with_disjoint_buffers() {
        static TEXT: [u8; 64] = [0u8; 64];
        let spec = KernelSpec {
            text_sha384: g2cf_proto::crypto::sha384(&TEXT),
            operands: &[Operand::Input(Element::U32), Operand::Output(Element::U32)],
            scalar_words: 3,
            validate: SPEC.validate,
        };
        let kernel = spec
            .authenticate_u32_slice(Kernel::binary(&TEXT).unwrap(), SLICE)
            .unwrap();

        let cfg = AlternatingConfig::parse(&args(&[
            "--stages",
            "6",
            "--products",
            "4",
            "--aux",
            "2",
            "--trains",
            "2",
            "--slots",
            "16",
            "--rows",
            "4",
        ]))
        .unwrap();
        let mut st = OfflineCompactState::new(256 << 20, 32 << 20);
        let code = st.stage(&kernel);
        let bank = st
            .alloc_hbm((BANK_EXPERTS as usize * SHAPE.stride()) as u64)
            .unwrap();
        let identity = st.alloc_hbm(8192).unwrap();
        let routes = st
            .alloc_compact_routes(cfg.routes_alloc_bytes() as u64)
            .unwrap();

        let mut parities = Vec::with_capacity(2);
        for parity in 0..2 {
            let a = st.alloc_sram(cfg.a_alloc_bytes() as u64).unwrap();
            let source = st.alloc_hbm(256).unwrap();
            let aux_routes = st.alloc_hbm(cfg.aux_alloc_bytes() as u64).unwrap();
            let stock = st.alloc_sram(cfg.stock_alloc_bytes() as u64).unwrap();
            let out = st.alloc_sram(cfg.out_alloc_bytes() as u64).unwrap();
            parities.push(ParityBuffers {
                parity,
                cfg,
                writer: Writer {
                    kernel: &kernel,
                    code,
                    source,
                    routes,
                },
                aux: Writer {
                    kernel: &kernel,
                    code,
                    source,
                    routes: aux_routes,
                },
                a,
                bank,
                identity,
                stock,
                out,
                a_bytes: vec![0; cfg.a_alloc_bytes()],
            });
        }
        let n0 = parities[0].bind(&st.binder()).unwrap();
        let n1 = parities[1].bind(&st.binder()).unwrap();

        let p0_sep = st.prepare_mixed(&n0, false).unwrap();
        let p1_sep = st.prepare_mixed(&n1, false).unwrap();
        assert!(!p0_sep.shares_compact_table(&p1_sep));
        assert_eq!(
            p0_sep.compact_records(),
            Some(cfg.expected_records().unwrap())
        );
        assert_eq!(
            p1_sep.compact_records(),
            Some(cfg.expected_records().unwrap())
        );

        let p0_shr = st.prepare_mixed(&n0, true).unwrap();
        let p1_shr = st.prepare_mixed(&n1, true).unwrap();
        assert!(p0_shr.shares_compact_table(&p1_shr));
        assert_ne!(p0_shr.image_bytes(), p1_shr.image_bytes());
        assert_eq!(
            p0_shr.compact_records(),
            Some(cfg.expected_records().unwrap())
        );

        // Verify reference generator preserves all guards and varies across parity/step.
        let ds = build_dataset(SHAPE);
        let src0 = alternating_source(cfg, 0, 1);
        let src1 = alternating_source(cfg, 1, 2);
        let exp0 = expected_alternating_outputs(cfg, &ds, &src0);
        let exp1 = expected_alternating_outputs(cfg, &ds, &src1);
        assert_ne!(exp0.out, exp1.out);
        assert_ne!(exp0.routes, exp1.routes);
        assert_eq!(&exp0.stock[..GUARD], &[POISON; GUARD][..]);
        assert_eq!(&exp0.aux[..GUARD], &[POISON; GUARD][..]);
    }
}
