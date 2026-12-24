// SPDX-License-Identifier: MIT OR Apache-2.0
//! Matched HL-225 qualification of DCCM-cached Compact MME profiles (G2CFirm #78)
//! against ordinary entry resets and a [`CompactSetupPolicy`] arm without
//! installed profiles.
//!
//! Uses five strictly unequal synthetic, guarded Compact profiles prepared with
//! [`DagSession::prepare_routed_sync`] (distinct run tables, heights `1..=5`,
//! slot splits, non-zero route offsets, rotated weight banks, combined run
//! records `<= 512`, profile count `<= 16`, mid-run stock tail, and fixed
//! prefetch admitted `SLICE` kernel). Compares the exact same prepared DAGs,
//! buffer placements, weight banks, byte-for-byte guarded outputs, counters,
//! and G2R1 paired reports across three arms:
//! 1. Ordinary entry resets (`CompactSetupPolicy::NONE`, no profiles).
//! 2. `CompactSetupPolicy { allow_nonzero_initial_cursor: true, parallel_setup_readback: true }`
//!    without installed profiles.
//! 3. Same setup policy with installed DCCM profiles.

use super::*;
use g2cf_proto::mme_indirect::COMPACT_MAX_RUNS;

const MAX_DCCM_PROFILES: usize = 16;
const MAX_DCCM_RUN_RECORDS: u32 = COMPACT_MAX_RUNS;
const PROFILE_COUNT: usize = 5;
const SLOTS_PER_STAGE: u32 = 16;
const BANK_EXPERTS: u32 = 16;
const ROUTE_MASK: u32 = BANK_EXPERTS - 1;
const SEQ_LEN: usize = 8;
const WARM_STEPS: u32 = 6;
const TIMED_STEPS_SMOKE: u32 = 12;
const TIMED_STEPS_FULL: u32 = 24;

const OPT_IN_POLICY: CompactSetupPolicy = CompactSetupPolicy {
    allow_nonzero_initial_cursor: true,
    parallel_setup_readback: true,
    fast_profile_select: false,
    share_identical_tables: false,
    carry_verified_idle_state: false,
    end_trains_early: false,
    end_fused_trains_early: false,
};

// ---------------------------------------------------------------------------
// Synthetic, guarded, strictly unequal Compact profile specifications
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ProfileSpec {
    name: &'static str,
    stages: usize,
    max_rows: u32,
    slot_splits: &'static [u32],
    route_origin_words: usize,
    prefixes: [usize; 4],
    aux_counts: [usize; 4],
    bank_col_shift: usize,
    delta_base: u32,
}

const PROFILES: [ProfileSpec; PROFILE_COUNT] = [
    ProfileSpec {
        name: "p0_h1_1x16",
        stages: 5,
        max_rows: 1,
        slot_splits: &[16],
        route_origin_words: 14,
        prefixes: [5, 7, 6, 8],
        aux_counts: [2, 3, 2, 4],
        bank_col_shift: 0,
        delta_base: 0,
    },
    ProfileSpec {
        name: "p1_h2_6_10",
        stages: 6,
        max_rows: 2,
        slot_splits: &[6, 10],
        route_origin_words: 21,
        prefixes: [7, 9, 8, 10],
        aux_counts: [3, 4, 2, 3],
        bank_col_shift: 1,
        delta_base: 3,
    },
    ProfileSpec {
        name: "p2_h3_5_11",
        stages: 7,
        max_rows: 3,
        slot_splits: &[5, 11],
        route_origin_words: 9,
        prefixes: [11, 14, 12, 15],
        aux_counts: [4, 3, 5, 2],
        bank_col_shift: 2,
        delta_base: 5,
    },
    ProfileSpec {
        name: "p3_h4_4_5_7",
        stages: 8,
        max_rows: 4,
        slot_splits: &[4, 5, 7],
        route_origin_words: 27,
        prefixes: [13, 16, 14, 17],
        aux_counts: [3, 5, 4, 3],
        bank_col_shift: 3,
        delta_base: 7,
    },
    ProfileSpec {
        name: "p4_h5_7_9",
        stages: 10,
        max_rows: 5,
        slot_splits: &[7, 9],
        route_origin_words: 5,
        prefixes: [15, 18, 16, 19],
        aux_counts: [4, 6, 5, 4],
        bank_col_shift: 64,
        delta_base: 11,
    },
];

impl ProfileSpec {
    fn prefix(self, stage: usize) -> usize {
        self.prefixes[stage % self.prefixes.len()]
    }

    fn aux(self, stage: usize) -> usize {
        self.aux_counts[stage % self.aux_counts.len()]
    }

    fn stock_wds(self) -> u32 {
        (0..self.stages).map(|i| self.prefix(i)).sum::<usize>() as u32
    }

    fn routed_wds(self) -> u32 {
        self.stages as u32 * SLOTS_PER_STAGE
    }

    fn total_mme_wds(self) -> u32 {
        self.stock_wds() + self.routed_wds()
    }

    fn expected_records(self) -> u32 {
        // Each stage emits one coalesced stock passthrough run followed by one
        // Compact run per train in `slot_splits`.
        self.stages as u32 * (1 + self.slot_splits.len() as u32)
    }

    fn aux_total(self) -> usize {
        (0..self.stages).map(|i| self.aux(i)).sum()
    }

    fn route_origin_bytes(self) -> usize {
        GUARD + self.route_origin_words * 4
    }

    fn stage_route_target(self, stage: usize) -> usize {
        let prior_wds: usize = (0..stage)
            .map(|j| self.prefix(j) + SLOTS_PER_STAGE as usize)
            .sum();
        self.route_origin_bytes() + 4 * (prior_wds + self.prefix(stage))
    }

    fn route_end_bytes(self) -> usize {
        self.route_origin_bytes() + 4 * self.total_mme_wds() as usize
    }

    fn routes_alloc_bytes(self) -> usize {
        (self.route_end_bytes() + GUARD).next_multiple_of(GUARD)
    }

    fn stock_alloc_bytes(self) -> usize {
        2 * GUARD + self.stock_wds() as usize * 256
    }

    fn aux_alloc_bytes(self) -> usize {
        2 * GUARD + self.aux_total() * 128
    }

    fn train_body_bytes(self, train: usize) -> usize {
        self.slot_splits[train] as usize * self.max_rows as usize * ROW_BYTES
    }

    fn train_pitch_bytes(self, train: usize) -> usize {
        self.train_body_bytes(train) + 2 * GUARD
    }

    fn stage_out_bytes(self) -> usize {
        (0..self.slot_splits.len())
            .map(|t| self.train_pitch_bytes(t))
            .sum()
    }

    fn out_alloc_bytes(self) -> usize {
        self.stages * self.stage_out_bytes()
    }

    fn train_out_offset(self, stage: usize, train: usize) -> usize {
        let in_stage: usize = (0..train).map(|t| self.train_pitch_bytes(t)).sum();
        stage * self.stage_out_bytes() + in_stage + GUARD
    }

    fn train_slot_offset(self, train: usize) -> usize {
        self.slot_splits[..train].iter().copied().sum::<u32>() as usize
    }

    fn last_train_idx(self) -> usize {
        self.slot_splits.len() - 1
    }

    fn last_train_slot_start(self) -> usize {
        self.train_slot_offset(self.last_train_idx())
    }

    fn a_alloc_bytes(self) -> usize {
        SLOTS_PER_STAGE as usize * self.max_rows as usize * SHAPE.k as usize * 2
    }

    fn train_a_bytes(self, train: usize) -> usize {
        self.slot_splits[train] as usize * self.max_rows as usize * SHAPE.k as usize * 2
    }

    fn stage_delta(self, stage: usize) -> u32 {
        self.delta_base + stage as u32
    }

    fn initial_routes(self) -> Vec<u8> {
        let mut buf = vec![POISON; self.routes_alloc_bytes()];
        buf[self.route_origin_bytes()..self.route_end_bytes()].fill(0);
        buf
    }
}

fn rotated_dataset(shift: usize) -> ExactDataset {
    let mut ds = build_dataset(SHAPE);
    let n = SHAPE.n as usize;
    let col_shift = shift % n;
    if col_shift != 0 {
        for row in ds.b_base.chunks_exact_mut(n * 2) {
            row.rotate_left(col_shift * 2);
        }
        for row in ds.c_base.chunks_exact_mut(n) {
            row.rotate_left(col_shift);
        }
    }
    ds
}

/// Deterministic 64-slot source table for one profile and step.
///
/// The first 16 words consumed by `SLICE` cover all heights `1..=max_rows` and
/// include at least one `m_rows == 0` skip while keeping slot 0 of the final
/// train active so the cross-stage and stock-tail FP32 data chain always reads
/// clean BF16 rows.
fn profile_source(spec: ProfileSpec, profile_idx: usize, step: u32) -> Vec<G2cfMmeCompactSlot> {
    let anchor = spec.last_train_slot_start();
    let max_rows = spec.max_rows as usize;
    (0..64)
        .map(|slot| {
            let phase = slot + step as usize + profile_idx * 3;
            let skip = slot < SLOTS_PER_STAGE as usize
                && slot != anchor
                && ((slot + 1).is_multiple_of(7)
                    || (slot != 0 && phase.is_multiple_of(11) && slot != (anchor + 1) % 16));
            if skip {
                G2cfMmeCompactSlot::default()
            } else {
                let m_rows = if slot == anchor {
                    ((step as usize + profile_idx) % max_rows) + 1
                } else {
                    (phase % max_rows) + 1
                };
                G2cfMmeCompactSlot {
                    expert_id: ((slot + step as usize * 3 + profile_idx * 5)
                        % BANK_EXPERTS as usize) as u16,
                    m_rows: m_rows as u16,
                }
            }
        })
        .collect()
}

fn expected_mme_counts(spec: ProfileSpec, src: &[G2cfMmeCompactSlot]) -> (u32, u32, u32) {
    let active_stage = src[..SLOTS_PER_STAGE as usize]
        .iter()
        .filter(|s| s.m_rows != 0)
        .count() as u32;
    let skipped_stage = SLOTS_PER_STAGE - active_stage;
    let patched = spec.stages as u32 * active_stage;
    let skipped = spec.stages as u32 * skipped_stage;
    (patched, skipped, spec.stock_wds())
}

// ---------------------------------------------------------------------------
// Arm definitions, Latin-square schedule, and alternating sequence builder
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    OrdinaryReset = 0,
    PolicyNoProfiles = 1,
    PolicyWithProfiles = 2,
}

const ARMS: [(&str, Arm, CompactSetupPolicy); 3] = [
    (
        "ordinary",
        Arm::OrdinaryReset,
        CompactSetupPolicy {
            allow_nonzero_initial_cursor: false,
            parallel_setup_readback: false,
            fast_profile_select: false,
            share_identical_tables: false,
            carry_verified_idle_state: false,
            end_trains_early: false,
            end_fused_trains_early: false,
        },
    ),
    ("policy", Arm::PolicyNoProfiles, OPT_IN_POLICY),
    ("profiles", Arm::PolicyWithProfiles, OPT_IN_POLICY),
];

const ARM_ORDERS: [[usize; 3]; 3] = [[0, 1, 2], [1, 2, 0], [2, 0, 1]];

fn arm_order(step: usize, reverse: bool) -> [usize; 3] {
    let mut order = ARM_ORDERS[step % ARM_ORDERS.len()];
    if reverse {
        order.reverse();
    }
    order
}

fn expect_entry_reset(cursor: u32, wds: u32, policy: CompactSetupPolicy) -> bool {
    cursor.checked_add(wds).is_none()
        || (!policy.allow_nonzero_initial_cursor && !cursor.is_multiple_of(wds))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SeqItem {
    Compact(usize),
    StockTail(usize),
}

/// Build an 8-program sequence exercising:
/// - entry switch from misaligned cursor (`Compact(p0)`)
/// - unequal Compact -> Compact switches (`p0 -> p1 -> p2`, `p2 -> p3 -> p4`)
/// - mid-run stock tail (`p2 -> StockTail(p2)`)
/// - immediate post-stock reselect (`StockTail(p2) -> Compact(p2)`)
/// - consecutive same-profile repeat (`Compact(p4) -> Compact(p4)`)
fn sequence_plan(seq_idx: usize) -> [SeqItem; SEQ_LEN] {
    let base = seq_idx % PROFILE_COUNT;
    let p = |k: usize| (base + k) % PROFILE_COUNT;
    [
        SeqItem::Compact(p(0)),
        SeqItem::Compact(p(1)),
        SeqItem::Compact(p(2)),
        SeqItem::StockTail(p(2)),
        SeqItem::Compact(p(2)),
        SeqItem::Compact(p(3)),
        SeqItem::Compact(p(4)),
        SeqItem::Compact(p(4)),
    ]
}

// ---------------------------------------------------------------------------
// Live profile bindings, reference computation, and verification
// ---------------------------------------------------------------------------

struct ProfileData<'a> {
    spec: ProfileSpec,
    writer: Writer<'a>,
    aux: Writer<'a>,
    a: ResidentBuffer,
    bank: ResidentBuffer,
    identity: ResidentBuffer,
    stock: ResidentBuffer,
    out: ResidentBuffer,
    ds: ExactDataset,
    a_bytes: Vec<u8>,
    initial_routes: Vec<u8>,
}

struct ExpectedProfile {
    routes: Vec<u8>,
    aux: Vec<u8>,
    stock: Vec<u8>,
    out: Vec<u8>,
    source: Vec<u8>,
    final_row: Vec<u8>,
}

fn expected_profile_outputs(
    spec: ProfileSpec,
    ds: &ExactDataset,
    src: &[G2cfMmeCompactSlot],
) -> ExpectedProfile {
    let mut routes = spec.initial_routes();
    let mut aux = vec![POISON; spec.aux_alloc_bytes()];
    let mut stock = vec![POISON; spec.stock_alloc_bytes()];
    let mut out = vec![POISON; spec.out_alloc_bytes()];
    let mut row = ds.a_rows[..128].to_vec();
    let mut stock_idx = 0usize;
    let mut aux_idx = 0usize;
    for stage in 0..spec.stages {
        let values: Vec<u8> = row
            .chunks_exact(2)
            .flat_map(|v| [0, 0, v[0], v[1]])
            .collect();
        for _ in 0..spec.prefix(stage) {
            let off = GUARD + stock_idx * 256;
            stock[off..off + 256].copy_from_slice(&values);
            stock_idx += 1;
        }
        for j in 0..spec.aux(stage) {
            let off = GUARD + aux_idx * 128;
            let words = transform_routes(
                &src[..SLOTS_PER_STAGE as usize],
                spec.stage_delta(stage) + j as u32 + 1,
                ROUTE_MASK,
            );
            aux[off..off + 64].copy_from_slice(&encode_slots(&words));
            aux_idx += 1;
        }
        let stage_routes = transform_routes(
            &src[..SLOTS_PER_STAGE as usize],
            spec.stage_delta(stage),
            ROUTE_MASK,
        );
        let r_off = spec.stage_route_target(stage);
        routes[r_off..r_off + 64].copy_from_slice(&encode_slots(&stage_routes));
        for (t, &slots) in spec.slot_splits.iter().enumerate() {
            let slot_start = spec.train_slot_offset(t);
            let slice = &stage_routes[slot_start..slot_start + slots as usize];
            let expected = ds.expected_c(SHAPE, spec.max_rows, &[(slots, SHAPE.input)], slice);
            let o_off = spec.train_out_offset(stage, t);
            out[o_off..o_off + expected.len()].copy_from_slice(&expected);
            if t == spec.last_train_idx() {
                row.copy_from_slice(&expected[..128]);
            }
        }
    }
    ExpectedProfile {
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

impl ProfileData<'_> {
    fn train_output(&self, stage: usize, train: usize) -> Result<Span> {
        Ok(self.out.subspan(
            self.spec.train_out_offset(stage, train) as u64,
            self.spec.train_body_bytes(train) as u64,
        )?)
    }

    fn tail_input_offset(&self) -> u64 {
        self.spec
            .train_out_offset(self.spec.stages - 1, self.spec.last_train_idx()) as u64
    }

    fn tail_node(&self, dst: ResidentBuffer) -> Result<Node> {
        let input = self.train_output(self.spec.stages - 1, self.spec.last_train_idx())?;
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
        let mut nodes = Vec::new();
        let mut stock_idx = 0usize;
        let mut aux_idx = 0usize;
        for stage in 0..self.spec.stages {
            let input = if stage == 0 {
                self.a.span()
            } else {
                self.train_output(stage - 1, self.spec.last_train_idx())?
            };
            for _ in 0..self.spec.prefix(stage) {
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
            for j in 0..self.spec.aux(stage) {
                let dst = self
                    .aux
                    .routes
                    .subspan((GUARD + aux_idx * 128) as u64, 64)?;
                aux_idx += 1;
                nodes.push(Node {
                    op: self
                        .aux
                        .publish(b, dst, self.spec.stage_delta(stage) + j as u32 + 1)?,
                    after: vec![nodes.len() - 1],
                });
            }
            let route_dst = self
                .writer
                .routes
                .subspan(self.spec.stage_route_target(stage) as u64, 64)?;
            let writer = nodes.len();
            nodes.push(Node {
                op: self
                    .writer
                    .publish(b, route_dst, self.spec.stage_delta(stage))?,
                after: vec![writer - 1],
            });
            for (t, &slots) in self.spec.slot_splits.iter().enumerate() {
                let slot_off = self.spec.train_slot_offset(t);
                let train = b.compact_train(
                    SHAPE.k,
                    SHAPE.n,
                    self.spec.max_rows,
                    slots,
                    &[(slots, SHAPE.input)],
                    self.a.subspan(0, self.spec.train_a_bytes(t) as u64)?,
                    self.bank.span(),
                    BANK_EXPERTS,
                    SHAPE.stride() as u32,
                    self.train_output(stage, t)?,
                    route_dst.subspan((slot_off * 4) as u64, (slots * 4) as u64)?,
                )?;
                nodes.push(Node {
                    op: Operation::CompactMme(train),
                    after: (writer..nodes.len()).collect(),
                });
            }
        }
        Ok(nodes)
    }

    fn stage(&self, s: &mut DagSession, src: &[G2cfMmeCompactSlot]) -> Result<()> {
        s.upload(self.writer.routes, &self.initial_routes)?;
        s.upload(self.writer.source, &encode_slots(src))?;
        for buf in [self.stock, self.out, self.aux.routes] {
            s.upload(buf, &vec![POISON; buf.bytes() as usize])?;
        }
        Ok(())
    }

    fn check(&self, s: &mut DagSession, src: &[G2cfMmeCompactSlot]) -> Result<Vec<u8>> {
        let exp = expected_profile_outputs(self.spec, &self.ds, src);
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
                    "profile {} {label} byte {pos} got {:#x} expected {:#x}",
                    self.spec.name, got[pos], want[pos]
                )
                .into());
            }
        }
        Ok(exp.final_row)
    }
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

/// Matched HL-225 qualification of DCCM-cached Compact MME profiles across
/// five unequal synthetic guarded profiles and a mid-run stock tail.
pub fn compact_profiles_sweep(path: &Path, reverse: bool, smoke: bool) -> Result<()> {
    let raw = fs::read(path)?;
    let kernel = SPEC.authenticate_u32_slice(Kernel::binary(&raw)?, SLICE)?;
    let config = DagConfig {
        hbm_bytes: 256 << 20,
        shared_bytes: 32 << 20,
    };
    let mut s = DagSession::open_compact_mme_reports(config)?;
    if !s.supports_compact_profiles() {
        return Err("profile qualification requires a G2P1 image on both MME engines".into());
    }
    s.configure_reports(true, true)?;
    if s.set_parallel_mme_readback(true).is_ok() {
        return Err("concurrent MME readback modes accepted".into());
    }

    let code = s.stage_kernel(&kernel)?;
    let check_writer = Writer {
        kernel: &kernel,
        code,
        source: s.alloc_hbm(256)?,
        routes: s.alloc_compact_routes(BYTES as u64)?,
    };
    let free = s.free_command_pages();
    check_offsets(&mut s, &check_writer)?;
    check_policy_admission(&mut s)?;

    let identity = s.alloc_hbm(8192)?;
    let mut id_weights = vec![0u8; 8192];
    for i in 0..64 {
        id_weights[130 * i..130 * i + 2].copy_from_slice(&bf16_exact_i32(1));
    }
    s.upload(identity, &id_weights)?;

    let tail_dst = s.alloc_sram((2 * GUARD + 256) as u64)?;
    let mut profiles = Vec::with_capacity(PROFILE_COUNT);
    for spec in PROFILES {
        let ds = rotated_dataset(spec.bank_col_shift);
        let a_bytes = ds.build_a(SHAPE, SLOTS_PER_STAGE, spec.max_rows);
        if a_bytes.len() != spec.a_alloc_bytes() {
            return Err("unexpected A buffer byte length".into());
        }
        let a = s.alloc_sram(a_bytes.len() as u64)?;
        s.upload(a, &a_bytes)?;
        let bank = s.alloc_hbm((BANK_EXPERTS as usize * SHAPE.stride()) as u64)?;
        ds.upload_bank(&mut s, bank, SHAPE, BANK_EXPERTS)?;
        let source_buf = s.alloc_hbm(256)?;
        let routes = s.alloc_compact_routes(spec.routes_alloc_bytes() as u64)?;
        let initial_routes = spec.initial_routes();
        s.upload(routes, &initial_routes)?;
        if s.download(routes)? != initial_routes {
            return Err("initial profile route readback mismatch".into());
        }
        let aux_routes = s.alloc_hbm(spec.aux_alloc_bytes() as u64)?;
        let stock = s.alloc_sram(spec.stock_alloc_bytes() as u64)?;
        let out = s.alloc_sram(spec.out_alloc_bytes() as u64)?;
        profiles.push(ProfileData {
            spec,
            writer: Writer {
                kernel: &kernel,
                code,
                source: source_buf,
                routes,
            },
            aux: Writer {
                kernel: &kernel,
                code,
                source: source_buf,
                routes: aux_routes,
            },
            a,
            bank,
            identity,
            stock,
            out,
            ds,
            a_bytes,
            initial_routes,
        });
    }

    let mut compact_plans = Vec::with_capacity(PROFILE_COUNT);
    let mut tail_plans = Vec::with_capacity(PROFILE_COUNT);
    let mut total_records = 0u32;
    let mut saw_single_window = false;
    let mut saw_multi_window = false;
    for (idx, p) in profiles.iter().enumerate() {
        let plan = s.prepare_routed_sync(|b| p.bind(b))?;
        let records = plan
            .compact_records()
            .ok_or("missing Compact plan on profile")?;
        let windows = plan.window_increments();
        if records != p.spec.expected_records()
            || windows.iter().any(|&w| !(1..128).contains(&w))
            || windows.iter().sum::<u32>() != plan.increments()
        {
            return Err(format!(
                "profile {idx} ({}) record or window mismatch: records={records} expected={} windows={windows:?}",
                p.spec.name,
                p.spec.expected_records()
            )
            .into());
        }
        saw_single_window |= windows.len() == 1;
        saw_multi_window |= windows.len() >= 2;
        total_records = total_records
            .checked_add(records)
            .ok_or("combined Compact record count overflow")?;
        println!(
            "PROFILES table={idx} name={} stages={} rows={} splits={:?} origin_w={} wds={} records={records} pages={} credits={} windows={windows:?}",
            p.spec.name,
            p.spec.stages,
            p.spec.max_rows,
            p.spec.slot_splits,
            p.spec.route_origin_words,
            p.spec.total_mme_wds(),
            plan.command_pages(),
            plan.increments(),
        );
        let tail = s.prepare(|_| Ok(vec![p.tail_node(tail_dst)?]))?;
        if tail.uses_compact_mme() || tail.window_increments() != [2] {
            return Err("unexpected mid-run stock tail plan".into());
        }
        compact_plans.push(plan);
        tail_plans.push(tail);
    }
    if compact_plans.len() > MAX_DCCM_PROFILES
        || total_records > MAX_DCCM_RUN_RECORDS
        || !saw_single_window
        || !saw_multi_window
    {
        return Err(format!(
            "profile suite budget or window coverage violated: profiles={} records={total_records} single={saw_single_window} multi={saw_multi_window}",
            compact_plans.len()
        )
        .into());
    }

    let profile_refs: Vec<&PreparedDag> = compact_plans.iter().collect();
    println!(
        "PROFILES arms=[ordinary, policy, profiles] reverse={reverse} smoke={smoke} profiles={} total_records={total_records} seq_len={SEQ_LEN}",
        profile_refs.len()
    );

    // Reject bad requests before any compute, distribution or eviction.
    let before = s.completions();
    if s.install_compact_profiles(&[]).is_ok()
        || s.install_compact_profiles(&[profile_refs[0], profile_refs[0]])
            .is_ok()
        || s.install_compact_profiles(&[profile_refs[0], &tail_plans[0]])
            .is_ok()
        || before != s.completions()
        || !s.supports_compact_profiles()
    {
        return Err("invalid profile set was accepted or changed the session".into());
    }

    // Cold install + isolated transition checks + cold evict (reported separately).
    let (cold_install, cold_evict) = check_cold_profile_transitions(
        &mut s,
        &profiles,
        &compact_plans,
        &tail_plans,
        &profile_refs,
        tail_dst,
    )?;
    println!(
        "PROFILES_COLD install_us={:.3} evict_us={:.3} profiles={} total_records={total_records}",
        cold_install.as_secs_f64() * 1e6,
        cold_evict.as_secs_f64() * 1e6,
        profile_refs.len()
    );

    // Matched 3-arm alternating qualification sweep.
    let timed = if smoke {
        TIMED_STEPS_SMOKE
    } else {
        TIMED_STEPS_FULL
    };
    let pi = s.compute_pi();
    let mut samples: [Samples; 3] = Default::default();
    let mut install_times = Vec::with_capacity(timed as usize);
    let mut evict_times = Vec::with_capacity(timed as usize);

    for step in 0..WARM_STEPS + timed {
        if step == 0 {
            s.configure_reports(true, true)?;
        } else if step == WARM_STEPS {
            s.set_mme_completion_reports(true)?;
        }
        let seq_items = sequence_plan(step as usize / 2);
        let profiled = step % 2 == 1;
        let measure = step >= WARM_STEPS;
        let inputs: [Vec<G2cfMmeCompactSlot>; PROFILE_COUNT] =
            std::array::from_fn(|p| profile_source(PROFILES[p], p, step));
        let seq: [&PreparedDag; SEQ_LEN] = std::array::from_fn(|i| match seq_items[i] {
            SeqItem::Compact(p) => &compact_plans[p],
            SeqItem::StockTail(p) => &tail_plans[p],
        });
        let expected_counts: [(u32, u32, u32); SEQ_LEN] =
            std::array::from_fn(|i| match seq_items[i] {
                SeqItem::Compact(p) => expected_mme_counts(PROFILES[p], &inputs[p]),
                SeqItem::StockTail(_) => (0, 0, 1),
            });
        let first_wds = match seq_items[0] {
            SeqItem::Compact(p) => PROFILES[p].total_mme_wds(),
            SeqItem::StockTail(_) => {
                return Err("sequence must begin with a Compact profile".into());
            }
        };
        let tail_profile = seq_items
            .iter()
            .find_map(|item| match *item {
                SeqItem::StockTail(p) => Some(p),
                SeqItem::Compact(_) => None,
            })
            .ok_or("sequence missing mid-run stock tail")?;

        for arm_idx in arm_order(step as usize, reverse) {
            let (_, arm, policy) = ARMS[arm_idx];
            // Prime identical clean mode-0 + misaligned cursor entry outside timing.
            prime_misaligned_cursor(&mut s, &profiles[0], &tail_plans[0], first_wds)?;
            stage_all_inputs(&mut s, &profiles, &inputs, tail_dst)?;
            s.set_compact_setup_policy(policy)?;

            if arm == Arm::PolicyWithProfiles {
                let t_inst = Instant::now();
                s.install_compact_profiles(&profile_refs)?;
                let inst_dur = t_inst.elapsed();
                if measure {
                    install_times.push(inst_dur);
                }
                check_no_arc_fault(&mut s, "post-install")?;
            }

            let run_res = samples[arm_idx].run_step(
                &mut s,
                &seq,
                &seq_items,
                first_wds,
                &expected_counts,
                policy,
                profiled,
                measure,
            );
            let verify_res = if run_res.is_ok() {
                verify_all_outputs(&mut s, &profiles, &inputs, tail_profile, tail_dst)
            } else {
                Ok(())
            };

            if arm == Arm::PolicyWithProfiles {
                let t_ev = Instant::now();
                let ev_res = s.evict_compact_profiles();
                let ev_dur = t_ev.elapsed();
                if measure && ev_res.is_ok() {
                    evict_times.push(ev_dur);
                }
                run_res?;
                verify_res?;
                ev_res?;
                check_no_arc_fault(&mut s, "post-evict")?;
            } else {
                run_res?;
                verify_res?;
            }
        }
    }

    // The registered set can change while a trace holds live command pages.
    // All calls below must refuse before publishing the first valid item.
    let mut trace = s.prepare_queue_trace(&[profile_refs[0], profile_refs[1]])?;
    s.install_compact_profiles(&profile_refs[..1])?;
    let before = s.completions();
    let unregistered = &profile_refs[..2];
    if s.install_compact_profiles(&profile_refs).is_ok()
        || s.run_sequence(unregistered).is_ok()
        || s.run_sequence_profiled(unregistered).is_ok()
        || s.run_sequence_traced(unregistered).is_ok()
        || s.run_sequence_queues(unregistered).is_ok()
        || s.run_prepared_queues(&mut trace).is_ok()
        || before != s.completions()
        || !s.supports_compact_profiles()
    {
        return Err("unregistered profile affected live state".into());
    }
    s.release_queue_trace(trace)?;
    s.evict_compact_profiles()?;

    report_lifecycle(&mut install_times, &mut evict_times);
    report_arms(&mut samples);

    // Releasing the first retained program evicts the set before page reuse.
    s.install_compact_profiles(&profile_refs)?;
    let first = compact_plans.remove(0);
    s.verify_program(&first)?;
    s.release(first)?;
    s.install_compact_profiles(&[&compact_plans[0]])?;
    s.evict_compact_profiles()?;
    // Turn every setup option off and disable G2R1 before verifying and
    // releasing all prepared programs.
    s.set_compact_setup_policy(CompactSetupPolicy::NONE)?;
    s.set_mme_completion_reports(false)?;
    for p in compact_plans.into_iter().chain(tail_plans) {
        s.verify_program(&p)?;
        s.release(p)?;
    }
    s.restore_mme_passthrough()?;
    let bytes = s.compute_pi().wrapping_sub(pi);
    if (!smoke && u64::from(bytes) < 2 * CCB)
        || s.free_command_pages() != free
        || s.compact_setup_policy() != CompactSetupPolicy::NONE
        || s.mme_counters()?
            .ok_or("missing ARC pair")?
            .iter()
            .any(|c| c.mode != 0 || c.flags != 0 || c.fault_code != 0)
    {
        return Err("compact profiles qualification cleanup or ring rollover failed".into());
    }
    println!(
        "PASS compact profiles qualification timed_items_per_arm={} CCB bytes={bytes}",
        timed as usize * SEQ_LEN
    );
    s.close()
}

fn check_no_arc_fault(s: &mut DagSession, tag: &str) -> Result<()> {
    let ctr = s.mme_counters()?.ok_or("missing ARC pair")?;
    if ctr.iter().any(|c| c.fault_code != 0) {
        return Err(format!("{tag}: MME ARC fault {ctr:?}").into());
    }
    if ctr[0].wd_seq != ctr[1].wd_seq {
        return Err(format!("{tag}: MME ARC wd_seq diverged {ctr:?}").into());
    }
    Ok(())
}

fn check_policy_admission(s: &mut DagSession) -> Result<()> {
    if s.compact_setup_policy() != CompactSetupPolicy::default() {
        return Err("unexpected non-default initial setup policy".into());
    }
    s.set_compact_setup_policy(OPT_IN_POLICY)?;
    if s.compact_setup_policy() != OPT_IN_POLICY {
        return Err("setup policy getter mismatch".into());
    }
    if s.set_parallel_mme_readback(true).is_ok() {
        return Err("parallel window readback accepted while G2R1 active".into());
    }
    s.set_compact_setup_policy(CompactSetupPolicy::NONE)?;
    Ok(())
}

fn prime_misaligned_cursor(
    s: &mut DagSession,
    first_profile: &ProfileData<'_>,
    prime_tail: &PreparedDag,
    first_wds: u32,
) -> Result<()> {
    s.set_compact_setup_policy(CompactSetupPolicy::NONE)?;
    let ctr = s.mme_counters()?.ok_or("missing ARC pair")?;
    if ctr.iter().any(|c| c.mode != 0) || ctr[0].wd_seq.is_multiple_of(first_wds) {
        s.upload_range(
            first_profile.out,
            first_profile.tail_input_offset(),
            &[0u8; 128],
        )?;
        s.run(prime_tail)?;
        if s.mme_counters()?.ok_or("missing ARC pair")?[0]
            .wd_seq
            .is_multiple_of(first_wds)
        {
            s.run(prime_tail)?;
        }
    }
    let ctr = s.mme_counters()?.ok_or("missing ARC pair")?;
    if ctr.iter().any(|c| c.mode != 0 || c.fault_code != 0)
        || ctr[0].wd_seq != ctr[1].wd_seq
        || ctr[0].wd_seq.is_multiple_of(first_wds)
    {
        return Err(format!("failed to prime misaligned mode-0 cursor: {ctr:?}").into());
    }
    Ok(())
}

fn stage_all_inputs(
    s: &mut DagSession,
    profiles: &[ProfileData<'_>],
    inputs: &[Vec<G2cfMmeCompactSlot>; PROFILE_COUNT],
    tail_dst: ResidentBuffer,
) -> Result<()> {
    for (p, src) in profiles.iter().zip(inputs) {
        p.stage(s, src)?;
    }
    s.upload(tail_dst, &vec![POISON; tail_dst.bytes() as usize])
}

fn verify_all_outputs(
    s: &mut DagSession,
    profiles: &[ProfileData<'_>],
    inputs: &[Vec<G2cfMmeCompactSlot>; PROFILE_COUNT],
    tail_profile: usize,
    tail_dst: ResidentBuffer,
) -> Result<()> {
    for (i, (p, src)) in profiles.iter().zip(inputs).enumerate() {
        let row = p.check(s, src)?;
        if i == tail_profile {
            let want = expected_tail_bytes(&row, tail_dst.bytes() as usize);
            if s.download(tail_dst)? != want {
                return Err(
                    format!("mid-run stock tail or guard mismatch for {}", p.spec.name).into(),
                );
            }
        }
    }
    Ok(())
}

/// Qualify cold `install`, isolated unequal profile switch, mid-run stock tail,
/// poisoned post-stock reselect, poisoned same-profile repeat, and cold `evict`
/// before running timed measurements.
fn check_cold_profile_transitions(
    s: &mut DagSession,
    profiles: &[ProfileData<'_>],
    compact_plans: &[PreparedDag],
    tail_plans: &[PreparedDag],
    profile_refs: &[&PreparedDag],
    tail_dst: ResidentBuffer,
) -> Result<(Duration, Duration)> {
    prime_misaligned_cursor(s, &profiles[0], &tail_plans[0], PROFILES[0].total_mme_wds())?;
    s.set_compact_setup_policy(OPT_IN_POLICY)?;

    let t_inst = Instant::now();
    s.install_compact_profiles(profile_refs)?;
    let cold_install = t_inst.elapsed();
    check_no_arc_fault(s, "cold-install")?;

    let result = (|| -> Result<()> {
        // 1. P0 -> P1 -> tail[1] with fresh poison on every buffer.
        let src0 = profile_source(PROFILES[0], 0, 101);
        let src1 = profile_source(PROFILES[1], 1, 102);
        profiles[0].stage(s, &src0)?;
        profiles[1].stage(s, &src1)?;
        s.upload(tail_dst, &vec![POISON; tail_dst.bytes() as usize])?;
        let seq = [&compact_plans[0], &compact_plans[1], &tail_plans[1]];
        let expected_counts = [
            expected_mme_counts(PROFILES[0], &src0),
            expected_mme_counts(PROFILES[1], &src1),
            (0, 0, 1),
        ];
        let before = s.completions();
        let prof = s.run_sequence_profiled(&seq)?;
        let mut credits = 0u64;
        let mut windows = 0u64;
        for (i, (run, p)) in prof.runs.iter().zip(seq).enumerate() {
            if !run.host.mme_reset.is_zero()
                || !run.host.reset_submit_to_drain.is_zero()
                || run.report.compute_increments != p.increments()
                || run.report.sobs[..2] != p.counters()
                || run.report.sobs[2..] != [0; 6]
                || (
                    run.report.mme_patched,
                    run.report.mme_skipped,
                    run.report.mme_passthrough,
                ) != expected_counts[i]
            {
                return Err(format!("cold transition check {i} mismatch: {run:?}").into());
            }
            credits += u64::from(run.report.compute_increments);
            windows += p.window_increments().len() as u64;
        }
        if delta(s.completions(), before) != [credits, 0, windows] {
            return Err("cold transition completion mismatch".into());
        }
        profiles[0].check(s, &src0)?;
        let row1 = profiles[1].check(s, &src1)?;
        if s.download(tail_dst)? != expected_tail_bytes(&row1, tail_dst.bytes() as usize) {
            return Err("cold transition mid-run stock tail mismatch".into());
        }

        // 2. Poisoned post-stock reselect of P1 (mode 0 -> P1) with fresh input.
        let src1_re = profile_source(PROFILES[1], 1, 103);
        profiles[1].stage(s, &src1_re)?;
        let before = s.completions();
        let re = s.run_sequence_profiled(&[&compact_plans[1]])?;
        let r = re.runs[0];
        if !r.host.mme_reset.is_zero()
            || r.report.compute_increments != compact_plans[1].increments()
            || r.report.sobs[..2] != compact_plans[1].counters()
            || (
                r.report.mme_patched,
                r.report.mme_skipped,
                r.report.mme_passthrough,
            ) != expected_mme_counts(PROFILES[1], &src1_re)
            || delta(s.completions(), before)
                != [
                    u64::from(compact_plans[1].increments()),
                    0,
                    compact_plans[1].window_increments().len() as u64,
                ]
        {
            return Err(format!("cold post-stock reselect mismatch: {r:?}").into());
        }
        profiles[1].check(s, &src1_re)?;

        // 3. Poisoned same-profile repeat of P1 with fresh input (zero reset, zero re-apply).
        let src1_rep = profile_source(PROFILES[1], 1, 104);
        profiles[1].stage(s, &src1_rep)?;
        let before = s.completions();
        let rep = s.run_sequence_profiled(&[&compact_plans[1]])?;
        let r = rep.runs[0];
        if !r.host.mme_reset.is_zero()
            || !r.host.mme_apply.is_zero()
            || r.report.compute_increments != compact_plans[1].increments()
            || r.report.sobs[..2] != compact_plans[1].counters()
            || (
                r.report.mme_patched,
                r.report.mme_skipped,
                r.report.mme_passthrough,
            ) != expected_mme_counts(PROFILES[1], &src1_rep)
            || delta(s.completions(), before)
                != [
                    u64::from(compact_plans[1].increments()),
                    0,
                    compact_plans[1].window_increments().len() as u64,
                ]
        {
            return Err(format!("cold same-profile repeat mismatch: {r:?}").into());
        }
        profiles[1].check(s, &src1_rep)?;
        Ok(())
    })();

    let t_ev = Instant::now();
    let ev_res = s.evict_compact_profiles();
    let cold_evict = t_ev.elapsed();
    result?;
    ev_res?;
    check_no_arc_fault(s, "cold-evict")?;
    s.set_compact_setup_policy(CompactSetupPolicy::NONE)?;
    println!(
        "PASS cold profile transitions, poisoned post-stock reselect, and same-profile repeat"
    );
    Ok((cold_install, cold_evict))
}

// ---------------------------------------------------------------------------
// Measurement collection and reporting
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Samples {
    plain: Vec<Duration>,
    // [wall, mme_setup, idle_read, mme_apply, mme_reset, reset_drain, mme_check, drain]
    profiled: Vec<[Duration; 8]>,
}

impl Samples {
    #[allow(clippy::too_many_arguments)]
    fn run_step(
        &mut self,
        s: &mut DagSession,
        seq: &[&PreparedDag; SEQ_LEN],
        items: &[SeqItem; SEQ_LEN],
        first_wds: u32,
        expected_counts: &[(u32, u32, u32); SEQ_LEN],
        policy: CompactSetupPolicy,
        profiled: bool,
        measure: bool,
    ) -> Result<()> {
        let cursor = s.mme_counters()?.ok_or("missing ARC pair")?[0].wd_seq;
        let total_seq_wds: u32 = items
            .iter()
            .map(|item| match *item {
                SeqItem::Compact(p) => PROFILES[p].total_mme_wds(),
                SeqItem::StockTail(_) => 1,
            })
            .sum();
        if cursor.checked_add(total_seq_wds).is_none() {
            return Err("unexpected u32 cursor wrap during profile sweep".into());
        }
        if cursor.is_multiple_of(first_wds) {
            return Err("expected misaligned entry cursor before profile sequence".into());
        }
        let reset = expect_entry_reset(cursor, first_wds, policy);
        let windows: u64 = seq.iter().map(|p| p.window_increments().len() as u64).sum();
        let before = s.completions();

        let reports = if profiled {
            let prof = s.run_sequence_profiled(seq)?;
            if prof.runs.len() != SEQ_LEN {
                return Err("profiled sequence run count mismatch".into());
            }
            let mut acc = [Duration::ZERO; 8];
            acc[0] = prof.wall;
            for (i, r) in prof.runs.iter().enumerate() {
                if i == 0 {
                    if reset {
                        if r.host.mme_reset.is_zero()
                            || r.host.reset_submit_to_drain.is_zero()
                            || r.host.mme_reset < r.host.reset_submit_to_drain
                        {
                            return Err(format!("missing entry reset timing: {:?}", r.host).into());
                        }
                    } else if !r.host.mme_reset.is_zero() || !r.host.reset_submit_to_drain.is_zero()
                    {
                        return Err(format!("unexpected entry reset timing: {:?}", r.host).into());
                    }
                } else {
                    if !r.host.mme_reset.is_zero() || !r.host.reset_submit_to_drain.is_zero() {
                        return Err(
                            format!("unexpected inner reset on item {i}: {:?}", r.host).into()
                        );
                    }
                    if items[i] == items[i - 1] && !r.host.mme_apply.is_zero() {
                        return Err(format!(
                            "same-profile repeat at {i} unexpectedly re-applied: {:?}",
                            r.host
                        )
                        .into());
                    }
                }
                let idle = r
                    .host
                    .mme_setup
                    .checked_sub(r.host.mme_apply + r.host.mme_reset)
                    .ok_or("profile setup phase accounting underflow")?;
                acc[1] += r.host.mme_setup;
                acc[2] += idle;
                acc[3] += r.host.mme_apply;
                acc[4] += r.host.mme_reset;
                acc[5] += r.host.reset_submit_to_drain;
                acc[6] += r.host.mme_check;
                acc[7] += r.report.submit_to_drain;
            }
            if measure {
                self.profiled.push(acc);
            }
            prof.runs.into_iter().map(|r| r.report).collect()
        } else {
            let start = Instant::now();
            let reports = s.run_sequence(seq)?;
            if measure {
                self.plain.push(start.elapsed());
            }
            reports
        };

        let mut credits = 0u64;
        for (i, (r, p)) in reports.iter().zip(seq).enumerate() {
            let expected_inc = p.increments() + u32::from(i == 0 && reset);
            if r.sobs[..2] != p.counters()
                || r.sobs[2..] != [0; 6]
                || (r.mme_patched, r.mme_skipped, r.mme_passthrough) != expected_counts[i]
                || r.compute_increments != expected_inc
            {
                return Err(format!("profile sequence report {i} mismatch: {r:?}").into());
            }
            credits += u64::from(r.compute_increments);
        }
        if reports.len() != SEQ_LEN || delta(s.completions(), before) != [credits, 0, windows] {
            return Err("profile sequence credit or G2R1 transfer mismatch".into());
        }
        check_no_arc_fault(s, "post-sequence")?;
        Ok(())
    }
}

fn report_lifecycle(install_times: &mut [Duration], evict_times: &mut [Duration]) {
    if install_times.is_empty() || evict_times.is_empty() {
        return;
    }
    let (inst_p50, inst_p95, _) = percentiles(install_times);
    let (ev_p50, ev_p95, _) = percentiles(evict_times);
    println!(
        "PROFILES_LIFECYCLE n={} install_us p50={inst_p50:.3} p95={inst_p95:.3} evict_us p50={ev_p50:.3} p95={ev_p95:.3}",
        install_times.len()
    );
}

fn count_wins<T: Ord>(cand: &[T], base: &[T]) -> usize {
    cand.iter().zip(base).filter(|(c, b)| c < b).count()
}

fn report_arms(samples: &mut [Samples; 3]) {
    let p_plain: [Vec<Duration>; 3] = std::array::from_fn(|i| samples[i].plain.clone());
    let p_wall: [Vec<Duration>; 3] =
        std::array::from_fn(|i| samples[i].profiled.iter().map(|a| a[0]).collect());
    let p_apply: [Vec<Duration>; 3] =
        std::array::from_fn(|i| samples[i].profiled.iter().map(|a| a[3]).collect());

    for (arm, (label, _, _)) in ARMS.iter().enumerate() {
        let (plain_p50, plain_p95, _) = percentiles(&mut samples[arm].plain.clone());
        let p50s: [f64; 8] = std::array::from_fn(|i| {
            percentiles(
                &mut samples[arm]
                    .profiled
                    .iter()
                    .map(|a| a[i])
                    .collect::<Vec<_>>(),
            )
            .0
        });
        let p95s: [f64; 8] = std::array::from_fn(|i| {
            percentiles(
                &mut samples[arm]
                    .profiled
                    .iter()
                    .map(|a| a[i])
                    .collect::<Vec<_>>(),
            )
            .1
        });
        println!(
            "PROFILES_ARM arm={arm}({label}) us plain_p50={plain_p50:.3} plain_p95={plain_p95:.3} p50[wall,setup,idle,apply,reset,reset_drain,check,drain]={p50s:.3?} p95[wall,setup,idle,apply,reset,reset_drain,check,drain]={p95s:.3?}"
        );
    }

    for (cand, base) in [(1, 0), (2, 0), (2, 1)] {
        let w_plain = count_wins(&p_plain[cand], &p_plain[base]);
        let w_wall = count_wins(&p_wall[cand], &p_wall[base]);
        let w_apply = count_wins(&p_apply[cand], &p_apply[base]);
        println!(
            "PROFILES_WINS {}_vs_{} plain={w_plain}/{} profiled_wall={w_wall}/{} mme_apply={w_apply}/{}",
            ARMS[cand].0,
            ARMS[base].0,
            p_plain[base].len(),
            p_wall[base].len(),
            p_apply[base].len()
        );
    }
}

// ---------------------------------------------------------------------------
// Offline geometry, DAG lowering, reference, and fail-closed validation tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        arena::Arena,
        packets::{
            SyncPool,
            dag::{CompactTrain, Dag, Fusion, KernelBinding, Signaling},
        },
    };
    use g2cf_proto::mme_indirect::{
        COMPACT_PASSTHROUGH, COMPACT_RUN_BYTES, G2cfMmeCompactRun, validate_compact_runs,
    };
    use std::collections::BTreeSet;

    fn offline_slice_kernel() -> Authenticated<'static> {
        static TEXT: [u8; 64] = [0u8; 64];
        let spec = KernelSpec {
            text_sha384: g2cf_proto::crypto::sha384(&TEXT),
            operands: &[Operand::Input(Element::U32), Operand::Output(Element::U32)],
            scalar_words: 3,
            validate: SPEC.validate,
        };
        spec.authenticate_u32_slice(Kernel::binary(&TEXT).unwrap(), SLICE)
            .unwrap()
    }

    #[test]
    fn profile_geometry_and_dccm_budget_invariants() {
        const {
            assert!(PROFILE_COUNT >= 4 && PROFILE_COUNT <= MAX_DCCM_PROFILES);
        }

        let mut stages = BTreeSet::new();
        let mut heights = BTreeSet::new();
        let mut splits = BTreeSet::new();
        let mut origins = BTreeSet::new();
        let mut shifts = BTreeSet::new();
        let mut records = BTreeSet::new();
        let mut widths = BTreeSet::new();
        let mut total_records = 0u32;
        let mut total_sram = 2 * GUARD + 256; // tail_dst
        let mut total_routes = BYTES; // check_offsets buffer

        for spec in PROFILES {
            assert!(!spec.slot_splits.is_empty());
            assert!(spec.slot_splits.iter().all(|&s| s > 0));
            assert_eq!(
                spec.slot_splits.iter().copied().sum::<u32>(),
                SLOTS_PER_STAGE
            );
            assert!(spec.route_origin_words > 0);
            assert!(stages.insert(spec.stages));
            assert!(heights.insert(spec.max_rows));
            assert!(splits.insert(spec.slot_splits));
            assert!(origins.insert(spec.route_origin_words));
            assert!(shifts.insert(spec.bank_col_shift));
            assert!(records.insert(spec.expected_records()));
            assert!(widths.insert(spec.total_mme_wds()));

            total_records += spec.expected_records();
            total_sram += spec.a_alloc_bytes() + spec.stock_alloc_bytes() + spec.out_alloc_bytes();
            total_routes += spec.routes_alloc_bytes();
        }
        assert!(
            total_records <= MAX_DCCM_RUN_RECORDS,
            "combined records {total_records} exceed {MAX_DCCM_RUN_RECORDS}"
        );
        // Must comfortably fit within 48 MiB SRAM and 1 MiB compact route arena.
        assert!(
            total_sram < (24 << 20),
            "SRAM budget too tight: {total_sram}"
        );
        assert!(
            total_routes < (256 << 10),
            "route arena budget too tight: {total_routes}"
        );
    }

    #[test]
    fn offline_dag_lowering_with_routed_sync_matches_geometry() {
        const HBM_BASE: u64 = 0x1001_6000_0000_0000;
        const SHARED_BASE: u64 = 0x1001_6000_5000_0000;
        let auth = offline_slice_kernel();
        let mut hbm = Arena::hbm(HBM_BASE + (16 << 20), 256 << 20).unwrap();
        let mut sram = Arena::sram(48 << 20).unwrap();
        let mut routes_arena = Arena::hbm(HBM_BASE + (2 << 20), 1 << 20).unwrap();
        let mut tables_arena = Arena::hbm(HBM_BASE + (1 << 20), 512 << 10).unwrap();
        let mut shared = Arena::hbm(SHARED_BASE, 32 << 20).unwrap();
        let code = shared.persistent(65536, 65536).unwrap();
        let pool = SyncPool::new(0x1000_007f_fc50_0000, 512, 8, 640, 24).unwrap();

        let identity = hbm.persistent(8192, 128).unwrap();
        let tail_dst = sram.persistent((2 * GUARD + 256) as u64, 128).unwrap();

        let mut total_records = 0u32;
        let mut router_offsets = BTreeSet::new();
        let mut saw_single_window = false;
        let mut saw_multi_window = false;

        for spec in PROFILES {
            let a = sram.persistent(spec.a_alloc_bytes() as u64, 128).unwrap();
            let bank = hbm
                .persistent((BANK_EXPERTS as usize * SHAPE.stride()) as u64, 4096)
                .unwrap();
            let source_buf = hbm.persistent(256, 128).unwrap();
            let routes = routes_arena
                .persistent(spec.routes_alloc_bytes() as u64, 4096)
                .unwrap();
            let aux_routes = hbm.persistent(spec.aux_alloc_bytes() as u64, 4096).unwrap();
            let stock = sram
                .persistent(spec.stock_alloc_bytes() as u64, 128)
                .unwrap();
            let out = sram.persistent(spec.out_alloc_bytes() as u64, 128).unwrap();

            let buffers = [
                identity, tail_dst, a, bank, source_buf, routes, aux_routes, stock, out,
            ];
            let mut nodes = Vec::new();
            let mut stock_idx = 0usize;
            let mut aux_idx = 0usize;
            let launch_slice = |parent: Span, target: Span, delta: u32| -> Operation {
                let (output, offset) = SLICE.descriptor(parent, target).unwrap();
                Operation::Tpc(
                    auth.launch(
                        &[source_buf, parent, code],
                        code,
                        &[Tensor::dense(source_buf, &[64]).unwrap(), output],
                        &[offset, delta, ROUTE_MASK],
                        POINT,
                        Cache::Prefetch,
                    )
                    .unwrap(),
                )
            };

            for stage in 0..spec.stages {
                let input = if stage == 0 {
                    a
                } else {
                    let prev_t = spec.last_train_idx();
                    out.subspan(
                        spec.train_out_offset(stage - 1, prev_t) as u64,
                        spec.train_body_bytes(prev_t) as u64,
                    )
                    .unwrap()
                };
                for _ in 0..spec.prefix(stage) {
                    let dst = stock
                        .subspan((GUARD + stock_idx * 256) as u64, 256)
                        .unwrap();
                    stock_idx += 1;
                    nodes.push(Node {
                        op: Operation::Fp32(
                            Fp32Gemm::new(
                                1,
                                64,
                                64,
                                BLayout::Kn,
                                Bf16Matrix::new(input.address(), 128, 64),
                                Bf16Matrix::new(identity.address(), 8192, 64),
                                Fp32Matrix::new(dst.address(), 256, 64),
                            )
                            .unwrap(),
                        ),
                        after: nodes.len().checked_sub(1).into_iter().collect(),
                    });
                }
                for j in 0..spec.aux(stage) {
                    let dst = aux_routes
                        .subspan((GUARD + aux_idx * 128) as u64, 64)
                        .unwrap();
                    aux_idx += 1;
                    nodes.push(Node {
                        op: launch_slice(aux_routes, dst, spec.stage_delta(stage) + j as u32 + 1),
                        after: vec![nodes.len() - 1],
                    });
                }
                let route_dst = routes
                    .subspan(spec.stage_route_target(stage) as u64, 64)
                    .unwrap();
                let writer = nodes.len();
                nodes.push(Node {
                    op: launch_slice(routes, route_dst, spec.stage_delta(stage)),
                    after: vec![writer - 1],
                });
                for (t, &slots) in spec.slot_splits.iter().enumerate() {
                    let slot_off = spec.train_slot_offset(t);
                    let train = CompactTrain::new(
                        SHAPE.k,
                        SHAPE.n,
                        spec.max_rows,
                        slots,
                        &[(slots, SHAPE.input)],
                        a.subspan(0, spec.train_a_bytes(t) as u64).unwrap(),
                        bank,
                        BANK_EXPERTS,
                        SHAPE.stride() as u32,
                        out.subspan(
                            spec.train_out_offset(stage, t) as u64,
                            spec.train_body_bytes(t) as u64,
                        )
                        .unwrap(),
                        route_dst
                            .subspan((slot_off * 4) as u64, (slots * 4) as u64)
                            .unwrap(),
                    )
                    .unwrap();
                    nodes.push(Node {
                        op: Operation::CompactMme(train),
                        after: (writer..nodes.len()).collect(),
                    });
                }
            }

            let pages = Dag::page_count(&nodes).unwrap();
            let cmd = shared.persistent((pages * 4096) as u64, 4096).unwrap();
            let table_span = tables_arena.persistent(4096, 4096).unwrap();
            let dag = Dag::new_with_capabilities(
                &nodes,
                &buffers,
                cmd,
                &[KernelBinding::from_authenticated(code, &auth)],
                &pool,
                None,
                Signaling::Fused {
                    table: Some(table_span),
                    depth: 128,
                    policy: Fusion::RoutedSync,
                },
            )
            .unwrap();

            let plan = dag.compact_plan().unwrap();
            assert!(
                !plan.resets_wd_seq,
                "profile {} must be multi-dispatch",
                spec.name
            );
            assert_eq!(plan.cfg.table_entries, spec.expected_records());
            assert_eq!(plan.total_mme_wds, spec.total_mme_wds());
            assert_eq!(plan.compact_wds, spec.routed_wds());
            assert_eq!(plan.passthrough_wds, spec.stock_wds());
            assert!(router_offsets.insert(plan.cfg.router_hbm_off));
            assert_eq!(
                (plan.cfg.router_hbm_off as usize - (routes.address() as usize & 0x0fff_ffff)) / 4,
                spec.route_origin_bytes() / 4
            );

            // Independently decode and validate every serialized run record.
            let runs: Vec<G2cfMmeCompactRun> = plan
                .table_bytes
                .chunks_exact(COMPACT_RUN_BYTES)
                .map(|c| G2cfMmeCompactRun::from_le_bytes(c).unwrap())
                .collect();
            validate_compact_runs(&runs, plan.total_mme_wds).unwrap();
            assert_eq!(runs.len(), spec.expected_records() as usize);
            let mut cursor = 0u32;
            let mut run_idx = 0usize;
            for stage in 0..spec.stages {
                let p_run = runs[run_idx];
                run_idx += 1;
                cursor += spec.prefix(stage) as u32;
                assert_eq!(p_run.flags, COMPACT_PASSTHROUGH);
                assert_eq!(p_run.end, cursor);
                for &slots in spec.slot_splits {
                    let c_run = runs[run_idx];
                    run_idx += 1;
                    cursor += slots;
                    assert_eq!(c_run.flags, 0);
                    assert_eq!(c_run.end, cursor);
                    assert_eq!(c_run.max_rows, spec.max_rows);
                    assert_eq!(c_run.count, BANK_EXPERTS);
                    assert_eq!(c_run.b, [bank.address(); 2]);
                }
            }
            assert_eq!(run_idx, runs.len());
            assert_eq!(cursor, spec.total_mme_wds());

            let win_count = dag.windows.len().max(1);
            saw_single_window |= win_count == 1;
            saw_multi_window |= win_count >= 2;
            total_records += plan.cfg.table_entries;

            // Lower the matching mid-run stock tail DAG as well.
            let last_t = spec.last_train_idx();
            let tail_in = out
                .subspan(
                    spec.train_out_offset(spec.stages - 1, last_t) as u64,
                    spec.train_body_bytes(last_t) as u64,
                )
                .unwrap();
            let tail_nodes = [Node {
                op: Operation::Fp32(
                    Fp32Gemm::new(
                        1,
                        64,
                        64,
                        BLayout::Kn,
                        Bf16Matrix::new(tail_in.address(), 128, 64),
                        Bf16Matrix::new(identity.address(), 8192, 64),
                        Fp32Matrix::new(tail_dst.address() + GUARD as u64, 256, 64),
                    )
                    .unwrap(),
                ),
                after: vec![],
            }];
            let tail_pages = Dag::page_count(&tail_nodes).unwrap();
            let tail_cmd = shared.persistent((tail_pages * 4096) as u64, 4096).unwrap();
            let tail_dag = Dag::new(&tail_nodes, &buffers, tail_cmd, &[], &pool).unwrap();
            assert!(!tail_dag.uses_compact_mme());
            assert_eq!(tail_dag.stock_mme_wds(), 1);
            assert_eq!(tail_dag.increments(), 2);
            assert!(tail_dag.windows.is_empty());
        }

        assert!(total_records <= MAX_DCCM_RUN_RECORDS);
        assert!(
            saw_single_window,
            "expected at least one single-window profile"
        );
        assert!(
            saw_multi_window,
            "expected at least one multi-window profile"
        );
    }

    #[test]
    fn reference_outputs_heights_skips_guards_and_bank_uniqueness() {
        let datasets: Vec<ExactDataset> = PROFILES
            .iter()
            .map(|s| rotated_dataset(s.bank_col_shift))
            .collect();

        // Identical input and route slot across all 5 rotated weight banks must
        // yield 5 pairwise-distinct BF16 outputs so stale-profile selection
        // can never alias. Also independently recompute a BF16 dot product
        // directly from `a_rows` and rotated `b_base` bytes.
        let bf16_to_f32 = |bytes: &[u8]| f32::from_le_bytes([0, 0, bytes[0], bytes[1]]);
        let probe_route = [G2cfMmeCompactSlot {
            expert_id: 3,
            m_rows: 1,
        }];
        let mut distinct_outputs = BTreeSet::new();
        for ds in &datasets {
            let out = ds.expected_c(SHAPE, 1, &[(1, SHAPE.input)], &probe_route);
            let k = SHAPE.k as usize;
            let n = SHAPE.n as usize;
            let shift = (probe_route[0].expert_id as usize * 4) % n;
            for col in [0usize, 17, 511, n - 1] {
                let mut acc = 0.0f32;
                let b_col = (col + shift) % n;
                for kk in 0..k {
                    let a_val = bf16_to_f32(&ds.a_rows[kk * 2..kk * 2 + 2]);
                    let b_off = (kk * n + b_col) * 2;
                    let b_val = bf16_to_f32(&ds.b_base[b_off..b_off + 2]);
                    acc += a_val * b_val;
                }
                assert_eq!(bf16_to_f32(&out[col * 2..col * 2 + 2]), acc);
            }
            assert!(distinct_outputs.insert(out));
        }

        // Verify per-profile dynamic heights, skips, anchor safety, poison
        // preservation, and 4 KiB guards.
        for (p_idx, (&spec, ds)) in PROFILES.iter().zip(&datasets).enumerate() {
            let src = profile_source(spec, p_idx, 5);
            let active = &src[..SLOTS_PER_STAGE as usize];
            let (patched, skipped, passthrough) = expected_mme_counts(spec, &src);
            assert!(
                skipped > 0,
                "profile {} must exercise zero-row skips",
                spec.name
            );
            assert!(patched > 0);
            assert_eq!(patched + skipped + passthrough, spec.total_mme_wds());
            assert!(
                active[spec.last_train_slot_start()].m_rows >= 1,
                "anchor slot for {} must remain active",
                spec.name
            );
            let heights_seen: BTreeSet<u16> = active
                .iter()
                .filter(|s| s.m_rows != 0)
                .map(|s| s.m_rows)
                .collect();
            for h in 1..=spec.max_rows as u16 {
                assert!(
                    heights_seen.contains(&h),
                    "profile {} missing height {h} in {heights_seen:?}",
                    spec.name
                );
            }

            let exp = expected_profile_outputs(spec, ds, &src);
            // Leading and trailing 4 KiB guards in routes, aux, stock, and every train output.
            assert!(exp.routes[..GUARD].iter().all(|&b| b == POISON));
            assert!(
                exp.routes[spec.route_end_bytes()..]
                    .iter()
                    .all(|&b| b == POISON)
            );
            assert!(exp.aux[..GUARD].iter().all(|&b| b == POISON));
            assert!(
                exp.aux[exp.aux.len() - GUARD..]
                    .iter()
                    .all(|&b| b == POISON)
            );
            assert!(exp.stock[..GUARD].iter().all(|&b| b == POISON));
            assert!(
                exp.stock[exp.stock.len() - GUARD..]
                    .iter()
                    .all(|&b| b == POISON)
            );

            // Check train output guards and unused-row / skipped-slot poison.
            let stage0_routes = transform_routes(active, spec.stage_delta(0), ROUTE_MASK);
            for (t, &slots) in spec.slot_splits.iter().enumerate() {
                let body_off = spec.train_out_offset(0, t);
                let body_len = spec.train_body_bytes(t);
                assert!(
                    exp.out[body_off - GUARD..body_off]
                        .iter()
                        .all(|&b| b == POISON)
                );
                assert!(
                    exp.out[body_off + body_len..body_off + body_len + GUARD]
                        .iter()
                        .all(|&b| b == POISON)
                );
                let slot_base = spec.train_slot_offset(t);
                for local_slot in 0..slots as usize {
                    let route = stage0_routes[slot_base + local_slot];
                    for r in 0..spec.max_rows as usize {
                        let row_off =
                            body_off + (local_slot * spec.max_rows as usize + r) * ROW_BYTES;
                        let row_slice = &exp.out[row_off..row_off + ROW_BYTES];
                        if r < route.m_rows as usize {
                            assert!(row_slice.iter().any(|&b| b != POISON));
                        } else {
                            assert!(row_slice.iter().all(|&b| b == POISON));
                        }
                    }
                }
            }

            // Tail output preserves both 4 KiB guards and encodes exact FP32.
            let tail = expected_tail_bytes(&exp.final_row, 2 * GUARD + 256);
            assert!(tail[..GUARD].iter().all(|&b| b == POISON));
            assert!(tail[GUARD + 256..].iter().all(|&b| b == POISON));
            assert!(
                tail[GUARD..GUARD + 256]
                    .chunks_exact(4)
                    .all(|w| w[0] == 0 && w[1] == 0)
            );
        }
    }

    #[test]
    fn sequence_schedule_switch_counts_and_latin_square_balance() {
        // Every sequence covers all 5 profiles, a mid-run stock tail, immediate
        // post-stock reselect, and a consecutive same-profile repeat.
        for idx in 0..PROFILE_COUNT {
            let seq = sequence_plan(idx);
            assert!(matches!(seq[0], SeqItem::Compact(_)));
            let tail_pos = seq
                .iter()
                .position(|x| matches!(x, SeqItem::StockTail(_)))
                .unwrap();
            assert!(tail_pos > 0 && tail_pos + 1 < SEQ_LEN);
            let SeqItem::StockTail(tail_p) = seq[tail_pos] else {
                unreachable!()
            };
            assert_eq!(seq[tail_pos - 1], SeqItem::Compact(tail_p));
            assert_eq!(seq[tail_pos + 1], SeqItem::Compact(tail_p));
            assert_eq!(seq[SEQ_LEN - 2], seq[SEQ_LEN - 1]);
            let distinct_profiles: BTreeSet<usize> = seq
                .iter()
                .filter_map(|x| match *x {
                    SeqItem::Compact(p) => Some(p),
                    SeqItem::StockTail(_) => None,
                })
                .collect();
            assert_eq!(distinct_profiles.len(), PROFILE_COUNT);
        }

        // Both smoke and full modes measure >= 64 switches per arm.
        const {
            assert!(TIMED_STEPS_SMOKE as usize * SEQ_LEN >= 64);
            assert!(TIMED_STEPS_SMOKE as usize * (SEQ_LEN - 1) >= 64);
            assert!(TIMED_STEPS_FULL as usize * SEQ_LEN >= 64);
            assert!(TIMED_STEPS_FULL as usize * (SEQ_LEN - 1) >= 64);
        }

        // Both forward and reversed Latin squares balance every arm across all
        // positions separately for plain steps and profiled steps.
        for reverse in [false, true] {
            for timed in [TIMED_STEPS_SMOKE, TIMED_STEPS_FULL] {
                let mut plain_pos = [[0usize; 3]; 3];
                let mut prof_pos = [[0usize; 3]; 3];
                for step in WARM_STEPS..WARM_STEPS + timed {
                    let ord = arm_order(step as usize, reverse);
                    let table = if step % 2 == 1 {
                        &mut prof_pos
                    } else {
                        &mut plain_pos
                    };
                    for (pos, arm) in ord.into_iter().enumerate() {
                        table[arm][pos] += 1;
                    }
                }
                let expected = (timed as usize) / 6;
                assert_eq!(plain_pos, [[expected; 3]; 3]);
                assert_eq!(prof_pos, [[expected; 3]; 3]);
            }
            assert_ne!(arm_order(0, false), arm_order(0, true));
        }

        // Entry reset expectations across all three arms and u32 wrap.
        let w = PROFILES[0].total_mme_wds();
        assert!(expect_entry_reset(1, w, ARMS[0].2));
        assert!(!expect_entry_reset(1, w, ARMS[1].2));
        assert!(!expect_entry_reset(1, w, ARMS[2].2));
        assert!(!expect_entry_reset(w, w, ARMS[0].2));
        for (_, _, policy) in ARMS {
            assert!(expect_entry_reset(u32::MAX - w + 1, w, policy));
        }
    }
}
