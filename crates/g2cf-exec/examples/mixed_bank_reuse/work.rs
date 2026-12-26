// SPDX-License-Identifier: MIT OR Apache-2.0
//! Generic workload builder, deterministic per-round data generator, address
//! validator, and offline verification for `mixed_bank_reuse`.

use g2cf_exec::{
    arena::{Arena, SRAM_BYTES, Span},
    kernel::Kernel,
    packets::{
        SyncPool,
        dag::{CompactOwner, CompactTrain, Dag, Node, Operation},
    },
    tpc::{
        Cache, IndexSpace, KERNEL_BYTES, Launch, Tensor,
        native::quant::{Operation as Quant, Plan},
    },
};
use g2cf_mme_desc::{BLayout, Input};
use g2cf_proto::{
    mem_map::SRAM_BASE_ADDR,
    mme_indirect::{
        CAP_ALL, CAP_COMPACT_EARLY_END, CAP_COMPACT_PITCHES, CAP_COMPACT_ROWS_128,
        CAP_COMPACT_SRAM_B, COMPACT_MAX_RUNS, COMPACT_SLOT_BYTES, is_valid_user_hbm_va,
    },
};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// 4 KiB poison guard placed before and after every writable output and SRAM bank.
pub const PAD: u64 = 4096;
/// Lower bound excluding the first 128 MiB of device memory space.
const LOW_MEM_GUARD: u64 = 128 << 20;
const MAX_TIME_LIMIT_SECS: u64 = 60;
const SRAM_B_CAPS: u32 = CAP_ALL
    | CAP_COMPACT_SRAM_B
    | CAP_COMPACT_PITCHES
    | CAP_COMPACT_EARLY_END
    | CAP_COMPACT_ROWS_128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Offline,
    Preflight,
    Check,
    Time,
}

#[derive(Clone, Debug)]
pub struct Cli {
    pub mode: Mode,
    pub rounds: usize,
    pub trains_per_round: usize,
    pub slots: u32,
    pub rows: u32,
    pub k: u32,
    pub n: u32,
    pub count: u32,
    pub seed: u64,
    pub warmups: usize,
    pub iters: usize,
    pub time_limit_secs: u64,
    pub reports: bool,
    pub profiles: bool,
}

impl Default for Cli {
    fn default() -> Self {
        Self {
            mode: Mode::Offline,
            rounds: 10,
            trains_per_round: 1,
            slots: 4,
            rows: 4,
            k: 512,
            n: 1024,
            count: 2,
            seed: 0x5eed_a110_c0de_0176,
            warmups: 2,
            iters: 16,
            time_limit_secs: 45,
            reports: false,
            profiles: false,
        }
    }
}

pub fn print_usage() {
    eprintln!(
        "\
Usage: mixed_bank_reuse [offline | preflight | check | time] [OPTIONS]

Modes:
  offline              Build and validate all three forms offline (default; no device)
  preflight            Verify compact-sram-b image and SCAL override without opening device
  check                Live exact byte comparison of all three forms against write-once HBM
  time                 Live check plus counterbalanced timing in both orders (separate, hbm, sram-reuse)

Options:
  --rounds <N>            Number of alternating rounds (default: 10, range: 2..=128)
  --trains-per-round <T>  Compact trains per round (default: 1, range: 1..=8)
  --slots <S>             Route slots per Compact train (default: 4, range: 1..=64)
  --rows <R>              Max rows per slot (default: 4, range: 1..=128)
  --k <K>                 Inner dimension K (default: 512, multiple of 64, 64..=8192)
  --n <N>                 Output columns N (default: 1024, 64..=4096, (K*N) % 512 == 0)
  --count <C>             Matrices per unpacked bank (default: 2, range: 1..=64)
  --seed <U64>            Deterministic PRNG seed (default: 0x5eeda110c0de0176; hex 0x.. ok)
  --warmups <W>           Warm-up pairs before timing (default: 2, range: 0..=32)
  --iters <I>             Timed pairs (each pair runs forward and reverse; default: 16, 1..=256)
  --time-limit-secs <S>   Self-enforced wall-clock limit in seconds (default: 45, range: 5..=60)
  --reports               Enable G2R1 completion reports on the Compact session
  --profiles              Enable G2P1 retained profiles (requires --rounds <= 6; implies --reports)
  -h, --help              Show this help text"
    );
}

fn parse_u64(s: &str) -> std::result::Result<u64, String> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map_err(|_| format!("invalid hex integer: {s}"))
    } else {
        s.parse::<u64>()
            .map_err(|_| format!("invalid integer: {s}"))
    }
}

impl Cli {
    pub fn parse(args: &[String]) -> std::result::Result<Option<Self>, String> {
        let mut cfg = Self::default();
        let mut i = 0usize;
        if let Some(first) = args.first().map(String::as_str) {
            match first {
                "-h" | "--help" => return Ok(None),
                "offline" => {
                    cfg.mode = Mode::Offline;
                    i = 1;
                }
                "preflight" => {
                    cfg.mode = Mode::Preflight;
                    i = 1;
                }
                "check" => {
                    cfg.mode = Mode::Check;
                    i = 1;
                }
                "time" => {
                    cfg.mode = Mode::Time;
                    i = 1;
                }
                s if s.starts_with('-') => {}
                other => return Err(format!("unknown mode '{other}'")),
            }
        }
        while i < args.len() {
            let flag = args[i].as_str();
            let next = |idx: &mut usize, name: &str| -> std::result::Result<&str, String> {
                *idx += 1;
                args.get(*idx)
                    .map(String::as_str)
                    .ok_or_else(|| format!("missing value for {name}"))
            };
            match flag {
                "-h" | "--help" => return Ok(None),
                "--rounds" => cfg.rounds = parse_u64(next(&mut i, flag)?)? as usize,
                "--trains-per-round" => {
                    cfg.trains_per_round = parse_u64(next(&mut i, flag)?)? as usize
                }
                "--slots" => cfg.slots = parse_u64(next(&mut i, flag)?)? as u32,
                "--rows" => cfg.rows = parse_u64(next(&mut i, flag)?)? as u32,
                "--k" => cfg.k = parse_u64(next(&mut i, flag)?)? as u32,
                "--n" => cfg.n = parse_u64(next(&mut i, flag)?)? as u32,
                "--count" => cfg.count = parse_u64(next(&mut i, flag)?)? as u32,
                "--seed" => cfg.seed = parse_u64(next(&mut i, flag)?)?,
                "--warmups" => cfg.warmups = parse_u64(next(&mut i, flag)?)? as usize,
                "--iters" => cfg.iters = parse_u64(next(&mut i, flag)?)? as usize,
                "--time-limit-secs" => cfg.time_limit_secs = parse_u64(next(&mut i, flag)?)?,
                "--reports" => cfg.reports = true,
                "--profiles" => {
                    cfg.profiles = true;
                    cfg.reports = true;
                }
                other => return Err(format!("unknown option '{other}'")),
            }
            i += 1;
        }
        cfg.validate()?;
        Ok(Some(cfg))
    }

    pub fn validate(&self) -> std::result::Result<(), String> {
        if !(2..=128).contains(&self.rounds) {
            return Err(format!("--rounds {} out of range 2..=128", self.rounds));
        }
        if !(1..=8).contains(&self.trains_per_round) {
            return Err(format!(
                "--trains-per-round {} out of range 1..=8",
                self.trains_per_round
            ));
        }
        if !(1..=64).contains(&self.slots) {
            return Err(format!("--slots {} out of range 1..=64", self.slots));
        }
        if !(1..=128).contains(&self.rows) {
            return Err(format!("--rows {} out of range 1..=128", self.rows));
        }
        if !(64..=8192).contains(&self.k) || !self.k.is_multiple_of(64) {
            return Err(format!("--k {} must be a multiple of 64 in 64..=8192", self.k));
        }
        if !(64..=4096).contains(&self.n) {
            return Err(format!("--n {} out of range 64..=4096", self.n));
        }
        if !(1..=64).contains(&self.count) {
            return Err(format!("--count {} out of range 1..=64", self.count));
        }
        let matrix_elems = u64::from(self.k) * u64::from(self.n);
        if !matrix_elems.is_multiple_of(512) {
            return Err(format!(
                "K*N ({matrix_elems}) must be a multiple of 512 for the native U4->BF16 kernel"
            ));
        }
        let total_runs = self.rounds * self.trains_per_round;
        if total_runs > COMPACT_MAX_RUNS as usize {
            return Err(format!(
                "rounds * trains_per_round ({total_runs}) exceeds COMPACT_MAX_RUNS ({COMPACT_MAX_RUNS})"
            ));
        }
        if self.warmups > 32 {
            return Err(format!("--warmups {} exceeds 32", self.warmups));
        }
        if !(1..=256).contains(&self.iters) {
            return Err(format!("--iters {} out of range 1..=256", self.iters));
        }
        if !(5..=MAX_TIME_LIMIT_SECS).contains(&self.time_limit_secs) {
            return Err(format!(
                "--time-limit-secs {} out of range 5..={MAX_TIME_LIMIT_SECS}",
                self.time_limit_secs
            ));
        }
        if self.profiles && self.rounds + 2 > 8 {
            return Err(format!(
                "--profiles supports at most 8 retained tables (separate={} + hbm + sram-reuse = {}); use --rounds <= 6 or omit --profiles",
                self.rounds,
                self.rounds + 2
            ));
        }
        let bank_bytes = self.bank_bytes();
        let sram_need = 2 * (bank_bytes + 2 * PAD);
        if sram_need > SRAM_BYTES {
            return Err(format!(
                "two guarded SRAM banks need {sram_need} B, exceeding SRAM_BYTES ({SRAM_BYTES} B)"
            ));
        }
        self.unpack_plan()
            .map_err(|e| format!("invalid TPC unpack plan: {e}"))?;
        Ok(())
    }

    pub fn matrix_bytes(&self) -> u64 {
        u64::from(self.k) * u64::from(self.n) * 2
    }

    pub fn bank_bytes(&self) -> u64 {
        u64::from(self.count) * self.matrix_bytes()
    }

    pub fn tpc_rows(&self) -> u32 {
        (self.bank_bytes() / (512 * 2)) as u32
    }

    pub fn box_rows(&self) -> Result<u32> {
        let rows = self.tpc_rows();
        let base = rows.div_ceil(24);
        [8u32, 4, 2, 1]
            .into_iter()
            .find_map(|u| {
                let b = base.next_multiple_of(u);
                (rows.is_multiple_of(u) && b <= rows && rows.div_ceil(b) <= 24).then_some(b)
            })
            .ok_or_else(|| "cannot select TPC box_rows for geometry".into())
    }

    pub fn unpack_plan(&self) -> Result<Plan> {
        let rows = self.tpc_rows();
        let box_rows = self.box_rows()?;
        Ok(Plan::packed_weights(Quant::U4Bf16, rows, box_rows)?)
    }

    pub fn source_bytes(&self) -> u64 {
        u64::from(self.tpc_rows()) * 256
    }

    pub fn scale_bytes(&self) -> u64 {
        u64::from(self.tpc_rows()) * 8
    }

    pub fn a_bytes(&self) -> u64 {
        u64::from(self.slots) * u64::from(self.rows) * u64::from(self.k) * 2
    }

    pub fn c_bytes(&self) -> u64 {
        u64::from(self.slots) * u64::from(self.rows) * u64::from(self.n) * 2
    }

    pub fn round_wds(&self) -> u32 {
        self.trains_per_round as u32 * self.slots
    }

    pub fn total_wds(&self) -> u32 {
        self.rounds as u32 * self.round_wds()
    }

    pub fn route_bytes(&self) -> u64 {
        (u64::from(self.total_wds()) * COMPACT_SLOT_BYTES as u64).next_multiple_of(PAD)
    }
}

/// Fail-closed check ensuring no address touches the first 128 MiB of card
/// memory or protected register space, and lies strictly in user HBM or SRAM.
pub fn validate_device_span(span: Span, label: &str) -> Result<()> {
    let start = span.address();
    let bytes = span.bytes();
    let end = start
        .checked_add(bytes)
        .filter(|_| bytes > 0)
        .ok_or_else(|| format!("{label}: empty or wrapping span"))?;
    if start < LOW_MEM_GUARD {
        return Err(format!("{label}: address {start:#x} inside protected low 128 MiB").into());
    }
    let sram_end = SRAM_BASE_ADDR + SRAM_BYTES;
    let in_sram = start >= SRAM_BASE_ADDR && end <= sram_end;
    let in_hbm = is_valid_user_hbm_va(start) && is_valid_user_hbm_va(end - 1);
    if !in_sram && !in_hbm {
        return Err(format!("{label}: span [{start:#x}, {end:#x}) outside user HBM/SRAM").into());
    }
    Ok(())
}

/// SplitMix64 deterministic PRNG so every round gets a distinct pattern.
fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn bf16_bits(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

/// Round-specific packed U4 weights, BF16 scales, BF16 A activations, and
/// per-train route words. Every round uses a different seed mix so stale SRAM
/// bank contents always produce distinct output bits.
pub struct RoundData {
    pub source: Vec<u8>,
    pub scales: Vec<u8>,
    pub a: Vec<Vec<u8>>,
    pub routes: Vec<u32>,
    pub expected_patched: u32,
    pub expected_skipped: u32,
}

impl RoundData {
    pub fn generate(cfg: &Cli, round: usize) -> Self {
        let round_key = mix64(cfg.seed ^ ((round as u64 + 1).wrapping_mul(0xd1b5_4a32_d192_ed03)));
        let rows = cfg.tpc_rows() as usize;
        let mut source = vec![0u8; rows * 256];
        let mut scales = vec![0u8; rows * 8];

        // Distinct non-zero small positive/negative scales and nibbles per round.
        for r in 0..rows {
            let row_key = mix64(round_key ^ (r as u64));
            for g in 0..4usize {
                let h = mix64(row_key ^ ((g as u64) << 32));
                let mag = 1.0f32 + ((h & 3) as f32) * 0.25;
                let sign = if (h >> 2) & 1 == 0 { 1.0f32 } else { -1.0f32 };
                // Round parity flips scale magnitudes so bank reuse errors stand out.
                let s = sign * (mag + ((round as u32 % 5) as f32) * 0.125);
                let off = 2 * (4 * r + g);
                scales[off..off + 2].copy_from_slice(&bf16_bits(s).to_le_bytes());
            }
            for byte_i in 0..256usize {
                let h = mix64(row_key ^ ((byte_i as u64).wrapping_mul(0x94d0_49bb_1331_11eb)));
                // Non-zero nibbles in 1..=15 so every nibble contributes to dot products.
                let lo = 1 + ((h & 0xf) % 15) as u8;
                let hi = 1 + (((h >> 4) & 0xf) % 15) as u8;
                source[r * 256 + byte_i] = lo | (hi << 4);
            }
        }

        let mut a = Vec::with_capacity(cfg.trains_per_round);
        let a_elems = (cfg.a_bytes() / 2) as usize;
        for t in 0..cfg.trains_per_round {
            let t_key = mix64(round_key ^ ((t as u64 + 1) << 40));
            let mut buf = Vec::with_capacity(a_elems * 2);
            for i in 0..a_elems {
                let h = mix64(t_key ^ (i as u64));
                // Finite BF16 values with varied exponents and fraction bits.
                let exp = 123u16 + ((h >> 16) % 7) as u16;
                let sign = ((h >> 15) & 1) as u16;
                let frac = (h & 0x7f) as u16;
                let bits = (sign << 15) | (exp << 7) | frac;
                buf.extend_from_slice(&bits.to_le_bytes());
            }
            a.push(buf);
        }

        let mut routes = Vec::with_capacity(cfg.round_wds() as usize);
        let mut expected_patched = 0u32;
        let mut expected_skipped = 0u32;
        for t in 0..cfg.trains_per_round {
            for s in 0..cfg.slots {
                let h = mix64(round_key ^ (((t as u64) << 16) | u64::from(s)));
                // Include full, partial, and occasional empty (NULL_DESC) slots,
                // guaranteeing at least one active slot per train.
                let live_rows = if s == 0 {
                    cfg.rows
                } else {
                    match h % 5 {
                        0 => 0,
                        1 => (cfg.rows / 2).max(1),
                        2 => 1,
                        _ => cfg.rows,
                    }
                };
                if live_rows == 0 {
                    routes.push(0);
                    expected_skipped += 1;
                } else {
                    let expert = ((h >> 8) as u32) % cfg.count;
                    routes.push((live_rows << 16) | expert);
                    expected_patched += 1;
                }
            }
        }

        Self {
            source,
            scales,
            a,
            routes,
            expected_patched,
            expected_skipped,
        }
    }
}

/// Poison pattern filled into outputs and SRAM banks before each form so
/// unwritten bytes or stale bank bytes are always detected.
pub fn poison_bytes(len: u64, tag: u64) -> Vec<u8> {
    let words = (len as usize).div_ceil(4);
    let mut out = Vec::with_capacity(words * 4);
    for i in 0..words {
        let w = mix64(tag ^ (i as u64)) as u32;
        out.extend_from_slice(&w.to_le_bytes());
    }
    out.truncate(len as usize);
    out
}

/// Offsets inside the single contiguous HBM data allocation for all inputs,
/// write-once HBM unpack banks, and guarded outputs.
#[derive(Clone)]
pub struct Layout {
    pub hbm_total: u64,
    pub sram_total: u64,
    pub source_off: Vec<u64>,
    pub scale_off: Vec<u64>,
    pub a_off: Vec<Vec<u64>>,
    pub hbm_bank_off: Vec<u64>,
    pub out_off: Vec<Vec<u64>>,
    pub sram_bank_off: [u64; 2],
}

impl Layout {
    pub fn compute(cfg: &Cli) -> Result<Self> {
        let mut next = 0u64;
        let mut take = |bytes: u64, guarded: bool| -> Result<u64> {
            let start = if guarded { next + PAD } else { next };
            let end = start
                .checked_add(bytes)
                .and_then(|e| if guarded { e.checked_add(PAD) } else { Some(e) })
                .ok_or("HBM layout overflow")?;
            next = end.next_multiple_of(PAD);
            Ok(start)
        };

        let mut source_off = Vec::with_capacity(cfg.rounds);
        let mut scale_off = Vec::with_capacity(cfg.rounds);
        let mut a_off = Vec::with_capacity(cfg.rounds);
        let mut hbm_bank_off = Vec::with_capacity(cfg.rounds);
        let mut out_off = Vec::with_capacity(cfg.rounds);

        for _ in 0..cfg.rounds {
            source_off.push(take(cfg.source_bytes(), false)?);
            scale_off.push(take(cfg.scale_bytes(), false)?);
            let mut round_a = Vec::with_capacity(cfg.trains_per_round);
            for _ in 0..cfg.trains_per_round {
                round_a.push(take(cfg.a_bytes(), false)?);
            }
            a_off.push(round_a);
            hbm_bank_off.push(take(cfg.bank_bytes(), true)?);
            let mut round_out = Vec::with_capacity(cfg.trains_per_round);
            for _ in 0..cfg.trains_per_round {
                round_out.push(take(cfg.c_bytes(), true)?);
            }
            out_off.push(round_out);
        }

        let bank_stride = (cfg.bank_bytes() + 2 * PAD).next_multiple_of(PAD);
        let sram_bank_off = [PAD, bank_stride + PAD];
        let sram_total = (2 * bank_stride).next_multiple_of(PAD);
        if sram_total > SRAM_BYTES {
            return Err(format!("SRAM layout {sram_total} B exceeds {SRAM_BYTES} B").into());
        }

        Ok(Self {
            hbm_total: next.next_multiple_of(PAD),
            sram_total,
            source_off,
            scale_off,
            a_off,
            hbm_bank_off,
            out_off,
            sram_bank_off,
        })
    }

    pub fn sram_banks(&self, cfg: &Cli, sram: Span) -> Result<[Span; 2]> {
        Ok([
            sram.subspan(self.sram_bank_off[0], cfg.bank_bytes())?,
            sram.subspan(self.sram_bank_off[1], cfg.bank_bytes())?,
        ])
    }

    pub fn guarded_output(&self, cfg: &Cli, round: usize, train: usize) -> (u64, u64) {
        (self.out_off[round][train] - PAD, cfg.c_bytes() + 2 * PAD)
    }
}

pub fn unpack_tensors(cfg: &Cli, src: Span, scales: Span, dst: Span) -> Result<[Tensor; 3]> {
    let rows = cfg.tpc_rows();
    Ok([
        Tensor::dense(src, &[256, rows])?,
        Tensor::dense(scales, &[4, rows])?,
        Tensor::dense(dst, &[512, rows])?,
    ])
}

pub fn unpack_space(cfg: &Cli) -> Result<IndexSpace> {
    Ok(IndexSpace {
        base: [0; 5],
        grid: [1, cfg.tpc_rows(), 1, 1, 1],
        box_size: [1, cfg.box_rows()?, 1, 1, 1],
        first_tpc: 0,
    })
}

fn compact_train_for(
    cfg: &Cli,
    a: Span,
    b: Span,
    c: Span,
    routes: Span,
) -> Result<Operation> {
    let train = CompactTrain::with_layout(
        cfg.k,
        cfg.n,
        cfg.rows,
        cfg.slots,
        &[(cfg.slots, Input::Bf16)],
        a,
        b,
        cfg.count,
        cfg.matrix_bytes() as u32,
        c,
        routes,
        BLayout::Kn,
        [cfg.k, cfg.n, cfg.n],
    )?;
    Ok(Operation::CompactMme(train))
}

/// Build the nodes for **one** standalone round (Form 1: `separate`).
pub fn build_round_nodes(
    cfg: &Cli,
    layout: &Layout,
    hbm: Span,
    sram: Span,
    routes: Span,
    round: usize,
    mut launch: impl FnMut(&[Tensor], IndexSpace, Cache) -> Result<Launch>,
) -> Result<Vec<Node>> {
    let banks = layout.sram_banks(cfg, sram)?;
    let bank = banks[round % 2];
    let src = hbm.subspan(layout.source_off[round], cfg.source_bytes())?;
    let scales = hbm.subspan(layout.scale_off[round], cfg.scale_bytes())?;
    let tensors = unpack_tensors(cfg, src, scales, bank)?;
    let space = unpack_space(cfg)?;
    let mut nodes = Vec::with_capacity(1 + cfg.trains_per_round);
    nodes.push(Node {
        op: Operation::Tpc(launch(&tensors, space, Cache::Prefetch)?),
        after: vec![],
    });
    let base_wd = u64::from(round as u32 * cfg.round_wds());
    for t in 0..cfg.trains_per_round {
        let a = hbm.subspan(layout.a_off[round][t], cfg.a_bytes())?;
        let c = hbm.subspan(layout.out_off[round][t], cfg.c_bytes())?;
        let r_span = routes.subspan(
            (base_wd + u64::from(t as u32 * cfg.slots)) * COMPACT_SLOT_BYTES as u64,
            u64::from(cfg.slots) * COMPACT_SLOT_BYTES as u64,
        )?;
        nodes.push(Node {
            op: compact_train_for(cfg, a, bank, c, r_span)?,
            after: vec![0],
        });
    }
    Ok(nodes)
}

/// Build the single-program write-once HBM graph (Form 2: `hbm`).
pub fn build_hbm_program_nodes(
    cfg: &Cli,
    layout: &Layout,
    hbm: Span,
    routes: Span,
    mut launch: impl FnMut(&[Tensor], IndexSpace, Cache) -> Result<Launch>,
) -> Result<Vec<Node>> {
    let space = unpack_space(cfg)?;
    let mut nodes = Vec::with_capacity(cfg.rounds * (1 + cfg.trains_per_round));
    for r in 0..cfg.rounds {
        let src = hbm.subspan(layout.source_off[r], cfg.source_bytes())?;
        let scales = hbm.subspan(layout.scale_off[r], cfg.scale_bytes())?;
        let dst = hbm.subspan(layout.hbm_bank_off[r], cfg.bank_bytes())?;
        let tensors = unpack_tensors(cfg, src, scales, dst)?;
        let cache = if r == 0 {
            Cache::Prefetch
        } else {
            Cache::Resident
        };
        let producer = nodes.len();
        nodes.push(Node {
            op: Operation::Tpc(launch(&tensors, space, cache)?),
            after: vec![],
        });
        let base_wd = u64::from(r as u32 * cfg.round_wds());
        for t in 0..cfg.trains_per_round {
            let a = hbm.subspan(layout.a_off[r][t], cfg.a_bytes())?;
            let c = hbm.subspan(layout.out_off[r][t], cfg.c_bytes())?;
            let r_span = routes.subspan(
                (base_wd + u64::from(t as u32 * cfg.slots)) * COMPACT_SLOT_BYTES as u64,
                u64::from(cfg.slots) * COMPACT_SLOT_BYTES as u64,
            )?;
            nodes.push(Node {
                op: compact_train_for(cfg, a, dst, c, r_span)?,
                after: vec![producer],
            });
        }
    }
    Ok(nodes)
}

/// Build the single-program alternating two-SRAM-bank graph (Form 3: `sram-reuse`).
/// Every rewrite explicitly lists all Compact train readers of that bank from
/// round `r - 2` in `after`.
pub fn build_sram_reuse_program_nodes(
    cfg: &Cli,
    layout: &Layout,
    hbm: Span,
    sram: Span,
    routes: Span,
    mut launch: impl FnMut(&[Tensor], IndexSpace, Cache) -> Result<Launch>,
) -> Result<Vec<Node>> {
    let banks = layout.sram_banks(cfg, sram)?;
    let space = unpack_space(cfg)?;
    let mut nodes = Vec::with_capacity(cfg.rounds * (1 + cfg.trains_per_round));
    let mut bank_readers: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
    for r in 0..cfg.rounds {
        let b = r % 2;
        let bank = banks[b];
        let src = hbm.subspan(layout.source_off[r], cfg.source_bytes())?;
        let scales = hbm.subspan(layout.scale_off[r], cfg.scale_bytes())?;
        let tensors = unpack_tensors(cfg, src, scales, bank)?;
        let cache = if r == 0 {
            Cache::Prefetch
        } else {
            Cache::Resident
        };
        let war_edges = std::mem::take(&mut bank_readers[b]);
        nodes.push(Node {
            op: Operation::Tpc(launch(&tensors, space, cache)?),
            after: war_edges,
        });
        let base_wd = u64::from(r as u32 * cfg.round_wds());
        for t in 0..cfg.trains_per_round {
            let a = hbm.subspan(layout.a_off[r][t], cfg.a_bytes())?;
            let c = hbm.subspan(layout.out_off[r][t], cfg.c_bytes())?;
            let r_span = routes.subspan(
                (base_wd + u64::from(t as u32 * cfg.slots)) * COMPACT_SLOT_BYTES as u64,
                u64::from(cfg.slots) * COMPACT_SLOT_BYTES as u64,
            )?;
            let id = nodes.len();
            nodes.push(Node {
                op: compact_train_for(cfg, a, bank, c, r_span)?,
                after: vec![],
            });
            bank_readers[b].push(id);
        }
    }
    Ok(nodes)
}

/// Offline mode: validate layout, address guards, data generation, and compile
/// all three forms using placeholder HBM/SRAM spans (opens no device).
pub fn offline(cfg: &Cli) -> Result<()> {
    let layout = Layout::compute(cfg)?;
    let plan = cfg.unpack_plan()?;
    let text = plan.emit()?;
    let auth = plan.authenticate(Kernel::binary(&text)?)?;

    // Placeholder user HBM and SRAM arenas (strictly disjoint, outside low 128 MiB).
    let hbm_arena_bytes = (layout.hbm_total + cfg.route_bytes() + (2 << 20)).next_multiple_of(PAD);
    let mut hbm_arena = Arena::hbm(0x1001_6000_8000_0000, hbm_arena_bytes)?;
    let table_pool = hbm_arena.persistent(512 << 10, PAD)?;
    let routes = hbm_arena.persistent(cfg.route_bytes(), PAD)?;
    let code = hbm_arena.persistent(KERNEL_BYTES, KERNEL_BYTES)?;
    let hbm = hbm_arena.persistent(layout.hbm_total, PAD)?;
    let sram = Arena::sram(SRAM_BYTES)?.persistent(layout.sram_total, PAD)?;

    for (span, label) in [
        (table_pool, "table_pool"),
        (routes, "routes"),
        (code, "code"),
        (hbm, "hbm"),
        (sram, "sram"),
    ] {
        validate_device_span(span, label)?;
    }

    let banks = layout.sram_banks(cfg, sram)?;
    let buffers = [routes, hbm, sram];
    let owned = [routes, hbm, sram, code];
    let kernels = [(code, &auth)];
    let pool = SyncPool::new(0x1000_007f_fc50_0000, 512, 8, 640, 24)?;
    let owner = CompactOwner {
        table: table_pool,
        depth: 128,
        caps: SRAM_B_CAPS,
    };

    let make_launch = |t: &[Tensor], space: IndexSpace, cache: Cache| -> Result<Launch> {
        Ok(auth.launch(&owned, code, t, &[], space, cache)?)
    };

    // 1. Separate write-once round programs.
    let mut sep_pages = 0usize;
    let mut sep_credits = 0u32;
    for r in 0..cfg.rounds {
        let nodes = build_round_nodes(cfg, &layout, hbm, sram, routes, r, make_launch)?;
        let bound = Dag::command_pages_upper_bound(&nodes)? as u64;
        let cmds = Arena::hbm(0x1001_6000_5000_0000, bound * PAD)?.backing();
        let dag = Dag::new_tiled_mixed_routed(&nodes, &buffers, cmds, &kernels, &pool, owner)?;
        sep_pages += dag.command_pages();
        sep_credits += dag.increments();
    }

    // 2. Single write-once HBM program.
    let hbm_nodes = build_hbm_program_nodes(cfg, &layout, hbm, routes, make_launch)?;
    let hbm_bound = Dag::command_pages_upper_bound(&hbm_nodes)? as u64;
    let hbm_cmds = Arena::hbm(0x1001_6000_5000_0000, hbm_bound * PAD)?.backing();
    let hbm_dag =
        Dag::new_tiled_mixed_routed(&hbm_nodes, &buffers, hbm_cmds, &kernels, &pool, owner)?;

    // 3. Single alternating two-SRAM-bank program.
    let raw_reuse = build_sram_reuse_program_nodes(cfg, &layout, hbm, sram, routes, make_launch)?;
    let reuse_nodes = Dag::with_tiled_reuse(raw_reuse, &buffers, &banks)?;
    let reuse_bound = Dag::command_pages_upper_bound(&reuse_nodes)? as u64;
    let reuse_cmds = Arena::hbm(0x1001_6000_5000_0000, reuse_bound * PAD)?.backing();
    let reuse_dag = Dag::new_tiled_mixed_routed_reusing(
        &reuse_nodes,
        &buffers,
        &banks,
        reuse_cmds,
        &kernels,
        &pool,
        owner,
    )?;

    // Confirm write-once compilation rejects the reusing graph when `reuse` is omitted.
    if Dag::new_tiled_mixed_routed(&reuse_nodes, &buffers, reuse_cmds, &kernels, &pool, owner)
        .is_ok()
    {
        return Err("reusing graph unexpectedly compiled without reuse declaration".into());
    }

    // Verify per-round PRNG generates distinct patterns across rounds.
    let r0 = RoundData::generate(cfg, 0);
    let r2 = RoundData::generate(cfg, 2.min(cfg.rounds - 1));
    if r0.source == r2.source || r0.scales == r2.scales {
        return Err("round data patterns did not vary across rounds".into());
    }

    println!(
        "PASS offline rounds={} trains_per_round={} slots={} rows={} k={} n={} count={} kernel={}",
        cfg.rounds,
        cfg.trains_per_round,
        cfg.slots,
        cfg.rows,
        cfg.k,
        cfg.n,
        cfg.count,
        plan.name()
    );
    println!(
        "  separate:   programs={} total_pages={} total_credits={}",
        cfg.rounds, sep_pages, sep_credits
    );
    println!(
        "  hbm:        pages={} credits={} windows={:?} records={:?}",
        hbm_dag.command_pages(),
        hbm_dag.increments(),
        hbm_dag.window_increments(),
        hbm_dag.compact_records()
    );
    println!(
        "  sram-reuse: pages={} credits={} windows={:?} records={:?} sram_bank_bytes={}",
        reuse_dag.command_pages(),
        reuse_dag.increments(),
        reuse_dag.window_increments(),
        reuse_dag.compact_records(),
        cfg.bank_bytes()
    );
    Ok(())
}
