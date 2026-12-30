// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room Direct-SCAL V1 MME test (`MODE_INDEXED` and `MODE_ROUTED`).
//!
//! Exercises the frozen `G2CF_MME_INDIRECT_V1` ABI directly through
//! `libhl-thunk` and `libscal` with zero `libSynapse.so` or downstream engine
//! dependency. Every work descriptor emits a complete 736-byte MME descriptor
//! bound to `B_stock` with neutral `FP8_BIAS`, so redirected operands, biases,
//! passthrough entries, and `NULL_DESC` skips cannot inherit stale registers
//! across activations.

use super::*;
use crate::packets::PacketError;

const ROWS: u32 = 16;
const MATRICES: usize = 4;
const STOCK_ID: usize = 0;
const DECOY_ID: usize = 1;
const TARGET_A_ID: usize = 2;
const TARGET_B_ID: usize = 3;
const COL_SHIFT_STEP: usize = 17;

const PASSTHROUGH_WDS: usize = 2;
const INDEXED_WDS: usize = 4;
const ROUTED_WDS: usize = 6;
/// Byte offset of the V1 `u16` router array within the HBM control table span.
/// Disjoint from the 4-entry (128-byte) V1 entry table at offset 0.
const ROUTER_OFF: u32 = 256;
const HALF_ROW_BYTES: usize = N as usize; // 512 BF16 columns = 1024 bytes per engine

const FP8_NEUTRAL: Input = Input::Fp8_143 {
    bias_a: 7,
    bias_b: 7,
};
const FP8_SCALED: Input = Input::Fp8_143 {
    bias_a: 7,
    bias_b: 11,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum V1CaseKind {
    Passthrough,
    Indexed,
    Routed,
}

impl V1CaseKind {
    const fn label(self) -> &'static str {
        match self {
            Self::Passthrough => "passthrough",
            Self::Indexed => "MODE_INDEXED",
            Self::Routed => "MODE_ROUTED",
        }
    }

    const fn wds(self) -> usize {
        match self {
            Self::Passthrough => PASSTHROUGH_WDS,
            Self::Indexed => INDEXED_WDS,
            Self::Routed => ROUTED_WDS,
        }
    }
}

struct V1Bank {
    fp8: bool,
    template: Input,
    a_slot: Vec<u8>,
    b_bank: Vec<u8>,
    b_stride: u64,
    c_neutral: [Vec<u8>; MATRICES],
    c_scaled: Option<[Vec<u8>; MATRICES]>,
}

fn rotate_rows(src: &[u8], rows: usize, row_bytes: usize, shift_bytes: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows * row_bytes);
    for row in src[..rows * row_bytes].chunks_exact(row_bytes) {
        let (head, tail) = row.split_at(shift_bytes);
        out.extend_from_slice(tail);
        out.extend_from_slice(head);
    }
    out
}

fn split_engine_halves(eng0: &[u8], eng1: &[u8]) -> Vec<u8> {
    let row_bytes = GUARD as usize;
    assert_eq!(eng0.len(), eng1.len());
    assert_eq!(eng0.len(), ROWS as usize * row_bytes);
    let mut out = Vec::with_capacity(eng0.len());
    for (r0, r1) in eng0
        .chunks_exact(row_bytes)
        .zip(eng1.chunks_exact(row_bytes))
    {
        out.extend_from_slice(&r0[..HALF_ROW_BYTES]);
        out.extend_from_slice(&r1[HALF_ROW_BYTES..]);
    }
    out
}

fn halves_differ(lhs: &[u8], rhs: &[u8]) -> (bool, bool) {
    let row_bytes = GUARD as usize;
    let mut eng0_diff = false;
    let mut eng1_diff = false;
    for (a, b) in lhs.chunks_exact(row_bytes).zip(rhs.chunks_exact(row_bytes)) {
        if a[..HALF_ROW_BYTES] != b[..HALF_ROW_BYTES] {
            eng0_diff = true;
        }
        if a[HALF_ROW_BYTES..] != b[HALF_ROW_BYTES..] {
            eng1_diff = true;
        }
    }
    (eng0_diff, eng1_diff)
}

impl V1Bank {
    fn new(fp8: bool) -> Result<Self> {
        let template = if fp8 { FP8_NEUTRAL } else { Input::Bf16 };
        let width = template.bytes() as usize;
        let gold = Golden::new(template);
        let scaled = fp8.then(|| Golden::new(FP8_SCALED));
        if let Some(ref s) = scaled
            && (s.a != gold.a || s.b != gold.b)
        {
            return Err("FP8 bias scaling changed wire operands".into());
        }
        let a_slot = gold.a[..ROWS as usize * K as usize * width].to_vec();
        let b_stride = u64::from(K * N) * width as u64;
        let mut b_bank = Vec::with_capacity(MATRICES * b_stride as usize);
        let mut c_neutral_vec = Vec::with_capacity(MATRICES);
        let mut c_scaled_vec = Vec::with_capacity(MATRICES);

        for id in 0..MATRICES {
            let shift = id * COL_SHIFT_STEP;
            b_bank.extend(rotate_rows(
                &gold.b,
                K as usize,
                N as usize * width,
                shift * width,
            ));
            c_neutral_vec.push(rotate_rows(
                &gold.c,
                ROWS as usize,
                GUARD as usize,
                shift * 2,
            ));
            if let Some(ref s) = scaled {
                c_scaled_vec.push(rotate_rows(&s.c, ROWS as usize, GUARD as usize, shift * 2));
            }
        }
        let c_neutral: [Vec<u8>; MATRICES] = c_neutral_vec
            .try_into()
            .map_err(|_| "unexpected matrix count")?;
        let c_scaled: Option<[Vec<u8>; MATRICES]> = if fp8 {
            Some(
                c_scaled_vec
                    .try_into()
                    .map_err(|_| "unexpected FP8 scaled matrix count")?,
            )
        } else {
            None
        };

        for i in 0..MATRICES {
            for j in (i + 1)..MATRICES {
                if halves_differ(&c_neutral[i], &c_neutral[j]) != (true, true) {
                    return Err(format!("V1 matrices {i} and {j} are not distinct on both engines").into());
                }
            }
        }
        if let Some(ref sc) = c_scaled
            && halves_differ(&sc[TARGET_A_ID], &c_neutral[TARGET_A_ID]) != (true, true)
        {
            return Err("FP8 scaled reference is not distinct from neutral on both engines".into());
        }

        Ok(Self {
            fp8,
            template,
            a_slot,
            b_bank,
            b_stride,
            c_neutral,
            c_scaled,
        })
    }

    fn b_addr(&self, base: u64, id: usize) -> u64 {
        base + id as u64 * self.b_stride
    }

    fn c_ref(&self, id: usize, scaled: bool) -> &[u8] {
        if scaled {
            &self.c_scaled.as_ref().expect("FP8 scaled reference")[id]
        } else {
            &self.c_neutral[id]
        }
    }
}

struct V1Plan {
    kind: V1CaseKind,
    wds: usize,
    train: Train,
    cfg: G2cfMmeCtrlV1,
    entries: Vec<G2cfMmeEntryV1>,
    routes: Vec<u16>,
    table_bytes: Vec<u8>,
    expected_counters: [u32; 3],
    reset_per_dispatch: bool,
    skipped_slots: Vec<usize>,
    expected_c: Vec<u8>,
}

impl V1Plan {
    fn build(
        kind: V1CaseKind,
        bank: &V1Bank,
        a: Span,
        b: Span,
        guarded_c: Span,
        commands: Span,
        table: Span,
    ) -> Result<Self> {
        let wds = kind.wds();
        let slot_c_bytes = u64::from(ROWS) * GUARD;
        let active_c_bytes = wds as u64 * slot_c_bytes;
        let need_pages = Train::stock_pages(wds, 0)?;
        let cmd_bytes = need_pages as u64 * PAGE;
        if a.bytes() < wds as u64 * bank.a_slot.len() as u64
            || b.bytes() != bank.b_bank.len() as u64
            || guarded_c.bytes() < active_c_bytes + 2 * GUARD
            || commands.bytes() < cmd_bytes
            || !Span::disjoint(&[a, b, guarded_c, commands, table])
        {
            return Err("invalid V1 MME backing allocations".into());
        }
        let c = guarded_c.subspan(GUARD, active_c_bytes)?;
        let cmd_span = commands.subspan(0, cmd_bytes)?;
        let fp8_bias_opt = if bank.fp8 {
            Some(fp8_143_bias(7, 11, 0).map_err(fault)?)
        } else {
            None
        };

        let mut entries = Vec::new();
        let mut routes = Vec::new();
        let mut table_bytes = Vec::new();
        let mut skipped_slots = Vec::new();
        let mut expected_c = vec![POISON; (active_c_bytes + 2 * GUARD) as usize];

        let (cfg, expected_counters, reset_per_dispatch) = match kind {
            V1CaseKind::Passthrough => {
                for slot in 0..wds {
                    let off = GUARD as usize + slot * slot_c_bytes as usize;
                    expected_c[off..off + slot_c_bytes as usize]
                        .copy_from_slice(bank.c_ref(STOCK_ID, false));
                }
                (G2cfMmeCtrlV1::default(), [wds as u32, 0, 0], false)
            }
            V1CaseKind::Indexed => {
                // Entry 0: shared operand B redirect from B_stock -> B_target_a (+ FP8 bias 0xb7).
                entries.push(G2cfMmeEntryV1::patch_shared(
                    OPERAND_B,
                    bank.b_addr(b.address(), TARGET_A_ID),
                    fp8_bias_opt,
                ));
                // Entry 1: per-engine operand B redirect (engine 0 -> B_target_b, engine 1 -> B_target_a),
                // with neutral bias (no FP8_BIAS patch, proving bias does not carry from WD 0).
                entries.push(G2cfMmeEntryV1::patch_per_engine(
                    OPERAND_B,
                    bank.b_addr(b.address(), TARGET_B_ID),
                    bank.b_addr(b.address(), TARGET_A_ID),
                    None,
                ));
                // Entry 2: explicit passthrough (executes static B_stock and neutral bias).
                entries.push(G2cfMmeEntryV1::passthrough());
                for e in &entries {
                    validate_entry(e).map_err(fault)?;
                    table_bytes.extend(e.to_le_bytes());
                }
                let mut cfg = G2cfMmeCtrlV1 {
                    mode: MODE_INDEXED,
                    flags: CTRL_FLAG_RESET_ON_DISPATCH_ECB | CTRL_FLAG_INV_DCACHE_PER_ENTRY,
                    table_entries: entries.len() as u32,
                    ..Default::default()
                };
                cfg.set_table_hbm_addr(table.address());
                validate_ctrl_config(&cfg).map_err(fault)?;

                let split_ref =
                    split_engine_halves(bank.c_ref(TARGET_B_ID, false), bank.c_ref(TARGET_A_ID, false));
                let target_a_ref = bank.c_ref(TARGET_A_ID, bank.fp8);
                let stock_ref = bank.c_ref(STOCK_ID, false);
                // Confirm redirected outputs differ from stock B_0 on both engine halves.
                if halves_differ(target_a_ref, stock_ref) != (true, true)
                    || halves_differ(&split_ref, stock_ref) != (true, true)
                {
                    return Err("MODE_INDEXED redirected output matches stock B".into());
                }
                let slot_refs: [&[u8]; INDEXED_WDS] = [
                    target_a_ref, // wd_seq 0 -> entry[0]
                    &split_ref,   // wd_seq 1 -> entry[1] (PER_ENGINE_ADDR)
                    stock_ref,    // wd_seq 2 -> entry[2] (ENTRY_PASSTHROUGH)
                    target_a_ref, // wd_seq 3 -> entry[3 % 3 == 0] (wraparound)
                ];
                for (slot, want) in slot_refs.into_iter().enumerate() {
                    let off = GUARD as usize + slot * slot_c_bytes as usize;
                    expected_c[off..off + slot_c_bytes as usize].copy_from_slice(want);
                }
                (cfg, [1, 3, 0], true)
            }
            V1CaseKind::Routed => {
                // Entry 0 is a DECOY that must never be selected by the router.
                entries.push(G2cfMmeEntryV1::patch_shared(
                    OPERAND_B,
                    bank.b_addr(b.address(), DECOY_ID),
                    None,
                ));
                // Entry 1: Target A (+ FP8 bias 0xb7 when FP8).
                entries.push(G2cfMmeEntryV1::patch_shared(
                    OPERAND_B,
                    bank.b_addr(b.address(), TARGET_A_ID),
                    fp8_bias_opt,
                ));
                // Entry 2: Target B (neutral bias).
                entries.push(G2cfMmeEntryV1::patch_shared(
                    OPERAND_B,
                    bank.b_addr(b.address(), TARGET_B_ID),
                    None,
                ));
                // Entry 3: entry-level NULL_DESC skip.
                entries.push(G2cfMmeEntryV1::skip_null_desc());
                for e in &entries {
                    validate_entry(e).map_err(fault)?;
                    table_bytes.extend(e.to_le_bytes());
                }
                if table_bytes.len() > ROUTER_OFF as usize {
                    return Err("V1 entry table overlaps router array".into());
                }
                table_bytes.resize(ROUTER_OFF as usize, 0);

                // Skip decoy entry 0; exercise 0xFFFF sentinel twice, entry-level
                // skip once, and active compute resuming after consecutive skips.
                routes.extend([
                    1u16,
                    G2CF_MME_ROUTER_SKIP_SENTINEL,
                    2u16,
                    G2CF_MME_ROUTER_SKIP_SENTINEL,
                    3u16,
                    1u16,
                ]);
                for &r in &routes {
                    if r != G2CF_MME_ROUTER_SKIP_SENTINEL && usize::from(r) >= entries.len() {
                        return Err("V1 router target out of range".into());
                    }
                    table_bytes.extend(r.to_le_bytes());
                }

                let router_addr = table
                    .address()
                    .checked_add(u64::from(ROUTER_OFF))
                    .ok_or("router address overflow")?;
                let table_win = table.address() & !u64::from(G2CF_HBM_WINDOW_MASK);
                let router_win = router_addr & !u64::from(G2CF_HBM_WINDOW_MASK);
                if table_win != router_win {
                    return Err("V1 entry table and router cross 256 MiB HBM2 boundary".into());
                }
                let router_hbm_off = (router_addr as u32) & G2CF_HBM_WINDOW_MASK;
                let mut cfg = G2cfMmeCtrlV1 {
                    mode: MODE_ROUTED,
                    flags: CTRL_FLAG_RESET_ON_DISPATCH_ECB | CTRL_FLAG_INV_DCACHE_PER_ENTRY,
                    table_entries: entries.len() as u32,
                    router_hbm_off,
                    router_entries: routes.len() as u32,
                    ..Default::default()
                };
                cfg.set_table_hbm_addr(table.address());
                validate_ctrl_config(&cfg).map_err(fault)?;

                let target_a_ref = bank.c_ref(TARGET_A_ID, bank.fp8);
                let target_b_ref = bank.c_ref(TARGET_B_ID, false);
                let stock_ref = bank.c_ref(STOCK_ID, false);
                let decoy_ref = bank.c_ref(DECOY_ID, false);
                for target in [target_a_ref, target_b_ref] {
                    if halves_differ(target, stock_ref) != (true, true)
                        || halves_differ(target, decoy_ref) != (true, true)
                    {
                        return Err("MODE_ROUTED target matches stock or decoy output".into());
                    }
                }
                for (slot, &route) in routes.iter().enumerate() {
                    let off = GUARD as usize + slot * slot_c_bytes as usize;
                    match route {
                        1 => expected_c[off..off + slot_c_bytes as usize]
                            .copy_from_slice(target_a_ref),
                        2 => expected_c[off..off + slot_c_bytes as usize]
                            .copy_from_slice(target_b_ref),
                        G2CF_MME_ROUTER_SKIP_SENTINEL | 3 => {
                            // Leave poisoned with 0xa5: skipped activations must not write C.
                            skipped_slots.push(slot);
                        }
                        other => return Err(format!("unexpected test route {other}").into()),
                    }
                }
                (cfg, [0, 3, 3], true)
            }
        };

        if table_bytes.len() as u64 > table.bytes() {
            return Err("V1 table/router exceeds shared table span".into());
        }

        // Emit a complete 736-byte descriptor per WD on both engines, bound to
        // B_stock with neutral bias, so V1 redirection/skip/passthrough cannot
        // depend on register state left behind by an earlier WD.
        let b_stock = bank.b_addr(b.address(), STOCK_ID);
        let plans = (0..wds)
            .map(|slot| {
                let src_a = a.address() + slot as u64 * bank.a_slot.len() as u64;
                let dst_c = c.address() + slot as u64 * slot_c_bytes;
                Gemm::new(ROWS, bank.template, src_a, b_stock, dst_c).map_err(|_| PacketError::Job)
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let train = Train::stock(cmd_span, wds, &[Vec::new(), Vec::new()], |slot, engine| {
            plans[slot]
                .descriptor(0, engine, 0)
                .map(|d| *d.words())
                .map_err(|_| PacketError::Job)
        })?;

        Ok(Self {
            kind,
            wds,
            train,
            cfg,
            entries,
            routes,
            table_bytes,
            expected_counters,
            reset_per_dispatch,
            skipped_slots,
            expected_c,
        })
    }

    fn verify_output(&self, actual: &[u8]) -> Result<()> {
        if actual.len() != self.expected_c.len() {
            return Err(format!(
                "V1 {} output length {}, expected {}",
                self.kind.label(),
                actual.len(),
                self.expected_c.len()
            )
            .into());
        }
        let guard = GUARD as usize;
        let end = actual.len() - guard;
        if actual[..guard]
            .iter()
            .chain(&actual[end..])
            .any(|&b| b != POISON)
        {
            return Err(format!("V1 {} output guard bytes changed", self.kind.label()).into());
        }
        let slot_bytes = ROWS as usize * guard;
        for slot in 0..self.wds {
            let start = guard + slot * slot_bytes;
            let got = &actual[start..start + slot_bytes];
            let want = &self.expected_c[start..start + slot_bytes];
            if let Some(pos) = got.iter().zip(want).position(|(x, y)| x != y) {
                if self.skipped_slots.contains(&slot) {
                    return Err(format!(
                        "V1 {} skipped slot {slot} modified at byte {pos}: got {:#04x}, expected poison {POISON:#04x}",
                        self.kind.label(),
                        got[pos]
                    )
                    .into());
                }
                let elem = pos / 2;
                let word = |buf: &[u8]| u16::from_le_bytes([buf[elem * 2], buf[elem * 2 + 1]]);
                return Err(format!(
                    "V1 {} slot {slot} row {} col {} mismatch: got {:#06x}, expected {:#06x}",
                    self.kind.label(),
                    elem / N as usize,
                    elem % N as usize,
                    word(got),
                    word(want)
                )
                .into());
            }
        }
        Ok(())
    }
}

fn check_v1_counters(
    before: [G2cfMmeCtrlV1; 2],
    after: [G2cfMmeCtrlV1; 2],
    [pt, patch, skip]: [u32; 3],
    reset_per_dispatch: bool,
) -> Result<()> {
    let total = pt
        .checked_add(patch)
        .and_then(|v| v.checked_add(skip))
        .ok_or("V1 counter total overflow")?;
    for (prev, now) in before.into_iter().zip(after) {
        let want_seq = if reset_per_dispatch {
            total
        } else {
            prev.wd_seq.wrapping_add(total)
        };
        let got_pt = now.passthrough_count.wrapping_sub(prev.passthrough_count);
        let got_patch = now.patched_count.wrapping_sub(prev.patched_count);
        let got_skip = now.skipped_count.wrapping_sub(prev.skipped_count);
        if now.state != STATE_RUN
            || now.fault_code != FAULT_NONE
            || now.ack_status != FAULT_NONE
            || now.wd_seq != want_seq
            || (got_pt, got_patch, got_skip) != (pt, patch, skip)
        {
            return Err(format!(
                "ARC {} V1 counter mismatch: got seq={} pt={got_pt} patch={got_patch} skip={got_skip} fault={} state={}, expected seq={want_seq} pt={pt} patch={patch} skip={skip}",
                now.arc_num, now.wd_seq, now.fault_code, now.state
            )
            .into());
        }
    }
    Ok(())
}

/// Offline self-check for the Direct-SCAL V1 MME test.
///
/// Builds and verifies every V1 control block, entry table, router array,
/// Direct-SCAL `Train::stock` command stream, and guarded reference buffer for
/// both BF16 and FP8-143 without loading vendor libraries or opening a device.
pub fn mme_v1_offline() -> Result<()> {
    let mut hbm = Arena::hbm(0x1001_6000_8000_0000, 32 << 20)?;
    let mut shared = Arena::hbm(0x1001_6000_5000_0000, 1 << 20)?;
    let commands = shared.persistent(32 * PAGE, PAGE)?;
    let table = shared.persistent(2 * PAGE, PAGE)?;
    let a = hbm.persistent(ROUTED_WDS as u64 * u64::from(ROWS * K) * 2, PAGE)?;
    let b = hbm.persistent(MATRICES as u64 * u64::from(K * N) * 2, PAGE)?;
    let guarded_c = hbm.persistent(ROUTED_WDS as u64 * u64::from(ROWS) * GUARD + 2 * GUARD, PAGE)?;

    for fp8 in [false, true] {
        let bank = V1Bank::new(fp8)?;
        let a_span = a.subspan(0, ROUTED_WDS as u64 * bank.a_slot.len() as u64)?;
        let b_span = b.subspan(0, bank.b_bank.len() as u64)?;
        let bias_word = if fp8 { 0x77 } else { 0 };
        let b_stock = bank.b_addr(b_span.address(), STOCK_ID);
        for kind in [V1CaseKind::Passthrough, V1CaseKind::Indexed, V1CaseKind::Routed] {
            let need_c = kind.wds() as u64 * u64::from(ROWS) * GUARD + 2 * GUARD;
            let c_span = guarded_c.subspan(0, need_c)?;
            let plan = V1Plan::build(kind, &bank, a_span, b_span, c_span, commands, table)?;
            let win = validate_ctrl_config(&plan.cfg).map_err(fault)?;
            match kind {
                V1CaseKind::Passthrough => assert!(win.is_none()),
                V1CaseKind::Indexed => {
                    let w = win.ok_or("missing MODE_INDEXED window")?;
                    assert_eq!(w.table_bytes, 3 * G2CF_MME_ENTRY_SIZE as u32);
                    assert_eq!(plan.entries.len(), 3);
                }
                V1CaseKind::Routed => {
                    let w = win.ok_or("missing MODE_ROUTED window")?;
                    assert_eq!(w.table_bytes, 4 * G2CF_MME_ENTRY_SIZE as u32);
                    assert_eq!(plan.entries.len(), 4);
                    assert_eq!(plan.routes.len(), ROUTED_WDS);
                    assert!(!plan.routes.contains(&0), "router must skip decoy entry 0");
                    assert!(plan.routes.contains(&G2CF_MME_ROUTER_SKIP_SENTINEL));
                    assert_eq!(plan.skipped_slots, vec![1, 3, 4]);
                }
            }
            for e in &plan.entries {
                validate_entry(e).map_err(fault)?;
                let roundtrip = G2cfMmeEntryV1::from_le_bytes(&e.to_le_bytes())
                    .map_err(|err| err.to_string())?;
                assert_eq!(&roundtrip, e);
            }
            // Verify every WD on both engines starts with a full 736-byte descriptor
            // pointing at B_stock and neutral FP8_BIAS.
            let words: Vec<u32> = plan
                .train
                .image
                .chunks_exact(4)
                .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                .collect();
            for engine in 0..2 {
                for slot in 0..plan.wds {
                    let off = (engine * plan.wds + slot) * 184;
                    assert_eq!(words[off], 91);
                    assert_eq!(words[off + 1], (1 << 31) | (1 << 30) | (2 << 24) | (0xb008 << 8));
                    let desc = &words[off + 2..off + 184];
                    let desc_b = u64::from(desc[6]) | (u64::from(desc[7]) << 32);
                    assert_eq!(desc_b, b_stock);
                    assert_eq!(desc[(0xb298 - 0xb008) / 4], bias_word);
                }
            }
            plan.verify_output(&plan.expected_c)?;
        }
    }
    println!(
        "PASS offline V1 MME checks (BF16 + FP8-143: passthrough, MODE_INDEXED, MODE_ROUTED, guards)"
    );
    Ok(())
}

/// Check `mme.json`, a pinned V1-capable `eng_g2cf_mme.bin` image (including
/// `dca3b856...`), and the pinned host libraries without opening a card.
pub fn mme_v1_preflight() -> Result<()> {
    validate_environment(Images::MmeV1)?;
    check_libraries()
}

fn run_plan(
    s: &mut Session,
    pair: &mut Pair,
    plan: &V1Plan,
    commands: Span,
    table: Span,
    guarded_c: Span,
) -> Result<()> {
    let cmd_dst = commands.subspan(0, plan.train.image.len() as u64)?;
    s.upload(cmd_dst, &plan.train.image)?;
    if s.download(cmd_dst)? != plan.train.image {
        return Err("V1 MME command stream readback mismatch".into());
    }
    if !plan.table_bytes.is_empty() {
        let tbl_dst = table.subspan(0, plan.table_bytes.len() as u64)?;
        s.upload(tbl_dst, &plan.table_bytes)?;
        if s.download(tbl_dst)? != plan.table_bytes {
            return Err("V1 MME table/router readback mismatch".into());
        }
    }
    let poison = vec![POISON; plan.expected_c.len()];
    let c_dst = guarded_c.subspan(0, poison.len() as u64)?;
    s.upload(c_dst, &poison)?;

    let submit = |s: &mut Session| -> Result<()> {
        if s.compute.state.sos_num <= 1 || s.compute.state.force_order != 1 {
            return Err("MME completion credit unavailable".into());
        }
        let mut ccb = s.compute.builder()?;
        plan.train.enqueue(
            &mut ccb,
            s.compute.info.index,
            s.compute.completion(),
            s.mme.num_completions,
        )?;
        s.compute.submit(&s.dev, ccb, 1)?;
        Ok(())
    };

    if plan.kind == V1CaseKind::Passthrough {
        let before = pair.read()?;
        submit(s)?;
        check_v1_counters(
            before,
            pair.read()?,
            plan.expected_counters,
            plan.reset_per_dispatch,
        )?;
    } else {
        pair.configured(plan.cfg, |pair, before| {
            submit(s)?;
            check_v1_counters(
                before,
                pair.read()?,
                plan.expected_counters,
                plan.reset_per_dispatch,
            )
        })?;
    }

    let actual = s.download(c_dst)?;
    plan.verify_output(&actual)?;
    Ok(())
}

/// Run the clean-room V1 MME live card test (`MODE_INDEXED` and `MODE_ROUTED`)
/// under an exclusive `gaudi-card` lease.
pub fn mme_v1_check() -> Result<()> {
    with_images(Images::MmeV1, |s| {
        let mut pair = Pair::open_v1(&s.dev)?;
        let shared = s.shared_span()?;
        let commands = shared.subspan(0, 32 * PAGE)?;
        let table = shared.subspan(32 * PAGE, 2 * PAGE)?;

        for fp8 in [false, true] {
            let dtype = if fp8 { "FP8-143" } else { "BF16" };
            let bank = V1Bank::new(fp8)?;
            let mut data = Arena::hbm(s.hbm.address(), s.hbm.bytes())?;
            let a_total = ROUTED_WDS as u64 * bank.a_slot.len() as u64;
            let a = data.persistent(a_total, PAGE)?;
            let b = data.persistent(bank.b_bank.len() as u64, PAGE)?;
            let guarded_c = data.persistent(
                ROUTED_WDS as u64 * u64::from(ROWS) * GUARD + 2 * GUARD,
                PAGE,
            )?;

            let mut a_all = Vec::with_capacity(a_total as usize);
            for _ in 0..ROUTED_WDS {
                a_all.extend_from_slice(&bank.a_slot);
            }
            s.upload(a, &a_all)?;
            s.upload(b, &bank.b_bank)?;

            // 1. Passthrough before V1 configuration.
            let pt_c = guarded_c.subspan(
                0,
                PASSTHROUGH_WDS as u64 * u64::from(ROWS) * GUARD + 2 * GUARD,
            )?;
            let pt_plan = V1Plan::build(
                V1CaseKind::Passthrough,
                &bank,
                a,
                b,
                pt_c,
                commands,
                table,
            )?;
            run_plan(s, &mut pair, &pt_plan, commands, table, pt_c)?;
            println!("PASS V1 {dtype} passthrough-before (2 WDs, B_stock exact + guards)");

            // 2. MODE_INDEXED: operand B redirection, PER_ENGINE_ADDR, passthrough entry, wraparound.
            let idx_c = guarded_c.subspan(
                0,
                INDEXED_WDS as u64 * u64::from(ROWS) * GUARD + 2 * GUARD,
            )?;
            let idx_plan = V1Plan::build(
                V1CaseKind::Indexed,
                &bank,
                a,
                b,
                idx_c,
                commands,
                table,
            )?;
            run_plan(s, &mut pair, &idx_plan, commands, table, idx_c)?;
            println!(
                "PASS V1 {dtype} MODE_INDEXED (4 WDs, B redirected + PER_ENGINE_ADDR + wrap + mode 0 restored)"
            );

            // 3. MODE_ROUTED: decoy skip, 0xFFFF skip leaving poison untouched, entry skip, resume.
            let rtr_plan = V1Plan::build(
                V1CaseKind::Routed,
                &bank,
                a,
                b,
                guarded_c,
                commands,
                table,
            )?;
            run_plan(s, &mut pair, &rtr_plan, commands, table, guarded_c)?;
            println!(
                "PASS V1 {dtype} MODE_ROUTED (6 WDs, decoy skipped + 0xFFFF poison untouched + mode 0 restored)"
            );

            // 4. Passthrough after restore: verify stock B_0 and neutral bias are cleanly active.
            run_plan(s, &mut pair, &pt_plan, commands, table, pt_c)?;
            println!("PASS V1 {dtype} passthrough-after (2 WDs, B_stock exact + guards)");
        }

        // 5. Final stock single-WD BF16 M=16 canary on restored mode 0.
        let before = pair.read()?;
        s.gemms(true)?;
        check_v1_counters(before, pair.read()?, [1, 0, 0], false)?;
        println!("PASS V1 both MME ARCs restored mode 0, original HBM2 windows, and stock canary");
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::compute::mme::pair::{CAP_V1, check_v1_pair, validate_v1_pair};

    #[test]
    fn offline_v1_suite_builds_and_verifies_both_modes_and_precisions() {
        mme_v1_offline().unwrap();
    }

    #[test]
    fn routed_skip_violation_and_wrong_operand_are_rejected() {
        let mut hbm = Arena::hbm(0x1001_6000_8000_0000, 32 << 20).unwrap();
        let mut shared = Arena::hbm(0x1001_6000_5000_0000, 1 << 20).unwrap();
        let commands = shared.persistent(32 * PAGE, PAGE).unwrap();
        let table = shared.persistent(2 * PAGE, PAGE).unwrap();
        let bank = V1Bank::new(false).unwrap();
        let a = hbm
            .persistent(ROUTED_WDS as u64 * bank.a_slot.len() as u64, PAGE)
            .unwrap();
        let b = hbm.persistent(bank.b_bank.len() as u64, PAGE).unwrap();
        let guarded_c = hbm
            .persistent(ROUTED_WDS as u64 * u64::from(ROWS) * GUARD + 2 * GUARD, PAGE)
            .unwrap();

        let routed = V1Plan::build(
            V1CaseKind::Routed,
            &bank,
            a,
            b,
            guarded_c,
            commands,
            table,
        )
        .unwrap();
        routed.verify_output(&routed.expected_c).unwrap();

        // Any byte modified inside a 0xFFFF-skipped slot (slot 1) must fail.
        let mut bad_skip = routed.expected_c.clone();
        let slot_bytes = ROWS as usize * GUARD as usize;
        bad_skip[GUARD as usize + slot_bytes + 42] ^= 0x01;
        let err = routed.verify_output(&bad_skip).unwrap_err().to_string();
        assert!(err.contains("skipped slot 1"), "unexpected error: {err}");

        // Guard modification must fail.
        let mut bad_guard = routed.expected_c.clone();
        bad_guard[7] ^= 0xFF;
        assert!(routed.verify_output(&bad_guard).is_err());

        // Substituting stock or decoy output into slot 0 must fail.
        let mut got_decoy = routed.expected_c.clone();
        got_decoy[GUARD as usize..GUARD as usize + slot_bytes]
            .copy_from_slice(bank.c_ref(DECOY_ID, false));
        assert!(routed.verify_output(&got_decoy).is_err());

        let mut got_stock = routed.expected_c.clone();
        got_stock[GUARD as usize..GUARD as usize + slot_bytes]
            .copy_from_slice(bank.c_ref(STOCK_ID, false));
        assert!(routed.verify_output(&got_stock).is_err());
    }

    #[test]
    fn v1_ctrl_and_entry_refusals_fail_closed() {
        // MODE_INDEXED and MODE_ROUTED boundary checks.
        let mut ctrl = G2cfMmeCtrlV1 {
            mode: MODE_ROUTED,
            flags: CTRL_FLAG_RESET_ON_DISPATCH_ECB | CTRL_FLAG_INV_DCACHE_PER_ENTRY,
            table_entries: 4,
            router_hbm_off: ROUTER_OFF,
            router_entries: ROUTED_WDS as u32,
            ..Default::default()
        };
        ctrl.set_table_hbm_addr(0x1001_6000_5002_0000);
        assert!(validate_ctrl_config(&ctrl).is_ok());

        // Misaligned router offset fails.
        ctrl.router_hbm_off = ROUTER_OFF + 1;
        assert_eq!(validate_ctrl_config(&ctrl), Err(FAULT_TABLE_OOB));
        ctrl.router_hbm_off = ROUTER_OFF;

        // Zero router entries in MODE_ROUTED fails.
        ctrl.router_entries = 0;
        assert_eq!(validate_ctrl_config(&ctrl), Err(FAULT_TABLE_OOB));
        ctrl.router_entries = ROUTED_WDS as u32;

        // Bad HBM prefix fails.
        ctrl.set_table_hbm_addr(0x0000_0000_5002_0000);
        assert_eq!(validate_ctrl_config(&ctrl), Err(FAULT_BAD_HBM_PREFIX));

        // Bad entry operand or HBM prefix fails.
        let bad_op = G2cfMmeEntryV1::patch_shared(9, 0x1001_6000_8000_0000, None);
        assert_eq!(validate_entry(&bad_op), Err(FAULT_BAD_ENTRY_ADDR));
        let bad_addr = G2cfMmeEntryV1::patch_shared(OPERAND_B, 0xDEAD_0000_8000_0000, None);
        assert_eq!(validate_entry(&bad_addr), Err(FAULT_BAD_ENTRY_ADDR));
        assert_eq!(validate_entry(&G2cfMmeEntryV1::skip_null_desc()), Ok(()));
    }

    #[test]
    fn v1_pair_accepts_v1_through_unified_images_and_rejects_faults() {
        let make = |caps: u32| {
            [0, 1].map(|engine_index| G2cfMmeCtrlV1 {
                magic: G2CF_MME_MAGIC,
                abi_version: G2CF_MME_ABI_VERSION,
                caps,
                state: STATE_RUN,
                arc_num: G2CF_MME_ARC_NUM_ENG0 + engine_index,
                engine_index,
                ..Default::default()
            })
        };
        let cfg = G2cfMmeCtrlV1::default();
        // V1-only (0x1f), V2 (0xff), Compact (0x1ff), unified default (0x27ff), SRAM-B (0x7fff).
        for caps in [CAP_V1, CAP_V2, CAP_ALL, 0x27ff, 0x7fff] {
            let boot = make(caps);
            validate_v1_pair(&boot).unwrap();
            check_v1_pair(boot, cfg, boot).unwrap();
        }
        // Missing any required V1 capability bit is refused.
        for bit in [
            CAP_PASSTHROUGH,
            CAP_INDIRECT_V1,
            CAP_COND_SKIP,
            CAP_FP8_BIAS,
            CAP_ROUTER_IDX,
        ] {
            let bad = make(CAP_V1 & !bit);
            assert!(validate_v1_pair(&bad).is_err());
        }

        // Counter accounting handles wraparound and rejects divergence or faults.
        let mut before = make(0x27ff);
        before[0].wd_seq = u32::MAX - 1;
        before[0].passthrough_count = u32::MAX;
        let mut after = before;
        for c in &mut after {
            c.wd_seq = c.wd_seq.wrapping_add(2);
            c.passthrough_count = c.passthrough_count.wrapping_add(2);
        }
        check_v1_counters(before, after, [2, 0, 0], false).unwrap();

        let mut reset_after = before;
        for c in &mut reset_after {
            c.wd_seq = 6;
            c.patched_count += 3;
            c.skipped_count += 3;
        }
        check_v1_counters(before, reset_after, [0, 3, 3], true).unwrap();

        reset_after[1].skipped_count -= 1;
        assert!(check_v1_counters(before, reset_after, [0, 3, 3], true).is_err());
    }
}
