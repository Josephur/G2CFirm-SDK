// SPDX-License-Identifier: MIT OR Apache-2.0
//! Standalone live HL-225 qualification and benchmark fixture for producer-fenced
//! Compact MME Mode 3 (`caps 0x1ff`) inside persistent resident [`DagSession`].
//!
//! Qualifies:
//! - Full 256-matrix strided weight banks (including expert IDs `0`, `64`, `255`)
//! - Both `2048×1024` and `512×2048` full-K geometries in BF16 and FP8-143
//!   (including hardware `FP8_BIAS` `0x77`, `0xb7`, `0x73`)
//! - Device-side TPC route publication (`U32_ROUTE`) with explicit
//!   `VIRTUAL_SOB_INDEX_TPC` publication fences and zero host route writes
//!   between changing launches
//! - Reuse of the exact same TPC-written route buffer across both `2048×1024`
//!   and `512×2048` projections
//! - Zero-row (`m_rows == 0`) skips, unused-row `0xa5` poison, 4 KiB guards,
//!   direct fixed-address product comparison, interleaved stock MME bypass,
//!   optional mixed H6-TPC coexistence, per-ARC counter conservation, and clean
//!   mode-0 restoration + post-restore stock canary.

pub(super) mod reduction;
pub(in crate::runtime) mod route_slice;
mod transitions;
use super::*;
use crate::{
    kernel::Kernel,
    packets::dag::Operation,
    tpc::{Cache, Coefficients, H6_VERSION, IndexSpace, Tensor, U32_ROUTE},
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Gemm, Input};
use g2cf_proto::mme_indirect::G2cfMmeCompactSlot;
pub use reduction::reduction_sweep;
pub use route_slice::{
    AlternatingConfig, ArenaImage, capacity_sweep, compact_alternating_sweep, compact_arena_check,
    compact_arena_edge_check,
    compact_branch_sweep, compact_fast_sync_sweep, compact_fusion_sweep, compact_independent_sweep,
    compact_mixed_links_sweep, compact_mixed_pipeline_sweep, compact_pipeline_sweep,
    compact_planned_sweep, compact_planned_sync_sweep, compact_profiles_sweep,
    compact_reused_contexts_sweep, compact_routed_pipeline_sweep, compact_setup_sweep,
    compact_short_sweep, compact_sync_sweep, compact_train_sweep, compact_wide_sweep,
    grouped_sweep, queue_replay_sweep, queue_sweep, relay_sweep, report_sweep, route_slice_sweep,
    snapshot_sweep, stream_sweep, window_sweep,
};
use std::time::{Duration, Instant};

const BANKS: u32 = 256;
const SLOTS: u32 = 64;
const ROWS: u32 = 8;
const SWEEP_SLOTS: u32 = 17;
const SWEEP_ROWS: u32 = 16;
const GUARD: usize = 4096;
const POISON: u8 = 0xa5;
const HBM_POOL_BYTES: u64 = 2560 << 20; // 2.5 GiB for four 256-matrix banks + A/C/guards
const SHARED_POOL_BYTES: u64 = 12 << 20;
const WARMUP: usize = 4;
const TIMED: usize = 128;
const FP8_NEUTRAL: Input = Input::Fp8_143 {
    bias_a: 7,
    bias_b: 7,
};
const FP8_DOWN: Input = Input::Fp8_143 {
    bias_a: 7,
    bias_b: 11,
};
const FP8_UP: Input = Input::Fp8_143 {
    bias_a: 3,
    bias_b: 7,
};

#[derive(Clone, Copy, Debug)]
struct ShapeSpec {
    label: &'static str,
    k: u32,
    n: u32,
    input: Input,
}

impl ShapeSpec {
    fn width(self) -> usize {
        self.input.bytes() as usize
    }

    fn stride(self) -> usize {
        self.matrix_bytes() + GUARD
    }

    fn matrix_bytes(self) -> usize {
        self.k as usize * self.n as usize * self.width()
    }
}

/// Deterministic base dataset where every row `r` in `0..16` and every column
/// `c` in `0..n` produces an exact, non-trivial integer BF16 dot product that
/// is a multiple of 16 (so hardware FP8 bias scaling `1/16`, `1`, and `16` all
/// remain exact BF16 integers with zero rounding error).
///
/// Rotating columns of `b_base` by `id * 4` elements (`0..1020`, all distinct
/// for `id in 0..256` since `n >= 1024`) yields 256 uniquely distinguishable
/// matrices whose exact reference outputs are simply column rotations of
/// `c_base`!
struct ExactDataset {
    a_rows: Vec<u8>,  // [16, k] in input format
    b_base: Vec<u8>,  // [k, n] in input format
    c_base: Vec<i32>, // [16, n] exact integer products (multiples of 16)
}

fn encode_elem(val: i32, input: Input, dst: &mut Vec<u8>) {
    match input {
        Input::Bf16 => {
            let bits = (val as f32).to_le_bytes();
            debug_assert_eq!(&bits[..2], &[0, 0]);
            dst.extend_from_slice(&bits[2..]);
        }
        Input::Fp8_143 { .. } => {
            // Exact E4M3 encodings for {-2, -1, 0, +1, +2} at default bias 7:
            // 0 -> 0x00, +1 -> 0x38, -1 -> 0xb8, +2 -> 0x40, -2 -> 0xc0.
            let byte = match val {
                0 => 0x00u8,
                1 => 0x38,
                -1 => 0xb8,
                2 => 0x40,
                -2 => 0xc0,
                _ => unreachable!("unsupported exact FP8 integer {val}"),
            };
            dst.push(byte);
        }
    }
}

fn bf16_exact_i32(val: i32) -> [u8; 2] {
    let bits = (val as f32).to_le_bytes();
    debug_assert_eq!(&bits[..2], &[0, 0], "non-exact BF16 integer {val}");
    [bits[2], bits[3]]
}

fn build_dataset(spec: ShapeSpec) -> ExactDataset {
    let k = spec.k as usize;
    let n = spec.n as usize;
    let w = spec.width();
    // Repeat four signed products eight times. With B in {-2, 2}, every
    // result remains an exact multiple of 16 under the tested bias shifts.
    let active_k = 32usize;
    let mut a_i = vec![0i32; 16 * active_k];
    let mut a_rows = vec![0u8; 16 * k * w];
    let mut b_i = vec![0i32; active_k * n];
    let mut b_base = vec![0u8; k * n * w];
    let mut state = 0x51a7_3c19u32 ^ (spec.k << 16) ^ spec.n ^ (w as u32);
    for kk in 0..active_k {
        let mut row_bytes = Vec::with_capacity(n * w);
        for c in 0..n {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let val = if state & 1 == 0 { 2 } else { -2 };
            let effective = if kk < 4 { val } else { b_i[(kk % 4) * n + c] };
            b_i[kk * n + c] = effective;
            encode_elem(effective, spec.input, &mut row_bytes);
        }
        b_base[kk * n * w..(kk + 1) * n * w].copy_from_slice(&row_bytes);
    }
    for r in 0..16 {
        let mut row_bytes = Vec::with_capacity(k * w);
        for kk in 0..k {
            let v = if kk < active_k {
                let s = ((r * 37 + (kk % 4) * 13 + 5) % 4) as i32;
                let val = match s {
                    0 => 1,
                    1 => -1,
                    2 => 2,
                    _ => -2,
                };
                a_i[r * active_k + kk] = val;
                val
            } else {
                0
            };
            encode_elem(v, spec.input, &mut row_bytes);
        }
        a_rows[r * k * w..(r + 1) * k * w].copy_from_slice(&row_bytes);
    }

    let mut c_base = vec![0i32; 16 * n];
    for r in 0..16 {
        for c in 0..n {
            let mut acc = 0i32;
            for kk in 0..active_k {
                acc += a_i[r * active_k + kk] * b_i[kk * n + c];
            }
            debug_assert_eq!(acc % 16, 0, "expected multiple of 16, got {acc}");
            c_base[r * n + c] = acc;
        }
    }
    ExactDataset {
        a_rows,
        b_base,
        c_base,
    }
}

impl ExactDataset {
    /// Upload a strided bank directly into `dst`, rotating each
    /// matrix `id` by `id * 4` columns with zero multi-gigabyte host allocation.
    fn upload_bank(
        &self,
        session: &mut DagSession,
        dst: ResidentBuffer,
        spec: ShapeSpec,
        count: u32,
    ) -> Result<()> {
        let n = spec.n as usize;
        let k = spec.k as usize;
        let w = spec.width();
        let mat_bytes = spec.matrix_bytes();
        let mut mat = vec![0u8; mat_bytes];
        for id in 0..count as usize {
            let shift = ((id * 4) % n) * w;
            for row in 0..k {
                let src_row = &self.b_base[row * n * w..(row + 1) * n * w];
                let dst_row = &mut mat[row * n * w..(row + 1) * n * w];
                let (head, tail) = src_row.split_at(shift);
                dst_row[..tail.len()].copy_from_slice(tail);
                dst_row[tail.len()..].copy_from_slice(head);
            }
            session.upload_range(dst, (id * spec.stride()) as u64, &mat)?;
        }
        Ok(())
    }

    /// Build contiguous `A` bytes `[slots, rows, K]` using row `(slot + r) % 16`.
    fn build_a(&self, spec: ShapeSpec, slots: u32, rows: u32) -> Vec<u8> {
        let row_bytes = spec.k as usize * spec.width();
        let mut out = Vec::with_capacity(slots as usize * rows as usize * row_bytes);
        for s in 0..slots as usize {
            for r in 0..rows as usize {
                let src = (s + r) % 16;
                out.extend_from_slice(&self.a_rows[src * row_bytes..(src + 1) * row_bytes]);
            }
        }
        out
    }

    /// Build exact expected `C` bytes `[slots, rows, N]` with `0xa5` poison on
    /// empty slots and unused rows `m_rows..rows`, applying hardware FP8 bias
    /// scale per run.
    fn expected_c(
        &self,
        spec: ShapeSpec,
        rows: u32,
        runs: &[(u32, Input)],
        routes: &[G2cfMmeCompactSlot],
    ) -> Vec<u8> {
        let n = spec.n as usize;
        let row_bytes = n * 2;
        let mut out = Vec::with_capacity(routes.len() * rows as usize * row_bytes);
        for (slot_idx, &route) in routes.iter().enumerate() {
            let input = runs
                .iter()
                .find(|&&(end, _)| (slot_idx as u32) < end)
                .map(|&(_, inp)| inp)
                .unwrap();
            let shift_cols = (route.expert_id as usize * 4) % n;
            for r in 0..rows as usize {
                if r < route.m_rows as usize {
                    let src = (slot_idx + r) % 16;
                    for col in 0..n {
                        let base_col = (col + shift_cols) % n;
                        let raw = self.c_base[src * n + base_col];
                        let scaled = match input {
                            Input::Bf16
                            | Input::Fp8_143 {
                                bias_a: 7,
                                bias_b: 7,
                            } => raw,
                            Input::Fp8_143 {
                                bias_a: 7,
                                bias_b: 11,
                            } => raw / 16,
                            Input::Fp8_143 {
                                bias_a: 3,
                                bias_b: 7,
                            } => raw * 16,
                            _ => unreachable!("unexpected test bias {input:?}"),
                        };
                        out.extend_from_slice(&bf16_exact_i32(scaled));
                    }
                } else {
                    out.resize(out.len() + row_bytes, POISON);
                }
            }
        }
        out
    }
}

fn transform_routes(base: &[G2cfMmeCompactSlot], delta: u32, mask: u32) -> Vec<G2cfMmeCompactSlot> {
    base.iter()
        .map(|&s| {
            if s.m_rows == 0 {
                G2cfMmeCompactSlot::default()
            } else {
                G2cfMmeCompactSlot {
                    expert_id: (((u32::from(s.expert_id) + delta) & mask) & 0xffff) as u16,
                    m_rows: s.m_rows,
                }
            }
        })
        .collect()
}

fn encode_slots(slots: &[G2cfMmeCompactSlot]) -> Vec<u8> {
    slots.iter().flat_map(|s| s.to_le_bytes()).collect()
}

/// 64-slot mixed-height route template (35 active + 29 empty) exercising
/// expert IDs `0`, `64`, `255` and heights `1..=8`.
fn mixed_64_template() -> Vec<G2cfMmeCompactSlot> {
    let mut out = Vec::with_capacity(SLOTS as usize);
    for i in 0..SLOTS as usize {
        if i >= 35 {
            out.push(G2cfMmeCompactSlot::default());
        } else {
            // Eight shifts of the first 32 IDs cover the bank.
            let id = match i {
                32 => 64,
                33 => 255,
                34 => 128,
                _ => i as u16,
            };
            let h = match (13 * i) % 35 {
                v @ 0..=6 => (8 - v) as u16,
                7 => 2,
                _ => 1,
            };
            out.push(G2cfMmeCompactSlot {
                expert_id: id,
                m_rows: h,
            });
        }
    }
    out
}

/// 17-slot full height sweep (`m_rows = 0..=16`) covering IDs `0`, `64`, `255`.
fn sweep_17_template() -> Vec<G2cfMmeCompactSlot> {
    (0..SWEEP_SLOTS as usize)
        .map(|i| {
            if i == 0 {
                G2cfMmeCompactSlot::default()
            } else {
                let id = match i {
                    1 => 0u16,
                    2 => 64,
                    3 => 255,
                    _ => ((i * 17) % BANKS as usize) as u16,
                };
                G2cfMmeCompactSlot {
                    expert_id: id,
                    m_rows: i as u16,
                }
            }
        })
        .collect()
}

fn guarded_body<'a>(actual: &'a [u8], label: &str) -> Result<&'a [u8]> {
    if actual.len() < 2 * GUARD {
        return Err(format!("{label}: missing guards").into());
    }
    if actual[..GUARD]
        .iter()
        .chain(&actual[actual.len() - GUARD..])
        .any(|&b| b != POISON)
    {
        return Err(format!("{label}: 4 KiB guard corrupted").into());
    }
    Ok(&actual[GUARD..actual.len() - GUARD])
}

fn check_guarded(actual: &[u8], expected_body: &[u8], label: &str) -> Result<()> {
    if actual.len() != expected_body.len() + 2 * GUARD {
        return Err(format!("{label}: unexpected guarded length {}", actual.len()).into());
    }
    let body = guarded_body(actual, label)?;
    if let Some(pos) = body.iter().zip(expected_body).position(|(a, b)| a != b) {
        return Err(format!(
            "{label}: mismatch at body byte {pos}: got {:#x}, expected {:#x}",
            body[pos], expected_body[pos]
        )
        .into());
    }
    Ok(())
}

fn percentiles(samples: &mut [Duration]) -> (f64, f64, f64) {
    samples.sort_unstable();
    let n = samples.len();
    let us = |i: usize| samples[i].as_secs_f64() * 1e6;
    let p50 = (us((n - 1) / 2) + us(n / 2)) * 0.5;
    let p95 = us((n * 95).div_ceil(100) - 1);
    let max = us(n - 1);
    (p50, p95, max)
}

fn load_route_kernel(raw: &[u8]) -> Result<Authenticated<'_>> {
    let k = if raw.starts_with(b"\x7fELF") {
        Kernel::elf(raw, ".text")?
    } else {
        Kernel::binary(raw)?
    };
    Ok(U32_ROUTE.authenticate(k)?)
}

/// Run direct fixed-address `Gemm::contiguous` products on `B[0]`, `B[64]`, and
/// `B[255]` using the same resident `DagSession` to establish live hardware
/// reference outputs for byte-for-byte comparison against Compact MME.
fn direct_fixed_reference(
    session: &mut DagSession,
    spec: ShapeSpec,
    dataset: &ExactDataset,
    b_bank: ResidentBuffer,
    a_single: ResidentBuffer,
    c_guarded: ResidentBuffer,
) -> Result<Vec<(u16, Vec<u8>)>> {
    let row_bytes = spec.k as usize * spec.width();
    let out_bytes = ROWS as usize * spec.n as usize * 2;
    session.upload_range(a_single, 0, &dataset.a_rows[..ROWS as usize * row_bytes])?;
    let mut results = Vec::new();
    for id in [0u16, 64, 255] {
        let poison = vec![POISON; out_bytes + 2 * GUARD];
        session.upload_range(c_guarded, 0, &poison)?;
        let b_addr = b_bank.address() + u64::from(id) * spec.stride() as u64;
        let a_span = a_single.subspan(0, (ROWS as usize * row_bytes) as u64)?;
        let c_span = c_guarded.subspan(GUARD as u64, out_bytes as u64)?;
        let prog = session.prepare(|_| {
            Ok(vec![Node {
                op: Operation::Gemm(Gemm::contiguous(
                    ROWS,
                    spec.k,
                    spec.n,
                    spec.input,
                    a_span.address(),
                    b_addr,
                    c_span.address(),
                )?),
                after: vec![],
            }])
        })?;
        let rep = session.run(&prog)?;
        if rep.mme_patched != 0 || rep.mme_skipped != 0 || rep.mme_passthrough != 1 {
            return Err(format!("direct fixed reference unexpected MME counters {rep:?}").into());
        }
        let actual = session.download_range(c_guarded, 0, (out_bytes + 2 * GUARD) as u64)?;
        let expected = dataset.expected_c(
            spec,
            ROWS,
            &[(1, spec.input)],
            &[G2cfMmeCompactSlot {
                expert_id: id,
                m_rows: ROWS as u16,
            }],
        );
        check_guarded(
            &actual,
            &expected,
            &format!("direct fixed {} {:?} id={id}", spec.label, spec.input),
        )?;
        results.push((id, actual[GUARD..GUARD + out_bytes].to_vec()));
        session.release(prog)?;
    }
    Ok(results)
}

/// Run the complete resident Compact MME + TPC publication fence qualification
/// and benchmark suite on HL-225 under an exclusive `gaudi-card` lease.
pub fn compact_sweep(route_path: &Path, special_and_h6: Option<(&Path, &Path)>) -> Result<()> {
    compact_sweep_inner(route_path, special_and_h6, false)
}

/// Audit G2R1 across FP8, BF16, zero-row skips and H6 on the same owner.
/// Return to ordinary MMIO for the original throughput and capacity tests.
pub fn compact_report_mixed(route_path: &Path, special: &Path, h6: &Path) -> Result<()> {
    compact_sweep_inner(route_path, Some((special, h6)), true)
}

fn compact_sweep_inner(
    route_path: &Path,
    special_and_h6: Option<(&Path, &Path)>,
    reports: bool,
) -> Result<()> {
    let route_raw = fs::read(route_path)?;
    let route_auth = load_route_kernel(&route_raw)?;
    let special_raw_and_h6 = match special_and_h6 {
        Some((sp, h6p)) => Some((fs::read(sp)?, fs::read(h6p)?)),
        None => None,
    };
    let special_h6 = match &special_raw_and_h6 {
        Some((sp_raw, h6_raw)) => {
            let special_auth = compute::special::authenticate_special(sp_raw)?;
            let coeffs = Coefficients::verify(H6_VERSION, h6_raw)?;
            Some((special_auth, coeffs))
        }
        None => None,
    };

    let t_open = Instant::now();
    let config = DagConfig {
        hbm_bytes: HBM_POOL_BYTES,
        shared_bytes: SHARED_POOL_BYTES,
    };
    let mut session = if reports {
        let mut s = DagSession::open_compact_mme_reports(config)?;
        // Initialize both guards before H6 uses the same private page.
        s.configure_reports(true, true)?;
        s
    } else {
        DagSession::open_compact_mme(config)?
    };
    let open_ms = t_open.elapsed().as_secs_f64() * 1e3;
    if !session.has_compact_mme() {
        return Err("expected Compact MME session".into());
    }
    let staged_route = session.stage_kernel(&route_auth)?;

    let staged_special = if let Some((ref special_auth, ref coeffs)) = special_h6 {
        let t_h6 = Instant::now();
        session.install_h6(coeffs)?;
        println!(
            "H6 installed on Compact MME DagSession in {:.3} ms (192 LUT words verified)",
            t_h6.elapsed().as_secs_f64() * 1e3
        );
        Some(session.stage_kernel(special_auth)?)
    } else {
        None
    };

    // Allocate resident Compact route buffers inside the guaranteed 256 MiB HBM2 window.
    let route_src = session.alloc_hbm(1024)?;
    let route_buf = session.alloc_compact_routes(1024)?; // up to 256 u32 words (zero-initialized below)
    session.upload(route_buf, &[0u8; 1024])?;

    // Allocate all four full 256-matrix strided banks simultaneously in HBM.
    let spec_up_bf16 = ShapeSpec {
        label: "2048x1024",
        k: 2048,
        n: 1024,
        input: Input::Bf16,
    };
    let spec_dn_bf16 = ShapeSpec {
        label: "512x2048",
        k: 512,
        n: 2048,
        input: Input::Bf16,
    };
    let spec_up_fp8 = ShapeSpec {
        label: "2048x1024",
        k: 2048,
        n: 1024,
        input: FP8_NEUTRAL,
    };
    let spec_dn_fp8 = ShapeSpec {
        label: "512x2048",
        k: 512,
        n: 2048,
        input: FP8_NEUTRAL,
    };

    let b_up_bf16 = session.alloc_hbm_aligned(BANKS as u64 * spec_up_bf16.stride() as u64, 4096)?;
    let b_dn_bf16 = session.alloc_hbm_aligned(BANKS as u64 * spec_dn_bf16.stride() as u64, 4096)?;
    let b_up_fp8 = session.alloc_hbm_aligned(BANKS as u64 * spec_up_fp8.stride() as u64, 4096)?;
    let b_dn_fp8 = session.alloc_hbm_aligned(BANKS as u64 * spec_dn_fp8.stride() as u64, 4096)?;

    // Allocate resident A and guarded C buffers (large enough for 64×8 AND 17×16 sweeps).
    let a_up_buf = session.alloc_hbm(64 * 16 * 2048 * 2)?;
    let a_dn_buf = session.alloc_hbm(64 * 16 * 512 * 2)?;
    let c_up_guarded = session.alloc_hbm(64 * 16 * 1024 * 2 + 2 * GUARD as u64)?;
    let c_dn_guarded = session.alloc_hbm(64 * 16 * 2048 * 2 + 2 * GUARD as u64)?;
    let a_direct = session.alloc_hbm(16 * 2048 * 2)?;
    let c_direct_guarded = session.alloc_hbm(16 * 2048 * 2 + 2 * GUARD as u64)?;

    // Stock bypass + optional H6-TPC SRAM buffers (proving full 48 MiB SRAM + H6 coexistence).
    let stock_a = session.alloc_hbm(24 * 64 * 2)?;
    let stock_b = session.alloc_hbm(64 * 64 * 2)?;
    let sram_f32_in = session.alloc_sram(24 * 64 * 4 + 2 * GUARD as u64)?;
    let sram_tanh = session.alloc_sram(24 * 64 * 4 + 2 * GUARD as u64)?;
    let sram_rsqrt = session.alloc_sram(24 * 64 * 4 + 2 * GUARD as u64)?;
    let sram_sqrt = session.alloc_sram(24 * 64 * 4 + 2 * GUARD as u64)?;
    let canary_a = session.alloc_hbm(16 * 2048 * 2)?;
    let canary_c_guarded = session.alloc_hbm(16 * 1024 * 2 + 2 * GUARD as u64)?;

    println!(
        "Compact MME DagSession open={open_ms:.3} ms, HBM remaining={} MiB, SRAM remaining={} MiB",
        session.hbm_remaining() >> 20,
        session.sram_remaining() >> 20
    );

    let ds_up_bf16 = build_dataset(spec_up_bf16);
    let ds_dn_bf16 = build_dataset(spec_dn_bf16);
    let ds_up_fp8 = build_dataset(spec_up_fp8);
    let ds_dn_fp8 = build_dataset(spec_dn_fp8);

    let t_up = Instant::now();
    ds_up_bf16.upload_bank(&mut session, b_up_bf16, spec_up_bf16, BANKS)?;
    ds_dn_bf16.upload_bank(&mut session, b_dn_bf16, spec_dn_bf16, BANKS)?;
    ds_up_fp8.upload_bank(&mut session, b_up_fp8, spec_up_fp8, BANKS)?;
    ds_dn_fp8.upload_bank(&mut session, b_dn_fp8, spec_dn_fp8, BANKS)?;
    println!(
        "Uploaded four 256-matrix strided banks (2.25 GiB payload, 4 KiB gaps) in {:.3} ms",
        t_up.elapsed().as_secs_f64() * 1e3
    );

    // 1. Direct fixed-address hardware baselines for IDs 0, 64, 255 on BOTH geometries and precisions.
    let direct_up_bf16 = direct_fixed_reference(
        &mut session,
        spec_up_bf16,
        &ds_up_bf16,
        b_up_bf16,
        a_direct,
        c_direct_guarded,
    )?;
    let direct_dn_bf16 = direct_fixed_reference(
        &mut session,
        spec_dn_bf16,
        &ds_dn_bf16,
        b_dn_bf16,
        a_direct,
        c_direct_guarded,
    )?;
    let direct_up_fp8 = direct_fixed_reference(
        &mut session,
        spec_up_fp8,
        &ds_up_fp8,
        b_up_fp8,
        a_direct,
        c_direct_guarded,
    )?;
    let direct_dn_fp8 = direct_fixed_reference(
        &mut session,
        spec_dn_fp8,
        &ds_dn_fp8,
        b_dn_fp8,
        a_direct,
        c_direct_guarded,
    )?;
    println!(
        "PASS direct fixed-address baselines for IDs 0, 64, 255 (2048x1024 & 512x2048, BF16 & FP8)"
    );

    // Reuse the same 256-byte device publication across both projections.
    let base_64 = mixed_64_template();
    let base_64_bytes = encode_slots(&base_64);
    session.upload_range(route_src, 0, &base_64_bytes)?;
    session.upload_range(route_src, 256, &base_64_bytes)?; // second copy for 128-slot fused test

    let routes_64 = route_buf.subspan(0, 256)?;
    let src_64 = route_src.subspan(0, 256)?;

    let tpc_1chunk = IndexSpace {
        base: [0; 5],
        grid: [1, 1, 1, 1, 1],
        box_size: [1; 5],
        first_tpc: 0,
    };

    for (tag, spec_up, ds_up, b_up, direct_up, spec_dn, ds_dn, b_dn, direct_dn) in [
        (
            "BF16",
            spec_up_bf16,
            &ds_up_bf16,
            b_up_bf16,
            &direct_up_bf16,
            spec_dn_bf16,
            &ds_dn_bf16,
            b_dn_bf16,
            &direct_dn_bf16,
        ),
        (
            "FP8-143",
            spec_up_fp8,
            &ds_up_fp8,
            b_up_fp8,
            &direct_up_fp8,
            spec_dn_fp8,
            &ds_dn_fp8,
            b_dn_fp8,
            &direct_dn_fp8,
        ),
    ] {
        let a_up_bytes = ds_up.build_a(spec_up, SLOTS, ROWS);
        let a_dn_bytes = ds_dn.build_a(spec_dn, SLOTS, ROWS);
        session.upload_range(a_up_buf, 0, &a_up_bytes)?;
        session.upload_range(a_dn_buf, 0, &a_dn_bytes)?;
        let a_up_span = a_up_buf.subspan(0, a_up_bytes.len() as u64)?;
        let a_dn_span = a_dn_buf.subspan(0, a_dn_bytes.len() as u64)?;
        let c_up_len = SLOTS as usize * ROWS as usize * spec_up.n as usize * 2;
        let c_dn_len = SLOTS as usize * ROWS as usize * spec_dn.n as usize * 2;
        let c_up_span = c_up_guarded.subspan(GUARD as u64, c_up_len as u64)?;
        let c_dn_span = c_dn_guarded.subspan(GUARD as u64, c_dn_len as u64)?;

        let prog_down = session.prepare(|binder| {
            let train = binder.compact_train(
                spec_dn.k,
                spec_dn.n,
                ROWS,
                SLOTS,
                &[(SLOTS, spec_dn.input)],
                a_dn_span,
                b_dn.span(),
                BANKS,
                spec_dn.stride() as u32,
                c_dn_span,
                routes_64,
            )?;
            Ok(vec![Node {
                op: Operation::CompactMme(train),
                after: vec![],
            }])
        })?;

        let deltas = [0u32, 32, 64, 96, 128, 160, 192, 224, 255];
        let mut progs_up = Vec::new();
        for &delta in &deltas {
            let prog = session.prepare(|binder| {
                let tpc = binder.tpc_launch(
                    staged_route,
                    &route_auth,
                    &[
                        Tensor::dense(src_64, &[64, 1])?,
                        Tensor::dense(routes_64, &[64, 1])?,
                    ],
                    &[delta, 255],
                    tpc_1chunk,
                    Cache::Prefetch,
                )?;
                let train = binder.compact_train(
                    spec_up.k,
                    spec_up.n,
                    ROWS,
                    SLOTS,
                    &[(SLOTS, spec_up.input)],
                    a_up_span,
                    b_up.span(),
                    BANKS,
                    spec_up.stride() as u32,
                    c_up_span,
                    routes_64,
                )?;
                Ok(vec![
                    Node {
                        op: Operation::Tpc(tpc),
                        after: vec![],
                    },
                    Node {
                        op: Operation::CompactMme(train),
                        after: vec![0],
                    },
                ])
            })?;
            progs_up.push(prog);
        }

        // A stale initial publication safely skips all slots and fails the counters.
        session.upload_range(route_buf, 0, &[0u8; 256])?;
        for (&delta, prog_up) in deltas.iter().zip(&progs_up) {
            session.upload_range(c_up_guarded, 0, &vec![POISON; c_up_len + 2 * GUARD])?;
            session.upload_range(c_dn_guarded, 0, &vec![POISON; c_dn_len + 2 * GUARD])?;

            let rep_up = session.run(prog_up)?;
            if rep_up.mme_patched != 35 || rep_up.mme_skipped != 29 || rep_up.mme_passthrough != 0 {
                return Err(format!("{tag} delta={delta} up counters {rep_up:?}").into());
            }
            let rep_dn = session.run(&prog_down)?;
            if rep_dn.mme_patched != 35 || rep_dn.mme_skipped != 29 || rep_dn.mme_passthrough != 0 {
                return Err(format!("{tag} delta={delta} down counters {rep_dn:?}").into());
            }

            let expected_routes = transform_routes(&base_64, delta, 255);
            let live_routes = session.download_range(route_buf, 0, 256)?;
            if live_routes != encode_slots(&expected_routes) {
                return Err(format!("{tag} delta={delta} TPC route buffer mismatch").into());
            }
            let act_up = session.download_range(c_up_guarded, 0, (c_up_len + 2 * GUARD) as u64)?;
            let act_dn = session.download_range(c_dn_guarded, 0, (c_dn_len + 2 * GUARD) as u64)?;
            let exp_up =
                ds_up.expected_c(spec_up, ROWS, &[(SLOTS, spec_up.input)], &expected_routes);
            let exp_dn =
                ds_dn.expected_c(spec_dn, ROWS, &[(SLOTS, spec_dn.input)], &expected_routes);
            check_guarded(&act_up, &exp_up, &format!("{tag} delta={delta} 2048x1024"))?;
            check_guarded(&act_dn, &exp_dn, &format!("{tag} delta={delta} 512x2048"))?;

            // Cross-check active slots matching IDs 0, 64, 255 byte-for-byte against
            // direct fixed-address hardware outputs (slot 0 uses rows 0..8, matching the reference).
            if let Some(slot0_route) = expected_routes.first() {
                for (direct_id, direct_bytes) in direct_up {
                    if *direct_id == slot0_route.expert_id {
                        let cmp_bytes = slot0_route.m_rows as usize * spec_up.n as usize * 2;
                        if act_up[GUARD..GUARD + cmp_bytes] != direct_bytes[..cmp_bytes] {
                            return Err(format!(
                                "{tag} delta={delta} up slot 0 differs from direct fixed id={direct_id}"
                            )
                            .into());
                        }
                    }
                }
                for (direct_id, direct_bytes) in direct_dn {
                    if *direct_id == slot0_route.expert_id {
                        let cmp_bytes = slot0_route.m_rows as usize * spec_dn.n as usize * 2;
                        if act_dn[GUARD..GUARD + cmp_bytes] != direct_bytes[..cmp_bytes] {
                            return Err(format!(
                                "{tag} delta={delta} down slot 0 differs from direct fixed id={direct_id}"
                            )
                            .into());
                        }
                    }
                }
            }
        }
        for p in progs_up {
            session.verify_program(&p)?;
            session.release(p)?;
        }
        session.verify_program(&prog_down)?;
        session.release(prog_down)?;
        println!(
            "PASS {tag} 9 TPC publications (all 256 IDs; zero-row skips; shared route_buf reused across 2048x1024 & 512x2048)"
        );
    }

    // 3. Full height sweep (0..=16) with multi-run hardware FP8 biases (0x77, 0xb7, 0x73) on BOTH shapes.
    let sweep_routes = sweep_17_template();
    session.upload_range(route_buf, 0, &encode_slots(&sweep_routes))?;
    let sweep_runs = [(6, FP8_NEUTRAL), (12, FP8_DOWN), (SWEEP_SLOTS, FP8_UP)];
    for (spec, ds, b_buf, a_buf, c_buf) in [
        (spec_up_fp8, &ds_up_fp8, b_up_fp8, a_up_buf, c_up_guarded),
        (spec_dn_fp8, &ds_dn_fp8, b_dn_fp8, a_dn_buf, c_dn_guarded),
    ] {
        let a_bytes = ds.build_a(spec, SWEEP_SLOTS, SWEEP_ROWS);
        session.upload_range(a_buf, 0, &a_bytes)?;
        let c_len = SWEEP_SLOTS as usize * SWEEP_ROWS as usize * spec.n as usize * 2;
        session.upload_range(c_buf, 0, &vec![POISON; c_len + 2 * GUARD])?;
        let a_span = a_buf.subspan(0, a_bytes.len() as u64)?;
        let c_span = c_buf.subspan(GUARD as u64, c_len as u64)?;
        let r_span = route_buf.subspan(0, u64::from(SWEEP_SLOTS * 4))?;
        let prog = session.prepare(|binder| {
            let train = binder.compact_train(
                spec.k,
                spec.n,
                SWEEP_ROWS,
                SWEEP_SLOTS,
                &sweep_runs,
                a_span,
                b_buf.span(),
                BANKS,
                spec.stride() as u32,
                c_span,
                r_span,
            )?;
            Ok(vec![Node {
                op: Operation::CompactMme(train),
                after: vec![],
            }])
        })?;
        let rep = session.run(&prog)?;
        if rep.mme_patched != 16 || rep.mme_skipped != 1 || rep.mme_passthrough != 0 {
            return Err(format!("FP8 bias sweep {} counters {rep:?}", spec.label).into());
        }
        let actual = session.download_range(c_buf, 0, (c_len + 2 * GUARD) as u64)?;
        let expected = ds.expected_c(spec, SWEEP_ROWS, &sweep_runs, &sweep_routes);
        check_guarded(
            &actual,
            &expected,
            &format!("FP8 0..=16 bias sweep {}", spec.label),
        )?;
        session.release(prog)?;
    }
    println!(
        "PASS 17-slot height sweep (0..=16) + FP8 biases (0x77, 0xb7, 0x73) on 2048x1024 & 512x2048"
    );

    // 4. Single-publication multi-projection + stock Fp32Gemm bypass [+ mixed H6-TPC special.bin].
    {
        // Prepare exact positive BF16 inputs for stock Fp32Gemm [24, 64] x [64, 64] -> SRAM F32 [24, 64].
        let mut a_mix = Vec::with_capacity(24 * 64 * 2);
        let mut a_vals = Vec::with_capacity(24 * 64);
        for r in 0..24 {
            for c in 0..64 {
                let v = (((r * 64 + c) * 19) % 48 + 1) as f32 / 16.0;
                a_vals.push(v);
                a_mix.extend_from_slice(&v.to_le_bytes()[2..]);
            }
        }
        let mut b_vals = vec![0.0f32; 64 * 64];
        for c in 0..64 {
            b_vals[c * 64 + c] = 0.5;
            b_vals[((c + 1) % 64) * 64 + c] = 0.5;
        }
        let mut b_mix = Vec::with_capacity(64 * 64 * 2);
        for &v in &b_vals {
            b_mix.extend_from_slice(&v.to_le_bytes()[2..]);
        }
        let mut x_ref = Vec::with_capacity(24 * 64);
        for r in 0..24 {
            for c in 0..64 {
                x_ref.push(0.5 * a_vals[r * 64 + c] + 0.5 * a_vals[r * 64 + ((c + 1) % 64)]);
            }
        }
        session.upload(stock_a, &a_mix)?;
        session.upload(stock_b, &b_mix)?;

        let a_up_bytes = ds_up_bf16.build_a(spec_up_bf16, SLOTS, ROWS);
        let a_dn_bytes = ds_dn_bf16.build_a(spec_dn_bf16, SLOTS, ROWS);
        session.upload_range(a_up_buf, 0, &a_up_bytes)?;
        session.upload_range(a_dn_buf, 0, &a_dn_bytes)?;
        let a_up_span = a_up_buf.subspan(0, a_up_bytes.len() as u64)?;
        let a_dn_span = a_dn_buf.subspan(0, a_dn_bytes.len() as u64)?;
        let c_up_len = SLOTS as usize * ROWS as usize * spec_up_bf16.n as usize * 2;
        let c_dn_len = SLOTS as usize * ROWS as usize * spec_dn_bf16.n as usize * 2;
        let c_up_span = c_up_guarded.subspan(GUARD as u64, c_up_len as u64)?;
        let c_dn_span = c_dn_guarded.subspan(GUARD as u64, c_dn_len as u64)?;

        // Slot 128 in route_buf MUST stay zero for the interleaved stock Fp32Gemm passthrough.
        session.upload(route_buf, &[0u8; 1024])?;
        let f32_len = 24 * 64 * 4usize;
        let sram_in_span = sram_f32_in.subspan(GUARD as u64, f32_len as u64)?;
        let sram_t_span = sram_tanh.subspan(GUARD as u64, f32_len as u64)?;
        let sram_r_span = sram_rsqrt.subspan(GUARD as u64, f32_len as u64)?;
        let sram_s_span = sram_sqrt.subspan(GUARD as u64, f32_len as u64)?;

        let stock = Fp32Gemm::new(
            24,
            64,
            64,
            BLayout::Kn,
            Bf16Matrix::new(stock_a.address(), stock_a.bytes(), 64),
            Bf16Matrix::new(stock_b.address(), stock_b.bytes(), 64),
            Fp32Matrix::new(sram_in_span.address(), sram_in_span.bytes(), 64),
        )?;
        // A stock WD leaves a nonzero cursor. The first multi-dispatch DAG
        // must realign it before its producer publishes slot zero.
        let stock_only = session.prepare(|_| {
            Ok(vec![Node {
                op: Operation::Fp32(stock),
                after: vec![],
            }])
        })?;
        let stock_report = session.run(&stock_only)?;
        if stock_report.mme_passthrough != 1 {
            return Err("expected one stock WD before multi-dispatch".into());
        }
        session.release(stock_only)?;

        let fused_multi = session.prepare(|binder| {
            let tpc = binder.tpc_launch(
                staged_route,
                &route_auth,
                &[
                    Tensor::dense(route_src.subspan(0, 512)?, &[64, 2])?,
                    Tensor::dense(route_buf.subspan(0, 512)?, &[64, 2])?,
                ],
                &[64, 255],
                IndexSpace {
                    base: [0; 5],
                    grid: [1, 2, 1, 1, 1],
                    box_size: [1; 5],
                    first_tpc: 0,
                },
                Cache::Prefetch,
            )?;
            let up = binder.compact_train(
                spec_up_bf16.k,
                spec_up_bf16.n,
                ROWS,
                SLOTS,
                &[(SLOTS, Input::Bf16)],
                a_up_span,
                b_up_bf16.span(),
                BANKS,
                spec_up_bf16.stride() as u32,
                c_up_span,
                route_buf.subspan(0, 256)?,
            )?;
            let dn = binder.compact_train(
                spec_dn_bf16.k,
                spec_dn_bf16.n,
                ROWS,
                SLOTS,
                &[(SLOTS, Input::Bf16)],
                a_dn_span,
                b_dn_bf16.span(),
                BANKS,
                spec_dn_bf16.stride() as u32,
                c_dn_span,
                route_buf.subspan(256, 256)?,
            )?;
            let mut nodes = vec![
                Node {
                    op: Operation::Tpc(tpc),
                    after: vec![],
                },
                Node {
                    op: Operation::CompactMme(up),
                    after: vec![0],
                },
                Node {
                    op: Operation::CompactMme(dn),
                    after: vec![0, 1],
                },
                Node {
                    op: Operation::Fp32(stock),
                    after: vec![2],
                },
            ];
            if let (Some(st_sp), Some((sp_auth, _))) = (staged_special, &special_h6) {
                let h6_tpc = binder.tpc_launch(
                    st_sp,
                    sp_auth,
                    &[
                        Tensor::dense(sram_in_span, &[64, 24])?,
                        Tensor::dense(sram_t_span, &[64, 24])?,
                        Tensor::dense(sram_r_span, &[64, 24])?,
                        Tensor::dense(sram_s_span, &[64, 24])?,
                    ],
                    &[],
                    IndexSpace {
                        base: [0; 5],
                        grid: [1, 24, 1, 1, 1],
                        box_size: [1; 5],
                        first_tpc: 0,
                    },
                    Cache::Prefetch,
                )?;
                nodes.push(Node {
                    op: Operation::Tpc(h6_tpc),
                    after: vec![3],
                });
            }
            Ok(nodes)
        })?;

        // Repeat without reconfiguration to exercise the run cursor wrap.
        for iter in 0..2 {
            session.upload_range(c_up_guarded, 0, &vec![POISON; c_up_len + 2 * GUARD])?;
            session.upload_range(c_dn_guarded, 0, &vec![POISON; c_dn_len + 2 * GUARD])?;
            session.upload(sram_f32_in, &vec![POISON; f32_len + 2 * GUARD])?;
            session.upload(sram_tanh, &vec![POISON; f32_len + 2 * GUARD])?;
            session.upload(sram_rsqrt, &vec![POISON; f32_len + 2 * GUARD])?;
            session.upload(sram_sqrt, &vec![POISON; f32_len + 2 * GUARD])?;

            let before = session.completions();
            let rep = if iter == 0 {
                let profile = session.run_sequence_traced(&[&fused_multi])?;
                let run = &profile.runs[0];
                if run.host.reset_submit_to_drain.is_zero()
                    || run.host.mme_reset < run.host.reset_submit_to_drain
                    || run.device.is_none()
                {
                    return Err("missing multi-dispatch reset or device marker".into());
                }
                run.report
            } else {
                session.run(&fused_multi)?
            };
            let expected = fused_multi.increments() + u32::from(iter == 0);
            if rep.compute_increments != expected
                || session.completions()
                    != [
                        before[0] + u64::from(expected),
                        before[1] + u64::from(iter == 0),
                        before[2] + 2 * u64::from(iter == 0) + u64::from(reports),
                    ]
            {
                return Err("unexpected cursor reset or data transfer during resident run".into());
            }
            if rep.mme_patched != 70 || rep.mme_skipped != 58 || rep.mme_passthrough != 1 {
                return Err(format!("fused multi iter {iter} counters {rep:?}").into());
            }
            let routes_exp = transform_routes(&base_64, 64, 255);
            let act_up = session.download_range(c_up_guarded, 0, (c_up_len + 2 * GUARD) as u64)?;
            let act_dn = session.download_range(c_dn_guarded, 0, (c_dn_len + 2 * GUARD) as u64)?;
            check_guarded(
                &act_up,
                &ds_up_bf16.expected_c(spec_up_bf16, ROWS, &[(SLOTS, Input::Bf16)], &routes_exp),
                "fused multi 2048x1024",
            )?;
            check_guarded(
                &act_dn,
                &ds_dn_bf16.expected_c(spec_dn_bf16, ROWS, &[(SLOTS, Input::Bf16)], &routes_exp),
                "fused multi 512x2048",
            )?;
            let f32_raw = session.download(sram_f32_in)?;
            let mut f32_exp = Vec::with_capacity(f32_len);
            for &v in &x_ref {
                f32_exp.extend_from_slice(&v.to_le_bytes());
            }
            check_guarded(&f32_raw, &f32_exp, "fused multi stock Fp32Gemm")?;

            if staged_special.is_some() {
                for (name, buf, f_ref) in [
                    ("tanh", sram_tanh, (|x: f64| x.tanh()) as fn(f64) -> f64),
                    (
                        "rsqrt",
                        sram_rsqrt,
                        (|x: f64| 1.0 / x.sqrt()) as fn(f64) -> f64,
                    ),
                    ("sqrt", sram_sqrt, (|x: f64| x.sqrt()) as fn(f64) -> f64),
                ] {
                    let raw = session.download(buf)?;
                    if raw[..GUARD]
                        .iter()
                        .chain(&raw[raw.len() - GUARD..])
                        .any(|&b| b != POISON)
                    {
                        return Err(format!("fused multi H6 {name} guard corrupted").into());
                    }
                    let mut max_ulp = 0u32;
                    for (got_bytes, &x) in raw[GUARD..GUARD + f32_len].chunks_exact(4).zip(&x_ref) {
                        let got = f32::from_le_bytes(got_bytes.try_into().unwrap());
                        let exp = f_ref(f64::from(x)) as f32;
                        let ulp = got.to_bits().abs_diff(exp.to_bits());
                        max_ulp = max_ulp.max(ulp);
                    }
                    if max_ulp > 2 {
                        return Err(format!("fused multi H6 {name} max ULP {max_ulp} > 2").into());
                    }
                }
            }
        }
        session.verify_program(&fused_multi)?;
        session.release(fused_multi)?;
        if reports {
            session.set_mme_completion_reports(false)?;
            println!(
                "PASS G2R1 + independent MMIO including FP8, BF16, zero-row skips, stock, H6 and trace"
            );
        }
        if let (Some(staged), Some((special, _))) = (staged_special, &special_h6) {
            transitions::Fixture {
                route: (staged_route, &route_auth),
                special: (staged, special),
                stock_inputs: [stock_a, stock_b],
                stock_reference: &x_ref,
                projections: [
                    (spec_up_bf16, &ds_up_bf16, a_up_span, b_up_bf16),
                    (spec_dn_bf16, &ds_dn_bf16, a_dn_span, b_dn_bf16),
                ],
            }
            .run(&mut session)?;
        }
        println!(
            "PASS single-publication multi-projection (TPC -> 2048x1024 + 512x2048 + stock Fp32Gemm{}) x2",
            if staged_special.is_some() {
                " + H6-TPC special.bin"
            } else {
                ""
            }
        );
    }

    // 5. Timed Benchmarks (128 measured runs per arm; separate wall us/WD, GB/s, doorbell & submit-to-drain).
    println!(
        "--- Benchmarks ({TIMED} runs, 64 WDs = 35 active mixed heights 1..8 + 29 empty, 256-matrix bank) ---"
    );
    for (spec, ds, b_buf, a_buf, c_buf) in [
        (spec_up_bf16, &ds_up_bf16, b_up_bf16, a_up_buf, c_up_guarded),
        (spec_dn_bf16, &ds_dn_bf16, b_dn_bf16, a_dn_buf, c_dn_guarded),
        (spec_up_fp8, &ds_up_fp8, b_up_fp8, a_up_buf, c_up_guarded),
        (spec_dn_fp8, &ds_dn_fp8, b_dn_fp8, a_dn_buf, c_dn_guarded),
    ] {
        let a_bytes = ds.build_a(spec, SLOTS, ROWS);
        session.upload_range(a_buf, 0, &a_bytes)?;
        let a_span = a_buf.subspan(0, a_bytes.len() as u64)?;
        let c_len = SLOTS as usize * ROWS as usize * spec.n as usize * 2;
        let c_span = c_buf.subspan(GUARD as u64, c_len as u64)?;
        let weight_bytes_per_run = 35.0 * spec.matrix_bytes() as f64;

        for (arm, include_tpc) in [("TPC-fenced", true), ("route-reused", false)] {
            if !include_tpc {
                session.upload_range(
                    route_buf,
                    0,
                    &encode_slots(&transform_routes(&base_64, 64, 255)),
                )?;
            }
            let prog = session.prepare(|binder| {
                let train = binder.compact_train(
                    spec.k,
                    spec.n,
                    ROWS,
                    SLOTS,
                    &[(SLOTS, spec.input)],
                    a_span,
                    b_buf.span(),
                    BANKS,
                    spec.stride() as u32,
                    c_span,
                    routes_64,
                )?;
                if include_tpc {
                    let tpc = binder.tpc_launch(
                        staged_route,
                        &route_auth,
                        &[
                            Tensor::dense(src_64, &[64, 1])?,
                            Tensor::dense(routes_64, &[64, 1])?,
                        ],
                        &[64, 255],
                        tpc_1chunk,
                        Cache::Prefetch,
                    )?;
                    Ok(vec![
                        Node {
                            op: Operation::Tpc(tpc),
                            after: vec![],
                        },
                        Node {
                            op: Operation::CompactMme(train),
                            after: vec![0],
                        },
                    ])
                } else {
                    Ok(vec![Node {
                        op: Operation::CompactMme(train),
                        after: vec![],
                    }])
                }
            })?;

            for _ in 0..WARMUP {
                session.run(&prog)?;
            }
            session.upload_range(c_buf, 0, &vec![POISON; c_len + 2 * GUARD])?;
            let mut bells = Vec::with_capacity(TIMED);
            let mut drains = Vec::with_capacity(TIMED);
            let mut calls = Vec::with_capacity(TIMED);
            for _ in 0..TIMED {
                let start = Instant::now();
                let rep = session.run(&prog)?;
                calls.push(start.elapsed());
                if rep.mme_patched != 35 || rep.mme_skipped != 29 || rep.mme_passthrough != 0 {
                    return Err(format!("bench {} {arm} counters {rep:?}", spec.label).into());
                }
                bells.push(rep.doorbell);
                drains.push(rep.submit_to_drain);
            }
            let (call_p50, call_p95, _) = percentiles(&mut calls);
            let (bell_p50, bell_p95, bell_max) = percentiles(&mut bells);
            let (dr_p50, dr_p95, dr_max) = percentiles(&mut drains);
            let sum_drain_s: f64 = drains.iter().map(Duration::as_secs_f64).sum();
            let us_per_wd = sum_drain_s * 1e6 / (TIMED as f64 * f64::from(SLOTS));
            let gb_s = (weight_bytes_per_run * TIMED as f64) / sum_drain_s / 1e9;
            println!(
                "BENCH {} {:7?} {:12} | drain_us/WD={:.4} GB/s={:7.2} | drain p50/p95/max={:.2}/{:.2}/{:.2} us | bell p50/p95/max={:.3}/{:.3}/{:.3} us | host p50/p95={call_p50:.2}/{call_p95:.2} us",
                spec.label,
                spec.input,
                arm,
                us_per_wd,
                gb_s,
                dr_p50,
                dr_p95,
                dr_max,
                bell_p50,
                bell_p95,
                bell_max,
            );
            if include_tpc && spec.input == Input::Bf16 && spec.k == spec_up_bf16.k {
                resident::compare_runs(
                    &mut session,
                    "Compact TPC-fenced",
                    [&prog; 16],
                    Some((35, 29, 0)),
                )?;
            }
            // Verify final output + guards + program image integrity after timed loop.
            let actual = session.download_range(c_buf, 0, (c_len + 2 * GUARD) as u64)?;
            let expected = ds.expected_c(
                spec,
                ROWS,
                &[(SLOTS, spec.input)],
                &transform_routes(&base_64, 64, 255),
            );
            check_guarded(&actual, &expected, &format!("bench {} {arm}", spec.label))?;
            session.verify_program(&prog)?;
            session.release(prog)?;
        }
    }

    // 6. Explicit mode-0 restore + post-restore stock canary + clean session close.
    session.restore_mme_passthrough()?;
    let pre = session.mme_counters()?.ok_or("missing MME counters")?;
    if pre
        .iter()
        .any(|c| c.mode != 0 || c.flags != 0 || c.fault_code != 0)
    {
        return Err(format!("mode-0 restore verification failed: {pre:#x?}").into());
    }
    session.upload(canary_a, &ds_up_bf16.a_rows)?;
    let canary_len = 16 * 1024 * 2usize;
    session.upload(canary_c_guarded, &vec![POISON; canary_len + 2 * GUARD])?;
    let canary_c_span = canary_c_guarded.subspan(GUARD as u64, canary_len as u64)?;
    let canary = session.prepare(|_| {
        Ok(vec![Node {
            op: Operation::Gemm(Gemm::contiguous(
                16,
                2048,
                1024,
                Input::Bf16,
                canary_a.address(),
                b_up_bf16.address(),
                canary_c_span.address(),
            )?),
            after: vec![],
        }])
    })?;
    // Keep 128 different two-matrix banks live alongside the ordinary MME
    // canary. The producer alternates IDs 0 and 1 in the first slot.
    const PROGRAMS: usize = 128;
    let stride = spec_up_bf16.stride() as u64;
    let output_bytes = ROWS as usize * spec_up_bf16.n as usize * 2;
    let pitch = output_bytes + 2 * GUARD;
    let outputs = session.alloc_hbm((PROGRAMS * pitch) as u64)?;
    session.upload(outputs, &vec![POISON; PROGRAMS * pitch])?;
    let free = session.free_command_pages();
    let prepare = |s: &mut DagSession, i: usize, bank: usize| {
        s.prepare(|binder| {
            let tpc = binder.tpc_launch(
                staged_route,
                &route_auth,
                &[
                    Tensor::dense(src_64, &[64, 1])?,
                    Tensor::dense(routes_64, &[64, 1])?,
                ],
                &[i as u32 & 1, 1],
                tpc_1chunk,
                Cache::Prefetch,
            )?;
            let train = binder.compact_train(
                spec_up_bf16.k,
                spec_up_bf16.n,
                ROWS,
                1,
                &[(1, Input::Bf16)],
                canary_a.subspan(0, u64::from(ROWS * spec_up_bf16.k * 2))?,
                b_up_bf16.subspan(2 * bank as u64 * stride, 2 * stride)?,
                2,
                stride as u32,
                outputs.subspan((i * pitch + GUARD) as u64, output_bytes as u64)?,
                routes_64.subspan(0, 4)?,
            )?;
            Ok(vec![
                Node {
                    op: Operation::Tpc(tpc),
                    after: vec![],
                },
                Node {
                    op: Operation::CompactMme(train),
                    after: vec![0],
                },
            ])
        })
    };
    let mut programs = (0..PROGRAMS)
        .map(|i| prepare(&mut session, i, i))
        .collect::<Result<Vec<_>>>()?;
    let before = session.completions();
    let mut credits = 0u64;
    for (i, p) in programs.iter().cycle().take(PROGRAMS * 2).enumerate() {
        let (routed, stock) = if i < PROGRAMS {
            (session.run(p)?, session.run(&canary)?)
        } else {
            let reports = session.run_sequence(&[p, &canary])?;
            (reports[0], reports[1])
        };
        if routed.mme_patched != 1 || stock.mme_passthrough != 1 {
            return Err("resident capacity sweep activation count mismatch".into());
        }
        credits += u64::from(p.increments() + canary.increments());
    }
    if session.completions() != [before[0] + credits, before[1], before[2]] {
        return Err("resident capacity sweep unexpected compute or transfer credits".into());
    }
    let mut sequence = vec![&canary];
    sequence.extend(programs.iter().take(40));
    sequence.push(&canary);
    resident::check_sequence_trace(&mut session, "Compact switch", &sequence)?;
    let check_output = |bytes: &[u8], id: usize| {
        let expected = ds_up_bf16.expected_c(
            spec_up_bf16,
            ROWS,
            &[(1, Input::Bf16)],
            &[G2cfMmeCompactSlot {
                expert_id: id as u16,
                m_rows: ROWS as u16,
            }],
        );
        check_guarded(bytes, &expected, "resident Compact bank")
    };
    let actual = session.download(outputs)?;
    for (i, p) in programs.iter().enumerate() {
        session.verify_program(p)?;
        check_output(&actual[i * pitch..(i + 1) * pitch], 2 * i + (i & 1))?;
    }
    session.upload_range(outputs, 0, &vec![POISON; 40 * pitch])?;
    session.run_sequence_traced(&sequence)?;
    let traced = session.download(outputs)?;
    if traced != actual {
        return Err("traced Compact bank output or guard mismatch".into());
    }
    // Reclaim only the highest slot. Keep its producer and output, change B.
    let last = PROGRAMS - 1;
    let old = programs.pop().ok_or("missing last Compact program")?;
    let old_commands = old.command_span();
    session.release(old)?;
    let replacement = prepare(&mut session, last, 0)?;
    if replacement.command_span() != old_commands {
        return Err("released command pages were not reused".into());
    }
    session.run(&replacement)?;
    check_output(
        &session.download_range(outputs, (last * pitch) as u64, pitch as u64)?,
        1,
    )?;
    session.verify_program(&replacement)?;
    session.release(replacement)?;
    for p in programs {
        session.release(p)?;
    }
    if session.free_command_pages() != free {
        return Err("resident capacity sweep leaked command pages".into());
    }
    println!(
        "PASS {PROGRAMS} resident Compact programs, two rounds with stock MME, CG=[{credits},0,0], high slot reused"
    );
    if reports {
        session.configure_reports(true, true)?;
    }
    let canary_rep = session.run(&canary)?;
    if canary_rep.mme_patched != 0 || canary_rep.mme_skipped != 0 || canary_rep.mme_passthrough != 1
    {
        return Err(format!("post-restore stock canary counters {canary_rep:?}").into());
    }
    let canary_actual = session.download(canary_c_guarded)?;
    let canary_expected = ds_up_bf16.expected_c(
        spec_up_bf16,
        16,
        &[(1, Input::Bf16)],
        &[G2cfMmeCompactSlot {
            expert_id: 0,
            m_rows: 16,
        }],
    );
    check_guarded(
        &canary_actual,
        &canary_expected,
        "post-restore stock canary",
    )?;
    let post = session.mme_counters()?.ok_or("missing MME counters")?;
    println!(
        "PASS post-restore stock canary {:.3} us, mode=0, faults=0, ARC31/32 totals patch={}/{} skip={}/{} pass={}/{} CG={:?}",
        canary_rep.submit_to_drain.as_secs_f64() * 1e6,
        post[0].patched_count,
        post[1].patched_count,
        post[0].skipped_count,
        post[1].skipped_count,
        post[0].passthrough_count,
        post[1].passthrough_count,
        session.completions()
    );
    session.close()
}
