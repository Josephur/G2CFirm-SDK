// SPDX-License-Identifier: MIT OR Apache-2.0
//! Standalone live verification fixture for persistent resident DAG execution
//! (>32 MiB HBM pool, upload once, alternating table-free and mixed H6-TPC
//! graphs over shared SRAM intermediates, CCB/CG rollover, checked incremental
//! command-page reuse, and selective readback).

use super::*;
use crate::{
    kernel::Kernel,
    packets::dag::Operation,
    tpc::{BF16_ADD, Cache, Coefficients, H6_VERSION, IndexSpace, Tensor},
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Gemm};
use std::time::{Duration, Instant};

const D: usize = 64;
const MIX_ROWS: usize = 24;
const GUARD: usize = 4096;
const POISON: u8 = 0xa5;
const HBM_POOL_BYTES: u64 = 64 << 20;
const SHARED_POOL_BYTES: u64 = 512 << 10;
const BANK_BYTES: usize = 20 << 20; // Two 20 MiB banks = 40 MiB (>32 MiB resident HBM)
const ALTERNATING_PAIRS: usize = 64; // 128 runs -> >1,400 compute CGs & >64 KiB CCB wrap

const BF16_MAT_BYTES: usize = D * D * 2;
const MIX_A_BYTES: usize = MIX_ROWS * D * 2;
const F32_MAT_BYTES: usize = D * D * 4;
const MIX_F32_BYTES: usize = MIX_ROWS * D * 4;
const SLICE_STRIDE: usize = 16384; // 4 KiB aligned + room for 8 KiB matrix + guards

fn xorshift_matrix(seed: u32) -> Vec<i32> {
    let mut state = 0x9ab3_7101 ^ seed;
    (0..D * D)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state % 3) as i32 - 1
        })
        .collect()
}

fn matmul_i32(a: &[i32], b: &[i32]) -> Vec<i32> {
    (0..D * D)
        .map(|i| (0..D).map(|p| a[i / D * D + p] * b[p * D + i % D]).sum())
        .collect()
}

fn encode_bf16_i32(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&(v as f32).to_le_bytes()[2..]);
    }
    out
}

fn encode_bf16_f32(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        let bits = v.to_le_bytes();
        debug_assert_eq!(&bits[..2], &[0, 0], "BF16 test value must be exact");
        out.extend_from_slice(&bits[2..]);
    }
    out
}

fn encode_guarded_f32(vals: &[i32]) -> Vec<u8> {
    let mut out = vec![POISON; GUARD];
    for &v in vals {
        out.extend_from_slice(&(v as f32).to_le_bytes());
    }
    out.resize(out.len() + GUARD, POISON);
    out
}

/// Construct exact BF16 inputs `A_mix` [24, 64] and `B_mix` [64, 64] whose
/// product `X = A_mix * B_mix` is exact in FP32 with strictly positive entries
/// in `[1/16, 3.0]`.
pub(super) fn mix_inputs() -> (Vec<u8>, Vec<u8>, Vec<f32>) {
    let mut a_vals = Vec::with_capacity(MIX_ROWS * D);
    for r in 0..MIX_ROWS {
        for c in 0..D {
            let k = ((r * 64 + c) * 19) % 48 + 1;
            a_vals.push(k as f32 / 16.0);
        }
    }
    let mut b_vals = vec![0.0f32; D * D];
    for c in 0..D {
        b_vals[c * D + c] = 0.5;
        b_vals[((c + 1) % D) * D + c] = 0.5;
    }
    let mut x = Vec::with_capacity(MIX_ROWS * D);
    for r in 0..MIX_ROWS {
        for c in 0..D {
            let v = 0.5 * a_vals[r * D + c] + 0.5 * a_vals[r * D + ((c + 1) % D)];
            x.push(v);
        }
    }
    (encode_bf16_f32(&a_vals), encode_bf16_f32(&b_vals), x)
}

#[allow(clippy::too_many_arguments)]
fn build_diamond(
    binder: &DagBinder<'_>,
    k_add: StagedKernel,
    add_auth: &Authenticated<'_>,
    a_span: Span,
    b_span: Span,
    sram_x: Span,
    sram_t1: Span,
    sram_t2: Span,
    out_span: Span,
) -> Result<Vec<Node>> {
    let d = D as u32;
    let rows = d * d / 128;
    let space = IndexSpace {
        base: [0; 5],
        grid: [1, rows, 1, 1, 1],
        box_size: [1, 2, 1, 1, 1],
        first_tpc: 0,
    };
    let t1 = binder.tpc_launch(
        k_add,
        add_auth,
        &[
            Tensor::dense(sram_x, &[128, rows])?,
            Tensor::dense(sram_t1, &[128, rows])?,
        ],
        &[0x4000], // +2.0 BF16
        space,
        Cache::Prefetch,
    )?;
    let t2 = binder.tpc_launch(
        k_add,
        add_auth,
        &[
            Tensor::dense(sram_x, &[128, rows])?,
            Tensor::dense(sram_t2, &[128, rows])?,
        ],
        &[0xc080], // -4.0 BF16
        space,
        Cache::Resident,
    )?;
    Ok(vec![
        Node {
            op: Operation::Gemm(Gemm::bf16(
                d,
                d,
                d,
                Bf16Matrix::new(a_span.address(), a_span.bytes(), d),
                Bf16Matrix::new(b_span.address(), b_span.bytes(), d),
                Bf16Matrix::new(sram_x.address(), sram_x.bytes(), d),
            )?),
            after: vec![],
        },
        Node {
            op: Operation::Tpc(t1),
            after: vec![0],
        },
        Node {
            op: Operation::Tpc(t2),
            after: vec![0],
        },
        Node {
            op: Operation::Fp32(Fp32Gemm::new(
                d,
                d,
                d,
                BLayout::Kn,
                Bf16Matrix::new(sram_t1.address(), sram_t1.bytes(), d),
                Bf16Matrix::new(sram_t2.address(), sram_t2.bytes(), d),
                Fp32Matrix::new(out_span.address(), out_span.bytes(), d),
            )?),
            after: vec![1, 2],
        },
    ])
}

#[allow(clippy::too_many_arguments)]
fn build_mixed_h6(
    binder: &DagBinder<'_>,
    k_add: StagedKernel,
    add_auth: &Authenticated<'_>,
    k_special: StagedKernel,
    special_auth: &Authenticated<'_>,
    a_mix: Span,
    b_mix: Span,
    a_b: Span,
    b_b: Span,
    sram_f32_in: Span,
    sram_tanh: Span,
    sram_rsqrt: Span,
    sram_sqrt: Span,
    sram_x: Span,
    sram_t1: Span,
    out_span: Span,
) -> Result<Vec<Node>> {
    let d = D as u32;
    let rows = d * d / 128;
    let special_space = IndexSpace {
        base: [0; 5],
        grid: [1, MIX_ROWS as u32, 1, 1, 1],
        box_size: [1; 5],
        first_tpc: 0,
    };
    let add_space = IndexSpace {
        base: [0; 5],
        grid: [1, rows, 1, 1, 1],
        box_size: [1, 2, 1, 1, 1],
        first_tpc: 0,
    };
    let special_launch = binder.tpc_launch(
        k_special,
        special_auth,
        &[
            Tensor::dense(sram_f32_in, &[64, 24])?,
            Tensor::dense(sram_tanh, &[64, 24])?,
            Tensor::dense(sram_rsqrt, &[64, 24])?,
            Tensor::dense(sram_sqrt, &[64, 24])?,
        ],
        &[],
        special_space,
        Cache::Prefetch,
    )?;
    let add_launch = binder.tpc_launch(
        k_add,
        add_auth,
        &[
            Tensor::dense(sram_x, &[128, rows])?,
            Tensor::dense(sram_t1, &[128, rows])?,
        ],
        &[0x4000], // +2.0 BF16
        add_space,
        Cache::Prefetch, // kernel switch from special.bin back to add.bin
    )?;
    Ok(vec![
        Node {
            op: Operation::Fp32(Fp32Gemm::new(
                MIX_ROWS as u32,
                d,
                d,
                BLayout::Kn,
                Bf16Matrix::new(a_mix.address(), a_mix.bytes(), d),
                Bf16Matrix::new(b_mix.address(), b_mix.bytes(), d),
                Fp32Matrix::new(sram_f32_in.address(), sram_f32_in.bytes(), d),
            )?),
            after: vec![],
        },
        Node {
            op: Operation::Gemm(Gemm::bf16(
                d,
                d,
                d,
                Bf16Matrix::new(a_b.address(), a_b.bytes(), d),
                Bf16Matrix::new(b_b.address(), b_b.bytes(), d),
                Bf16Matrix::new(sram_x.address(), sram_x.bytes(), d),
            )?),
            after: vec![],
        },
        Node {
            op: Operation::Tpc(special_launch),
            after: vec![0],
        },
        Node {
            op: Operation::Tpc(add_launch),
            after: vec![1, 2],
        },
        Node {
            op: Operation::Fp32(Fp32Gemm::new(
                d,
                d,
                d,
                BLayout::Kn,
                Bf16Matrix::new(sram_t1.address(), sram_t1.bytes(), d),
                Bf16Matrix::new(sram_x.address(), sram_x.bytes(), d),
                Fp32Matrix::new(out_span.address(), out_span.bytes(), d),
            )?),
            after: vec![2, 3],
        },
    ])
}

pub(super) fn check_h6_output(
    label: &str,
    got: &[u8],
    expected_x: &[f32],
    f: fn(f64) -> f64,
) -> Result<u32> {
    if got.len() != MIX_F32_BYTES + 2 * GUARD {
        return Err(format!("{label} length mismatch").into());
    }
    if got[..GUARD]
        .iter()
        .chain(&got[got.len() - GUARD..])
        .any(|&b| b != POISON)
    {
        return Err(format!("{label} guard modified").into());
    }
    let body = &got[GUARD..got.len() - GUARD];
    let mut max_ulp = 0u32;
    for (i, (&x, chunk)) in expected_x.iter().zip(body.chunks_exact(4)).enumerate() {
        let actual = f32::from_le_bytes(chunk.try_into()?);
        let reference = f(x as f64) as f32;
        let ulp = actual.to_bits().abs_diff(reference.to_bits());
        if !actual.is_finite() || ulp > 4 {
            return Err(format!(
                "{label}[{i}]: x={x} got={actual} expected={reference} ulp={ulp}"
            )
            .into());
        }
        max_ulp = max_ulp.max(ulp);
    }
    Ok(max_ulp)
}

// Keep instrumented samples separate from the paired public API timings.
pub(super) fn compare_runs(
    session: &mut DagSession,
    label: &str,
    programs: [&PreparedDag; 16],
    expected_mme: Option<(u32, u32, u32)>,
) -> Result<()> {
    const TRIALS: usize = 31;
    let before = session.completions();
    let mut credits = 0u64;
    let mut check = |p: &PreparedDag, r: &RunReport| -> Result<()> {
        if r.sobs[..2] != p.counters()
            || r.sobs[2..] != [0; 6]
            || r.compute_increments != p.increments()
            || expected_mme.is_some_and(|v| v != (r.mme_patched, r.mme_skipped, r.mme_passthrough))
        {
            return Err(format!("{label} unexpected report {r:?}").into());
        }
        credits += u64::from(p.increments());
        Ok(())
    };
    let mut phases = Vec::new();
    for _ in 0..TRIALS {
        let (r, p) = session.profile_run(programs[0])?;
        check(programs[0], &r)?;
        phases.push([
            p.validation,
            p.preflight,
            p.mme_setup,
            p.encoding,
            p.submission.saturating_sub(r.submit_to_drain),
            p.counters,
            p.clear_readback,
            p.mme_check,
        ]);
    }
    let mut samples = [Vec::new(), Vec::new()];
    for trial in 0..TRIALS {
        for arm in [trial % 2, 1 - trial % 2] {
            let start = Instant::now();
            let reports = if arm == 0 {
                programs
                    .iter()
                    .map(|p| session.run(p))
                    .collect::<Result<Vec<_>>>()?
            } else {
                session.run_sequence(&programs)?
            };
            let wall = start.elapsed();
            if reports.len() != programs.len() {
                return Err("missing sequence reports".into());
            }
            for (p, r) in programs.iter().zip(&reports) {
                check(p, r)?;
            }
            let drain = reports.iter().map(|r| r.submit_to_drain).sum::<Duration>();
            samples[arm].push([wall, drain, wall - drain].map(|d| d / programs.len() as u32));
        }
    }
    let cg = delta(session.completions(), before);
    if cg != [credits, 0, 0] {
        return Err(format!("{label} sequence CG mismatch {cg:?}").into());
    }
    fn medians<const N: usize>(samples: &mut [[Duration; N]]) -> [f64; N] {
        std::array::from_fn(|i| {
            samples.sort_unstable_by_key(|s| s[i]);
            samples[samples.len() / 2][i].as_secs_f64() * 1e6
        })
    }
    println!(
        "PROFILE {label} first graph p50 us [validate, preflight, MME setup, encode, submit overhead, SOB check, clear+readback, MME check]={:.3?}",
        medians(&mut phases)
    );
    println!(
        "PAIRED {label} {TRIALS} x {} p50 us/graph [wall, drain, outside] run={:.3?} sequence={:.3?} CG={cg:?}",
        programs.len(),
        medians(&mut samples[0]),
        medians(&mut samples[1])
    );
    Ok(())
}

// Measure complete calls separately from setup/readback and check the
// aggregate targets against every immutable plan. No DMA in the sequence.
pub(super) fn check_sequence_trace(
    session: &mut DagSession,
    label: &str,
    programs: &[&PreparedDag],
) -> Result<()> {
    let expected: u64 = programs.iter().map(|p| u64::from(p.increments())).sum();
    let mut samples = Vec::new();
    let mut anchor = None;
    for trial in 0..10 {
        let mut walls = [Duration::ZERO; 3];
        let mut metrics = [0.; 10];
        for i in 0..3 {
            let arm = (trial + i) % 3;
            let before = session.completions();
            if arm == 0 {
                let t = Instant::now();
                session.run_sequence(programs)?;
                walls[arm] = t.elapsed();
            } else {
                let profile = if arm == 1 {
                    session.run_sequence_profiled(programs)?
                } else {
                    session.run_sequence_traced(programs)?
                };
                walls[arm] = profile.wall;
                if profile.runs.len() != programs.len() {
                    return Err("incomplete sequence profile".into());
                }
                for (index, (run, program)) in profile.runs.iter().zip(programs).enumerate() {
                    if run.report.compute_increments != program.increments()
                        || run.report.sobs[..2] != program.counters()
                        || run.device.is_some() != (arm == 2)
                    {
                        return Err("sequence trace report mismatch".into());
                    }
                    let us = |d: Duration| d.as_secs_f64() * 1e6;
                    if let Some(m) = run.device {
                        if m.gap_ticks.is_some() != (index > 0) {
                            return Err("missing marker gap".into());
                        }
                        metrics[8] += m.span_ticks as f64 / 50.;
                        metrics[9] += m.gap_ticks.unwrap_or_default() as f64 / 50.;
                    } else {
                        metrics[0] += us(run.report.submit_to_drain);
                        metrics[1] += us(run.host.mme_apply);
                        metrics[2] += us(run.host.mme_reset);
                        metrics[3] += us(run.host.mme_check);
                        metrics[4] += us(run.host.preflight);
                        metrics[5] += us(run.host.counters);
                        metrics[6] += us(run.host.clear_readback);
                        metrics[7] += us(run.host.mme_setup - run.host.mme_apply - run.host.mme_reset);
                    }
                }
                if arm == 2 {
                    let first = profile.runs[0].device.unwrap().start;
                    if let Some((t0, ticks)) = anchor {
                        let secs = profile.started.duration_since(t0).as_secs_f64();
                        let mhz = first.wrapping_sub(ticks) as f64 / secs / 1e6;
                        if !(49.5..50.5).contains(&mhz) {
                            return Err(
                                format!("unexpected sequence marker clock {mhz} MHz").into()
                            );
                        }
                        println!("CLOCK {label} {mhz:.4} MHz over {:.2} ms", secs * 1e3);
                        anchor = None;
                    } else if trial == 0 {
                        anchor = Some((profile.started, first));
                        std::thread::sleep(Duration::from_millis(50));
                    }
                }
            }
            let transfers = if arm == 2 { [1, 2] } else { [0, 0] };
            if delta(session.completions(), before) != [expected, transfers[0], transfers[1]] {
                return Err("unexpected sequence trace credits".into());
            }
        }
        if trial > 0 {
            let mut row = walls.map(|d| d.as_secs_f64() * 1e6).to_vec();
            row.extend(metrics);
            samples.push(row);
        }
    }
    let medians: [f64; 13] = std::array::from_fn(|i| {
        samples.sort_by(|a, b| a[i].total_cmp(&b[i]));
        samples[samples.len() / 2][i]
    });
    println!(
        "SEQUENCE {label} n={} CG={expected} p50 us [plain, profiled, marked, drain, apply, reset, ARC check, preflight, SOB check, clear, other setup, device spans, gaps]={medians:.3?}",
        programs.len()
    );
    Ok(())
}

/// Run the standalone persistent resident DAG + mixed H6 verification under
/// one exclusive card lease.
pub fn resident_sweep(add_path: &Path, special_path: &Path, table_path: &Path) -> Result<()> {
    let total_start = Instant::now();

    // 1. Offline authentication and H6 SHA-256 verification before opening card.
    let add_raw = fs::read(add_path)?;
    let add_kernel = if add_raw.starts_with(b"\x7fELF") {
        Kernel::elf(&add_raw, ".text")?
    } else {
        Kernel::binary(&add_raw)?
    };
    let add_auth = BF16_ADD.authenticate(add_kernel)?;
    if add_auth.needs_h6() {
        return Err("expected table-free add kernel".into());
    }
    let special_raw = fs::read(special_path)?;
    let special_auth = compute::special::authenticate_special(&special_raw)?;
    let table_raw = fs::read(table_path)?;
    let hash_start = Instant::now();
    let h6_coeffs = Coefficients::verify(H6_VERSION, &table_raw)?;
    let h6_hash_time = hash_start.elapsed();

    // 2. Acquire exclusive persistent resident DAG owner (>32 MiB HBM).
    let open_start = Instant::now();
    let mut session = DagSession::open(DagConfig {
        hbm_bytes: HBM_POOL_BYTES,
        shared_bytes: SHARED_POOL_BYTES,
    })?;
    let open_time = open_start.elapsed();
    if session.has_h6() {
        return Err("fresh DagSession unexpectedly had H6".into());
    }

    // 3. Allocate >40 MiB resident HBM buffers + shared guarded SRAM intermediates.
    let bank_lo = session.alloc_hbm_aligned(BANK_BYTES as u64, GUARD as u64)?;
    let bank_hi = session.alloc_hbm_aligned(BANK_BYTES as u64, GUARD as u64)?;
    let out_a_buf = session.alloc_hbm_aligned((F32_MAT_BYTES + 2 * GUARD) as u64, GUARD as u64)?;
    let out_b_buf = session.alloc_hbm_aligned((F32_MAT_BYTES + 2 * GUARD) as u64, GUARD as u64)?;
    let out_c_buf = session.alloc_hbm_aligned((F32_MAT_BYTES + 2 * GUARD) as u64, GUARD as u64)?;
    let total_resident_hbm = bank_lo.bytes()
        + bank_hi.bytes()
        + out_a_buf.bytes()
        + out_b_buf.bytes()
        + out_c_buf.bytes();
    if total_resident_hbm <= 32 << 20 {
        return Err("resident HBM dataset did not exceed 32 MiB".into());
    }

    let sram_x_buf = session.alloc_sram_aligned((BF16_MAT_BYTES + 2 * GUARD) as u64, GUARD as u64)?;
    let sram_t1_buf = session.alloc_sram_aligned((BF16_MAT_BYTES + 2 * GUARD) as u64, GUARD as u64)?;
    let sram_t2_buf = session.alloc_sram_aligned((BF16_MAT_BYTES + 2 * GUARD) as u64, GUARD as u64)?;
    let sram_f32_in_buf =
        session.alloc_sram_aligned((MIX_F32_BYTES + 2 * GUARD) as u64, GUARD as u64)?;
    let sram_tanh_buf =
        session.alloc_sram_aligned((MIX_F32_BYTES + 2 * GUARD) as u64, GUARD as u64)?;
    let sram_rsqrt_buf =
        session.alloc_sram_aligned((MIX_F32_BYTES + 2 * GUARD) as u64, GUARD as u64)?;
    let sram_sqrt_buf =
        session.alloc_sram_aligned((MIX_F32_BYTES + 2 * GUARD) as u64, GUARD as u64)?;

    // Place Graph A inputs near start of bank_lo and Graph B/C inputs near the
    // end of bank_hi (>38 MiB into the HBM allocation, strictly above 32 MiB!).
    let hi_offset = (BANK_BYTES - 6 * SLICE_STRIDE) as u64;
    let a0_span = bank_lo.subspan(GUARD as u64, BF16_MAT_BYTES as u64)?;
    let b0_span = bank_lo.subspan((SLICE_STRIDE + GUARD) as u64, BF16_MAT_BYTES as u64)?;
    let a_mix_span = bank_hi.subspan(hi_offset + GUARD as u64, MIX_A_BYTES as u64)?;
    let b_mix_span =
        bank_hi.subspan(hi_offset + SLICE_STRIDE as u64 + GUARD as u64, BF16_MAT_BYTES as u64)?;
    let a_b_span = bank_hi.subspan(
        hi_offset + 2 * SLICE_STRIDE as u64 + GUARD as u64,
        BF16_MAT_BYTES as u64,
    )?;
    let b_b_span = bank_hi.subspan(
        hi_offset + 3 * SLICE_STRIDE as u64 + GUARD as u64,
        BF16_MAT_BYTES as u64,
    )?;
    let a_c_span = bank_hi.subspan(
        hi_offset + 4 * SLICE_STRIDE as u64 + GUARD as u64,
        BF16_MAT_BYTES as u64,
    )?;

    let body = |buf: ResidentBuffer| buf.subspan(GUARD as u64, buf.bytes() - 2 * GUARD as u64);
    let out_a = body(out_a_buf)?;
    let out_b = body(out_b_buf)?;
    let out_c = body(out_c_buf)?;
    let sram_x = body(sram_x_buf)?;
    let sram_t1 = body(sram_t1_buf)?;
    let sram_t2 = body(sram_t2_buf)?;
    let sram_f32_in = body(sram_f32_in_buf)?;
    let sram_tanh = body(sram_tanh_buf)?;
    let sram_rsqrt = body(sram_rsqrt_buf)?;
    let sram_sqrt = body(sram_sqrt_buf)?;

    // Build deterministic host reference data.
    let a0 = xorshift_matrix(1);
    let b0 = xorshift_matrix(2);
    let x_a = matmul_i32(&a0, &b0);
    let t1_a: Vec<i32> = x_a.iter().map(|&v| v + 2).collect();
    let t2_a: Vec<i32> = x_a.iter().map(|&v| v - 4).collect();
    let expected_out_a = encode_guarded_f32(&matmul_i32(&t1_a, &t2_a));

    let a_b = xorshift_matrix(3);
    let b_b = xorshift_matrix(4);
    let x_b = matmul_i32(&a_b, &b_b);
    let t1_b: Vec<i32> = x_b.iter().map(|&v| v + 2).collect();
    let expected_out_b = encode_guarded_f32(&matmul_i32(&t1_b, &x_b));

    let a_c = xorshift_matrix(5);
    let x_c = matmul_i32(&a_c, &b0);
    let t1_c: Vec<i32> = x_c.iter().map(|&v| v + 2).collect();
    let t2_c: Vec<i32> = x_c.iter().map(|&v| v - 4).collect();
    let expected_out_c = encode_guarded_f32(&matmul_i32(&t1_c, &t2_c));

    let (a_mix_bytes, b_mix_bytes, expected_mix_x) = mix_inputs();
    let a0_bytes = encode_bf16_i32(&a0);
    let b0_bytes = encode_bf16_i32(&b0);
    let a_b_bytes = encode_bf16_i32(&a_b);
    let b_b_bytes = encode_bf16_i32(&b_b);
    let a_c_bytes = encode_bf16_i32(&a_c);

    let mut bank_lo_data = vec![POISON; BANK_BYTES];
    bank_lo_data[GUARD..GUARD + BF16_MAT_BYTES].copy_from_slice(&a0_bytes);
    bank_lo_data[SLICE_STRIDE + GUARD..SLICE_STRIDE + GUARD + BF16_MAT_BYTES]
        .copy_from_slice(&b0_bytes);

    let mut bank_hi_data = vec![POISON; BANK_BYTES];
    let hi = hi_offset as usize;
    bank_hi_data[hi + GUARD..hi + GUARD + MIX_A_BYTES].copy_from_slice(&a_mix_bytes);
    bank_hi_data[hi + SLICE_STRIDE + GUARD..hi + SLICE_STRIDE + GUARD + BF16_MAT_BYTES]
        .copy_from_slice(&b_mix_bytes);
    bank_hi_data[hi + 2 * SLICE_STRIDE + GUARD..hi + 2 * SLICE_STRIDE + GUARD + BF16_MAT_BYTES]
        .copy_from_slice(&a_b_bytes);
    bank_hi_data[hi + 3 * SLICE_STRIDE + GUARD..hi + 3 * SLICE_STRIDE + GUARD + BF16_MAT_BYTES]
        .copy_from_slice(&b_b_bytes);
    bank_hi_data[hi + 4 * SLICE_STRIDE + GUARD..hi + 4 * SLICE_STRIDE + GUARD + BF16_MAT_BYTES]
        .copy_from_slice(&a_c_bytes);

    // 4. Upload all resident buffers ONCE (outside the timed execution path).
    let upload_start = Instant::now();
    session.upload(bank_lo, &bank_lo_data)?;
    session.upload(bank_hi, &bank_hi_data)?;
    for buf in [
        out_a_buf,
        out_b_buf,
        out_c_buf,
        sram_x_buf,
        sram_t1_buf,
        sram_t2_buf,
        sram_f32_in_buf,
        sram_tanh_buf,
        sram_rsqrt_buf,
        sram_sqrt_buf,
    ] {
        session.upload(buf, &vec![POISON; buf.bytes() as usize])?;
    }
    let upload_time = upload_start.elapsed();

    // 5. Stage both kernels and verify fail-closed H6 admission before install_h6.
    let stage_start = Instant::now();
    let k_add = session.stage_kernel(&add_auth)?;
    let k_special = session.stage_kernel(&special_auth)?;

    // Table-free Graph A must succeed BEFORE H6 installation.
    let prog_a = session.prepare(|binder| {
        build_diamond(
            binder, k_add, &add_auth, a0_span, b0_span, sram_x, sram_t1, sram_t2, out_a,
        )
    })?;
    if prog_a.needs_h6() || prog_a.increments() != 10 || prog_a.counters() != [4, 48] {
        return Err("unexpected Graph A plan".into());
    }

    // Mixed H6 Graph B MUST fail closed before install_h6.
    let bind_b = |binder: &DagBinder<'_>| {
        build_mixed_h6(
            binder,
            k_add,
            &add_auth,
            k_special,
            &special_auth,
            a_mix_span,
            b_mix_span,
            a_b_span,
            b_b_span,
            sram_f32_in,
            sram_tanh,
            sram_rsqrt,
            sram_sqrt,
            sram_x,
            sram_t1,
            out_b,
        )
    };
    // Separate graph on the same checked views. Keep the two data
    // branches independent, with no additional cross-branch control
    // edges. Both kernels prefetch, including the switch to H6.
    let bind_pairs = |binder: &DagBinder<'_>| {
        let [x, product, special, add, output]: [Node; 5] = bind_b(binder)?
            .try_into()
            .map_err(|_| "unexpected mixed graph")?;
        Ok(vec![
            product,
            Node {
                op: add.op,
                after: vec![0],
            },
            x,
            Node {
                op: special.op,
                after: vec![2],
            },
            Node {
                op: output.op,
                after: vec![0, 1],
            },
        ])
    };
    let rejected = session.prepare(bind_b);
    if rejected.is_ok() || session.prepare_independent(bind_pairs).is_ok() {
        return Err("mixed H6 DAG unexpectedly succeeded before install_h6".into());
    }
    let stage_a_time = stage_start.elapsed();

    // 6. Install H6 once on the live DAG owner, then prepare mixed Graph B.
    let h6_start = Instant::now();
    session.install_h6(&h6_coeffs)?;
    let h6_install_time = h6_start.elapsed();
    if !session.has_h6() {
        return Err("DagSession missing H6 after install_h6".into());
    }
    let prep_b_start = Instant::now();
    let prog_b = session.prepare(bind_b)?;
    let prep_b_time = prep_b_start.elapsed();
    if !prog_b.needs_h6() || prog_b.increments() != 12 || prog_b.counters() != [6, 48] {
        return Err("unexpected Graph B plan".into());
    }
    if prog_a.command_span().overlaps(prog_b.command_span()) {
        return Err("overlapping prepared DAG command slots".into());
    }

    // 7. Timed alternating resident loop: ZERO H2D/D2H transfers inside loop!
    let loop_counts_start = session.completions();
    let pi_start = session.compute_pi();
    let mut times_a: Vec<Duration> = Vec::with_capacity(ALTERNATING_PAIRS);
    let mut times_b: Vec<Duration> = Vec::with_capacity(ALTERNATING_PAIRS);
    let mut doorbells: Vec<Duration> = Vec::with_capacity(2 * ALTERNATING_PAIRS);

    let loop_wall_start = Instant::now();
    for _ in 0..ALTERNATING_PAIRS {
        let ra = session.run(&prog_a)?;
        if ra.sobs != [4, 48, 0, 0, 0, 0, 0, 0] || ra.compute_increments != 10 {
            return Err("unexpected Graph A run report".into());
        }
        times_a.push(ra.submit_to_drain);
        doorbells.push(ra.doorbell);

        let rb = session.run(&prog_b)?;
        if rb.sobs != [6, 48, 0, 0, 0, 0, 0, 0] || rb.compute_increments != 12 {
            return Err("unexpected Graph B run report".into());
        }
        times_b.push(rb.submit_to_drain);
        doorbells.push(rb.doorbell);
    }
    let loop_wall = loop_wall_start.elapsed();
    let loop_counts_end = session.completions();
    let pi_end = session.compute_pi();
    let loop_delta = delta(loop_counts_end, loop_counts_start);
    let expected_loop_compute = (ALTERNATING_PAIRS as u64) * 22;
    if loop_delta != [expected_loop_compute, 0, 0] {
        return Err(format!(
            "resident loop CG mismatch {loop_delta:?}, expected [{expected_loop_compute}, 0, 0]"
        )
        .into());
    }
    let pi_advance = pi_end.wrapping_sub(pi_start);
    if pi_advance <= 65536 {
        return Err(format!("expected 64 KiB CCB ring wraparound, pi_advance={pi_advance}").into());
    }

    compare_runs(&mut session, "diamond", [&prog_a; 16], None)?;
    let alternating = std::array::from_fn(|i| if i % 2 == 0 { &prog_b } else { &prog_a });
    compare_runs(&mut session, "H6/diamond", alternating, None)?;
    session.verify_program(&prog_a)?;
    session.verify_program(&prog_b)?;
    if session.download(out_a_buf)? != expected_out_a
        || session.download(out_b_buf)? != expected_out_b
    {
        return Err("sequence output or guard mismatch".into());
    }

    let grouped_b = session.prepare_grouped(bind_b)?;
    if !grouped_b.needs_h6() || grouped_b.increments() != 10 || grouped_b.counters() != [2, 48] {
        return Err("unexpected grouped H6 plan".into());
    }
    check_sequence_trace(
        &mut session,
        "stock H6",
        &[&prog_a, &prog_b, &grouped_b, &prog_a],
    )?;
    for buf in [out_a_buf, out_b_buf] {
        session.upload(buf, &vec![POISON; buf.bytes() as usize])?;
    }
    session.run_sequence_traced(&[&prog_a, &prog_b, &grouped_b, &prog_a])?;
    if session.download(out_a_buf)? != expected_out_a
        || session.download(out_b_buf)? != expected_out_b
    {
        return Err("traced resident output or guard mismatch".into());
    }
    let mut per_node = Vec::new();
    let mut grouped = Vec::new();
    for i in 0..32 {
        for j in 0..2 {
            let (p, times) = if (i + j) % 2 == 0 {
                (&prog_b, &mut per_node)
            } else {
                (&grouped_b, &mut grouped)
            };
            for buf in [out_b_buf, sram_tanh_buf, sram_rsqrt_buf, sram_sqrt_buf] {
                session.upload(buf, &vec![POISON; buf.bytes() as usize])?;
            }
            let before = session.completions();
            let report = session.run(p)?;
            if delta(session.completions(), before) != [u64::from(p.increments()), 0, 0]
                || session.download(out_b_buf)? != expected_out_b
            {
                return Err("mixed H6 credit, output or guard mismatch".into());
            }
            check_h6_output(
                "tanh",
                &session.download(sram_tanh_buf)?,
                &expected_mix_x,
                f64::tanh,
            )?;
            check_h6_output(
                "rsqrt",
                &session.download(sram_rsqrt_buf)?,
                &expected_mix_x,
                |x| x.sqrt().recip(),
            )?;
            check_h6_output(
                "sqrt",
                &session.download(sram_sqrt_buf)?,
                &expected_mix_x,
                f64::sqrt,
            )?;
            if i != 0 {
                times.push(report.submit_to_drain);
            }
        }
    }
    compute::report_distribution("H6 per-node", per_node);
    compute::report_distribution("H6 grouped", grouped);
    session.verify_program(&grouped_b)?;
    session.release(grouped_b)?;

    // The last checked B run supplies exact reference bytes for all
    // intermediates, including the three tolerance-checked H6 outputs.
    let paired = session.prepare_independent(bind_pairs)?;
    if !paired.needs_h6()
        || paired.independent_pairs() != 2
        || paired.increments() != 6
        || paired.counters() != [4, 24]
        || paired.queue_trace_pages() != 7
    {
        return Err("unexpected independent H6 plan".into());
    }
    let mut reference = Vec::new();
    for buf in [
        sram_x_buf,
        sram_t1_buf,
        sram_f32_in_buf,
        sram_tanh_buf,
        sram_rsqrt_buf,
        sram_sqrt_buf,
        out_b_buf,
    ] {
        reference.push((buf, session.download(buf)?));
    }
    for arm in 0..3 {
        for (buf, _) in &reference {
            session.upload(*buf, &vec![POISON; buf.bytes() as usize])?;
        }
        let before = session.completions();
        let expected = match arm {
            0 => {
                session.run(&paired)?;
                [6, 0, 0]
            }
            1 => {
                let p = session.run_sequence_traced(&[&paired, &paired])?;
                if p.runs[1].device.and_then(|m| m.gap_ticks).is_none() {
                    return Err("missing independent H6 gap".into());
                }
                [12, 1, 2]
            }
            _ => {
                let q = session.run_sequence_queues(&[&paired])?;
                if q.workers.len() != 54 {
                    return Err("missing independent H6 ranks".into());
                }
                [6, 1, 2]
            }
        };
        if delta(session.completions(), before) != expected {
            return Err("independent H6 credit mismatch".into());
        }
        for (buf, bytes) in &reference {
            if session.download(*buf)? != *bytes {
                return Err("independent H6 result or guard mismatch".into());
            }
        }
    }
    session.verify_program(&paired)?;
    session.release(paired)?;
    println!("PASS two independent FP32/TPC pairs, H6, 54 ranks and all guarded views");

    // 8. Checked incremental command-page reuse after synchronous drain.
    let reused_slot = prog_a.command_span();
    let free_before_release = session.free_command_pages();
    session.release(prog_a)?;
    if session.free_command_pages() != free_before_release + 10 {
        return Err("command pages not returned by release".into());
    }
    let prog_c = session.prepare(|binder| {
        build_diamond(
            binder, k_add, &add_auth, a_c_span, b0_span, sram_x, sram_t1, sram_t2, out_c,
        )
    })?;
    if prog_c.command_span() != reused_slot {
        return Err("Graph C did not reuse released command pages".into());
    }
    if prog_c.command_span().overlaps(prog_b.command_span()) {
        return Err("Graph C overlapped live Graph B".into());
    }
    let reuse_counts_start = session.completions();
    let rc = session.run(&prog_c)?;
    let rb2 = session.run(&prog_b)?;
    let reuse_delta = delta(session.completions(), reuse_counts_start);
    if rc.sobs != [4, 48, 0, 0, 0, 0, 0, 0]
        || rb2.sobs != [6, 48, 0, 0, 0, 0, 0, 0]
        || reuse_delta != [22, 0, 0]
    {
        return Err(format!("post-reuse run mismatch {reuse_delta:?}").into());
    }
    session.verify_program(&prog_c)?;
    session.verify_program(&prog_b)?;

    // 9. Selective readback after drain: outputs, H6 SRAM results, guards, and >32 MiB inputs.
    let readback_start = Instant::now();
    let got_a = session.download(out_a_buf)?;
    let got_b = session.download(out_b_buf)?;
    let got_c = session.download(out_c_buf)?;
    let got_tanh = session.download(sram_tanh_buf)?;
    let got_rsqrt = session.download(sram_rsqrt_buf)?;
    let got_sqrt = session.download(sram_sqrt_buf)?;
    // Spot-check selective slices of the resident HBM inputs (below and above 32 MiB).
    let chk_a0 = session.download_range(bank_lo, GUARD as u64, BF16_MAT_BYTES as u64)?;
    let chk_amix = session.download_range(bank_hi, hi_offset + GUARD as u64, MIX_A_BYTES as u64)?;
    let chk_ac = session.download_range(
        bank_hi,
        hi_offset + 4 * SLICE_STRIDE as u64 + GUARD as u64,
        BF16_MAT_BYTES as u64,
    )?;
    let readback_time = readback_start.elapsed();

    if got_a != expected_out_a {
        return Err("Graph A output or guard mismatch".into());
    }
    if got_b != expected_out_b {
        return Err("Graph B output or guard mismatch".into());
    }
    if got_c != expected_out_c {
        return Err("Graph C output or guard mismatch".into());
    }
    if chk_a0 != a0_bytes || chk_amix != a_mix_bytes || chk_ac != a_c_bytes {
        return Err("resident HBM input corrupted".into());
    }
    let ulp_tanh = check_h6_output("tanh", &got_tanh, &expected_mix_x, f64::tanh)?;
    let ulp_rsqrt = check_h6_output("rsqrt", &got_rsqrt, &expected_mix_x, |x| x.sqrt().recip())?;
    let ulp_sqrt = check_h6_output("sqrt", &got_sqrt, &expected_mix_x, f64::sqrt)?;

    let final_counts = session.completions();
    let final_pi = session.compute_pi();
    session.close()?;
    let total_cost = total_start.elapsed();

    compute::report_distribution("resident Graph A (table-free diamond)", times_a);
    compute::report_distribution("resident Graph B (MME->H6-TPC->TPC->MME)", times_b);
    compute::report_distribution("resident DAG doorbell", doorbells);
    println!(
        "PASS resident DAG + H6: resident_hbm={} B (>32 MiB), pairs={ALTERNATING_PAIRS}, loop_cg={loop_delta:?}, pi_advance={pi_advance} B (final_pi={final_pi}), H6_max_ULP=[tanh={ulp_tanh}, rsqrt={ulp_rsqrt}, sqrt={ulp_sqrt}], reused_slot={:#x}, cumulative_cg={final_counts:?}",
        total_resident_hbm,
        reused_slot.address(),
    );
    println!(
        "TIMING setup: h6_sha256={:.3} ms, open={:.3} ms, upload_once={:.3} ms, stage_and_prep_a={:.3} ms, h6_install={:.3} ms, prep_b={:.3} ms | resident_loop_wall={:.3} ms ({} runs) | selective_readback={:.3} ms | total_call={:.3} ms",
        h6_hash_time.as_secs_f64() * 1e3,
        open_time.as_secs_f64() * 1e3,
        upload_time.as_secs_f64() * 1e3,
        stage_a_time.as_secs_f64() * 1e3,
        h6_install_time.as_secs_f64() * 1e3,
        prep_b_time.as_secs_f64() * 1e3,
        loop_wall.as_secs_f64() * 1e3,
        2 * ALTERNATING_PAIRS,
        readback_time.as_secs_f64() * 1e3,
        total_cost.as_secs_f64() * 1e3,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mix_inputs_are_exact_bf16_and_positive_fp32() {
        let (a_bytes, b_bytes, x) = mix_inputs();
        assert_eq!(a_bytes.len(), MIX_A_BYTES);
        assert_eq!(b_bytes.len(), BF16_MAT_BYTES);
        assert_eq!(x.len(), MIX_ROWS * D);
        for &v in &x {
            assert!((1.0 / 16.0..=3.0).contains(&v), "out of range {v}");
        }
    }
}
