// SPDX-License-Identifier: MIT OR Apache-2.0
//! Standalone and mixed-DAG qualification for Gaudi 2 TPC kernels combining
//! H6 special functions (`rsqrt_f32`, immediate BV32 LUT ID 1) with 12 KiB of
//! static vector local memory (`KERNEL_CONFIG.small_vlm` = 1).

mod window;
pub use window::dag_vlm_window_test;

use super::*;
use crate::{
    kernel::Kernel,
    packets::dag::{Node, Operation},
    runtime::dag::{DagBinder, DagConfig, DagSession},
    tpc::{
        Authenticated, BF16_ADD, Cache, Coefficients,
        Element::Bf16,
        H6_VERSION, IndexSpace, KernelSpec,
        Operand::{Input, Output},
        Tensor,
    },
};
use g2cf_mme_desc::{Bf16Matrix, Gemm};
use std::time::Instant;

/// SHA-384 pin for the 3,936-byte `.text` of `crates/g2cf-exec/tpc/vlm-rmsnorm.c`
/// compiled with TPC C/C++ compiler 2.7.33 (`build-special.sh`).
const VLM_RMSNORM_PIN: [u8; 48] = [
    0xc2, 0x61, 0x9d, 0x80, 0x39, 0x92, 0xde, 0x53, 0xbe, 0x9c, 0x22, 0x3d, 0xbc, 0x06, 0x55, 0x0c,
    0x86, 0xe3, 0xfa, 0x25, 0x51, 0x03, 0x5d, 0xa1, 0x90, 0xac, 0xb5, 0x44, 0x66, 0x18, 0xc0, 0x80,
    0x53, 0x4b, 0xb3, 0xa1, 0x9e, 0x7d, 0x66, 0x07, 0x1b, 0x6d, 0xdd, 0x77, 0xc9, 0x06, 0x78, 0x8e,
];

const K: usize = 2048;
const STREAMS: usize = 4;
const ELEMENTS: usize = K * STREAMS;
const TENSOR_BYTES: usize = ELEMENTS * 2;
const GUARD_BYTES: usize = 128;
const SLOT: usize = TENSOR_BYTES + GUARD_BYTES * 2;
const RUNS: usize = 17;
pub(super) const EPS: f32 = 1.0e-5;
pub(super) const MAX_BF16_ULP: u16 = 2;

const VLM_SPACE: IndexSpace = IndexSpace {
    base: [0; 5],
    grid: [1, STREAMS as u32, 1, 1, 1],
    box_size: [1; 5],
    first_tpc: 0,
};

fn validate_vlm_rmsnorm(
    tensors: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> std::result::Result<(), packets::PacketError> {
    if *space != VLM_SPACE {
        return Err(packets::PacketError::Job);
    }
    let eps = f32::from_bits(scalars[0]);
    if !eps.is_finite() || eps <= 0.0 {
        return Err(packets::PacketError::Job);
    }
    for t in tensors {
        if *t != Tensor::dense(t.buffer, &[K as u32, STREAMS as u32])? {
            return Err(packets::PacketError::Job);
        }
    }
    Ok(())
}

/// Authenticate the pinned 12 KiB static-VLM + `rsqrt_f32` RMSNorm-like kernel.
pub(crate) fn authenticate_vlm_rmsnorm(text: &[u8]) -> Result<Authenticated<'_>> {
    let binary = Kernel::binary(text)?;
    let spec = KernelSpec {
        text_sha384: VLM_RMSNORM_PIN,
        operands: &[Input(Bf16), Input(Bf16), Output(Bf16)],
        scalar_words: 1,
        validate: validate_vlm_rmsnorm,
    };
    let kernel = spec.authenticate(binary)?;
    if !kernel.needs_h6() || !kernel.small_vlm() {
        return Err("expected H6 small-VLM classification for vlm-rmsnorm".into());
    }
    Ok(kernel)
}

fn f32_to_bf16_rne(x: f32) -> u16 {
    let bits = x.to_bits();
    let exp = bits & 0x7f80_0000;
    let frac = bits & 0x007f_ffff;
    if exp == 0x7f80_0000 {
        if frac != 0 {
            return ((bits >> 16) as u16) | 0x0040;
        }
        return (bits >> 16) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

fn bf16_to_f32(raw: u16) -> f32 {
    f32::from_bits(u32::from(raw) << 16)
}

fn bf16_is_finite(raw: u16) -> bool {
    (raw & 0x7f80) != 0x7f80
}

pub(super) fn bf16_ulp_diff(a: u16, b: u16) -> u16 {
    // Compare finite BF16 magnitudes on an ordered integer scale.
    let order = |v: u16| -> i32 {
        if (v & 0x8000) != 0 {
            -((v & 0x7fff) as i32)
        } else {
            (v & 0x7fff) as i32
        }
    };
    order(a).abs_diff(order(b)) as u16
}

/// Generate distinct finite BF16 inputs and distinct finite per-stream weights
/// for all 4 streams and a given run index.
fn make_inputs(run: usize) -> (Vec<u16>, Vec<u16>) {
    let mut x = Vec::with_capacity(ELEMENTS);
    let mut w = Vec::with_capacity(ELEMENTS);
    for s in 0..STREAMS {
        // Distinct stream amplitudes and weight offsets ensure each stream has
        // a visibly distinct RMS and distinct output distribution.
        let amp = 0.5 + 0.35 * (s as f32) + 0.05 * ((run % 7) as f32);
        let w_bias = -0.3 + 0.25 * (s as f32);
        for k in 0..K {
            let phase = ((k * 37 + s * 131 + run * 53) % 97) as f32 - 48.0;
            let xv = amp * (phase / 32.0);
            let w_phase = ((k * 29 + s * 173 + run * 19) % 64) as f32 - 32.0;
            let wv = w_bias + w_phase / 64.0;
            x.push(f32_to_bf16_rne(xv));
            w.push(f32_to_bf16_rne(wv));
        }
    }
    (x, w)
}

fn encode_u16(vals: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn pack_guarded(vals: &[u16]) -> Vec<u8> {
    let mut out = vec![POISON; SLOT];
    let payload = encode_u16(vals);
    out[GUARD_BYTES..GUARD_BYTES + TENSOR_BYTES].copy_from_slice(&payload);
    out
}

/// Independent FP64 host reference for `y = bf16(x * rsqrt(mean(x^2) + eps) * (1 + w))`.
fn reference_rmsnorm(x: &[u16], w: &[u16], eps: f32) -> Vec<u16> {
    let mut out = Vec::with_capacity(ELEMENTS);
    for s in 0..STREAMS {
        let row_x = &x[s * K..(s + 1) * K];
        let row_w = &w[s * K..(s + 1) * K];
        let sum_sq: f64 = row_x
            .iter()
            .map(|&v| {
                let f = f64::from(bf16_to_f32(v));
                f * f
            })
            .sum();
        let mean_sq = sum_sq / (K as f64) + f64::from(eps);
        let inv_rms = 1.0 / mean_sq.sqrt();
        for (&xv, &wv) in row_x.iter().zip(row_w.iter()) {
            let y = f64::from(bf16_to_f32(xv)) * inv_rms * (1.0 + f64::from(bf16_to_f32(wv)));
            out.push(f32_to_bf16_rne(y as f32));
        }
    }
    out
}

#[derive(Default, Debug)]
struct VlmStats {
    max_ulp: u16,
    max_abs: f64,
    checked_elements: usize,
    nonfinite_per_stream: [usize; STREAMS],
}

fn check_guarded_outputs(
    before_in: &[u8],
    before_w: &[u8],
    after_in: &[u8],
    after_w: &[u8],
    after_out: &[u8],
    expected: &[u16],
    stats: &mut VlmStats,
) -> Result<()> {
    if after_in != before_in {
        return Err("input buffer or guard modified".into());
    }
    if after_w != before_w {
        return Err("weight buffer or guard modified".into());
    }
    if after_out.len() != SLOT {
        return Err("unexpected output buffer length".into());
    }
    if after_out[..GUARD_BYTES]
        .iter()
        .chain(&after_out[SLOT - GUARD_BYTES..])
        .any(|&v| v != POISON)
    {
        return Err("output guard modified".into());
    }
    let payload = &after_out[GUARD_BYTES..GUARD_BYTES + TENSOR_BYTES];
    let mut got_rows: Vec<Vec<u16>> = Vec::with_capacity(STREAMS);
    for (s, nonfinite) in stats.nonfinite_per_stream.iter_mut().enumerate() {
        let mut row = Vec::with_capacity(K);
        for k in 0..K {
            let idx = s * K + k;
            let raw = u16::from_le_bytes([payload[idx * 2], payload[idx * 2 + 1]]);
            if !bf16_is_finite(raw) {
                *nonfinite += 1;
            }
            row.push(raw);
        }
        got_rows.push(row);
    }
    if stats.nonfinite_per_stream.iter().any(|&n| n > 0) {
        return Err(format!(
            "nonfinite BF16 outputs detected per stream: {:?}",
            stats.nonfinite_per_stream
        )
        .into());
    }
    for i in 0..STREAMS {
        for j in (i + 1)..STREAMS {
            if got_rows[i] == got_rows[j] {
                return Err(format!("stream {i} and stream {j} produced identical outputs").into());
            }
        }
    }
    for (s, row) in got_rows.iter().enumerate() {
        for (k, &got) in row.iter().enumerate() {
            let idx = s * K + k;
            let exp = expected[idx];
            let ulp = bf16_ulp_diff(got, exp);
            let abs = (f64::from(bf16_to_f32(got)) - f64::from(bf16_to_f32(exp))).abs();
            stats.max_ulp = stats.max_ulp.max(ulp);
            stats.max_abs = stats.max_abs.max(abs);
            if ulp > MAX_BF16_ULP {
                return Err(format!(
                    "stream {s} elem {k}: got={:#06x} ({}) expected={:#06x} ({}) ulp={ulp}",
                    got,
                    bf16_to_f32(got),
                    exp,
                    bf16_to_f32(exp)
                )
                .into());
            }
            stats.checked_elements += 1;
        }
    }
    Ok(())
}

/// Standalone `TpcContext` qualification of 12 KiB static VLM + live H6 `rsqrt_f32`
/// across 4 streams, 1 prefetch run and 16 resident runs with distinct inputs and weights.
pub fn special_vlm_test(text: &Path, table: &Path) -> Result<()> {
    let bytes = fs::read(text)?;
    let kernel = authenticate_vlm_rmsnorm(&bytes)?;
    let raw = fs::read(table)?;
    let start = Instant::now();
    let h6 = Coefficients::verify(H6_VERSION, &raw)?;
    let hash = start.elapsed();

    let mut ctx = TpcContext::open()?;
    let start = Instant::now();
    ctx.install(&h6)?;
    println!(
        "H6 verified 192 words on 24 TPCs, hash {hash:?}, install and readback {:?}",
        start.elapsed()
    );

    let whole = ctx.data().subspan(0, (3 * SLOT) as u64)?;
    let tensors: Vec<Tensor> = (0..3)
        .map(|i| -> Result<Tensor> {
            let span = whole.subspan((i * SLOT + GUARD_BYTES) as u64, TENSOR_BYTES as u64)?;
            Ok(Tensor::dense(span, &[K as u32, STREAMS as u32])?)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut job = ctx.prepare(&kernel, &tensors, &[EPS.to_bits()], VLM_SPACE)?;

    let mut times = [Duration::ZERO; RUNS];
    let mut stats = VlmStats::default();
    for (run, time) in times.iter_mut().enumerate() {
        let (x, w) = make_inputs(run);
        let expected = reference_rmsnorm(&x, &w, EPS);
        let mut before = vec![POISON; 3 * SLOT];
        let in_buf = pack_guarded(&x);
        let w_buf = pack_guarded(&w);
        before[..SLOT].copy_from_slice(&in_buf);
        before[SLOT..2 * SLOT].copy_from_slice(&w_buf);
        job.upload(whole, &before)?;
        *time = job.run()?;
        let after = job.download(whole)?;
        check_guarded_outputs(
            &in_buf,
            &w_buf,
            &after[..SLOT],
            &after[SLOT..2 * SLOT],
            &after[2 * SLOT..],
            &expected,
            &mut stats,
        )?;
    }

    times[1..].sort_unstable();
    println!(
        "VlmRmsNorm (12 KiB VLM + H6 rsqrt, 4 streams x {K} BF16): checked {} elements, 0 nonfinite, max BF16 ULP {}, max abs {:.6e}, prefetch {:?}, resident median {:?} over {} drains",
        stats.checked_elements,
        stats.max_ulp,
        stats.max_abs,
        times[0],
        (times[8] + times[9]) / 2,
        RUNS - 1
    );

    let expected_counts = [1 + RUNS as u64, 3 + 3 + RUNS as u64, 3 + 3 + RUNS as u64];
    let actual = ctx.completions();
    if actual != expected_counts {
        return Err(format!("completion mismatch {actual:?} vs {expected_counts:?}").into());
    }
    println!("compute/TX/RX {actual:?}");
    ctx.close()
}

/// Mixed `DagSession` qualification combining:
/// - Graph A (H6-free, `small_vlm = 0`): `MME BF16 GEMM (64x64x64) -> BF16_ADD`
/// - Graph B (mixed H6+12 KiB VLM + H6-free):
///   `VLM_RMSNORM -> VLM_RMSNORM -> BF16_ADD` (two SRAM intermediates)
///
/// Alternates Graph A and Graph B across prefetch and 16 resident pairs to prove
/// `KERNEL_CONFIG.small_vlm` transitions cleanly between 1 and 0 inside a single
/// persistent `DagSession` and within a single multi-node DAG.
pub fn dag_vlm_test(add_text: &Path, vlm_text: &Path, table: &Path) -> Result<()> {
    dag_vlm(add_text, vlm_text, table, false)
}

/// Also compare the two lookup WDs and the table-free add as one TPC list.
/// Require bitwise agreement on both intermediates and the guarded output.
pub fn dag_vlm_train_test(add_text: &Path, vlm_text: &Path, table: &Path) -> Result<()> {
    dag_vlm(add_text, vlm_text, table, true)
}

fn dag_vlm(add_text: &Path, vlm_text: &Path, table: &Path, trains: bool) -> Result<()> {
    let add_bytes = fs::read(add_text)?;
    let add_kernel = BF16_ADD.authenticate(Kernel::binary(&add_bytes)?)?;
    if add_kernel.needs_h6() || add_kernel.small_vlm() {
        return Err("expected H6-free classification for BF16_ADD".into());
    }
    let vlm_bytes = fs::read(vlm_text)?;
    let vlm_kernel = authenticate_vlm_rmsnorm(&vlm_bytes)?;
    let raw = fs::read(table)?;
    let h6 = Coefficients::verify(H6_VERSION, &raw)?;

    let mut session = DagSession::open(DagConfig::default())?;
    if !trains {
        session.install_h6(&h6)?;
    }
    let staged_add = session.stage_kernel(&add_kernel)?;
    let staged_vlm = session.stage_kernel(&vlm_kernel)?;

    // Graph A buffers: 64x64 BF16 identity GEMM -> BF16_ADD (+2.0) over SRAM.
    const D: usize = 64;
    const GEMM_BYTES: usize = D * D * 2;
    let a_buf = session.alloc_hbm(GEMM_BYTES as u64)?;
    let b_buf = session.alloc_hbm(GEMM_BYTES as u64)?;
    let sram_a = session.alloc_sram(GEMM_BYTES as u64)?;
    let out_a_guarded = session.alloc_hbm((GEMM_BYTES + 2 * GUARD_BYTES) as u64)?;
    let out_a = out_a_guarded
        .span()
        .subspan(GUARD_BYTES as u64, GEMM_BYTES as u64)?;

    // Identity B and deterministic A for Graph A.
    let mut a_vals = Vec::with_capacity(D * D);
    let mut b_vals = vec![0u16; D * D];
    let bias_bits: u16 = 0x4000; // +2.0f in BF16
    let mut exp_a = Vec::with_capacity(D * D);
    for r in 0..D {
        b_vals[r * D + r] = f32_to_bf16_rne(1.0);
        for c in 0..D {
            let v = (((r * 17 + c * 31) % 31) as i32 - 15) as f32 * 0.25;
            a_vals.push(f32_to_bf16_rne(v));
            exp_a.push(f32_to_bf16_rne(v + 2.0));
        }
    }
    session.upload(a_buf, &encode_u16(&a_vals))?;
    session.upload(b_buf, &encode_u16(&b_vals))?;

    // Graph B buffers: guarded [2048, 4] HBM input/weight -> SRAM sram_b (Prefetch) ->
    // SRAM sram_b2 (Resident) -> reshaped dense [128, 64] BF16_ADD (+2.0) -> guarded HBM output.
    let in_b_guarded = session.alloc_hbm(SLOT as u64)?;
    let w_b_guarded = session.alloc_hbm(SLOT as u64)?;
    let sram_b = session.alloc_sram(TENSOR_BYTES as u64)?;
    let sram_b2 = session.alloc_sram(TENSOR_BYTES as u64)?;
    let out_b_guarded = session.alloc_hbm(SLOT as u64)?;
    let in_b = in_b_guarded
        .span()
        .subspan(GUARD_BYTES as u64, TENSOR_BYTES as u64)?;
    let w_b = w_b_guarded
        .span()
        .subspan(GUARD_BYTES as u64, TENSOR_BYTES as u64)?;
    let out_b = out_b_guarded
        .span()
        .subspan(GUARD_BYTES as u64, TENSOR_BYTES as u64)?;

    let add_a_space = IndexSpace {
        base: [0; 5],
        grid: [1, 32, 1, 1, 1],
        box_size: [1, 2, 1, 1, 1],
        first_tpc: 0,
    };
    let add_b_space = IndexSpace {
        base: [0; 5],
        grid: [1, 64, 1, 1, 1],
        box_size: [1, 3, 1, 1, 1],
        first_tpc: 0,
    };

    let prog_a = session.prepare(|binder| {
        let add_launch = binder.tpc_launch(
            staged_add,
            &add_kernel,
            &[
                Tensor::dense(sram_a.span(), &[128, 32])?,
                Tensor::dense(out_a, &[128, 32])?,
            ],
            &[u32::from(bias_bits)],
            add_a_space,
            Cache::Prefetch,
        )?;
        if add_launch.small_vlm() {
            return Err("H6-free BF16_ADD unexpectedly set small_vlm".into());
        }
        Ok(vec![
            Node {
                op: Operation::Gemm(Gemm::bf16(
                    D as u32,
                    D as u32,
                    D as u32,
                    Bf16Matrix::new(a_buf.address(), a_buf.bytes(), D as u32),
                    Bf16Matrix::new(b_buf.address(), b_buf.bytes(), D as u32),
                    Bf16Matrix::new(sram_a.address(), sram_a.bytes(), D as u32),
                )?),
                after: vec![],
            },
            Node {
                op: Operation::Tpc(add_launch),
                after: vec![0],
            },
        ])
    })?;
    let bind = |binder: &DagBinder<'_>| -> Result<Vec<Node>> {
        let vlm_cold = binder.tpc_launch(
            staged_vlm,
            &vlm_kernel,
            &[
                Tensor::dense(in_b, &[K as u32, STREAMS as u32])?,
                Tensor::dense(w_b, &[K as u32, STREAMS as u32])?,
                Tensor::dense(sram_b.span(), &[K as u32, STREAMS as u32])?,
            ],
            &[EPS.to_bits()],
            VLM_SPACE,
            Cache::Prefetch,
        )?;
        let vlm_warm = binder.tpc_launch(
            staged_vlm,
            &vlm_kernel,
            &[
                Tensor::dense(sram_b.span(), &[K as u32, STREAMS as u32])?,
                Tensor::dense(w_b, &[K as u32, STREAMS as u32])?,
                Tensor::dense(sram_b2.span(), &[K as u32, STREAMS as u32])?,
            ],
            &[EPS.to_bits()],
            VLM_SPACE,
            Cache::Resident,
        )?;
        if !vlm_cold.small_vlm() || !vlm_warm.small_vlm() {
            return Err("H6+VLM kernel did not set small_vlm".into());
        }
        let add_launch = binder.tpc_launch(
            staged_add,
            &add_kernel,
            &[
                Tensor::dense(sram_b2.span(), &[128, 64])?,
                Tensor::dense(out_b, &[128, 64])?,
            ],
            &[u32::from(bias_bits)],
            add_b_space,
            Cache::Prefetch,
        )?;
        if add_launch.small_vlm() {
            return Err("H6-free BF16_ADD unexpectedly set small_vlm".into());
        }
        Ok(vec![
            Node {
                op: Operation::Tpc(vlm_cold),
                after: vec![],
            },
            Node {
                op: Operation::Tpc(vlm_warm),
                after: vec![0],
            },
            Node {
                op: Operation::Tpc(add_launch),
                after: vec![1],
            },
        ])
    };
    if trains {
        let before = session.completions();
        if session.prepare_tpc_trains(bind).is_ok() || session.completions() != before {
            return Err("train admitted uninstalled H6 or changed completion counts".into());
        }
        session.install_h6(&h6)?;
    }
    let prog_b = session.prepare(bind)?;
    let train = if trains {
        let p = session.prepare_tpc_trains(bind)?;
        if p.tpc_train_lengths() != [3] || p.window_increments() != [1] || p.counters() != [0, 0] {
            return Err("unexpected H6 train schedule".into());
        }
        Some(p)
    } else {
        None
    };

    let mut times_a = Vec::with_capacity(RUNS);
    let mut times_b = Vec::with_capacity(RUNS);
    let mut stats = VlmStats::default();
    let mut poison_a = vec![POISON; GEMM_BYTES + 2 * GUARD_BYTES];

    for run in 0..RUNS {
        // Run Graph A (MME -> BF16_ADD, small_vlm=0).
        poison_a.fill(POISON);
        session.upload(out_a_guarded, &poison_a)?;
        let rep_a = session.run(&prog_a)?;
        times_a.push(rep_a.submit_to_drain);
        let got_a = session.download(out_a_guarded)?;
        if got_a[..GUARD_BYTES]
            .iter()
            .chain(&got_a[GUARD_BYTES + GEMM_BYTES..])
            .any(|&v| v != POISON)
        {
            return Err("Graph A output guard modified".into());
        }
        if got_a[GUARD_BYTES..GUARD_BYTES + GEMM_BYTES] != encode_u16(&exp_a) {
            return Err(format!("Graph A BF16 mismatch on run {run}").into());
        }

        // Run Graph B (VLM_RMSNORM [Prefetch, small_vlm=1] -> VLM_RMSNORM [Resident, small_vlm=1] -> BF16_ADD [small_vlm=0]).
        let (x, w) = make_inputs(run + 100);
        let rms1 = reference_rmsnorm(&x, &w, EPS);
        let rms2 = reference_rmsnorm(&rms1, &w, EPS);
        let expected_b: Vec<u16> = rms2
            .iter()
            .map(|&v| f32_to_bf16_rne(bf16_to_f32(v) + 2.0))
            .collect();
        let in_buf = pack_guarded(&x);
        let w_buf = pack_guarded(&w);
        let poison_b = vec![POISON; SLOT];
        session.upload(in_b_guarded, &in_buf)?;
        session.upload(w_b_guarded, &w_buf)?;
        session.upload(out_b_guarded, &poison_b)?;
        let poison = [POISON; TENSOR_BYTES];
        if trains {
            session.upload(sram_b, &poison)?;
            session.upload(sram_b2, &poison)?;
        }
        let rep_b = session.run(&prog_b)?;
        times_b.push(rep_b.submit_to_drain);
        let got_in = session.download(in_b_guarded)?;
        let got_w = session.download(w_b_guarded)?;
        let got_b = session.download(out_b_guarded)?;
        check_guarded_outputs(
            &in_buf,
            &w_buf,
            &got_in,
            &got_w,
            &got_b,
            &expected_b,
            &mut stats,
        )?;
        if let Some(p) = &train {
            let first = session.download(sram_b)?;
            let second = session.download(sram_b2)?;
            session.upload(sram_b, &poison)?;
            session.upload(sram_b2, &poison)?;
            session.upload(out_b_guarded, &poison_b)?;
            let [cg, tx, rx] = session.completions();
            let r = session.run(p)?;
            if session.completions() != [cg + 1, tx, rx]
                || r.sobs != [0; 8]
                || r.compute_increments != 1
                || session.download(in_b_guarded)? != in_buf
                || session.download(w_b_guarded)? != w_buf
                || session.download(sram_b)? != first
                || session.download(sram_b2)? != second
                || session.download(out_b_guarded)? != got_b
            {
                return Err(format!("H6 train differs from single WDs at run {run}").into());
            }
        }
    }
    if let Some(p) = train {
        session.verify_program(&p)?;
        session.release(p)?;
        println!("PASS H6 trains, {RUNS} exact intermediate + output comparisons");
    }
    for p in [prog_a, prog_b] {
        session.verify_program(&p)?;
        session.release(p)?;
    }

    let mut warm_a = times_a[1..].to_vec();
    let mut warm_b = times_b[1..].to_vec();
    warm_a.sort_unstable();
    warm_b.sort_unstable();
    println!(
        "DagSession mixed VLM+H6: {} alternating pairs, checked {} BF16 elements, 0 nonfinite, max BF16 ULP {}, max abs {:.6e}, Graph A first {:?} median {:?}, Graph B first {:?} median {:?}",
        RUNS,
        stats.checked_elements,
        stats.max_ulp,
        stats.max_abs,
        times_a[0],
        (warm_a[7] + warm_a[8]) / 2,
        times_b[0],
        (warm_b[7] + warm_b[8]) / 2
    );
    session.close()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vlm_reference_and_verifier_catch_nonfinites_guards_and_stream_collapse() {
        let (x, w) = make_inputs(0);
        let expected = reference_rmsnorm(&x, &w, EPS);
        assert!(expected.iter().all(|&v| bf16_is_finite(v)));
        let in_buf = pack_guarded(&x);
        let w_buf = pack_guarded(&w);
        let mut out_buf = pack_guarded(&expected);

        let mut stats = VlmStats::default();
        check_guarded_outputs(
            &in_buf, &w_buf, &in_buf, &w_buf, &out_buf, &expected, &mut stats,
        )
        .unwrap();
        assert_eq!(stats.checked_elements, ELEMENTS);
        assert_eq!(stats.max_ulp, 0);
        assert_eq!(stats.nonfinite_per_stream, [0; STREAMS]);

        // Reject NaN / Inf in output.
        for bad in [0x7fc0u16, 0x7f80u16, 0xff80u16] {
            let mut corrupted = out_buf.clone();
            corrupted[GUARD_BYTES..GUARD_BYTES + 2].copy_from_slice(&bad.to_le_bytes());
            assert!(
                check_guarded_outputs(
                    &in_buf,
                    &w_buf,
                    &in_buf,
                    &w_buf,
                    &corrupted,
                    &expected,
                    &mut VlmStats::default(),
                )
                .is_err()
            );
        }

        // Reject guard corruption.
        out_buf[0] ^= 1;
        assert!(
            check_guarded_outputs(
                &in_buf,
                &w_buf,
                &in_buf,
                &w_buf,
                &out_buf,
                &expected,
                &mut VlmStats::default(),
            )
            .is_err()
        );
        out_buf[0] ^= 1;

        // Reject collapsed/identical streams.
        let mut collapsed = out_buf.clone();
        let row_bytes = K * 2;
        let row0 = collapsed[GUARD_BYTES..GUARD_BYTES + row_bytes].to_vec();
        collapsed[GUARD_BYTES + row_bytes..GUARD_BYTES + 2 * row_bytes].copy_from_slice(&row0);
        assert!(
            check_guarded_outputs(
                &in_buf,
                &w_buf,
                &in_buf,
                &w_buf,
                &collapsed,
                &expected,
                &mut VlmStats::default(),
            )
            .is_err()
        );
    }
}
