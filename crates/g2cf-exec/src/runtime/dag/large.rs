// SPDX-License-Identifier: MIT OR Apache-2.0
//! Standalone live verification fixture for large (>70 GiB) contiguous and
//! segmented resident Direct-SCAL DAG sessions.
//!
//! Exercises:
//! 1. Fail-closed over-capacity rejection against the device's live `global_hbm` pool.
//! 2. Contiguous 72 GiB (`> 70,340,165,120` B) `DagSession::open` with guarded
//!    allocations below 4 GiB, straddling a 4 GiB (`2^32`) VA carry boundary,
//!    above 4 GiB, above 32 GiB, and at the ~72 GiB high end, including a
//!    multi-chunk (>8 MiB staging) PDMA round-trip at >71.9 GiB and repeated
//!    mixed `Gemm` + `TPC` + `Fp32Gemm` launches reading/writing >71.9 GiB HBM.
//! 3. Segmented `3 x 24 GiB = 72 GiB` `DagSession::open_segmented` spanning all
//!    three disjoint SCAL segments across repeated mixed DAG launches.

use super::*;
use crate::{
    kernel::Kernel,
    packets::dag::Operation,
    tpc::{BF16_ADD, Cache, IndexSpace, Tensor},
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Gemm};
use std::time::{Duration, Instant};

const D: usize = 64;
const GUARD: usize = 4096;
const POISON: u8 = 0xa5;
const SHARED_POOL_BYTES: u64 = 512 << 10;
const LARGE_HBM_BYTES: u64 = 72 << 30; // 77,309,411,328 B (> 70,340,165,120 B)
const SEGMENT_CAP_BYTES: u64 = 24 << 30; // 3 x 24 GiB = 72 GiB
const OVER_CAPACITY_BYTES: u64 = 256 << 30; // Valid offline (< 1 TiB), exceeds 96 GiB card
const HIGH_PDMA_PAYLOAD: usize = 10 << 20; // > 8 MiB STAGING -> exercises multi-chunk PDMA at >71.9 GiB
const CONTIG_PAIRS: usize = 16; // 32 launches across two mixed graphs
const SEGMENTED_RUNS: usize = 8;

const BF16_MAT_BYTES: usize = D * D * 2;
const F32_MAT_BYTES: usize = D * D * 4;

fn xorshift_matrix(seed: u32) -> Vec<i32> {
    let mut state = 0x73c1_9e45 ^ seed;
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

fn encode_guarded_bf16(vals: &[i32]) -> Vec<u8> {
    let mut out = vec![POISON; GUARD];
    for &v in vals {
        out.extend_from_slice(&(v as f32).to_le_bytes()[2..]);
    }
    out.resize(out.len() + GUARD, POISON);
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

fn guarded_pattern(len: usize, seed: u32) -> Vec<u8> {
    let mut state = seed | 1;
    let mut out = vec![POISON; GUARD + len + GUARD];
    for byte in &mut out[GUARD..GUARD + len] {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        *byte = (state & 0xff) as u8;
    }
    out
}

fn body_span(buf: ResidentBuffer) -> Result<Span> {
    Ok(buf.subspan(GUARD as u64, buf.bytes() - 2 * GUARD as u64)?)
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
fn build_cross_regime_chain(
    binder: &DagBinder<'_>,
    k_add: StagedKernel,
    add_auth: &Authenticated<'_>,
    a_low: Span,
    b_32g: Span,
    mid_hi: Span,
    tpc_hi: Span,
    b_4g: Span,
    out_cross_4g: Span,
) -> Result<Vec<Node>> {
    let d = D as u32;
    let rows = d * d / 128;
    let space = IndexSpace {
        base: [0; 5],
        grid: [1, rows, 1, 1, 1],
        box_size: [1, 2, 1, 1, 1],
        first_tpc: 0,
    };
    let tpc = binder.tpc_launch(
        k_add,
        add_auth,
        &[
            Tensor::dense(mid_hi, &[128, rows])?,
            Tensor::dense(tpc_hi, &[128, rows])?,
        ],
        &[0x4000], // +2.0 BF16 directly on >71.9 GiB HBM tensors
        space,
        Cache::Prefetch,
    )?;
    Ok(vec![
        Node {
            op: Operation::Gemm(Gemm::bf16(
                d,
                d,
                d,
                Bf16Matrix::new(a_low.address(), a_low.bytes(), d),
                Bf16Matrix::new(b_32g.address(), b_32g.bytes(), d),
                Bf16Matrix::new(mid_hi.address(), mid_hi.bytes(), d),
            )?),
            after: vec![],
        },
        Node {
            op: Operation::Tpc(tpc),
            after: vec![0],
        },
        Node {
            op: Operation::Fp32(Fp32Gemm::new(
                d,
                d,
                d,
                BLayout::Kn,
                Bf16Matrix::new(tpc_hi.address(), tpc_hi.bytes(), d),
                Bf16Matrix::new(b_4g.address(), b_4g.bytes(), d),
                Fp32Matrix::new(out_cross_4g.address(), out_cross_4g.bytes(), d),
            )?),
            after: vec![1],
        },
    ])
}

fn verify_contiguous_72g(add_auth: &Authenticated<'_>) -> Result<()> {
    let open_start = Instant::now();
    let mut session = DagSession::open(DagConfig {
        hbm_bytes: LARGE_HBM_BYTES,
        shared_bytes: SHARED_POOL_BYTES,
    })?;
    let open_time = open_start.elapsed();
    let segments = session.hbm_segments();
    if session.hbm_capacity() != LARGE_HBM_BYTES || segments.is_empty() {
        return Err("unexpected 72 GiB HBM session capacity".into());
    }
    let hbm_base = segments[0].address();
    let bf16_guarded = (BF16_MAT_BYTES + 2 * GUARD) as u64;
    let f32_guarded = (F32_MAT_BYTES + 2 * GUARD) as u64;

    // 1. Low buffer (< 4 GiB offset from hbm_base).
    let low_a_buf = session.alloc_hbm_aligned(bf16_guarded, GUARD as u64)?;
    let cur = low_a_buf.address() + low_a_buf.bytes();

    // 2. Buffer whose active FP32 matrix body straddles a 4 GiB (2^32) VA carry boundary:
    //    leading guard at [boundary - 8 KiB, boundary - 4 KiB),
    //    FP32 matrix body at [boundary - 4 KiB, boundary + 12 KiB),
    //    trailing guard at [boundary + 12 KiB, boundary + 16 KiB).
    let boundary_4g = (cur & !0xffff_ffffu64) + (1u64 << 32);
    let cross_start = boundary_4g - 2 * GUARD as u64;
    if cross_start <= cur {
        return Err("unexpected 4 GiB alignment geometry".into());
    }
    let _sp_to_4g = session.alloc_hbm_aligned(cross_start - cur, GUARD as u64)?;
    let cross_4g_out_buf = session.alloc_hbm_aligned(f32_guarded, GUARD as u64)?;
    let cross_4g_out = body_span(cross_4g_out_buf)?;
    if !(cross_4g_out.address() < boundary_4g
        && cross_4g_out.address() + cross_4g_out.bytes() > boundary_4g)
    {
        return Err(format!(
            "cross_4g_out {:#x}+{} did not straddle {:#x}",
            cross_4g_out.address(),
            cross_4g_out.bytes(),
            boundary_4g
        )
        .into());
    }

    // 3. Buffer strictly above 4 GiB offset from hbm_base.
    let target_over_4g = hbm_base + (4u64 << 30) + (64 << 20);
    let cur2 = cross_4g_out_buf.address() + cross_4g_out_buf.bytes();
    if target_over_4g > cur2 {
        let _sp_4g = session.alloc_hbm_aligned(target_over_4g - cur2, GUARD as u64)?;
    }
    let over_4g_b_buf = session.alloc_hbm_aligned(bf16_guarded, GUARD as u64)?;
    if over_4g_b_buf.address() - hbm_base <= (4u64 << 30) {
        return Err("over_4g_b_buf was not above 4 GiB offset".into());
    }

    // 4. Buffer strictly above 32 GiB offset from hbm_base.
    let target_over_32g = hbm_base + (33u64 << 30);
    let cur3 = over_4g_b_buf.address() + over_4g_b_buf.bytes();
    let _sp_32g = session.alloc_hbm_aligned(target_over_32g - cur3, GUARD as u64)?;
    let over_32g_b_buf = session.alloc_hbm_aligned(bf16_guarded, GUARD as u64)?;
    if over_32g_b_buf.address() - hbm_base <= (32u64 << 30) {
        return Err("over_32g_b_buf was not above 32 GiB offset".into());
    }

    // 5. High-end buffers near the top of the 72 GiB allocation (>71.9 GiB, >70,340,165,120 B).
    let target_high = hbm_base + LARGE_HBM_BYTES - (16 << 20);
    let cur4 = over_32g_b_buf.address() + over_32g_b_buf.bytes();
    let _sp_hi = session.alloc_hbm_aligned(target_high - cur4, GUARD as u64)?;
    let hi_pdma_buf =
        session.alloc_hbm_aligned((HIGH_PDMA_PAYLOAD + 2 * GUARD) as u64, GUARD as u64)?;
    let hi_a_buf = session.alloc_hbm_aligned(bf16_guarded, GUARD as u64)?;
    let hi_b_buf = session.alloc_hbm_aligned(bf16_guarded, GUARD as u64)?;
    let hi_out_f32_buf = session.alloc_hbm_aligned(f32_guarded, GUARD as u64)?;
    let hi_mid_bf16_buf = session.alloc_hbm_aligned(bf16_guarded, GUARD as u64)?;
    let hi_tpc_out_buf = session.alloc_hbm_aligned(bf16_guarded, GUARD as u64)?;
    let high_offset = hi_tpc_out_buf.address() + hi_tpc_out_buf.bytes() - hbm_base;
    if high_offset <= 70_340_165_120 || hi_a_buf.address() - hbm_base <= (70u64 << 30) {
        return Err(format!("high-end offset {high_offset} did not exceed 70 GiB").into());
    }

    // 6. Guarded SRAM intermediates.
    let sram_x_buf = session.alloc_sram_aligned(bf16_guarded, GUARD as u64)?;
    let sram_t1_buf = session.alloc_sram_aligned(bf16_guarded, GUARD as u64)?;
    let sram_t2_buf = session.alloc_sram_aligned(bf16_guarded, GUARD as u64)?;

    // Deterministic host references.
    let hi_a_vals = xorshift_matrix(11);
    let hi_b_vals = xorshift_matrix(12);
    let x_hi = matmul_i32(&hi_a_vals, &hi_b_vals);
    let t1_hi: Vec<i32> = x_hi.iter().map(|&v| v + 2).collect();
    let t2_hi: Vec<i32> = x_hi.iter().map(|&v| v - 4).collect();
    let expected_hi_f32 = encode_guarded_f32(&matmul_i32(&t1_hi, &t2_hi));

    let low_a_vals = xorshift_matrix(21);
    let over_32g_b_vals = xorshift_matrix(22);
    let over_4g_b_vals = xorshift_matrix(23);
    let mid_hi_vals = matmul_i32(&low_a_vals, &over_32g_b_vals);
    let tpc_hi_vals: Vec<i32> = mid_hi_vals.iter().map(|&v| v + 2).collect();
    let expected_mid_hi = encode_guarded_bf16(&mid_hi_vals);
    let expected_tpc_hi = encode_guarded_bf16(&tpc_hi_vals);
    let expected_cross_4g = encode_guarded_f32(&matmul_i32(&tpc_hi_vals, &over_4g_b_vals));

    let low_a_bytes = encode_guarded_bf16(&low_a_vals);
    let over_4g_b_bytes = encode_guarded_bf16(&over_4g_b_vals);
    let over_32g_b_bytes = encode_guarded_bf16(&over_32g_b_vals);
    let hi_a_bytes = encode_guarded_bf16(&hi_a_vals);
    let hi_b_bytes = encode_guarded_bf16(&hi_b_vals);
    let hi_pdma_bytes = guarded_pattern(HIGH_PDMA_PAYLOAD, 0x55aa_1234);

    // 7. Guarded PDMA uploads across all regimes + multi-chunk >8 MiB round-trip at >71.9 GiB.
    let pdma_start = Instant::now();
    session.upload(hi_pdma_buf, &hi_pdma_bytes)?;
    let hi_pdma_readback = session.download(hi_pdma_buf)?;
    if hi_pdma_readback != hi_pdma_bytes {
        return Err("multi-chunk >71.9 GiB guarded PDMA round-trip mismatch".into());
    }
    session.upload(low_a_buf, &low_a_bytes)?;
    session.upload(over_4g_b_buf, &over_4g_b_bytes)?;
    session.upload(over_32g_b_buf, &over_32g_b_bytes)?;
    session.upload(hi_a_buf, &hi_a_bytes)?;
    session.upload(hi_b_buf, &hi_b_bytes)?;
    for buf in [
        cross_4g_out_buf,
        hi_out_f32_buf,
        hi_mid_bf16_buf,
        hi_tpc_out_buf,
        sram_x_buf,
        sram_t1_buf,
        sram_t2_buf,
    ] {
        session.upload(buf, &vec![POISON; buf.bytes() as usize])?;
    }
    let pdma_time = pdma_start.elapsed();

    let k_add = session.stage_kernel(add_auth)?;
    let low_a = body_span(low_a_buf)?;
    let over_4g_b = body_span(over_4g_b_buf)?;
    let over_32g_b = body_span(over_32g_b_buf)?;
    let hi_a = body_span(hi_a_buf)?;
    let hi_b = body_span(hi_b_buf)?;
    let hi_out_f32 = body_span(hi_out_f32_buf)?;
    let hi_mid_bf16 = body_span(hi_mid_bf16_buf)?;
    let hi_tpc_out = body_span(hi_tpc_out_buf)?;
    let sram_x = body_span(sram_x_buf)?;
    let sram_t1 = body_span(sram_t1_buf)?;
    let sram_t2 = body_span(sram_t2_buf)?;

    let prog_a = session.prepare(|binder| {
        build_diamond(
            binder, k_add, add_auth, hi_a, hi_b, sram_x, sram_t1, sram_t2, hi_out_f32,
        )
    })?;
    let prog_b = session.prepare(|binder| {
        build_cross_regime_chain(
            binder,
            k_add,
            add_auth,
            low_a,
            over_32g_b,
            hi_mid_bf16,
            hi_tpc_out,
            over_4g_b,
            cross_4g_out,
        )
    })?;
    if prog_a.increments() != 10
        || prog_a.counters() != [4, 48]
        || prog_b.increments() != 7
        || prog_b.counters() != [4, 24]
    {
        return Err("unexpected large-session DAG increments or SOB counters".into());
    }

    // 8. Repeated alternating launches with ZERO TX/RX in loop.
    let loop_start_counts = session.completions();
    let mut times_a: Vec<Duration> = Vec::with_capacity(CONTIG_PAIRS);
    let mut times_b: Vec<Duration> = Vec::with_capacity(CONTIG_PAIRS);
    let mut doorbells: Vec<Duration> = Vec::with_capacity(2 * CONTIG_PAIRS);
    for _ in 0..CONTIG_PAIRS {
        let ra = session.run(&prog_a)?;
        if ra.sobs != [4, 48, 0, 0, 0, 0, 0, 0] || ra.compute_increments != 10 {
            return Err("unexpected high-end Graph A report".into());
        }
        times_a.push(ra.submit_to_drain);
        doorbells.push(ra.doorbell);

        let rb = session.run(&prog_b)?;
        if rb.sobs != [4, 24, 0, 0, 0, 0, 0, 0] || rb.compute_increments != 7 {
            return Err("unexpected cross-regime Graph B report".into());
        }
        times_b.push(rb.submit_to_drain);
        doorbells.push(rb.doorbell);
    }
    let loop_delta = delta(session.completions(), loop_start_counts);
    let expected_loop_cg = (CONTIG_PAIRS as u64) * 17;
    if loop_delta != [expected_loop_cg, 0, 0] {
        return Err(format!(
            "large-session loop CG mismatch {loop_delta:?}, expected [{expected_loop_cg}, 0, 0]"
        )
        .into());
    }
    session.verify_program(&prog_a)?;
    session.verify_program(&prog_b)?;

    // 9. Exact readback + guard verification across all regimes.
    if session.download(hi_out_f32_buf)? != expected_hi_f32 {
        return Err("high-end (>71.9 GiB) Graph A FP32 output or guard mismatch".into());
    }
    if session.download(hi_mid_bf16_buf)? != expected_mid_hi {
        return Err("high-end (>71.9 GiB) Graph B BF16 intermediate or guard mismatch".into());
    }
    if session.download(hi_tpc_out_buf)? != expected_tpc_hi {
        return Err("high-end (>71.9 GiB) Graph B TPC output or guard mismatch".into());
    }
    if session.download(cross_4g_out_buf)? != expected_cross_4g {
        return Err("4 GiB-straddling Graph B FP32 output or guard mismatch".into());
    }
    if session.download(low_a_buf)? != low_a_bytes
        || session.download(over_4g_b_buf)? != over_4g_b_bytes
        || session.download(over_32g_b_buf)? != over_32g_b_bytes
        || session.download(hi_a_buf)? != hi_a_bytes
        || session.download(hi_b_buf)? != hi_b_bytes
    {
        return Err("resident input buffer corrupted across large-session launches".into());
    }
    // Spot-check subspan readback of high-end multi-chunk PDMA buffer remained intact.
    let tail_check = session.download_range(
        hi_pdma_buf,
        (GUARD + HIGH_PDMA_PAYLOAD - 4096) as u64,
        (4096 + GUARD) as u64,
    )?;
    if tail_check != hi_pdma_bytes[GUARD + HIGH_PDMA_PAYLOAD - 4096..] {
        return Err("high-end PDMA buffer tail or guard modified during DAG launches".into());
    }

    let final_counts = session.completions();
    session.close()?;

    compute::report_distribution("large 72GiB Graph A (high-end diamond)", times_a);
    compute::report_distribution("large 72GiB Graph B (low+32G->72G TPC->4G-carry)", times_b);
    compute::report_distribution("large 72GiB doorbell", doorbells);
    println!(
        "PASS contiguous 72GiB: capacity={} B ({} seg), base={:#x}, cross_4g={:#x} (boundary {:#x}), over_4g=+{:#x}, over_32g=+{:#x}, high_end=+{:#x} ({} B), open={:.3} ms, pdma_setup={:.3} ms, loop_cg={loop_delta:?}, cumulative_cg={final_counts:?}",
        LARGE_HBM_BYTES,
        segments.len(),
        hbm_base,
        cross_4g_out.address(),
        boundary_4g,
        over_4g_b_buf.address() - hbm_base,
        over_32g_b_buf.address() - hbm_base,
        high_offset,
        high_offset,
        open_time.as_secs_f64() * 1e3,
        pdma_time.as_secs_f64() * 1e3,
    );
    Ok(())
}

fn verify_segmented_72g(add_auth: &Authenticated<'_>) -> Result<()> {
    let open_start = Instant::now();
    let mut session = DagSession::open_segmented(
        DagConfig {
            hbm_bytes: LARGE_HBM_BYTES,
            shared_bytes: SHARED_POOL_BYTES,
        },
        SEGMENT_CAP_BYTES,
    )?;
    let open_time = open_start.elapsed();
    let segments = session.hbm_segments();
    if segments.len() != 3
        || session.hbm_capacity() != LARGE_HBM_BYTES
        || session.hbm_max_alloc() != SEGMENT_CAP_BYTES
        || !Span::disjoint(&segments)
    {
        return Err(format!("unexpected segmented HBM geometry: {} segments", segments.len()).into());
    }
    let bf16_guarded = (BF16_MAT_BYTES + 2 * GUARD) as u64;
    let f32_guarded = (F32_MAT_BYTES + 2 * GUARD) as u64;

    // Segment 0 (0..24 GiB): allocate input A near start, then fill segment 0.
    let seg0_a_buf = session.alloc_hbm_aligned(bf16_guarded, GUARD as u64)?;
    if !segments[0].contains(seg0_a_buf.span()) {
        return Err("seg0_a_buf did not land in segment 0".into());
    }
    let _sp0 = session.alloc_hbm_aligned(SEGMENT_CAP_BYTES - bf16_guarded, GUARD as u64)?;

    // Segment 1 (24..48 GiB): advance past 32 GiB cumulative offset, allocate input B, fill segment 1.
    let _sp1a = session.alloc_hbm_aligned(10u64 << 30, GUARD as u64)?;
    let seg1_b_buf = session.alloc_hbm_aligned(bf16_guarded, GUARD as u64)?;
    if !segments[1].contains(seg1_b_buf.span()) {
        return Err("seg1_b_buf did not land in segment 1".into());
    }
    let _sp1b =
        session.alloc_hbm_aligned(SEGMENT_CAP_BYTES - (10u64 << 30) - bf16_guarded, GUARD as u64)?;

    // Segment 2 (48..72 GiB): advance to >71.9 GiB cumulative offset, allocate output C.
    let _sp2 = session.alloc_hbm_aligned(SEGMENT_CAP_BYTES - (1 << 20), GUARD as u64)?;
    let seg2_out_buf = session.alloc_hbm_aligned(f32_guarded, GUARD as u64)?;
    if !segments[2].contains(seg2_out_buf.span()) {
        return Err("seg2_out_buf did not land in segment 2".into());
    }

    let sram_x_buf = session.alloc_sram_aligned(bf16_guarded, GUARD as u64)?;
    let sram_t1_buf = session.alloc_sram_aligned(bf16_guarded, GUARD as u64)?;
    let sram_t2_buf = session.alloc_sram_aligned(bf16_guarded, GUARD as u64)?;

    let a_vals = xorshift_matrix(31);
    let b_vals = xorshift_matrix(32);
    let x_vals = matmul_i32(&a_vals, &b_vals);
    let t1: Vec<i32> = x_vals.iter().map(|&v| v + 2).collect();
    let t2: Vec<i32> = x_vals.iter().map(|&v| v - 4).collect();
    let expected_out = encode_guarded_f32(&matmul_i32(&t1, &t2));
    let a_bytes = encode_guarded_bf16(&a_vals);
    let b_bytes = encode_guarded_bf16(&b_vals);

    session.upload(seg0_a_buf, &a_bytes)?;
    session.upload(seg1_b_buf, &b_bytes)?;
    for buf in [seg2_out_buf, sram_x_buf, sram_t1_buf, sram_t2_buf] {
        session.upload(buf, &vec![POISON; buf.bytes() as usize])?;
    }

    let k_add = session.stage_kernel(add_auth)?;
    let prog = session.prepare(|binder| {
        build_diamond(
            binder,
            k_add,
            add_auth,
            body_span(seg0_a_buf)?,
            body_span(seg1_b_buf)?,
            body_span(sram_x_buf)?,
            body_span(sram_t1_buf)?,
            body_span(sram_t2_buf)?,
            body_span(seg2_out_buf)?,
        )
    })?;

    let loop_start = session.completions();
    let mut times: Vec<Duration> = Vec::with_capacity(SEGMENTED_RUNS);
    for _ in 0..SEGMENTED_RUNS {
        let rep = session.run(&prog)?;
        if rep.sobs != [4, 48, 0, 0, 0, 0, 0, 0] || rep.compute_increments != 10 {
            return Err("unexpected segmented DAG run report".into());
        }
        times.push(rep.submit_to_drain);
    }
    let loop_delta = delta(session.completions(), loop_start);
    if loop_delta != [(SEGMENTED_RUNS as u64) * 10, 0, 0] {
        return Err(format!("segmented loop CG mismatch {loop_delta:?}").into());
    }
    session.verify_program(&prog)?;
    if session.download(seg2_out_buf)? != expected_out {
        return Err("segmented 72 GiB output or guard mismatch".into());
    }
    if session.download(seg0_a_buf)? != a_bytes || session.download(seg1_b_buf)? != b_bytes {
        return Err("segmented 72 GiB input corrupted".into());
    }
    let final_counts = session.completions();
    session.close()?;

    compute::report_distribution("segmented 3x24GiB diamond", times);
    println!(
        "PASS segmented 3x24GiB: segs=[{:#x}, {:#x}, {:#x}], a={:#x}, b={:#x}, out={:#x}, open={:.3} ms, loop_cg={loop_delta:?}, cumulative_cg={final_counts:?}",
        segments[0].address(),
        segments[1].address(),
        segments[2].address(),
        seg0_a_buf.address(),
        seg1_b_buf.address(),
        seg2_out_buf.address(),
        open_time.as_secs_f64() * 1e3,
    );
    Ok(())
}

/// Run the standalone large (>70 GiB) contiguous and segmented resident DAG
/// verification under one exclusive card lease.
pub fn large_sweep(add_path: &Path) -> Result<()> {
    let total_start = Instant::now();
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

    // 1. Live over-capacity check: 256 GiB passes offline validation (< 1 TiB aperture)
    //    but must fail closed cleanly against the card's free global_hbm pool.
    let over_cfg = DagConfig {
        hbm_bytes: OVER_CAPACITY_BYTES,
        shared_bytes: SHARED_POOL_BYTES,
    };
    over_cfg.validate()?;
    match DagSession::open(over_cfg) {
        Ok(s) => {
            let _ = s.close();
            return Err("over-capacity 256 GiB DagSession unexpectedly succeeded".into());
        }
        Err(e) => {
            println!("PASS over-capacity rejected cleanly: {e}");
        }
    }

    // 2. Contiguous 72 GiB (> 70,340,165,120 B) session spanning <4G, 4G-carry, >4G, >32G, >71.9G.
    verify_contiguous_72g(&add_auth)?;

    // 3. Segmented 3 x 24 GiB = 72 GiB session spanning 3 disjoint SCAL segments.
    verify_segmented_72g(&add_auth)?;

    println!(
        "PASS --dag-large complete in {:.3} ms",
        total_start.elapsed().as_secs_f64() * 1e3
    );
    Ok(())
}
