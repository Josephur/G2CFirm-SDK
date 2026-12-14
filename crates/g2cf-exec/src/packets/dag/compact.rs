// SPDX-License-Identifier: MIT OR Apache-2.0
//! Checked Compact MME Mode 3 train definitions and DAG-level run-table plans.

use super::{PacketError, Result};
use crate::{arena::Span, packets::train::MAX_WDS, tpc::Element};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp8Matrix, Gemm, Input};
use g2cf_proto::mme_indirect::{
    CAP_ALL, CAP_COMPACT_PITCHES, CAP_COMPACT_SRAM_B, COMPACT_FP8, COMPACT_MAX_RUNS,
    COMPACT_PITCHED, COMPACT_RUN_BYTES, COMPACT_SLOT_BYTES, COMPACT_TRANS_B, G2CF_HBM_WINDOW_MASK,
    G2CF_HBM_WINDOW_SIZE, G2CF_MME_TABLE_MAX_ENTRIES, G2cfMmeCompactRun, G2cfMmeCtrlV1,
    fp8_143_bias, is_valid_user_hbm_va, validate_compact_runs_with_caps,
};

// Offline construction can encode every supported wire layout. Preparation
// validates the sealed bytes against the actual pair before any DMA.
pub(super) const KNOWN_CAPS: u32 = CAP_ALL | CAP_COMPACT_SRAM_B | CAP_COMPACT_PITCHES;

/// Maximum single-tile template height admitted for Compact MME trains inside a
/// DAG (`Gemm::contiguous` keeps `tile_count() == 1` for `M <= 64` on both
/// `2048×1024` and `512×2048`).
pub const MAX_COMPACT_ROWS: u32 = 64;

/// Check whether `[addr, addr + bytes)` lies entirely in user HBM within a
/// single 256 MiB `ARC_REGION6_HBM2` window.
pub(crate) fn in_single_hbm2_window(addr: u64, bytes: u64) -> bool {
    if bytes == 0 || bytes > u64::from(G2CF_HBM_WINDOW_SIZE) {
        return false;
    }
    let Some(end) = addr.checked_add(bytes) else {
        return false;
    };
    let last = end - 1;
    is_valid_user_hbm_va(addr) && is_valid_user_hbm_va(last) && (addr >> 28) == (last >> 28)
}

/// Check whether two HBM spans lie inside the exact same 256 MiB
/// `ARC_REGION6_HBM2` window and do not overlap.
pub(crate) fn share_hbm2_window(a: Span, b: Span) -> bool {
    in_single_hbm2_window(a.address(), a.bytes())
        && in_single_hbm2_window(b.address(), b.bytes())
        && (a.address() >> 28) == (b.address() >> 28)
        && !a.overlaps(b)
}

/// A checked, homogeneous routed Compact MME Mode 3 train (`1..=64` slots,
/// `1..=65,536` strided weight matrices in `B`, `1..=64` template rows,
/// single-tile full-K geometry such as `2048×1024` or `512×2048` in BF16 or
/// FP8-143).
///
/// Static descriptors bind `A` and `C` (in HBM or SRAM) with neutral `FP8_BIAS`
/// (`0x77` for FP8-143, `0` for BF16). On each work descriptor, the pinned
/// `eng_g2cf_mme.bin` reads one 4-byte `G2cfMmeCompactSlot` word
/// from `routes`, patches `B`, clips `A`/`C` `validElements[1]` to `m_rows`,
/// applies the per-run hardware `FP8_BIAS`, or emits a null completion when
/// `m_rows == 0`.
#[derive(Clone, Debug)]
pub struct CompactTrain {
    k: u32,
    n: u32,
    rows: u32,
    slots: u32,
    input_width: u32,
    a: Span,
    b: Span,
    b_accessed: Span,
    count: u32,
    stride_bytes: u32,
    c: Span,
    routes: Span,
    runs: Vec<G2cfMmeCompactRun>,
    plans: Vec<Gemm>,
}

impl CompactTrain {
    /// Construct a checked Compact MME train over a strided weight bank `b` of
    /// `count` matrices (`1..=65,536`, e.g. `256`) separated by `stride_bytes`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        k: u32,
        n: u32,
        rows: u32,
        slots: u32,
        runs: &[(u32, Input)],
        a: Span,
        b: Span,
        count: u32,
        stride_bytes: u32,
        c: Span,
        routes: Span,
    ) -> Result<Self> {
        if !is_valid_user_hbm_va(b.address()) {
            return Err(PacketError::Address);
        }
        Self::with_layout(
            k,
            n,
            rows,
            slots,
            runs,
            a,
            b,
            count,
            stride_bytes,
            c,
            routes,
            BLayout::Kn,
            [k, n, n],
        )
    }

    /// Opt in to caller-owned device SRAM B banks, independent row pitches,
    /// or FP8-143 Nk storage. A and C consist of `slots * rows` physical rows,
    /// ending at the last active element, without trailing padding. B holds
    /// `count` matrices separated by `stride_bytes`. Pitches are in elements.
    /// Each template must fit one paired activation. BF16 B uses Kn.
    ///
    /// The session verifies both live ARC capabilities before uploading the
    /// plan. A producer must write the complete checked B view before use.
    #[allow(clippy::too_many_arguments)]
    pub fn with_layout(
        k: u32,
        n: u32,
        rows: u32,
        slots: u32,
        runs: &[(u32, Input)],
        a: Span,
        b: Span,
        count: u32,
        stride_bytes: u32,
        c: Span,
        routes: Span,
        b_layout: BLayout,
        row_strides: [u32; 3],
    ) -> Result<Self> {
        if !(1..=MAX_WDS as u32).contains(&slots)
            || !(1..=MAX_COMPACT_ROWS).contains(&rows)
            || runs.is_empty()
            || runs.len() > slots as usize
            || runs.len() > COMPACT_MAX_RUNS as usize
            || !(1..=G2CF_MME_TABLE_MAX_ENTRIES).contains(&count)
        {
            return Err(PacketError::Job);
        }
        let width = runs[0].1.bytes();
        if runs.iter().any(|(_, input)| input.bytes() != width) {
            return Err(PacketError::Job);
        }
        let [lda, ldb, ldc] = row_strides;
        let trans_b = b_layout == BLayout::Nk;
        let (b_rows, b_width) = if trans_b { (n, k) } else { (k, n) };
        if k == 0 || n == 0 || lda < k || ldb < b_width || ldc < n || (trans_b && width != 1) {
            return Err(PacketError::Job);
        }
        let pitched = trans_b || row_strides != [k, n, n];
        let extent = |height: u32, pitch: u32, columns: u32, bytes: u32| {
            (u64::from(height - 1) * u64::from(pitch) + u64::from(columns))
                .checked_mul(u64::from(bytes))
                .ok_or(PacketError::Length)
        };
        let matrix_bytes = extent(b_rows, ldb, b_width, width)?;
        if u64::from(stride_bytes) < matrix_bytes || !stride_bytes.is_multiple_of(width) {
            return Err(PacketError::Alignment);
        }
        let bank_span = u64::from(count - 1)
            .checked_mul(u64::from(stride_bytes))
            .and_then(|off| off.checked_add(matrix_bytes))
            .filter(|&span| span <= u64::from(u32::MAX))
            .ok_or(PacketError::Length)?;
        let a_bytes = extent(slots * rows, lda, k, width)?;
        let c_bytes = extent(slots * rows, ldc, n, 2)?;
        let routes_bytes = u64::from(slots) * COMPACT_SLOT_BYTES as u64;
        if a.bytes() != a_bytes
            || c.bytes() != c_bytes
            || routes.bytes() != routes_bytes
            || b.bytes() < bank_span
            || !routes.address().is_multiple_of(COMPACT_SLOT_BYTES as u64)
            || !in_single_hbm2_window(routes.address(), routes.bytes())
        {
            return Err(PacketError::Address);
        }
        let b_accessed = b.subspan(0, bank_span).map_err(|_| PacketError::Address)?;
        if !Span::disjoint(&[a, b_accessed, c, routes]) {
            return Err(PacketError::Address);
        }

        let mut compact_runs = Vec::with_capacity(runs.len());
        for &(end, input) in runs {
            let (flags, fp8_bias) = match input {
                Input::Bf16 => (0, 0),
                Input::Fp8_143 { bias_a, bias_b } => (
                    COMPACT_FP8,
                    fp8_143_bias(bias_a.into(), bias_b.into(), 0).map_err(|_| PacketError::Job)?,
                ),
            };
            let (flags, reserved) = if pitched {
                let order = if trans_b { COMPACT_TRANS_B } else { 0 };
                (flags | COMPACT_PITCHED | order, [lda, ldb, ldc, 0])
            } else {
                (flags, [0; 4])
            };
            compact_runs.push(G2cfMmeCompactRun {
                b: [b.address(); 2],
                end,
                count,
                stride_bytes,
                k,
                n,
                max_rows: rows,
                flags,
                fp8_bias,
                reserved,
            });
        }
        validate_compact_runs_with_caps(&compact_runs, slots, KNOWN_CAPS)
            .map_err(|_| PacketError::Job)?;

        // Neutral static bias: non-default FP8 scales must always come from
        // the firmware's per-run 0xB298 write, never from static descriptors.
        let mut plans = Vec::with_capacity(slots as usize);
        let a_step = u64::from(rows) * u64::from(lda) * u64::from(width);
        let c_step = u64::from(rows) * u64::from(ldc) * 2;
        let a_used = extent(rows, lda, k, width)?;
        let c_used = extent(rows, ldc, n, 2)?;
        for run in &compact_runs {
            for index in plans.len() as u32..run.end {
                let src = a.address() + u64::from(index) * a_step;
                let dst = c.address() + u64::from(index) * c_step;
                run.validate_template_with_caps([src; 2], [dst; 2], rows, KNOWN_CAPS)
                    .map_err(|_| PacketError::Address)?;
                let output = Bf16Matrix::new(dst, c_used, ldc);
                let gemm = if width == 2 {
                    Gemm::bf16(
                        rows,
                        k,
                        n,
                        Bf16Matrix::new(src, a_used, lda),
                        Bf16Matrix::new(b.address(), matrix_bytes, ldb),
                        output,
                    )
                } else {
                    Gemm::fp8_143(
                        rows,
                        k,
                        n,
                        b_layout,
                        Fp8Matrix::new(src, a_used, lda, 7),
                        Fp8Matrix::new(b.address(), matrix_bytes, ldb, 7),
                        output,
                    )
                }
                .map_err(|_| PacketError::Job)?;
                if gemm.tile_count() != 1 {
                    return Err(PacketError::Job);
                }
                plans.push(gemm);
            }
        }
        Ok(Self {
            k,
            n,
            rows,
            slots,
            input_width: width,
            a,
            b,
            b_accessed,
            count,
            stride_bytes,
            c,
            routes,
            runs: compact_runs,
            plans,
        })
    }

    /// Convenience constructor for tightly packed weight banks
    /// (`stride_bytes = k * n * input.bytes()`).
    #[allow(clippy::too_many_arguments)]
    pub fn packed(
        k: u32,
        n: u32,
        rows: u32,
        slots: u32,
        runs: &[(u32, Input)],
        a: Span,
        b: Span,
        count: u32,
        c: Span,
        routes: Span,
    ) -> Result<Self> {
        let width = runs.first().ok_or(PacketError::Job)?.1.bytes();
        let stride = k
            .checked_mul(n)
            .and_then(|e| e.checked_mul(width))
            .ok_or(PacketError::Length)?;
        Self::new(k, n, rows, slots, runs, a, b, count, stride, c, routes)
    }

    pub const fn k(&self) -> u32 {
        self.k
    }

    pub const fn n(&self) -> u32 {
        self.n
    }

    pub const fn rows(&self) -> u32 {
        self.rows
    }

    pub const fn slots(&self) -> u32 {
        self.slots
    }

    /// Physical A, B and C pitches in elements.
    pub fn row_strides(&self) -> [u32; 3] {
        self.plans[0].row_strides()
    }

    /// Storage order of each B matrix.
    pub fn b_layout(&self) -> BLayout {
        self.plans[0].b_layout()
    }

    pub const fn count(&self) -> u32 {
        self.count
    }

    pub const fn stride_bytes(&self) -> u32 {
        self.stride_bytes
    }

    pub const fn a(&self) -> Span {
        self.a
    }

    pub const fn b(&self) -> Span {
        self.b
    }

    pub(crate) const fn b_accessed(&self) -> Span {
        self.b_accessed
    }

    pub const fn c(&self) -> Span {
        self.c
    }

    pub const fn routes(&self) -> Span {
        self.routes
    }

    pub(crate) fn input_element(&self) -> Element {
        if self.input_width == 2 {
            Element::Bf16
        } else {
            Element::Fp8_143
        }
    }

    pub(crate) const fn input_width(&self) -> u32 {
        self.input_width
    }

    pub(crate) fn runs(&self) -> &[G2cfMmeCompactRun] {
        &self.runs
    }

    pub(crate) fn plans(&self) -> &[Gemm] {
        &self.plans
    }
}

/// Serialized Compact Mode 3 run table, live control configuration, and
/// per-core counter expectations compiled into a [`super::Dag`].
#[derive(Clone, Debug)]
#[cfg_attr(
    not(any(test, all(target_os = "linux", target_arch = "x86_64"))),
    allow(dead_code)
)]
pub(crate) struct DagCompactPlan {
    pub(crate) cfg: G2cfMmeCtrlV1,
    pub(crate) table_span: Span,
    pub(crate) table_bytes: Vec<u8>,
    pub(crate) total_mme_wds: u32,
    pub(crate) compact_wds: u32,
    pub(crate) passthrough_wds: u32,
    pub(crate) resets_wd_seq: bool,
    pub(crate) passthrough_zero_spans: Vec<Span>,
}

impl DagCompactPlan {
    pub(crate) fn router_hbm_off(route_base: u64) -> u32 {
        route_base as u32 & G2CF_HBM_WINDOW_MASK
    }

    /// Revalidate the exact serialized run table against the live pair.
    pub(crate) fn validate_caps(&self, caps: u32) -> Result<Vec<G2cfMmeCompactRun>> {
        if self.table_bytes.len() != self.cfg.table_entries as usize * COMPACT_RUN_BYTES {
            return Err(PacketError::Length);
        }
        let runs = self
            .table_bytes
            .chunks_exact(COMPACT_RUN_BYTES)
            .map(|chunk| G2cfMmeCompactRun::from_le_bytes(chunk).map_err(|_| PacketError::Job))
            .collect::<Result<Vec<_>>>()?;
        validate_compact_runs_with_caps(&runs, self.total_mme_wds, caps)
            .map_err(|_| PacketError::Job)?;
        Ok(runs)
    }

    /// Prove that every MME work descriptor in `[wd_start, wd_start + wds)`
    /// executes pure stock passthrough under this Compact Mode 3 plan (writing
    /// only `0xb14c`, `0xb154`, and `0xb004`, with zero-checked route words and
    /// monotonic `wd_seq` across lists). Fails closed on any ambiguity.
    pub(crate) fn proves_passthrough(&self, wd_start: u32, wds: u32) -> bool {
        use g2cf_proto::mme_indirect::{
            CTRL_FLAG_COMPACT_BUCKETS, CTRL_FLAG_RESET_ON_ALLOC_BARRIER,
            CTRL_FLAG_RESET_ON_DISPATCH_ECB, MODE_BUCKET_V2, validate_ctrl_config,
        };
        let Some(wd_end) = wd_start.checked_add(wds) else {
            return false;
        };
        if wds == 0
            || wd_end > self.total_mme_wds
            || self.resets_wd_seq
            || self.cfg.mode != MODE_BUCKET_V2
            || (self.cfg.flags & CTRL_FLAG_COMPACT_BUCKETS) == 0
            || (self.cfg.flags
                & (CTRL_FLAG_RESET_ON_DISPATCH_ECB | CTRL_FLAG_RESET_ON_ALLOC_BARRIER))
                != 0
            || validate_ctrl_config(&self.cfg).is_err()
        {
            return false;
        }
        let Ok(runs) = self.validate_caps(KNOWN_CAPS) else {
            return false;
        };
        let mut start = 0u32;
        let mut matched_run = None;
        for run in &runs {
            if start <= wd_start && wd_end <= run.end {
                if *run == G2cfMmeCompactRun::passthrough(run.end) {
                    matched_run = Some((start, run.end));
                }
                break;
            }
            start = run.end;
        }
        let Some((run_start, run_end)) = matched_run else {
            return false;
        };
        let want_off =
            u64::from(self.cfg.router_hbm_off) + u64::from(wd_start) * COMPACT_SLOT_BYTES as u64;
        let want_bytes = u64::from(wds) * COMPACT_SLOT_BYTES as u64;
        let run_off =
            u64::from(self.cfg.router_hbm_off) + u64::from(run_start) * COMPACT_SLOT_BYTES as u64;
        let run_bytes = u64::from(run_end - run_start) * COMPACT_SLOT_BYTES as u64;
        self.passthrough_zero_spans.iter().any(|span| {
            let span_off = u64::from(span.address() as u32 & G2CF_HBM_WINDOW_MASK);
            span_off == run_off
                && span.bytes() == run_bytes
                && want_off >= span_off
                && want_off + want_bytes <= span_off + span.bytes()
        })
    }
}

#[cfg(test)]
mod tests;
