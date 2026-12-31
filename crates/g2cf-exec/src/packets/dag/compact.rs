// SPDX-License-Identifier: MIT OR Apache-2.0
//! Checked Compact MME Mode 3 train definitions and DAG-level run-table plans.

use super::{PacketError, Result};
use crate::{
    arena::{Arena, Span},
    packets::train::{Activation, MAX_WDS},
    tpc::Element,
};
use g2cf_mme_desc::{
    BLayout, Bf16Matrix, Descriptor, Error as MatrixError, Fp8Matrix, Fp32Gemm, Fp32Matrix, Gemm,
    Input, MAX_BF16_K,
};
use g2cf_proto::mem_map::SRAM_SIZE;
use g2cf_proto::mme_indirect::{
    CAP_ALL, CAP_COMPACT_PITCHES, CAP_COMPACT_ROWS_128, CAP_COMPACT_SRAM_B, COMPACT_FP8,
    COMPACT_MAX_RUNS, COMPACT_PITCHED, COMPACT_RUN_BYTES, COMPACT_SLOT_BYTES, COMPACT_TRANS_B,
    G2CF_HBM_WINDOW_MASK, G2CF_HBM_WINDOW_SIZE, G2CF_MME_MAX_DIM_V2, G2CF_MME_TABLE_MAX_ENTRIES,
    G2cfMmeCompactRun, G2cfMmeCtrlV1, fp8_143_bias, is_valid_user_hbm_va,
    validate_compact_runs_with_caps,
};

// Offline construction can encode every supported wire layout. Preparation
// validates the sealed bytes against the actual pair before any DMA.
pub(super) const KNOWN_CAPS: u32 =
    CAP_ALL | CAP_COMPACT_SRAM_B | CAP_COMPACT_PITCHES | CAP_COMPACT_ROWS_128;

/// Tallest slot of a Compact MME train. Slots above 64 rows use the wide
/// 128-row walk of [`Gemm::with_short_rows`], which keeps the storage order
/// of B and every pitch. Two engines hold no more than 128 rows by 1024
/// columns in their accumulators, so taller slots would need a second walk.
pub const MAX_COMPACT_ROWS: u32 = 128;

/// Tallest tile of a [`CompactTrain::from_fp32`] product.
const MAX_FP32_TILE_ROWS: u32 = 64;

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

/// Turn a checked matrix range back into a span of its aperture.
fn matrix_span((address, bytes): (u64, u64)) -> Result<Span> {
    let span = match Arena::hbm(address, bytes) {
        Ok(arena) => arena.backing(),
        Err(_) => {
            let sram = Arena::sram(SRAM_SIZE)
                .map_err(|_| PacketError::Address)?
                .backing();
            let offset = address
                .checked_sub(sram.address())
                .ok_or(PacketError::Address)?;
            sram.subspan(offset, bytes)
                .map_err(|_| PacketError::Address)?
        }
    };
    Ok(span)
}

/// Static descriptor of one slot, always a single paired activation.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Template {
    Bf16(Gemm),
    Fp32(Fp32Gemm),
}

impl Template {
    fn row_strides(&self) -> [u32; 3] {
        match self {
            Self::Bf16(g) => g.row_strides(),
            Self::Fp32(g) => g.row_strides(),
        }
    }

    fn b_layout(&self) -> BLayout {
        match self {
            Self::Bf16(g) => g.b_layout(),
            Self::Fp32(g) => g.b_layout(),
        }
    }

    pub(crate) const fn tile_count(&self) -> u32 {
        match self {
            Self::Bf16(g) => g.tile_count(),
            Self::Fp32(g) => g.tile_count(),
        }
    }

    pub(crate) fn descriptor(
        &self,
        tile: u32,
        engine: u32,
        sob: u32,
    ) -> std::result::Result<Descriptor, MatrixError> {
        match self {
            Self::Bf16(g) => g.descriptor(tile, engine, sob),
            Self::Fp32(g) => g.descriptor(tile, engine, sob),
        }
    }

    #[cfg(test)]
    pub(crate) fn matrix_spans(&self) -> [(u64, u64); 3] {
        match self {
            Self::Bf16(g) => g.matrix_spans(),
            Self::Fp32(g) => g.matrix_spans(),
        }
    }
}

impl Activation for Template {
    fn tile_count(&self) -> u32 {
        self.tile_count()
    }
    fn descriptor(
        &self,
        tile: u32,
        engine: u32,
        sob: u32,
    ) -> std::result::Result<Descriptor, MatrixError> {
        self.descriptor(tile, engine, sob)
    }
}

/// A checked, homogeneous routed Compact MME Mode 3 train (`1..=64` slots,
/// `1..=65,536` strided weight matrices in `B`, `1..=128` template rows,
/// single-tile full-K geometry such as `2048×1024` or `512×2048` in BF16 or
/// FP8-143). Slots of 65 to 128 rows read B once for all their rows.
///
/// Static descriptors bind `A` and `C` (in HBM or SRAM) with neutral `FP8_BIAS`
/// (`0x77` for FP8-143, `0` for BF16). On each work descriptor, the pinned
/// `eng_g2cf_mme.bin` reads one 4-byte `G2cfMmeCompactSlot` word
/// from `routes`, patches `B`, clips `A`/`C` `validElements[1]` to `m_rows`,
/// applies the per-run hardware `FP8_BIAS`, or emits a null completion when
/// `m_rows == 0`.
///
/// [`Self::from_fp32`] instead covers the tile grid of one FP32-output
/// product. Its slots share A rows and C rows, so the slot heights do not
/// stack.
#[derive(Clone, Debug)]
pub struct CompactTrain {
    k: u32,
    n: u32,
    rows: u32,
    slots: u32,
    logical_slots: u32,
    input_width: u32,
    fp32_output: bool,
    a: Span,
    b: Span,
    b_accessed: Span,
    count: u32,
    stride_bytes: u32,
    c: Span,
    routes: Span,
    runs: Vec<G2cfMmeCompactRun>,
    plans: Vec<Template>,
    product: Option<Fp32Gemm>,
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
                let gemm = if rows > 64 {
                    gemm.with_short_rows().ok_or(PacketError::Job)?
                } else {
                    gemm
                };
                if gemm.tile_count() != 1 {
                    return Err(PacketError::Job);
                }
                plans.push(Template::Bf16(gemm));
            }
        }
        Ok(Self {
            k,
            n,
            rows,
            slots,
            logical_slots: slots,
            input_width: width,
            fp32_output: false,
            a,
            b,
            b_accessed,
            count,
            stride_bytes,
            c,
            routes,
            runs: compact_runs,
            plans,
            product: None,
        })
    }

    /// Construct a checked Compact MME train over a strided weight bank `b` of
    /// `count` matrices (`1..=65,536`) separated by `stride_bytes`, with direct
    /// FP32 (4-byte) output stores in `c`.
    ///
    /// Supports [`Input::Bf16`] and [`Input::Fp8_143`], [`BLayout::Kn`] and
    /// [`BLayout::Nk`] (BF16 `Nk` requires dense `ldb == k`), user HBM or
    /// device SRAM for `b` (128-byte aligned base and `stride_bytes`), user HBM
    /// for `a` and `c`, and `routes` inside a single 256 MiB HBM2 window.
    ///
    /// `rows` may be in `1..=64`, or `128` when [`Fp32Gemm::is_short_rows`]
    /// applies (dense 128-byte aligned `Kn`, `n > 512`, `n % 128 == 0`, within
    /// hardware column-loop limits). Output width `n` may span multiple column
    /// tiles (`col_tiles = n.div_ceil(tile_width)`), including a narrower final
    /// column tile; total work descriptors `logical_slots * col_tiles` must fit
    /// `1..=64`.
    ///
    /// Work descriptors and route words are ordered column-tile-major: column
    /// tile `col` (`0..col_tiles`) and logical slot `slot` (`0..logical_slots`)
    /// occupy index `col * logical_slots + slot`, producing `col_tiles` run
    /// records (`1..=64`). Each route word is `(m_rows << 16) | expert_id`
    /// (`m_rows` in `1..=rows`, `expert_id` in `0..count`), or `0` for a null
    /// descriptor skip.
    ///
    /// Unlike [`Self::from_fp32`], this train is not tied to a single stock
    /// product, so `a` and `b_accessed` (including double-buffered device SRAM
    /// banks) may lie in declared DAG reuse spans while `c` and `routes` remain
    /// single-assignment.
    #[allow(clippy::too_many_arguments)]
    pub fn fp32_with_layout(
        k: u32,
        n: u32,
        rows: u32,
        logical_slots: u32,
        input: Input,
        a: Span,
        b: Span,
        count: u32,
        stride_bytes: u32,
        c: Span,
        routes: Span,
        b_layout: BLayout,
        row_strides: [u32; 3],
    ) -> Result<Self> {
        if !(1..=MAX_WDS as u32).contains(&logical_slots)
            || !(1..=MAX_COMPACT_ROWS).contains(&rows)
            || !(1..=G2CF_MME_TABLE_MAX_ENTRIES).contains(&count)
        {
            return Err(PacketError::Job);
        }
        let width = input.bytes();
        let [lda, ldb, ldc] = row_strides;
        let trans_b = b_layout == BLayout::Nk;
        let (b_rows, b_width) = if trans_b { (n, k) } else { (k, n) };
        if k == 0 || k > MAX_BF16_K || n == 0 || lda < k || ldb < b_width || ldc < n {
            return Err(PacketError::Job);
        }
        if lda.max(ldb).max(ldc) > G2CF_MME_MAX_DIM_V2 {
            return Err(PacketError::Pitch);
        }
        // Firmware compact_view_bytes() supports COMPACT_TRANS_B only for FP8.
        // BF16 Nk is exact only when B rows are dense (ldb == k).
        if trans_b && width == 2 && ldb != k {
            return Err(PacketError::Job);
        }
        let (base_flags, fp8_bias) = match input {
            Input::Bf16 => (0, 0),
            Input::Fp8_143 { bias_a, bias_b } => (
                COMPACT_FP8,
                fp8_143_bias(bias_a.into(), bias_b.into(), 0).map_err(|_| PacketError::Job)?,
            ),
        };
        if !is_valid_user_hbm_va(a.address()) || !is_valid_user_hbm_va(c.address()) {
            return Err(PacketError::Address);
        }
        if !b.address().is_multiple_of(128) || !stride_bytes.is_multiple_of(128) {
            return Err(PacketError::Alignment);
        }
        let extent = |height: u32, pitch: u32, columns: u32, bytes: u32| {
            (u64::from(height - 1) * u64::from(pitch) + u64::from(columns))
                .checked_mul(u64::from(bytes))
                .ok_or(PacketError::Length)
        };
        let matrix_bytes = extent(b_rows, ldb, b_width, width)?;
        if u64::from(stride_bytes) < matrix_bytes {
            return Err(PacketError::Alignment);
        }
        let bank_span = u64::from(count - 1)
            .checked_mul(u64::from(stride_bytes))
            .and_then(|off| off.checked_add(matrix_bytes))
            .filter(|&span| span <= u64::from(u32::MAX))
            .ok_or(PacketError::Length)?;
        let total_rows = logical_slots.checked_mul(rows).ok_or(PacketError::Length)?;
        let a_bytes = extent(total_rows, lda, k, width)?;
        let c_bytes = extent(total_rows, ldc, n, 4)?;
        if a.bytes() != a_bytes || c.bytes() != c_bytes || b.bytes() < bank_span {
            return Err(PacketError::Address);
        }
        let b_accessed = b.subspan(0, bank_span).map_err(|_| PacketError::Address)?;

        // Probe one logical slot with neutral FP8 bias (7, 7) to determine the
        // exact single-row-block hardware tiling and short-row eligibility.
        let a_used = extent(rows, lda, k, width)?;
        let c_full_used = extent(rows, ldc, n, 4)?;
        let prototype = if width == 2 {
            Fp32Gemm::new(
                rows,
                k,
                n,
                b_layout,
                Bf16Matrix::new(a.address(), a_used, lda),
                Bf16Matrix::new(b.address(), matrix_bytes, ldb),
                Fp32Matrix::new(c.address(), c_full_used, ldc),
            )
        } else {
            Fp32Gemm::fp8_143(
                rows,
                k,
                n,
                b_layout,
                Fp8Matrix::new(a.address(), a_used, lda, 7),
                Fp8Matrix::new(b.address(), matrix_bytes, ldb, 7),
                Fp32Matrix::new(c.address(), c_full_used, ldc),
            )
        }
        .map_err(|_| PacketError::Job)?;
        if prototype.row_tile_count() != 1
            || prototype.is_diagonal_halves()
            || (rows > MAX_FP32_TILE_ROWS && !prototype.is_short_rows())
        {
            return Err(PacketError::Job);
        }
        let [_, tile_width] = prototype.tile_shape();
        let col_width = tile_width.min(n);
        let col_tiles = prototype.tile_count();
        let slots = logical_slots
            .checked_mul(col_tiles)
            .ok_or(PacketError::Length)?;
        if slots > MAX_WDS as u32 || col_tiles > COMPACT_MAX_RUNS {
            return Err(PacketError::Job);
        }
        let routes_bytes = u64::from(slots) * COMPACT_SLOT_BYTES as u64;
        if routes.bytes() != routes_bytes
            || !routes.address().is_multiple_of(COMPACT_SLOT_BYTES as u64)
            || !in_single_hbm2_window(routes.address(), routes.bytes())
            || !Span::disjoint(&[a, b_accessed, c, routes])
        {
            return Err(PacketError::Address);
        }

        let pitched = col_tiles > 1 || trans_b || row_strides != [k, n, n];
        let mut compact_runs = Vec::with_capacity(col_tiles as usize);
        let mut plans = Vec::with_capacity(slots as usize);
        let a_step = u64::from(rows) * u64::from(lda) * u64::from(width);
        let c_step = u64::from(rows) * u64::from(ldc) * 4;
        for col in 0..col_tiles {
            let col_start = col * col_width;
            let tile_n = (n - col_start).min(col_width);
            let b_col_off = if trans_b {
                u64::from(col_start) * u64::from(ldb) * u64::from(width)
            } else {
                u64::from(col_start) * u64::from(width)
            };
            let b_col = b
                .address()
                .checked_add(b_col_off)
                .ok_or(PacketError::Address)?;
            if !b_col.is_multiple_of(128) {
                return Err(PacketError::Alignment);
            }
            let (flags, reserved) = if pitched {
                if trans_b && width == 1 {
                    (
                        base_flags | COMPACT_PITCHED | COMPACT_TRANS_B,
                        [lda, ldb, ldc, 0],
                    )
                } else if trans_b {
                    // Dense BF16 N×K tile has the same byte extent as dense K×N.
                    (COMPACT_PITCHED, [lda, tile_n, ldc, 0])
                } else {
                    (base_flags | COMPACT_PITCHED, [lda, ldb, ldc, 0])
                }
            } else {
                (base_flags, [0; 4])
            };
            compact_runs.push(G2cfMmeCompactRun {
                b: [b_col; 2],
                end: (col + 1) * logical_slots,
                count,
                stride_bytes,
                k,
                n: tile_n,
                max_rows: rows,
                flags,
                fp8_bias,
                reserved,
            });
        }
        validate_compact_runs_with_caps(&compact_runs, slots, KNOWN_CAPS)
            .map_err(|_| PacketError::Job)?;

        for (col, run) in compact_runs.iter().enumerate() {
            let col_start = col as u32 * col_width;
            let tile_n = run.n;
            let b_tile_bytes = if trans_b {
                extent(tile_n, ldb, k, width)?
            } else {
                extent(k, ldb, tile_n, width)?
            };
            let c_tile_used = extent(rows, ldc, tile_n, 4)?;
            for slot in 0..logical_slots {
                let src = a.address() + u64::from(slot) * a_step;
                let dst = c.address() + u64::from(slot) * c_step + u64::from(col_start) * 4;
                // Template helper checks two-byte C; Fp32Gemm below checks the
                // complete four-byte FP32 tile extent and alignment.
                run.validate_template_with_caps([src; 2], [dst; 2], rows, KNOWN_CAPS)
                    .map_err(|_| PacketError::Address)?;
                let tile = if width == 2 {
                    Fp32Gemm::new(
                        rows,
                        k,
                        tile_n,
                        b_layout,
                        Bf16Matrix::new(src, a_used, lda),
                        Bf16Matrix::new(run.b[0], b_tile_bytes, ldb),
                        Fp32Matrix::new(dst, c_tile_used, ldc),
                    )
                } else {
                    Fp32Gemm::fp8_143(
                        rows,
                        k,
                        tile_n,
                        b_layout,
                        Fp8Matrix::new(src, a_used, lda, 7),
                        Fp8Matrix::new(run.b[0], b_tile_bytes, ldb, 7),
                        Fp32Matrix::new(dst, c_tile_used, ldc),
                    )
                }
                .map_err(|_| PacketError::Job)?;
                if tile.tile_count() != 1 || tile.is_short_rows() != prototype.is_short_rows() {
                    return Err(PacketError::Job);
                }
                plans.push(Template::Fp32(tile));
            }
        }
        Ok(Self {
            k,
            n,
            rows,
            slots,
            logical_slots,
            input_width: width,
            fp32_output: true,
            a,
            b,
            b_accessed,
            count,
            stride_bytes,
            c,
            routes,
            runs: compact_runs,
            plans,
            product: None,
        })
    }

    /// Route the tiles of one FP32-output product, so that tiles without
    /// work become null descriptors.
    ///
    /// The product needs BF16 inputs, B stored as N dense rows of K
    /// ([`BLayout::Nk`]) and 1..=64 equal tiles of at most 64 rows. M must
    /// be a multiple of the tile height and N of the tile width, see
    /// [`Fp32Gemm::tile_shape`]. A and C may have wider row pitches of up to
    /// 65,536 elements. Larger ones return [`PacketError::Pitch`].
    ///
    /// Slots follow the tiles of the product, columns first. With
    /// [`Self::count`] column tiles, slot `s` covers row block `s / count`
    /// and column tile `s % count`. Its route word is
    /// `rows << 16 | s % count`, with `rows` in `1..=`[`Self::rows`] counted
    /// from the top of the block, or `0` to leave its output bytes
    /// untouched. The column tile in the word selects B, so a word with
    /// another tile stores that tile's product in this slot. The host may
    /// rewrite the words between runs.
    ///
    /// The runs use pitched views, which the session accepts only from an
    /// MME image reporting `CAP_COMPACT_PITCHES`, such as the one behind
    /// `DagSession::open_compact_mme_sram_b`.
    pub fn from_fp32(product: Fp32Gemm, routes: Span) -> Result<Self> {
        let [m, k, n] = product.dimensions();
        let [lda, ldb, ldc] = product.row_strides();
        if lda.max(ldc) > G2CF_MME_MAX_DIM_V2 {
            return Err(PacketError::Pitch);
        }
        let [height, width] = product.tile_shape();
        let (rows, width) = (height.min(m), width.min(n));
        let slots = product.tile_count();
        if product.input() != Input::Bf16
            || product.b_layout() != BLayout::Nk
            || product.is_diagonal_halves()
            || ldb != k
            || rows > MAX_FP32_TILE_ROWS
            || !m.is_multiple_of(rows)
            || !n.is_multiple_of(width)
            || slots > MAX_WDS as u32
        {
            return Err(PacketError::Job);
        }
        let [a, b, c] = product.matrix_spans();
        let (a, b, c) = (matrix_span(a)?, matrix_span(b)?, matrix_span(c)?);
        if routes.bytes() != u64::from(slots) * COMPACT_SLOT_BYTES as u64
            || !routes.address().is_multiple_of(COMPACT_SLOT_BYTES as u64)
            || !in_single_hbm2_window(routes.address(), routes.bytes())
            || !Span::disjoint(&[a, b, c, routes])
        {
            return Err(PacketError::Address);
        }
        // N is at most the C pitch and K at most 8192, so B stays below 4 GiB.
        let count = n / width;
        let stride_bytes = width * k * 2;
        // The firmware uses the B geometry only to bound the bank. A dense
        // N×K tile covers the same bytes as a dense K×N matrix, the storage
        // order the run format defines for BF16. The static descriptors
        // carry the real order.
        let run = G2cfMmeCompactRun {
            b: [b.address(); 2],
            end: slots,
            count,
            stride_bytes,
            k,
            n: width,
            max_rows: rows,
            flags: COMPACT_PITCHED,
            fp8_bias: 0,
            reserved: [lda, width, ldc, 0],
        };
        validate_compact_runs_with_caps(&[run], slots, KNOWN_CAPS).map_err(|_| PacketError::Job)?;
        let extent = |pitch: u32, columns: u32, bytes: u64| {
            (u64::from(rows - 1) * u64::from(pitch) + u64::from(columns)) * bytes
        };
        let mut plans = Vec::with_capacity(slots as usize);
        for slot in 0..slots {
            let first = u64::from(slot / count * rows);
            let column = u64::from(slot % count * width);
            let src = a.address() + first * u64::from(lda) * 2;
            let dst = c.address() + (first * u64::from(ldc) + column) * 4;
            // This bounds C with two-byte elements. The product above and
            // the template below check the complete FP32 extent.
            run.validate_template_with_caps([src; 2], [dst; 2], rows, KNOWN_CAPS)
                .map_err(|_| PacketError::Address)?;
            let tile = Fp32Gemm::new(
                rows,
                k,
                width,
                BLayout::Nk,
                Bf16Matrix::new(src, extent(lda, k, 2), lda),
                Bf16Matrix::new(b.address(), u64::from(stride_bytes), k),
                Fp32Matrix::new(dst, extent(ldc, width, 4), ldc),
            )
            .map_err(|_| PacketError::Job)?;
            if tile.tile_count() != 1 {
                return Err(PacketError::Job);
            }
            plans.push(Template::Fp32(tile));
        }
        Ok(Self {
            k,
            n: width,
            rows,
            slots,
            logical_slots: slots / count,
            input_width: 2,
            fp32_output: true,
            a,
            b,
            b_accessed: b,
            count,
            stride_bytes,
            c,
            routes,
            runs: vec![run],
            plans,
            product: Some(product),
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

    /// Output columns of one slot.
    pub const fn n(&self) -> u32 {
        self.n
    }

    pub const fn rows(&self) -> u32 {
        self.rows
    }

    pub const fn slots(&self) -> u32 {
        self.slots
    }

    /// Logical row-block slots of this train (`slots() / col_tiles()`).
    pub const fn logical_slots(&self) -> u32 {
        self.logical_slots
    }

    /// Number of column tiles per logical slot (`1` for single-tile trains).
    pub const fn col_tiles(&self) -> u32 {
        self.slots / self.logical_slots
    }

    /// Whether this train writes 4-byte FP32 elements to `C`.
    pub const fn stores_fp32(&self) -> bool {
        self.fp32_output
    }

    /// Physical A, B and C pitches in elements.
    pub fn row_strides(&self) -> [u32; 3] {
        self.plans[0].row_strides()
    }

    /// Storage order of each B matrix.
    pub fn b_layout(&self) -> BLayout {
        self.plans[0].b_layout()
    }

    /// Selectable B matrices, or column tiles in a [`Self::from_fp32`] train.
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

    pub(crate) fn output_element(&self) -> Element {
        if self.fp32_output {
            Element::F32
        } else {
            Element::Bf16
        }
    }

    pub(crate) const fn input_width(&self) -> u32 {
        self.input_width
    }

    /// Records of this train in the run table of its program, 64 bytes each.
    /// The table also has one record for each stretch of stock MME products
    /// before, between or after the trains.
    pub fn run_records(&self) -> usize {
        self.runs.len()
    }

    pub(crate) fn runs(&self) -> &[G2cfMmeCompactRun] {
        &self.runs
    }

    pub(crate) fn plans(&self) -> &[Template] {
        &self.plans
    }

    /// Number of full 736-byte descriptor reloads emitted by this train (`1`
    /// when all column tiles share one width, `2` when a narrower final column
    /// tile changes geometry registers).
    pub(crate) fn full_reloads(&self) -> usize {
        if self.runs.first().map(|r| r.n) != self.runs.last().map(|r| r.n) {
            2
        } else {
            1
        }
    }

    /// The whole product behind a [`Self::from_fp32`] train.
    pub(crate) const fn product(&self) -> Option<&Fp32Gemm> {
        self.product.as_ref()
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
    /// Routed trains, and how many of them are fused with a TPC program that
    /// publishes route words.
    pub(crate) trains: u32,
    pub(crate) fused_trains: u32,
}

/// When programs of a session complete the empty slots at the end of a
/// routed train together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EarlyEnd {
    Never,
    /// Not in programs where it has measured slower.
    WhereFaster,
    Always,
}

impl DagCompactPlan {
    /// Whether an early end of trains was no slower in any measurement of
    /// this mix. It saves time after a train without a TPC program of its
    /// own and costs time after a fused one. The highest share of fused
    /// trains that was measured faster is one in six.
    pub(crate) fn early_end_pays(&self) -> bool {
        6 * u64::from(self.fused_trains) <= u64::from(self.trains)
    }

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
