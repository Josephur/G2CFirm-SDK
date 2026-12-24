// SPDX-License-Identifier: MIT OR Apache-2.0
//! Dense native FP32 inputs and output, with the batch traversed by the MME.

use super::{
    BLayout, Descriptor, Error, Fp32Matrix, check_target, is_valid_user_hbm_va, matrix_end,
};
use core::fmt;

/// A binding failure before any work is issued.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenseF32Error {
    Count,
    Shape,
    Stride,
    Address,
    Capacity,
    Overlap,
}

impl fmt::Display for DenseF32Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Count => "expected 1 to 256 FP32 matrices, or a multiple of 8 up to 1024",
            Self::Shape => "each FP32 batch dimension M, K and N must be 64 or 128",
            Self::Stride => "FP32 batch requires tightly packed rows",
            Self::Address => "expected a 128-byte aligned stack inside user HBM",
            Self::Capacity => "insufficient capacity for the complete FP32 stack",
            Self::Overlap => "FP32 output stack overlaps an input",
        })
    }
}

impl core::error::Error for DenseF32Error {}

/// A rejected choice leaves the original bound stack unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DenseF32SelectionError {
    Count,
    Layout,
    Repeated,
}

impl fmt::Display for DenseF32SelectionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Count => "unsupported stack size for this FP32 selection",
            Self::Layout => "a K half requires 128 cubed and K-major A and B",
            Self::Repeated => "only one selection is allowed per FP32 batch",
        })
    }
}

impl core::error::Error for DenseF32SelectionError {}

/// Half of the 128 physical K rows of every member, for [DenseF32Batch::k_half].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KHalf {
    /// Physical K rows 0 through 63.
    Lower,
    /// Physical K rows 64 through 127.
    Upper,
}

impl KHalf {
    /// First physical K row read from each member.
    pub const fn first_row(self) -> u32 {
        match self {
            Self::Lower => 0,
            Self::Upper => 64,
        }
    }
}

/// An explicitly requested change to the ordinary product. A plan carries
/// at most one, so an accumulating K half needs two separate operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenseF32Selection {
    /// `C[i] = C[i] + A[i] × B[i]`. See [DenseF32Batch::add_to_output].
    AddToOutput,
    /// `C[i] = A[i] × B[i]` over one half of K. See [DenseF32Batch::k_half].
    KHalf(KHalf),
}

/// A stack of independent full-K products in the Gaudi 2 ordinary FP32 mode
/// (input and output type 0x0a). Accumulation order is device-specific.
/// [DenseF32Batch::strict] selects a fused chain in K order instead.
/// One work descriptor per engine covers the entire stack, including the
/// final group when it has fewer members than active matrix lanes.
///
/// Each input and the output are FP32. For BF16 or FP8 inputs with an
/// FP32 store, see [crate::Fp32Gemm]. An explicit [DenseF32Selection]
/// can instead add to an initialized C or reduce over one half of K.
///
/// ```
/// use g2cf_mme_desc::{BLayout, DenseF32Batch, Fp32Matrix};
///
/// // Eight 64 × 128 matrices, each multiplied by its own transpose.
/// let count = 8;
/// let a = Fp32Matrix::new(0x1001_6000_1000_0000, 8 * 64 * 128 * 4, 128);
/// let c = Fp32Matrix::new(0x1001_6000_2000_0000, 8 * 64 * 64 * 4, 64);
/// let g = DenseF32Batch::new(count, [64, 128, 64], BLayout::Nk, a, a, c)?;
/// assert_eq!(g.tile_count(), 1);
/// assert_eq!(g.member(7).unwrap()[2].address, c.address + 7 * 64 * 64 * 4);
/// # Ok::<(), g2cf_mme_desc::DenseF32Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenseF32Batch {
    count: u32,
    shape: [u32; 3],
    layout: BLayout,
    transposed_a: bool,
    bases: [u64; 3],
    selection: Option<DenseF32Selection>,
    strict: bool,
}

impl DenseF32Batch {
    /// Plan `C[i] = A[i] × B[i]` for 1..=256 members, or a multiple of 8
    /// from 264 through 1024. Each of M, K and N is 64 or 128. Store A as
    /// M×K, B as K×N (Kn) or N×K (Nk), C as M×N. Stack consecutive
    /// row-major matrices without gaps or broadcasts.
    ///
    /// The three 128-byte aligned user HBM views must each cover their
    /// entire stack. A and B are read-only and may coincide. C must be
    /// disjoint from both, including across members. The caller remains
    /// responsible for allocation ownership, physical aliases and lifetime.
    pub fn new(
        count: u32,
        shape: [u32; 3],
        layout: BLayout,
        a: Fp32Matrix,
        b: Fp32Matrix,
        c: Fp32Matrix,
    ) -> Result<Self, DenseF32Error> {
        Self::bind(count, shape, layout, false, [a, b, c])
    }

    /// As [Self::new], with A physically K×M. The logical product is
    /// still M×K by K×N. No separate transpose or temporary is required.
    pub fn transposed_a(
        count: u32,
        shape: [u32; 3],
        layout: BLayout,
        a: Fp32Matrix,
        b: Fp32Matrix,
        c: Fp32Matrix,
    ) -> Result<Self, DenseF32Error> {
        Self::bind(count, shape, layout, true, [a, b, c])
    }

    fn bind(
        count: u32,
        shape: [u32; 3],
        layout: BLayout,
        transposed_a: bool,
        views: [Fp32Matrix; 3],
    ) -> Result<Self, DenseF32Error> {
        // The third loop counts groups of four or eight members in eight
        // bits (Gaudi 2 `mme.h` MmeKernelSize), at most 256 groups of four.
        // Above the original limit admit only complete groups in both modes.
        if count == 0 || count > 1024 || (count > 256 && !count.is_multiple_of(8)) {
            return Err(DenseF32Error::Count);
        }
        if !shape.into_iter().all(|v| matches!(v, 64 | 128)) {
            return Err(DenseF32Error::Shape);
        }
        let plan = Self {
            count,
            shape,
            layout,
            transposed_a,
            bases: views.map(|v| v.address),
            selection: None,
            strict: false,
        };
        if views.map(|v| v.row_stride) != plan.row_strides() {
            return Err(DenseF32Error::Stride);
        }
        let spans = plan.matrix_spans();
        for (view, (address, size)) in views.into_iter().zip(spans) {
            if view.bytes < size {
                return Err(DenseF32Error::Capacity);
            }
            if !is_valid_user_hbm_va(address) || matrix_end(address, view.bytes, 128).is_err() {
                return Err(DenseF32Error::Address);
            }
        }
        // The capacity checks also proved the exclusive ends do not wrap.
        let (out, size) = spans[2];
        if spans[..2]
            .iter()
            .any(|&(base, len)| base < out + size && out < base + len)
        {
            return Err(DenseF32Error::Overlap);
        }
        Ok(plan)
    }

    /// Compute every element as one chain of fused multiply-adds in
    /// ascending K order, with input and output type 0x0e
    /// (`e_mme_dt_fp32ieee`) instead of 0x0a.
    ///
    /// Callers may rely on this definition to repeat a product elsewhere
    /// bit for bit. It does not depend on the layouts, the count or the
    /// place of a member.
    ///
    /// ```text
    /// c = +0
    /// for k in 0..K { c = flush(fma(A[i,k], B[k,j], c)) }
    /// ```
    ///
    /// - `fma` rounds once, to nearest even.
    /// - `flush` runs after **every** step. A result below the normal range
    ///   becomes +0. The range check follows rounding to 24 bits with an
    ///   unlimited exponent, so 2^-126 × (1 - 2^-24) flushes although an
    ///   IEEE 754 `fma` returns 2^-126. A result is never -0.
    /// - A subnormal input counts as zero, also against an infinity.
    /// - Infinities follow IEEE 754. Every NaN result is `0x7fffffff`.
    ///
    /// All of this was measured on Gaudi 2 for every shape and layout.
    /// The ordinary type is faster.
    ///
    /// Combines with every plan and, in either order, with
    /// [Self::k_half], which chains over its half only, and with
    /// [Self::add_to_output]. The add in memory is a separate rounding
    /// after the chain. Both descriptor methods encode the option.
    #[must_use]
    pub const fn strict(mut self) -> Self {
        self.strict = true;
        self
    }

    /// True after [Self::strict].
    pub const fn is_strict(&self) -> bool {
        self.strict
    }

    /// Add each product to an initialized output.
    /// `C[i] = C[i] + A[i] × B[i]`, one FP32 add per element in memory,
    /// rounded to nearest even. On the tested device every sum matched a
    /// separate TPC add bit for bit. Both differed from the host only where
    /// the exact sum is subnormal. Rerunning the descriptor adds again, so the
    /// output must be reinitialized first.
    ///
    /// Requires 8 to 384 members in complete groups of eight and no other
    /// selection. Encode with [Self::selected_descriptor].
    pub fn add_to_output(self) -> Result<Self, DenseF32SelectionError> {
        self.select(DenseF32Selection::AddToOutput)
    }

    /// Reduce over 64 of the 128 physical K rows of every member, keeping
    /// all strides, member steps and spans of the complete stack. Requires
    /// K×M storage of A ([Self::transposed_a]), [BLayout::Kn], a 128×128×128
    /// shape, 8 to 192 members in complete groups of eight and no other
    /// selection. The result is the partial product of that half only. Encode
    /// with [Self::selected_descriptor].
    pub fn k_half(self, half: KHalf) -> Result<Self, DenseF32SelectionError> {
        self.select(DenseF32Selection::KHalf(half))
    }

    // Keep the upper and lower K selection within the original bound.
    fn select(mut self, selection: DenseF32Selection) -> Result<Self, DenseF32SelectionError> {
        if self.selection.is_some() {
            return Err(DenseF32SelectionError::Repeated);
        }
        let max = match selection {
            DenseF32Selection::AddToOutput => 384,
            DenseF32Selection::KHalf(_) => 192,
        };
        if !self.count.is_multiple_of(8) || self.count > max {
            return Err(DenseF32SelectionError::Count);
        }
        if matches!(selection, DenseF32Selection::KHalf(_))
            && (!self.transposed_a || self.layout != BLayout::Kn || self.shape != [128; 3])
        {
            return Err(DenseF32SelectionError::Layout);
        }
        self.selection = Some(selection);
        Ok(self)
    }

    /// The explicit selection, if any. None for the ordinary product.
    pub const fn selection(&self) -> Option<DenseF32Selection> {
        self.selection
    }

    /// True after [Self::add_to_output].
    pub const fn adds_to_output(&self) -> bool {
        matches!(self.selection, Some(DenseF32Selection::AddToOutput))
    }

    pub const fn count(&self) -> u32 {
        self.count
    }
    pub const fn dimensions(&self) -> [u32; 3] {
        self.shape
    }
    pub const fn b_layout(&self) -> BLayout {
        self.layout
    }

    /// True for K×M storage of A, including a square matrix.
    pub const fn transposes_a(&self) -> bool {
        self.transposed_a
    }

    /// Physical row pitches in FP32 elements in A, B, C order.
    pub const fn row_strides(&self) -> [u32; 3] {
        let [m, k, n] = self.shape;
        [
            if self.transposed_a { m } else { k },
            match self.layout {
                BLayout::Kn => n,
                BLayout::Nk => k,
            },
            n,
        ]
    }

    /// Byte displacements to the next member, in A, B, C order.
    pub const fn byte_steps(&self) -> [u64; 3] {
        let [m, k, n] = self.shape;
        [(4 * m * k) as u64, (4 * k * n) as u64, (4 * m * n) as u64]
    }

    /// Whole-stack (base, byte length) pairs, excluding unused capacity.
    pub fn matrix_spans(&self) -> [(u64, u64); 3] {
        let steps = self.byte_steps();
        core::array::from_fn(|i| (self.bases[i], steps[i] * u64::from(self.count)))
    }

    /// Physical views of one member with capacities limited to that member.
    pub fn member(&self, index: u32) -> Option<[Fp32Matrix; 3]> {
        if index >= self.count {
            return None;
        }
        let steps = self.byte_steps();
        let pitches = self.row_strides();
        Some(core::array::from_fn(|i| {
            Fp32Matrix::new(
                self.bases[i] + u64::from(index) * steps[i],
                steps[i],
                pitches[i],
            )
        }))
    }

    /// Physical work descriptors per engine, independent of the batch size.
    pub const fn tile_count(&self) -> u32 {
        1
    }

    /// Tile zero covers every member. Same SOB contract as [crate::Gemm::descriptor].
    /// Returns [Error::Tile] for a plan with a [Self::selection], so a caller expecting the
    /// complete product never receives a partial or accumulating descriptor.
    pub fn descriptor(&self, tile: u32, engine: u32, sob_lbw: u32) -> Result<Descriptor, Error> {
        if self.selection.is_some() {
            // A selected stack has no ordinary full-product tile.
            return Err(Error::Tile);
        }
        self.selected_descriptor(tile, engine, sob_lbw)
    }

    /// Like [Self::descriptor], also encoding any explicit [Self::selection].
    /// Identical to [Self::descriptor] for the ordinary product.
    pub fn selected_descriptor(
        &self,
        tile: u32,
        engine: u32,
        sob_lbw: u32,
    ) -> Result<Descriptor, Error> {
        check_target(tile, self.tile_count(), engine, sob_lbw)?;
        Ok(self.encode_batch(engine, sob_lbw))
    }
}
