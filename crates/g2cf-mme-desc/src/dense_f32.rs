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

/// A stack of independent full-K products in the Gaudi 2 ordinary FP32 mode
/// (input and output type 0x0a). Accumulation order is device-specific.
/// One work descriptor per engine covers the entire stack, including the
/// final group when it has fewer members than active matrix lanes.
///
/// Each input and the output are FP32. For BF16 or FP8 inputs with an
/// FP32 store, see [crate::Fp32Gemm].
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
    pub fn descriptor(&self, tile: u32, engine: u32, sob_lbw: u32) -> Result<Descriptor, Error> {
        check_target(tile, self.tile_count(), engine, sob_lbw)?;
        Ok(self.encode_batch(engine, sob_lbw))
    }
}
