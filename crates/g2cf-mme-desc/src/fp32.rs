// SPDX-License-Identifier: MIT OR Apache-2.0
//! Independent BF16 or FP8-143 products with a direct FP32 COut0 store.

use super::{Bf16Matrix, Descriptor, Error, Fp8Matrix, Gemm, Input, LayoutError};

/// Physical row-major storage of the right operand. Logical B is always K × N.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BLayout {
    /// `B[p, j]` at `p * ldb + j`.
    Kn,
    /// `B[p, j]` at `j * ldb + p`. The MME transposes B.
    Nk,
}

/// Unit column stride. Capacity starts at the given byte address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fp32Matrix {
    pub address: u64,
    pub bytes: u64,
    /// Distance between rows in FP32 elements.
    pub row_stride: u32,
}

impl Fp32Matrix {
    pub const fn new(address: u64, bytes: u64, row_stride: u32) -> Self {
        Self {
            address,
            bytes,
            row_stride,
        }
    }
}

/// One checked full-K product. Kept distinct from BF16-output [Gemm]
/// so it cannot enter a pipeline requiring two-byte intermediate buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fp32Gemm(pub(super) Gemm);

impl Fp32Gemm {
    /// Plan `A[M,K] × B → C[M,N]`. The M and K limits of [Gemm::bf16]
    /// apply. All strides are in elements. For Nk, B has N rows of K.
    /// Physical allocation ownership and lifetime remain with the caller.
    pub fn new(
        m: u32,
        k: u32,
        n: u32,
        layout: BLayout,
        a: Bf16Matrix,
        b: Bf16Matrix,
        c: Fp32Matrix,
    ) -> Result<Self, LayoutError> {
        Gemm::checked_bf16(
            [m, k, n],
            a,
            b,
            (c.address, c.bytes, c.row_stride),
            layout,
            true,
        )
        .map(Self)
    }

    /// Full-K FP8-143 product with a direct FP32 store. The geometry,
    /// storage order and bias restrictions of [`Gemm::fp8_143`] apply.
    pub fn fp8_143(
        m: u32,
        k: u32,
        n: u32,
        layout: BLayout,
        a: Fp8Matrix,
        b: Fp8Matrix,
        c: Fp32Matrix,
    ) -> Result<Self, LayoutError> {
        Gemm::checked_fp8(
            [m, k, n],
            layout,
            a,
            b,
            (c.address, c.bytes, c.row_stride),
            true,
        )
        .map(Self)
    }

    pub const fn input(&self) -> Input {
        self.0.input()
    }
    pub const fn dimensions(&self) -> [u32; 3] {
        self.0.dimensions()
    }
    pub const fn row_strides(&self) -> [u32; 3] {
        self.0.row_strides()
    }
    pub const fn b_layout(&self) -> BLayout {
        self.0.b_layout()
    }
    /// Rebind B and check its full extent as in [Gemm::with_b_address].
    pub fn with_b_address(self, address: u64) -> Result<Self, Error> {
        self.0.with_b_address(address).map(Self)
    }
    /// Physical (base, bytes) ranges including gaps between active rows.
    pub fn matrix_spans(&self) -> [(u64, u64); 3] {
        self.0.matrix_spans()
    }
    /// Paired activations. Both engines must receive each tile in order.
    pub const fn tile_count(&self) -> u32 {
        self.0.tile_count()
    }
    /// Same engine and SOB contract as [Gemm::descriptor].
    pub fn descriptor(&self, tile: u32, engine: u32, sob_lbw: u32) -> Result<Descriptor, Error> {
        self.0.descriptor(tile, engine, sob_lbw)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchError {
    Empty,
    Overlap,
}

impl core::fmt::Display for BatchError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Empty => "expected at least one FP32 product",
            Self::Overlap => "output overlaps another batch member",
        })
    }
}

impl core::error::Error for BatchError {}

/// Checked independent bindings. Inputs may be shared. Each C must be
/// disjoint from every other matrix, including gaps between rows.
#[derive(Debug, Clone, Copy)]
pub struct Fp32Batch<'a>(&'a [Fp32Gemm]);

impl<'a> Fp32Batch<'a> {
    pub fn new(plans: &'a [Fp32Gemm]) -> Result<Self, BatchError> {
        if plans.is_empty() {
            return Err(BatchError::Empty);
        }
        // Construction checked the exclusive end of each range.
        let overlaps = |(a, len): (u64, u64), (b, size): (u64, u64)| a < b + size && b < a + len;
        for (i, plan) in plans.iter().enumerate() {
            let [a, b, c] = plan.matrix_spans();
            for previous in &plans[..i] {
                let other = previous.matrix_spans();
                if other.into_iter().any(|s| overlaps(c, s))
                    || overlaps(a, other[2])
                    || overlaps(b, other[2])
                {
                    return Err(BatchError::Overlap);
                }
            }
        }
        Ok(Self(plans))
    }

    pub const fn members(&self) -> &'a [Fp32Gemm] {
        self.0
    }
}
