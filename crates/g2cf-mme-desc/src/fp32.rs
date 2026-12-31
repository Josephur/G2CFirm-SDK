// SPDX-License-Identifier: MIT OR Apache-2.0
//! Independent BF16 or FP8-143 products with a direct FP32 COut0 store.

use super::{
    Bf16Matrix, Descriptor, Error, Fp8Matrix, Gemm, Input, LayoutError, MAX_BF16_K, MAX_DENSE_KN_K,
    MAX_M, is_valid_user_hbm_va,
};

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
    ///
    /// M may also be a multiple of 512 from 2560 through 8192 when the
    /// views are dense and 128-byte aligned in user HBM and the product
    /// fits [Self::with_row_block] (Nk) or [Self::with_split_rows] (Kn).
    /// The returned plan already uses that mapping.
    ///
    /// Dense Kn products of 128 rows with N > 512 in multiples of 128 use one
    /// 128-row activation. See [Self::is_short_rows] for the conditions and
    /// [Self::without_short_rows] for the earlier 64-row tiles.
    ///
    /// # K above 8192
    ///
    /// Accepted for [BLayout::Kn] only, with K a multiple of 128 through
    /// [MAX_DENSE_KN_K], N = 128 or 256, M in 1..=2048, dense strides
    /// `[K, N, N]` and all three views 128-byte aligned in user HBM. The
    /// plan has tiles of 64 rows. Use [Self::with_split_rows] for one tile
    /// per 512 rows when M is a multiple of 16.
    ///
    /// Each output is one sum with one store. The engine adds eight
    /// products a step in ascending K and rounds to FP32 once a step. An
    /// aligned group of eight positions with zero weights in A leaves the
    /// sum unchanged when B is finite there.
    ///
    /// Device runs covered K = 8320, 12288, 16384, 24704, 32640 and 32768
    /// at both widths, with M = 1, 8, 64, 100 and 512 here and M = 16, 512,
    /// 528 and 1024 as split rows. M = 2048 ran as split rows at K = 32768
    /// and N = 256. The other accepted shapes are checked offline. Other
    /// layouts, strides, widths, heights and SRAM operands have not run at
    /// these lengths and return an error.
    pub fn new(
        m: u32,
        k: u32,
        n: u32,
        layout: BLayout,
        a: Bf16Matrix,
        b: Bf16Matrix,
        c: Fp32Matrix,
    ) -> Result<Self, LayoutError> {
        if k > MAX_BF16_K {
            return Self::long_kn([m, k, n], layout, a, b, c);
        }
        Gemm::checked_bf16(
            [m, k, n],
            a,
            b,
            (c.address, c.bytes, c.row_stride),
            layout,
            true,
        )
        .map(|g| Self(g).or_short_rows())
    }

    // Reductions past the general limit, restricted to the measured views.
    fn long_kn(
        [m, k, n]: [u32; 3],
        layout: BLayout,
        a: Bf16Matrix,
        b: Bf16Matrix,
        c: Fp32Matrix,
    ) -> Result<Self, LayoutError> {
        if layout != BLayout::Kn || k > MAX_DENSE_KN_K || !k.is_multiple_of(128) {
            return Err(LayoutError::Reduction);
        }
        if !(1..=MAX_M).contains(&m) {
            return Err(Error::Rows.into());
        }
        if !matches!(n, 128 | 256) {
            return Err(LayoutError::Columns);
        }
        let views = [
            (a.address, a.bytes, a.row_stride),
            (b.address, b.bytes, b.row_stride),
            (c.address, c.bytes, c.row_stride),
        ];
        if views.map(|(_, _, stride)| stride) != [k, n, n] {
            return Err(LayoutError::Stride);
        }
        if views
            .iter()
            .any(|&(at, _, _)| !at.is_multiple_of(128) || !is_valid_user_hbm_va(at))
        {
            return Err(Error::Address.into());
        }
        Gemm::checked([m, k, n], Input::Bf16, layout, true, views, MAX_DENSE_KN_K).map(Self)
    }

    /// Full-K FP8-143 product with a direct FP32 store. The geometry,
    /// storage order and bias restrictions of [`Gemm::fp8_143`] apply.
    /// Products that fit [Self::with_row_block] (Nk) or
    /// [Self::with_split_rows] (Kn) may also use M a multiple of 512
    /// from 2560 through 8192, as in [Self::new]. The
    /// 128-row activation described there also applies.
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
        .map(|g| Self(g).or_short_rows())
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

    /// Try a 256-row tile for a dense BF16 product with a direct FP32
    /// store. Both engines clip the last block to the remaining rows.
    ///
    /// Requires 128-byte aligned HBM or SRAM matrices in either B layout.
    /// M must be a multiple of 32 from 96 through 2048, K a multiple
    /// of 128 from 256 through 4096, and N 128, 256 or 512.
    /// Opt in before budgeting lists, since this changes [Self::tile_count].
    pub fn with_tall_rows(mut self) -> Option<Self> {
        let [m, k, n] = self.dimensions();
        let b = if self.b_layout() == BLayout::Nk { k } else { n };
        if self.input() != Input::Bf16
            || !(96..=super::MAX_M).contains(&m)
            || !m.is_multiple_of(32)
            || !(256..=4096).contains(&k)
            || !k.is_multiple_of(128)
            || !matches!(n, 128 | 256 | 512)
            || self.row_strides() != [k, b, n]
            || !self.0.line_aligned()
        {
            return None;
        }
        self.0.layout.rows = super::rows::Rows::Tall;
        Some(self)
    }

    /// Number of independent row blocks, before subdividing columns.
    pub const fn row_tile_count(&self) -> u32 {
        self.0.m.div_ceil(self.0.layout.tile_shape(self.0.m).0)
    }

    /// Rows and columns of one full tile. The last tile in either direction
    /// may be smaller. Tiles advance across columns first, then rows.
    pub const fn tile_shape(&self) -> [u32; 2] {
        let (rows, columns) = self.0.layout.tile_shape(self.0.m);
        [rows, columns]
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
