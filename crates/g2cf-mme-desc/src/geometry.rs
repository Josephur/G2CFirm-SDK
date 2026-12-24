// SPDX-License-Identifier: MIT OR Apache-2.0
//! Checked row-major BF16 and FP8 views. Sizes in the descriptor are in elements,
//! while the host owns byte ranges.

use super::{BLayout, Error, Gemm, Input, K, MAX_M, N, TILE_ROWS, matrix_end};
use core::fmt;

/// Maximum K of the general, strided BF16 planner. Dense K×N products
/// with a direct FP32 store reach [MAX_DENSE_KN_K].
pub const MAX_BF16_K: u32 = 8192;
/// Maximum K of the dense BF16 K×N products in [super::Fp32Gemm::new].
pub const MAX_DENSE_KN_K: u32 = 32768;
/// Maximum FP8 reduction encoded by the opt-in strided planner.
pub const MAX_FP8_K: u32 = 8192;
/// Tallest row-blocked plan. Heights above [MAX_M] are multiples of
/// 512 and keep every physical activation at 512 rows.
pub(super) const MAX_BLOCKED_M: u32 = 8192;

/// Caller-owned row-major FP8-143 view. Capacity starts at the byte address.
/// The MME applies the exponent bias directly, without a scale kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fp8Matrix {
    pub address: u64,
    pub bytes: u64,
    /// Distance between adjacent physical rows in one-byte elements.
    pub row_stride: u32,
    /// Gaudi 2 exponent bias, one of 3, 7, 11 and 15.
    pub bias: u8,
}

impl Fp8Matrix {
    pub const fn new(address: u64, bytes: u64, row_stride: u32, bias: u8) -> Self {
        Self {
            address,
            bytes,
            row_stride,
            bias,
        }
    }
}

/// One caller-owned row-major BF16 view with unit column stride.
///
/// `bytes` is available capacity **starting at** `address`. A submatrix can
/// keep the original leading dimension. Supply the remaining capacity after
/// moving its base. Construction is inert until checked by [`Gemm::bf16`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bf16Matrix {
    pub address: u64,
    pub bytes: u64,
    /// Distance between adjacent rows in BF16 elements, not bytes.
    pub row_stride: u32,
}

impl Bf16Matrix {
    pub const fn new(address: u64, bytes: u64, row_stride: u32) -> Self {
        Self {
            address,
            bytes,
            row_stride,
        }
    }
}

/// Invalid geometry, capacity, or address in a strided GEMM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutError {
    Reduction,
    Columns,
    Stride,
    Overflow,
    Capacity,
    Matrix(Error),
}

impl fmt::Display for LayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Reduction => "K is outside the range or alignment of the selected reduction",
            Self::Columns => "N is zero or has an unsupported column count",
            Self::Stride => "row stride is incompatible with the active width or layout",
            Self::Overflow => "stride or extent exceeds a signed MME field",
            Self::Capacity => "matrix exceeds the supplied byte capacity",
            Self::Matrix(e) => return e.fmt(f),
        })
    }
}

impl core::error::Error for LayoutError {}

impl From<Error> for LayoutError {
    fn from(value: Error) -> Self {
        Self::Matrix(value)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Layout {
    pub k: u32,
    pub n: u32,
    pub fp32: bool,
    pub rows: super::rows::Rows,
    // Zero keeps the original tiling. Otherwise group that many complete
    // 1024-column walks per activation, reusing A in the scratch buffers.
    pub repeat_n: u8,
    pub b_layout: BLayout,
    pub strides: [u32; 3],
}

impl Layout {
    pub const FIXED: Self = Self {
        rows: super::rows::Rows::Standard,
        repeat_n: 0,
        fp32: false,
        b_layout: BLayout::Kn,
        k: K,
        n: N,
        strides: [K, N, N],
    };

    pub const fn trans_b(self) -> bool {
        matches!(self.b_layout, BLayout::Nk)
    }

    pub const fn c_bytes(self) -> u32 {
        if self.fp32 { 4 } else { 2 }
    }

    // Repeated N walks have a separate half-width tail and are handled
    // by Gemm directly. The tall plan clips the last block of up to 256
    // rows. Otherwise keep the original contiguous geometry or slice M
    // into short rows and bound A reuse to four N iterations.
    pub const fn tile_shape(self, m: u32) -> (u32, u32) {
        use super::rows::Rows;
        match self.rows {
            Rows::Standard => {}
            Rows::Tall => return (256, 512),
            Rows::Block(h) => return (h as u32, 4 * N),
            Rows::Split => return (512, 256),
            Rows::Short => return (128, self.n),
            Rows::Loop(_) => return (m, self.n),
            Rows::Diagonal => return (256, self.n),
            Rows::Panel { height, width, .. } => return (height as u32, width as u32),
        }
        let [a, b, c] = self.strides;
        if !self.fp32 && !self.trans_b() && self.k == K && self.n == N && a == K && b == N && c == N
        {
            (TILE_ROWS, N)
        } else if self.k <= K && (self.k <= 1024 || m <= 32) && a == self.k {
            (64, 4 * N)
        } else {
            (64, N)
        }
    }
}

/// K and N accepted by the long, tall, repeated and panel N×K walks, in
/// elements for BF16 and FP8-143. A 128-element FP8 step is one full line.
pub(super) fn packed_columns(k: u32, n: u32) -> Result<(), LayoutError> {
    if !(128..=32768).contains(&k) || !k.is_multiple_of(128) {
        return Err(LayoutError::Reduction);
    }
    if n == 0 || !n.is_multiple_of(128) {
        return Err(LayoutError::Columns);
    }
    Ok(())
}

// A and C of the packed N×K products stay in user HBM.
fn packed_bases(input: Input, [a, b, c]: [u64; 3]) -> bool {
    [a, c]
        .iter()
        .all(|&base| base.is_multiple_of(128) && super::is_valid_user_hbm_va(base))
        && input.takes_packed_b(b)
}

impl Gemm {
    /// Logical dimensions [M, K, N] before tiling.
    pub const fn dimensions(&self) -> [u32; 3] {
        [self.m, self.layout.k, self.layout.n]
    }

    /// Element format of A and B, including the two biases for FP8.
    /// C is always BF16.
    pub const fn input(&self) -> Input {
        self.input
    }

    /// Row-major storage order of the physical B operand.
    pub const fn b_layout(&self) -> BLayout {
        self.layout.b_layout
    }

    /// Leading dimensions of A, B and C, in elements.
    pub const fn row_strides(&self) -> [u32; 3] {
        self.layout.strides
    }

    /// Plan `C[m,n] = A[m,k] × B[k,n]` without splitting the reduction.
    ///
    /// M is 1..=2048. K is 64..=8192 in steps of 64. N may end in a
    /// partial cache line. All views are row-major with independent row
    /// strides. Addresses must be BF16 aligned and complete declared spans
    /// must fit user HBM or device SRAM. Physical ownership and lifetime
    /// through completion remain the caller's responsibility.
    ///
    /// ```
    /// use g2cf_mme_desc::{Bf16Matrix, Gemm};
    /// let a = 0x1001_6000_0010_0000;
    /// let b = a + 0x1000;
    /// let c = b + 0x20_0000;
    /// let g = Gemm::bf16(1, 512, 2048,
    ///     Bf16Matrix::new(a, 1024, 512),
    ///     Bf16Matrix::new(b, 2 * 512 * 2048, 2048),
    ///     Bf16Matrix::new(c, 4096, 2048))?;
    /// assert_eq!(g.tile_count(), 1);
    /// # Ok::<(), g2cf_mme_desc::LayoutError>(())
    /// ```
    pub fn bf16(
        m: u32,
        k: u32,
        n: u32,
        a: Bf16Matrix,
        b: Bf16Matrix,
        c: Bf16Matrix,
    ) -> Result<Self, LayoutError> {
        Self::checked_bf16(
            [m, k, n],
            a,
            b,
            (c.address, c.bytes, c.row_stride),
            BLayout::Kn,
            false,
        )
    }

    /// Plan a full-K product with FP8-143 inputs and a BF16 store.
    /// M is 1..=2048 and K is 128..=8192 in multiples of 128. N may
    /// end in a partial line or require multiple tiles. B has K rows of N
    /// elements for [`BLayout::Kn`] and N rows of K for [`BLayout::Nk`].
    /// Supply the remaining byte capacity of each view at the given address.
    ///
    /// M may also be a multiple of 512 from 2560 through 8192 when the
    /// views are in user HBM and the product fits [Self::with_row_block].
    /// The returned plan already uses 512-row blocks.
    pub fn fp8_143(
        m: u32,
        k: u32,
        n: u32,
        layout: BLayout,
        a: Fp8Matrix,
        b: Fp8Matrix,
        c: Bf16Matrix,
    ) -> Result<Self, LayoutError> {
        Self::checked_fp8(
            [m, k, n],
            layout,
            a,
            b,
            (c.address, c.bytes, c.row_stride),
            false,
        )
    }

    /// Plan a packed BF16 product with B stored as N rows of K.
    ///
    /// For 1–256 rows, K from 128 to 32768 and N a positive number, both
    /// in multiples of 128. The final tile clips to the remaining columns
    /// and writes nothing past them. All bases must be 128-byte aligned in
    /// user HBM. One reduction per column keeps the accumulator live until
    /// the final BF16 store. Longer reductions and this layout are opt-in
    /// because the dense views and HBM placement restrict reuse.
    pub fn bf16_long_nk(
        m: u32,
        k: u32,
        n: u32,
        a: Bf16Matrix,
        b: Bf16Matrix,
        c: Bf16Matrix,
    ) -> Result<Self, LayoutError> {
        Self::packed_nk(
            [m, k, n],
            Input::Bf16,
            [
                (a.address, a.bytes, a.row_stride),
                (b.address, b.bytes, b.row_stride),
                (c.address, c.bytes, c.row_stride),
            ],
        )
    }

    /// As [Self::bf16_long_nk], with FP8-143 operands, independent
    /// exponent biases and a single BF16 store. M, K and N have the same
    /// limits. Channel scaling remains separate. [Self::fp8_143] retains
    /// its existing geometry and K limit.
    pub fn fp8_143_long_nk(
        m: u32,
        k: u32,
        n: u32,
        a: Fp8Matrix,
        b: Fp8Matrix,
        c: Bf16Matrix,
    ) -> Result<Self, LayoutError> {
        Self::packed_nk(
            [m, k, n],
            Input::Fp8_143 {
                bias_a: a.bias,
                bias_b: b.bias,
            },
            [
                (a.address, a.bytes, a.row_stride),
                (b.address, b.bytes, b.row_stride),
                (c.address, c.bytes, c.row_stride),
            ],
        )
    }

    /// Try a taller full-K tile with 512 output columns and one BF16 store.
    /// Use on dense, aligned HBM products with 128 or 256 rows and the
    /// dimensions of [Self::bf16_long_nk] or [Self::fp8_143_long_nk].
    /// This can read A more often and change the number of descriptors.
    /// Use [Self::tile_count] on the returned plan to budget list slots.
    pub fn with_tall_nk(mut self) -> Option<Self> {
        let [m, k, n] = self.dimensions();
        if !matches!(m, 128 | 256)
            || self.layout.fp32
            || !self.layout.trans_b()
            || packed_columns(k, n).is_err()
            || self.layout.strides != [k, k, n]
            || self
                .matrix_spans()
                .iter()
                .any(|&(a, _)| !a.is_multiple_of(128) || !super::is_valid_user_hbm_va(a))
        {
            return None;
        }
        self.layout.rows = super::rows::Rows::Tall;
        Some(self)
    }

    /// Group adjacent output columns while keeping A in the MME scratch
    /// buffers. Each descriptor still reduces the entire K dimension and
    /// writes BF16 once. The final N mod 1024 columns use their own walk.
    ///
    /// `max_columns` is a multiple of 1024 from 2048 through 32768. Requires
    /// 1–16 rows, dense 128-byte aligned views in [`BLayout::Nk`], N of
    /// at least 2048, and the K and N of [Self::bf16_long_nk] or
    /// [Self::fp8_143_long_nk]. A port can hold at most 2176 qualified lines
    /// of A. FP8-143 has been qualified with both exponent biases set to 7.
    /// A and C are in user HBM. BF16 B may be in device SRAM.
    ///
    /// This changes descriptor, completion and route counts. Build the
    /// schedule from the returned [`Self::tile_count`]. Leave the original
    /// plan unchanged when an existing schedule or route table must be kept.
    pub fn with_repeated_nk(mut self, max_columns: u32) -> Option<Self> {
        let [m, k, n] = self.dimensions();
        if !(2 * N..=32 * N).contains(&max_columns)
            || !max_columns.is_multiple_of(N)
            || m > 16
            || self.layout.fp32
            || !self.layout.trans_b()
            || packed_columns(k, n).is_err()
            || n < 2 * N
            || self.row_strides() != [k, k, n]
            || !matches!(
                self.input,
                Input::Bf16
                    | Input::Fp8_143 {
                        bias_a: 7,
                        bias_b: 7
                    }
            )
            || !packed_bases(self.input, self.matrix_spans().map(|(base, _)| base))
        {
            return None;
        }
        // Short wide tiles split A rows between two ports. Each row
        // occupies whole 128-byte lines. Use the measured high water
        // mark rather than assuming the entire scratch buffer is free.
        let lines = m.div_ceil(2) * (k * self.input.bytes() / 128);
        if lines > 2176 {
            return None;
        }
        // The repeated walk covers the whole product, not its two halves.
        self.layout.rows = super::rows::Rows::Standard;
        // Even at the largest K, one B tile fits in 2^30 elements.
        self.layout.repeat_n = u8::try_from(max_columns / N).ok()?;
        Some(self)
    }

    fn packed_nk(
        [m, k, n]: [u32; 3],
        input: Input,
        views: [(u64, u64, u32); 3],
    ) -> Result<Self, LayoutError> {
        if !(1..=256).contains(&m) {
            return Err(Error::Rows.into());
        }
        // A full K walk, including a partial final N tile. Avoid a second
        // store and intermediate BF16 rounding.
        packed_columns(k, n)?;
        if views.map(|(_, _, step)| step) != [k, k, n] {
            return Err(LayoutError::Stride);
        }
        if !packed_bases(input, views.map(|(base, _, _)| base)) {
            return Err(Error::Address.into());
        }
        Self::checked([m, k, n], input, BLayout::Nk, false, views, 32768)
    }

    /// Plan a contiguous row-major `C[m,n] = A[m,k] × B[k,n]` for either BF16
    /// or FP8-143 inputs with BF16 output.
    ///
    /// For [`Input::Bf16`], supports the full [`Self::bf16`] geometry with
    /// packed row strides `[k, n, n]`. For [`Input::Fp8_143`], requires `m` in
    /// `1..=2048`, `k` a multiple of 128 in `128..=2048` (covering both `512`
    /// and `2048`), and `n` a multiple of 1024 in `1024..=4096` (covering both
    /// `1024` and `2048`).
    pub fn contiguous(
        m: u32,
        k: u32,
        n: u32,
        input: Input,
        a: u64,
        b: u64,
        c: u64,
    ) -> Result<Self, LayoutError> {
        if input == Input::Bf16 {
            let bytes = |rows: u32, cols: u32| {
                (u64::from(rows) * u64::from(cols))
                    .checked_mul(2)
                    .ok_or(LayoutError::Overflow)
            };
            let a_bytes = bytes(m, k)?;
            let b_bytes = bytes(k, n)?;
            let c_bytes = bytes(m, n)?;
            return Self::bf16(
                m,
                k,
                n,
                Bf16Matrix::new(a, a_bytes, k),
                Bf16Matrix::new(b, b_bytes, n),
                Bf16Matrix::new(c, c_bytes, n),
            );
        }
        if !(1..=MAX_M).contains(&m) {
            return Err(Error::Rows.into());
        }
        if !(128..=K).contains(&k) || !k.is_multiple_of(128) {
            return Err(LayoutError::Reduction);
        }
        if !(N..=4 * N).contains(&n) || !n.is_multiple_of(N) {
            return Err(LayoutError::Columns);
        }
        let plan = Self {
            m,
            input,
            bias: input.bias()?,
            a,
            b,
            c,
            layout: Layout {
                rows: super::rows::Rows::Standard,
                repeat_n: 0,
                fp32: false,
                b_layout: BLayout::Kn,
                k,
                n,
                strides: [k, n, n],
            },
        };
        plan.check_spans()?;
        Ok(plan)
    }

    pub(super) fn checked_bf16(
        [m, k, n]: [u32; 3],
        a: Bf16Matrix,
        b: Bf16Matrix,
        (c, capacity, ldc): (u64, u64, u32),
        b_layout: BLayout,
        fp32: bool,
    ) -> Result<Self, LayoutError> {
        Self::checked(
            [m, k, n],
            Input::Bf16,
            b_layout,
            fp32,
            [
                (a.address, a.bytes, a.row_stride),
                (b.address, b.bytes, b.row_stride),
                (c, capacity, ldc),
            ],
            MAX_BF16_K,
        )
    }

    pub(super) fn checked_fp8(
        dims: [u32; 3],
        b_layout: BLayout,
        a: Fp8Matrix,
        b: Fp8Matrix,
        c: (u64, u64, u32),
        fp32: bool,
    ) -> Result<Self, LayoutError> {
        let input = Input::Fp8_143 {
            bias_a: a.bias,
            bias_b: b.bias,
        };
        Self::checked(
            dims,
            input,
            b_layout,
            fp32,
            [
                (a.address, a.bytes, a.row_stride),
                (b.address, b.bytes, b.row_stride),
                c,
            ],
            MAX_FP8_K,
        )
    }

    pub(super) fn checked(
        [m, k, n]: [u32; 3],
        input: Input,
        b_layout: BLayout,
        fp32: bool,
        [(a, a_bytes, lda), (b, b_bytes, ldb), (c, c_bytes, ldc)]: [(u64, u64, u32); 3],
        max_k: u32,
    ) -> Result<Self, LayoutError> {
        // Heights above MAX_M are accepted only as whole 512-row blocks
        // of the two qualified row mappings selected below.
        let extended = m > MAX_M;
        if m == 0 || (extended && (m > MAX_BLOCKED_M || !m.is_multiple_of(512))) {
            return Err(Error::Rows.into());
        }
        let step = match input {
            Input::Bf16 => 64,
            Input::Fp8_143 { .. } => 128,
        };
        if !(step..=max_k).contains(&k) || !k.is_multiple_of(step) {
            return Err(LayoutError::Reduction);
        }
        if n == 0 {
            return Err(LayoutError::Columns);
        }
        let trans_b = matches!(b_layout, BLayout::Nk);
        let b_width = if trans_b { k } else { n };
        if lda < k || ldb < b_width || ldc < n {
            return Err(LayoutError::Stride);
        }
        // MmeTensorDesc::loopStride and roiSize are signed. In the short
        // mapping A and C move at most 256 rows per loop. A narrow final
        // tile can use a two-plane B stride to suppress the unused engine.
        let max = i32::MAX as u32;
        // A transposed B advances up to 1024 rows per loop and spans
        // at most 4096 rows per tile (at most 256 with two planes).
        let b_limit = if trans_b { max / 4096 } else { max / 2 / k };
        if lda > max / 256 || ldc > max / 256 || ldb > b_limit {
            return Err(LayoutError::Overflow);
        }
        let plan = Self {
            m,
            input,
            bias: input.bias()?,
            a,
            b,
            c,
            layout: Layout {
                rows: super::rows::Rows::Standard,
                repeat_n: 0,
                fp32,
                b_layout,
                k,
                n,
                strides: [lda, ldb, ldc],
            },
        };
        let views = [
            (a_bytes, input.bytes()),
            (b_bytes, input.bytes()),
            (c_bytes, plan.layout.c_bytes()),
        ];
        for ((bytes, alignment), (address, used)) in views.into_iter().zip(plan.matrix_spans()) {
            if bytes < used {
                return Err(LayoutError::Capacity);
            }
            matrix_end(address, bytes, alignment)?;
        }
        plan.check_spans()?;
        if extended {
            // Each physical descriptor is still a complete 512-row
            // block. A larger stack only changes how many such tiles
            // are issued. Never relax the ordinary or indirect ABI.
            if plan
                .matrix_spans()
                .iter()
                .any(|&(base, _)| !base.is_multiple_of(128) || !super::is_valid_user_hbm_va(base))
            {
                return Err(Error::Address.into());
            }
            let allowed = match (b_layout, fp32) {
                (BLayout::Nk, _) => plan.with_row_block(512),
                (BLayout::Kn, true) => super::Fp32Gemm(plan).with_split_rows().map(|g| g.0),
                _ => None,
            };
            return allowed.ok_or(Error::Rows.into());
        }
        Ok(plan)
    }

    /// Byte ranges `(base, length)` for A, B and C in that order. Includes
    /// all gaps between rows but excludes padding after the last active row.
    /// A caller can check these against live allocations before submitting.
    pub fn matrix_spans(&self) -> [(u64, u64); 3] {
        let Layout {
            k,
            n,
            strides: [a, b, c],
            ..
        } = self.layout;
        let (b_rows, b_width) = if self.layout.trans_b() {
            (n, k)
        } else {
            (k, n)
        };
        let span = |rows: u32, stride: u32, width: u32, bytes: u32| {
            (u64::from(rows - 1) * u64::from(stride) + u64::from(width)) * u64::from(bytes)
        };
        [
            (self.a, span(self.m, a, k, self.input.bytes())),
            (self.b, span(b_rows, b, b_width, self.input.bytes())),
            (self.c, span(self.m, c, n, self.layout.c_bytes())),
        ]
    }
}
