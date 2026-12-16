// SPDX-License-Identifier: MIT OR Apache-2.0
//! Optional row mappings for dense full-K products.
use super::{BLayout, Bf16Matrix, Error, Fp8Matrix, Fp32Gemm, Gemm, Input, LayoutError};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Rows {
    Standard,
    Tall,
    Block(u16),
    Split,
    Panel { height: u16, width: u16, hold: bool },
}

impl Gemm {
    fn line_aligned_hbm(&self) -> bool {
        self.matrix_spans()
            .iter()
            .all(|&(addr, _)| addr.is_multiple_of(128) && super::is_valid_user_hbm_va(addr))
    }

    /// BF16 A and B, full K, one rounded BF16 output. B is stored as
    /// N dense rows of K. Use the FP32 variant to preserve score precision.
    /// Requires 128-byte aligned HBM, K in 128..=1024 in steps of 128,
    /// N in 512..=4096 in steps of 512 and packed leading dimensions.
    pub fn bf16_nk(
        m: u32,
        k: u32,
        n: u32,
        a: Bf16Matrix,
        b: Bf16Matrix,
        c: Bf16Matrix,
    ) -> Result<Self, LayoutError> {
        let g = Self::checked_bf16(
            [m, k, n],
            a,
            b,
            (c.address, c.bytes, c.row_stride),
            BLayout::Nk,
            false,
        )?;
        if k > 1024 || !k.is_multiple_of(128) {
            return Err(LayoutError::Reduction);
        }
        if n > 4096 || !n.is_multiple_of(512) {
            return Err(LayoutError::Columns);
        }
        if g.row_strides() != [k, k, n] {
            return Err(LayoutError::Stride);
        }
        if !g.line_aligned_hbm() {
            return Err(Error::Address.into());
        }
        Ok(g)
    }

    /// Reuse each dense BF16 A block across all N columns on transposed
    /// B. Each descriptor covers up to 128, 256 or 512 rows. Larger
    /// blocks can trade A reuse against output or B traffic. Recompute
    /// descriptor counts before budgeting lists. No extra stores.
    pub fn with_row_block(mut self, rows: u32) -> Option<Self> {
        let [m, k, n] = self.dimensions();
        if !matches!(rows, 128 | 256 | 512)
            || m < 96
            || !m.is_multiple_of(32)
            || self.b_layout() != BLayout::Nk
            || self.input() != Input::Bf16
            || k > 1024
            || !k.is_multiple_of(128)
            || n > 4096
            || !n.is_multiple_of(512)
            || self.row_strides() != [k, k, n]
            || !self.line_aligned_hbm()
        {
            return None;
        }
        self.layout.rows = Rows::Block(rows as u16);
        Some(self)
    }
}

impl Fp32Gemm {
    /// As [Gemm::with_row_block], preserving the direct FP32 store.
    pub fn with_row_block(self, rows: u32) -> Option<Self> {
        self.0.with_row_block(rows).map(Self)
    }

    /// Divide narrow Kn output rows evenly between engines. Each plane
    /// owns its local rows and uses a full-K reduction. Both read B.
    /// Requires dense aligned HBM, N=256, K=256..=4096 in steps of 128
    /// and M a multiple of 16. This changes the tile count and B traffic.
    pub fn with_split_rows(mut self) -> Option<Self> {
        let [m, k, n] = self.dimensions();
        if !m.is_multiple_of(16)
            || n != 256
            || !(256..=4096).contains(&k)
            || !k.is_multiple_of(128)
            || self.b_layout() != BLayout::Kn
            || !matches!(
                self.input(),
                Input::Bf16
                    | Input::Fp8_143 {
                        bias_a: 7,
                        bias_b: 7
                    }
            )
            || self.row_strides() != [k, n, n]
            || !self.0.line_aligned_hbm()
        {
            return None;
        }
        self.0.layout.rows = Rows::Split;
        Some(self)
    }

    /// True for the two disjoint, simultaneously active row planes.
    pub const fn splits_rows(&self) -> bool {
        matches!(self.0.layout.rows, Rows::Split)
    }
}

impl Gemm {
    /// Dense BF16 A, B and C with one rounded store per complete
    /// reduction. Supply A as `[M,K]`, B as `[N,K]` and C as `[M,N]`.
    ///
    /// Use multiples of 256 rows up to 1024, K in 4096..=32768 by 128,
    /// and N in 512..=32768 by 512. Bases must be 128-byte aligned.
    /// B and C reside in HBM. For M=256 only, A can occupy an owned
    /// SRAM allocation. Preserve that allocation until the graph drains.
    ///
    /// The initial walk is 256 by 512. Choose [Self::with_panel_walk]
    /// before budgeting commands. On-chip storage costs caller memory
    /// and only helps if the producer and consumer together get faster.
    pub fn bf16_panel_nk(
        m: u32,
        k: u32,
        n: u32,
        a: Bf16Matrix,
        b: Bf16Matrix,
        c: Bf16Matrix,
    ) -> Result<Self, LayoutError> {
        Self::panel_nk(
            [m, k, n],
            Input::Bf16,
            [
                (a.address, a.bytes, a.row_stride),
                (b.address, b.bytes, b.row_stride),
                (c.address, c.bytes, c.row_stride),
            ],
        )
    }
    /// As [Self::bf16_panel_nk] with two FP8-143 inputs at exponent
    /// bias 7. The output remains BF16. For a sufficiently short K,
    /// [Self::with_panel_walk] can reuse A without allocating SRAM.
    pub fn fp8_143_panel_nk(
        m: u32,
        k: u32,
        n: u32,
        a: Fp8Matrix,
        b: Fp8Matrix,
        c: Bf16Matrix,
    ) -> Result<Self, LayoutError> {
        Self::panel_nk(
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

    fn panel_nk(
        [m, k, n]: [u32; 3],
        input: Input,
        views: [(u64, u64, u32); 3],
    ) -> Result<Self, LayoutError> {
        if !(256..=1024).contains(&m) || !m.is_multiple_of(256) {
            return Err(Error::Rows.into());
        }
        if !(4096..=32768).contains(&k) || !k.is_multiple_of(128) {
            return Err(LayoutError::Reduction);
        }
        if !(512..=32768).contains(&n) || !n.is_multiple_of(512) {
            return Err(LayoutError::Columns);
        }
        if views.map(|(_, _, s)| s) != [k, k, n] {
            return Err(LayoutError::Stride);
        }
        if !matches!(
            input,
            Input::Bf16
                | Input::Fp8_143 {
                    bias_a: 7,
                    bias_b: 7
                }
        ) {
            return Err(Error::Bias.into());
        }
        // Output and weight stay in HBM. Only a dense 256-row panel
        // may read A from SRAM. checked() validates the entire aperture
        // and the session checks ownership of each live allocation.
        if views.iter().any(|&(a, _, _)| !a.is_multiple_of(128))
            || views[1..]
                .iter()
                .any(|&(a, _, _)| !super::is_valid_user_hbm_va(a))
            || (m != 256 && !super::is_valid_user_hbm_va(views[0].0))
        {
            return Err(Error::Address.into());
        }
        let mut g = Self::checked([m, k, n], input, BLayout::Nk, false, views, 32768)?;
        g.layout.rows = Rows::Panel {
            height: 256,
            width: 512,
            hold: false,
        };
        Ok(g)
    }

    /// Whether this is a dense long-reduction panel product.
    pub const fn is_panel(&self) -> bool {
        matches!(self.layout.rows, Rows::Panel { .. })
    }

    /// Select the number of rows and columns per activation. Each
    /// activation consumes the entire reduction dimension. The final
    /// column block clips to the remaining columns.
    ///
    /// Heights of 256 or 512 must divide M. Widths are multiples of 512
    /// from 512 through 8192. Set `hold` to keep A in the matrix
    /// engine's input scratch buffers across the column loop.
    /// This requires FP8-143 inputs with K at most 5120. The hold mode
    /// is opt-in because its benefit depends on placement and width.
    /// Without it, every iteration reads A from its original address.
    /// Returns `None` on a different kind of product or invalid geometry.
    pub fn with_panel_walk(mut self, height: u32, width: u32, hold: bool) -> Option<Self> {
        if !self.is_panel()
            || !matches!(height, 256 | 512)
            || !self.m.is_multiple_of(height)
            || !(512..=8192).contains(&width)
            || !width.is_multiple_of(512)
        {
            return None;
        }
        // Each height assigns 64 rows per active input port. Bound the
        // repeat to the largest qualified footprint, in 128-byte lines.
        const MAX_LINES: u32 = 2560;
        let lines = 64 * (self.layout.k / 128) * self.input.bytes();
        if hold && lines > MAX_LINES {
            return None;
        }
        self.layout.rows = Rows::Panel {
            height: height as u16,
            width: width as u16,
            hold,
        };
        Some(self)
    }
}
