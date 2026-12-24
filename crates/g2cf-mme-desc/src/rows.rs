// SPDX-License-Identifier: MIT OR Apache-2.0
//! Optional row mappings for dense full-K products.
use super::geometry::{MAX_BLOCKED_M, packed_columns};
use super::{
    BLayout, Bf16Matrix, Error, Fp8Matrix, Fp32Gemm, Gemm, Input, LayoutError, MAX_DENSE_KN_K,
    MAX_M,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Rows {
    Standard,
    Tall,
    Block(u16),
    Split,
    Short,
    Loop(bool),
    Panel { height: u16, width: u16, hold: bool },
}

// Longest split reduction for every input format, height and memory.
const SPLIT_K: u32 = 4096;

// Output widths of the dense short-K N×K walks.
const fn block_columns(n: u32) -> bool {
    matches!(n, 128 | 256) || (n <= 4096 && n.is_multiple_of(512))
}

impl Gemm {
    // Every matrix starts on a 128-byte line. Construction has already
    // kept each whole extent inside user HBM or inside device SRAM.
    pub(super) fn line_aligned(&self) -> bool {
        self.matrix_spans().iter().all(|&(addr, _)| {
            addr.is_multiple_of(128)
                && (super::is_valid_user_hbm_va(addr)
                    || (super::SRAM_BASE_ADDR..super::SRAM_BASE_ADDR + super::SRAM_SIZE)
                        .contains(&addr))
        })
    }

    /// BF16 A and B, full K, one rounded BF16 output. B is stored as
    /// N dense rows of K. Use the FP32 variant to preserve score precision.
    /// Requires 128-byte aligned HBM or SRAM, K in 128..=1024 in steps of 128,
    /// N of 128, 256 or 512..=4096 in steps of 512 and packed leading
    /// dimensions.
    /// M is 1..=2048, or a multiple of 512 through 8192. A taller plan
    /// starts with 512-row blocks, one activation per block.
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
        if !block_columns(n) {
            return Err(LayoutError::Columns);
        }
        if g.row_strides() != [k, k, n] {
            return Err(LayoutError::Stride);
        }
        if !g.line_aligned() {
            return Err(Error::Address.into());
        }
        Ok(g)
    }

    /// Reuse each dense A block across all N columns on transposed
    /// B. Each descriptor covers up to 128, 256 or 512 rows. Larger
    /// blocks can trade A reuse against output or B traffic. At N = 128
    /// or 256 only blocks above 256 rows use both engines. Recompute
    /// descriptor counts before budgeting lists. No extra stores.
    /// Plans taller than [MAX_M] keep 512-row blocks.
    ///
    /// Takes the geometry of [Self::bf16_nk] with BF16 inputs or with
    /// FP8-143 inputs at exponent bias 7. Returns `None` otherwise.
    pub fn with_row_block(mut self, rows: u32) -> Option<Self> {
        let [m, k, n] = self.dimensions();
        if !matches!(rows, 128 | 256 | 512)
            || (m > MAX_M && rows != 512)
            || m < 96
            || !m.is_multiple_of(32)
            || self.b_layout() != BLayout::Nk
            || !matches!(
                self.input(),
                Input::Bf16
                    | Input::Fp8_143 {
                        bias_a: 7,
                        bias_b: 7
                    }
            )
            || k > 1024
            || !k.is_multiple_of(128)
            || !block_columns(n)
            || self.row_strides() != [k, k, n]
            || !self.line_aligned()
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
    /// Requires dense aligned HBM or SRAM, N=128 or 256, K=256..=4096 in steps of 128
    /// and M a multiple of 16. This changes the tile count and B traffic.
    /// The FP32 constructors select this mapping for M above 2048.
    ///
    /// BF16 products also take K above 4096, in steps of 128 through
    /// [MAX_DENSE_KN_K], with M at most 2048 and all operands in user HBM.
    /// Each tile still covers up to 512 rows. Device runs used K = 4224,
    /// 8192 and the lengths listed at [Self::new].
    pub fn with_split_rows(mut self) -> Option<Self> {
        let [m, k, n] = self.dimensions();
        if !m.is_multiple_of(16)
            || !matches!(n, 128 | 256)
            || (k > SPLIT_K && !self.long_split())
            || k < 256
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
            || !self.0.line_aligned()
        {
            return None;
        }
        self.0.layout.rows = Rows::Split;
        Some(self)
    }

    // Longer split reductions have run only on BF16 operands in HBM, below
    // the heights that need stock windows.
    fn long_split(&self) -> bool {
        let [m, k, _] = self.dimensions();
        k <= MAX_DENSE_KN_K
            && m <= MAX_M
            && self.input() == Input::Bf16
            && self
                .matrix_spans()
                .iter()
                .all(|&(at, _)| super::is_valid_user_hbm_va(at))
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
    /// Use multiples of 256 rows up to 1024, K in 128..=32768 by 128,
    /// and N in 128..=262144 by 128. Bases must be 128-byte aligned.
    /// B and C reside in HBM. For M = 256, 512 or 1024, A can occupy an
    /// owned SRAM allocation that holds all of A. Preserve that allocation
    /// until the graph drains. M = 768 keeps A in HBM.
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
    /// bias 7 and the same limits on M, K and N.
    /// The output remains BF16. For a sufficiently short K,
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
        packed_columns(k, n)?;
        if n > 262_144 {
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
        // Output and weight stay in HBM. Only a dense 256-, 512- or
        // 1024-row panel may read A from SRAM. checked() validates the
        // entire aperture and the session checks ownership of each live
        // allocation.
        if views.iter().any(|&(a, _, _)| !a.is_multiple_of(128))
            || views[1..]
                .iter()
                .any(|&(a, _, _)| !super::is_valid_user_hbm_va(a))
            || (!sram_panel_rows(m) && !super::is_valid_user_hbm_va(views[0].0))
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

    /// Whether the plan needs stock tiled windows when submitted as
    /// part of a graph. These walks have only been qualified with that
    /// completion policy. A raw descriptor still has the normal contract.
    pub fn requires_stock_tiling(&self) -> bool {
        match self.layout.rows {
            Rows::Loop(_) => true,
            Rows::Panel { width, .. } => {
                width > 8192 || (self.m > 256 && !super::is_valid_user_hbm_va(self.a))
            }
            _ => self.m > MAX_M,
        }
    }

    /// Whether this is a dense long-reduction panel product.
    pub const fn is_panel(&self) -> bool {
        matches!(self.layout.rows, Rows::Panel { .. })
    }

    /// Select the number of rows and columns per activation. Each
    /// activation consumes the entire reduction dimension. The final
    /// column block clips to the remaining columns.
    ///
    /// Heights of 256 or 512 must divide M. `width` is a multiple of 512
    /// from 512 through 32768, even when N is not. Any other width returns
    /// `None`. Round N up for one column walk per row block, for example
    /// `n.next_multiple_of(512)` = 4096 at N = 3840. The walk still writes
    /// exactly N columns. Set `hold` to keep A in the matrix
    /// engine's input scratch buffers across the column loop.
    /// This requires FP8-143 inputs with K at most 5120. The hold mode
    /// is opt-in because its benefit depends on placement and width.
    /// Without it, every iteration reads A from its original address.
    /// Returns `None` on a different kind of product or invalid geometry.
    pub fn with_panel_walk(mut self, height: u32, width: u32, hold: bool) -> Option<Self> {
        if !self.is_panel()
            || !matches!(height, 256 | 512)
            || !self.m.is_multiple_of(height)
            || !(512..=32768).contains(&width)
            || !width.is_multiple_of(512)
        {
            return None;
        }
        // Each height assigns 64 rows per active input port. Bound the
        // repeat to the largest qualified footprint, in 128-byte lines.
        const MAX_LINES: u32 = 2560;
        let lines = 64 * (self.layout.k / 128) * self.input.bytes();
        // Short BF16 panels would fit too, but have not run on a device.
        if hold && (self.input == Input::Bf16 || lines > MAX_LINES) {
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

/// Panel heights whose A operand may be read from SRAM.
const fn sram_panel_rows(m: u32) -> bool {
    matches!(m, 256 | 512 | 1024)
}

// Row loops issue one activation per engine for the whole height. The
// conv loop counters are eight bits wide (Gaudi 2 `mme.h` MmeKernelSize),
// so 16 steps of 512 rows stay far inside the encodable range.
const fn loop_rows(m: u32) -> bool {
    m >= 1024 && m <= MAX_BLOCKED_M && m.is_multiple_of(512)
}

impl Gemm {
    /// Cover all rows of a [Self::with_row_block] plan with one
    /// activation per engine. The MME repeats the 512-row block in a
    /// hardware loop and signals once after the last block. B is read
    /// for each block, as in the row-blocked plan.
    ///
    /// Requires the [Self::with_row_block] geometry with M a multiple of
    /// 512 from 1024 through 8192. Returns `None` otherwise. This reduces
    /// [Self::tile_count] to one, so budget lists from the returned plan.
    pub fn with_row_loop(mut self) -> Option<Self> {
        let [m, _, _] = self.dimensions();
        self = self.with_row_block(512)?;
        if !loop_rows(m) {
            return None;
        }
        self.layout.rows = Rows::Loop(false);
        Some(self)
    }
}

impl Fp32Gemm {
    /// See [Gemm::requires_stock_tiling].
    pub fn requires_stock_tiling(&self) -> bool {
        self.0.requires_stock_tiling()
    }

    /// As [Gemm::with_row_loop], preserving the direct FP32 store.
    pub fn with_row_loop(self) -> Option<Self> {
        self.0.with_row_loop().map(Self)
    }

    /// Cover all rows of a [Self::with_split_rows] plan with one
    /// activation per engine. Engine 0 writes the first half of the rows
    /// and engine 1 the second half, 256 rows per loop step. Each engine
    /// signals once after its last step.
    ///
    /// Requires the [Self::with_split_rows] geometry with K at most 4096
    /// and M a multiple of 512 from 1024 through 8192. Set `keep` to hold
    /// B in the matrix engine's input scratch buffers across the row loop.
    /// That requires K × (input bytes) ≤ 4096, for example K ≤ 2048 for
    /// BF16. Returns `None` otherwise. [Self::tile_count] becomes one.
    pub fn with_split_loop(mut self, keep: bool) -> Option<Self> {
        let [m, k, _] = self.dimensions();
        self = self.with_split_rows()?;
        if !loop_rows(m) || k > SPLIT_K || (keep && k * self.input().bytes() > 4096) {
            return None;
        }
        self.0.layout.rows = Rows::Loop(keep);
        Some(self)
    }
}

impl Fp32Gemm {
    // The FP32 constructors apply this mapping wherever it was qualified.
    pub(super) fn or_short_rows(mut self) -> Self {
        let [m, k, n] = self.dimensions();
        if (m, k) == (128, 4096)
            && matches!(n, 1024 | 2048)
            && self.b_layout() == BLayout::Kn
            && matches!(
                self.input(),
                Input::Bf16
                    | Input::Fp8_143 {
                        bias_a: 7,
                        bias_b: 7
                    }
            )
            && self.row_strides() == [k, n, n]
            && self.0.line_aligned()
            && super::is_valid_user_hbm_va(self.0.c)
        {
            self.0.layout.rows = Rows::Short;
        }
        self
    }

    /// True for the single 128-row activation that [Self::new] and
    /// [Self::fp8_143] select for dense K×N products with M = 128, K = 4096
    /// and N = 1024 or 2048. Requires 128-byte aligned views, C in user HBM
    /// and FP8-143 biases of 7. [Self::tile_count] is then one.
    ///
    /// Both cores of an engine exchange 64 rows of A, so B is read once
    /// instead of once per 64 rows. This remains slower per multiply than
    /// 256 or more rows, which share each read of B among more outputs.
    pub const fn is_short_rows(&self) -> bool {
        matches!(self.0.layout.rows, Rows::Short)
    }

    /// Opt out of [Self::is_short_rows] and return to tiles of 64 rows by
    /// 1024 columns. Any other plan is returned unchanged. Recompute
    /// [Self::tile_count] before budgeting lists.
    pub const fn without_short_rows(mut self) -> Self {
        if self.is_short_rows() {
            self.0.layout.rows = Rows::Standard;
        }
        self
    }
}
