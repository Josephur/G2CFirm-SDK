// SPDX-License-Identifier: MIT OR Apache-2.0
#![no_std]
#![forbid(unsafe_code)]
//! Gaudi 2 HL-225 two-engine GEMM, with no allocation or runtime dependencies.
//!
//! [DenseF32Batch] uses native FP32 operands and a hardware batch loop.
//! [Fp32Gemm] supports either B layout and a direct FP32 store. Dense BF16
//! K×N products of 128 or 256 columns reduce up to K=32768 in one store.
//! [Gemm::fp8_143] and [Fp32Gemm::fp8_143] accept strided FP8-143
//! matrices, including transposed B and independent hardware biases.
//! [Gemm::bf16_long_nk] and [Gemm::fp8_143_long_nk] use packed N×K
//! weights for reductions through K=32768 with one final BF16 conversion.
//! [Fp32Batch] validates independent products before submission.
//! [`Gemm::bf16`] accepts row-major BF16 matrices with independent strides,
//! variable K and partial N tiles. [`Gemm::new`] retains the fixed contiguous
//! path for `C[M,1024] = A[M,2048] × B[2048,1024]`. The two inputs
//! use the same format, and C is BF16. Each tile requires one descriptor on
//! **each** engine. Keep the same tile order on both. A descriptor starts at
//! `0xb008`, after the status and command registers. Write the command separately
//! once the addresses, synchronization and dependencies are ready.
//!
//! ```
//! use g2cf_mme_desc::{Gemm, Input, WORDS};
//! let a = 0x1001_6000_1000_0000;
//! let input = Input::Fp8_143 { bias_a: 7, bias_b: 11 };
//! let plan = Gemm::new(513, input, a, a + 0x100_0000, a + 0x200_0000)?;
//! assert_eq!(plan.tile_count(), 2);
//! for tile in 0..plan.tile_count() {
//!     for engine in 0..2 {
//!         // Zero requests a placeholder for the MME ARC's SOB patch.
//!         let desc = plan.descriptor(tile, engine, 0)?;
//!         let words: &[u32; WORDS] = desc.words();
//!         assert_eq!(words[(0xb298 - 0xb008) / 4], 0xb7);
//!     }
//! }
//! # Ok::<(), g2cf_mme_desc::Error>(())
//! ```
//!
//! Field definitions come from Gaudi Grimoire's Gaudi 2 vendor headers
//! (`specs/gaudi2/mme.h`, `MmeDescWrapper`, `Desc`, `MmeCmd` and the
//! `dcore0_mme_ctrl_lo*_regs.h` register maps). Geometry is derived from
//! first-party offline register observations and HL-225 measurements.

use core::fmt;
use g2cf_proto::{
    mem_map::{SRAM_BASE_ADDR, SRAM_SIZE},
    mme_indirect::{
        G2CF_MME_MAX_ROWS_V2, SM_SOB_COUNT_PER_DCORE, fp8_143_bias, is_valid_user_hbm_va,
    },
};

mod dense_f32;
mod encode;
mod fp32;
mod geometry;
mod rows;
pub use dense_f32::{
    DenseF32Batch, DenseF32Error, DenseF32Selection, DenseF32SelectionError, KHalf,
};
pub use encode::PairedReduction;
pub use fp32::{BLayout, BatchError, Fp32Batch, Fp32Gemm, Fp32Matrix};
use geometry::Layout;
pub use geometry::{Bf16Matrix, Fp8Matrix, LayoutError, MAX_BF16_K, MAX_DENSE_KN_K, MAX_FP8_K};
pub use rows::{MAX_SB_LINES, MAX_SB_REUSE};

#[cfg(test)]
mod tests;

/// Inner dimension of [`Gemm::new`], in elements.
pub const K: u32 = 2048;
/// Output width of [`Gemm::new`], in elements.
pub const N: u32 = 1024;
/// Largest height of an ordinary GEMM plan, in rows. Row-blocked
/// N×K and split FP32 K×N plans also accept multiples of 512 through 8192.
pub const MAX_M: u32 = G2CF_MME_MAX_ROWS_V2;
/// Maximum rows in one activation per engine.
pub const TILE_ROWS: u32 = 512;
/// Number of dwords from COut1 low through workload ID, inclusive.
pub const WORDS: usize = 182;
/// QMAN byte offset of the first descriptor register.
pub const REG_BASE: u16 = 0xb008;
/// QMAN byte offset of MME_CTRL_LO_CMD.
pub const REG_CMD: u16 = 0xb004;
/// Enable five input AGUs, EU, AP, both output AGUs and copy-and-increment.
pub const CMD_COMMIT: u32 = 0x03ff;
/// Advance the descriptor and signal completion without computing.
pub const CMD_NULL: u32 = CMD_COMMIT | (1 << 15);

/// The input format for both A and B. Hardware exponent biases are per operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Input {
    Bf16,
    /// E4M3 with each bias in {3, 7, 11, 15}.
    Fp8_143 {
        bias_a: u8,
        bias_b: u8,
    },
}

impl Input {
    /// Storage size of each input element, in bytes.
    pub const fn bytes(self) -> u32 {
        match self {
            Self::Bf16 => 2,
            Self::Fp8_143 { .. } => 1,
        }
    }

    /// Whether B of [Gemm::bf16_long_nk], [Gemm::fp8_143_long_nk] and
    /// [Gemm::with_repeated_nk] may start at `address`: on a 128-byte line of
    /// user HBM or, for BF16, of device SRAM. The plan checks its whole extent.
    pub fn takes_packed_b(self, address: u64) -> bool {
        let sram = SRAM_BASE_ADDR..SRAM_BASE_ADDR + SRAM_SIZE;
        address.is_multiple_of(128)
            && (is_valid_user_hbm_va(address) || (self == Self::Bf16 && sram.contains(&address)))
    }

    fn bias(self) -> Result<u32, Error> {
        match self {
            Self::Bf16 => Ok(0),
            Self::Fp8_143 { bias_a, bias_b } => {
                fp8_143_bias(bias_a.into(), bias_b.into(), 0).map_err(|_| Error::Bias)
            }
        }
    }
}

/// Descriptor validation failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Rows,
    Bias,
    Address,
    Overlap,
    Tile,
    Engine,
    Sob,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Rows => "GEMM height must be in 1..=2048, or a multiple of 512 through 8192 for row-blocked plans",
            Self::Bias => "Gaudi 2 FP8-143 biases must be 3, 7, 11 or 15",
            Self::Address => "misaligned matrix or span outside user HBM and device SRAM",
            Self::Overlap => "GEMM output overlaps an input",
            Self::Tile => "tile index outside this GEMM",
            Self::Engine => "MME engine index must be 0 or 1",
            Self::Sob => "invalid Sync Manager SOB low-bandwidth address",
        })
    }
}

impl core::error::Error for Error {}

/// A checked two-engine GEMM plan. All offsets are derived from the whole
/// matrix bases. No per-engine displacement belongs in those bases.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gemm {
    m: u32,
    input: Input,
    bias: u32,
    a: u64,
    b: u64,
    c: u64,
    layout: Layout,
}

fn matrix_end(base: u64, bytes: u64, alignment: u32) -> Result<u64, Error> {
    let end = base.checked_add(bytes).ok_or(Error::Address)?;
    let hbm = is_valid_user_hbm_va(base) && is_valid_user_hbm_va(end - 1);
    let sram = base >= SRAM_BASE_ADDR && end <= SRAM_BASE_ADDR + SRAM_SIZE;
    if !base.is_multiple_of(u64::from(alignment)) || !(hbm || sram) {
        return Err(Error::Address);
    }
    Ok(end)
}

impl Gemm {
    /// Check complete matrix spans for element alignment, aperture limits
    /// and output aliasing. The runtime must additionally verify allocation
    /// ownership, capacity, physical aliases and lifetime through completion.
    pub fn new(m: u32, input: Input, a: u64, b: u64, c: u64) -> Result<Self, Error> {
        if !(1..=MAX_M).contains(&m) {
            return Err(Error::Rows);
        }
        let plan = Self {
            m,
            input,
            bias: input.bias()?,
            a,
            b,
            c,
            layout: Layout::FIXED,
        };
        plan.check_spans()?;
        Ok(plan)
    }

    /// Rebind only B while preserving its complete geometry and data type.
    /// Recheck the new footprint and aliases. The caller still owns the
    /// backing allocation and must ensure it contains the entire B view.
    pub fn with_b_address(mut self, address: u64) -> Result<Self, Error> {
        // New, packed-only geometries cannot be redirected to an
        // unqualified SRAM or sub-line destination after construction.
        // Short row blocks and B-stationary walks accept B in either memory.
        let short = self.layout.rows == rows::Rows::Short;
        let b_stat = matches!(self.layout.rows, rows::Rows::BStationary { .. });
        // So have dense BF16 N×K products, plain or in a repeated walk.
        let packed = self.layout.rows == rows::Rows::Standard
            && self.layout.trans_b()
            && !self.layout.fp32
            && self.input == Input::Bf16;
        if (self.layout.rows != rows::Rows::Standard
            || self.layout.repeat_n != 0
            || self.layout.k > MAX_FP8_K
            || (!self.layout.fp32 && self.layout.trans_b() && self.input == Input::Bf16))
            && (!address.is_multiple_of(128)
                || !(short || b_stat || packed || is_valid_user_hbm_va(address)))
        {
            return Err(Error::Address);
        }
        self.b = address;
        self.check_spans()?;
        Ok(self)
    }

    fn check_spans(&self) -> Result<(), Error> {
        let [(a, a_bytes), (b, b_bytes), (c, c_bytes)] = self.matrix_spans();
        let a_end = matrix_end(a, a_bytes, self.input.bytes())?;
        let b_end = matrix_end(b, b_bytes, self.input.bytes())?;
        let c_end = matrix_end(c, c_bytes, self.layout.c_bytes())?;
        if (a < c_end && c < a_end) || (b < c_end && c < b_end) {
            return Err(Error::Overlap);
        }
        Ok(())
    }

    /// Number of activations per engine, including partial tiles. Tiles
    /// advance across columns first, then rows. Both engines participate
    /// in completion even if a narrow tile has no data on one engine.
    pub const fn tile_count(&self) -> u32 {
        if self.layout.repeat_n != 0 {
            let full = self.layout.n / N;
            return full.div_ceil(self.layout.repeat_n as u32)
                + !self.layout.n.is_multiple_of(N) as u32;
        }
        let (height, width) = self.layout.tile_shape(self.m);
        self.m.div_ceil(height) * self.layout.n.div_ceil(width)
    }

    /// Encode one tile on engine 0 (DCORE0) or 1 (DCORE2).
    ///
    /// A nonzero `sob_lbw` must be the low word of an owned DCORE Sync
    /// Manager SOB address. The master adds one after the slave's fence.
    /// Zero is a placeholder **only** for a work-distribution path that
    /// patches the address before commit. Never commit it directly.
    pub fn descriptor(&self, tile: u32, engine: u32, sob_lbw: u32) -> Result<Descriptor, Error> {
        check_target(tile, self.tile_count(), engine, sob_lbw)?;
        if let rows::Rows::Loop(keep) = self.layout.rows {
            return Ok(self.encode_loop(engine, sob_lbw, keep));
        }
        if let rows::Rows::BStationary { band, width_blocks } = self.layout.rows {
            let width = u32::from(width_blocks) * 256;
            let col = tile * width;
            let cols = (self.layout.n - col).min(width);
            return Ok(self.encode_b_stationary(col, cols, u32::from(band), engine, sob_lbw));
        }
        if self.layout.repeat_n != 0 {
            // Never mix a clipped plane into repeated full-width walks.
            // The partial tail can have a different port split and must
            // reset the repeat count on both engines.
            let width = u32::from(self.layout.repeat_n) * N;
            let full = self.layout.n / N * N;
            let col = (tile * width).min(full);
            let cols = if col == full {
                self.layout.n - full
            } else {
                (full - col).min(width)
            };
            return Ok(self.encode(0, self.m, col, cols, engine, sob_lbw));
        }
        if self.layout.rows == rows::Rows::Diagonal {
            let half = self.m / 2;
            let at = tile * 128;
            if self.layout.trans_b() {
                // Both engines walk every column, each over its half of K.
                let mut own = *self;
                own.layout.k /= 2;
                let shift = u64::from(engine) * u64::from(own.layout.k * self.input.bytes());
                own.a += shift;
                own.b += shift;
                return Ok(own.encode(
                    engine * half + at,
                    (half - at).min(128),
                    0,
                    self.layout.n,
                    0,
                    sob_lbw,
                ));
            }
            return Ok(self.encode(
                engine * half + at,
                (half - at).min(128),
                0,
                self.layout.n,
                engine,
                sob_lbw,
            ));
        }
        let (height, width) = self.layout.tile_shape(self.m);
        let across = self.layout.n.div_ceil(width);
        let first = tile / across * height;
        let col = tile % across * width;
        let rows = (self.m - first).min(height);
        let cols = (self.layout.n - col).min(width);
        if self.layout.rows == rows::Rows::Split {
            // Each engine uses its ordinary active plane. The halves
            // have equal length and write disjoint dense rows of C.
            let half = rows / 2;
            return Ok(self.encode(first + engine * half, half, col, cols, 0, sob_lbw));
        }
        Ok(self.encode(first, rows, col, cols, engine, sob_lbw))
    }
}

fn check_target(tile: u32, tiles: u32, engine: u32, sob_lbw: u32) -> Result<(), Error> {
    if tile >= tiles {
        return Err(Error::Tile);
    }
    if engine > 1 {
        return Err(Error::Engine);
    }
    // DCOREn_SYNC_MNGR_OBJS_SOB_OBJ_0, LBW low word, 8192 dwords per DCORE.
    if sob_lbw != 0 {
        let offset = sob_lbw.checked_sub(0xfc10_0000).ok_or(Error::Sob)?;
        if offset % 4 != 0
            || offset / 0x20_0000 >= 4
            || offset % 0x20_0000 >= SM_SOB_COUNT_PER_DCORE * 4
        {
            return Err(Error::Sob);
        }
    }
    Ok(())
}

/// Host-order dwords for one engine. COut1 is disabled and its address is zero.
#[derive(Debug, Clone, PartialEq, Eq)]
#[repr(transparent)]
pub struct Descriptor([u32; WORDS]);

impl Descriptor {
    /// Register values in ascending order from [`REG_BASE`] through `0xb2dc`.
    pub const fn words(&self) -> &[u32; WORDS] {
        &self.0
    }

    /// The 728-byte descriptor payload for a little-endian QMAN write.
    pub fn to_le_bytes(&self) -> [u8; WORDS * 4] {
        let mut bytes = [0; WORDS * 4];
        for (dst, word) in bytes.chunks_exact_mut(4).zip(&self.0) {
            dst.copy_from_slice(&word.to_le_bytes());
        }
        bytes
    }
}
