// SPDX-License-Identifier: MIT OR Apache-2.0
//! Mixed-precision Gaudi 2 row kernels, with packed linear tensor order.
//! Every image is independently decoded, hazard checked and pinned.

pub mod activation;
mod bind;
mod flow;
mod lower;
pub mod reference;
#[cfg(test)]
mod tests;
mod verify;

use super::{Error, Report, Result};
use crate::{kernel::Kernel, tpc::Authenticated};
use g2cf_proto::crypto::sha384;

/// A channel scale or bias is a single vector shared by every row. A
/// residual has a separate row per input. Arithmetic rounds after each
/// operation, including the addition before a scaled quantization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operation {
    /// BF16 input times BF16 scale, clipped to FP8-143.
    Bf16Quant,
    /// BF16 input plus residual, times scale, clipped to FP8-143.
    Bf16ResidualQuant,
    /// FP32 input times FP32 scale, clipped to FP8-143.
    F32Quant,
    /// FP32 input plus residual, times scale, clipped to FP8-143.
    F32ResidualQuant,
    /// FP8-143 to BF16.
    Fp8Cast,
    /// FP8-143 to BF16, times BF16 scale.
    Fp8Scale,
    /// FP8-143 to BF16, times scale, plus residual.
    Fp8ScaleAdd,
    /// FP8-143 to BF16, times scale, plus channel bias.
    Fp8ScaleBias,
    /// BF16 input times BF16 scale.
    Bf16Scale,
    /// BF16 input times scale, plus residual.
    Bf16ScaleAdd,
    /// BF16 input times scale, plus channel bias.
    Bf16ScaleBias,
    /// FP32 to BF16.
    F32Cast,
    /// FP32 to BF16, times BF16 scale.
    F32CastScale,
    /// Two's-complement nibbles times one BF16 scale per 128 weights.
    I4Bf16,
    /// Unsigned nibbles times one BF16 scale per 128 weights.
    U4Bf16,
    /// As I4Bf16, with a final clipped FP8-143 conversion.
    I4Fp8,
    /// As U4Bf16, with a final clipped FP8-143 conversion.
    U4Fp8,
    /// One BF16 matrix row dotted with a shared BF16 vector. Each
    /// result occupies a complete vector of 64 identical FP32 values.
    Dot,
}

use Operation::*;

impl Operation {
    /// Every operation understood by the native generator and verifier.
    pub const ALL: [Self; 18] = [
        Bf16Quant,
        Bf16ResidualQuant,
        F32Quant,
        F32ResidualQuant,
        Fp8Cast,
        Fp8Scale,
        Fp8ScaleAdd,
        Fp8ScaleBias,
        Bf16Scale,
        Bf16ScaleAdd,
        Bf16ScaleBias,
        F32Cast,
        F32CastScale,
        I4Bf16,
        U4Bf16,
        I4Fp8,
        U4Fp8,
        Dot,
    ];

    /// Stable command-line name and manifest prefix.
    pub const fn name(self) -> &'static str {
        match self {
            Bf16Quant => "bf16-quant",
            Bf16ResidualQuant => "bf16-residual-quant",
            F32Quant => "f32-quant",
            F32ResidualQuant => "f32-residual-quant",
            Fp8Cast => "fp8-cast",
            Fp8Scale => "fp8-scale",
            Fp8ScaleAdd => "fp8-scale-add",
            Fp8ScaleBias => "fp8-scale-bias",
            Bf16Scale => "bf16-scale",
            Bf16ScaleAdd => "bf16-scale-add",
            Bf16ScaleBias => "bf16-scale-bias",
            F32Cast => "f32-cast",
            F32CastScale => "f32-cast-scale",
            I4Bf16 => "i4-bf16",
            U4Bf16 => "u4-bf16",
            I4Fp8 => "i4-fp8",
            U4Fp8 => "u4-fp8",
            Dot => "dot",
        }
    }

    /// True for the compact, adjacent-nibble input format.
    pub const fn unpack(self) -> bool {
        matches!(self, I4Bf16 | U4Bf16 | I4Fp8 | U4Fp8)
    }

    fn broadcast(self, slot: usize) -> bool {
        match slot {
            1 => !self.unpack() && !matches!(self, F32Cast | Fp8Cast),
            2 => matches!(self, Fp8ScaleBias | Bf16ScaleBias),
            _ => false,
        }
    }

    /// Identify the extent and loop width of a supplied packed image.
    pub fn identify(self, text: &[u8]) -> Result<Plan> {
        if text.is_empty() || text.len() > 32 * 1024 || !text.len().is_multiple_of(32) {
            return Err(Error::Length);
        }
        let hash = sha384(text);
        for plan in Plan::supported()
            .chain(Plan::wide())
            .filter(|p| p.kernel == self)
        {
            if plan.pin()? == hash {
                plan.verify(text)?;
                return Ok(plan);
            }
        }
        Err(Error::Job)
    }
}

/// One packed hardware loop over complete row groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub kernel: Operation,
    /// Per-channel width, 512 weights for packed nibbles, or dot-product K.
    pub lanes: u32,
    /// Number of rows per iteration, one of 1, 2, 4 or 8.
    pub unroll: u8,
}

impl Plan {
    /// Select the widest qualified packed-weight loop that divides every
    /// box, including the last one. Eight rows won both orders of the
    /// full-SRAM sweep. Construct a plan explicitly for a narrower loop.
    pub fn packed_weights(kernel: Operation, rows: u32, box_rows: u32) -> Result<Self> {
        if !kernel.unpack() {
            return Err(Error::Job);
        }
        if box_rows == 0 || box_rows > rows {
            return Err(Error::Length);
        }
        let boxes = rows.div_ceil(box_rows);
        if boxes > crate::tpc::TPCS || u64::from(boxes) * u64::from(box_rows) > i32::MAX as u64 {
            return Err(Error::Length);
        }
        let unroll = [8u8, 4, 2, 1]
            .into_iter()
            .find(|&n| rows.is_multiple_of(n.into()) && box_rows.is_multiple_of(n.into()))
            .ok_or(Error::Length)?;
        Ok(Self {
            kernel,
            lanes: 512,
            unroll,
        })
    }

    /// The original 256-channel, packed-weight and dot-product plans.
    pub fn supported() -> impl Iterator<Item = Self> {
        Operation::ALL
            .into_iter()
            .flat_map(|kernel| {
                [128, 256, 512, 1024, 2048]
                    .into_iter()
                    .flat_map(move |lanes| {
                        [1, 2, 4, 8].into_iter().map(move |unroll| Self {
                            kernel,
                            lanes,
                            unroll,
                        })
                    })
            })
            .filter(|p| !p.is_wide() && p.check().is_ok())
    }

    /// Additional per-channel images with complete 512–4096 element
    /// broadcast vectors. These are opt-in and pinned separately.
    pub fn wide() -> impl Iterator<Item = Self> {
        Operation::ALL
            .into_iter()
            .flat_map(|kernel| {
                [512, 1024, 2048, 4096].into_iter().flat_map(move |lanes| {
                    [1, 2, 4, 8].into_iter().map(move |unroll| Self {
                        kernel,
                        lanes,
                        unroll,
                    })
                })
            })
            .filter(|p| p.is_wide() && p.check().is_ok())
    }

    fn is_wide(self) -> bool {
        self.lanes > 256 && self.kernel != Dot && !self.kernel.unpack()
    }

    fn check(self) -> Result<()> {
        let shape = match self.kernel {
            Dot => matches!(self.lanes, 128 | 256 | 512 | 1024 | 2048),
            op if op.unpack() => self.lanes == 512,
            op if self.is_wide() => {
                // A wide FP32 scale or two BF16 vectors use all 32
                // available broadcast registers at 2,048 channels.
                let two = matches!(
                    op,
                    F32Quant | F32ResidualQuant | Fp8ScaleBias | Bf16ScaleBias
                );
                let fast = matches!(op, F32Cast | F32CastScale | Bf16Scale)
                    && matches!(
                        (self.lanes, self.unroll),
                        (512 | 1024, 8) | (2048, 4) | (4096, 2)
                    );
                (matches!(self.lanes, 512 | 1024 | 2048) || self.lanes == 4096 && !two)
                    && (self.unroll == 1 || fast)
            }
            _ => self.lanes == 256,
        };
        if !shape || !matches!(self.unroll, 1 | 2 | 4 | 8) {
            return Err(Error::Length);
        }
        Ok(())
    }

    /// Canonical file name, independent of any path supplied by a caller.
    pub fn name(self) -> String {
        format!("{}-{}-{}.bin", self.kernel.name(), self.lanes, self.unroll)
    }

    fn pin(self) -> Result<[u8; 48]> {
        let pins = if self.is_wide() {
            include_str!("wide.sha384")
        } else {
            include_str!("manifest.sha384")
        };
        super::bind::pin(pins, &self.name())
    }

    /// Generate the exact reviewed schedule and independently audit it.
    pub fn emit(self) -> Result<Vec<u8>> {
        let code = lower::build(self)?;
        let text = code.encode_loop(0, self.unroll)?;
        self.audit(&code, &text)?;
        Ok(text)
    }

    /// Require the expected control flow, operand lifetimes and complete
    /// address coverage, then the pinned, canonical packed representation.
    pub fn verify(self, text: &[u8]) -> Result<Report> {
        let code = lower::build(self)?;
        let report = self.audit(&code, text)?;
        if code.encode_loop(0, self.unroll)? != text {
            return Err(Error::Job);
        }
        Ok(report)
    }

    fn audit(self, code: &super::bf16::lower::Code, text: &[u8]) -> Result<Report> {
        let report = verify::check(self, code, text)?;
        if super::super::scan::needs_h6(text)? || sha384(text) != self.pin()? {
            return Err(Error::Job);
        }
        super::super::hazard::none(text)?;
        Ok(report)
    }

    /// Verify the supplied instructions and bind the exact tensor contract.
    pub fn authenticate(self, kernel: Kernel<'_>) -> Result<Authenticated<'_>> {
        self.verify(kernel.text())?;
        self.spec(bind::Storage::Standard)?.authenticate(kernel)
    }

    /// Packed 4-bit inputs may also be addressed as 64 little-endian U32
    /// words per row. Each word contains eight nibbles, low nibble first.
    pub fn authenticate_words(self, kernel: Kernel<'_>) -> Result<Authenticated<'_>> {
        self.verify(kernel.text())?;
        self.spec(bind::Storage::PackedWords)?.authenticate(kernel)
    }

    /// Dot products with one FP32 scalar per row. Bind the same BF16 inputs
    /// as `authenticate` and a `[1, rows]` destination. The tensor unit culls
    /// the other 63 lanes. A dense result needs a multiple of 32 rows per
    /// box when using more than one worker. Pitched rows use a multiple of
    /// 32 FP32 elements. The final box can be shorter.
    pub fn authenticate_scalar(self, kernel: Kernel<'_>) -> Result<Authenticated<'_>> {
        self.verify(kernel.text())?;
        self.spec(bind::Storage::ScalarDot)?.authenticate(kernel)
    }
}
