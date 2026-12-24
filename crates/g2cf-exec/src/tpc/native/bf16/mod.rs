// SPDX-License-Identifier: MIT OR Apache-2.0
//! Packed BF16 row kernels. Only the listed shapes and instruction
//! schedules can be authenticated. No table data is included.

mod bind;
pub(super) mod isa;
pub(super) mod lower;
pub(super) mod phased;
pub(super) mod schedule;
#[cfg(test)]
mod tests;
pub(super) mod verify;

use super::{Error, Report, Result};
use crate::{kernel::Kernel, tpc::Authenticated};
use g2cf_proto::crypto::sha384;

/// Every input is a BF16 tensor with the fastest dimension first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operation {
    /// FP32 sum, replicated in all 64 output lanes of each row.
    Sum,
    /// FP32 sum of squares, replicated in all 64 output lanes of each row.
    SumSquares,
    /// BF16 round(x * rsqrt(mean(x²) + epsilon) * (1 + weight)).
    /// Both inputs have the same shape. SRF0 holds positive finite FP32 epsilon.
    RmsNorm,
    /// x * reciprocal(1 + exp(-x)), with BF16 intermediates.
    Silu,
    /// BF16 SiLU of the first tensor times the second tensor, rounded again.
    SiluMul,
}

impl Operation {
    /// Find the audited extent and unroll of a standard packed image. Callers
    /// supply the expected operation independently of the untrusted text.
    /// Opt-in schedules require an explicit [`Image::verify`] instead.
    pub fn identify(self, text: &[u8]) -> Result<Plan> {
        if text.is_empty() || text.len() > 32 * 1024 || !text.len().is_multiple_of(32) {
            return Err(Error::Length);
        }
        let hash = sha384(text);
        for plan in Plan::supported().filter(|p| p.kernel == self) {
            if plan.pin()? == hash {
                plan.verify(text)?;
                return Ok(plan);
            }
        }
        Err(Error::Job)
    }
}

/// One hardware loop over rows. No work is carried between iterations.
/// Both the row count and row box size must be multiples of `unroll`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub kernel: Operation,
    /// 128 for activations. Powers of two from 128 through 2048 otherwise.
    pub lanes: u32,
    /// 1, 4 or 8 for sums, 1 for RMSNorm, 1, 2 or 4 for activations.
    pub unroll: u8,
}

impl Plan {
    /// Enumerate every audited kernel, extent and unroll combination.
    pub fn supported() -> impl Iterator<Item = Self> {
        use Operation::*;
        [Sum, SumSquares, RmsNorm, Silu, SiluMul]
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
            .filter(|plan| plan.check().is_ok())
    }

    fn check(self) -> Result<()> {
        use Operation::*;
        if !matches!(self.lanes, 128 | 256 | 512 | 1024 | 2048)
            || !match self.kernel {
                Sum | SumSquares => matches!(self.unroll, 1 | 4 | 8),
                RmsNorm => self.unroll == 1,
                Silu | SiluMul => self.lanes == 128 && matches!(self.unroll, 1 | 2 | 4),
            }
        {
            return Err(Error::Length);
        }
        Ok(())
    }

    /// Lookup work requires a verified H6 installation in the owning context.
    pub fn needs_h6(self) -> bool {
        !matches!(self.kernel, Operation::Sum | Operation::SumSquares)
    }

    fn args(self) -> u8 {
        u8::from(self.kernel == Operation::RmsNorm)
    }

    fn name(self) -> String {
        use Operation::*;
        let op = match self.kernel {
            Sum => "sum",
            SumSquares => "sum-squares",
            RmsNorm => "rmsnorm",
            Silu => "silu",
            SiluMul => "silu-mul",
        };
        format!("{op}-{}-{}.bin", self.lanes, self.unroll)
    }

    fn pin(self) -> Result<[u8; 48]> {
        super::bind::pin(include_str!("manifest.sha384"), &self.name())
    }

    /// Emit raw packed instructions, with the same checks as [`Plan::verify`].
    pub fn emit(self) -> Result<Vec<u8>> {
        Image::Standard(self).emit()
    }

    /// Require the canonical schedule, packed control flow, complete address
    /// coverage, register dependencies, expected table use and SHA-384 pin.
    pub fn verify(self, text: &[u8]) -> Result<Report> {
        Image::Standard(self).verify(text)
    }

    /// Bind the authenticated text to its exact tensor, scalar and box contract.
    /// Lookup kernels can only run through a context with verified H6 state.
    pub fn authenticate(self, kernel: Kernel<'_>) -> Result<Authenticated<'_>> {
        Image::Standard(self).authenticate(kernel)
    }
}

/// Select an exact schedule independently of the supplied machine code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Image {
    /// The original schedule selected by [`Plan::emit`].
    Standard(Plan),
    /// One interleaved group of four 128-lane gated SiLU rows.
    InterleavedSiluMul4,
    /// Eight SiLU rows with separate input, arithmetic and store phases.
    PhasedSilu8,
    /// Eight gated SiLU rows. All eight gates remain live until final use.
    PhasedSiluMul8,
}

impl Image {
    /// The tensor and launch contract shared by schedules of the same plan.
    pub fn plan(self) -> Plan {
        match self {
            Self::Standard(plan) => plan,
            Self::InterleavedSiluMul4 => Plan {
                kernel: Operation::SiluMul,
                lanes: 128,
                unroll: 4,
            },
            Self::PhasedSilu8 | Self::PhasedSiluMul8 => Plan {
                kernel: if self == Self::PhasedSilu8 {
                    Operation::Silu
                } else {
                    Operation::SiluMul
                },
                lanes: 128,
                unroll: 8,
            },
        }
    }

    fn check(self) -> Result<()> {
        match self {
            Self::PhasedSilu8 | Self::PhasedSiluMul8 => Ok(()),
            _ => self.plan().check(),
        }
    }

    fn pin(self) -> Result<[u8; 48]> {
        match self {
            Self::Standard(plan) => plan.pin(),
            Self::InterleavedSiluMul4 => super::bind::pin(
                include_str!("interleaved.sha384"),
                "silu-mul-128-4-interleaved.bin",
            ),
            Self::PhasedSilu8 | Self::PhasedSiluMul8 => super::bind::pin(
                include_str!("phased.sha384"),
                if self == Self::PhasedSilu8 {
                    "silu-128-8-phased.bin"
                } else {
                    "silu-mul-128-8-phased.bin"
                },
            ),
        }
    }

    /// Emit and audit this exact packed schedule.
    pub fn emit(self) -> Result<Vec<u8>> {
        let code = lower::build(self)?;
        let text = code.encode(self.plan())?;
        self.audit(&code, &text)?;
        Ok(text)
    }

    /// Require this schedule's encoding, dependencies, coverage, H6 use and pin.
    pub fn verify(self, text: &[u8]) -> Result<Report> {
        let code = lower::build(self)?;
        let report = self.audit(&code, text)?;
        if code.encode(self.plan())? != text {
            return Err(Error::Job);
        }
        Ok(report)
    }

    fn audit(self, code: &lower::Code, text: &[u8]) -> Result<Report> {
        let plan = self.plan();
        let report = verify::check(plan, code, text)?;
        if super::super::scan::needs_h6(text)? != plan.needs_h6() || sha384(text) != self.pin()? {
            return Err(Error::Job);
        }
        super::super::hazard::none(text)?;
        Ok(report)
    }

    /// Bind the authenticated text to its exact tensor, scalar and box contract.
    /// Lookup kernels can only run through a context with verified H6 state.
    pub fn authenticate(self, kernel: Kernel<'_>) -> Result<Authenticated<'_>> {
        self.verify(kernel.text())?;
        self.spec()?.authenticate(kernel)
    }
}
