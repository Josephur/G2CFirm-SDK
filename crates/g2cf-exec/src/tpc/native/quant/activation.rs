// SPDX-License-Identifier: MIT OR Apache-2.0
//! Per-channel BF16 pre-scaling fused with H6 SiLU and optional gating.
//! All forms require an authenticated coefficient bank in a DAG session.
mod lower;
#[cfg(test)]
mod tests;
mod verify;

use super::{Authenticated, Error, Kernel, Report, Result, sha384};
use crate::tpc::{
    Element::Bf16,
    IndexSpace, KernelSpec, Operand,
    Operand::{Input, Output},
    Tensor, ValidateArgs, hazard,
    native::bf16,
    scan,
};

/// SiLU of the BF16-rounded input times its channel scale, followed by
/// the optional BF16 gate multiply. The scale has shape `[lanes]`. Other
/// operands have shape `[lanes, rows]`. No scalar arguments are accepted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub gated: bool,
    pub lanes: u32,
    pub unroll: u8,
}

impl Plan {
    /// Complete channel vectors, up to eight 128-element vectors per loop.
    pub fn supported() -> impl Iterator<Item = Self> {
        [false, true]
            .into_iter()
            .flat_map(|gated| {
                [128, 256].into_iter().flat_map(move |lanes| {
                    [1, 2, 4, 8].into_iter().map(move |unroll| Self {
                        gated,
                        lanes,
                        unroll,
                    })
                })
            })
            .filter(|p| p.check().is_ok())
    }

    fn check(self) -> Result<()> {
        if !matches!(
            (self.lanes, self.unroll),
            (128, 1 | 2 | 4 | 8) | (256, 1 | 2 | 4)
        ) {
            return Err(Error::Length);
        }
        Ok(())
    }

    fn vectors(self) -> u8 {
        (self.lanes / 128) as u8 * self.unroll
    }

    /// Canonical file name, independent of user-supplied paths.
    pub fn name(self) -> String {
        let op = if self.gated {
            "scale-silu-mul"
        } else {
            "scale-silu"
        };
        format!("{op}-{}-{}.bin", self.lanes, self.unroll)
    }

    fn pin(self) -> Result<[u8; 48]> {
        super::super::bind::pin(include_str!("activation.sha384"), &self.name())
    }

    /// Generate the reviewed, packed schedule and check its identity.
    pub fn emit(self) -> Result<Vec<u8>> {
        let code = lower::build(self)?;
        let text = code.encode_loop(0, self.unroll)?;
        self.audit(&code, &text)?;
        Ok(text)
    }

    fn audit(self, code: &bf16::lower::Code, text: &[u8]) -> Result<Report> {
        let report = verify::check(self, code, text)?;
        if !scan::needs_h6(text)? || sha384(text) != self.pin()? {
            return Err(Error::Job);
        }
        hazard::none(text)?;
        Ok(report)
    }

    /// Inverse-decode the supplied text and require the exact row, column,
    /// scale, SiLU and gate expression at each store, then check the pin.
    pub fn verify(self, text: &[u8]) -> Result<Report> {
        let code = lower::build(self)?;
        let report = self.audit(&code, text)?;
        if code.encode_loop(0, self.unroll)? != text {
            return Err(Error::Job);
        }
        Ok(report)
    }

    /// Tensor slots are X, channel scale, optional gate, then output.
    pub fn operands(self) -> &'static [Operand] {
        if self.gated {
            &[Input(Bf16), Input(Bf16), Input(Bf16), Output(Bf16)]
        } else {
            &[Input(Bf16), Input(Bf16), Output(Bf16)]
        }
    }

    /// Bind a verified schedule to its exact input and output shapes.
    pub fn authenticate(self, kernel: Kernel<'_>) -> Result<Authenticated<'_>> {
        self.verify(kernel.text())?;
        let validate: ValidateArgs = match (self.lanes, self.unroll) {
            (128, 1) => arguments::<128, 1>,
            (128, 2) => arguments::<128, 2>,
            (128, 4) => arguments::<128, 4>,
            (128, 8) => arguments::<128, 8>,
            (256, 1) => arguments::<256, 1>,
            (256, 2) => arguments::<256, 2>,
            (256, 4) => arguments::<256, 4>,
            _ => return Err(Error::Length),
        };
        KernelSpec {
            text_sha384: self.pin()?,
            operands: self.operands(),
            scalar_words: 0,
            validate,
        }
        .authenticate(kernel)
    }
}

fn arguments<const K: u32, const N: u32>(
    tensors: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<()> {
    // Generic launch checks also enforce arity, ownership, grid limits,
    // independent rows and disjoint writable buffers.
    let rows = space.grid[1];
    if !scalars.is_empty()
        || space.base != [0; 5]
        || space.grid != [1, rows, 1, 1, 1]
        || !rows.is_multiple_of(N)
        || !space.box_size[1].is_multiple_of(N)
    {
        return Err(Error::Job);
    }
    for (slot, t) in tensors.iter().enumerate() {
        let height = if slot == 1 { 1 } else { rows };
        if t.size != [K, height, 1, 1, 1] || !t.stride[1].is_multiple_of(64) {
            return Err(Error::Job);
        }
    }
    Ok(())
}
