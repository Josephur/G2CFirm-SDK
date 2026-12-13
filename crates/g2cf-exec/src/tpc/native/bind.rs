// SPDX-License-Identifier: MIT OR Apache-2.0
//! Independent image pins and launch contracts for the qualified subset.
use super::*;
use crate::{
    kernel::Kernel,
    tpc::{Authenticated, Element, IndexSpace, KernelSpec, Operand, Tensor, ValidateArgs},
};

const PINS: &str = include_str!("manifest.sha384");
const BF16: &[Operand] = &[
    Operand::Input(Element::Bf16),
    Operand::Output(Element::Bf16),
];
const WORDS: &[Operand] = &[Operand::Input(Element::U32), Operand::Output(Element::U32)];

impl Pointwise {
    /// Match a reviewed packed image to its unroll width. The caller
    /// supplies the expected operation, independent of the input file.
    pub fn identify(self, text: &[u8]) -> Result<Plan> {
        if text.is_empty() || text.len() > 2048 || !text.len().is_multiple_of(32) {
            return Err(Error::Length);
        }
        let hash = sha384(text);
        for unroll in [1, 2, 4, 8] {
            let plan = Plan {
                kernel: self,
                unroll,
            };
            if plan.pin()? == hash {
                plan.verify(text)?;
                return Ok(plan);
            }
        }
        Err(Error::Job)
    }
}

impl Plan {
    // Select by plan, never by a caller-supplied filename or digest.
    pub(super) fn pin(self) -> Result<[u8; 48]> {
        let operation = match self.kernel {
            Pointwise::Bf16Copy => "copy",
            Pointwise::Bf16Add => "add",
            Pointwise::Bf16AddMul => "add-mul",
            Pointwise::U32XorAdd => "xor-add",
        };
        let name = format!("{operation}-{}.bin", self.unroll);
        pin(PINS, &name)
    }

    /// Check the instruction stream against both the plan and its reviewed
    /// SHA-384 pin. The resulting handle enforces the plan-specific shape,
    /// argument and box constraints at each launch.
    ///
    /// Both tensors contain one 256-byte vector per row. Strides are in
    /// elements, with a multiple of 128 bytes between row starts. Use
    /// `[1, rows, 1, 1, 1]` and an all-zero base. Both `rows` and the row
    /// box size must be multiples of `unroll`, including any short last box.
    /// BF16 scalar words hold finite low-half values with zero upper bits.
    pub fn authenticate(self, kernel: Kernel<'_>) -> Result<Authenticated<'_>> {
        self.verify(kernel.text())?;
        self.spec()?.authenticate(kernel)
    }

    fn spec(self) -> Result<KernelSpec<'static>> {
        let (operands, validate) = match self.kernel {
            Pointwise::U32XorAdd => (WORDS, validator::<64>(self.unroll)?),
            _ => (BF16, validator::<128>(self.unroll)?),
        };
        Ok(KernelSpec {
            text_sha384: self.pin()?,
            operands,
            scalar_words: self.kernel.ops().len(),
            validate,
        })
    }
}

fn validator<const LANES: u32>(width: u8) -> Result<ValidateArgs> {
    match width {
        1 => Ok(arguments::<LANES, 1>),
        2 => Ok(arguments::<LANES, 2>),
        4 => Ok(arguments::<LANES, 4>),
        8 => Ok(arguments::<LANES, 8>),
        _ => Err(Error::Length),
    }
}

fn arguments<const LANES: u32, const WIDTH: u32>(
    tensors: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<()> {
    // Launch has already checked capacity, ownership, arity, pitches,
    // signed index bounds, distribution count and write aliasing.
    let rows = space.grid[1];
    if space.base != [0; 5]
        || space.grid != [1, rows, 1, 1, 1]
        || !rows.is_multiple_of(WIDTH)
        || !space.box_size[1].is_multiple_of(WIDTH)
        || tensors
            .iter()
            .any(|t| t.size != [LANES, rows, 1, 1, 1] || !t.stride[1].is_multiple_of(LANES / 2))
        || (LANES == 128 && scalars.iter().any(|&s| s > 0xffff || s & 0x7f80 == 0x7f80))
    {
        return Err(Error::Job);
    }
    Ok(())
}

pub(crate) fn pin(pins: &str, name: &str) -> Result<[u8; 48]> {
    let mut entries = pins.lines().filter_map(|line| {
        let (hex, key) = line.split_once("  ")?;
        (key == name).then_some(hex)
    });
    let hex = entries.next().ok_or(Error::Job)?;
    if entries.next().is_some() || hex.len() != 96 || !hex.is_ascii() {
        return Err(Error::Job);
    }
    let mut hash = [0; 48];
    for (i, byte) in hash.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).map_err(|_| Error::Job)?;
    }
    Ok(hash)
}
