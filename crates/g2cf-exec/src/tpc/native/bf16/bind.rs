// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use crate::tpc::{
    Element::{Bf16, F32},
    IndexSpace, KernelSpec,
    Operand::{Input, Output},
    Tensor, ValidateArgs,
};

impl Image {
    pub(super) fn spec(self) -> Result<KernelSpec<'static>> {
        let plan = self.plan();
        self.check()?;
        use Operation::*;
        let operands: &[_] = match plan.kernel {
            Sum | SumSquares => &[Input(Bf16), Output(F32)],
            RmsNorm | SiluMul => &[Input(Bf16), Input(Bf16), Output(Bf16)],
            Silu => &[Input(Bf16), Output(Bf16)],
        };
        let validate = match plan.lanes {
            128 => choose::<128>(plan)?,
            256 => choose::<256>(plan)?,
            512 => choose::<512>(plan)?,
            1024 => choose::<1024>(plan)?,
            2048 => choose::<2048>(plan)?,
            _ => return Err(Error::Length),
        };
        Ok(KernelSpec {
            text_sha384: self.pin()?,
            operands,
            scalar_words: usize::from(plan.args()),
            validate,
        })
    }
}

fn choose<const K: u32>(plan: Plan) -> Result<ValidateArgs> {
    match (plan.needs_h6(), plan.unroll) {
        (false, 1) => Ok(arguments::<K, 1, true>),
        (false, 4) => Ok(arguments::<K, 4, true>),
        (false, 8) => Ok(arguments::<K, 8, true>),
        (true, 1) => Ok(arguments::<K, 1, false>),
        (true, 2) => Ok(arguments::<K, 2, false>),
        (true, 4) => Ok(arguments::<K, 4, false>),
        (true, 8) => Ok(arguments::<K, 8, false>),
        _ => Err(Error::Length),
    }
}

fn arguments<const K: u32, const N: u32, const REDUCE: bool>(
    tensors: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<()> {
    // Launch already checked arity, ownership, extents, index limits,
    // box distribution, stride[0] and absence of overlapping writes.
    let rows = space.grid[1];
    if space.base != [0; 5]
        || space.grid != [1, rows, 1, 1, 1]
        || !rows.is_multiple_of(N)
        || !space.box_size[1].is_multiple_of(N)
        || scalars.iter().any(|&s| {
            let eps = f32::from_bits(s);
            !eps.is_finite() || eps <= 0.0
        })
    {
        return Err(Error::Job);
    }
    for (i, tensor) in tensors.iter().enumerate() {
        let fp32 = REDUCE && i == 1;
        let lanes = if fp32 { 64 } else { K };
        if tensor.size != [lanes, rows, 1, 1, 1]
            || !tensor.stride[1].is_multiple_of(if fp32 { 32 } else { 64 })
        {
            return Err(Error::Job);
        }
    }
    Ok(())
}
