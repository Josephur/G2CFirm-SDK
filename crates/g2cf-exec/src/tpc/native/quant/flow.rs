// SPDX-License-Identifier: MIT OR Apache-2.0
//! Check every vector operation against the mathematical contract. Track
//! the value, original row and first logical lane in each decoded VRF.
//! No register allocation or expected instruction stream comes from lowering.
mod channels;
mod dot;
mod weights;

use super::{
    super::bf16::isa::{
        Inst::{self, *},
        Math::{self, *},
    },
    *,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Empty,
    Input,
    Factor,
    Extra,
    Sum,
    Converted,
    Scaled,
    Added,
    Packed,
    // Packed weight intermediates.
    ScaleIndex,
    GroupScale,
    Gathered,
    Codes,
    Low,
    High,
    Even,
    Merged,
    // Dot-product masks, accumulator halves and reduction stages.
    Id,
    LowBits,
    Bit3,
    Shift,
    Enabled,
    Selector,
    Mask,
    Init,
    AccEven,
    AccOdd,
    Partial,
    Peer,
}
use Kind::*;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Value(Kind, u8, u32);

pub(super) struct Flow {
    plan: Plan,
    regs: [Value; 40],
    operations: u32,
}

fn require(ok: bool) -> Result<()> {
    if ok { Ok(()) } else { Err(Error::Job) }
}

impl Flow {
    pub(super) fn new(plan: Plan) -> Self {
        Self {
            plan,
            regs: [Value(Empty, 0, 0); 40],
            operations: 0,
        }
    }

    fn get(&self, reg: u8, kind: Kind) -> Result<(u8, u32)> {
        let Value(actual, row, col) = self.regs[reg as usize];
        require(actual == kind)?;
        Ok((row, col))
    }

    // The caller separately checks coordinate coverage and tensor pack modes.
    pub(super) fn memory(&mut self, op: Inst, row: u8, col: u32) -> Result<()> {
        match op {
            Load(_, slot, dest) | LoadUnpack(_, slot, dest, _) => {
                let kind = match slot {
                    0 => Input,
                    1 => Factor,
                    2 => Extra,
                    _ => return Err(Error::Job),
                };
                self.regs[dest as usize] = Value(kind, row, col);
                Ok(())
            }
            Store(_, _, src) | StorePack(_, _, src, _) => {
                let wanted = match self.plan.kernel {
                    Dot => Value(Partial, row, 6),
                    Fp8Cast | F32Cast => Value(Converted, row, col),
                    Fp8ScaleAdd | Fp8ScaleBias | Bf16ScaleAdd | Bf16ScaleBias => {
                        Value(Added, row, col)
                    }
                    Bf16Scale | Fp8Scale | F32CastScale | I4Bf16 | U4Bf16 => {
                        Value(Scaled, row, col)
                    }
                    _ => Value(Packed, row, col),
                };
                require(self.regs[src as usize] == wanted)
            }
            _ => Err(Error::Job),
        }
    }

    pub(super) fn compute(&mut self, op: Inst) -> Result<()> {
        let kernel = self.plan.kernel;
        let (d, result) = match op {
            Move(d, a)
                if kernel.unpack() && matches!(self.regs[a as usize].0, Codes | Gathered) =>
            {
                (d, self.regs[a as usize])
            }
            Clear(d) if kernel == Dot => (d, Value(Init, 0, 0)),
            Alu(d, f) => (
                d,
                match kernel {
                    Dot => self.dot(d, f)?,
                    op if op.unpack() => self.weights(d, f)?,
                    _ => self.channel(d, f)?,
                },
            ),
            _ => return Err(Error::Job),
        };
        self.regs[d as usize] = result;
        self.operations += 1;
        Ok(())
    }

    pub(super) fn finish(self) -> Result<()> {
        // Include even a discarded ALU result in the audit. Each operation
        // below counts a single decoded vector instruction, move or clear.
        let (setup, per_row) = match self.plan.kernel {
            Dot => (11, 15 + self.plan.lanes / 128),
            I4Bf16 | U4Bf16 => (4, 32),
            I4Fp8 | U4Fp8 => (4, 34),
            op => {
                let instructions = match op {
                    Bf16Quant | Fp8Scale => 3,
                    Bf16ResidualQuant | F32Quant | Fp8ScaleAdd | Fp8ScaleBias => 5,
                    F32ResidualQuant => 9,
                    Fp8Cast => 1,
                    Bf16Scale | F32Cast => 2,
                    Bf16ScaleAdd | Bf16ScaleBias | F32CastScale => 4,
                    _ => return Err(Error::Job),
                };
                (0, instructions * (self.plan.lanes / 256))
            }
        };
        require(self.operations == setup + u32::from(self.plan.unroll) * per_row)
    }
}
