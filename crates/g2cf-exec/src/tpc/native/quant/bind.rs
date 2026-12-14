// SPDX-License-Identifier: MIT OR Apache-2.0
//! Tensor contracts independent of instruction scheduling.
use super::*;
use crate::tpc::{
    Element::{Bf16, F32, Fp8_143, U8, U32},
    IndexSpace, KernelSpec, Operand,
    Operand::{Input, Output},
    Tensor, ValidateArgs,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Storage {
    Standard,
    PackedWords,
    ScalarDot,
}
use Storage::*;

impl Plan {
    /// Input slots followed by the single output. Each channel scale and
    /// bias has just one row. Packed weights use bytes by default.
    pub fn operands(self) -> &'static [Operand] {
        match self.kernel {
            Bf16Quant => &[Input(Bf16), Input(Bf16), Output(Fp8_143)],
            Bf16ResidualQuant => &[Input(Bf16), Input(Bf16), Input(Bf16), Output(Fp8_143)],
            F32Quant => &[Input(F32), Input(F32), Output(Fp8_143)],
            F32ResidualQuant => &[Input(F32), Input(F32), Input(F32), Output(Fp8_143)],
            Fp8Cast => &[Input(Fp8_143), Output(Bf16)],
            Fp8Scale => &[Input(Fp8_143), Input(Bf16), Output(Bf16)],
            Fp8ScaleAdd | Fp8ScaleBias => &[Input(Fp8_143), Input(Bf16), Input(Bf16), Output(Bf16)],
            Bf16Scale => &[Input(Bf16), Input(Bf16), Output(Bf16)],
            Bf16ScaleAdd | Bf16ScaleBias => &[Input(Bf16), Input(Bf16), Input(Bf16), Output(Bf16)],
            F32Cast => &[Input(F32), Output(Bf16)],
            F32CastScale => &[Input(F32), Input(Bf16), Output(Bf16)],
            I4Bf16 | U4Bf16 => &[Input(U8), Input(Bf16), Output(Bf16)],
            I4Fp8 | U4Fp8 => &[Input(U8), Input(Bf16), Output(Fp8_143)],
            Dot => &[Input(Bf16), Input(Bf16), Output(F32)],
        }
    }

    /// Shape in elements, with the fastest dimension first. Packed U32
    /// bindings use [64, rows] in place of [256, rows] in slot zero.
    pub fn shape(self, slot: usize, rows: u32) -> Result<[u32; 2]> {
        self.check()?;
        if rows == 0 || slot >= self.operands().len() {
            return Err(Error::Length);
        }
        let lanes = match (self.kernel, slot) {
            (op, 0) if op.unpack() => 256,
            (op, 1) if op.unpack() => 4,
            (Dot, 2) => 64,
            _ => self.lanes,
        };
        Ok([lanes, if self.kernel.broadcast(slot) { 1 } else { rows }])
    }

    pub(super) fn spec(self, storage: Storage) -> Result<KernelSpec<'static>> {
        self.check()?;
        let operands: &[_] = match (storage, self.kernel) {
            (Standard, _) | (ScalarDot, Dot) => self.operands(),
            (PackedWords, I4Bf16 | U4Bf16) => &[Input(U32), Input(Bf16), Output(Bf16)],
            (PackedWords, I4Fp8 | U4Fp8) => &[Input(U32), Input(Bf16), Output(Fp8_143)],
            _ => return Err(Error::Job),
        };
        let validate = match self.unroll {
            1 => select::<1>(self, storage),
            2 => select::<2>(self, storage),
            4 => select::<4>(self, storage),
            8 => select::<8>(self, storage),
            _ => return Err(Error::Length),
        }?;
        Ok(KernelSpec {
            text_sha384: self.pin()?,
            operands,
            scalar_words: 0,
            validate,
        })
    }

    fn arguments(
        self,
        storage: Storage,
        tensors: &[Tensor],
        scalars: &[u32],
        space: &IndexSpace,
    ) -> Result<()> {
        // Launch validates signed index limits, extents, strides, ownership,
        // disjoint writes, and the number and placement of all boxes.
        let rows = space.grid[1];
        let n = u32::from(self.unroll);
        if !scalars.is_empty()
            || tensors.len() != self.operands().len()
            || space.base != [0; 5]
            || space.grid != [1, rows, 1, 1, 1]
            || !rows.is_multiple_of(n)
            || !space.box_size[1].is_multiple_of(n)
        {
            return Err(Error::Job);
        }
        for (i, t) in tensors.iter().enumerate() {
            let [mut lanes, height] = self.shape(i, rows)?;
            let mut bytes = self.operands()[i].element().bytes() as u32;
            if storage == PackedWords && i == 0 {
                lanes = 64;
                bytes = 4;
            }
            if storage == ScalarDot && i == 2 {
                // ST_TNSR culls dim0 lanes outside the tensor. A dense
                // output occupies four bytes per row. Keep each worker's
                // writes in its own 128-byte lines, even at a box edge.
                let pitch = t.stride[1];
                let box_rows = space.box_size[1];
                if t.size != [1, rows, 1, 1, 1]
                    || (pitch != 1 && !pitch.is_multiple_of(32))
                    || (rows > box_rows
                        && !(u64::from(box_rows) * u64::from(pitch)).is_multiple_of(32))
                {
                    return Err(Error::Job);
                }
                continue;
            }
            // The scale load is padded by the tensor descriptor after four
            // BF16 values. A compact bank has only eight bytes per row.
            let alignment = if self.kernel.unpack() && i == 1 {
                4
            } else {
                128 / bytes
            };
            if t.size != [lanes, height, 1, 1, 1] || !t.stride[1].is_multiple_of(alignment) {
                return Err(Error::Job);
            }
        }
        Ok(())
    }
}

fn select<const N: u8>(plan: Plan, storage: Storage) -> Result<ValidateArgs> {
    // Each arm produces a plain function pointer with no captured metadata.
    macro_rules! validator {
        ($op:ident, $k:literal, $storage:ident) => {
            |t, s, g| {
                Plan {
                    kernel: $op,
                    lanes: $k,
                    unroll: N,
                }
                .arguments($storage, t, s, g)
            }
        };
    }
    macro_rules! channel {
        ($k:literal) => {
            match plan.kernel {
                Bf16Quant => validator!(Bf16Quant, $k, Standard),
                Bf16ResidualQuant => validator!(Bf16ResidualQuant, $k, Standard),
                F32Quant => validator!(F32Quant, $k, Standard),
                F32ResidualQuant => validator!(F32ResidualQuant, $k, Standard),
                Fp8Cast => validator!(Fp8Cast, $k, Standard),
                Fp8Scale => validator!(Fp8Scale, $k, Standard),
                Fp8ScaleAdd => validator!(Fp8ScaleAdd, $k, Standard),
                Fp8ScaleBias => validator!(Fp8ScaleBias, $k, Standard),
                Bf16Scale => validator!(Bf16Scale, $k, Standard),
                Bf16ScaleAdd => validator!(Bf16ScaleAdd, $k, Standard),
                Bf16ScaleBias => validator!(Bf16ScaleBias, $k, Standard),
                F32Cast => validator!(F32Cast, $k, Standard),
                F32CastScale => validator!(F32CastScale, $k, Standard),
                _ => return Err(Error::Job),
            }
        };
    }
    Ok(match plan.kernel {
        I4Bf16 | U4Bf16 if storage == PackedWords => validator!(I4Bf16, 512, PackedWords),
        I4Fp8 | U4Fp8 if storage == PackedWords => validator!(I4Fp8, 512, PackedWords),
        I4Bf16 | U4Bf16 => validator!(I4Bf16, 512, Standard),
        I4Fp8 | U4Fp8 => validator!(I4Fp8, 512, Standard),
        Dot if storage == ScalarDot => match plan.lanes {
            128 => validator!(Dot, 128, ScalarDot),
            256 => validator!(Dot, 256, ScalarDot),
            512 => validator!(Dot, 512, ScalarDot),
            1024 => validator!(Dot, 1024, ScalarDot),
            2048 => validator!(Dot, 2048, ScalarDot),
            _ => return Err(Error::Length),
        },
        Dot => match plan.lanes {
            128 => validator!(Dot, 128, Standard),
            256 => validator!(Dot, 256, Standard),
            512 => validator!(Dot, 512, Standard),
            1024 => validator!(Dot, 1024, Standard),
            2048 => validator!(Dot, 2048, Standard),
            _ => return Err(Error::Length),
        },
        _ => match plan.lanes {
            256 => channel!(256),
            512 => channel!(512),
            1024 => channel!(1024),
            2048 => channel!(2048),
            4096 => channel!(4096),
            _ => return Err(Error::Length),
        },
    })
}
