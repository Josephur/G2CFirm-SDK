// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

impl Flow {
    pub(super) fn channel(&mut self, d: u8, f: Math) -> Result<Value> {
        let op = self.plan.kernel;
        let f32 = matches!(op, F32Quant | F32ResidualQuant);
        match f {
            FromFp8(a) if matches!(op, Fp8Cast | Fp8Scale | Fp8ScaleAdd | Fp8ScaleBias) => {
                let (r, c) = self.get(a, Input)?;
                self.regs[d as usize + 1] = Value(Converted, r, c + 128);
                Ok(Value(Converted, r, c))
            }
            Narrow(a) if matches!(op, F32Cast | F32CastScale) => {
                let (r, c) = self.get(a, Input)?;
                require(self.get(a + 1, Input)? == (r, c + 64))?;
                Ok(Value(Converted, r, c))
            }
            Mul(a, b) | Mul16(a, b) if matches!(f, Mul(..)) == f32 => {
                let source = match op {
                    Fp8Scale | Fp8ScaleAdd | Fp8ScaleBias | F32CastScale => Converted,
                    F32ResidualQuant | Bf16ResidualQuant => Sum,
                    _ => Input,
                };
                let (r, c) = self.get(a, source)?;
                require(self.get(b, Factor)? == (0, c))?;
                Ok(Value(Scaled, r, c))
            }
            Add(a, b) | Add16(a, b) if matches!(f, Add(..)) == f32 => {
                let (before, after, bias) = match op {
                    F32ResidualQuant | Bf16ResidualQuant => (Input, Sum, false),
                    Bf16ScaleAdd | Fp8ScaleAdd => (Scaled, Added, false),
                    Bf16ScaleBias | Fp8ScaleBias => (Scaled, Added, true),
                    _ => return Err(Error::Job),
                };
                let (r, c) = self.get(a, before)?;
                require(self.get(b, Extra)? == (if bias { 0 } else { r }, c))?;
                Ok(Value(after, r, c))
            }
            ClipF32(a) | ClipBf16(a) if matches!(f, ClipF32(_)) == f32 => {
                let (r, c) = self.get(a, Scaled)?;
                let step = if f32 { 64 } else { 128 };
                for i in 1..256 / step {
                    require(self.get(a + i as u8, Scaled)? == (r, c + step * i))?;
                }
                Ok(Value(Packed, r, c))
            }
            _ => Err(Error::Job),
        }
    }
}
