// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

impl Flow {
    pub(super) fn weights(&mut self, d: u8, f: Math) -> Result<Value> {
        let signed = matches!(self.plan.kernel, I4Bf16 | I4Fp8);
        match f {
            ScaleLane(i) if i < 4 => Ok(Value(ScaleIndex, 0, u32::from(i) * 128)),
            SignedNibbles(a) | UnsignedNibbles(a) if matches!(f, SignedNibbles(_)) == signed => {
                let (r, c) = self.get(a, Input)?;
                require(c == 0)?;
                self.regs[d as usize + 1] = Value(Codes, r, 256);
                Ok(Value(Codes, r, 0))
            }
            DualGroup(a, 0) => {
                let (r, _) = self.get(a, Factor)?;
                Ok(Value(Gathered, r, 0))
            }
            // Both masked operations are in-place. A different register
            // can hold an equal copy of the gathered scale or code pair.
            // Require the reviewed source and income register to agree.
            Shuffle16(a, b) if a == d => {
                let (r, _) = self.get(a, Gathered)?;
                let (_, c) = self.get(b, ScaleIndex)?;
                Ok(Value(GroupScale, r, c))
            }
            ExpandGroup(a, side @ 0..=1) if a == d => {
                let (r, c) = self.get(a, Codes)?;
                Ok(Value(if side == 0 { Low } else { High }, r, c))
            }
            DualGroup(a, mask @ (0x50 | 0xfa)) | MergeOdd(a, mask @ (0x50 | 0xfa)) => {
                let merge = matches!(f, MergeOdd(..));
                let (r, c) = self.get(a, if merge { High } else { Low })?;
                let c = c + if mask == 0x50 { 0 } else { 128 };
                if merge {
                    require(self.get(d, Even)? == (r, c))?;
                }
                Ok(Value(if merge { Merged } else { Even }, r, c))
            }
            ByteToBf16(a) => {
                let (r, c) = self.get(a, Merged)?;
                Ok(Value(Converted, r, c))
            }
            Mul16(a, b) => {
                let (r, c) = self.get(a, Converted)?;
                require(self.get(b, GroupScale)? == (r, c))?;
                Ok(Value(Scaled, r, c))
            }
            ClipBf16(a) => {
                let (r, c) = self.get(a, Scaled)?;
                require(self.get(a + 1, Scaled)? == (r, c + 128))?;
                Ok(Value(Packed, r, c))
            }
            _ => Err(Error::Job),
        }
    }
}
