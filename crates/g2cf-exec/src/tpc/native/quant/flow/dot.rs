// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

impl Flow {
    pub(super) fn dot(&mut self, d: u8, f: Math) -> Result<Value> {
        let tag = |k| Value(k, 0, 0);
        match f {
            LaneId => Ok(tag(Id)),
            And32(a, m @ (7 | 8)) if self.regs[a as usize] == tag(Id) => {
                Ok(tag(if m == 7 { LowBits } else { Bit3 }))
            }
            Shl32(a, 2) if self.regs[a as usize] == tag(Bit3) => Ok(tag(Shift)),
            HighBit(a) if self.regs[a as usize] == tag(Shift) => Ok(tag(Enabled)),
            Xor32(a, m @ (1 | 2 | 4)) if self.regs[a as usize] == tag(LowBits) => {
                Ok(Value(Selector, 0, m.trailing_zeros()))
            }
            Or32(a, b) if self.regs[b as usize] == tag(Enabled) => {
                let (_, bit) = self.get(a, Selector)?;
                Ok(Value(Mask, 0, bit))
            }
            Zero => Ok(tag(Init)),
            DotAcc16(a, b) => {
                let (r, c) = self.get(a, Input)?;
                require(self.get(b, Factor)? == (0, c))?;
                for (i, kind) in [AccEven, AccOdd].into_iter().enumerate() {
                    let want = if c == 0 { tag(Init) } else { Value(kind, r, c) };
                    require(self.regs[d as usize + i] == want)?;
                }
                self.regs[d as usize + 1] = Value(AccOdd, r, c + 128);
                Ok(Value(AccEven, r, c + 128))
            }
            Add(a, b) if self.regs[a as usize].0 == AccOdd => {
                let (r, c) = self.get(a, AccOdd)?;
                require(c == self.plan.lanes && self.get(b, AccEven)? == (r, c))?;
                Ok(Value(Partial, r, 0))
            }
            Add(a, b) => {
                let (r, stage) = self.get(a, Partial)?;
                require(self.get(b, Peer)? == (r, stage))?;
                Ok(Value(Partial, r, stage + 1))
            }
            DualGroup(a, _) | Group(a) | Shuffle(a, _) => {
                let (r, stage) = self.get(a, Partial)?;
                match (stage, f) {
                    (0, DualGroup(_, 0xb1)) | (1, DualGroup(_, 0x4e)) | (2, Group(_)) => (),
                    (3..=5, Shuffle(_, b)) => require(self.get(b, Mask)? == (0, stage - 3))?,
                    _ => return Err(Error::Job),
                }
                Ok(Value(Peer, r, stage))
            }
            _ => Err(Error::Job),
        }
    }
}
