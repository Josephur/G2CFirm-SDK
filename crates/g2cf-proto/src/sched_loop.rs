// SPDX-License-Identifier: MIT OR Apache-2.0
//! V2 scheduler command. Each ticket releases one pass over a child ring.
use crate::ProtoError;
pub const CAP_STEP: u32 = 8;
pub const STAGE_OFFSET: usize = 8192;
pub const STAGE: u32 = 0x32475453;
pub fn stage(seq: u32) -> Result<[u32; 64], ProtoError> {
    if seq == 0 {
        return Err(ProtoError::OutOfRange);
    }
    let mut w = [0; 64];
    w[0] = STAGE;
    w[1] = seq;
    w[63] = seq;
    Ok(w)
}
pub const STEP: u32 = 0x32504f4c;
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct Step {
    pub limit: u32,
    pub head: u32,
    pub gate: u32,
    pub completion: u32,
    pub initial: u32,
    pub delta: u32,
    pub stop: u32,
    pub payload: u32,
    pub stride: u32,
    pub eos: u32,
}
impl Step {
    pub fn encode(self, seq: u32) -> Result<[u32; 64], ProtoError> {
        if seq == 0
            || !(1..=64).contains(&self.limit)
            || self.head >= 64
            || self.gate >= 32768
            || self.completion >= 32768
            || self.gate == self.completion
            || self.delta == 0
            || self.delta > 32767
            || self.initial > 32767
            || self.initial + self.limit * self.delta > 32767
            || self.stop > 4092
            || self.payload > 4092
            || self.stride > 4092
            || (self.stop | self.payload | self.stride) & 3 != 0
            || self.payload + self.stride * (self.limit - 1) > 4092
        {
            return Err(ProtoError::OutOfRange);
        }
        let mut w = [0; 64];
        w[..12].copy_from_slice(&[
            STEP,
            seq,
            self.limit,
            self.head,
            self.gate,
            self.completion,
            self.initial,
            self.delta,
            self.stop,
            self.payload,
            self.stride,
            self.eos,
        ]);
        w[63] = seq;
        Ok(w)
    }
}
pub const READ: u32 = 0x32445247;
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn staging() {
        assert!(stage(0).is_err());
        assert_eq!(stage(2).unwrap()[63], 2);
    }
    #[test]
    fn bounded_steps() {
        let s = Step {
            limit: 64,
            head: 63,
            gate: 1,
            completion: 2,
            delta: 1,
            stride: 4,
            ..Step::default()
        };
        let w = s.encode(7).unwrap();
        assert_eq!((w[0], w[4], w[63]), (STEP, 1, 7));
        assert_eq!(core::mem::size_of_val(&w), 256);
        assert_eq!(w[12..63], [0; 51]);
        for bad in [
            Step { gate: 2, ..s },
            Step {
                initial: 32704,
                ..s
            },
            Step { stride: 68, ..s },
            Step { stop: 1, ..s },
        ] {
            assert!(bad.encode(7).is_err());
        }
    }
}

mod mixed;
pub use mixed::*;
mod graph;
pub use graph::*;
mod program;
pub use program::*;
mod terminal;
pub use terminal::*;
