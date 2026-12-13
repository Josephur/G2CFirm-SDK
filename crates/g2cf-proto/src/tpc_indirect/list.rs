// SPDX-License-Identifier: MIT OR Apache-2.0
use crate::{ProtoError, window::Window};
pub const CAP_LIST: u32 = 4;
pub const CAP_SERIES: u32 = 8;
pub const MODE_SERIES: u32 = 3;
pub const MAX_REPEAT: u32 = 64;
pub const MODE_LIST: u32 = 2;
pub const LIST_MAGIC: u32 = 0x32505447;
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Tensor {
    pub base: u64,
    pub slot: u32,
    pub size: [u32; 5],
}
#[derive(Clone, Copy, Debug)]
pub struct PatchList<'a> {
    pub grid: [u32; 5],
    pub split: u32,
    pub completion: Option<u32>,
    pub ecb: u32,
    pub hbm: Window,
    pub sram: Window,
    pub code: Window,
    pub tensors: &'a [Tensor],
}
impl PatchList<'_> {
    /// Validate all address advances before encoding a mode-3 snapshot.
    /// Strides are in bytes indexed by tensor slot. Zero keeps a slot fixed.
    /// The owner must validate the actual kernel, scalar and grid contract
    /// and disjoint writable storage for every iteration.
    pub fn encode_series(
        self,
        seq: u32,
        repeat: u32,
        scalar: u32,
        strides: [u32; 16],
    ) -> Result<[u32; 174], ProtoError> {
        let list = self.encode(seq)?;
        let err = ProtoError::OutOfRange;
        if !(1..=MAX_REPEAT).contains(&repeat) || self.completion.is_none() {
            return Err(err);
        }
        for (slot, &stride) in strides.iter().enumerate() {
            if stride == 0 {
                continue;
            }
            let t = self
                .tensors
                .iter()
                .find(|t| t.slot as usize == slot)
                .ok_or(err)?;
            let n = t
                .size
                .into_iter()
                .try_fold(2u32, u32::checked_mul)
                .ok_or(err)?;
            let len = stride
                .checked_mul(repeat - 1)
                .and_then(|x| x.checked_add(n))
                .ok_or(err)?;
            if stride < n
                || ![self.hbm, self.sram]
                    .iter()
                    .any(|w| w.contains(t.base, len) && stride.is_multiple_of(w.alignment))
                || (t.base < self.code.base + 65536 && self.code.base < t.base + u64::from(len))
            {
                return Err(err);
            }
        }
        let mut w = [0u32; 174];
        w[..154].copy_from_slice(&list);
        w[2] = MODE_SERIES;
        w[154] = repeat;
        w[155] = scalar;
        w[156..172].copy_from_slice(&strides);
        w[172] = seq;
        Ok(w)
    }

    pub fn encode(self, seq: u32) -> Result<[u32; 154], ProtoError> {
        let err = ProtoError::OutOfRange;
        if seq == 0
            || self.tensors.is_empty()
            || self.tensors.len() > 16
            || self.split >= 5
            || self.grid.contains(&0)
            || self.grid[self.split as usize] > u32::MAX / 24
            || self.completion.is_some_and(|id| id >= 32768)
            || self.ecb & 0xf00000ff != 0x50000000
            || self.ecb > 0x5ffffe00
            || (self.hbm != Window::default() && !self.hbm.valid(0))
            || (self.sram != Window::default() && !self.sram.valid(1))
            || !self.code.valid(0)
            || self.code.bytes != 65536
            || !self.code.base.is_multiple_of(65536)
        {
            return Err(err);
        }
        let mut w = [0; 154];
        w[..4].copy_from_slice(&[LIST_MAGIC, seq, MODE_LIST, self.tensors.len() as u32]);
        w[4..9].copy_from_slice(&self.grid);
        w[9] = self.split;
        w[10] = self.ecb;
        w[11] = self.completion.map_or(0, |id| id + 1);
        w[12..16].copy_from_slice(&self.hbm.words());
        w[16..20].copy_from_slice(&self.sram.words());
        w[20..24].copy_from_slice(&self.code.words());
        let mut seen = 0;
        for (i, t) in self.tensors.iter().enumerate() {
            let slot = &mut w[24 + i * 8..32 + i * 8];
            let n = t
                .size
                .into_iter()
                .try_fold(2u32, u32::checked_mul)
                .ok_or(err)?;
            if t.slot >= 16
                || seen & (1 << t.slot) != 0
                || (!self.hbm.contains(t.base, n) && !self.sram.contains(t.base, n))
                || (t.base < self.code.base + 65536 && self.code.base < t.base + u64::from(n))
            {
                return Err(err);
            }
            seen |= 1 << t.slot;
            slot[..3].copy_from_slice(&[t.base as u32, (t.base >> 32) as u32, t.slot]);
            slot[3..].copy_from_slice(&t.size);
        }
        w[152] = seq;
        Ok(w)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wire_and_bounds() {
        assert_eq!(core::mem::size_of::<Tensor>(), 32);
        assert_eq!(core::mem::offset_of!(Tensor, size), 12);
        let base = 0x1001_6000_5000_0000;
        let t = Tensor {
            base,
            slot: 15,
            size: [128, 3, 2, 1, 1],
        };
        let hbm = Window {
            base,
            bytes: 1536,
            alignment: 128,
        };
        let l = PatchList {
            grid: [1, 2, 3, 4, 5],
            split: 4,
            completion: None,
            ecb: 0x50100000,
            hbm,
            sram: Window::default(),
            code: Window {
                base: base + 65536,
                bytes: 65536,
                ..hbm
            },
            tensors: &[t],
        };
        let w = l.encode(3).unwrap();
        assert_eq!((w.len() * 4, w[26], w[152]), (616, 15, 3));
        for bad in [
            Tensor { slot: 16, ..t },
            Tensor {
                base: base + 128,
                ..t
            },
            Tensor {
                size: [u32::MAX; 5],
                ..t
            },
        ] {
            assert!(
                PatchList {
                    tensors: &[bad],
                    ..l
                }
                .encode(3)
                .is_err()
            );
        }
        assert!(
            PatchList {
                tensors: &[t, t],
                ..l
            }
            .encode(3)
            .is_err()
        );
        assert!(
            PatchList {
                grid: [u32::MAX; 5],
                ..l
            }
            .encode(3)
            .is_err()
        );
    }

    #[test]
    fn strided_series_pins_both_ends_and_every_slot() {
        let base = 0x1001_6000_ffff_ff80;
        let t = Tensor {
            base,
            slot: 15,
            size: [128, 1, 1, 1, 1],
        };
        let list = PatchList {
            grid: [1; 5],
            split: 1,
            completion: Some(2),
            ecb: 0x5000_1000,
            hbm: Window {
                base,
                bytes: 16384,
                alignment: 128,
            },
            sram: Window::default(),
            code: Window {
                base: 0x1001_6000_5000_0000,
                bytes: 65536,
                alignment: 65536,
            },
            tensors: &[t],
        };
        let mut strides = [0; 16];
        strides[15] = 256;
        let w = list.encode_series(4, 64, 0x3f80, strides).unwrap();
        assert_eq!(&w[..4], &[LIST_MAGIC, 4, 3, 1]);
        assert_eq!(w[11], 3);
        assert_eq!(&w[152..156], &[4, 0, 64, 0x3f80]);
        assert_eq!(&w[171..], &[256, 4, 0]);
        for bad in [0, 65, u32::MAX] {
            assert!(list.encode_series(4, bad, 0, strides).is_err());
        }
        assert!(
            PatchList {
                completion: None,
                ..list
            }
            .encode_series(4, 1, 0, strides)
            .is_err()
        );
        for stride in [128, 257, 384, u32::MAX - 127] {
            strides[15] = stride;
            assert!(list.encode_series(4, 64, 0, strides).is_err());
        }
        strides[15] = 0;
        assert!(list.encode_series(4, 64, 0, strides).is_ok());
        strides[0] = 256;
        assert!(list.encode_series(4, 64, 0, strides).is_err());
    }
}
