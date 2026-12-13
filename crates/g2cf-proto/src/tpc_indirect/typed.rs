// SPDX-License-Identifier: MIT OR Apache-2.0
//! Mode 4 typed TPC snapshots. Sizes and intratensor strides are in elements.
//! The owner authenticates the kernel and proves the actual access and grid
//! contract separately. Each work descriptor must drain before the next.
use super::{LIST_MAGIC, MAX_REPEAT};
use crate::{ProtoError, window::Window};

pub const TYPED_CAPS: u32 = 31;
pub const CAP_TYPED: u32 = 16;
pub const MODE_TYPED: u32 = 4;
pub const TYPED_BYTES: usize = 4096;
pub const SCALARS: usize = 32;
pub const SCALAR_WORDS: usize = 736;
pub const TYPED_WORDS: usize = TYPED_BYTES / 4;
const SLOT_BASE: usize = 24;
const META: usize = SLOT_BASE + 16 * 16;
const TABLE: usize = META + 7;
const _: () = assert!(TABLE + SCALAR_WORDS + 1 == TYPED_WORDS);

/// Tensor format codes from the Gaudi 2 TPC descriptor generator (Tier B).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Element {
    I8 = 0,
    I16 = 1,
    I32 = 2,
    U8 = 3,
    U16 = 4,
    U32 = 5,
    Bf16 = 6,
    F32 = 7,
    F16 = 8,
    Fp8_152 = 9,
    Fp8_143 = 10,
}

impl Element {
    /// Storage width of one element, in bytes.
    pub const fn bytes(self) -> u64 {
        match self {
            Self::I8 | Self::U8 | Self::Fp8_152 | Self::Fp8_143 => 1,
            Self::I16 | Self::U16 | Self::Bf16 | Self::F16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Access {
    Read = 0,
    Write = 1,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum Refresh {
    /// Prefetch code and write the full descriptor on every dispatch.
    #[default]
    Full = 0,
    /// After the first dispatch, update changed pointers and SRFs only.
    /// The same exclusive owner must retain all immutable code and registers.
    Resident = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct TypedTensor {
    pub base: u64,
    pub slot: u32,
    pub element: Element,
    pub size: [u32; 5],
    pub stride: [u32; 5],
    /// Byte advance per dispatch. Zero selects the same storage each time.
    pub step: u32,
    pub access: Access,
}

const _: () = {
    assert!(core::mem::size_of::<TypedTensor>() == 64);
    assert!(core::mem::offset_of!(TypedTensor, element) == 12);
    assert!(core::mem::offset_of!(TypedTensor, size) == 16);
    assert!(core::mem::offset_of!(TypedTensor, stride) == 36);
    assert!(core::mem::offset_of!(TypedTensor, step) == 56);
    assert!(core::mem::offset_of!(TypedTensor, access) == 60);
};

impl TypedTensor {
    /// Bounding span in bytes over all dispatches. Includes interior
    /// pitch and step holes and excludes a trailing gap after the last row.
    pub fn extent(self, repeat: u32) -> Result<u32, ProtoError> {
        let err = ProtoError::OutOfRange;
        if self.slot >= 16 || self.stride[0] != 1 || !(1..=MAX_REPEAT).contains(&repeat) {
            return Err(err);
        }
        let mut length = 1;
        for (axis, (d, step)) in self.size.into_iter().zip(self.stride).enumerate() {
            if d == 0
                || d > i32::MAX as u32
                || step > i32::MAX as u32
                || (d == 1 && axis != 0 && step != 0)
                || (d > 1 && step < length)
            {
                return Err(err);
            }
            length = (d - 1)
                .checked_mul(step)
                .and_then(|n| n.checked_add(length))
                .filter(|&n| n <= i32::MAX as u32)
                .ok_or(err)?;
        }
        let bytes = length.checked_mul(self.element.bytes() as u32).ok_or(err)?;
        if self.step != 0 && self.step < bytes {
            return Err(err);
        }
        (repeat - 1)
            .checked_mul(self.step)
            .and_then(|n| n.checked_add(bytes))
            .ok_or(err)
    }
}

/// Scalar register values, in SRF order. Zero arguments use `Fixed(&[])`.
#[derive(Clone, Copy, Debug)]
pub enum Scalars<'a> {
    Fixed(&'a [u32]),
    /// Exactly `repeat * width` words, up to 736 in the immutable page.
    PerDispatch {
        width: u32,
        words: &'a [u32],
    },
}

/// Compile a single page for all 24 compute TPCs. Slot numbers identify
/// the kernel operands and are independent of list order. HBM and SRAM
/// windows include only owned data. A missing window is all zero.
#[derive(Clone, Copy, Debug)]
pub struct TypedList<'a> {
    /// Number of points per rank. Rank `r` starts at `r * grid[split]`.
    pub grid: [u32; 5],
    pub split: u32,
    pub ecb: u32,
    /// None uses stock compute1. Some selects the owner's private global
    /// short SOB for the exclusive mixed scheduler.
    pub completion: Option<u32>,
    pub hbm: Window,
    pub sram: Window,
    pub code: Window,
    pub tensors: &'a [TypedTensor],
    pub repeat: u32,
    pub scalars: Scalars<'a>,
    pub refresh: Refresh,
}

impl TypedList<'_> {
    pub fn encode(self, seq: u32) -> Result<[u32; TYPED_WORDS], ProtoError> {
        let err = ProtoError::OutOfRange;
        if seq == 0
            || !(1..=16).contains(&self.tensors.len())
            || !(1..=MAX_REPEAT).contains(&self.repeat)
            || self.split >= 5
            || self.grid.iter().any(|&n| n == 0 || n > i32::MAX as u32)
            || self.grid[self.split as usize] > i32::MAX as u32 / 24
            || self.ecb & 0xf000_00ff != 0x5000_0000
            || self.ecb > 0x5fff_fe00
            || self.completion.is_some_and(|id| id >= 32768)
            || (self.hbm != Window::default() && !self.hbm.valid(0))
            || (self.sram != Window::default() && !self.sram.valid(1))
            || !self.code.valid(0)
            || self.code.bytes != 65536
            || !self.code.base.is_multiple_of(65536)
        {
            return Err(err);
        }
        let (count, stride, values) = match self.scalars {
            Scalars::Fixed(v) if v.len() <= SCALARS => (v.len() as u32, 0, v),
            Scalars::PerDispatch { width, words }
                if (1..=SCALARS as u32).contains(&width)
                    && words.len() == (width * self.repeat) as usize
                    && words.len() <= SCALAR_WORDS =>
            {
                (width, width, words)
            }
            _ => return Err(err),
        };

        let mut w = [0; TYPED_WORDS];
        w[..4].copy_from_slice(&[LIST_MAGIC, seq, MODE_TYPED, self.tensors.len() as u32]);
        w[4..9].copy_from_slice(&self.grid);
        w[9..12].copy_from_slice(&[self.split, self.ecb, self.completion.map_or(0, |id| id + 1)]);
        w[12..16].copy_from_slice(&self.hbm.words());
        w[16..20].copy_from_slice(&self.sram.words());
        w[20..24].copy_from_slice(&self.code.words());
        let mut ends = [0u64; 16];
        let mut seen = 0;
        for (i, &v) in self.tensors.iter().enumerate() {
            let bytes = v.extent(self.repeat)?;
            let end = v.base.checked_add(u64::from(bytes)).ok_or(err)?;
            if seen & (1 << v.slot) != 0
                || ![self.hbm, self.sram]
                    .iter()
                    .any(|p| p.contains(v.base, bytes) && v.step.is_multiple_of(p.alignment))
                || (v.base < self.code.base + 65536 && self.code.base < end)
                || self.tensors[..i]
                    .iter()
                    .zip(ends)
                    .any(|(other, other_end)| {
                        (v.access == Access::Write || other.access == Access::Write)
                            && v.base < other_end
                            && other.base < end
                    })
            {
                return Err(err);
            }
            seen |= 1 << v.slot;
            ends[i] = end;
            let at = SLOT_BASE + 16 * i;
            w[at..at + 4].copy_from_slice(&[
                v.base as u32,
                (v.base >> 32) as u32,
                v.slot,
                v.element as u32,
            ]);
            w[at + 4..at + 9].copy_from_slice(&v.size);
            w[at + 9..at + 14].copy_from_slice(&v.stride);
            w[at + 14..at + 16].copy_from_slice(&[v.step, v.access as u32]);
        }
        w[META..META + 4].copy_from_slice(&[self.repeat, count, stride, self.refresh as u32]);
        w[TABLE..TABLE + values.len()].copy_from_slice(values);
        w[TYPED_WORDS - 1] = seq;
        Ok(w)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const H: u64 = 0x1001_6000_ffff_ff80;
    const S: u64 = crate::mem_map::SRAM_BASE_ADDR;
    const DATA: TypedTensor = TypedTensor {
        base: H,
        slot: 15,
        element: Element::U32,
        size: [64, 24, 1, 1, 1],
        stride: [1, 96, 0, 0, 0],
        step: 9216,
        access: Access::Read,
    };
    fn plan(tensors: &[TypedTensor]) -> TypedList<'_> {
        TypedList {
            grid: [1; 5],
            split: 1,
            ecb: 0x5000_0900,
            completion: None,
            hbm: Window {
                base: H,
                bytes: 9216 * 64 - 128,
                alignment: 128,
            },
            sram: Window {
                base: S,
                bytes: 9216 * 64 - 128,
                alignment: 128,
            },
            code: Window {
                base: 0x1001_6000_5001_0000,
                bytes: 65536,
                alignment: 65536,
            },
            tensors,
            repeat: 64,
            scalars: Scalars::Fixed(&[]),
            refresh: Refresh::Resident,
        }
    }

    #[test]
    fn every_type_matches_explicit_byte_footprints() {
        use Element::*;
        for (element, bytes) in [
            (I8, 1),
            (U8, 1),
            (Fp8_143, 1),
            (Fp8_152, 1),
            (Bf16, 2),
            (F16, 2),
            (I16, 2),
            (U16, 2),
            (I32, 4),
            (U32, 4),
            (F32, 4),
        ] {
            let v = TypedTensor { element, ..DATA };
            for n in 1..=64 {
                let want = (n - 1) * 9216 + (23 * 96 + 64) * bytes;
                assert_eq!(v.extent(n), Ok(want));
                let tensors = [v];
                let mut p = plan(&tensors);
                p.repeat = n;
                p.hbm.bytes = want;
                let w = p.encode(1).unwrap();
                assert_eq!(w[27], element as u32);
                p.hbm.bytes -= 1;
                assert!(p.encode(1).is_err());
            }
        }
    }

    #[test]
    fn typed_page_layout_and_full_scalar_table() {
        let tensors = [
            DATA,
            TypedTensor {
                base: S,
                slot: 0,
                access: Access::Write,
                ..DATA
            },
        ];
        let mut p = plan(&tensors);
        let values = core::array::from_fn::<_, 736, _>(|i| i as u32 * 17);
        p.repeat = 23;
        p.scalars = Scalars::PerDispatch {
            width: 32,
            words: &values,
        };
        p.completion = Some(32767);
        let w = p.encode(42).unwrap();
        assert_eq!(
            &w[..12],
            &[LIST_MAGIC, 42, 4, 2, 1, 1, 1, 1, 1, 1, 0x5000_0900, 32768]
        );
        assert_eq!(
            &w[24..40],
            &[
                0xffff_ff80,
                0x1001_6000,
                15,
                5,
                64,
                24,
                1,
                1,
                1,
                1,
                96,
                0,
                0,
                0,
                9216,
                0
            ]
        );
        assert_eq!(w[55], 1);
        assert_eq!(&w[56..280], &[0; 224]);
        assert_eq!(&w[280..287], &[23, 32, 32, 1, 0, 0, 0]);
        assert_eq!(w[287..1023], values);
        assert_eq!(w[1023], 42);
        p.scalars = Scalars::Fixed(&values[..32]);
        p.repeat = 64;
        let w = p.encode(43).unwrap();
        assert_eq!(w[282], 0);
        assert_eq!(&w[287..319], &values[..32]);
        assert!(w[319..1023].iter().all(|&n| n == 0));
        for bad in [
            Scalars::Fixed(&values[..33]),
            Scalars::PerDispatch {
                width: 0,
                words: &[],
            },
            Scalars::PerDispatch {
                width: 12,
                words: &[0; 768],
            },
            Scalars::PerDispatch {
                width: 1,
                words: &[0; 63],
            },
        ] {
            p.scalars = bad;
            assert!(p.encode(5).is_err());
        }
    }

    #[test]
    fn typed_fail_closed() {
        let p = plan(&[DATA]);
        assert!(p.encode(0).is_err());
        for bad in [
            TypedList { repeat: 0, ..p },
            TypedList { repeat: 65, ..p },
            TypedList { grid: [0; 5], ..p },
            TypedList {
                grid: [1, i32::MAX as u32 / 24 + 1, 1, 1, 1],
                ..p
            },
            TypedList { split: 5, ..p },
            TypedList {
                ecb: 0x5000_0940,
                ..p
            },
            TypedList {
                completion: Some(32768),
                ..p
            },
            TypedList { tensors: &[], ..p },
            TypedList {
                code: Window {
                    base: 0x1001_6001_0000_0000,
                    ..p.code
                },
                ..p
            },
        ] {
            assert!(bad.encode(3).is_err());
        }
        for bad in [
            TypedTensor {
                base: H + 1,
                ..DATA
            },
            TypedTensor {
                base: u64::MAX - 127,
                ..DATA
            },
            TypedTensor { slot: 16, ..DATA },
            TypedTensor {
                size: [0; 5],
                ..DATA
            },
            TypedTensor {
                size: [1 << 30, 1, 1, 1, 1],
                stride: [1, 0, 0, 0, 0],
                step: 0,
                ..DATA
            },
            TypedTensor {
                stride: [2, 96, 0, 0, 0],
                ..DATA
            },
            TypedTensor {
                stride: [1, 63, 0, 0, 0],
                ..DATA
            },
            TypedTensor {
                stride: [1, 96, 1, 0, 0],
                ..DATA
            },
            TypedTensor {
                stride: [1, u32::MAX, 0, 0, 0],
                ..DATA
            },
            TypedTensor { step: 8960, ..DATA },
            TypedTensor { step: 9090, ..DATA },
            TypedTensor {
                step: u32::MAX - 127,
                ..DATA
            },
        ] {
            assert!(plan(&[bad]).encode(1).is_err(), "{bad:?}");
        }
        let alias = TypedTensor {
            slot: 1,
            step: 0,
            base: H + 9216,
            ..DATA
        };
        assert!(plan(&[DATA, alias]).encode(1).is_ok());
        assert!(
            plan(&[
                DATA,
                TypedTensor {
                    access: Access::Write,
                    ..alias
                }
            ])
            .encode(1)
            .is_err()
        );
        assert!(plan(&[DATA, DATA]).encode(1).is_err());
    }
}
