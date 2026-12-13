// SPDX-License-Identifier: MIT OR Apache-2.0
//! G2CF TPC indirect dispatch ABI shared with `g2cf-arc-tpc/tpc_abi.h`.
//! The host owns one HBM patch page and a separate tensor pool. Publish
//! complete contents before dispatch and retain both until all engines drain.

mod list;
mod typed;
use crate::{ProtoError, mme_indirect::is_valid_user_hbm_va, write_u32_le};
use core::mem::{offset_of, size_of};
pub use list::*;
pub use typed::*;

/// Byte offset in each TPC ARC's DCCM.
pub const CTRL_OFFSET: u32 = 0x3000;
pub const MAGIC: u32 = 0x3154_3247;
pub const ABI: u32 = 1;
pub const CAPS: u32 = 3;
pub const LOOP_CAPS: u32 = 15;
pub const STATE_BOOT: u32 = 1;
pub const STATE_READY: u32 = 2;
pub const STATE_FAULT: u32 = 3;
pub const PATCH_MAGIC: u32 = 0x3150_5447;
pub const MODE_PASSTHROUGH: u32 = 0;
pub const MODE_DYNAMIC: u32 = 1;
pub const POOL_BYTES: u32 = 32 << 20;
pub const TENSOR_BYTES: u32 = 12 << 20;
pub const ALIGNMENT: u32 = 128;
pub const MAX_ROWS: u32 = 2048;
/// Leave space in the same ARC region for the command pages and kernel.
pub const PATCH_PAGE_MIN: u32 = 0x5000_6000;
pub const PATCH_PAGE_MAX: u32 = 0x5ffb_0000;
/// The static copy descriptor used by passthrough fixes both tensor bases.
pub const PASSTHROUGH_SRC_OFF: u32 = 4096;
pub const PASSTHROUGH_DST_OFF: u32 = 16 << 20;

/// DCCM control block. Publish page and pool metadata before advancing
/// `seq`. The host must verify every engine's identity, state and `ack`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Ctrl {
    pub magic: u32,
    pub abi: u32,
    pub caps: u32,
    pub state: u32,
    pub fault: u32,
    pub arc: u32,
    pub rank: u32,
    pub heartbeat: u32,
    pub seq: u32,
    pub ack: u32,
    /// 4 KiB aligned ARC core address in ARC_REGION5_HBM1_GC_DATA.
    pub page: u32,
    pub pool_lo: u32,
    pub pool_hi: u32,
    pub pool_bytes: u32,
    pub dispatched: u32,
    pub patched: u32,
    pub ecr: u32,
    pub eret: u32,
    pub efa: u32,
    pub erstatus: u32,
    pub last_src_off: u32,
    pub last_dst_off: u32,
    pub last_rows: u32,
    pub last_generation: u32,
    pub reserved: [u32; 8],
}

/// The first 16 little-endian words of the HBM patch page.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Patch {
    pub magic: u32,
    pub generation: u32,
    pub mode: u32,
    pub src_off: u32,
    pub dst_off: u32,
    pub rows_per_tpc: u32,
    pub generation_end: u32,
    pub reserved: [u32; 9],
}

const _: () = {
    assert!(size_of::<Ctrl>() == 128);
    assert!(CTRL_OFFSET + size_of::<Ctrl>() as u32 <= crate::arc_engine::ENGINE_ARC_DCCM_SIZE);
    assert!(offset_of!(Ctrl, magic) == 0);
    assert!(offset_of!(Ctrl, abi) == 4);
    assert!(offset_of!(Ctrl, caps) == 8);
    assert!(offset_of!(Ctrl, state) == 12);
    assert!(offset_of!(Ctrl, fault) == 16);
    assert!(offset_of!(Ctrl, arc) == 20);
    assert!(offset_of!(Ctrl, rank) == 24);
    assert!(offset_of!(Ctrl, heartbeat) == 28);
    assert!(offset_of!(Ctrl, seq) == 32);
    assert!(offset_of!(Ctrl, ack) == 36);
    assert!(offset_of!(Ctrl, page) == 40);
    assert!(offset_of!(Ctrl, pool_lo) == 44);
    assert!(offset_of!(Ctrl, pool_hi) == 48);
    assert!(offset_of!(Ctrl, pool_bytes) == 52);
    assert!(offset_of!(Ctrl, dispatched) == 56);
    assert!(offset_of!(Ctrl, patched) == 60);
    assert!(offset_of!(Ctrl, ecr) == 64);
    assert!(offset_of!(Ctrl, eret) == 68);
    assert!(offset_of!(Ctrl, efa) == 72);
    assert!(offset_of!(Ctrl, erstatus) == 76);
    assert!(offset_of!(Ctrl, last_src_off) == 80);
    assert!(offset_of!(Ctrl, last_dst_off) == 84);
    assert!(offset_of!(Ctrl, last_rows) == 88);
    assert!(offset_of!(Ctrl, last_generation) == 92);
    assert!(offset_of!(Ctrl, reserved) == 96);
    assert!(size_of::<Patch>() == 64);
    assert!(offset_of!(Patch, magic) == 0);
    assert!(offset_of!(Patch, generation) == 4);
    assert!(offset_of!(Patch, mode) == 8);
    assert!(offset_of!(Patch, src_off) == 12);
    assert!(offset_of!(Patch, dst_off) == 16);
    assert!(offset_of!(Patch, rows_per_tpc) == 20);
    assert!(offset_of!(Patch, generation_end) == 24);
    assert!(offset_of!(Patch, reserved) == 28);
};

impl Ctrl {
    /// Check page and pool geometry. The caller must verify ownership and
    /// disjointness against the actual SCAL allocations.
    // TODO(rusty-bends-overhaul): The full page and pool fit their respective address spaces.
    pub fn validate_config(&self) -> Result<(), ProtoError> {
        if self.page & 0xfff != 0 || self.pool_lo & (ALIGNMENT - 1) != 0 {
            return Err(ProtoError::InvalidAlignment);
        }
        let base = (u64::from(self.pool_hi) << 32) | u64::from(self.pool_lo);
        if !(PATCH_PAGE_MIN..=PATCH_PAGE_MAX).contains(&self.page)
            || self.pool_bytes != POOL_BYTES
            || !is_valid_user_hbm_va(base)
            || !is_valid_user_hbm_va(base + u64::from(POOL_BYTES - 1))
            || self.reserved != [0; 8]
        {
            return Err(ProtoError::OutOfRange);
        }
        Ok(())
    }
}

impl Patch {
    /// Passthrough requires the original copy descriptor offsets and full
    /// height. Dynamic dispatch can select any valid tensor pair and height.
    pub fn new(
        generation: u32,
        mode: u32,
        src_off: u32,
        dst_off: u32,
        rows_per_tpc: u32,
    ) -> Result<Self, ProtoError> {
        let patch = Self {
            magic: PATCH_MAGIC,
            generation,
            mode,
            src_off,
            dst_off,
            rows_per_tpc,
            generation_end: generation,
            reserved: [0; 9],
        };
        patch.validate()?;
        Ok(patch)
    }

    // TODO(rusty-bends-overhaul): Matching generations cover two disjoint, complete tensor spans.
    pub fn validate(&self) -> Result<(), ProtoError> {
        if self.magic != PATCH_MAGIC {
            return Err(ProtoError::InvalidMagic {
                expected: PATCH_MAGIC,
                actual: self.magic,
            });
        }
        if !matches!(self.mode, MODE_PASSTHROUGH | MODE_DYNAMIC) {
            return Err(ProtoError::UnknownVariant(self.mode));
        }
        if (self.src_off | self.dst_off) & (ALIGNMENT - 1) != 0 {
            return Err(ProtoError::InvalidAlignment);
        }
        // TODO(rusty-bends-overhaul): Passthrough telemetry must describe the unpatched copy.
        if self.mode == MODE_PASSTHROUGH
            && (self.src_off, self.dst_off, self.rows_per_tpc)
                != (PASSTHROUGH_SRC_OFF, PASSTHROUGH_DST_OFF, MAX_ROWS)
        {
            return Err(ProtoError::OutOfRange);
        }
        if self.generation == 0
            || self.generation_end != self.generation
            || self.reserved != [0; 9]
            || !(1..=MAX_ROWS).contains(&self.rows_per_tpc)
            || self.src_off > POOL_BYTES - TENSOR_BYTES
            || self.dst_off > POOL_BYTES - TENSOR_BYTES
            || self.src_off.abs_diff(self.dst_off) < TENSOR_BYTES
        {
            return Err(ProtoError::OutOfRange);
        }
        Ok(())
    }

    /// Serialize a validated patch. Revalidate after editing public fields.
    pub fn encode(&self) -> [u8; 64] {
        let mut bytes = [0; 64];
        let fields = [
            self.magic,
            self.generation,
            self.mode,
            self.src_off,
            self.dst_off,
            self.rows_per_tpc,
            self.generation_end,
        ];
        for (i, word) in fields.into_iter().chain(self.reserved).enumerate() {
            write_u32_le(&mut bytes, i * 4, word);
        }
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoding_is_little_endian_with_matching_generation_and_zero_tail() {
        let p = Patch::new(0x1234_5678, MODE_DYNAMIC, 128, 16 << 20, 2048).unwrap();
        let bytes = p.encode();
        assert_eq!(
            &bytes[..28],
            &[
                0x47, 0x54, 0x50, 0x31, 0x78, 0x56, 0x34, 0x12, 1, 0, 0, 0, 128, 0, 0, 0, 0, 0, 0,
                1, 0, 8, 0, 0, 0x78, 0x56, 0x34, 0x12,
            ]
        );
        assert_eq!(bytes[28..], [0; 36]);
    }

    #[test]
    fn passthrough_is_only_the_original_copy_geometry() {
        assert!(Patch::new(1, MODE_PASSTHROUGH, 4096, 16 << 20, 2048).is_ok());
        for (src, dst, rows) in [
            (4096 + 128, 16 << 20, 2048),
            (4096, (16 << 20) + 128, 2048),
            (4096, 16 << 20, 2047),
            (16 << 20, 4096, 2048),
        ] {
            assert!(Patch::new(1, MODE_DYNAMIC, src, dst, rows).is_ok());
            assert_eq!(
                Patch::new(1, MODE_PASSTHROUGH, src, dst, rows),
                Err(ProtoError::OutOfRange)
            );
        }
    }

    #[test]
    fn both_modes_require_full_disjoint_spans_even_for_one_row() {
        let last = POOL_BYTES - TENSOR_BYTES;
        for (src, dst) in [(0, TENSOR_BYTES), (last, last - TENSOR_BYTES)] {
            assert!(Patch::new(u32::MAX, MODE_DYNAMIC, src, dst, 1).is_ok());
        }
        for mode in [MODE_PASSTHROUGH, MODE_DYNAMIC] {
            for (src, dst) in [
                (0, 0),
                (0, TENSOR_BYTES - ALIGNMENT),
                (last - TENSOR_BYTES + ALIGNMENT, last),
                (0, last + ALIGNMENT),
                (1, last),
                (0, last - 1),
                (0, u32::MAX - ALIGNMENT + 1),
            ] {
                assert!(Patch::new(1, mode, src, dst, 1).is_err());
                assert!(Patch::new(1, mode, dst, src, 1).is_err());
            }
            for rows in [0, MAX_ROWS + 1, u32::MAX] {
                assert!(Patch::new(1, mode, 0, last, rows).is_err());
            }
        }
    }

    #[test]
    fn rejects_invalid_modes_and_torn_or_reserved_words() {
        let make = |generation, mode| Patch::new(generation, mode, 0, TENSOR_BYTES, 1);
        assert_eq!(make(0, MODE_DYNAMIC), Err(ProtoError::OutOfRange));
        assert_eq!(
            Patch::new(0, MODE_PASSTHROUGH, 4096, 16 << 20, 2048),
            Err(ProtoError::OutOfRange)
        );
        assert_eq!(make(1, 2), Err(ProtoError::UnknownVariant(2)));
        let p = make(1, MODE_DYNAMIC).unwrap();
        assert!(Patch { magic: MAGIC, ..p }.validate().is_err());
        assert!(
            Patch {
                generation_end: 2,
                ..p
            }
            .validate()
            .is_err()
        );
        for i in 0..p.reserved.len() {
            let mut bad = p;
            bad.reserved[i] = 1;
            assert!(bad.validate().is_err());
        }
    }

    #[test]
    fn page_and_pool_have_independent_address_spaces() {
        let c = Ctrl {
            page: 0x5ffb_0000,
            pool_lo: 0xfe00_0000,
            pool_hi: 0x1001_60ff,
            pool_bytes: POOL_BYTES,
            ..Ctrl::default()
        };
        assert_eq!(c.validate_config(), Ok(()));
        assert_eq!(
            Ctrl {
                page: 0x5000_6000,
                ..c
            }
            .validate_config(),
            Ok(())
        );
        for bad in [
            Ctrl {
                page: 0x5000_6080,
                ..c
            },
            Ctrl {
                page: 0x5000_5000,
                ..c
            },
            Ctrl {
                page: 0x5ffb_1000,
                ..c
            },
            Ctrl {
                page: 0x6000_0000,
                ..c
            },
            Ctrl { pool_lo: 1, ..c },
            Ctrl {
                pool_lo: c.pool_lo + ALIGNMENT,
                ..c
            },
            Ctrl {
                pool_hi: u32::MAX,
                ..c
            },
            Ctrl {
                pool_bytes: POOL_BYTES - 1,
                ..c
            },
            Ctrl {
                reserved: [1; 8],
                ..c
            },
        ] {
            assert!(bad.validate_config().is_err());
        }
    }
}
