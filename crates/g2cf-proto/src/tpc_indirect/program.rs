// SPDX-License-Identifier: MIT OR Apache-2.0
//! Mode 5 multi-kernel TPC program snapshots (`TPC_CAP_PROGRAM`).
//!
//! One 4 KiB page describes 1–8 distinct authenticated kernels, 1–24 typed
//! views, 1–64 sequential (or cyclic) dispatches, optional H6 lookup table
//! bases, per-kernel `KERNEL_CONFIG.small_vlm`, partial/uneven 5D grids
//! (1–24 active boxes), and partial-store HBM descriptor validation.
use super::{Access, LIST_MAGIC, Refresh, SCALARS, TYPED_WORDS, TypedTensor};
use crate::{ProtoError, window::Window};

pub const CAP_PROGRAM: u32 = 32;
pub const PROGRAM_CAPS: u32 = 63;
pub const MODE_PROGRAM: u32 = 5;
pub const PROG_MAX_KERNELS: usize = 8;
pub const PROG_MAX_VIEWS: usize = 24;
pub const PROG_MAX_DISPATCHES: usize = 64;
pub const PROG_SCALAR_WORDS: usize = 339;
pub const PROG_FLAG_H6: u32 = 1;
pub const PROG_FLAG_CYCLIC: u32 = 2;
pub const KERNEL_SMALL_VLM: u8 = 1;
pub const KERNEL_NEEDS_H6: u8 = 2;
pub const KERNEL_PARTIAL_STORE: u8 = 4;
pub const DISP_FORCE_FULL: u8 = 1;
pub const H6_BYTES: u64 = 819_200;

const KERNEL_BASE: usize = 112 / 4;
const VIEW_BASE: usize = 688 / 4;
const DISPATCH_BASE: usize = 2224 / 4;
const SCALAR_BASE: usize = 2736 / 4;

const _: () = {
    assert!(KERNEL_BASE == 28);
    assert!(KERNEL_BASE + PROG_MAX_KERNELS * 18 == VIEW_BASE);
    assert!(VIEW_BASE + PROG_MAX_VIEWS * 16 == DISPATCH_BASE);
    assert!(DISPATCH_BASE + PROG_MAX_DISPATCHES * 2 == SCALAR_BASE);
    assert!(SCALAR_BASE + PROG_SCALAR_WORDS + 1 == TYPED_WORDS);
};

/// Compute the bounding byte extent for `steps` dispatches (`1..=65536`).
pub fn extent_steps(tensor: TypedTensor, steps: u32) -> Result<u32, ProtoError> {
    let err = ProtoError::OutOfRange;
    if tensor.slot >= 16 || tensor.stride[0] != 1 || !(1..=65536).contains(&steps) {
        return Err(err);
    }
    let mut length = 1u32;
    for (axis, (d, step)) in tensor.size.into_iter().zip(tensor.stride).enumerate() {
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
    let bytes = length
        .checked_mul(tensor.element.bytes() as u32)
        .ok_or(err)?;
    if tensor.step != 0 && steps > 1 {
        if tensor.step < bytes {
            return Err(err);
        }
        (steps - 1)
            .checked_mul(tensor.step)
            .and_then(|n| n.checked_add(bytes))
            .ok_or(err)
    } else {
        Ok(bytes)
    }
}

/// One kernel definition in a Mode 5 program page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgramKernel {
    /// 64 KiB-aligned HBM VA of the 64 KiB instruction window.
    pub code_base: u64,
    /// 5D index-space origin.
    pub base: [u32; 5],
    /// 5D full logical grid size.
    pub grid: [u32; 5],
    /// 5D per-rank box size (uneven last box is automatically clipped).
    pub box_size: [u32; 5],
    /// Starting index in `ProgramList::views`.
    pub first_view: u8,
    /// Number of tensor views (`1..=16`).
    pub view_count: u8,
    /// Number of scalar registers (`0..=32`).
    pub scalar_count: u8,
    /// Bitmask of `KERNEL_SMALL_VLM`, `KERNEL_NEEDS_H6`, `KERNEL_PARTIAL_STORE`.
    pub flags: u8,
}

impl ProgramKernel {
    /// Return the total number of active TPC ranks (`1..=24`) and per-axis box counts.
    pub fn boxes(&self) -> Result<(u32, [u32; 5]), ProtoError> {
        let mut total = 1u32;
        let mut counts = [0u32; 5];
        for d in 0..5 {
            let (base, grid, bsz) = (self.base[d], self.grid[d], self.box_size[d]);
            if bsz == 0 || bsz > grid || grid > i32::MAX as u32 || base > i32::MAX as u32 {
                return Err(ProtoError::OutOfRange);
            }
            let b = grid.div_ceil(bsz);
            if b > 24 {
                return Err(ProtoError::OutOfRange);
            }
            let covered = b.checked_mul(bsz).ok_or(ProtoError::OutOfRange)?;
            if u64::from(base) + u64::from(covered) > i32::MAX as u64 {
                return Err(ProtoError::OutOfRange);
            }
            total = total
                .checked_mul(b)
                .filter(|&n| n <= 24)
                .ok_or(ProtoError::OutOfRange)?;
            counts[d] = b;
        }
        Ok((total, counts))
    }
}

/// One sequential dispatch entry in a Mode 5 program page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgramDispatch {
    pub kernel_idx: u8,
    pub flags: u8,
    /// Multiplier for `TypedTensor::step` on this kernel's views.
    pub step_index: u16,
    /// Starting word offset in `ProgramList::scalars` (must be 0 when `scalar_count == 0`).
    pub scalar_off: u16,
}

/// Complete Mode 5 multi-kernel TPC program page.
#[derive(Clone, Copy, Debug)]
pub struct ProgramList<'a> {
    pub ecb: u32,
    pub completion: Option<u32>,
    pub hbm: Window,
    pub sram: Window,
    /// Optional 4 KiB-aligned HBM VA of the 819,200-byte H6 coefficients table.
    pub h6_base: Option<u64>,
    /// Wrap `series_index` back to 0 after `dispatches.len()` when true.
    pub cyclic: bool,
    pub refresh: Refresh,
    pub kernels: &'a [ProgramKernel],
    pub views: &'a [TypedTensor],
    pub dispatches: &'a [ProgramDispatch],
    pub scalars: &'a [u32],
}

fn valid_h6(base: u64) -> bool {
    base & 4095 == 0
        && base >= 0x1001_6000_0000_0000
        && base
            .checked_add(H6_BYTES)
            .is_some_and(|end| end <= 0x1001_6100_0000_0000)
}

fn valid_code(base: u64) -> bool {
    base & 65535 == 0
        && base >= 0x1001_6000_0000_0000
        && base
            .checked_add(65536)
            .is_some_and(|end| end <= 0x1001_6100_0000_0000)
}

impl ProgramList<'_> {
    pub fn encode(self, seq: u32) -> Result<[u32; TYPED_WORDS], ProtoError> {
        let err = ProtoError::OutOfRange;
        if seq == 0
            || !(1..=PROG_MAX_KERNELS).contains(&self.kernels.len())
            || !(1..=PROG_MAX_VIEWS).contains(&self.views.len())
            || !(1..=PROG_MAX_DISPATCHES).contains(&self.dispatches.len())
            || self.scalars.len() > PROG_SCALAR_WORDS
            || self.ecb & 0xf000_00ff != 0x5000_0000
            || self.ecb > 0x5fff_fe00
            || self.completion.is_some_and(|id| id >= 32768)
            || (self.hbm != Window::default() && !self.hbm.valid(0))
            || (self.sram != Window::default() && !self.sram.valid(1))
        {
            return Err(err);
        }
        let mut flags = 0u32;
        if let Some(h6) = self.h6_base {
            if !valid_h6(h6) {
                return Err(err);
            }
            flags |= PROG_FLAG_H6;
        }
        if self.cyclic {
            flags |= PROG_FLAG_CYCLIC;
        }

        let mut max_step = [0u32; PROG_MAX_KERNELS];
        for &d in self.dispatches {
            let k_idx = usize::from(d.kernel_idx);
            if k_idx >= self.kernels.len() || d.flags & !DISP_FORCE_FULL != 0 {
                return Err(err);
            }
            if u32::from(d.step_index) > max_step[k_idx] {
                max_step[k_idx] = u32::from(d.step_index);
            }
        }

        let mut view_cursor = 0usize;
        for k in self.kernels {
            if !valid_code(k.code_base)
                || k.flags & !(KERNEL_SMALL_VLM | KERNEL_NEEDS_H6 | KERNEL_PARTIAL_STORE) != 0
                || !(1..=16).contains(&k.view_count)
                || usize::from(k.scalar_count) > SCALARS
                || usize::from(k.first_view) != view_cursor
                || view_cursor + usize::from(k.view_count) > self.views.len()
            {
                return Err(err);
            }
            if k.flags & KERNEL_NEEDS_H6 != 0
                && (self.h6_base.is_none() || k.flags & KERNEL_SMALL_VLM == 0)
            {
                return Err(err);
            }
            if self
                .h6_base
                .is_some_and(|h6| k.code_base < h6 + H6_BYTES && h6 < k.code_base + 65536)
            {
                return Err(err);
            }
            let (total_boxes, _) = k.boxes()?;
            if k.flags & KERNEL_PARTIAL_STORE != 0
                && (total_boxes != 1
                    || k.base != [0; 5]
                    || k.grid != [1; 5]
                    || k.box_size != [1; 5])
            {
                return Err(err);
            }
            view_cursor += usize::from(k.view_count);
        }
        if view_cursor != self.views.len() {
            return Err(err);
        }

        for &d in self.dispatches {
            let sc = usize::from(self.kernels[usize::from(d.kernel_idx)].scalar_count);
            if sc == 0 {
                if d.scalar_off != 0 {
                    return Err(err);
                }
            } else if usize::from(d.scalar_off) + sc > self.scalars.len() {
                return Err(err);
            }
        }

        for (k_idx, k) in self.kernels.iter().enumerate() {
            let mut seen = 0u32;
            let mut ends = [0u64; 16];
            let first = usize::from(k.first_view);
            let count = usize::from(k.view_count);
            let steps = max_step[k_idx] + 1;
            for j in 0..count {
                let v = self.views[first + j];
                let bytes = extent_steps(v, steps)?;
                let end = v.base.checked_add(u64::from(bytes)).ok_or(err)?;
                if seen & (1 << v.slot) != 0 {
                    return Err(err);
                }
                seen |= 1 << v.slot;
                let in_hbm = self.hbm.contains(v.base, bytes);
                let win = if in_hbm { self.hbm } else { self.sram };
                if !win.contains(v.base, bytes) || !v.step.is_multiple_of(win.alignment) {
                    return Err(err);
                }
                if k.flags & KERNEL_PARTIAL_STORE != 0 && v.access == Access::Write && !in_hbm {
                    return Err(err);
                }
                if self
                    .h6_base
                    .is_some_and(|h6| v.base < h6 + H6_BYTES && h6 < end)
                {
                    return Err(err);
                }
                if self
                    .kernels
                    .iter()
                    .any(|other| v.base < other.code_base + 65536 && other.code_base < end)
                {
                    return Err(err);
                }
                for prev in 0..j {
                    let other = self.views[first + prev];
                    if (v.access == Access::Write || other.access == Access::Write)
                        && v.base < ends[prev]
                        && other.base < end
                    {
                        return Err(err);
                    }
                }
                ends[j] = end;
            }
        }

        let mut w = [0u32; TYPED_WORDS];
        let h6 = self.h6_base.unwrap_or(0);
        w[..12].copy_from_slice(&[
            LIST_MAGIC,
            seq,
            MODE_PROGRAM,
            self.kernels.len() as u32,
            self.views.len() as u32,
            self.dispatches.len() as u32,
            self.scalars.len() as u32,
            flags,
            self.refresh as u32,
            0,
            self.ecb,
            self.completion.map_or(0, |id| id + 1),
        ]);
        w[12..16].copy_from_slice(&self.hbm.words());
        w[16..20].copy_from_slice(&self.sram.words());
        w[20] = h6 as u32;
        w[21] = (h6 >> 32) as u32;

        for (i, k) in self.kernels.iter().enumerate() {
            let at = KERNEL_BASE + 18 * i;
            w[at] = k.code_base as u32;
            w[at + 1] = (k.code_base >> 32) as u32;
            w[at + 2..at + 7].copy_from_slice(&k.base);
            w[at + 7..at + 12].copy_from_slice(&k.grid);
            w[at + 12..at + 17].copy_from_slice(&k.box_size);
            w[at + 17] = u32::from_le_bytes([k.first_view, k.view_count, k.scalar_count, k.flags]);
        }

        for (i, v) in self.views.iter().enumerate() {
            let at = VIEW_BASE + 16 * i;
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

        for (i, d) in self.dispatches.iter().enumerate() {
            let at = DISPATCH_BASE + 2 * i;
            w[at] = u32::from(d.kernel_idx)
                | (u32::from(d.flags) << 8)
                | (u32::from(d.step_index) << 16);
            w[at + 1] = u32::from(d.scalar_off);
        }

        w[SCALAR_BASE..SCALAR_BASE + self.scalars.len()].copy_from_slice(self.scalars);
        w[TYPED_WORDS - 1] = seq;
        Ok(w)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tpc_indirect::Element;

    const HBM: u64 = 0x1001_6001_0000_0000;
    const H6: u64 = 0x1001_6000_8000_0000;
    const CODE0: u64 = 0x1001_6000_5001_0000;
    const CODE1: u64 = 0x1001_6000_5002_0000;

    fn sample_views() -> [TypedTensor; 4] {
        [
            TypedTensor {
                base: HBM,
                slot: 0,
                element: Element::U32,
                size: [16, 1, 1, 1, 1],
                stride: [1, 0, 0, 0, 0],
                step: 128,
                access: Access::Read,
            },
            TypedTensor {
                base: HBM + 0x10000,
                slot: 1,
                element: Element::U32,
                size: [20, 1, 1, 1, 1],
                stride: [1, 0, 0, 0, 0],
                step: 0,
                access: Access::Write,
            },
            TypedTensor {
                base: HBM + 0x20000,
                slot: 0,
                element: Element::Bf16,
                size: [128, 37, 1, 1, 1],
                stride: [1, 128, 0, 0, 0],
                step: 16384,
                access: Access::Read,
            },
            TypedTensor {
                base: HBM + 0x200000,
                slot: 1,
                element: Element::Bf16,
                size: [128, 37, 1, 1, 1],
                stride: [1, 128, 0, 0, 0],
                step: 16384,
                access: Access::Write,
            },
        ]
    }

    fn sample_kernels() -> [ProgramKernel; 2] {
        [
            ProgramKernel {
                code_base: CODE0,
                base: [0; 5],
                grid: [1; 5],
                box_size: [1; 5],
                first_view: 0,
                view_count: 2,
                scalar_count: 3,
                flags: KERNEL_PARTIAL_STORE,
            },
            ProgramKernel {
                code_base: CODE1,
                base: [0; 5],
                grid: [1, 37, 1, 1, 1],
                box_size: [1, 2, 1, 1, 1],
                first_view: 2,
                view_count: 2,
                scalar_count: 1,
                flags: KERNEL_SMALL_VLM | KERNEL_NEEDS_H6,
            },
        ]
    }

    #[test]
    fn encodes_multi_kernel_h6_partial_store_and_uneven_grid() {
        let kernels = sample_kernels();
        let views = sample_views();
        let dispatches = [
            ProgramDispatch {
                kernel_idx: 0,
                flags: 0,
                step_index: 0,
                scalar_off: 0,
            },
            ProgramDispatch {
                kernel_idx: 1,
                flags: DISP_FORCE_FULL,
                step_index: 3,
                scalar_off: 3,
            },
        ];
        let scalars = [4, 1, 0xff, 0x3f80];
        let list = ProgramList {
            ecb: 0x5000_1000,
            completion: Some(16897),
            hbm: Window {
                base: HBM,
                bytes: 8 << 20,
                alignment: 128,
            },
            sram: Window::default(),
            h6_base: Some(H6),
            cyclic: true,
            refresh: Refresh::Resident,
            kernels: &kernels,
            views: &views,
            dispatches: &dispatches,
            scalars: &scalars,
        };
        let w = list.encode(9).unwrap();
        assert_eq!(
            &w[..12],
            &[
                LIST_MAGIC,
                9,
                MODE_PROGRAM,
                2,
                4,
                2,
                4,
                PROG_FLAG_H6 | PROG_FLAG_CYCLIC,
                1,
                0,
                0x5000_1000,
                16898
            ]
        );
        assert_eq!(w[20], H6 as u32);
        assert_eq!(w[21], (H6 >> 32) as u32);
        assert_eq!(w[TYPED_WORDS - 1], 9);
        assert_eq!(kernels[0].boxes().unwrap().0, 1);
        assert_eq!(kernels[1].boxes().unwrap().0, 19);
    }

    #[test]
    fn rejects_missing_h6_or_small_vlm_or_over_24_boxes() {
        let kernels = sample_kernels();
        let views = sample_views();
        let dispatches = [ProgramDispatch {
            kernel_idx: 1,
            flags: 0,
            step_index: 0,
            scalar_off: 0,
        }];
        let base = ProgramList {
            ecb: 0x5000_1000,
            completion: Some(16897),
            hbm: Window {
                base: HBM,
                bytes: 8 << 20,
                alignment: 128,
            },
            sram: Window::default(),
            h6_base: Some(H6),
            cyclic: false,
            refresh: Refresh::Full,
            kernels: &kernels,
            views: &views,
            dispatches: &dispatches,
            scalars: &[0x3f80],
        };
        assert!(base.encode(1).is_ok());
        // Missing H6 table fails closed when a kernel sets KERNEL_NEEDS_H6.
        assert!(
            ProgramList {
                h6_base: None,
                ..base
            }
            .encode(1)
            .is_err()
        );
        // Missing small_vlm with NEEDS_H6 fails closed.
        let mut no_vlm = kernels;
        no_vlm[1].flags = KERNEL_NEEDS_H6;
        assert!(
            ProgramList {
                kernels: &no_vlm,
                ..base
            }
            .encode(1)
            .is_err()
        );
        // > 24 boxes fails closed.
        let mut wide = kernels;
        wide[1].grid[1] = 49;
        assert!(
            ProgramList {
                kernels: &wide,
                ..base
            }
            .encode(1)
            .is_err()
        );
        // Partial store with >1 box fails closed.
        let mut bad_ps = kernels;
        bad_ps[0].grid[1] = 2;
        assert!(
            ProgramList {
                kernels: &bad_ps,
                ..base
            }
            .encode(1)
            .is_err()
        );
        // H6 overlap with data window fails closed.
        assert!(
            ProgramList {
                h6_base: Some(HBM),
                ..base
            }
            .encode(1)
            .is_err()
        );
    }
}
