// SPDX-License-Identifier: MIT OR Apache-2.0
//! Independent replay of A row reads and C writes from descriptor words.
//!
//! Word positions follow the Gaudi 2 `mme.h` `Desc` layout (Tier B):
//! bases at 2/4/6, `MmeBrainsCtrl` at 8, `MmeHeader` at 10, the A, B and
//! COut `MmeTensorDesc` at 14/36/58, `aguIn[5][2]` at 85, A spatial size
//! at 135, `aguOut[2][2]` at 137, COut spatial size at 157, `MmeConvDesc`
//! at 158–160, the outer loop at 161, the tetris count at 162 and
//! `MmeSBRepeat` at 163. No encoder helper is used here.
extern crate std;

use super::WORDS;
use std::vec::Vec;

pub(super) const TENSOR_A: usize = 14;
pub(super) const TENSOR_B: usize = 36;
pub(super) const TENSOR_C: usize = 58;
pub(super) const KERNEL: usize = 158;
pub(super) const REPEAT: usize = 163;

/// Iteration indices of the four conv loops.
pub(super) type Iteration = [u32; 4];

/// One AGU access: the loop iteration, the dimension 0 coordinate and the
/// sum of the higher coordinates, all in elements from the operand base.
#[derive(Clone, Copy, Debug)]
pub(super) struct Access {
    pub iteration: Iteration,
    pub column: u32,
    pub flat: u64,
}

/// Iterations of conv loop `l`, before any per-AGU mask.
pub(super) fn loop_count(d: &[u32; WORDS], l: usize) -> u32 {
    (d[KERNEL] >> (8 * l) & 0xff) + 1
}

/// `MmeAssociatedDims` of conv loop `l` as `[A, B, Out]`. 5 is no motion.
pub(super) fn associated(d: &[u32; WORDS], l: usize) -> [u32; 3] {
    let w = d[KERNEL + 1 + l / 2] >> (16 * (l % 2)) & 0xffff;
    [w & 7, w >> 3 & 7, w >> 6 & 7]
}

/// The idle loops must stay idle, and every signed tensor or AGU field
/// must be a non-negative value of 31 bits.
pub(super) fn check_fields(d: &[u32; WORDS]) {
    assert_eq!(d[161] >> 16 & 0xff, 0, "outer loop");
    assert_eq!(d[162], 0, "tetris loop");
    for t in [TENSOR_A, TENSOR_B, TENSOR_C] {
        // loopStride[5] and roiSize[4], then startOffset[4].
        for i in (t + 5..t + 14).chain(t + 18..t + 22) {
            assert!(d[i] <= i32::MAX as u32, "signed tensor word {i}");
        }
    }
    // MmeAguCoreDesc roiBaseOffset is int32.
    for i in (85..135).chain(137..157) {
        assert!(d[i] <= i32::MAX as u32, "signed AGU word {i}");
    }
    // MmeSBRepeat reserved bits.
    assert_eq!(d[REPEAT] & 0xc0c0_0000, 0);
}

fn replay(
    d: &[u32; WORDS],
    tensor: usize,
    agus: &[usize],
    spatial: u32,
    mask: u32,
    which: usize,
    f: &mut impl FnMut(Access),
) {
    let t = &d[tensor..tensor + 22];
    let (valid, stride, roi, step, start) = (&t[..5], &t[5..10], &t[10..14], &t[14..18], &t[18..]);
    let counts: [u32; 4] = core::array::from_fn(|l| {
        if mask >> l & 1 == 1 {
            1
        } else {
            loop_count(d, l)
        }
    });
    let dims: [u32; 4] = core::array::from_fn(|l| associated(d, l)[which]);
    // The spatial walk must stay inside one ROI row range.
    assert!(u64::from(spatial) * u64::from(step[0]) < u64::from(roi[1]));
    for &agu in agus {
        let base = &d[agu..agu + 5];
        for s in 0..=spatial {
            for i0 in 0..counts[0] {
                for i1 in 0..counts[1] {
                    for i2 in 0..counts[2] {
                        for i3 in 0..counts[3] {
                            let iteration = [i0, i1, i2, i3];
                            let mut coord: [u64; 5] = core::array::from_fn(|i| {
                                u64::from(base[i]) + if i > 0 { u64::from(start[i - 1]) } else { 0 }
                            });
                            coord[1] += u64::from(s) * u64::from(step[0]);
                            for (l, &dim) in dims.iter().enumerate() {
                                if dim < 5 {
                                    coord[dim as usize] +=
                                        u64::from(iteration[l]) * u64::from(stride[dim as usize]);
                                }
                            }
                            if (0..5).any(|i| coord[i] >= u64::from(valid[i])) {
                                continue;
                            }
                            f(Access {
                                iteration,
                                column: coord[0] as u32,
                                flat: coord[1..].iter().sum(),
                            });
                        }
                    }
                }
            }
        }
    }
}

/// Every unclipped COut write of both output ports on both cores.
pub(super) fn c_writes(d: &[u32; WORDS], mut f: impl FnMut(Access)) {
    let mask = d[8] >> 16 & 0x3f;
    assert_eq!(mask, d[8] >> 24 & 0x3f, "both output AGUs share loop masks");
    replay(d, TENSOR_C, &[137, 142, 147, 152], d[157], mask, 2, &mut f);
}

/// Every unclipped A read of the AGUs selected by `MmeHeader.aguReadsA`.
pub(super) fn a_reads(d: &[u32; WORDS], mut f: impl FnMut(Access)) {
    let reads = d[10] >> 11 & 0x1f;
    let mut agus = [0; 10];
    let mut used = 0;
    for sb in 0..5 {
        if reads >> sb & 1 == 1 {
            for core in 0..2 {
                agus[used] = 85 + 10 * sb + 5 * core;
                used += 1;
            }
        }
    }
    replay(d, TENSOR_A, &agus[..used], d[135], d[8] & 0x3f, 0, &mut f);
}

/// Every unclipped B read of the AGUs selected by `MmeHeader.aguReadsB`.
pub(super) fn b_reads(d: &[u32; WORDS], mut f: impl FnMut(Access)) {
    let reads = d[10] >> 16 & 0x1f;
    let agus: Vec<_> = (0..10)
        .filter(|i| reads >> (i / 2) & 1 == 1)
        .map(|i| 85 + 5 * i)
        .collect();
    let mask = d[8] >> 8 & 0x3f;
    replay(d, TENSOR_B, &agus, d[136], mask, 1, &mut f);
}

/// One bit per 128-column line of a dense output.
pub(super) struct Lines {
    lines: usize,
    bits: Vec<u64>,
}

impl Lines {
    pub(super) fn new(rows: u32, n: u32) -> Self {
        let lines = (n / 128) as usize;
        Self {
            lines,
            bits: std::vec![0; (rows as usize * lines).div_ceil(64)],
        }
    }

    fn set(&mut self, row: u32, line: u32) -> bool {
        let i = row as usize * self.lines + line as usize;
        let (word, bit) = (i / 64, 1u64 << (i % 64));
        let fresh = self.bits[word] & bit == 0;
        self.bits[word] |= bit;
        fresh
    }

    /// Every line of every row was written.
    pub(super) fn full(&self, rows: u32) -> bool {
        let total = rows as usize * self.lines;
        (0..total).all(|i| self.bits[i / 64] >> (i % 64) & 1 == 1)
    }
}

/// Logical rows of A read and of C written, keyed by the iteration of
/// the loops that A does not mask, sorted and without duplicates. One
/// engine must read exactly the A rows whose C rows it writes in a step.
pub(super) struct Rows {
    pub a: Vec<(Iteration, u32)>,
    pub c: Vec<(Iteration, u32)>,
}

/// Replay one descriptor for a dense operand pair. `first_a` and
/// `first_c` are the logical rows of the descriptor's A and C bases.
/// Each 128-column output line must be written exactly once.
pub(super) fn rows(
    d: &[u32; WORDS],
    [lda, ldc]: [u32; 2],
    [first_a, first_c]: [u32; 2],
    n: u32,
    lines: &mut Lines,
) -> Rows {
    let a_mask = d[8] & 0x3f;
    let key = |it: Iteration| -> Iteration {
        core::array::from_fn(|l| if a_mask >> l & 1 == 1 { 0 } else { it[l] })
    };
    let mut out = Rows {
        a: Vec::new(),
        c: Vec::new(),
    };
    c_writes(d, |w| {
        assert_eq!(w.flat % u64::from(ldc), 0);
        assert!(w.column.is_multiple_of(128) && w.column + 128 <= n);
        let row = first_c + (w.flat / u64::from(ldc)) as u32;
        assert!(
            lines.set(row, w.column / 128),
            "row {row} column {}",
            w.column
        );
        out.c.push((key(w.iteration), row));
    });
    a_reads(d, |r| {
        assert_eq!(r.flat % u64::from(lda), 0);
        assert_eq!(r.column, 0);
        out.a
            .push((key(r.iteration), first_a + (r.flat / u64::from(lda)) as u32));
    });
    for v in [&mut out.a, &mut out.c] {
        v.sort_unstable();
        v.dedup();
    }
    out
}
