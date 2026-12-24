// SPDX-License-Identifier: MIT OR Apache-2.0
//! Gaudi 2 Mme::Desc, native FP32, one full reduction per matrix.
//! Each core runs one matrix or two 64×64 outputs. The third loop
//! advances the entire group, with a single completion at the end.

use super::{
    AGU_IN, AGU_OUT, BRAINS, CONV, Descriptor, HEADER, ROUTING, TENSOR_A, TENSOR_B, TENSOR_C,
    WORDS, bases, dims, signal,
};
use crate::{BLayout, DenseF32Batch, DenseF32Selection};

/// `Mme::Desc.axiUserData`, after the single-word rate limiter.
const AXI_USER_DATA: usize = 166;
/// Gaudi 2 NoC reduction command: enable (bit 0), data type 7 = FP32
/// (bits 1–4), operation ADD = 0 (bits 5–6 and 9) and rounding to nearest
/// even = 0 (bits 7–8). The same command applies to the first and steady
/// writes (10-bit fields) under the six-bit outer loop mask. Tier B: vendor
/// `Gaudi2MmeMemoryConfigMgr::getAxiUserData` / `getReductionCommand` and
/// `specs/gaudi2/mme.h` (`e_mme_outer_loop`). Tier A: exact HL-225 sums.
const FP32_ADD: u32 = 1 | (7 << 1);
const OUTER_LOOP: u32 = 0x3f;

/// Packed physical rows. Tensor dimensions 2..4 bound the entire stack.
/// Only the loop stride and ROI of dimension 2 round up to whole groups.
fn tensor(
    t: &mut [u32],
    count: u32,
    lanes: u32,
    shape: [u32; 2],
    step: [u32; 2],
    width: u32,
    rows_per_step: u32,
) {
    let [rows, cols] = shape;
    let plane = rows * cols;
    let limit = plane * count;
    let group = lanes * plane;
    t[..5].copy_from_slice(&[cols, plane, limit, limit, limit]);
    t[5..10].copy_from_slice(&[step[0], step[1], group, limit, limit]);
    t[10..14].copy_from_slice(&[width, plane, group * count.div_ceil(lanes), limit]);
    t[14..18].copy_from_slice(&[rows_per_step * cols, plane, limit, limit]);
}

impl DenseF32Batch {
    pub(crate) fn encode_batch(&self, engine: u32, sob: u32) -> Descriptor {
        let [m, k, n] = self.dimensions();
        // The hardware transpose bit on A is set for logical M×K storage.
        let trans_a = !self.transposes_a();
        let trans_b = self.b_layout() == BLayout::Nk;
        let count = self.count();
        let dual = m == 64 && n == 64;
        let lanes = if dual { 8 } else { 4 };
        let groups = count.div_ceil(lanes);
        let height = if dual { 64 } else { 128 };
        let rows_per_step = if dual { 1 } else { 2 };
        let mut d = [0; WORDS];
        bases(&mut d, self.matrix_spans().map(|(a, _)| a));
        signal(&mut d, sob);

        // Both master and slave work locally with SB0/4 for A and SB2/3
        // for B. No cross-core exchange. Shuffle the two row streams for
        // a single product, or select batch mode for independent ports.
        let both = 0xc0;
        d[BRAINS] = both * 0x0101_0101;
        let shuffle = u32::from(!dual && trans_a) << 17;
        d[BRAINS + 1] = both | both << 8 | shuffle | (u32::from(dual) << 19) | (3 << 22);
        let local = 0x1d | (4 << 13) | (5 << 16) | (1 << 19);
        d[ROUTING..ROUTING + 2].fill(local);

        // Eight-way mode uses half accumulators. Roll once more after
        // an odd number of groups to return to a whole accumulator.
        let roll = u32::from(dual && groups % 2 == 1);
        // e_mme_dt_fp32ieee or e_mme_dt_fp32, `specs/gaudi2/mme.h` (Tier B).
        let fp32 = if self.is_strict() { 0x0e } else { 0x0a };
        d[HEADER] = u32::from(trans_a)
            | (u32::from(trans_b) << 1)
            | (roll << 8)
            | (0x11 << 11)
            | (0x0c << 16)
            | (u32::from(!dual) << 21)
            | (1 << 22)
            | (fp32 << 24)
            | (fp32 << 28);
        d[HEADER + 1] = (1 << 10) | (2 << 16) | (1 << 24); // hx2, M and N loop masks
        if trans_a {
            tensor(
                &mut d[TENSOR_A..],
                count,
                lanes,
                [m, k],
                [0, height * k],
                k,
                rows_per_step,
            );
        } else {
            tensor(&mut d[TENSOR_A..], count, lanes, [k, m], [height, 0], 64, 1);
        }
        if trans_b {
            tensor(
                &mut d[TENSOR_B..],
                count,
                lanes,
                [n, k],
                [0, height * k],
                k,
                1,
            );
        } else {
            tensor(&mut d[TENSOR_B..], count, lanes, [k, n], [height, 0], 64, 1);
        }
        tensor(
            &mut d[TENSOR_C..],
            count,
            lanes,
            [m, n],
            [height, height * n],
            n,
            rows_per_step,
        );

        // Dimension 2 clips whole inactive matrices. In four-way mode
        // the two ports split output rows. A uses alternating rows for
        // M×K or 64-column strips for K×M. B uses strips in N. In
        // eight-way mode the ports select independent batch members.
        for core in 0..2 {
            for port in 0..2 {
                let a = AGU_IN + 5 * core + 40 * port;
                let b = AGU_IN + 5 * core + 10 * (2 + port);
                let c = AGU_OUT + 5 * core + 10 * port;
                let rank = 2 * engine + core as u32;
                let member = if dual { 2 * rank + port as u32 } else { rank };
                d[a + 2] = member * m * k;
                d[b + 2] = member * k * n;
                d[c + 2] = member * m * n;
                if !dual && port == 1 {
                    if trans_a {
                        d[a + 1] = k;
                    } else {
                        d[a] = 64;
                    }
                    d[c + 1] = n;
                    if trans_b {
                        d[b + 1] = 64 * k;
                    } else {
                        d[b] = 64;
                    }
                }
            }
        }
        d[135] = if trans_a { m / rows_per_step } else { k } - 1;
        d[136] = if trans_b { 64 } else { k } - 1;
        d[157] = m / rows_per_step - 1;
        d[CONV] = (groups - 1) << 16;
        d[CONV + 1] = dims(5, u32::from(trans_b), 0) | dims(u32::from(trans_a), 5, 1) << 16;
        // A singleton stack has no input batch axis to advance.
        let axis = if count == 1 { 5 } else { 2 };
        d[CONV + 2] = dims(axis, axis, 2) | dims(5, 5, 3) << 16;
        d[161] = dims(5, 5, 4);
        d[165] = 4 | (4 << 8) | (4 << 16);
        match self.selection() {
            None => {}
            Some(DenseF32Selection::AddToOutput) => {
                d[AXI_USER_DATA] = FP32_ADD | (FP32_ADD << 10) | (OUTER_LOOP << 20);
            }
            Some(DenseF32Selection::KHalf(half)) => {
                // Only K×M A and K×N B (checked by the selection). Start
                // each input ROI `first` rows into its member and walk K/2
                // rows. Tensor extents, steps and member offsets stay physical.
                debug_assert!(!trans_a && !trans_b && !dual);
                let first = half.first_row();
                for core in 0..2 {
                    for port in 0..2 {
                        d[AGU_IN + 5 * core + 40 * port + 1] = first * m;
                        d[AGU_IN + 5 * core + 10 * (2 + port) + 1] = first * n;
                    }
                }
                d[135] = k / 2 - 1;
                d[136] = k / 2 - 1;
            }
        }
        Descriptor(d)
    }
}
