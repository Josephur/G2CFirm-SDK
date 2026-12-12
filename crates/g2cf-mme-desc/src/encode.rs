// SPDX-License-Identifier: MIT OR Apache-2.0
//! Register order follows Gaudi 2 `Mme::Desc` (vendor `specs/gaudi2/mme.h`,
//! lines 437–470). All tensor dimensions and AGU offsets are in elements.

use super::{Descriptor, Gemm, Input, K, N, WORDS};

const BRAINS: usize = 8;
const HEADER: usize = 10;
const ROUTING: usize = 12;
const TENSOR_A: usize = 14;
const TENSOR_B: usize = 36;
const TENSOR_C: usize = 58;
const SYNC: usize = 80;
const AGU_IN: usize = 85;
const AGU_OUT: usize = 137;
const CONV: usize = 158;

/// MmeTensorDesc in fastest-changing-dimension-first order. Dimensions 2–4
/// each have unit extent, so their element limit and stride equal the plane.
struct Tensor {
    width: u32,
    valid: u32,
    plane: u32,
    step: [u32; 2],
    roi: [u32; 2],
    spatial: u32,
    start: u32,
}

impl Tensor {
    fn write(self, d: &mut [u32; WORDS], base: usize) {
        let z = self.plane;
        let t = &mut d[base..base + 22];
        t[..5].copy_from_slice(&[self.width, self.valid, z, z, z]);
        t[5..10].copy_from_slice(&[self.step[0], self.step[1], z, z, z]);
        t[10..14].copy_from_slice(&[self.roi[0], self.roi[1], z, z]);
        t[14..18].copy_from_slice(&[self.spatial, z, z, z]);
        t[18] = self.start;
    }
}

/// MmeRouting, one EU per side. Selectors in SB0..4, IN0..1 order.
fn route(wide: bool, side: u32) -> u32 {
    let (enables, selectors, outputs) = if wide {
        (0x3f, [side, 7, 4, 5, 6, 1 - side, 0], 0b001)
    } else {
        let local = 4 + 2 * side;
        let remote = 6 - 2 * side;
        (0x7d, [0, 0, local, local + 1, 1, remote, remote + 1], 0b110)
    };
    let mut word = enables | (outputs << 28);
    for (i, select) in selectors.into_iter().enumerate() {
        word |= select << (7 + i * 3);
    }
    word
}

/// MmeAssociatedDims packs three 3-bit dimension numbers. 5 means no motion.
const fn dims(a: u32, b: u32, c: u32) -> u32 {
    a | b << 3 | c << 6
}

impl Gemm {
    pub(super) fn encode(&self, first: u32, rows: u32, engine: u32, sob: u32) -> Descriptor {
        let mut d = [0; WORDS];
        let bytes = self.input.bytes();
        let a = self.a + u64::from(first * K * bytes);
        let c = self.c + u64::from(first * N * 2);
        // COut1 disabled. Both engines share the same COut0, A and B bases.
        for (i, addr) in [c, a, self.b].into_iter().enumerate() {
            d[2 + 2 * i] = addr as u32;
            d[3 + 2 * i] = (addr >> 32) as u32;
        }

        // At small M all four cores split columns. At 128/256 each engine
        // splits rows between its cores, reusing A across two N iterations.
        // At 512 both engines interleave rows, each revisiting A four times.
        // TODO(rusty-bends-overhaul): A and C validElements[1] clip the final tile.
        let (capacity, loops) = match rows {
            1..=64 => (rows, 1),
            65..=128 => (128, 2),
            129..=256 => (256, 2),
            _ => (512, 4),
        };
        let wide = loops == 1;
        let per_port = capacity.div_ceil(2 * loops);
        let padded = per_port * 2 * loops;
        let row_step = if loops == 4 { 2 } else { 1 };
        let start = engine * (row_step - 1);
        let pack = 2 / bytes; // FP8 doubles elements per cache line.

        // MmeBrainsCtrl: master + slave on every brain, mask the N loop
        // on A when reusing it. Two-port A shuffle, both SB caches and RNE.
        let both = 0xc0;
        d[BRAINS] = (both * 0x0101_0101) | if wide { 0 } else { 2 };
        d[BRAINS + 1] = both | both << 8 | (1 << 17) | (3 << 22);
        // MmeHeader: transA, AGU masks, four 128×256 accumulators, COut0.
        // A complete reduction fits in K. No inter-activation accumulation
        // or extra roll, so accumEn and rollAccums stay clear.
        let dtype = match self.input {
            Input::Bf16 => 9,
            Input::Fp8_143 { .. } => 12,
        };
        let (read_a, read_b) = if wide { (1, 0x1e) } else { (0x11, 0x0c) };
        d[HEADER] =
            1 | (read_a << 11) | (read_b << 16) | (1 << 21) | (1 << 22) | (dtype << 24) | (9 << 28);
        let (m_loop, n_loop) = if wide { (2, 1) } else { (1, 2) };
        d[HEADER + 1] = m_loop << 16 | n_loop << 24;
        d[ROUTING] = route(wide, 0);
        d[ROUTING + 1] = route(wide, 1);

        Tensor {
            width: K,
            valid: rows * K,
            plane: capacity * K,
            step: [0, 128 * loops * K],
            roi: [K, padded * K],
            spatial: 2 * loops * K,
            start: start * K,
        }
        .write(&mut d, TENSOR_A);
        Tensor {
            width: N,
            valid: K * N,
            plane: K * N,
            step: [N / loops, 0],
            roi: [64 * pack, K * N],
            spatial: pack * N,
            start: 0,
        }
        .write(&mut d, TENSOR_B);
        Tensor {
            width: N,
            valid: rows * N,
            plane: capacity * N,
            step: [N / loops, 128 * loops * N],
            roi: [256, padded * N],
            spatial: loops * N,
            start: start * N,
        }
        .write(&mut d, TENSOR_C);

        // MmeSyncObject: signal color 0 once after all loops. Slave sends
        // the master a fence, master waits and adds one to the engine SOB.
        let masks = 0x3f | (0x3f << 8);
        let control = masks | (1 << 6) | (1 << 15) | (1 << 16);
        let add_one = (1 << 31) | 1;
        d[SYNC..SYNC + 5].copy_from_slice(&[control, sob, add_one, sob, add_one]);

        // MmeAguCoreDesc[port][side], five offsets per AGU. BF16 reads
        // adjacent 64-column chunks. FP8 reads even/odd rows of 128 columns.
        // TODO(rusty-bends-overhaul): Each valid C row and 128-column stripe has one writer.
        for side in 0..2 {
            let input = AGU_IN + 5 * side as usize;
            let output = AGU_OUT + 5 * side as usize;
            d[input + 1] = side * row_step * K;
            let col = if wide {
                engine * 512 + side * 256
            } else {
                d[input + 41] = (side + 2) * row_step * K;
                engine * (2 - row_step) * 256
            };
            let b_col = if wide { col } else { col + side * 128 };
            let ports = if wide { 1..5 } else { 2..4 };
            for port in ports {
                let lane = if wide { (port + 2) % 4 } else { port - 2 };
                let i = input + 10 * port as usize;
                d[i] = b_col + (lane / pack) * 64 * pack;
                d[i + 1] = (lane % pack) * N;
            }
            for port in 0..2 {
                let i = output + 10 * port as usize;
                d[i] = col + port * 128;
                d[i + 1] = if wide { 0 } else { side * row_step * N };
            }
        }
        d[135] = per_port - 1; // A spatial size minus one
        d[136] = K / pack - 1; // B
        d[157] = 2 * per_port - 1; // C

        // MmeConvDesc, outer loop, numIterationsMinus1 and MmeSBRepeat.
        let along_n = dims(5, 0, 0);
        let along_m = dims(1, 5, 1);
        d[CONV] = (loops - 1) << 8;
        d[CONV + 1] = if wide {
            along_n | along_m << 16
        } else {
            along_m | along_n << 16
        };
        d[CONV + 2] = dims(5, 5, 2) | dims(5, 5, 3) << 16;
        d[161] = dims(5, 5, 4);
        d[163] = loops - 1; // repeatAMinus1
        d[164] = self.bias;
        d[165] = 4 | (4 << 8) | (4 << 16); // AGU A/B/output rate limits
        Descriptor(d)
    }
}
