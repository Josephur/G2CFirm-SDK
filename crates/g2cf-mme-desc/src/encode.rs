// SPDX-License-Identifier: MIT OR Apache-2.0
//! Register order follows Gaudi 2 `Mme::Desc` (vendor `specs/gaudi2/mme.h`,
//! lines 437–470). All tensor dimensions and AGU offsets are in elements.

use super::{Descriptor, Gemm, Input, N, WORDS};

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

mod dense_f32;

fn bases(d: &mut [u32; WORDS], [a, b, c]: [u64; 3]) {
    // COut1 disabled. Both engines share the same COut0, A and B bases.
    for (i, addr) in [c, a, b].into_iter().enumerate() {
        d[2 + 2 * i] = addr as u32;
        d[3 + 2 * i] = (addr >> 32) as u32;
    }
}

fn signal(d: &mut [u32; WORDS], sob: u32) {
    // MmeSyncObject: signal color 0 once after all loops. Slave sends
    // the master a fence, master waits and adds one to the engine SOB.
    let masks = 0x3f | (0x3f << 8);
    let control = masks | (1 << 6) | (1 << 15) | (1 << 16);
    let add_one = (1 << 31) | 1;
    d[SYNC..SYNC + 5].copy_from_slice(&[control, sob, add_one, sob, add_one]);
}

/// MmeTensorDesc in fastest-changing-dimension-first order. Dimensions 2–4
/// each have unit valid extent. The second plane in narrow walks is clipped.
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
    fn write(self, d: &mut [u32; WORDS], base: usize, planes: u32) {
        let z = self.plane;
        let t = &mut d[base..base + 22];
        t[..5].copy_from_slice(&[self.width, self.valid, z, z, z]);
        t[5..10].copy_from_slice(&[self.step[0], self.step[1], planes * z, z, z]);
        t[10..14].copy_from_slice(&[self.roi[0], self.roi[1], planes * z, z]);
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
    pub(super) fn encode(
        &self,
        first: u32,
        rows: u32,
        first_col: u32,
        cols: u32,
        engine: u32,
        sob: u32,
    ) -> Descriptor {
        let mut d = [0; WORDS];
        let bytes = self.input.bytes();
        let k = self.layout.k;
        let [lda, ldb, ldc] = self.layout.strides;
        // All tile starts are within the checked spans. A logical row
        // displacement can exceed a dword even when the tile fields fit.
        let a = self.a + u64::from(first) * u64::from(lda) * u64::from(bytes);
        let trans_b = self.layout.trans_b();
        let b_step = if trans_b { ldb } else { 1 };
        let b = self.b + u64::from(first_col) * u64::from(b_step) * u64::from(bytes);
        let c = self.c
            + (u64::from(first) * u64::from(ldc) + u64::from(first_col))
                * u64::from(self.layout.c_bytes());
        bases(&mut d, [a, b, c]);

        // Rows per spatial walk depend on the port split. Short products
        // can repeat the 1024-column walk in the inner loop. The original
        // tall geometry repeats narrower walks in the second loop.
        // A short row block fills both A ports of the wide routing with 64
        // interleaved rows each (Gaudi 2 `gaudi2_geo_attr.cpp`, 4xW: 128 rows).
        let diagonal = self.layout.rows == super::rows::Rows::Diagonal;
        // On transposed B a diagonal half is a product of its own, all of
        // whose columns belong to one engine.
        let whole = diagonal && trans_b;
        // Up to 512 columns, two ports per core keep both engines busy instead.
        let short = (self.layout.rows == super::rows::Rows::Short && cols > N / 2)
            || (diagonal && rows > 64 && (whole || cols > 512));
        let (capacity, split) = match rows {
            _ if short => (128, 1),
            _ if whole => (rows, 1),
            1..=64 if cols <= 512 => (rows, 2),
            1..=64 => (rows, 1),
            65..=128 => (128, 2),
            129..=256 => (256, 2),
            _ => (512, 4),
        };
        let wide = split == 1;
        let n_inner = short || rows <= 64;
        let per_port = capacity.div_ceil(2 * split);
        let padded = per_port * 2 * split;
        let row_step = if split == 4 { 2 } else { 1 };
        let start = engine * (row_step - 1);

        // A single 256-column plane is sufficient for the narrowest
        // products. The other engine walks the clipped second plane and
        // still executes the normal completion protocol. In a 512-row
        // block each engine owns alternate rows, so both stay active.
        let planes = if cols <= 256 && split != 4 { 2 } else { 1 };
        let n_step = if whole { N / 2 } else { N / split / planes };
        let loops = cols.div_ceil(n_step);
        let engine_col = if split == 4 || planes == 2 {
            0
        } else {
            engine * (n_step / 2)
        };
        let tail = cols - (loops - 1) * n_step;
        // On multi-loop 128-row wide walks where N is not a multiple of 1024,
        // keep full 256-column EU/output ROI width so earlier loop iterations
        // are not clipped; validElements[0] clips out-of-range tail columns.
        let out_roi = if short && loops > 1 {
            256
        } else {
            tail.saturating_sub(engine_col).clamp(1, 256)
        };
        let pack = 2 / bytes; // FP8 doubles elements per cache line.

        // MmeBrainsCtrl: master + slave on every brain, mask the N loop
        // on A when reusing it. Two-port A shuffle, both SB caches and RNE.
        let both = 0xc0;
        // A full reduction need not fit the scratch buffer when each
        // iteration fetches A again. Its column step is zero either way.
        // Each port of a short row block holds 64 rows. The qualified repeat
        // footprint covers 2048 lines, FP8 at K = 4096 or BF16 at K = 2048.
        let reload = match self.layout.rows {
            super::rows::Rows::Panel { hold, .. } => !hold,
            super::rows::Rows::Short => k * bytes > 4096,
            _ => false,
        };
        let reuse = if loops == 1 || reload {
            0
        } else if n_inner {
            1
        } else {
            2
        };
        d[BRAINS] = (both * 0x0101_0101) | reuse;
        d[BRAINS + 1] = both | both << 8 | (1 << 17) | (3 << 22);
        // MmeHeader: transA, AGU masks, four 128×256 accumulators, COut0.
        // A complete reduction fits in K. No inter-activation accumulation
        // or extra roll, so accumEn and rollAccums stay clear.
        let dtype = match self.input {
            Input::Bf16 => 9,
            Input::Fp8_143 { .. } => 12,
        };
        let (read_a, read_b) = if wide { (1, 0x1e) } else { (0x11, 0x0c) };
        // Gaudi 2 MmeHeader.dataTypeOut: BF16=9, FP32=10.
        let output = if self.layout.fp32 { 10 } else { 9 };
        d[HEADER] = 1
            | (u32::from(trans_b) << 1)
            | (read_a << 11)
            | (read_b << 16)
            | (1 << 21)
            | (1 << 22)
            | (dtype << 24)
            | (output << 28);
        let (m_loop, n_loop) = if n_inner { (2, 1) } else { (1, 2) };
        d[HEADER + 1] = m_loop << 16 | n_loop << 24;
        d[ROUTING] = route(wide, 0);
        d[ROUTING + 1] = route(wide, 1);

        // validElements[0] clips the dense tail. Higher dimensions and
        // spatial increments keep the original row pitches on every tile.
        Tensor {
            width: k,
            valid: rows * lda,
            plane: capacity * lda,
            step: [0, 128 * split * lda],
            roi: [k, padded * lda],
            spatial: 2 * split * lda,
            start: start * lda,
        }
        .write(&mut d, TENSOR_A, planes);
        // Nk consumes K densely. N advances in the spatial dimension,
        // including the N loop, individual ports and the clipped plane.
        let b_rows = if trans_b { cols } else { k };
        let b_plane = b_rows * ldb;
        let b_tensor = if trans_b {
            Tensor {
                width: k,
                valid: b_plane,
                plane: b_plane,
                step: [0, n_step * ldb],
                roi: [k, b_plane],
                spatial: ldb,
                start: 0,
            }
        } else {
            Tensor {
                width: cols,
                valid: b_plane,
                plane: b_plane,
                step: [n_step, 0],
                roi: [64 * pack, b_plane],
                spatial: pack * ldb,
                start: 0,
            }
        };
        b_tensor.write(&mut d, TENSOR_B, planes);
        Tensor {
            width: cols,
            valid: rows * ldc,
            plane: capacity * ldc,
            step: [n_step, 128 * split * ldc],
            roi: [out_roi, padded * ldc],
            spatial: split * ldc,
            start: start * ldc,
        }
        .write(&mut d, TENSOR_C, planes);

        signal(&mut d, sob);

        // MmeAguCoreDesc[port][side], five offsets per AGU. BF16 reads
        // adjacent 64-column chunks. FP8 reads even/odd rows of 128 columns.
        let batch = engine * (planes - 1);
        for side in 0..2 {
            let input = AGU_IN + 5 * side as usize;
            let output = AGU_OUT + 5 * side as usize;
            d[input + 1] = side * row_step * lda;
            d[input + 2] = batch * capacity * lda;
            let col = if wide {
                engine_col + side * 256
            } else {
                d[input + 41] = (side + 2) * row_step * lda;
                d[input + 42] = batch * capacity * lda;
                engine_col
            };
            let b_col = if wide { col } else { col + side * 128 };
            let ports = if wide { 1..5 } else { 2..4 };
            for port in ports {
                let lane = if wide { (port + 2) % 4 } else { port - 2 };
                let i = input + 10 * port as usize;
                if trans_b {
                    // Gaudi 2 mme_agu_simulator.cpp: a transposed port
                    // always walks 64 spatial rows. FP8 doubles the dense
                    // K line width, not the number of N rows per port.
                    d[i + 1] = (b_col + lane * 64) * ldb;
                } else {
                    d[i] = b_col + (lane / pack) * 64 * pack;
                    d[i + 1] = (lane % pack) * ldb;
                }
                d[i + 2] = batch * b_plane;
            }
            for port in 0..2 {
                let i = output + 10 * port as usize;
                d[i] = col + port * 128;
                d[i + 1] = if wide { 0 } else { side * row_step * ldc };
                d[i + 2] = batch * capacity * ldc;
            }
        }
        d[135] = per_port - 1; // A spatial size minus one
        d[136] = if trans_b { out_roi.min(64) } else { k / pack } - 1; // B
        d[157] = 2 * per_port - 1; // C

        // MmeConvDesc, outer loop, numIterationsMinus1 and MmeSBRepeat.
        let along_n = dims(5, u32::from(trans_b), 0);
        let along_m = dims(1, 5, 1);
        d[CONV] = (loops - 1) << if n_inner { 0 } else { 8 };
        d[CONV + 1] = if n_inner {
            along_n | along_m << 16
        } else {
            along_m | along_n << 16
        };
        d[CONV + 2] = dims(5, 5, 2) | dims(5, 5, 3) << 16;
        d[161] = dims(5, 5, 4);
        d[163] = if reload { 0 } else { loops - 1 }; // repeatAMinus1
        d[164] = self.bias;
        d[165] = 4 | (4 << 8) | (4 << 16); // AGU A/B/output rate limits
        Descriptor(d)
    }
}

/// Two consecutive K slices with a single final store. Both engines must
/// consume the pair in order, without an intervening work descriptor.
/// Each slice reuses A across two full N walks. The original product stays
/// available for callers that need the independent column-tile reduction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairedReduction(Gemm);

impl PairedReduction {
    /// Opt in for a packed BF16 product with 1..=16 rows, K=4096 and N=2048.
    /// Returns None for any other geometry or input format.
    pub fn bf16(product: Gemm) -> Option<Self> {
        Self::checked(product)
    }

    /// Same reduction with a direct FP32 store. B must use Kn storage.
    pub fn fp32(product: super::Fp32Gemm) -> Option<Self> {
        Self::checked(product.0)
    }

    fn checked(g: Gemm) -> Option<Self> {
        let [m, k, n] = g.dimensions();
        // At most 16 rows of 2048 BF16 elements per slice. Each engine
        // traverses both 1024-column walks before advancing along K.
        (g.input == Input::Bf16
            && !g.layout.trans_b()
            && m <= 16
            && k == 2 * super::K
            && n == 2 * N
            && g.row_strides() == [k, n, n])
        .then_some(Self(g))
    }

    pub fn matrix_spans(&self) -> [(u64, u64); 3] {
        self.0.matrix_spans()
    }

    pub const fn dimensions(&self) -> [u32; 3] {
        self.0.dimensions()
    }

    pub const fn stores_fp32(&self) -> bool {
        self.0.layout.fp32
    }

    /// Full descriptor pair for one engine. Both SOB addresses are zero
    /// placeholders for ARC patching. Use virtual increments 0 then 1.
    pub fn descriptors(&self, engine: u32) -> Result<[Descriptor; 2], super::Error> {
        if engine > 1 {
            return Err(super::Error::Engine);
        }
        let g = self.0;
        let [m, k, n] = g.dimensions();
        let half = k / 2;
        let b_offset = half * n;
        // Keep the complete operand bounds and pitches on both descriptors.
        // Only the ROI, spatial count and AGU offsets select each K slice.
        let mut first = g.encode(0, m, 0, n, engine, 0);
        first.0[TENSOR_A + 10] = half;
        first.0[TENSOR_B + 11] = b_offset;
        first.0[136] = half - 1;
        let mut last = first.clone();

        // Gaudi 2 mme.h MmeBrainsCtrl, MmeHeader and MmeSyncObject.
        // Disable output AGUs, roll the accumulator bank, suppress COut0
        // and color-0 signaling. Only the second activation accumulates.
        first.0[BRAINS] &= 0xffff;
        first.0[HEADER] = (first.0[HEADER] & !(1 << 22)) | (4 << 8);
        first.0[SYNC] &= !(1 << 6);
        last.0[HEADER] |= 1 << 7;
        for side in 0..2 {
            let input = AGU_IN + 5 * side;
            last.0[input] = half;
            for port in 1..5 {
                last.0[input + 10 * port + 1] = b_offset;
            }
        }
        Ok([first, last])
    }
}

impl Gemm {
    /// One activation per engine for a whole row-looped plan. Each loop
    /// step is an ordinary 512-row block (N×K B) or a 256-row split plane
    /// (K×N B). Only the A and C tensors stack the steps: dimensions above
    /// the stepped one are widened to the whole stack, B is unchanged.
    /// The signal masks still fire once, after the final step.
    pub(super) fn encode_loop(&self, engine: u32, sob: u32, keep: bool) -> Descriptor {
        let [m, _, n] = self.dimensions();
        let steps = m / 512;
        if self.layout.trans_b() {
            let mut d = self.encode(0, 512, 0, n, engine, sob).0;
            // Loop 2 is a stack of dense A/C row blocks. B is a broadcast.
            // Preserve the ordinary 512-row port split and inner A reuse.
            for base in [TENSOR_A, TENSOR_C] {
                let plane = d[base + 1];
                for field in [2, 3, 4, 8, 9, 12, 13, 16, 17] {
                    d[base + field] = plane * steps;
                }
            }
            // MmeKernelSize dim 2 (eight bits), A and C advance along
            // tensor dimension 2 by one 512-row plane per step.
            d[CONV] |= (steps - 1) << 16;
            d[CONV + 2] = dims(2, 5, 2) | dims(5, 5, 3) << 16;
            Descriptor(d)
        } else {
            // Keep the initial 256 rows as one spatial ROI. Assign the
            // entire first half to CP0 and the second half to CP1.
            let mut d = self.encode(engine * (m / 2), 256, 0, n, 0, sob).0;
            for base in [TENSOR_A, TENSOR_C] {
                let plane = d[base + 1];
                for field in [1, 2, 3, 4, 7, 8, 9, 12, 13, 15, 16, 17] {
                    d[base + field] = plane * steps;
                }
            }
            // N = 128 or 256 is a single column walk, so loop 0 is free. It
            // advances A and C along dimension 1 by 256 rows per step.
            d[CONV] = steps - 1;
            if keep {
                // MmeBrainsCtrl aguB.loopMask bit 0 and MmeSBRepeat
                // repeatBMinus1: B stays in the scratch buffers.
                d[BRAINS] |= 1 << 8;
                d[163] = (steps - 1) << 8;
            }
            Descriptor(d)
        }
    }

    /// One activation per engine for a B-stationary full-M column tile.
    /// Loop 0 (inner) walks all M rows in `band`-row steps while AGU B masks
    /// Loop 0 and `MmeSBRepeat.repeatBMinus1` replays each B strip from the
    /// input scratch buffers across all `M / band` row steps. Loop 1 (outer)
    /// advances across column strips of `first_col..first_col + cols`, loading
    /// a fresh B strip per outer step and resetting A and C to row 0.
    pub(super) fn encode_b_stationary(
        &self,
        first_col: u32,
        cols: u32,
        band: u32,
        engine: u32,
        sob: u32,
    ) -> Descriptor {
        let mut d = [0; WORDS];
        let bytes = self.input.bytes();
        let m = self.m;
        let k = self.layout.k;
        let [lda, ldb, ldc] = self.layout.strides;
        let trans_b = self.layout.trans_b();
        let b_step = if trans_b { ldb } else { 1 };
        let a = self.a;
        let b = self.b + u64::from(first_col) * u64::from(b_step) * u64::from(bytes);
        let c = self.c + u64::from(first_col) * u64::from(self.layout.c_bytes());
        bases(&mut d, [a, b, c]);

        let split = match band {
            128 => 1,
            256 => 2,
            512 => 4,
            _ => unreachable!(),
        };
        let wide = split == 1;
        let per_port = band / (2 * split);
        let row_step = if split == 4 { 2 } else { 1 };
        let start = engine * (row_step - 1);

        let planes = if split != 4 && cols <= N / split / 2 {
            2
        } else {
            1
        };
        let n_step = N / split / planes;
        let m_steps = m / band;
        let n_steps = cols.div_ceil(n_step);
        let engine_col = if split == 4 || planes == 2 {
            0
        } else {
            engine * (n_step / 2)
        };
        let tail = cols - (n_steps - 1) * n_step;
        let out_roi = if n_steps > 1 {
            256
        } else {
            tail.saturating_sub(engine_col).clamp(1, 256)
        };
        let pack = 2 / bytes;

        // MmeBrainsCtrl: master + slave on every brain. Mask Loop 0 (M) on
        // AGU B so each B strip is fetched once per outer N iteration and
        // held in the input scratch buffers across all `m_steps` row bands.
        let both = 0xc0;
        let b_mask = u32::from(m_steps > 1) << 8;
        d[BRAINS] = (both * 0x0101_0101) | b_mask;
        d[BRAINS + 1] = both | both << 8 | (1 << 17) | (3 << 22);

        let dtype = match self.input {
            Input::Bf16 => 9,
            Input::Fp8_143 { .. } => 12,
        };
        let (read_a, read_b) = if wide { (1, 0x1e) } else { (0x11, 0x0c) };
        let output = if self.layout.fp32 { 10 } else { 9 };
        d[HEADER] = 1
            | (u32::from(trans_b) << 1)
            | (read_a << 11)
            | (read_b << 16)
            | (1 << 21)
            | (1 << 22)
            | (dtype << 24)
            | (output << 28);
        // Loop 0 is M (partialHeightLoopA = 1), Loop 1 is N (partialHeightLoopB = 2).
        d[HEADER + 1] = (1 << 16) | (2 << 24);
        d[ROUTING] = route(wide, 0);
        d[ROUTING + 1] = route(wide, 1);

        let a_plane = m * lda;
        Tensor {
            width: k,
            valid: a_plane,
            plane: a_plane,
            step: [0, band * lda],
            roi: [k, band * lda],
            spatial: 2 * split * lda,
            start: start * lda,
        }
        .write(&mut d, TENSOR_A, planes);

        let b_rows = if trans_b { cols } else { k };
        let b_plane = b_rows * ldb;
        let b_tensor = if trans_b {
            Tensor {
                width: k,
                valid: b_plane,
                plane: b_plane,
                step: [0, n_step * ldb],
                roi: [k, b_plane],
                spatial: ldb,
                start: 0,
            }
        } else {
            Tensor {
                width: cols,
                valid: b_plane,
                plane: b_plane,
                step: [n_step, 0],
                roi: [64 * pack, b_plane],
                spatial: pack * ldb,
                start: 0,
            }
        };
        b_tensor.write(&mut d, TENSOR_B, planes);

        let c_plane = m * ldc;
        Tensor {
            width: cols,
            valid: c_plane,
            plane: c_plane,
            step: [n_step, band * ldc],
            roi: [out_roi, band * ldc],
            spatial: split * ldc,
            start: start * ldc,
        }
        .write(&mut d, TENSOR_C, planes);

        signal(&mut d, sob);

        let batch = engine * (planes - 1);
        for side in 0..2 {
            let input = AGU_IN + 5 * side as usize;
            let output = AGU_OUT + 5 * side as usize;
            d[input + 1] = side * row_step * lda;
            d[input + 2] = batch * a_plane;
            let col = if wide {
                engine_col + side * 256
            } else {
                d[input + 41] = (side + 2) * row_step * lda;
                d[input + 42] = batch * a_plane;
                engine_col
            };
            let b_col = if wide { col } else { col + side * 128 };
            let ports = if wide { 1..5 } else { 2..4 };
            for port in ports {
                let lane = if wide { (port + 2) % 4 } else { port - 2 };
                let i = input + 10 * port as usize;
                if trans_b {
                    d[i + 1] = (b_col + lane * 64) * ldb;
                } else {
                    d[i] = b_col + (lane / pack) * 64 * pack;
                    d[i + 1] = (lane % pack) * ldb;
                }
                d[i + 2] = batch * b_plane;
            }
            for port in 0..2 {
                let i = output + 10 * port as usize;
                d[i] = col + port * 128;
                d[i + 1] = if wide { 0 } else { side * row_step * ldc };
                d[i + 2] = batch * c_plane;
            }
        }
        d[135] = per_port - 1;
        d[136] = if trans_b { out_roi.min(64) } else { k / pack } - 1;
        d[157] = 2 * per_port - 1;

        let along_m = dims(1, 5, 1);
        let along_n = dims(5, u32::from(trans_b), 0);
        d[CONV] = (m_steps - 1) | ((n_steps - 1) << 8);
        d[CONV + 1] = along_m | (along_n << 16);
        d[CONV + 2] = dims(5, 5, 2) | dims(5, 5, 3) << 16;
        d[161] = dims(5, 5, 4);
        // MmeSBRepeat: repeatBMinus1 = m_steps - 1 (bits 15:8), repeatBMask = 0.
        d[163] = (m_steps - 1) << 8;
        d[164] = self.bias;
        d[165] = 4 | (4 << 8) | (4 << 16);
        Descriptor(d)
    }
}
