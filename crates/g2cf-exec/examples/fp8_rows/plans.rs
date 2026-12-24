// SPDX-License-Identifier: MIT OR Apache-2.0
//! Shapes, plans and operands.
use g2cf_exec::packets::dag::Operation;
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp8Matrix, Fp32Gemm, Fp32Matrix, Gemm};
use g2cf_proto::mem_map::SRAM_BASE_ADDR;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm {
    /// The ordinary 64-row tiles, in products of up to 2048 rows.
    Std,
    /// Separate products of a few rows, as a caller extends a sequence.
    Step(u32),
    Block(u32),
    Loop,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Case {
    pub shape: [u32; 3],
    pub fp32: bool,
    /// A, B and C in SRAM instead of HBM.
    pub sram: bool,
    /// Exponent biases of A and B.
    pub bias: [u8; 2],
}

impl Case {
    pub fn out_bytes(&self) -> u32 {
        if self.fp32 { 4 } else { 2 }
    }

    pub fn bytes(&self) -> [usize; 3] {
        let [m, k, n] = self.shape;
        [m * k, n * k, m * n * self.out_bytes()].map(|v| v as usize)
    }

    pub fn arms(&self, steps: bool) -> Vec<Arm> {
        let m = self.shape[0];
        let mut arms = vec![Arm::Std];
        if steps {
            arms.push(Arm::Step(32));
            if m <= 512 {
                arms.extend([Arm::Step(1), Arm::Step(7)]);
            }
        }
        if m <= 2048 {
            arms.extend([Arm::Block(128), Arm::Block(256)]);
        }
        arms.push(Arm::Block(512));
        if m >= 1024 && m.is_multiple_of(512) {
            arms.push(Arm::Loop);
        }
        arms
    }

    /// All products of one arm at the given bases.
    pub fn product(&self, arm: Arm, [a, b, c]: [u64; 3]) -> Result<Vec<Operation>> {
        let [m, k, n] = self.shape;
        let height = match arm {
            Arm::Std => 2048,
            Arm::Step(h) => h,
            _ => m,
        };
        let mut ops = vec![];
        for first in (0..m).step_by(height as usize) {
            let rows = height.min(m - first);
            let row = u64::from(n * self.out_bytes());
            let a = a + u64::from(first * k);
            let c = c + u64::from(first) * row;
            let a = Fp8Matrix::new(a, u64::from(rows * k), k, self.bias[0]);
            let b = Fp8Matrix::new(b, u64::from(n * k), k, self.bias[1]);
            let bytes = u64::from(rows) * row;
            let missing = || format!("{arm:?} refused for {self:?}");
            ops.push(if self.fp32 {
                let c = Fp32Matrix::new(c, bytes, n);
                let g = Fp32Gemm::fp8_143(rows, k, n, BLayout::Nk, a, b, c)?;
                let g = match arm {
                    Arm::Std | Arm::Step(_) => Some(g),
                    Arm::Block(h) => g.with_row_block(h),
                    Arm::Loop => g.with_row_loop(),
                };
                Operation::Fp32(g.ok_or_else(missing)?)
            } else {
                let c = Bf16Matrix::new(c, bytes, n);
                let g = Gemm::fp8_143(rows, k, n, BLayout::Nk, a, b, c)?;
                let g = match arm {
                    Arm::Std | Arm::Step(_) => Some(g),
                    Arm::Block(h) => g.with_row_block(h),
                    Arm::Loop => g.with_row_loop(),
                };
                Operation::Gemm(g.ok_or_else(missing)?)
            });
        }
        Ok(ops)
    }
}

pub fn tiles(op: &Operation) -> u32 {
    match op {
        Operation::Gemm(g) => g.tile_count(),
        Operation::Fp32(g) => g.tile_count(),
        _ => 0,
    }
}

/// Shapes of the timed series. The first ten rows are 4096 columns wide.
pub fn timed() -> Vec<Case> {
    let mut shapes = vec![];
    for k in [256, 512] {
        shapes.extend([512, 1024, 2048, 4096, 8192].map(|m| [m, k, 4096]));
    }
    shapes.extend([
        [2048, 128, 4096],
        [2048, 1024, 4096],
        [4096, 128, 128],
        [4096, 512, 512],
    ]);
    both(&shapes, false)
}

pub fn checked() -> Vec<Case> {
    let mut shapes = vec![];
    for k in [128, 256, 512, 1024] {
        // Clipped last blocks, one block, stacks and the narrow widths.
        shapes.extend([
            [96, k, 4096],
            [512, k, 4096],
            [800, k, 1536],
            [1536, k, 4096],
            [2048, k, 4096],
            [2560, k, 3584],
            [4096, k, 512],
            [1024, k, 128],
            [608, k, 256],
            [8192, k, 256],
        ]);
    }
    shapes.extend([384, 640, 768, 896].map(|k| [1024, k, 1024]));
    let mut cases = both(&shapes, false);
    cases.extend(both(&[[2048, 512, 2048], [800, 256, 4096]], true));
    cases
}

fn both(shapes: &[[u32; 3]], sram: bool) -> Vec<Case> {
    let stores = shapes
        .iter()
        .flat_map(|&s| [false, true].map(move |f| (s, f)));
    stores
        .map(|(shape, fp32)| Case {
            shape,
            fp32,
            sram,
            bias: [7; 2],
        })
        .collect()
}

pub struct Rng(pub u32);
impl Rng {
    pub fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
    /// A finite FP8-143 value with a random sign and fraction.
    fn value(&mut self, exponents: std::ops::Range<u32>) -> u8 {
        let r = self.next() >> 4;
        let exponent = exponents.start + (r >> 8) % exponents.len() as u32;
        ((r & 0x87) | exponent << 3) as u8
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Data {
    /// Quarters from -1 to 1. Every partial sum is exact.
    Exact,
    /// Any finite value, from the subnormals to 240.
    Mixed,
    /// Three of four products are large and cancel in pairs at random
    /// positions. The rest are small, so that they alone form the sum.
    Cancel,
}

impl Data {
    /// Dense A and B. K positions follow `order`.
    pub fn operands(self, [m, k, n]: [u32; 3], order: &[u32], seed: u32) -> [Vec<u8>; 2] {
        let mut rng = Rng(seed);
        let k = k as usize;
        let mut row = vec![0; k];
        [(m, true), (n, false)].map(|(rows, left)| {
            let mut out = Vec::with_capacity(rows as usize * k);
            for _ in 0..rows {
                match self {
                    Data::Exact => {
                        for v in &mut row {
                            let r = rng.next() >> 8;
                            let magnitude = [0, 0x28, 0x30, 0x34, 0x38][r as usize % 5];
                            *v = magnitude | (r >> 8 & 0x80) as u8;
                        }
                    }
                    Data::Mixed => row.fill_with(|| rng.value(0..15)),
                    Data::Cancel => {
                        for (i, pair) in row.chunks_exact_mut(2).enumerate() {
                            if i % 4 == 3 {
                                pair.fill_with(|| rng.value(0..6));
                            } else {
                                let v = rng.value(9..15);
                                pair.copy_from_slice(&[v, v ^ if left { 0x80 } else { 0 }]);
                            }
                        }
                    }
                }
                out.extend(order.iter().map(|&p| row[p as usize]));
            }
            out
        })
    }
}

/// A random permutation of the reduction positions.
pub fn shuffled(k: u32, seed: u32) -> Vec<u32> {
    let mut rng = Rng(seed);
    let mut order: Vec<_> = (0..k).collect();
    for i in (1..k as usize).rev() {
        order.swap(i, (rng.next() >> 3) as usize % (i + 1));
    }
    order
}

pub fn decode(x: u8) -> f32 {
    let (exponent, fraction) = (i32::from(x >> 3 & 15), f32::from(x & 7));
    let magnitude = if exponent == 0 {
        fraction / 512.0
    } else {
        (1.0 + fraction / 8.0) * 2f32.powi(exponent - 7)
    };
    if x & 0x80 == 0 { magnitude } else { -magnitude }
}

pub fn bf16(x: f32) -> [u8; 2] {
    let u = x.to_bits();
    (((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16).to_le_bytes()
}

/// The product of [Data::Exact] operands, rounded once for a BF16 store.
pub fn reference(case: &Case, [a, b]: &[Vec<u8>; 2]) -> Vec<u8> {
    let [_, k, n] = case.shape.map(|v| v as usize);
    // A lower bias makes every value of its operand larger.
    let scale = 2f32.powi(14 - i32::from(case.bias[0]) - i32::from(case.bias[1]));
    let quarters = |v: &[u8]| -> Vec<i32> { v.iter().map(|&v| (4.0 * decode(v)) as i32).collect() };
    let (a, b) = (quarters(a), quarters(b));
    let mut columns = vec![0; k * n];
    for (j, row) in b.chunks_exact(k).enumerate() {
        for (p, &v) in row.iter().enumerate() {
            columns[p * n + j] = v;
        }
    }
    let mut out = vec![0; case.bytes()[2]];
    let threads = std::thread::available_parallelism().map_or(1, |v| v.get().min(16));
    let rows = (case.shape[0] as usize).div_ceil(threads);
    let width = n * case.out_bytes() as usize;
    std::thread::scope(|s| {
        for (a, out) in a.chunks(rows * k).zip(out.chunks_mut(rows * width)) {
            let columns = &columns;
            s.spawn(move || {
                let mut sums = vec![0i32; n];
                for (a, out) in a.chunks_exact(k).zip(out.chunks_exact_mut(width)) {
                    sums.fill(0);
                    for (&q, line) in a.iter().zip(columns.chunks_exact(n)) {
                        for (s, &v) in sums.iter_mut().zip(line) {
                            *s += q * v;
                        }
                    }
                    for (&s, out) in sums.iter().zip(out.chunks_exact_mut(width / n)) {
                        let x = s as f32 / 16.0 * scale;
                        if out.len() == 4 {
                            out.copy_from_slice(&x.to_le_bytes());
                        } else {
                            out.copy_from_slice(&bf16(x));
                        }
                    }
                }
            });
        }
    });
    out
}

pub fn offline() -> Result<()> {
    let hbm = 0x1001_6000_1000_0000;
    let mut plans = 0;
    for case in checked().into_iter().chain(timed()) {
        let bases = if case.sram {
            [0, 2, 8].map(|v| SRAM_BASE_ADDR + (v << 20))
        } else {
            [0, 64, 128].map(|v| hbm + (v << 20))
        };
        for arm in case.arms(true) {
            for op in case.product(arm, bases)? {
                assert!(tiles(&op) > 0);
                plans += 1;
            }
        }
    }
    // The order-sensitive operands change under a plain host accumulation
    // when only the order of K changes.
    for data in [Data::Mixed, Data::Cancel] {
        for k in [128, 256, 512, 1024] {
            let [a, b] = data.operands([32, k, 32], &shuffled(k, 5), 9);
            let mut differ = 0;
            for a in a.chunks_exact(k as usize) {
                for b in b.chunks_exact(k as usize) {
                    let terms = a.iter().zip(b).map(|(&x, &y)| decode(x) * decode(y));
                    let first: f32 = terms.clone().fold(0.0, |s, v| s + v);
                    let last: f32 = terms.rev().fold(0.0, |s, v| s + v);
                    differ += u32::from(first.to_bits() != last.to_bits());
                }
            }
            println!("ORDER {data:?} K={k}: {differ}/1024 host sums change");
            assert!(differ > 256);
        }
    }
    chunks_offline()?;
    println!("PASS offline plans={plans}");
    Ok(())
}

fn chunks_offline() -> Result<()> {
    for fp32 in [false, true] {
        super::chunks::offline(fp32)?;
    }
    Ok(())
}
