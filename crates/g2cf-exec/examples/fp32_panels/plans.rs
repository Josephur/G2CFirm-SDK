// SPDX-License-Identifier: MIT OR Apache-2.0
//! Shapes, plans, operands and the host reference.
use g2cf_exec::packets::dag::Operation;
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp8Matrix, Fp32Gemm, Fp32Matrix, Gemm};
use g2cf_proto::mem_map::SRAM_BASE_ADDR;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Walk {
    pub height: u32,
    pub width: u32,
    pub hold: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm {
    /// 64-row tiles with an FP32 store.
    Tiles,
    /// The panel with an FP32 store.
    Fp32(Walk),
    /// The panel with a BF16 store.
    Bf16(Walk),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Case {
    pub shape: [u32; 3],
    pub fp8: bool,
    /// A in SRAM. B and C are always in HBM.
    pub sram: bool,
    /// FP8 exponent biases of A and B.
    pub bias: [u8; 2],
}

/// Bytes of a dense matrix with elements of the given size.
pub fn size(element: u64, rows: u32, columns: u32) -> u64 {
    element * u64::from(rows) * u64::from(columns)
}

impl Case {
    pub fn element(&self) -> u64 {
        if self.fp8 { 1 } else { 2 }
    }

    /// Bytes of A, B and C with an FP32 store.
    pub fn bytes(&self) -> [u64; 3] {
        let [m, k, n] = self.shape;
        let el = self.element();
        [size(el, m, k), size(el, n, k), size(4, m, n)]
    }

    /// The one-descriptor-per-block walk, holding A where that is accepted.
    pub fn best(&self) -> Walk {
        let [m, k, n] = self.shape;
        Walk {
            height: if m.is_multiple_of(512) { 512 } else { 256 },
            width: n.next_multiple_of(512).min(32768),
            hold: self.fp8 && k <= 5120,
        }
    }

    /// The walk of the constructor, then other heights, widths and holds.
    pub fn walks(&self) -> Vec<Walk> {
        let [m, k, n] = self.shape;
        let mut widths = vec![512, 1536, 8192, self.best().width, 32768];
        // At least one column loop per tile of the widest products.
        widths.retain(|&w| w == 512 || n <= 32768 || w >= 8192);
        widths.sort_unstable();
        widths.dedup();
        let mut out = vec![];
        for height in [256, 512] {
            for &width in &widths {
                for hold in [false, true] {
                    if m.is_multiple_of(height) && (!hold || (self.fp8 && k <= 5120)) {
                        out.push(Walk {
                            height,
                            width,
                            hold,
                        });
                    }
                }
            }
        }
        out
    }

    /// Whether the 64-row tiles take this reduction.
    pub fn tiled(&self) -> bool {
        self.shape[1] <= 8192
    }

    pub fn product(&self, arm: Arm, [a, b, c]: [u64; 3]) -> Result<Operation> {
        let [m, k, n] = self.shape;
        let bf = |at, rows, columns| Bf16Matrix::new(at, size(2, rows, columns), columns);
        let fa = Fp8Matrix::new(a, size(1, m, k), k, self.bias[0]);
        let fb = Fp8Matrix::new(b, size(1, n, k), k, self.bias[1]);
        let wide = Fp32Matrix::new(c, size(4, m, n), n);
        let missing = || format!("{arm:?} refused for {self:?}");
        Ok(match arm {
            Arm::Tiles => Operation::Fp32(if self.fp8 {
                Fp32Gemm::fp8_143(m, k, n, BLayout::Nk, fa, fb, wide)?
            } else {
                Fp32Gemm::new(m, k, n, BLayout::Nk, bf(a, m, k), bf(b, n, k), wide)?
            }),
            Arm::Fp32(w) => {
                let g = if self.fp8 {
                    Fp32Gemm::fp8_143_panel_nk(m, k, n, fa, fb, wide)?
                } else {
                    Fp32Gemm::bf16_panel_nk(m, k, n, bf(a, m, k), bf(b, n, k), wide)?
                };
                let g = g.with_panel_walk(w.height, w.width, w.hold);
                Operation::Fp32(g.ok_or_else(missing)?)
            }
            Arm::Bf16(w) => {
                let c = bf(c, m, n);
                let g = if self.fp8 {
                    Gemm::fp8_143_panel_nk(m, k, n, fa, fb, c)?
                } else {
                    Gemm::bf16_panel_nk(m, k, n, bf(a, m, k), bf(b, n, k), c)?
                };
                let g = g.with_panel_walk(w.height, w.width, w.hold);
                Operation::Gemm(g.ok_or_else(missing)?)
            }
        })
    }

    /// The same reduction over B stored as K rows of 256 columns, one
    /// split-row product for every 256 output columns. These take BF16
    /// reductions that the 64-row N×K tiles do not. Slice s of B and C
    /// starts at s × K × 512 and s × M × 1024 bytes.
    pub fn slices(&self, [a, b, c]: [u64; 3]) -> Result<Vec<Operation>> {
        let [m, k, n] = self.shape;
        let mut ops = vec![];
        for s in 0..n.div_ceil(256) {
            let width = (n - 256 * s).min(256);
            let g = Fp32Gemm::new(
                m,
                k,
                width,
                BLayout::Kn,
                Bf16Matrix::new(a, size(2, m, k), k),
                Bf16Matrix::new(b + size(512, s, k), size(2, k, width), width),
                Fp32Matrix::new(c + size(1024, s, m), size(4, m, width), width),
            )?;
            ops.push(Operation::Fp32(g.with_split_rows().ok_or("no split rows")?));
        }
        Ok(ops)
    }
}

pub fn tiles(op: &Operation) -> u32 {
    match op {
        Operation::Gemm(g) => g.tile_count(),
        Operation::Fp32(g) => g.tile_count(),
        Operation::DenseF32(g) => g.tile_count(),
        _ => 0,
    }
}

const fn case(shape: [u32; 3], fp8: bool, sram: bool) -> Case {
    Case {
        shape,
        fp8,
        sram,
        bias: [7; 2],
    }
}

pub fn checked() -> Vec<Case> {
    let bf16 = [
        [256, 1152, 2048],
        [512, 1152, 640],
        [1024, 1152, 2048],
        [1024, 2304, 4352],
        [1024, 8704, 1152],
        [1024, 4096, 1152],
        [1024, 128, 8192],
        // 768 rows.
        [768, 1152, 2048],
        [768, 4224, 1152],
        [768, 128, 640],
        // One and two column stripes, and other partial walks.
        [256, 128, 128],
        [512, 1152, 128],
        [1024, 8192, 256],
        [768, 2304, 384],
        // Long reductions.
        [256, 16384, 1152],
        [768, 12288, 640],
        [1024, 32768, 640],
        // More than 8192 columns.
        [256, 1152, 9216],
        [512, 256, 16384],
        [768, 384, 17408],
        [1024, 128, 33280],
        [1024, 128, 262144],
    ];
    let fp8 = [
        [256, 1152, 2048],
        [512, 1152, 640],
        [768, 1152, 2048],
        [1024, 2304, 4352],
        [1024, 5120, 1152],
        [1024, 128, 8192],
        [768, 4096, 384],
        [256, 128, 128],
        [512, 1152, 256],
        [1024, 8704, 1152],
        [512, 32768, 640],
        [512, 5120, 17408],
        [1024, 128, 262144],
    ];
    let mut out: Vec<_> = bf16.map(|s| case(s, false, false)).to_vec();
    out.extend(fp8.map(|s| case(s, true, false)));
    out.extend(
        [
            [256, 1152, 2048],
            [512, 8704, 1152],
            [1024, 8704, 1152],
            [1024, 1152, 9216],
        ]
        .map(|s| case(s, false, true)),
    );
    out.extend(
        [[256, 5120, 2048], [512, 5120, 17408], [1024, 8704, 1152]].map(|s| case(s, true, true)),
    );
    out
}

pub fn timed() -> Vec<Case> {
    let mut out: Vec<_> = [
        [256, 1152, 2048],
        [512, 1152, 640],
        [768, 1152, 2048],
        [1024, 1152, 2048],
        [1024, 2304, 4352],
        [1024, 4096, 1152],
        [1024, 8704, 1152],
        [1024, 128, 8192],
        [1024, 128, 16384],
    ]
    .map(|s| case(s, false, false))
    .to_vec();
    out.extend(
        [
            [256, 1152, 2048],
            [1024, 1152, 2048],
            [1024, 4096, 1152],
            [1024, 128, 8192],
        ]
        .map(|s| case(s, true, false)),
    );
    out.extend([[1024, 1152, 2048], [1024, 8704, 1152]].map(|s| case(s, false, true)));
    out
}

pub struct Rng(pub u32);
impl Rng {
    pub fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
    /// A finite value with a random sign and fraction, as BF16 or FP8-143
    /// bits. The exponents are those of FP8-143 at bias 7.
    fn value(&mut self, exponents: std::ops::Range<u32>, fp8: bool) -> u16 {
        let r = self.next() >> 4;
        let exponent = exponents.start + (r >> 8) % exponents.len() as u32;
        let sign = r >> 7 & 1;
        (if fp8 {
            sign << 7 | exponent << 3 | (r >> 20 & 7)
        } else {
            sign << 15 | (exponent + 120) << 7 | (r & 0x7f)
        }) as u16
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Data {
    /// Quarters from -1 to 1. Every partial sum is exact.
    Exact,
    /// Random signs, fractions and exponents.
    Mixed,
    /// Three of four products are large and cancel in pairs at random
    /// positions of K. The small rest alone forms the sum.
    Cancel,
}

impl Data {
    /// Dense A and B. The positions of K follow `order`.
    pub fn operands(self, case: &Case, order: &[u32], seed: u32) -> [Vec<u8>; 2] {
        let [m, k, n] = case.shape;
        let mut rng = Rng(seed);
        let k = k as usize;
        let mut row = vec![0u16; k];
        [(m, true), (n, false)].map(|(rows, left)| {
            let mut out = Vec::with_capacity(rows as usize * k * case.element() as usize);
            for _ in 0..rows {
                match self {
                    Data::Exact => row.fill_with(|| {
                        let r = rng.next() >> 8;
                        let quarters = (r % 5) as f32 / 4.0;
                        let v = if r >> 20 & 1 == 0 {
                            quarters
                        } else {
                            -quarters
                        };
                        encode(v, case.fp8)
                    }),
                    Data::Mixed => row.fill_with(|| rng.value(1..15, case.fp8)),
                    Data::Cancel => {
                        let flip = if case.fp8 { 0x80 } else { 0x8000 };
                        for (i, pair) in row.chunks_exact_mut(2).enumerate() {
                            if i % 4 == 3 {
                                pair.fill_with(|| rng.value(1..6, case.fp8));
                            } else {
                                let v = rng.value(9..15, case.fp8);
                                pair.copy_from_slice(&[v, v ^ if left { flip } else { 0 }]);
                            }
                        }
                    }
                }
                if case.fp8 {
                    out.extend(order.iter().map(|&p| row[p as usize] as u8));
                } else {
                    out.extend(order.iter().flat_map(|&p| row[p as usize].to_le_bytes()));
                }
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

/// Quarters of at most one, exactly.
fn encode(v: f32, fp8: bool) -> u16 {
    let bits = v.to_bits();
    if !fp8 {
        return (bits >> 16) as u16;
    }
    let sign = (bits >> 24 & 0x80) as u16;
    if v == 0.0 {
        return sign;
    }
    let exponent = (bits >> 23 & 0xff) as u16 + 7 - 127;
    sign | exponent << 3 | (bits >> 20 & 7) as u16
}

/// Normal values and zeros only.
pub fn decode(bytes: &[u8], fp8: bool) -> Vec<f32> {
    if fp8 {
        let one = |&x: &u8| {
            let x = u32::from(x);
            let (sign, exponent) = (x >> 7 << 31, x >> 3 & 15);
            if x & 0x7f == 0 {
                f32::from_bits(sign)
            } else {
                assert!(exponent != 0);
                f32::from_bits(sign | (exponent + 120) << 23 | (x & 7) << 20)
            }
        };
        bytes.iter().map(one).collect()
    } else {
        let one = |x: &[u8]| f32::from_bits(u32::from_le_bytes([0, 0, x[0], x[1]]));
        bytes.chunks_exact(2).map(one).collect()
    }
}

/// FP32 rounded to BF16, ties to even.
pub fn round(fp32: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(fp32.len() / 2);
    for x in fp32.chunks_exact(4) {
        let u = u32::from_le_bytes([x[0], x[1], x[2], x[3]]);
        let r = (u + 0x7fff + (u >> 16 & 1)) >> 16;
        out.extend_from_slice(&(r as u16).to_le_bytes());
    }
    out
}

/// Rows of K as K rows of 256 columns, one block after the other.
pub fn transposed(b: &[u8], [_, k, n]: [u32; 3]) -> Vec<u8> {
    let (k, n) = (k as usize, n as usize);
    let mut out = vec![0; b.len()];
    for (s, block) in out.chunks_mut(512 * k).enumerate() {
        let width = (n - 256 * s).min(256);
        for (j, row) in b[512 * s * k..].chunks_exact(2 * k).take(width).enumerate() {
            for (p, v) in row.chunks_exact(2).enumerate() {
                let at = 2 * (p * width + j);
                block[at..at + 2].copy_from_slice(v);
            }
        }
    }
    out
}

/// Rows of N out of the blocks of 256 columns of [Case::slices].
pub fn joined(c: &[u8], [m, _, n]: [u32; 3]) -> Vec<u8> {
    let (m, row) = (m as usize, 4 * n as usize);
    let mut out = vec![0; c.len()];
    for (s, block) in c.chunks(1024 * m).enumerate() {
        let width = (row - 1024 * s).min(1024);
        for (r, part) in block.chunks_exact(width).enumerate() {
            out[r * row + 1024 * s..][..width].copy_from_slice(part);
        }
    }
    out
}

/// The product of [Data::Exact] operands in FP32, or nothing for shapes
/// that would keep the card waiting. Sums stay below 2^24 sixteenths.
pub fn reference(case: &Case, [a, b]: &[Vec<u8>; 2]) -> Option<Vec<u8>> {
    let [m, k, n] = case.shape.map(|v| v as usize);
    if m * k * n > 22 << 30 {
        return None;
    }
    let quarters = |v: &[u8]| -> Vec<f32> {
        let v = decode(v, case.fp8);
        v.into_iter().map(|v| 4.0 * v).collect()
    };
    let (a, b) = (quarters(a), quarters(b));
    // The operands are encoded for bias 7. A lower bias makes them larger.
    let scale = 2f32.powi(10 - i32::from(case.bias[0]) - i32::from(case.bias[1]));
    let mut out = vec![0; 4 * m * n];
    let threads = std::thread::available_parallelism().map_or(1, |v| v.get().min(16));
    let rows = m.div_ceil(threads);
    std::thread::scope(|s| {
        for (a, out) in a.chunks(rows * k).zip(out.chunks_mut(4 * rows * n)) {
            let b = &b;
            s.spawn(move || {
                // Whole numbers of sixteenths, so any order gives this sum.
                for (j, b) in b.chunks_exact(k).enumerate() {
                    for (a, out) in a.chunks_exact(k).zip(out.chunks_exact_mut(4 * n)) {
                        let mut lanes = [0f32; 16];
                        for (a, b) in a.chunks_exact(16).zip(b.chunks_exact(16)) {
                            for ((s, a), b) in lanes.iter_mut().zip(a).zip(b) {
                                *s += a * b;
                            }
                        }
                        let sum = lanes.iter().sum::<f32>() * scale;
                        out[4 * j..4 * j + 4].copy_from_slice(&(sum + 0.0).to_le_bytes());
                    }
                }
            });
        }
    });
    Some(out)
}

pub fn offline() -> Result<()> {
    let hbm = 0x1001_6000_1000_0000;
    let mut plans = 0;
    for case in checked().into_iter().chain(timed()) {
        let a = if case.sram { SRAM_BASE_ADDR } else { hbm };
        let at = [a, hbm + (1 << 30), hbm + (4 << 30)];
        for walk in case.walks().into_iter().chain([case.best()]) {
            let pair = [Arm::Fp32(walk), Arm::Bf16(walk)].map(|arm| case.product(arm, at));
            let [Operation::Fp32(wide), Operation::Gemm(half)] = [&pair[0], &pair[1]].map(|p| {
                p.as_ref()
                    .unwrap_or_else(|e| panic!("{case:?} {walk:?}: {e}"))
            }) else {
                return Err("unexpected operation".into());
            };
            assert!(wide.is_panel());
            assert_eq!(wide.tile_count(), half.tile_count());
            assert_eq!(wide.requires_stock_tiling(), half.requires_stock_tiling());
            plans += 1;
        }
        assert_eq!(case.product(Arm::Tiles, at).is_ok(), case.tiled());
    }
    // The reference against plain FP64 sums, and the two reorderings.
    for fp8 in [false, true] {
        let small = case([256, 128, 640], fp8, false);
        let order = shuffled(128, 5);
        let inputs = Data::Exact.operands(&small, &order, 9);
        let c = decode_f32(&reference(&small, &inputs).ok_or("no reference")?);
        let [a, b] = inputs.each_ref().map(|v| decode(v, fp8));
        for (i, &c) in c.iter().enumerate() {
            let (a, b) = (&a[i / 640 * 128..][..128], &b[i % 640 * 128..][..128]);
            let sum: f64 = a
                .iter()
                .zip(b)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            assert_eq!(f64::from(c), sum);
        }
        for data in [Data::Mixed, Data::Cancel] {
            let [a, b] = data.operands(&small, &order, 9);
            let (a, b) = (decode(&a, fp8), decode(&b, fp8));
            let mut differ = 0;
            for (a, b) in a.chunks_exact(128).zip(b.chunks_exact(128)) {
                let terms = a.iter().zip(b).map(|(x, y)| x * y);
                let first: f32 = terms.clone().fold(0.0, |s, v| s + v);
                let last: f32 = terms.rev().fold(0.0, |s, v| s + v);
                differ += u32::from(first.to_bits() != last.to_bits());
            }
            println!("ORDER fp8={fp8} {data:?}: {differ}/256 host sums change");
            assert!(differ > 64);
        }
    }
    let shape = [2, 128, 640];
    let b: Vec<u8> = (0..2 * 128 * 640u32)
        .map(|i| (i * 7 + i / 251) as u8)
        .collect();
    let t = transposed(&b, shape);
    for (j, p) in [(0, 0), (255, 3), (256, 127), (639, 64)] {
        let (s, width) = (j / 256, if j < 512 { 256 } else { 128 });
        let at = 512 * s * 128 + 2 * (p * width + j % 256);
        assert_eq!(t[at..at + 2], b[2 * (j * 128 + p)..][..2]);
    }
    println!("PASS offline plans={plans}");
    Ok(())
}

pub fn decode_f32(v: &[u8]) -> Vec<f32> {
    let one = |x: &[u8]| f32::from_le_bytes([x[0], x[1], x[2], x[3]]);
    v.chunks_exact(4).map(one).collect()
}
