// SPDX-License-Identifier: MIT OR Apache-2.0
//! Shapes, plans and operands.
use g2cf_exec::packets::dag::Operation;
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp8Matrix, Fp32Gemm, Fp32Matrix, Gemm};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Checked FP8 exponent biases of A and B.
pub const BIASES: [[u8; 2]; 8] = [
    [7, 7],
    [3, 3],
    [3, 7],
    [7, 3],
    [11, 11],
    [15, 15],
    [3, 15],
    [15, 7],
];

/// Rows of B in every product.
pub const PAGE_ROWS: u32 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Walk {
    Std,
    Block(u32),
    Loop,
    Split,
    /// The flag holds B across the row loop.
    SplitLoop(bool),
    Halves,
}

/// `heads` heads of `width` columns, `rows` rows of A for each. A row of B
/// holds `pitch` elements, at least those of all heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub heads: u32,
    pub width: u32,
    pub rows: u32,
    pub pitch: u32,
}

impl Shape {
    pub fn columns(&self) -> u32 {
        self.heads * self.width
    }
    pub fn height(&self) -> u32 {
        self.heads * self.rows
    }
}

const fn shape(heads: u32, width: u32, rows: u32, pitch: u32) -> Shape {
    Shape {
        heads,
        width,
        rows,
        pitch,
    }
}

/// Joint products of one, eight and sixteen positions. Wider steps are
/// cut into two products of half the heads, or taken as one.
pub const JOINT: [Shape; 12] = [
    shape(8, 128, 4, 1024),
    shape(8, 128, 32, 1024),
    shape(4, 128, 64, 1024),
    shape(8, 128, 64, 1024),
    shape(4, 256, 6, 1024),
    shape(4, 256, 48, 1024),
    shape(2, 256, 96, 1024),
    shape(4, 256, 96, 1024),
    shape(2, 256, 8, 512),
    shape(2, 256, 64, 512),
    shape(2, 256, 128, 512),
    // The largest score reduction.
    shape(8, 256, 32, 2048),
];

/// Many rows of one head, out of rows of 1024 elements.
pub const PROMPT: [Shape; 4] = [
    shape(1, 128, 512, 1024),
    shape(1, 256, 512, 1024),
    shape(1, 128, 1024, 1024),
    shape(1, 256, 1024, 1024),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Product {
    pub shape: [u32; 3],
    pub layout: BLayout,
    pub fp8: bool,
    /// FP8 exponent biases of A and B.
    pub bias: [u8; 2],
    pub fp32: bool,
    /// Elements between the rows of B.
    pub ldb: u32,
    /// Byte addresses of A, B and C.
    pub at: [u64; 3],
}

impl Product {
    pub fn element(&self) -> u64 {
        if self.fp8 { 1 } else { 2 }
    }

    /// The checked plan, or `None` if the walk does not take the shape.
    pub fn plan(&self, walk: Walk) -> Result<Option<Operation>> {
        let [m, k, n] = self.shape;
        let [a, b, c] = self.at;
        let (rows, width) = match self.layout {
            BLayout::Nk => (n, k),
            BLayout::Kn => (k, n),
        };
        let size = |rows: u32, step: u32| u64::from(rows) * u64::from(step);
        let used = size(rows - 1, self.ldb) + u64::from(width);
        let el = self.element();
        let bf = |at, elements, step| Bf16Matrix::new(at, 2 * elements, step);
        let byte = |at, elements, step, bias| Fp8Matrix::new(at, elements, step, bias);
        let [bias_a, bias_b] = self.bias;
        assert!(a % 128 == 0 && b % 128 == 0 && c % 128 == 0 && el * used > 0);
        if self.fp32 {
            let c = Fp32Matrix::new(c, 4 * size(m, n), n);
            let g = if self.fp8 {
                let a = byte(a, size(m, k), k, bias_a);
                let b = byte(b, used, self.ldb, bias_b);
                Fp32Gemm::fp8_143(m, k, n, self.layout, a, b, c)?
            } else {
                let (a, b) = (bf(a, size(m, k), k), bf(b, used, self.ldb));
                Fp32Gemm::new(m, k, n, self.layout, a, b, c)?
            };
            let g = match walk {
                Walk::Std => Some(g),
                Walk::Block(rows) => g.with_row_block(rows),
                Walk::Loop => g.with_row_loop(),
                Walk::Split => g.with_split_rows(),
                Walk::SplitLoop(keep) => g.with_split_loop(keep),
                Walk::Halves => g.with_diagonal_halves(),
            };
            return Ok(g.map(Operation::Fp32));
        }
        let c = bf(c, size(m, n), n);
        let g = if self.fp8 {
            let a = byte(a, size(m, k), k, bias_a);
            let b = byte(b, used, self.ldb, bias_b);
            Gemm::fp8_143(m, k, n, self.layout, a, b, c)?
        } else {
            let (a, b) = (bf(a, size(m, k), k), bf(b, used, self.ldb));
            let long = k > 1024;
            let build = if long {
                Gemm::bf16_long_nk
            } else {
                Gemm::bf16_nk
            };
            build(m, k, n, a, b, c)?
        };
        let g = match walk {
            Walk::Std => Some(g),
            Walk::Block(rows) => g.with_row_block(rows),
            Walk::Loop => g.with_row_loop(),
            Walk::Halves => g.with_diagonal_halves(),
            Walk::Split | Walk::SplitLoop(_) => None,
        };
        Ok(g.map(Operation::Gemm))
    }
}

pub fn tiles(op: &Operation) -> u32 {
    match op {
        Operation::Gemm(g) => g.tile_count(),
        Operation::Fp32(g) => g.tile_count(),
        _ => 0,
    }
}

pub struct Rng(pub u32);
impl Rng {
    pub fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
    pub fn bytes(&mut self, len: usize) -> Vec<u8> {
        let words = (0..len.div_ceil(4)).flat_map(|_| self.next().to_le_bytes());
        words.take(len).collect()
    }
    /// Finite values of either sign and random fractions over six octaves.
    pub fn values(&mut self, elements: usize, fp8: bool) -> Vec<u8> {
        let mut out = Vec::with_capacity(elements * 2);
        for _ in 0..elements {
            let r = self.next() >> 3;
            let octave = (r >> 12) % 6;
            if fp8 {
                out.push(((r & 0x87) | (4 + octave) << 3) as u8);
            } else {
                let bits = (r & 0x807f) | (124 + octave) << 7;
                out.extend((bits as u16).to_le_bytes());
            }
        }
        out
    }
}

/// `width` bytes from byte `from` of each row of `pitch` bytes.
pub fn gather(rows: &[u8], pitch: usize, from: usize, width: usize) -> Vec<u8> {
    let part = |row: &[u8]| row[from..from + width].to_vec();
    rows.chunks_exact(pitch).flat_map(part).collect()
}

/// BF16, and FP8 at each pair of [BIASES].
pub fn formats() -> impl Iterator<Item = (bool, [u8; 2])> {
    let fp8 = BIASES.into_iter().map(|bias| (true, bias));
    std::iter::once((false, [7; 2])).chain(fp8)
}

pub fn offline() -> Result<()> {
    let base = 0x1001_6000_1000_0000;
    let at = [0u64, 1, 2].map(|v| base + (v << 30));
    let mut plans = 0;
    for s in JOINT {
        for (fp8, bias) in formats() {
            for (layout, dims, fp32) in [
                (BLayout::Nk, [s.height(), s.columns(), PAGE_ROWS], false),
                (BLayout::Nk, [s.height(), s.columns(), PAGE_ROWS], true),
                (BLayout::Kn, [s.height(), PAGE_ROWS, s.columns()], true),
            ] {
                let p = Product {
                    shape: dims,
                    layout,
                    fp8,
                    bias,
                    fp32,
                    ldb: s.pitch,
                    at,
                };
                if layout == BLayout::Kn && s.columns() > 1024 {
                    assert!(p.plan(Walk::Halves)?.is_none());
                    continue;
                }
                let halves = p.plan(Walk::Halves)?.ok_or("halves refused")?;
                assert_eq!(tiles(&halves), s.height().div_ceil(256));
                plans += 1;
            }
        }
    }
    println!("PASS offline plans={plans}");
    Ok(())
}
