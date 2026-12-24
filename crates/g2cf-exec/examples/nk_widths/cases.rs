// SPDX-License-Identifier: MIT OR Apache-2.0
//! Shapes, inputs and the exact integer reference.
use g2cf_mme_desc::{Bf16Matrix, Fp8Matrix, Gemm};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub const ROWS: usize = 512;
const BASIS: usize = 32;

/// K and N of the listed products. The last three are the wide ones.
pub const LISTED: [(usize, usize); 17] = [
    (3840, 4096),
    (3840, 2048),
    (3840, 15360),
    (4096, 3840),
    (15360, 3840),
    (8192, 5376),
    (21504, 5376),
    (2560, 2560),
    (2560, 512),
    (2560, 10240),
    (1536, 1536),
    (1536, 256),
    (1536, 6144),
    (1536, 12288),
    (3840, 262144),
    (2560, 262144),
    (1536, 262144),
];
pub const WIDE: usize = 14;

/// The FP8-143 list. Four shapes need no padding and act as controls.
/// The last three are the wide ones.
pub const FP8_LISTED: [(usize, usize); 29] = [
    (3840, 512),
    (3840, 2048),
    (3840, 4096),
    (3840, 8192),
    (3840, 15360),
    (4096, 3840),
    (8192, 3840),
    (15360, 3840),
    (8192, 5376),
    (16384, 5376),
    (21504, 5376),
    (2560, 512),
    (2560, 2048),
    (2560, 4096),
    (2560, 10240),
    (2048, 2560),
    (4096, 2560),
    (10240, 2560),
    (1536, 256),
    (1536, 512),
    (1536, 2048),
    (1536, 4096),
    (1536, 6144),
    (2048, 1536),
    (4096, 1536),
    (6144, 1536),
    (3840, 262144),
    (2560, 262144),
    (1536, 262144),
];
type Shapes = &'static [(usize, usize)];
/// Listed shapes, split before the wide ones.
pub fn listed(fp8: bool) -> (Shapes, Shapes) {
    if fp8 {
        FP8_LISTED.split_at(FP8_LISTED.len() - 3)
    } else {
        LISTED.split_at(WIDE)
    }
}

/// Exact FP8-143 bytes of BF16 values with up to four significant bits.
pub fn fp8(bf16: &[u8], bias: u8) -> Vec<u8> {
    bf16.chunks_exact(2)
        .map(|x| {
            let v = u16::from_le_bytes([x[0], x[1]]);
            let sign = (v >> 8) as u8 & 0x80;
            if v & 0x7fff == 0 {
                return sign;
            }
            let exponent = i32::from(v >> 7 & 0xff) - 127 + i32::from(bias);
            assert!(v & 0xf == 0 && (1..15).contains(&exponent));
            sign | (exponent as u8) << 3 | (v >> 4 & 7) as u8
        })
        .collect()
}

fn mix(mut v: u32) -> u32 {
    v ^= v >> 16;
    v = v.wrapping_mul(0x7feb_352d);
    v ^= v >> 15;
    v = v.wrapping_mul(0x846c_a68b);
    v ^ (v >> 16)
}
/// A nonzero multiple of 1/8 with magnitude below 2, in eighths.
fn eighths(i: usize, salt: u32) -> i32 {
    let v = mix(i as u32 ^ salt);
    let mag = 1 + (v % 15) as i32;
    if v >> 31 == 0 { mag } else { -mag }
}
/// `v` in units of 2^-shift, rounded once to BF16 with ties to even.
/// Every |v| stays below 2^24, so FP32 holds each partial sum exactly.
fn bf16(v: i32, shift: i32) -> u16 {
    assert!(v.unsigned_abs() < 1 << 24);
    let bits = (v as f32 * 2f32.powi(-shift)).to_bits();
    let (q, rem) = (bits >> 16, bits & 0xffff);
    (q + u32::from(rem > 0x8000 || (rem == 0x8000 && q & 1 == 1))) as u16
}
fn bytes(row: impl IntoIterator<Item = u16>) -> Vec<u8> {
    row.into_iter().flat_map(u16::to_le_bytes).collect()
}

/// Dense A rows and a B made of dense basis rows with three replaced
/// elements per output column, always including the last one. A quarter
/// of the basis is zero, so those outputs keep every replaced bit.
pub struct Data {
    pub k: usize,
    pub n: usize,
    a: Vec<i32>,
    basis: Vec<i32>,
    basis_bytes: Vec<Vec<u8>>,
    /// Exact sums of each A row with each basis row.
    sums: Vec<i32>,
}

impl Data {
    pub fn new(k: usize, n: usize, seed: u32) -> Self {
        Self::with_rows(ROWS, k, n, seed)
    }
    pub fn with_rows(rows: usize, k: usize, n: usize, seed: u32) -> Self {
        let a: Vec<_> = (0..rows * k).map(|i| eighths(i, seed)).collect();
        let basis: Vec<_> = (0..BASIS * k)
            .map(|i| {
                if (i / k).is_multiple_of(4) {
                    0
                } else {
                    eighths(i, !seed)
                }
            })
            .collect();
        let sums = a
            .chunks_exact(k)
            .flat_map(|x| {
                basis
                    .chunks_exact(k)
                    .map(|y| x.iter().zip(y).map(|(x, y)| x * y).sum())
            })
            .collect();
        let basis_bytes = basis
            .chunks_exact(k)
            .map(|row| bytes(row.iter().map(|&v| bf16(v, 3))))
            .collect();
        Self {
            k,
            n,
            a,
            basis,
            basis_bytes,
            sums,
        }
    }
    fn column(&self, j: usize) -> (usize, [(usize, i32); 3]) {
        let mut at = [self.k - 1, mix(j as u32) as usize % self.k, j % self.k];
        // Keep the positions distinct so that each replacement counts once.
        while at[1] == at[0] {
            at[1] = (at[1] + 1) % self.k;
        }
        while at[2] == at[0] || at[2] == at[1] {
            at[2] = (at[2] + 1) % self.k;
        }
        let base = mix(j as u32 ^ 0x51ed) as usize % BASIS;
        (
            base,
            std::array::from_fn(|i| (at[i], eighths(3 * j + i, 0xb00f))),
        )
    }
    /// The first `rows` rows of A with `width >= K` columns.
    pub fn a(&self, rows: usize, width: usize) -> Vec<u8> {
        self.a[..rows * self.k]
            .chunks_exact(self.k)
            .flat_map(|row| {
                let pad = std::iter::repeat_n(0, width - self.k);
                bytes(row.iter().map(|&v| bf16(v, 3)).chain(pad))
            })
            .collect()
    }
    /// B rows starting at `first`, with zeros past N and past K.
    pub fn b(&self, first: usize, rows: usize, width: usize) -> Vec<u8> {
        let mut out = vec![0; 2 * rows * width];
        for (j, row) in (first..self.n.min(first + rows)).zip(out.chunks_exact_mut(2 * width)) {
            let (base, items) = self.column(j);
            row[..2 * self.k].copy_from_slice(&self.basis_bytes[base]);
            for (p, v) in items {
                row[2 * p..2 * p + 2].copy_from_slice(&bf16(v, 3).to_le_bytes());
            }
        }
        out
    }
    /// Exact C, rounded once, with `width >= N` columns. Padding is zero.
    pub fn c(&self, rows: usize, width: usize) -> Vec<u8> {
        self.scaled_c(rows, width, 0)
    }
    /// The same times 2^`up`.
    pub fn scaled_c(&self, rows: usize, width: usize, up: i32) -> Vec<u8> {
        let columns: Vec<_> = (0..self.n)
            .map(|j| {
                let (base, items) = self.column(j);
                (
                    base,
                    items.map(|(p, v)| (p, v - self.basis[base * self.k + p])),
                )
            })
            .collect();
        let mut out = vec![0; 2 * rows * width];
        let threads = 8;
        std::thread::scope(|s| {
            for (t, part) in out
                .chunks_mut(2 * width * rows.div_ceil(threads))
                .enumerate()
            {
                let columns = &columns;
                s.spawn(move || {
                    for (r, row) in part.chunks_exact_mut(2 * width).enumerate() {
                        let i = t * rows.div_ceil(threads) + r;
                        let a = &self.a[i * self.k..][..self.k];
                        let sums = &self.sums[i * BASIS..][..BASIS];
                        for ((base, items), dst) in columns.iter().zip(row.chunks_exact_mut(2)) {
                            let v = sums[*base] + items.iter().map(|&(p, d)| a[p] * d).sum::<i32>();
                            dst.copy_from_slice(&bf16(v, 6 - up).to_le_bytes());
                        }
                    }
                });
            }
        });
        out
    }
}

/// Smallest K and N of the original walks that hold this product.
pub fn padded(k: usize, n: usize) -> (usize, usize) {
    (k.max(4096), n.next_multiple_of(512))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Walk {
    Long,
    Repeated(u32),
    Tall,
    Panel(u32, u32),
    /// A panel that keeps A in the scratch buffers. FP8-143 only.
    Held(u32, u32),
}
impl Walk {
    /// Rows of one panel, or 0 for a walk without panels.
    pub fn height(self) -> usize {
        match self {
            Walk::Panel(rows, _) | Walk::Held(rows, _) => rows as usize,
            _ => 0,
        }
    }
}

impl Walk {
    /// `biases` of A and B select FP8-143 inputs.
    pub fn plan(
        self,
        [m, k, n]: [usize; 3],
        [a, b, c]: [u64; 3],
        biases: Option<[u8; 2]>,
    ) -> Result<Option<Gemm>> {
        let v = |at, r: usize, w: usize| Bf16Matrix::new(at, (2 * r * w) as u64, w as u32);
        let (va, vb, c) = (v(a, m, k), v(b, n, k), v(c, m, n));
        let q = |at, r: usize, bias| Fp8Matrix::new(at, (r * k) as u64, k as u32, bias);
        let (rows, columns) = (m, n);
        let (qa, qb) = (|bias| q(a, rows, bias), |bias| q(b, columns, bias));
        let [m, k, n] = [m, k, n].map(|x| x as u32);
        if let Self::Panel(h, w) | Self::Held(h, w) = self {
            let g = match biases {
                None => Gemm::bf16_panel_nk(m, k, n, va, vb, c)?,
                Some([x, y]) => Gemm::fp8_143_panel_nk(m, k, n, qa(x), qb(y), c)?,
            };
            return Ok(g.with_panel_walk(h, w, matches!(self, Self::Held(..))));
        }
        let g = match biases {
            None => Gemm::bf16_long_nk(m, k, n, va, vb, c)?,
            Some([x, y]) => Gemm::fp8_143_long_nk(m, k, n, qa(x), qb(y), c)?,
        };
        Ok(match self {
            Self::Repeated(w) => g.with_repeated_nk(w),
            Self::Tall => g.with_tall_nk(),
            _ => Some(g),
        })
    }
}

pub fn walks(m: usize, fp8: bool) -> Vec<Walk> {
    use Walk::*;
    let mut v = match m {
        0..=16 => vec![Long, Repeated(2048), Repeated(32768)],
        17..=127 | 129..=255 => vec![Long],
        128 => vec![Long, Tall],
        256 => vec![Long, Tall, Panel(256, 512), Panel(256, 4096)],
        _ => vec![
            Panel(256, 512),
            Panel(256, 1536),
            Panel(512, 512),
            Panel(512, 8192),
            Panel(512, 32768),
        ],
    };
    if fp8 && m >= 256 {
        v.extend([Held(256, 4096), Held(m as u32, 8192)]);
    }
    v
}

/// Compare the reference with a direct FP64 dot product of the stored bits.
pub fn offline() -> Result<()> {
    let get = |v: &[u8], i: usize| {
        let bits = u16::from_le_bytes([v[2 * i], v[2 * i + 1]]);
        f64::from(f32::from_bits(u32::from(bits) << 16))
    };
    let mut values = 0;
    for (k, n) in [(128, 128), (1536, 256), (2560, 640), (4224, 896)] {
        for seed in [7, !7] {
            let d = Data::new(k, n, seed);
            let (kk, nn) = padded(k, n);
            let rows = 9;
            for (w, cols) in [(k, n), (kk, nn)] {
                let (a, b, c) = (d.a(rows, w), d.b(0, cols, w), d.c(rows, cols));
                for i in 0..rows {
                    for j in 0..cols {
                        let sum: f64 = (0..w)
                            .map(|p| get(&a, i * w + p) * get(&b, j * w + p))
                            .sum();
                        // Pick the closer of the two BF16 neighbours, ties to even.
                        let q = (sum as f32).to_bits() >> 16;
                        let [lo, hi] = [q, q + 1].map(|q| f64::from(f32::from_bits(q << 16)));
                        let (below, above) = ((sum - lo).abs(), (hi - sum).abs());
                        let down = below < above || (below == above && q.is_multiple_of(2));
                        let want = if down { lo } else { hi };
                        assert_eq!(get(&c, i * cols + j), want, "{k} {n} {i} {j}");
                        values += 1;
                    }
                }
            }
        }
    }
    let mut plans = 0;
    let at = [0, 8 << 30, 64 << 30].map(|x| 0x1001_6000_0000_0000 + x);
    for bias in [None, Some([7; 2]), Some([3, 15])] {
        let (listed, wide) = listed(bias.is_some());
        for &(k, n) in listed.iter().chain(wide) {
            for m in (1..=16).chain([33, 100, 128, 200, 256, 512, 768, 1024]) {
                for walk in walks(m, bias.is_some()) {
                    let (kk, nn) = padded(k, n);
                    // The control must itself fit the original widths.
                    assert!((4096..=32768).contains(&kk) && nn.is_multiple_of(512));
                    plans += usize::from(walk.plan([m, k, n], at, bias)?.is_some());
                }
            }
        }
    }
    println!("PASS offline values={values} plans={plans}");
    Ok(())
}
