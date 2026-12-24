// SPDX-License-Identifier: MIT OR Apache-2.0
//! Independent integer and significand checks for the native FP32 batch.
use BLayout::{Kn, Nk};
use g2cf_mme_desc::{BLayout, DenseF32Batch, Fp32Matrix};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub const PAD: usize = 4096;
pub const SPACE: u64 = (2 * PAD + 264 * 128 * 128 * 4) as u64;

#[derive(Clone, Copy, Debug)]
pub struct Case {
    pub shape: [usize; 3],
    pub count: usize,
    pub layout: BLayout,
    pub gram: bool,
    pub at: bool,
}

pub fn cases(pilot: bool) -> Vec<Case> {
    let mut out = vec![];
    let mut add = |shape, count, layout, gram| {
        out.push(Case {
            shape,
            count,
            layout,
            gram,
            at: false,
        })
    };
    if pilot {
        add([128; 3], 1, Kn, false);
        add([128; 3], 48, Kn, false);
        add([64; 3], 9, Kn, false);
        add([64, 128, 64], 48, Nk, true);
        add([64, 128, 64], 48, Nk, false);
        add([128, 64, 64], 5, Nk, false);
    } else {
        for bits in 0..8 {
            let shape = std::array::from_fn(|i| 64 << ((bits >> i) & 1));
            for layout in [Kn, Nk] {
                // Every tail of the four- and eight-way hardware walks, plus
                // both sides of 64 and the last two supported counts.
                for count in [
                    1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 48, 63, 64, 65, 96, 192, 255, 256,
                ] {
                    add(shape, count, layout, false);
                }
            }
            if shape[0] == shape[2] {
                for count in [5, 48, 96, 192] {
                    add(shape, count, Nk, true);
                }
            }
        }
    }
    for i in 0..out.len() {
        let mut c = out[i];
        c.at = true;
        if c.gram {
            c.layout = Kn;
        }
        out.push(c);
    }
    out
}

pub(super) fn mix(mut v: u32) -> u32 {
    v ^= v >> 16;
    v = v.wrapping_mul(0x7feb_352d);
    v ^= v >> 15;
    v = v.wrapping_mul(0x846c_a68b);
    v ^ (v >> 16)
}

// Odd first product and even remaining products rule out signed zero.
// Every partial sum is bounded by 128*32*32, exactly representable.
fn integer(i: usize, first: bool, salt: u32) -> i32 {
    let v = mix(i as u32 ^ salt);
    let mag = 2 * (1 + (v & 15) as i32) - i32::from(first);
    if v & 0x2000 == 0 { mag } else { -mag }
}

pub(super) fn guard(stack: &[f32], count: usize, seed: u32) -> Vec<u8> {
    let plane = stack.len() / count;
    let tail = (8 - count % 8) % 8 * plane * 4;
    let mut data = vec![0; PAD * 2 + stack.len() * 4 + tail];
    let (head, rest) = data.split_at_mut(PAD);
    let (active, end) = rest.split_at_mut(stack.len() * 4);
    for (i, word) in head
        .chunks_exact_mut(4)
        .chain(end.chunks_exact_mut(4))
        .enumerate()
    {
        word.copy_from_slice(&mix(i as u32 ^ seed).to_le_bytes());
    }
    for (dst, x) in active.chunks_exact_mut(4).zip(stack) {
        dst.copy_from_slice(&x.to_le_bytes());
    }
    data
}

impl Case {
    pub fn plan(self, addresses: [u64; 3]) -> Result<DenseF32Batch> {
        let [m, k, n] = self.shape;
        let [a, b, c] = addresses;
        let v = |addr, sz: usize, cols: usize| {
            Fp32Matrix::new(addr, (4 * sz * self.count) as u64, cols as u32)
        };
        let bind = if self.at {
            DenseF32Batch::transposed_a
        } else {
            DenseF32Batch::new
        };
        Ok(bind(
            self.count as u32,
            self.shape.map(|x| x as u32),
            self.layout,
            v(a, m * k, if self.at { m } else { k }),
            v(
                if self.gram { a } else { b },
                k * n,
                if self.layout == Kn { n } else { k },
            ),
            v(c, m * n, n),
        )?)
    }

    pub fn panels(self, pass: usize) -> [Vec<u8>; 3] {
        let [m, k, n] = self.shape;
        let batch = self.count;
        let [mut a, mut b, mut c] = [m * k, k * n, m * n].map(|size| vec![0.0; size * batch]);
        let seed = if pass == 0 { 0xb607_7415 } else { 0x5e7c_b927 };
        for h in 0..batch {
            let a0 = h * m * k;
            let b0 = h * k * n;
            let c0 = h * m * n;
            let b_at = |z: usize, j: usize| {
                b0 + if self.layout == Kn {
                    z * n + j
                } else {
                    j * k + z
                }
            };
            if pass == 1 && !self.gram {
                // Exactly one nonzero multiplication per output. Even and
                // odd rows preserve low fraction bits from opposite inputs.
                let rich =
                    |i: usize| f32::from_bits(0x3f80_0001 | (mix(i as u32 ^ seed) & 0x807f_ffff));
                let power = |i: usize| if mix(i as u32) & 1 == 0 { 2.0 } else { -0.5 };
                for z in 0..k {
                    for j in 0..n {
                        let q = b_at(z, j);
                        b[q] = if z % 2 == 0 { rich(q) } else { power(q) };
                    }
                }
                for i in 0..m {
                    let z = (i * 31 + h * 7) % k;
                    let q = a0 + i * k + z;
                    a[q] = if z % 2 == 0 { power(q) } else { rich(q) };
                    for j in 0..n {
                        c[c0 + i * n + j] = a[q] * b[b_at(z, j)];
                    }
                }
            } else {
                let aa: Vec<_> = (0..m * k)
                    .map(|q| integer(a0 + q, q % k == 0, seed))
                    .collect();
                let mut bb = vec![0; k * n];
                for (i, &x) in aa.iter().enumerate() {
                    a[a0 + i] = x as f32 / 16.0;
                }
                for z in 0..k {
                    for j in 0..n {
                        let y = if self.gram {
                            aa[j * k + z]
                        } else {
                            integer(b0 + z * n + j, z == 0, !seed)
                        };
                        b[b_at(z, j)] = y as f32 / 16.0;
                        bb[z * n + j] = y;
                    }
                }
                for (i, row) in aa.chunks_exact(k).enumerate() {
                    let mut sums = [0_i32; 128];
                    for (&x, ys) in row.iter().zip(bb.chunks_exact(n)) {
                        for (sum, &y) in sums.iter_mut().zip(ys) {
                            *sum += x * y;
                        }
                    }
                    for j in 0..n {
                        c[c0 + i * n + j] = sums[j] as f32 / 256.0;
                    }
                }
            }
        }
        if self.at {
            for mat in a.chunks_exact_mut(m * k) {
                let original = mat.to_vec();
                for i in 0..m {
                    for z in 0..k {
                        mat[z * m + i] = original[i * k + z];
                    }
                }
            }
        }
        if self.gram {
            assert_eq!(a, b);
        }
        [
            guard(&a, batch, seed),
            guard(&b, batch, !seed),
            guard(&c, batch, seed ^ 0x4752_1045),
        ]
    }

    /// Residual and final FP32 sum in two more disjoint guarded stacks.
    pub fn sum(self, product: &[u8], pass: usize) -> [Vec<u8>; 2] {
        let [m, _, n] = self.shape;
        let size = self.count * m * n;
        let mut residual = Vec::with_capacity(size);
        let mut expected = Vec::with_capacity(size);
        for (i, word) in product[PAD..PAD + 4 * size].chunks_exact(4).enumerate() {
            let x = f32::from_le_bytes(word.try_into().unwrap());
            let y =
                f32::from_bits(0x3e80_0001 | (mix(i as u32 ^ (pass as u32 + 37)) & 0x807f_ffff));
            residual.push(y);
            expected.push(x + y);
        }
        [
            guard(&residual, self.count, 0x47e5_d986),
            guard(&expected, self.count, 0x3fa7_e4e9),
        ]
    }

    pub fn poison(self, expected: &[u8]) -> Vec<u8> {
        let mut bytes = expected.to_vec();
        let [m, _, n] = self.shape;
        for x in &mut bytes[PAD..PAD + self.count * m * n * 4] {
            *x = !*x;
        }
        bytes
    }
}

pub fn offline() -> Result<()> {
    let mut values = 0;
    for mut case in cases(false).into_iter().filter(|q| q.count == 5) {
        case.count = 3;
        let plan = case.plan([
            0x1001_6000_0000_0000,
            0x1001_6000_0200_0000,
            0x1001_6000_0400_0000,
        ])?;
        let [m, k, n] = case.shape;
        assert_eq!(plan.count(), 3);
        for pass in 0..2 {
            let [a, b, c] = case.panels(pass);
            let get = |v: &[u8], i: usize| {
                f64::from(f32::from_le_bytes(
                    v[PAD + 4 * i..PAD + 4 * i + 4].try_into().unwrap(),
                ))
            };
            let poison = case.poison(&c);
            for h in 0..3 {
                for i in 0..m {
                    for j in 0..n {
                        let sum: f64 = (0..k)
                            .map(|z| {
                                let x = get(
                                    &a,
                                    if case.at {
                                        (h * k + z) * m + i
                                    } else {
                                        (h * m + i) * k + z
                                    },
                                );
                                let y = if case.layout == Kn {
                                    get(&b, (h * k + z) * n + j)
                                } else {
                                    get(&b, (h * n + j) * k + z)
                                };
                                x * y
                            })
                            .sum();
                        let t = (h * m + i) * n + j;
                        assert_eq!(get(&c, t), sum);
                        assert_ne!(get(&poison, t), sum);
                        values += 1;
                    }
                }
            }
        }
    }
    println!("PASS offline FP64 checks values={values}");
    Ok(())
}
