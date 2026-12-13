// SPDX-License-Identifier: MIT OR Apache-2.0
//! Deterministic row-major host reference for the two-engine Gaudi 2 GEMM.
//! All A and C prefixes are complete matrices for the corresponding height.

use g2cf_mme_desc::Input;
use g2cf_proto::mme_indirect::fp8_143_bias;

const M: usize = g2cf_mme_desc::MAX_M as usize;
const K: usize = g2cf_mme_desc::K as usize;
const N: usize = g2cf_mme_desc::N as usize;
const DENSE: usize = 16;
const _: () = assert!(M == K && K.is_power_of_two());

/// Little-endian input and expected output bytes for the full height.
pub struct Golden {
    /// `[MAX_M, K]` in the selected input format.
    pub a: Vec<u8>,
    /// `[K, N]` in the selected input format.
    pub b: Vec<u8>,
    /// `[MAX_M, N]` in BF16, rounded once after FP32 accumulation.
    pub c: Vec<u8>,
}

// Finite normals here have at most 19 significant bits in each exact sum.
// Round to nearest with ties to even at the BF16 mantissa boundary.
pub(crate) fn bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

fn sample(state: &mut u32) -> u32 {
    // Fixed nonzero xorshift32 seed, with no dependence on host RNG state.
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

// Only signed nonzero multiples of 1/8, up to 15/8, enter this function.
// They are all exactly representable normal values in both input formats.
// Keep the E4M3 bytes fixed at bias 7 even when the descriptor bias changes.
fn encode(dst: &mut [u8], random: u32, eighths: u32) -> f32 {
    let magnitude = eighths as f32 * 0.125;
    let x = if random >> 31 == 0 {
        magnitude
    } else {
        -magnitude
    };
    if dst.len() == 2 {
        dst.copy_from_slice(&bf16(x).to_le_bytes());
    } else {
        let bits = x.to_bits();
        let sign = (bits >> 24) & 0x80;
        let exponent = ((bits >> 23) & 0xff) - (127 - 7);
        let fraction = (bits >> 20) & 7;
        dst[0] = (sign | (exponent << 3) | fraction) as u8;
    }
    x
}

fn scales(input: Input) -> (f32, f32) {
    match input {
        Input::Bf16 => (1., 1.),
        Input::Fp8_143 { bias_a, bias_b } => {
            fp8_143_bias(bias_a.into(), bias_b.into(), 0).expect("unsupported FP8-143 bias");
            let scale = |bias: u8| 2.0f32.powi(7 - i32::from(bias));
            (scale(bias_a), scale(bias_b))
        }
    }
}

impl Golden {
    /// Generate 16 dense decode rows followed by signed, permuted one-hot
    /// rows. The one-hot rows exercise arbitrary prefill tails and tile
    /// boundaries with one gather per row instead of a full 2048×2048×1024 GEMM.
    ///
    /// # Panics
    ///
    /// Panics if either FP8-143 bias is outside 3, 7, 11, 15.
    pub fn new(input: Input) -> Self {
        let (scale_a, scale_b) = scales(input);
        let bytes = input.bytes() as usize;
        let mut a = vec![0; M * K * bytes];
        let mut b = vec![0; K * N * bytes];
        let mut c = vec![0; M * N * 2];
        let mut state = 0x4a17_aa39;
        let mut weights = Vec::with_capacity(K * N);
        for (index, dst) in b.chunks_exact_mut(bytes).enumerate() {
            let r = sample(&mut state);
            let magnitude = if index < N {
                1 + 2 * (r % 8)
            } else {
                1 + r % 15
            };
            weights.push(encode(dst, r, magnitude) * scale_b);
        }
        for (row, out) in c.chunks_mut(N * 2).enumerate() {
            let src = &mut a[row * K * bytes..(row + 1) * K * bytes];
            let mut sum = [0f32; N];
            if row < DENSE {
                // The first product has odd numerator over 64. All later
                // products have even numerators, excluding cancellation to
                // zero. K * 15² < 2^19, so FP32 is exact in any tree order,
                // including after either power-of-two exponent adjustment.
                for (k, dst) in src.chunks_exact_mut(bytes).enumerate() {
                    let r = sample(&mut state);
                    let magnitude = if k == 0 {
                        1 + 2 * (r % 8)
                    } else {
                        2 + 2 * (r % 7)
                    };
                    let x = encode(dst, r, magnitude) * scale_a;
                    for (s, w) in sum.iter_mut().zip(&weights[k * N..(k + 1) * N]) {
                        *s += x * w;
                    }
                }
            } else {
                // Odd stride gives a permutation modulo the power-of-two K.
                let k = (row * 769 + 67) % K;
                let x = encode(&mut src[k * bytes..(k + 1) * bytes], sample(&mut state), 8);
                for (s, w) in sum.iter_mut().zip(&weights[k * N..(k + 1) * N]) {
                    *s = x * scale_a * w;
                }
            }
            for (dst, x) in out.chunks_mut(2).zip(sum) {
                dst.copy_from_slice(&bf16(x).to_le_bytes());
            }
        }
        Self { a, b, c }
    }

    /// Compare exactly the active BF16 output, excluding any guard rows.
    pub fn check(&self, rows: u32, actual: &[u8]) -> Result<(), String> {
        let rows = rows as usize;
        if !(1..=M).contains(&rows) {
            return Err(format!("invalid GEMM height {rows}"));
        }
        let len = rows * N * 2;
        if actual.len() != len {
            return Err(format!("C has {} bytes, expected {len}", actual.len()));
        }
        let expected = self
            .c
            .get(..len)
            .ok_or_else(|| format!("reference C has fewer than {len} bytes"))?;
        if expected == actual {
            return Ok(());
        }
        let index = expected
            .iter()
            .zip(actual)
            .position(|(x, y)| x != y)
            .unwrap()
            / 2;
        let word = |v: &[u8]| u16::from_le_bytes([v[2 * index], v[2 * index + 1]]);
        Err(format!(
            "C[{},{}] got {:#06x}, expected {:#06x}",
            index / N,
            index % N,
            word(actual),
            word(expected)
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Decode the actual wire bytes independently of the generator.
    fn operand(data: &[u8], i: usize, bias: Option<u8>) -> f32 {
        if let Some(bias) = bias {
            let bits = data[i];
            if bits == 0 {
                return 0.;
            }
            let exponent = i32::from((bits >> 3) & 15);
            assert!((1..15).contains(&exponent));
            let significand = 1. + f32::from(bits & 7) / 8.;
            let sign = if bits & 128 == 0 { 1. } else { -1. };
            sign * significand * 2f32.powi(exponent - i32::from(bias))
        } else {
            f32::from_le_bytes([0, 0, data[i * 2], data[i * 2 + 1]])
        }
    }

    fn check_reference(input: Input) -> Golden {
        let g = Golden::new(input);
        let bytes = input.bytes() as usize;
        assert_eq!(g.a.len(), M * K * bytes);
        assert_eq!(g.b.len(), K * N * bytes);
        assert_eq!(g.c.len(), M * N * 2);
        assert!(g.c.chunks(2).all(|w| w[1] & 0x7f != 0));
        let (bias_a, bias_b) = match input {
            Input::Bf16 => (None, None),
            Input::Fp8_143 { bias_a, bias_b } => (Some(bias_a), Some(bias_b)),
        };
        for row in [0, 1, 15, 16, 63, 64, 511, 512, 1023, 1536, 2047] {
            for col in [0, 127, 511, 512, 1023] {
                let dot = (0..K)
                    .map(|k| {
                        operand(&g.a, row * K + k, bias_a) * operand(&g.b, k * N + col, bias_b)
                    })
                    .sum::<f32>();
                assert_eq!(
                    operand(&g.c, row * N + col, None),
                    f32::from_bits(u32::from(bf16(dot)) << 16),
                    "{input:?} C[{row},{col}]"
                );
            }
        }
        g
    }

    #[test]
    fn bf16_rounds_ties_to_even_for_both_signs() {
        for (bits, want) in [
            (0x3f80_7fff, 0x3f80),
            (0x3f80_8000, 0x3f80),
            (0x3f80_8001, 0x3f81),
            (0x3f81_8000, 0x3f82),
            (0xbf81_8000, 0xbf82),
            (0xbfff_8000, 0xc000),
        ] {
            assert_eq!(bf16(f32::from_bits(bits)), want);
        }
    }

    #[test]
    fn bf16_dense_decode_and_permuted_prefill() {
        let g = check_reference(Input::Bf16);
        let mut seen = [false; K];
        for (row, a) in g.a.chunks(K * 2).enumerate() {
            let mut nz = (0..K).filter(|&k| operand(a, k, None) != 0.);
            if row < DENSE {
                assert_eq!(nz.count(), K);
            } else {
                let k = nz.next().unwrap();
                assert_eq!(operand(a, k, None).abs(), 1.);
                assert!(nz.next().is_none() && !seen[k]);
                seen[k] = true;
            }
        }
        for rows in (1..=16).chain([64, 511, 513, 1025, 2048]) {
            let active = &g.c[..rows * N * 2];
            g.check(rows as u32, active).unwrap();
        }
        assert!(g.check(0, &[]).is_err());
        assert!(g.check(M as u32 + 1, &g.c).is_err());
        assert!(g.check(1, &g.c).is_err());
        assert!(g.check(1, &g.c[..N * 2 - 1]).is_err());
        let mut wrong = g.c[..2 * N * 2].to_vec();
        wrong[(N + 99) * 2 + 1] ^= 1;
        assert!(g.check(2, &wrong).unwrap_err().contains("C[1,99]"));
    }

    #[test]
    fn descriptor_bias_alone_scales_fp8_results() {
        let neutral = check_reference(Input::Fp8_143 {
            bias_a: 7,
            bias_b: 7,
        });
        for (bias_a, bias_b, factor) in [(7, 3, 16.), (7, 11, 0.0625), (15, 7, 1. / 256.)] {
            let g = check_reference(Input::Fp8_143 { bias_a, bias_b });
            assert!(g.a == neutral.a && g.b == neutral.b);
            for i in [0, N + 2, 15 * N + 513, 16 * N, 512 * N, M * N - 1] {
                assert_eq!(
                    operand(&g.c, i, None),
                    operand(&neutral.c, i, None) * factor
                );
            }
        }
        for a in [3, 7, 11, 15] {
            for b in [3, 7, 11, 15] {
                let (sa, sb) = scales(Input::Fp8_143 {
                    bias_a: a,
                    bias_b: b,
                });
                assert_eq!(sa, operand(&[0x38], 0, Some(a)));
                assert_eq!(sb, operand(&[0x38], 0, Some(b)));
            }
        }
    }
}
