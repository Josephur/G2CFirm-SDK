// SPDX-License-Identifier: MIT OR Apache-2.0
//! Guarded, deterministic qualification for the stock paired-page runner.
use super::*;
use crate::{golden::bf16, runtime::compute::geometry::sample};

struct Fixture {
    binding: Fp8Binding,
    a: Vec<u8>,
    b: Vec<u8>,
    expected: Vec<u8>,
}

// All generated FP8-143 values are normal signed eighths with exponent bias
// seven. Holding the bytes fixed exposes errors in either hardware bias.
fn encode(eighths: i32) -> u8 {
    let bits = (eighths as f32 * 0.125).to_bits();
    let exp = (bits >> 23 & 255) - 120;
    ((bits >> 24 & 128) | exp << 3 | (bits >> 20 & 7)) as u8
}

impl Fixture {
    fn new(
        dimensions: [u32; 3],
        b_layout: BLayout,
        biases: [u8; 2],
        output: Fp8Output,
        pitched: bool,
    ) -> Self {
        let [m, k, n] = dimensions.map(|x| x as usize);
        let (b_rows, b_width) = if b_layout == BLayout::Nk {
            (n, k)
        } else {
            (k, n)
        };
        let [pa, pb, pc] = if pitched { [3, 7, 11] } else { [0; 3] };
        let [lda, ldb, ldc] = [k + pa, b_width + pb, n + pc];
        let guard = GUARD as usize;
        let [x, y, z] = if pitched {
            [guard + 1, guard + 3, guard + 4]
        } else {
            [guard; 3]
        };
        let binding = Fp8Binding {
            dimensions,
            b_layout,
            offsets: [x, y, z].map(|v| v as u64),
            row_strides: [lda, ldb, ldc].map(|v| v as u32),
            biases,
            output,
        };
        let bytes = if output == Fp8Output::Bf16 { 2 } else { 4 };
        let mut a = vec![0x5a; x + m * lda + guard];
        let mut b = vec![0x5a; y + b_rows * ldb + guard];
        let mut expected = vec![POISON; z + bytes * m * ldc + guard];
        let mut seed = 0x7b12_8a5d;
        let mut left = vec![0; m * k];
        for row in 0..m {
            for p in 0..k {
                let v = sample(&mut seed);
                // Each exact dot has odd numerator over 64 and cannot
                // cancel to signed zero. 8192 * 15² fits in 21 bits.
                let a8 = if p == 0 {
                    v | 1
                } else {
                    v.signum() * (2 + (v.abs() % 7) * 2)
                };
                left[row * k + p] = a8;
                a[x + row * lda + p] = encode(a8);
            }
        }
        let mut sums = vec![0i32; m * n];
        let mut right = vec![0; n];
        for p in 0..k {
            for (col, value) in right.iter_mut().enumerate() {
                let v = sample(&mut seed);
                *value = if p == 0 { v | 1 } else { v };
                let offset = if b_layout == BLayout::Nk {
                    col * ldb + p
                } else {
                    p * ldb + col
                };
                b[y + offset] = encode(*value);
            }
            for (row, out) in sums.chunks_exact_mut(n).enumerate() {
                for (sum, r) in out.iter_mut().zip(&right) {
                    *sum += left[row * k + p] * r;
                }
            }
        }
        let scale = 2.0f32.powi(8 - i32::from(biases[0]) - i32::from(biases[1]));
        for (row, out) in sums.chunks_exact(n).enumerate() {
            for (col, &sum) in out.iter().enumerate() {
                let offset = z + bytes * (row * ldc + col);
                let value = sum as f32 * scale;
                let dst = &mut expected[offset..offset + bytes];
                match output {
                    Fp8Output::Bf16 => dst.copy_from_slice(&bf16(value).to_le_bytes()),
                    Fp8Output::Fp32 => dst.copy_from_slice(&value.to_le_bytes()),
                }
            }
        }
        Self {
            binding,
            a,
            b,
            expected,
        }
    }

    fn check(&self, actual: &[u8]) -> Result<()> {
        if actual.len() != self.expected.len() {
            return Err("wrong FP8 product readback length".into());
        }
        if let Some(i) = actual.iter().zip(&self.expected).position(|(a, b)| a != b) {
            let elem = if self.binding.output == Fp8Output::Fp32 {
                4
            } else {
                2
            };
            let offset = self.binding.offsets[2] as usize;
            let stride = self.binding.row_strides[2] as usize;
            let index = i.saturating_sub(offset) / elem;
            let (row, col) = (index / stride, index % stride);
            let [m, _, n] = self.binding.dimensions;
            if i < offset || row >= m as usize || col >= n as usize {
                return Err(format!("FP8 C guard changed at byte {i}").into());
            }
            let pos = offset + elem * index;
            return Err(format!(
                "FP8 C[{row},{col}] got {:02x?} expected {:02x?}",
                &actual[pos..pos + elem],
                &self.expected[pos..pos + elem],
            )
            .into());
        }
        Ok(())
    }

    // Independently decode the physical input bytes and walk sampled dots
    // at the edges and center. The fixture uses only normal finite inputs.
    fn verify_reference(&self) -> Result<()> {
        let decode = |v: u8, bias: u8| {
            let exponent = i32::from((v >> 3) & 15) - i32::from(bias) - 3;
            let magnitude = f32::from((v & 7) + 8) * 2.0f32.powi(exponent);
            if v & 0x80 == 0 { magnitude } else { -magnitude }
        };
        let [m, k, n] = self.binding.dimensions.map(|v| v as usize);
        let [lda, ldb, ldc] = self.binding.row_strides.map(|v| v as usize);
        let [x, y, z] = self.binding.offsets.map(|v| v as usize);
        let [ba, bb] = self.binding.biases;
        let bytes = if self.binding.output == Fp8Output::Bf16 {
            2
        } else {
            4
        };
        let poisoned = |data: &[u8]| data.iter().all(|&b| b == POISON);
        if !poisoned(&self.expected[..z])
            || !poisoned(&self.expected[z + bytes * m * ldc..])
            || !(0..m).all(|r| {
                poisoned(&self.expected[z + bytes * (r * ldc + n)..z + bytes * (r + 1) * ldc])
            })
        {
            return Err("FP8 CPU reference overwrote an output guard".into());
        }
        for row in [0, m / 2, m - 1] {
            for col in [0, n / 2, n - 1] {
                let (start, step) = match self.binding.b_layout {
                    BLayout::Nk => (y + col * ldb, 1),
                    BLayout::Kn => (y + col, ldb),
                };
                let mut dot = 0.0;
                for p in 0..k {
                    dot += decode(self.a[x + row * lda + p], ba)
                        * decode(self.b[start + p * step], bb);
                }
                let pos = z + bytes * (row * ldc + col);
                let matches = match self.binding.output {
                    Fp8Output::Fp32 => self.expected[pos..pos + 4] == dot.to_le_bytes(),
                    Fp8Output::Bf16 => self.expected[pos..pos + 2] == bf16(dot).to_le_bytes(),
                };
                if !matches {
                    return Err(format!("FP8 reference disagreement at [{row},{col}]").into());
                }
            }
        }
        Ok(())
    }
}

fn cases(smoke: bool, mut run: impl FnMut(&Fp8Request<'_>, &Fixture) -> Result<()>) -> Result<()> {
    // The first two cases give a short aligned and pitched smoke test.
    // The full sweep touches all bias pairs, both layouts, both stores and
    // all eight placements, with both logical-to-physical engine mappings.
    const SHAPES: &[([u32; 3], bool)] = &[
        ([4, 128, 1024], false),
        ([5, 128, 321], true),
        ([1, 128, 1], true),
        ([2, 128, 63], true),
        ([3, 256, 129], false),
        ([1, 512, 256], true),
        ([3, 512, 257], false),
        ([5, 256, 512], true),
        ([5, 128, 513], false),
        ([2, 128, 641], true),
        ([7, 512, 2051], false),
        ([65, 128, 1027], true),
        ([3, 256, 4097], false),
        ([1, 4096, 1153], true),
        ([1, 8192, 257], true),
        ([2048, 128, 1], false),
    ];
    let choices = [7, 11, 3, 15];
    let mut count = 0;
    for (i, &(shape, pitched)) in SHAPES
        .iter()
        .take(if smoke { 2 } else { SHAPES.len() })
        .enumerate()
    {
        let biases = [choices[i / 4], choices[i % 4]];
        for layout in [BLayout::Kn, BLayout::Nk] {
            for output in [Fp8Output::Bf16, Fp8Output::Fp32] {
                let f = Fixture::new(shape, layout, biases, output, pitched);
                f.verify_reference()?;
                let poison = vec![POISON; f.expected.len()];
                eprintln!(
                    "FP8 MKN={shape:?} {layout:?} {output:?} pitches={:?} biases={biases:?}",
                    f.binding.row_strides
                );
                for mask in 0..8 {
                    if smoke && !matches!(mask, 0 | 7) {
                        continue;
                    }
                    let placement = [1, 2, 4].map(|bit| {
                        if mask & bit != 0 {
                            Memory::Sram
                        } else {
                            Memory::Hbm
                        }
                    });
                    for swap_engines in [false, true] {
                        let request = Fp8Request {
                            buffers: [&f.a, &f.b, &poison],
                            placement,
                            binding: f.binding,
                            swap_engines,
                        };
                        run(&request, &f)
                            .map_err(|e| format!("FP8 {placement:?} swap={swap_engines}: {e}"))?;
                        count += 1;
                    }
                }
            }
        }
    }
    println!("PASS {count} FP8-143 products, no TPC scale dispatches");
    Ok(())
}

/// Build and inspect the qualification packets without accelerator access.
pub fn fp8_preflight(smoke: bool) -> Result<()> {
    let hbm = Arena::hbm(0x1001_6000_4000_0000, 32 << 20)?.backing();
    let sram = Arena::sram(SRAM_BYTES)?.backing();
    let shared = Arena::hbm(hbm.address() + (64 << 20), PAGE)?.backing();
    cases(smoke, |request, _| {
        let buffers = place(request.buffers, request.placement, hbm, sram, shared)?;
        let [ba, bb] = request.binding.biases;
        let bias = u32::from(ba) | (u32::from(bb) << 4);
        for page in request.pages(buffers)? {
            for d in page? {
                if d.words()[164] != bias || packets::mme_program(d.words())?.len() != 184 {
                    return Err("FP8 program shape or bias mismatch".into());
                }
            }
        }
        Ok(())
    })
}

/// Execute the guarded sweep on an exclusively leased stock Stage 5 card.
pub fn fp8_sweep(smoke: bool) -> Result<()> {
    with_session(|s| cases(smoke, |request, f| f.check(&s.run_fp8(request, true)?)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn guarded_reference_and_offline_smoke() {
        assert_eq!([1, 8, -15].map(encode), [0x20, 0x38, 0xbf]);
        let mut f = Fixture::new([2, 128, 5], BLayout::Nk, [3, 11], Fp8Output::Fp32, true);
        f.verify_reference().unwrap();
        f.b[f.binding.offsets[1] as usize] ^= 0x80;
        assert!(f.verify_reference().is_err());
        let mut out = f.expected.clone();
        for i in [
            0,
            f.binding.offsets[2] as usize,
            f.binding.offsets[2] as usize + 20,
            out.len() - 1,
        ] {
            out[i] ^= 1;
            assert!(f.check(&out).is_err());
            out[i] ^= 1;
        }
        fp8_preflight(true).unwrap();
    }
}
