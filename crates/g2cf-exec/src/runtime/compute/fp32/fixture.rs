// SPDX-License-Identifier: MIT OR Apache-2.0
//! Standalone qualification only. The runner takes caller-supplied bindings.
use super::super::geometry::{sample, store};
use super::*;
use BLayout::{Kn, Nk};
use Memory::{Hbm, Sram};

struct Fixture {
    a: Vec<u8>,
    b: Vec<u8>,
    expected: Vec<u8>,
    bindings: Vec<Fp32Binding>,
}

impl Fixture {
    fn new(batch: usize, dimensions: [u32; 3], b_layout: BLayout, padding: [u32; 3]) -> Self {
        let [_, k, n] = dimensions;
        let [pa, pb, pc] = padding;
        let b_width = if b_layout == Nk { k } else { n };
        let row_strides = [k + pa, b_width + pb, n + pc];
        let [m, k, n] = dimensions.map(|v| v as usize);
        let [lda, ldb, ldc] = row_strides.map(|v| v as usize);
        let b_rows = if b_layout == Nk { n } else { k };
        let mut a = Vec::new();
        let mut b = Vec::new();
        let mut expected = vec![POISON; GUARD as usize];
        let mut bindings = Vec::new();
        for member in 0..batch {
            let offsets = [a.len() as u64, b.len() as u64, expected.len() as u64];
            bindings.push(Fp32Binding {
                dimensions,
                b_layout,
                offsets,
                row_strides,
            });
            let [x, y, z] = offsets.map(|v| v as usize);
            a.resize(x + 2 * m * lda, 0x5a);
            b.resize(y + 2 * b_rows * ldb, 0x5a);
            expected.resize(z + 4 * m * ldc + GUARD as usize, POISON);
            let mut seed = 0x7b12_8a5d ^ member as u32;
            let mut left = vec![0; m * k];
            for row in 0..m {
                for p in (0..k).step_by(2) {
                    let v = match p {
                        0 => 16,
                        2 => 1,
                        _ => sample(&mut seed),
                    };
                    left[row * k + p] = v;
                    left[row * k + p + 1] = -v;
                    store(&mut a[x..], row * lda + p, v as f32 / 8.0);
                    store(&mut a[x..], row * lda + p + 1, -(v as f32) / 8.0);
                }
            }
            // Signed eighths. Identical B pairs cancel opposing A terms.
            // Column 0 retains 257/64 (BF16 would store 4), column 1 is zero.
            // Absolute sums in units of 1/64 fit in 22 significant bits.
            let mut right = vec![0; n];
            let mut sums = vec![0i32; m * n];
            for p in 0..k {
                for (col, v) in right.iter_mut().enumerate() {
                    if col == 0 && p < 4 {
                        *v = [16, 0, 1, 0][p];
                    } else if col >= 2 || p % 2 == 0 {
                        *v = sample(&mut seed);
                    }
                    let index = if b_layout == Nk {
                        col * ldb + p
                    } else {
                        p * ldb + col
                    };
                    store(&mut b[y..], index, *v as f32 / 8.0);
                }
                for (row, out) in sums.chunks_exact_mut(n).enumerate() {
                    for (sum, v) in out.iter_mut().zip(&right) {
                        *sum += left[row * k + p] * v;
                    }
                }
            }
            for (row, out) in sums.chunks_exact(n).enumerate() {
                for (col, &sum) in out.iter().enumerate() {
                    let i = z + 4 * (row * ldc + col);
                    expected[i..i + 4].copy_from_slice(&(sum as f32 / 64.0).to_le_bytes());
                }
            }
        }
        Self {
            a,
            b,
            expected,
            bindings,
        }
    }

    fn check(&self, actual: &[u8]) -> Result<()> {
        if self.expected.len() != actual.len() {
            return Err("wrong FP32 readback length".into());
        }
        let mut end = 0;
        for (member, binding) in self.bindings.iter().enumerate() {
            let [m, _, n] = binding.dimensions;
            for row in 0..m {
                let start =
                    binding.offsets[2] as usize + 4 * (row * binding.row_strides[2]) as usize;
                if actual[end..start] != self.expected[end..start] {
                    return Err(
                        format!("FP32 guard changed before member {member} row {row}").into(),
                    );
                }
                end = start + 4 * n as usize;
                for i in (start..end).step_by(4) {
                    let bits = |buf: &[u8]| u32::from_le_bytes(buf[i..i + 4].try_into().unwrap());
                    let (got, want) = (bits(actual), bits(&self.expected));
                    if got != want {
                        let ordered = |v: u32| if v >> 31 == 0 { v | 1 << 31 } else { !v };
                        let ulp = ordered(got).abs_diff(ordered(want));
                        return Err(format!("member {member} row {row} col {} got {got:#010x} expected {want:#010x}, {ulp} ULP",(i-start)/4).into());
                    }
                }
            }
        }
        if actual[end..] != self.expected[end..] {
            return Err("FP32 trailing guard changed".into());
        }
        Ok(())
    }
}

pub(super) fn sweep(s: &mut Session) -> Result<()> {
    for (batch, shape, layout, padding) in [
        (1, [4, 128, 1024], Nk, [0; 3]),
        (2, [8, 256, 2176], Nk, [0; 3]),
        (2, [8, 2176, 256], Kn, [0; 3]),
        (2, [5, 128, 321], Nk, [3, 7, 11]),
        (2, [5, 128, 321], Kn, [3, 7, 11]),
        (2, [65, 64, 1027], Nk, [3, 7, 11]),
        (2, [65, 64, 1027], Kn, [3, 7, 11]),
    ] {
        let f = Fixture::new(batch, shape, layout, padding);
        let poison = vec![POISON; f.expected.len()];
        let before = s.compute.state.current_value;
        eprintln!("checking FP32 batch={batch} MKN={shape:?} B={layout:?} padding={padding:?}");
        for mask in 0..8 {
            let placement = [1, 2, 4].map(|bit| if mask & bit == 0 { Hbm } else { Sram });
            for swap_engines in [false, true] {
                let request = Fp32Request {
                    buffers: [&f.a, &f.b, &poison],
                    placement,
                    bindings: &f.bindings,
                    swap_engines,
                };
                let data = s.run_fp32(&request, true)?;
                f.check(&data)
                    .map_err(|e| format!("{placement:?} swap={swap_engines}: {e}"))?;
            }
        }
        println!(
            "PASS FP32 batch={batch} MKN={shape:?} B={layout:?} 8 placements × 2 assignments, raw exact max ULP=0 + guards, CG={}",
            s.compute.state.current_value - before
        );
    }
    let compute = s.compute.state.current_value;
    println!(
        "Total compute CG={compute} expected MME signals={} TX={} RX={}",
        compute * u64::from(s.mme.num_completions),
        s.tx.state.current_value,
        s.rx.state.current_value
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_matches_physical_both_layouts_and_detects_rounding() {
        for layout in [Kn, Nk] {
            let f = Fixture::new(2, [3, 64, 257], layout, [3, 7, 11]);
            f.check(&f.expected).unwrap();
            let read =
                |data: &[u8], i: usize| f32::from_le_bytes([0, 0, data[i], data[i + 1]]) as f64;
            for binding in &f.bindings {
                let [a, b, c] = binding.offsets.map(|v| v as usize);
                let [lda, ldb, ldc] = binding.row_strides.map(|v| v as usize);
                for r in 0..3 {
                    for j in 0..257 {
                        let sum = (0..64)
                            .map(|p| {
                                let index = if layout == Nk {
                                    j * ldb + p
                                } else {
                                    p * ldb + j
                                };
                                read(&f.a, a + 2 * (r * lda + p)) * read(&f.b, b + 2 * index)
                            })
                            .sum::<f64>();
                        if j == 0 {
                            assert_eq!(sum, 257.0 / 64.0);
                        }
                        if j == 1 {
                            assert_eq!(sum, 0.0);
                        }
                        let i = c + 4 * (r * ldc + j);
                        assert_eq!(f.expected[i..i + 4], (sum as f32).to_le_bytes());
                    }
                }
                for i in [c - 1, c + 4 * 257, f.expected.len() - 1] {
                    let mut data = f.expected.clone();
                    data[i] ^= 1;
                    assert!(f.check(&data).is_err());
                }
                let mut data = f.expected.clone();
                data[c..c + 4].copy_from_slice(&4.0f32.to_le_bytes());
                assert!(f.check(&data).is_err());
            }
        }
    }
}
