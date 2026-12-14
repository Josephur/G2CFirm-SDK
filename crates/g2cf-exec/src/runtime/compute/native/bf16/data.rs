// SPDX-License-Identifier: MIT OR Apache-2.0
//! Guarded host data and independent numerical checks for the stock TPC harness.
use super::*;
use crate::{
    golden::bf16,
    runtime::compute::vlm::{MAX_BF16_ULP, bf16_ulp_diff},
};
use g2cf_proto::crypto::sha256;
use std::{collections::HashSet, ops::Range};

const PAD: usize = 32 << 10;

// SHA-256 over a 65,536-word block, little endian. The first two columns
// cover ascending/descending BF16 encodings. The last covers finite inputs.
// Obtained from the independent compiler controls in the simulator.
const DIGESTS: [[&str; 3]; 2] = [
    [
        "8af33a8d0010f9a281280029f64f0ccee6177b139d608a1519552106d408abcf",
        "ba17b245068409e49039eea2d09501d08dea66a51ef88d2b475e15e6bac1e643",
        "88e90a0d9009559cb845cc1a7f016544ebe6978c66de0b1fee9c76fb77568c7d",
    ],
    [
        "1163a29cf5fa6e312b2c178f46ac6079f65d892179c7d4ef6eafc45848604523",
        "4fcc3b98db95e837f31bd72809be7b131dfa9c043d0b05af094b12d0385b0784",
        "41101dc532b6095733655e08730c3595a00e65dbe95e5de055eb638a8141faf2",
    ],
];

fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

fn wide(x: &[u8]) -> f64 {
    f64::from(f32::from_bits(
        u32::from(u16::from_le_bytes([x[0], x[1]])) << 16,
    ))
}

// Rotate every subsequent exhaustive block by an odd number of words.
// Distinct row origins expose cross-box copies even in large transfers.
fn rotation(block: u32) -> u32 {
    (block * 127) & 0xffff
}

fn check_activation(output: &[u8], op: Operation, pattern: u32) -> Result<()> {
    const BLOCK: usize = 2 * 65_536;
    let first = output.get(..BLOCK).ok_or("short activation sweep")?;
    let k = match pattern {
        0 => 0,
        1 => 1,
        4 => 2,
        _ => return Err("unknown activation sweep".into()),
    };
    let digest: String = sha256(first).iter().map(|b| format!("{b:02x}")).collect();
    if digest != DIGESTS[usize::from(op == SiluMul)][k] {
        return Err(format!("{op:?} pattern {pattern} unexpected SHA-256 {digest}").into());
    }
    if pattern == 4 && first.chunks_exact(2).any(|v| !wide(v).is_finite()) {
        return Err("nonfinite activation".into());
    }
    for (i, block) in output.chunks(BLOCK).enumerate().skip(1) {
        let (head, tail) = first.split_at(2 * rotation(i as u32) as usize);
        if block.len() != BLOCK || &block[..tail.len()] != tail || &block[tail.len()..] != head {
            return Err(format!("incorrect activation block {i}").into());
        }
    }
    Ok(())
}

// A whole-block digest on its own cannot distinguish a bad row dependency
// from an input-dependent numerical difference. Keep the independent oracle
// and locate mismatches against a preceding verified arm when available.
fn compare_activation(output: &[u8], reference: &[u8], op: Operation, pattern: u32) -> Result<()> {
    if reference.len() != output.len() {
        return Err("inconsistent activation lengths".into());
    }
    let mut counts = [0usize; 8];
    let mut first = None;
    for (i, (actual, expected)) in output
        .chunks_exact(2)
        .zip(reference.chunks_exact(2))
        .enumerate()
    {
        if actual != expected {
            let row = i / 128;
            counts[row % 8] += 1;
            first.get_or_insert((row, i % 128, actual, expected));
        }
    }
    if let Some((row, lane, actual, expected)) = first {
        let actual = u16::from_le_bytes([actual[0], actual[1]]);
        let expected = u16::from_le_bytes([expected[0], expected[1]]);
        return Err(format!(
            "{op:?} pattern {pattern} row {row} lane {lane} got {actual:04x} expected {expected:04x}, mismatches by row modulo 8 {counts:?}"
        ).into());
    }
    Ok(())
}

struct View {
    start: usize,
    pitch: usize,
    width: usize,
}

impl View {
    fn row(&self, row: usize) -> Range<usize> {
        let at = self.start + row * self.pitch;
        at..at + self.width
    }
}

pub(super) struct Layout {
    trial: Trial,
    views: Vec<View>,
    pub whole: Span,
    pub tensors: Vec<Tensor>,
}

impl Trial {
    pub(super) fn layout(self, data: Span) -> Result<Layout> {
        let inputs = match self.op {
            Sum | SumSquares | Silu => 1,
            RmsNorm | SiluMul => 2,
        };
        let mut views = Vec::new();
        let mut tensors = Vec::new();
        let mut start = PAD;
        for i in 0..=inputs {
            let (lanes, bytes) = if i == inputs && matches!(self.op, Sum | SumSquares) {
                (64, 4)
            } else {
                (self.lanes, 2)
            };
            let width = lanes as usize * bytes;
            let pitch = width + if self.pitched { 128 * (i + 1) } else { 0 };
            let size = pitch * (self.rows as usize - 1) + width;
            let span = data.subspan(start as u64, size as u64)?;
            let mut tensor = Tensor::dense(span, &[lanes, self.rows])?;
            tensor.stride[1] = (pitch / bytes) as u32;
            tensors.push(tensor);
            views.push(View {
                start,
                pitch,
                width,
            });
            start += pitch * self.rows as usize + PAD;
        }
        let whole = data.subspan(0, start as u64)?;
        Ok(Layout {
            trial: self,
            views,
            whole,
            tensors,
        })
    }

    // Exact dyadic fractions give exact FP32 sums and square sums, even
    // for the largest row. Activation blocks match the independent oracles.
    fn sample(self, i: u32, mut j: u32, pattern: u32) -> u16 {
        if matches!(self.op, Silu | SiluMul) {
            j = (j + rotation(j >> 16)) & 0xffff;
            if pattern == 4 {
                let t = hash(j + 1511 * i + 19 * pattern);
                return bf16(
                    ((t % 2049) as i32 - 1024) as f32 / if i == 0 { 128.0 } else { 256.0 },
                );
            }
            if i == 0 {
                return if pattern == 0 { j as u16 } else { !j as u16 };
            }
        }
        let h = hash(j + 1 + 415 * i + 17 * pattern);
        bf16(((h % 97) as i32 - 48) as f32 / if i == 0 { 32.0 } else { 64.0 })
    }
}

impl Layout {
    pub(super) fn input(&self, pattern: u32) -> Vec<u8> {
        let mut buf = vec![
            match pattern {
                0 => 0xa5,
                1 => 0xda,
                _ => 0x3e,
            };
            self.whole.bytes() as usize
        ];
        for (i, v) in self.views[..self.views.len() - 1].iter().enumerate() {
            for row in 0..self.trial.rows {
                for (lane, dst) in buf[v.row(row as usize)].chunks_exact_mut(2).enumerate() {
                    let j = row * self.trial.lanes + lane as u32;
                    dst.copy_from_slice(&self.trial.sample(i as u32, j, pattern).to_le_bytes());
                }
            }
        }
        buf
    }

    // Extract only legal stores. Compare everything else, including all input
    // bytes, row padding and every guard band, against the original upload.
    pub(super) fn check(
        &self,
        initial: &[u8],
        mut got: Vec<u8>,
        pattern: u32,
        reference: Option<&[u8]>,
    ) -> Result<(Vec<u8>, u16)> {
        if initial.len() != self.whole.bytes() as usize || got.len() != initial.len() {
            return Err("wrong readback length".into());
        }
        let y = self.views.last().ok_or("missing output")?;
        let rows = self.trial.rows as usize;
        let mut output = Vec::with_capacity(y.width * rows);
        for r in 0..rows {
            output.extend_from_slice(&got[y.row(r)]);
            got[y.row(r)].copy_from_slice(&initial[y.row(r)]);
        }
        if let Some(i) = got.iter().zip(initial).position(|(a, b)| a != b) {
            return Err(format!("input or guard changed at byte {i}").into());
        }
        if matches!(self.trial.op, Silu | SiluMul) {
            if let Err(error) = check_activation(&output, self.trial.op, pattern) {
                if let Some(other) = reference {
                    compare_activation(&output, other, self.trial.op, pattern)
                        .map_err(|details| format!("{error}, {details}"))?;
                }
                return Err(error);
            }
            return Ok((output, 0));
        }
        let mut max_ulp = 0;
        let mut distinct = HashSet::new();
        for (r, row) in output.chunks_exact(y.width).enumerate() {
            let x = &initial[self.views[0].row(r)];
            let sum: f64 = x
                .chunks_exact(2)
                .map(wide)
                .map(|v| if self.trial.op == Sum { v } else { v * v })
                .sum();
            if self.trial.op != RmsNorm {
                let expected = (sum as f32).to_le_bytes();
                if row.chunks_exact(4).any(|word| word != expected) {
                    return Err(format!("row {r} expected 64 copies of {sum}").into());
                }
                continue;
            }
            if !distinct.insert(row) {
                return Err(format!("repeated RMSNorm output at row {r}").into());
            }
            let w = &initial[self.views[1].row(r)];
            let inv = 1.0 / (sum / f64::from(self.trial.lanes) + f64::from(EPS)).sqrt();
            for (lane, word) in row.chunks_exact(2).enumerate() {
                let j = 2 * lane;
                let expected = bf16((wide(&x[j..]) * inv * (1.0 + wide(&w[j..]))) as f32);
                let actual = u16::from_le_bytes([word[0], word[1]]);
                let ulp = bf16_ulp_diff(expected, actual);
                if !wide(word).is_finite() || ulp > MAX_BF16_ULP {
                    return Err(format!(
                        "RMSNorm row {r} lane {lane} got {actual:04x} expected {expected:04x}"
                    )
                    .into());
                }
                max_ulp = max_ulp.max(ulp);
            }
        }
        Ok((output, max_ulp))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guards_inputs_and_every_broadcast_lane_must_match() {
        let data = Arena::hbm(0x1001_6000_5000_0000, 32 << 20)
            .unwrap()
            .backing();
        for op in [Sum, SumSquares] {
            let t = Trial {
                op,
                lanes: 128,
                rows: 3,
                pitched: true,
            };
            let l = t.layout(data).unwrap();
            let x = &l.views[0];
            let y = &l.views[1];
            let mut initial = l.input(0);
            let mut expected = initial.clone();
            for r in 0..3 {
                let v = r as f32 - 1.0;
                for word in initial[x.row(r)].chunks_exact_mut(2) {
                    word.copy_from_slice(&bf16(v).to_le_bytes());
                }
                expected[x.row(r)].copy_from_slice(&initial[x.row(r)]);
                let sum = 128.0 * if op == Sum { v } else { v * v };
                for lane in expected[y.row(r)].chunks_exact_mut(4) {
                    lane.copy_from_slice(&sum.to_le_bytes());
                }
            }
            assert!(l.check(&initial, expected.clone(), 0, None).is_ok());
            for i in [
                0,
                x.row(0).start,
                x.row(1).end,
                y.row(0).end,
                y.row(2).end - 1,
                expected.len() - 1,
            ] {
                let mut bad = expected.clone();
                bad[i] ^= 1;
                assert!(l.check(&initial, bad, 0, None).is_err());
            }
        }
    }

    #[test]
    fn norm_checks_ulp_finiteness_and_stream_identity() {
        let data = Arena::hbm(0x1001_6000_5000_0000, 32 << 20)
            .unwrap()
            .backing();
        let t = Trial {
            op: RmsNorm,
            lanes: 128,
            rows: 2,
            pitched: true,
        };
        let l = t.layout(data).unwrap();
        let mut initial = l.input(1);
        let y = &l.views[2];
        for r in 0..2 {
            initial[l.views[1].row(r)].fill(0);
            for w in initial[l.views[0].row(r)].chunks_exact_mut(2) {
                w.copy_from_slice(&bf16(if r == 0 { 1.0 } else { -1.0 }).to_le_bytes());
            }
        }
        let mut expected = initial.clone();
        for r in 0..2 {
            expected[y.row(r)].copy_from_slice(&initial[l.views[0].row(r)]);
        }
        let at = y.row(0).start;
        for word in [0x3f80u16, 0x3f82, 0x3f83, 0x7f80, 0xffff] {
            expected[at..at + 2].copy_from_slice(&word.to_le_bytes());
            assert_eq!(
                l.check(&initial, expected.clone(), 1, None).is_ok(),
                word <= 0x3f82
            );
        }
        expected.copy_within(y.row(1), at);
        assert!(l.check(&initial, expected, 1, None).is_err());
    }

    #[test]
    fn activation_sweeps_are_exhaustive_and_require_an_exact_digest() {
        let t = Trial {
            op: SiluMul,
            lanes: 128,
            rows: 512,
            pitched: true,
        };
        for x in 0..=u16::MAX {
            assert_eq!(t.sample(0, x.into(), 0), x);
            assert_eq!(t.sample(0, x.into(), 1), !x);
            assert_eq!(
                t.sample(1, u32::from(x.wrapping_add(127)), 4),
                t.sample(1, 65536 + u32::from(x), 4)
            );
        }
        assert!(check_activation(&[], Silu, 0).is_err());
        assert!(check_activation(&vec![0; 131072], SiluMul, 4).is_err());
    }

    #[test]
    fn activation_mismatch_identifies_the_first_lane_and_every_row_class() {
        let reference = vec![0; 131072];
        let mut actual = reference.clone();
        for (row, lane) in [(3, 9), (11, 0), (511, 127)] {
            actual[2 * (128 * row + lane) + 1] = 0x3f;
        }
        let err = compare_activation(&actual, &reference, SiluMul, 1)
            .unwrap_err()
            .to_string();
        assert!(err.contains("row 3 lane 9 got 3f00 expected 0000"));
        assert!(err.contains("[0, 0, 0, 2, 0, 0, 0, 1]"));
    }
}
