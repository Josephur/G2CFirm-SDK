// SPDX-License-Identifier: MIT OR Apache-2.0
//! Guarded BF16 patterns and the independent TPC-C simulator references.
use super::*;
use crate::golden::bf16;
use g2cf_proto::crypto::sha256;
use std::ops::Range;

const BLOCK: usize = 2 * 65_536;

// SHA-256 over every little-endian output word of one block. The outer
// index is the gate bit, then [128, 256] channels and patterns [0, 1, 4].
// See tpc/scaled-silu-control.c.
const DIGESTS: [[[&str; 3]; 2]; 2] = [
    [
        [
            "2a67bbf44099f3ccb9559b9468f30b4e4847d04f64e8c549be483f1329d16641",
            "4dc74f8148cf6ca6708e6d96b00ca22ae0c12f870d0616accd2419efb190307e",
            "f1d69edf47b358574f8d2595486731fb8195a7b59c34bec28ff261f3c27971cf",
        ],
        [
            "8fffbe4a084ee9bbb6d0c6784c6d0acf9a30b816c83bfa7ca6658c6c1aeaa2fe",
            "7f49e0006b0dda88490f7f87242cfc58969dc25769c7a99103d2370a48bab322",
            "585be3c7ae9a8003d1700dcfa8f936f05435f49d0f51405e40f65b5b67fe4bea",
        ],
    ],
    [
        [
            "89561efda358b1ca06d780f7d75fdda62a47e6e17b817755aa76272cd8868d58",
            "7a9d2dc953db2647e1e37a71629005cb1e862a48b7b13250f0e012bdbad6e769",
            "32c56b1d0e16c62975caf30c501e97e60ba890f23d772100a6186218b67d1ae8",
        ],
        [
            "c0ad57b184a744fd8711dd20889009f2351ee447adaf2876b70b1fbd97582a6a",
            "f07122d7d83c3bb74a255154694e56b69612c73ebc557402fb47767e6c48b493",
            "fde44a850761236e65871d57b151d20bf0e5d29b0cbc13a1adeb9f894f433345",
        ],
    ],
];

fn hash(mut x: u32) -> u32 {
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d);
    x = (x ^ (x >> 15)).wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

fn sample(slot: usize, j: u32, pattern: u32) -> u16 {
    if slot == 1 {
        let denominator = if j.is_multiple_of(3) { -32.0 } else { 32.0 };
        return bf16(((hash(j + 17) % 63) + 1) as f32 / denominator);
    }
    if pattern == 4 {
        let value = (hash(j + 1511 * u32::from(slot == 2) + 76) % 2049) as f32 - 1024.0;
        return bf16(value / if slot == 2 { 256.0 } else { 128.0 });
    }
    if slot == 0 {
        return if pattern == 0 { j } else { 65_535 - j } as u16;
    }
    bf16(((hash(j + 416 + 17 * pattern) % 97) as f32 - 48.0) / 64.0)
}

#[derive(Clone, Copy)]
struct View {
    start: usize,
    width: usize,
    pitch: usize,
    rows: usize,
}

impl View {
    fn row(self, r: usize) -> Range<usize> {
        let start = self.start + r * self.pitch;
        start..start + self.width
    }

    fn tensor(self, pool: Span, flat: bool) -> Result<Tensor> {
        let bytes = (self.rows - 1) * self.pitch + self.width;
        let span = pool.subspan(self.start as u64, bytes as u64)?;
        if flat {
            if self.pitch != self.width {
                return Err("cannot flatten a pitched tensor".into());
            }
            return Ok(Tensor::dense(span, &[128, (bytes / 256) as u32])?);
        }
        let mut t = Tensor::dense(span, &[(self.width / 2) as u32, self.rows as u32])?;
        if self.rows > 1 {
            t.stride[1] = (self.pitch / 2) as u32;
        }
        Ok(t)
    }
}

/// Keep exactly the same allocation layout in both arms. X, scale, gate,
/// temporary and output each have 32 KiB guards. Unused slots stay poisoned.
pub(super) struct Layout {
    case: Case,
    views: [View; 5],
    pub bytes: usize,
}

impl Layout {
    pub fn new(case: Case) -> Self {
        let mut bytes = data::PAD;
        let width = case.plan.lanes as usize * 2;
        let views = std::array::from_fn(|slot| {
            let rows = if slot == 1 { 1 } else { case.rows as usize };
            let rank = if slot == 4 {
                3 + usize::from(case.plan.gated)
            } else {
                slot + 1
            };
            let pitch = width
                + if rows > 1 && case.pitched {
                    128 * rank
                } else {
                    0
                };
            let start = bytes;
            bytes += pitch * rows + data::PAD;
            View {
                start,
                width,
                pitch,
                rows,
            }
        });
        Self { case, views, bytes }
    }

    pub fn nodes(
        &self,
        pool: Span,
        mut launch: impl FnMut(usize, &[Tensor], IndexSpace) -> Result<Launch>,
    ) -> Result<Vec<Node>> {
        if self.bytes as u64 > pool.bytes() {
            return Err("activation exceeds guarded buffer".into());
        }
        let c = self.case;
        let matrix = |slot: usize| self.views[slot].tensor(pool, false);
        let flat = |slot: usize| self.views[slot].tensor(pool, true);
        let mut nodes = vec![];
        let mut append = |t: &[Tensor], rows: u32, box_rows: u32| -> Result<()> {
            let i = nodes.len();
            let g = IndexSpace {
                base: [0; 5],
                grid: [1, rows, 1, 1, 1],
                box_size: [1, box_rows, 1, 1, 1],
                first_tpc: 0,
            };
            let job = launch(i, t, g)?;
            if job.small_vlm() != job.needs_h6() || job.needs_h6() != (i == 1 || c.fused) {
                return Err("unexpected activation VLM or H6 mode".into());
            }
            nodes.push(Node {
                op: Work::Tpc(job),
                after: if i == 0 { vec![] } else { vec![0] },
            });
            Ok(())
        };
        let box_rows = if c.pitched { 88 } else { c.rows / 24 };
        let mut inputs = vec![matrix(0)?, matrix(1)?];
        if c.fused {
            if c.plan.gated {
                inputs.push(matrix(2)?);
            }
            inputs.push(matrix(4)?);
            append(&inputs, c.rows, box_rows)?;
        } else {
            // The qualified standalone scale consumes 256 channels. The
            // standard 128-lane activation walks the dense result twice.
            if c.plan.lanes != 256 || c.pitched {
                return Err("invalid separate control".into());
            }
            inputs.push(matrix(3)?);
            append(&inputs, c.rows, box_rows)?;
            let mut activation = vec![flat(3)?];
            if c.plan.gated {
                activation.push(flat(2)?);
            }
            activation.push(flat(4)?);
            append(&activation, 2 * c.rows, 2 * box_rows)?;
        }
        Ok(nodes)
    }

    pub fn input(&self, pattern: u32) -> Vec<u8> {
        let mut bytes = vec![0xa5; self.bytes];
        let k = self.case.plan.lanes;
        for (slot, &view) in self
            .views
            .iter()
            .enumerate()
            .take(2 + usize::from(self.case.plan.gated))
        {
            for row in 0..view.rows {
                let offset = row as u32 * k;
                // Rotate by complete rows so channel scales stay paired.
                let start = offset + 17 * k * (offset >> 16);
                for (i, elem) in bytes[view.row(row)].chunks_exact_mut(2).enumerate() {
                    let j = (start + i as u32) & 0xffff;
                    elem.copy_from_slice(&sample(slot, j, pattern).to_le_bytes());
                }
            }
        }
        bytes
    }

    pub fn compare(&self, mut expected: Vec<u8>, actual: &[u8], pattern: u32) -> Result<Vec<u8>> {
        if actual.len() != self.bytes || expected.len() != self.bytes {
            return Err("short scaled activation transfer".into());
        }
        let [x, scale, _, tmp, y] = self.views;
        if !self.case.fused {
            let (inputs, rest) = expected.split_at_mut(tmp.start);
            for r in 0..tmp.rows {
                let out = &mut rest[r * tmp.pitch..r * tmp.pitch + tmp.width];
                reference::row(SCALE, &[&inputs[x.row(r)], &inputs[scale.row(0)]], out)?;
            }
        }
        let mut active = Vec::with_capacity(y.width * y.rows);
        for r in 0..y.rows {
            active.extend_from_slice(&actual[y.row(r)]);
            expected[y.row(r)].copy_from_slice(&actual[y.row(r)]);
        }
        if let Some(i) = actual.iter().zip(&expected).position(|(a, b)| a != b) {
            return Err(format!("scaled activation input, temporary or guard at {i} changed from {:#04x} to {:#04x}",expected[i],actual[i]).into());
        }
        let p = self.case.plan;
        let first = active.get(..BLOCK).ok_or("activation sweep too small")?;
        let digest: String = sha256(first).iter().map(|b| format!("{b:02x}")).collect();
        let index = match pattern {
            0 => 0,
            1 => 1,
            4 => 2,
            _ => return Err("invalid activation pattern".into()),
        };
        if digest != DIGESTS[usize::from(p.gated)][usize::from(p.lanes == 256)][index] {
            return Err(format!("{p:?} pattern={pattern} unexpected SHA-256 {digest}").into());
        }
        for (i, block) in active.chunks(BLOCK).enumerate().skip(1) {
            let (head, tail) = first.split_at(34 * i * p.lanes as usize % BLOCK);
            if block.len() != BLOCK || &block[..tail.len()] != tail || &block[tail.len()..] != head
            {
                return Err(format!("{p:?} pattern={pattern} incorrect block {i}").into());
            }
        }
        Ok(active)
    }
}

#[test]
fn input_words_match_the_independent_simulator_and_missing_stores_fail() {
    let layout = Layout::new(Case {
        plan: Activation {
            gated: true,
            lanes: 256,
            unroll: 4,
        },
        rows: 256,
        pitched: false,
        sram: false,
        fused: true,
    });
    for (pattern, digest) in [0, 1, 4].into_iter().zip([
        "01b8c5ebe87e1db2cdefd3243a8e33793706349287abc14b0765bab366762856",
        "038b36ecab2c6e2731b0f96c86b0c95ee892c4c7a277505a2499b48c12a0885c",
        "7964eb67b1a1aa2ae968db8ee8c8a7c0bfdc4fc6c290eeb706dc33a042fad73b",
    ]) {
        let input = layout.input(pattern);
        let mut bytes = Vec::new();
        for view in &layout.views[..3] {
            bytes.extend_from_slice(&input[view.start..view.start + view.pitch * view.rows]);
        }
        let measured: String = sha256(&bytes).iter().map(|v| format!("{v:02x}")).collect();
        assert_eq!(measured, digest);
        assert!(layout.compare(input.clone(), &input, pattern).is_err());
    }
}
