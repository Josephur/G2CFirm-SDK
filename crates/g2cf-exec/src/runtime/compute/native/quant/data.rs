// SPDX-License-Identifier: MIT OR Apache-2.0
//! Host-only fixtures. Compare every byte of the input, output, row gaps
//! and guards. Poison every active output byte with the inverse reference.
use super::*;
use crate::tpc::Element;
use std::ops::Range;

pub(super) const PAD: usize = 32 << 10;

#[derive(Clone, Copy, Debug)]
pub(super) enum Placement {
    Hbm,
    Sram,
    Direct,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Pattern {
    Finite,
    Edges,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Trial {
    pub plan: Plan,
    pub rows: u32,
    pub pitched: bool,
    pub placement: Placement,
    pub words: bool,
    pub scalar: bool,
}

struct View {
    pool: usize,
    start: usize,
    pitch: usize,
    width: usize,
    rows: usize,
    ty: Element,
}

impl View {
    fn row(&self, row: usize) -> Range<usize> {
        let start = self.start + (row % self.rows) * self.pitch;
        start..start + self.width
    }
}

pub(super) struct Layout {
    pub trial: Trial,
    pub tensors: Vec<Tensor>,
    sizes: [usize; 2],
    views: Vec<View>,
}

pub(super) struct Images {
    pub expected: [Vec<u8>; 2],
    pub input: [Vec<u8>; 2],
}

impl Trial {
    pub fn layout(self, pools: [Span; 2]) -> Result<Layout> {
        if self.scalar && (self.plan.kernel != Operation::Dot || self.words) {
            return Err("scalar stores are only supported for dot products".into());
        }
        let mut tensors = Vec::new();
        let mut views = Vec::new();
        let mut sizes = [0usize; 2];
        for (i, &operand) in self.plan.operands().iter().enumerate() {
            let [mut lanes, rows] = self.plan.shape(i, self.rows)?;
            let scalar = self.scalar && operand.writes();
            if scalar {
                lanes = 1;
            }
            let mut ty = operand.element();
            if i == 0 && self.words {
                if !self.plan.kernel.unpack() {
                    return Err("word input requires packed weights".into());
                }
                lanes = 64;
                ty = Element::U32;
            }
            let pool = match self.placement {
                Placement::Hbm => 0,
                Placement::Sram => 1,
                Placement::Direct => usize::from(operand.writes()),
            };
            let bytes = ty.bytes() as usize;
            let width = lanes as usize * bytes;
            let pitch = if rows == 1 || !self.pitched {
                width
            } else if scalar {
                128
            } else {
                width + 128 * (i + 1)
            };
            let start = sizes[pool].max(PAD);
            let size = (rows as usize - 1) * pitch + width;
            let span = pools[pool].subspan(start as u64, size as u64)?;
            if scalar {
                // Charge the full final vector issue and at least one
                // guard line beyond it to this same allocation. The
                // descriptor itself exposes exactly one scalar per row.
                let last = start + (rows as usize - 1) * pitch;
                pools[pool].subspan(last as u64, 256 + 128)?;
                if last + 256 + 128 > start + size + PAD {
                    return Err("compact store not enclosed by tail guard".into());
                }
            }
            let mut t = Tensor::dense(span, &[lanes, rows])?;
            if rows > 1 {
                t.stride[1] = (pitch / bytes) as u32;
            }
            tensors.push(t);
            views.push(View {
                pool,
                start,
                pitch,
                width,
                rows: rows as usize,
                ty,
            });
            sizes[pool] = (start + size + PAD).next_multiple_of(128);
            if sizes[pool] as u64 > pools[pool].bytes() {
                return Err("guarded tensor exceeds resident pool".into());
            }
        }
        Ok(Layout {
            trial: self,
            tensors,
            sizes,
            views,
        })
    }

    pub fn space(self) -> Result<IndexSpace> {
        let n = u32::from(self.plan.unroll);
        let box_rows = self.rows.div_ceil(24).next_multiple_of(n);
        if self.rows.div_ceil(box_rows) != 24 {
            return Err("qualification requires all 24 workers".into());
        }
        Ok(IndexSpace {
            base: [0; 5],
            grid: [1, self.rows, 1, 1, 1],
            box_size: [1, box_rows, 1, 1, 1],
            first_tpc: 0,
        })
    }
}

pub(super) fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

fn fill(bytes: &mut [u8], view: &View, slot: usize, pattern: Pattern) {
    let width = view.ty.bytes() as usize;
    for r in 0..view.rows {
        for (i, dst) in bytes[view.row(r)].chunks_exact_mut(width).enumerate() {
            let index = (r * (view.width / width) + i) as u32;
            let bits = hash(index ^ (0xe985_0021u32.wrapping_mul(slot as u32 + 1)));
            let finite = ((bits % 257) as f32 - 128.0) / 16.0;
            // The first 256 input rows sweep all 65,536 BF16 encodings
            // and every FP32 high half. Mix FP32 rounding boundaries into
            // the low half. Add exceptional scales/residuals independently.
            let edge = match slot {
                0 => (index << 16) | [0, 1, 0x7fff, 0x8000, 0x8001, 0xffff][i % 6],
                _ if i % 17 == 0 => {
                    [0, 0x8000, 1, 0x807f, 0x0080, 0x7f80, 0xff80, 0x7fff][(i / 17 + r) % 8] << 16
                }
                _ => finite.to_bits(),
            };
            let value = match pattern {
                Pattern::Finite => finite.to_bits(),
                Pattern::Edges => edge,
            };
            let raw = match view.ty {
                Element::Bf16 => value >> 16,
                Element::F32 => value,
                Element::Fp8_143 if matches!(pattern, Pattern::Edges) => index + 53 * r as u32,
                Element::Fp8_143 => u32::from(reference::fp8_143(finite)),
                Element::U8 | Element::U32 => bits,
                _ => unreachable!("checked mixed-format contract"),
            };
            dst.copy_from_slice(&raw.to_le_bytes()[..width]);
        }
    }
}

impl Layout {
    pub fn images(&self, pattern: Pattern) -> Result<Images> {
        let mut expected = self.sizes.map(|n| vec![0xa5; n]);
        let (out, inputs) = self.views.split_last().ok_or("missing output")?;
        for (slot, view) in inputs.iter().enumerate() {
            fill(&mut expected[view.pool], view, slot, pattern);
        }
        // Exercise both signs of the BF16 round-before-flush boundary on
        // the wide scale paths. Leave the initial exhaustive input block
        // intact. Avoid any residual that could hide the boundary result.
        if matches!(pattern, Pattern::Edges)
            && self.trial.plan.lanes > 256
            && matches!(
                self.trial.plan.kernel,
                Operation::Bf16Scale | Operation::Fp8Scale | Operation::F32CastScale
            )
        {
            let (x, scale) = (&inputs[0], &inputs[1]);
            let r = x.rows - 1;
            let dst = &mut expected[x.pool][x.row(r)];
            match x.ty {
                Element::Bf16 => dst[..4].copy_from_slice(&[0x40, 0x3d, 0x50, 0xbd]),
                Element::F32 => dst[..8].copy_from_slice(&[0, 0, 0x40, 0x3d, 0, 0, 0x50, 0xbd]),
                Element::Fp8_143 => dst[..2].copy_from_slice(&[0x14, 0x95]),
                _ => return Err("unexpected channel dtype".into()),
            }
            expected[scale.pool][scale.row(0)][..4].copy_from_slice(&[0xaa, 0x02, 0x9d, 0x02]);
        }
        let mut input = expected.clone();
        let mut result = vec![0; out.width];
        for r in 0..out.rows {
            let mut src = [&[][..]; 3];
            for (i, v) in inputs.iter().enumerate() {
                src[i] = &input[v.pool][v.row(r)];
            }
            if self.trial.scalar {
                let bits = reference::dot_scalar(self.trial.plan, src[0], src[1])?;
                result.copy_from_slice(&bits.to_le_bytes());
            } else {
                reference::row(self.trial.plan, &src[..inputs.len()], &mut result)?;
            }
            expected[out.pool][out.row(r)].copy_from_slice(&result);
            for (d, &v) in input[out.pool][out.row(r)].iter_mut().zip(&result) {
                *d = !v;
            }
        }
        Ok(Images { expected, input })
    }

    pub fn compare(
        &self,
        pool: usize,
        got: &[u8],
        expected: &[u8],
        pattern: Pattern,
    ) -> Result<()> {
        if got.len() != expected.len() {
            return Err("short readback".into());
        }
        if let Some(at) = got.iter().zip(expected).position(|(a, b)| a != b) {
            let mut location = String::from("guard");
            for (slot, v) in self.views.iter().enumerate() {
                if v.pool == pool && at >= v.start && at < v.row(v.rows - 1).end {
                    let row = (at - v.start) / v.pitch;
                    let byte = (at - v.start) % v.pitch;
                    location = format!("slot={slot} row={row} byte={byte} width={}", v.width);
                }
            }
            return Err(format!(
                "{:?} {pattern:?} pool={pool} {location} at={at} actual={:#04x} expected={:#04x}",
                self.trial, got[at], expected[at]
            )
            .into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catches_missing_stores_input_damage_padding_and_guard_writes() {
        let trial = Trial {
            plan: Plan::packed_weights(Operation::I4Fp8, 568, 24).unwrap(),
            rows: 568,
            pitched: true,
            placement: Placement::Direct,
            words: true,
            scalar: false,
        };
        let layout = trial.layout(offline_pools().unwrap()).unwrap();
        let pattern = Pattern::Edges;
        let images = layout.images(pattern).unwrap();
        assert_eq!(trial.space().unwrap().box_size[1], 24);
        for (slot, v) in layout.views.iter().enumerate() {
            let expected = &images.expected[v.pool];
            let mut got = expected.clone();
            let start = v.row(0).start;
            let last = v.row(v.rows - 1).end;
            if slot == 2 {
                for r in 0..v.rows {
                    let row = v.row(r);
                    for i in row {
                        assert_eq!(expected[i], !images.input[v.pool][i]);
                    }
                }
            }
            layout.compare(v.pool, &got, expected, pattern).unwrap();
            for i in [start - 1, start, v.row(0).end, last - 1, last] {
                got[i] ^= 1;
                assert!(layout.compare(v.pool, &got, expected, pattern).is_err());
                got[i] ^= 1;
            }
            assert!(
                layout
                    .compare(v.pool, &got[..last], expected, pattern)
                    .is_err()
            );
        }
    }
}
