// SPDX-License-Identifier: MIT OR Apache-2.0
//! Same FP8-143 product, same rounding points, same guarded resident views.
//! Measure the complete MME → cast → scale and MME → cast-scale graphs.
use super::*;
use crate::{
    golden::bf16,
    runtime::{Fp8Binding, Fp8Output},
    tpc::Launch,
};
use g2cf_mme_desc::BLayout;
use std::ops::Range;

const K: usize = 256;
type Shape = (u32, usize, u8);
pub(super) const SHAPES: &[Shape] = &[(24, 256, 1), (192, 256, 8), (768, 256, 8)];
pub(super) const WIDE: &[Shape] = &[
    (24, 512, 1),
    (24, 1024, 1),
    (24, 2048, 1),
    (24, 4096, 1),
    (192, 512, 8),
    (192, 1024, 8),
    (192, 2048, 4),
    (192, 4096, 2),
    (768, 512, 8),
    (768, 1024, 8),
    (768, 2048, 4),
    (768, 4096, 2),
];

struct Case {
    rows: u32,
    width: usize,
    unroll: u8,
    fused: bool,
    ranges: [Range<usize>; 6],
    bytes: usize,
}

impl Case {
    fn new(rows: u32, width: usize, unroll: u8, fused: bool) -> Self {
        let m = rows as usize;
        let mut bytes = data::PAD;
        let ranges = [
            m * K,
            K * width,
            4 * m * width,
            2 * m * width,
            2 * width,
            2 * m * width,
        ]
        .map(|size| {
            let start = bytes;
            bytes += size + data::PAD;
            start..start + size
        });
        Self {
            rows,
            width,
            unroll,
            fused,
            ranges,
            bytes,
        }
    }

    fn with_kernels(&self, run: impl FnOnce(&[Authenticated<'_>]) -> Result<()>) -> Result<()> {
        let width = self.width;
        let ops: &[_] = if self.fused {
            &[Operation::F32CastScale]
        } else {
            &[Operation::F32Cast, Operation::Bf16Scale]
        };
        let plans: Vec<_> = ops
            .iter()
            .map(|&kernel| Plan {
                kernel,
                lanes: width as u32,
                unroll: self.unroll,
            })
            .collect();
        let text = plans
            .iter()
            .map(|p| p.emit())
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let kernels = plans
            .iter()
            .zip(&text)
            .map(|(&p, t)| authenticate(p, t, false))
            .collect::<Result<Vec<_>>>()?;
        run(&kernels)
    }

    fn nodes(
        &self,
        pool: Span,
        mut launch: impl FnMut(usize, &[Tensor], IndexSpace) -> Result<Launch>,
    ) -> Result<Vec<Node>> {
        let width = self.width;
        let span =
            |i: usize| pool.subspan(self.ranges[i].start as u64, self.ranges[i].len() as u64);
        let mme = Fp8Binding {
            dimensions: [self.rows, K as u32, width as u32],
            b_layout: BLayout::Kn,
            offsets: [0; 3],
            row_strides: [K as u32, width as u32, width as u32],
            biases: [7; 2],
            output: Fp8Output::Fp32,
        }
        .bind([span(0)?, span(1)?, span(2)?])?;
        let mut nodes = vec![Node {
            op: mme,
            after: vec![],
        }];
        let matrix =
            |i| -> Result<Tensor> { Ok(Tensor::dense(span(i)?, &[width as u32, self.rows])?) };
        let c = matrix(2)?;
        let tmp = matrix(3)?;
        let scale = Tensor::dense(span(4)?, &[width as u32])?;
        let y = matrix(5)?;
        let grid = IndexSpace {
            base: [0; 5],
            grid: [1, self.rows, 1, 1, 1],
            box_size: [1, self.rows / 24, 1, 1, 1],
            first_tpc: 0,
        };
        let mut append = |tensors: &[Tensor]| -> Result<()> {
            let prev = nodes.len() - 1;
            let job = launch(prev, tensors, grid)?;
            nodes.push(Node {
                op: Work::Tpc(job),
                after: vec![prev],
            });
            Ok(())
        };
        if self.fused {
            append(&[c, scale, y])?;
        } else {
            append(&[c, tmp])?;
            append(&[tmp, scale, y])?;
        }
        Ok(nodes)
    }

    fn images(&self) -> (Vec<u8>, Vec<u8>) {
        let width = self.width;
        let m = self.rows as usize;
        let [a, b, c, t, s, y] = self.ranges.clone().map(|r| r.start);
        let mut input = vec![0xa5; self.bytes];
        // Multiples of 1/8 with an odd first product and even remaining
        // products exclude cancellation to zero and keep the FP32 sum exact.
        let value = |i: usize, first: bool| {
            let r = data::hash(i as u32 ^ 0x71c5_9319);
            let n = if first {
                1 + 2 * (r % 8)
            } else {
                2 + 2 * (r % 7)
            };
            if r >> 31 == 0 { n as i32 } else { -(n as i32) }
        };
        let left: Vec<_> = (0..m * K).map(|i| value(i, i % K == 0)).collect();
        let right: Vec<_> = (0..K * width)
            .map(|i| value(i + m * K, i < width))
            .collect();
        for (&at, src) in [a, b].iter().zip([&left, &right]) {
            for (dst, &v) in input[at..].iter_mut().zip(src) {
                *dst = reference::fp8_143(v as f32 / 8.0);
            }
        }
        let mut sums = vec![0i32; m * width];
        for (src, dst) in left.chunks_exact(K).zip(sums.chunks_exact_mut(width)) {
            for (&x, weights) in src.iter().zip(right.chunks_exact(width)) {
                for (sum, &w) in dst.iter_mut().zip(weights) {
                    *sum += x * w;
                }
            }
        }
        let scale = |i: usize| ((i * 13) % 31 + 1) as f32 / 16.0;
        for col in 0..width {
            input[s + 2 * col..s + 2 * col + 2].copy_from_slice(&bf16(scale(col)).to_le_bytes());
        }
        let mut expected = input.clone();
        for (i, &sum) in sums.iter().enumerate() {
            let v = sum as f32 / 64.0;
            let rounded = bf16(v);
            let out = bf16(f32::from_bits(u32::from(rounded) << 16) * scale(i % width));
            expected[c + 4 * i..c + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
            if !self.fused {
                expected[t + 2 * i..t + 2 * i + 2].copy_from_slice(&rounded.to_le_bytes());
            }
            expected[y + 2 * i..y + 2 * i + 2].copy_from_slice(&out.to_le_bytes());
        }
        for i in [2, 3, 5] {
            if self.fused && i == 3 {
                continue;
            }
            for j in self.ranges[i].clone() {
                input[j] = !expected[j];
            }
        }
        (input, expected)
    }
}

pub(super) fn audit(shapes: &[Shape]) -> Result<()> {
    let pool = offline_pools()?[0];
    for &(m, width, unroll) in shapes {
        for fused in [false, true] {
            let case = Case::new(m, width, unroll, fused);
            case.with_kernels(|kernels| {
                let code = Arena::hbm(OFFLINE + HBM, SHARED)?.backing();
                let windows = kernels
                    .iter()
                    .enumerate()
                    .map(|(i, k)| Ok((code.subspan(i as u64 * KERNEL_BYTES, KERNEL_BYTES)?, k)))
                    .collect::<Result<Vec<_>>>()?;
                let nodes = case.nodes(pool, |i, t, g| {
                    Ok(kernels[i].launch(
                        &[pool, code],
                        windows[i].0,
                        t,
                        &[],
                        g,
                        Cache::Prefetch,
                    )?)
                })?;
                offline_dag(&nodes, &[pool], &windows)
            })?;
        }
    }
    Ok(())
}

pub(super) fn bench(shapes: &[Shape], reverse: bool) -> Result<()> {
    let (mut s, pools) = open()?;
    let buffer = pools[0];
    let mut shapes = shapes.to_vec();
    if reverse {
        shapes.reverse();
    }
    for (m, width, unroll) in shapes {
        let mut control = None;
        for fused in [reverse, !reverse] {
            let case = Case::new(m, width, unroll, fused);
            case.with_kernels(|kernels| {
                let staged = kernels
                    .iter()
                    .map(|k| s.stage_kernel(k))
                    .collect::<Result<Vec<_>>>()?;
                let free = s.free_command_pages();
                let graph = s.prepare(|b| {
                    case.nodes(buffer.span(), |i, t, g| {
                        b.tpc_launch(staged[i], &kernels[i], t, &[], g, Cache::Prefetch)
                    })
                })?;
                let (input, expected) = case.images();
                s.upload_range(buffer, 0, &input)?;
                let [median, p95] = measured(&mut s, &graph, true)?;
                let got = s.download_range(buffer, 0, case.bytes as u64)?;
                if got.len() != expected.len() {
                    return Err("truncated epilogue readback".into());
                }
                if let Some(i) = got.iter().zip(&expected).position(|(a, b)| a != b) {
                    return Err(format!(
                        "epilogue m={m} n={width} fused={fused} at={i} got={:#04x} expected={:#04x}",
                        got[i], expected[i]
                    )
                    .into());
                }
                let output = &got[case.ranges[5].clone()];
                if let Some(other) = control.as_deref() {
                    if output != other {
                        return Err("epilogue arms diverged".into());
                    }
                } else {
                    control = Some(output.to_vec());
                }
                s.release(graph)?;
                if s.free_command_pages() != free {
                    return Err("epilogue command pages leaked".into());
                }
                println!(
                    "PASS epilogue m={m} k={K} n={width} unroll={unroll} workers=24 fused={fused} tpc={} warm={WARM} samples={SAMPLES} median_us={median:.3} p95_us={p95:.3} exact guards",
                    kernels.len()
                );
                Ok(())
            })?;
        }
    }
    s.close()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_both_paths_match_including_rounding_and_unused_temporary() {
        audit(SHAPES).unwrap();
        audit(WIDE).unwrap();
        let separate = Case::new(24, 256, 1, false);
        let fused = Case::new(24, 256, 1, true);
        let (seed, a) = separate.images();
        let (initial, b) = fused.images();
        let tmp = fused.ranges[3].clone();
        assert_ne!(a[tmp.clone()], seed[tmp.clone()]);
        assert_eq!(b[tmp.clone()], initial[tmp.clone()]);
        assert_eq!(a[..tmp.start], b[..tmp.start]);
        assert_eq!(a[tmp.end..], b[tmp.end..]);
    }
}
