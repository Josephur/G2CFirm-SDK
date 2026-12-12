// SPDX-License-Identifier: MIT OR Apache-2.0
//! Two exact integer-valued graphs. Each intermediate has independent
//! physical storage and poison on both sides.
use super::*;
use crate::{
    packets::dag::Operation,
    tpc::{Cache, IndexSpace, Tensor},
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Gemm};

const D: usize = 64;
const GUARD: usize = 4096;
const PAIRS: usize = 18;

fn product(a: &[i32], b: &[i32]) -> Vec<i32> {
    (0..D * D)
        .map(|i| (0..D).map(|p| a[i / D * D + p] * b[p * D + i % D]).sum())
        .collect()
}

fn reference(seed: usize, diamond: bool) -> Vec<(Vec<u8>, Vec<u8>)> {
    let mut state = 0x9ab3_7101 ^ seed as u32;
    let mut matrix = || {
        (0..D * D)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state % 3) as i32 - 1
            })
            .collect::<Vec<_>>()
    };
    let a = matrix();
    let b = matrix();
    let x = product(&a, &b);
    let mut values = vec![a, b, x];
    let out = if diamond {
        values.push(values[2].iter().map(|&n| n + 2).collect());
        values.push(values[2].iter().map(|&n| n - 4).collect());
        product(&values[3], &values[4])
    } else {
        // Independent closed form after j alternating +2/-4 launches.
        for j in 1..=24 {
            let delta = 2 * (j % 2) - 2 * (j / 2);
            values.push(values[2].iter().map(|&n| n + delta).collect());
        }
        product(&values[26], &values[2])
    };
    let final_index = values.len();
    values.push(out);
    values
        .into_iter()
        .enumerate()
        .map(|(i, values)| {
            let mut expected = vec![0xa5; GUARD];
            for v in values {
                let bytes = (v as f32).to_le_bytes();
                expected.extend_from_slice(if i == final_index {
                    &bytes[..]
                } else {
                    &bytes[2..]
                });
            }
            expected.resize(expected.len() + GUARD, 0xa5);
            let initial = if i < 2 {
                expected.clone()
            } else {
                vec![0xa5; expected.len()]
            };
            (initial, expected)
        })
        .collect()
}

fn buffers(data: &[(Vec<u8>, Vec<u8>)]) -> Vec<Buffer<'_>> {
    data.iter()
        .enumerate()
        .map(|(i, (initial, expected))| Buffer {
            memory: if (2..data.len() - 1).contains(&i) {
                Memory::Sram
            } else {
                Memory::Hbm
            },
            initial,
            expected,
        })
        .collect()
}

fn nodes(
    spans: &[Span],
    code: Span,
    kernel: &Authenticated<'_>,
    diamond: bool,
) -> Result<Vec<Node>> {
    let d = D as u32;
    let body = |i: usize| spans[i].subspan(GUARD as u64, spans[i].bytes() - 2 * GUARD as u64);
    let bf = |i| -> Result<_> {
        let s = body(i)?;
        Ok(Bf16Matrix::new(s.address(), s.bytes(), d))
    };
    let mut owned = spans.to_vec();
    owned.push(code);
    let add = |src, dst, bias, cache| -> Result<_> {
        let rows = d * d / 128;
        let tensors = [
            Tensor::dense(body(src)?, &[128, rows])?,
            Tensor::dense(body(dst)?, &[128, rows])?,
        ];
        Ok(Operation::Tpc(kernel.launch(
            &owned,
            code,
            &tensors,
            &[bias],
            IndexSpace {
                base: [0; 5],
                grid: [1, rows, 1, 1, 1],
                box_size: [1, 2, 1, 1, 1],
                first_tpc: 0,
            },
            cache,
        )?))
    };
    let mut graph = vec![Node {
        op: Operation::Gemm(Gemm::bf16(d, d, d, bf(0)?, bf(1)?, bf(2)?)?),
        after: vec![],
    }];
    let stages = if diamond { 2 } else { 24 };
    for i in 0..stages {
        let parent = if diamond { 0 } else { i };
        let bias = if i % 2 == 0 { 0x4000 } else { 0xc080 };
        let cache = if i == 0 {
            Cache::Prefetch
        } else {
            Cache::Resident
        };
        graph.push(Node {
            op: add(parent + 2, i + 3, bias, cache)?,
            after: vec![parent],
        });
    }
    let c = body(stages + 3)?;
    let (left, right, after) = if diamond {
        (3, 4, vec![1, 2])
    } else {
        (26, 2, vec![24, 0])
    };
    graph.push(Node {
        op: Operation::Fp32(Fp32Gemm::new(
            d,
            d,
            d,
            BLayout::Kn,
            bf(left)?,
            bf(right)?,
            Fp32Matrix::new(c.address(), c.bytes(), d),
        )?),
        after,
    });
    Ok(graph)
}

pub(super) fn run(s: &mut Session, kernel: &Authenticated<'_>) -> Result<()> {
    for (label, diamond) in [("diamond", true), ("chain", false)] {
        let start = s.counts();
        let init = reference(0, diamond);
        let p = s.prepare(
            &buffers(&init),
            &[kernel],
            |spans, code| nodes(spans, code[0], kernel, diamond),
            true,
        )?;
        let (sobs, credits, serial) = if diamond {
            ([4, 48], 10, 4)
        } else {
            ([4, 576], 76, 26)
        };
        if p.graph.counters() != sobs || p.graph.increments() != credits || p.serial.len() != serial
        {
            return Err("unexpected fixture plan".into());
        }
        let grouped = p.grouped.as_ref().ok_or("missing grouped fixture")?;
        let (group_sobs, group_credits) = if diamond {
            ([2, 24], 8)
        } else {
            ([2, 576], 75)
        };
        if grouped.counters() != group_sobs || grouped.increments() != group_credits {
            return Err("unexpected grouped fixture plan".into());
        }
        let mut grouped_times = vec![];
        let mut host = vec![];
        let mut dag = vec![];
        let mut doorbell = vec![];
        for i in 0..PAIRS {
            let data = reference(i, diamond);
            for j in 0..3 {
                let arm = (i + j) % 3;
                let graph = [None, Some(&p.graph), Some(grouped)][arm];
                let (t, _, _) = p.trial(s, &buffers(&data), graph)?;
                if i >= 2 {
                    match arm {
                        0 => host.push(t.drained),
                        1 => {
                            dag.push(t.drained);
                            doorbell.push(t.doorbell);
                        }
                        _ => grouped_times.push(t.drained),
                    }
                }
            }
        }
        p.check_images(s)?;
        let counts = delta(s.counts(), start);
        let pairs = PAIRS as u64;
        let work = (u64::from(credits + group_credits) + serial as u64) * pairs;
        let copies = 3 * (serial as u64 + 2) * pairs;
        if counts != [work, 4 + copies, 8 + copies] {
            return Err(format!("unexpected {label} CGs {counts:?}").into());
        }
        compute::report_distribution("host-fenced", host);
        compute::report_distribution("single publication", dag);
        compute::report_distribution("DAG doorbell", doorbell);
        compute::report_distribution("grouped publication", grouped_times);
        println!(
            "PASS {label} exact BF16/FP32 + guards, per-node/grouped SOBs {sobs:?}/{group_sobs:?} + six zeros per DAG, compute/TX/RX {counts:?}, cumulative {:?}",
            s.counts()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{kernel::Kernel, packets::SyncPool, tpc::BF16_ADD};
    use g2cf_proto::crypto::sha384;

    #[test]
    fn fixture_images_fit_live_allocations_and_the_reference_changes() {
        let text = [0; 32];
        let mut spec = BF16_ADD;
        spec.text_sha384 = sha384(&text);
        let kernel = spec.authenticate(Kernel::binary(&text).unwrap()).unwrap();
        for diamond in [true, false] {
            let data = reference(1, diamond);
            let next = reference(2, diamond);
            for ((_, expected), (_, changed)) in data.iter().zip(next) {
                assert_ne!(expected, &changed);
                assert_eq!(expected[..GUARD], [0xa5; GUARD]);
                assert_eq!(expected[expected.len() - GUARD..], [0xa5; GUARD]);
            }
            let mut s = Arena::sram(SRAM_BYTES).unwrap();
            let mut h = Arena::hbm(0x1001_6000_4000_0000, 32 << 20).unwrap();
            let spans: Vec<_> = buffers(&data)
                .iter()
                .map(|b| {
                    let arena = if b.memory == Memory::Hbm {
                        &mut h
                    } else {
                        &mut s
                    };
                    arena.persistent(b.initial.len() as u64, 128).unwrap()
                })
                .collect();
            let mut shared = Arena::hbm(0x1001_6000_5000_0000, 1 << 20).unwrap();
            let code = shared.persistent(KERNEL_BYTES, KERNEL_BYTES).unwrap();
            let table = nodes(&spans, code, &kernel, diamond).unwrap();
            let pool = SyncPool::new(0x1000_007f_fc50_0000, 512, 8, 640, 24).unwrap();
            let count = if diamond { 10 } else { 76 };
            let commands = shared.persistent(count * 4096, 4096).unwrap();
            let graph = Dag::new(&table, &spans, commands, &[(code, &kernel)], &pool).unwrap();
            assert_eq!(graph.image().0, commands);
            assert_eq!(graph.counters(), if diamond { [4, 48] } else { [4, 576] });
            if !diamond {
                // A single join rearms the same row for TPC 576 then MME 2.
                let bytes = &graph.image().1[74 * 4096..];
                assert_eq!(&bytes[..4], &0x0480_fd40u32.to_le_bytes());
                assert_eq!(&bytes[24..28], &0x0004_fe40u32.to_le_bytes());
            }
        }
    }
}
