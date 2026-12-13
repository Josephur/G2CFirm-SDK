// SPDX-License-Identifier: MIT OR Apache-2.0
//! Standalone fan-in / packed TPC / fan-out hardware fixture and paired
//! three- or four-publication control.
//!
//! Stage 1: eight independent 1 × 2048 × 1024 BF16 GEMMs write eight adjacent
//!          disjoint rows into one resident [8, 1024] SRAM buffer.
//! Stage 2: one checked no-lookup BF16 pairwise TPC node reads all [8, 1024]
//!          rows from SRAM and writes [8, 512] rows into a second SRAM buffer.
//! Stage 3: eight independent 1 × 512 × 2048 BF16 GEMMs each read one [1, 512]
//!          row slice from SRAM and write a distinct output row to HBM.
//! Optional stage 4: a second packed TPC combines adjacent row pairs.
use super::*;
use crate::{
    packets::dag::Operation,
    tpc::{Cache, IndexSpace, Tensor},
};
use g2cf_mme_desc::{Bf16Matrix, Gemm};
use std::time::Duration;

mod chains;
pub use chains::chain_sweep;

const ROWS: usize = 8;
const K1: usize = 2048;
const N1: usize = 1024;
const K2: usize = 512;
const N2: usize = 2048;
const GUARD: usize = 4096;
const PAIRS: usize = 18;
const BIAS_INT: i32 = 7;
const BIAS_BF16: u32 = 0x40e0;
const A_NONZEROS: usize = 6;
const B2_NONZEROS: usize = 3;
pub(super) const HBM_POOL: u64 = 64 << 20;

const BUF_A: usize = 0;
const BUF_B1: usize = 1;
const BUF_B2: usize = 2;
const BUF_MID1: usize = 3;
const BUF_MID2: usize = 4;
const BUF_OUT: usize = 5;
const BUF_REDUCED: usize = 6;

// All values in this fixture are small finite integers. Round separately
// after addition and multiplication, just like the two BF16 instructions.
fn rounded(v: i32) -> i32 {
    let bits = (v as f32).to_bits();
    f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff_0000) as i32
}

fn xorshift(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

#[inline]
fn bf16_bytes(v: i32) -> [u8; 2] {
    let bytes = (v as f32).to_le_bytes();
    [bytes[2], bytes[3]]
}

#[inline]
fn sign_bf16(v: i8) -> [u8; 2] {
    match v {
        -1 => [0x80, 0xbf],
        0 => [0x00, 0x00],
        1 => [0x80, 0x3f],
        _ => unreachable!(),
    }
}

fn guarded_bf16(values: &[i32]) -> Vec<u8> {
    let mut buf = vec![0xa5; GUARD + values.len() * 2 + GUARD];
    for (dst, &v) in buf[GUARD..GUARD + values.len() * 2]
        .chunks_exact_mut(2)
        .zip(values)
    {
        dst.copy_from_slice(&bf16_bytes(v));
    }
    buf
}

struct Banks {
    b1_vals: Vec<i8>,
    b1_bytes: Vec<u8>,
    b2_terms: Vec<[(u16, i8); B2_NONZEROS]>,
    b2_bytes: Vec<u8>,
}

impl Banks {
    fn new() -> Self {
        let mut state = 0x51a7_c30du32;
        let b1_elems = ROWS * K1 * N1;
        let mut b1_vals = vec![0i8; b1_elems];
        let mut b1_bytes = vec![0xa5u8; GUARD + b1_elems * 2 + GUARD];
        for (val, dst) in b1_vals
            .iter_mut()
            .zip(b1_bytes[GUARD..GUARD + b1_elems * 2].chunks_exact_mut(2))
        {
            let v = (xorshift(&mut state) % 3) as i8 - 1;
            *val = v;
            dst.copy_from_slice(&sign_bf16(v));
        }

        let b2_elems = ROWS * K2 * N2;
        let mut b2_terms = Vec::with_capacity(ROWS * N2);
        let mut b2_bytes = vec![0xa5u8; GUARD + b2_elems * 2 + GUARD];
        b2_bytes[GUARD..GUARD + b2_elems * 2].fill(0);
        for r in 0..ROWS {
            let base = GUARD + r * K2 * N2 * 2;
            for col in 0..N2 {
                // Guarantee every row k in 0..K2 participates in multiple output columns.
                let k0 = ((col + r * 37) % K2) as u16;
                let mut k1 = (xorshift(&mut state) as usize % K2) as u16;
                while k1 == k0 {
                    k1 = (k1 + 1) % K2 as u16;
                }
                let mut k2 = (xorshift(&mut state) as usize % K2) as u16;
                while k2 == k0 || k2 == k1 {
                    k2 = (k2 + 1) % K2 as u16;
                }
                let mut terms = [(0u16, 0i8); B2_NONZEROS];
                for (slot, k) in [k0, k1, k2].into_iter().enumerate() {
                    let s = if xorshift(&mut state) & 1 == 0 { 1 } else { -1 };
                    terms[slot] = (k, s);
                    let off = base + (usize::from(k) * N2 + col) * 2;
                    b2_bytes[off..off + 2].copy_from_slice(&sign_bf16(s));
                }
                b2_terms.push(terms);
            }
        }
        Self {
            b1_vals,
            b1_bytes,
            b2_terms,
            b2_bytes,
        }
    }

    fn reference(&self, seed: usize) -> TrialBuffers {
        let mut state = 0x2c91_a843u32 ^ ((seed as u32).wrapping_mul(0x9e37_79b9));
        let mut a = vec![0i32; ROWS * K1];
        let mut mid1 = vec![0i32; ROWS * N1];
        let mut mid2 = vec![0i32; ROWS * K2];
        let mut out = vec![0i32; ROWS * N2];

        for r in 0..ROWS {
            let mut picks = [0usize; A_NONZEROS];
            let mut signs = [0i32; A_NONZEROS];
            for t in 0..A_NONZEROS {
                let mut p = xorshift(&mut state) as usize % K1;
                while picks[..t].contains(&p) {
                    p = (p + 1) % K1;
                }
                let s = if xorshift(&mut state) & 1 == 0 { 1 } else { -1 };
                picks[t] = p;
                signs[t] = s;
                a[r * K1 + p] = s;
            }
            let b1_row_base = r * K1 * N1;
            let m1_row = &mut mid1[r * N1..(r + 1) * N1];
            for t in 0..A_NONZEROS {
                let s = signs[t];
                let b1_slice = &self.b1_vals[b1_row_base + picks[t] * N1..][..N1];
                for (acc, &w) in m1_row.iter_mut().zip(b1_slice) {
                    *acc += s * i32::from(w);
                }
            }
            // mid1 is in [-6, 6]; adding BIAS_INT=7 makes (left + bias) strictly
            // positive in [1, 13], ruling out -0.0 and keeping mid2 exact in [-78, 78].
            let m2_row = &mut mid2[r * K2..(r + 1) * K2];
            for c in 0..K2 {
                let left = m1_row[c];
                let right = m1_row[c + K2];
                m2_row[c] = (left + BIAS_INT) * right;
            }
            // Three unit-sign terms keep every output entry exact in [-234, 234].
            let out_row = &mut out[r * N2..(r + 1) * N2];
            let terms_row = &self.b2_terms[r * N2..(r + 1) * N2];
            for (dst, terms) in out_row.iter_mut().zip(terms_row) {
                let mut sum = 0i32;
                for &(k, s) in terms {
                    sum += i32::from(s) * m2_row[usize::from(k)];
                }
                *dst = sum;
            }
        }

        let a_expected = guarded_bf16(&a);
        let mid1_expected = guarded_bf16(&mid1);
        let mid2_expected = guarded_bf16(&mid2);
        let out_expected = guarded_bf16(&out);
        let mut reduced = Vec::with_capacity(out.len() / 2);
        for pair in out.chunks_exact(2 * N2) {
            let (left, right) = pair.split_at(N2);
            // 256 exceeds the largest possible magnitude, avoiding -0.
            reduced.extend(
                left.iter()
                    .zip(right)
                    .map(|(&a, &b)| rounded(rounded(a + 256) * b)),
            );
        }
        let reduced_expected = guarded_bf16(&reduced);
        TrialBuffers {
            a: a_expected,
            mid1_init: vec![0xa5; mid1_expected.len()],
            mid1_expected,
            mid2_init: vec![0xa5; mid2_expected.len()],
            mid2_expected,
            out_init: vec![0xa5; out_expected.len()],
            out_expected,
            reduced_init: vec![0xa5; reduced_expected.len()],
            reduced_expected,
        }
    }
}

struct TrialBuffers {
    a: Vec<u8>,
    mid1_init: Vec<u8>,
    mid1_expected: Vec<u8>,
    mid2_init: Vec<u8>,
    mid2_expected: Vec<u8>,
    out_init: Vec<u8>,
    out_expected: Vec<u8>,
    reduced_init: Vec<u8>,
    reduced_expected: Vec<u8>,
}

fn buffer_specs<'a>(
    banks: &'a Banks,
    trial: &'a TrialBuffers,
    b1_mem: Memory,
    reduce: bool,
) -> Vec<Buffer<'a>> {
    let mut specs = vec![
        Buffer {
            memory: Memory::Hbm,
            initial: &trial.a,
            expected: &trial.a,
        },
        Buffer {
            memory: b1_mem,
            initial: &banks.b1_bytes,
            expected: &banks.b1_bytes,
        },
        Buffer {
            memory: Memory::Hbm,
            initial: &banks.b2_bytes,
            expected: &banks.b2_bytes,
        },
        Buffer {
            memory: Memory::Sram,
            initial: &trial.mid1_init,
            expected: &trial.mid1_expected,
        },
        Buffer {
            memory: Memory::Sram,
            initial: &trial.mid2_init,
            expected: &trial.mid2_expected,
        },
        Buffer {
            memory: Memory::Hbm,
            initial: &trial.out_init,
            expected: &trial.out_expected,
        },
    ];
    if reduce {
        specs.push(Buffer {
            memory: Memory::Hbm,
            initial: &trial.reduced_init,
            expected: &trial.reduced_expected,
        });
    }
    specs
}

fn nodes(spans: &[Span], code: Span, kernel: &Authenticated<'_>) -> Result<Vec<Node>> {
    let body = |i: usize| spans[i].subspan(GUARD as u64, spans[i].bytes() - 2 * GUARD as u64);
    let a_body = body(BUF_A)?;
    let b1_body = body(BUF_B1)?;
    let b2_body = body(BUF_B2)?;
    let mid1_body = body(BUF_MID1)?;
    let mid2_body = body(BUF_MID2)?;
    let out_body = body(BUF_OUT)?;

    let mut graph = Vec::with_capacity(2 * ROWS + 1);
    let a_row_bytes = (K1 * 2) as u64;
    let b1_mat_bytes = (K1 * N1 * 2) as u64;
    let mid1_row_bytes = (N1 * 2) as u64;
    for r in 0..ROWS as u64 {
        let a = Bf16Matrix::new(a_body.address() + r * a_row_bytes, a_row_bytes, K1 as u32);
        let b = Bf16Matrix::new(
            b1_body.address() + r * b1_mat_bytes,
            b1_mat_bytes,
            N1 as u32,
        );
        let c = Bf16Matrix::new(
            mid1_body.address() + r * mid1_row_bytes,
            mid1_row_bytes,
            N1 as u32,
        );
        graph.push(Node {
            op: Operation::Gemm(Gemm::bf16(1, K1 as u32, N1 as u32, a, b, c)?),
            after: vec![],
        });
    }

    let mut owned = spans.to_vec();
    owned.push(code);
    let chunks = (K2 / 128) as u32;
    let tensors = [
        Tensor::dense(mid1_body, &[128, chunks, 2, ROWS as u32])?,
        Tensor::dense(mid2_body, &[128, chunks, ROWS as u32])?,
    ];
    let tpc = kernel.launch(
        &owned,
        code,
        &tensors,
        &[BIAS_BF16],
        IndexSpace {
            base: [0; 5],
            grid: [1, chunks, ROWS as u32, 1, 1],
            box_size: [1, 2, 1, 1, 1],
            first_tpc: 0,
        },
        Cache::Prefetch,
    )?;
    graph.push(Node {
        op: Operation::Tpc(tpc),
        after: (0..ROWS).collect(),
    });

    let mid2_row_bytes = (K2 * 2) as u64;
    let b2_mat_bytes = (K2 * N2 * 2) as u64;
    let out_row_bytes = (N2 * 2) as u64;
    for r in 0..ROWS as u64 {
        let a = Bf16Matrix::new(
            mid2_body.address() + r * mid2_row_bytes,
            mid2_row_bytes,
            K2 as u32,
        );
        let b = Bf16Matrix::new(
            b2_body.address() + r * b2_mat_bytes,
            b2_mat_bytes,
            N2 as u32,
        );
        let c = Bf16Matrix::new(
            out_body.address() + r * out_row_bytes,
            out_row_bytes,
            N2 as u32,
        );
        graph.push(Node {
            op: Operation::Gemm(Gemm::bf16(1, K2 as u32, N2 as u32, a, b, c)?),
            after: vec![ROWS],
        });
    }
    if spans.len() > BUF_REDUCED {
        let chunks = (N2 / 128) as u32;
        let pairs = (ROWS / 2) as u32;
        let launch = kernel.launch(
            &owned,
            code,
            &[
                Tensor::dense(out_body, &[128, chunks, 2, pairs])?,
                Tensor::dense(body(BUF_REDUCED)?, &[128, chunks, pairs])?,
            ],
            &[0x4380], // 256 BF16
            IndexSpace {
                base: [0; 5],
                grid: [1, chunks, pairs, 1, 1],
                box_size: [1, 4, 1, 1, 1],
                first_tpc: 0,
            },
            Cache::Resident,
        )?;
        graph.push(Node {
            op: Operation::Tpc(launch),
            after: (ROWS + 1..=2 * ROWS).collect(),
        });
    }
    Ok(graph)
}

fn check_buffer(s: &mut Session, span: Span, expected: &[u8], name: &str) -> Result<()> {
    let data = s.download(span)?;
    if data != expected {
        let at = data.iter().zip(expected).position(|(x, y)| x != y);
        return Err(format!("slice DAG buffer {name} differs at byte {at:?}").into());
    }
    Ok(())
}

fn run_stages(s: &mut Session, jobs: &[Job]) -> Result<(Duration, Duration)> {
    let end = 2 * ROWS + 1;
    let stages = [
        &jobs[..ROWS],
        &jobs[ROWS..ROWS + 1],
        &jobs[ROWS + 1..end],
        &jobs[end..],
    ];
    let mut summed = Duration::ZERO;
    let mut first = None;
    let mut last = None;
    for stage in stages.into_iter().filter(|stage| !stage.is_empty()) {
        let mut ccb = s.compute.builder()?;
        for job in stage {
            ccb.compute(
                s.compute.info.index,
                s.compute.completion(),
                std::slice::from_ref(job),
            )?;
        }
        let t = s.compute.submit(&s.dev, ccb, stage.len() as u32)?;
        summed += t.drained;
        if first.is_none() {
            first = Some(t.submitted);
        }
        last = Some(t.completed);
    }
    let wall = last.unwrap().duration_since(first.unwrap());
    Ok((summed, wall))
}

pub(super) fn run(s: &mut Session, kernel: &Authenticated<'_>) -> Result<()> {
    let banks = Banks::new();
    let init = banks.reference(0);
    for (label, b1_mem, reduce) in [
        ("sram-b1 17", Memory::Sram, false),
        ("hbm-b1 17", Memory::Hbm, false),
        ("sram-b1 18", Memory::Sram, true),
        ("hbm-b1 18", Memory::Hbm, true),
    ] {
        let start = s.counts();
        let p = s.prepare(
            &buffer_specs(&banks, &init, b1_mem, reduce),
            &[kernel],
            |spans, code| nodes(spans, code[0], kernel),
            true,
        )?;
        let grouped = p.grouped.as_ref().ok_or("missing grouped slice plan")?;
        let (expected_sobs, credits, group_sobs, group_credits, serial_jobs) = if reduce {
            ([32, 48], 38, [4, 24], 23, 18)
        } else {
            ([32, 24], 35, [2, 24], 20, 17)
        };
        if p.graph.counters() != expected_sobs
            || p.graph.increments() != credits
            || grouped.counters() != group_sobs
            || grouped.increments() != group_credits
            || p.serial.len() != serial_jobs
        {
            return Err(format!("unexpected {label} plan").into());
        }
        // Upload both immutable weight banks once per placement and verify
        // them after each initial arm and after the final trial.
        s.upload(p.buffers[BUF_B1], &banks.b1_bytes)?;
        s.upload(p.buffers[BUF_B2], &banks.b2_bytes)?;

        let mut stage_summed = Vec::new();
        let mut stage_wall = Vec::new();
        let mut single = Vec::new();
        let mut grouped_times = Vec::new();
        let mut doorbells = [Vec::new(), Vec::new()];

        for i in 0..PAIRS {
            let trial = banks.reference(i);
            for j in 0..3 {
                let arm = (i + j) % 3;
                if p.sync.all_counters() != [0; 8] {
                    return Err("invalid initial slice DAG SOB state".into());
                }
                s.upload(p.buffers[BUF_A], &trial.a)?;
                s.upload(p.buffers[BUF_MID1], &trial.mid1_init)?;
                s.upload(p.buffers[BUF_MID2], &trial.mid2_init)?;
                s.upload(p.buffers[BUF_OUT], &trial.out_init)?;

                if reduce {
                    s.upload(p.buffers[BUF_REDUCED], &trial.reduced_init)?;
                }
                if arm != 0 {
                    let graph = if arm == 1 { &p.graph } else { grouped };
                    let ccb = s.dag_ccb(graph)?;
                    let t = s.compute.submit(&s.dev, ccb, graph.increments())?;
                    let mut want = [0u32; 8];
                    want[..2].copy_from_slice(&graph.counters());
                    let sobs = p.sync.all_counters();
                    if sobs != want {
                        return Err(format!("{label} DAG SOBs {sobs:?}, expected {want:?}").into());
                    }
                    p.sync.clear_pair(&s.dev.api)?;
                    if i >= 2 {
                        doorbells[arm - 1].push(t.doorbell);
                        if arm == 1 {
                            single.push(t.drained);
                        } else {
                            grouped_times.push(t.drained);
                        }
                    }
                } else {
                    let (summed, wall) = run_stages(s, &p.serial)?;
                    let sobs = p.sync.all_counters();
                    if sobs != [0; 8] {
                        return Err(format!("{label} staged SOBs {sobs:?}, expected zeros").into());
                    }
                    if i >= 2 {
                        stage_summed.push(summed);
                        stage_wall.push(wall);
                    }
                }

                check_buffer(s, p.buffers[BUF_A], &trial.a, "A")?;
                check_buffer(s, p.buffers[BUF_MID1], &trial.mid1_expected, "mid1")?;
                check_buffer(s, p.buffers[BUF_MID2], &trial.mid2_expected, "mid2")?;
                check_buffer(s, p.buffers[BUF_OUT], &trial.out_expected, "out")?;
                if reduce {
                    check_buffer(
                        s,
                        p.buffers[BUF_REDUCED],
                        &trial.reduced_expected,
                        "reduced",
                    )?;
                }
                if i == 0 {
                    check_buffer(s, p.buffers[BUF_B1], &banks.b1_bytes, "B1")?;
                    check_buffer(s, p.buffers[BUF_B2], &banks.b2_bytes, "B2")?;
                }
            }
        }
        check_buffer(s, p.buffers[BUF_B1], &banks.b1_bytes, "B1-final")?;
        check_buffer(s, p.buffers[BUF_B2], &banks.b2_bytes, "B2-final")?;
        p.check_images(s)?;

        let counts = delta(s.counts(), start);
        let pairs = PAIRS as u64;
        let expected_compute = (u64::from(credits + group_credits) + serial_jobs as u64) * pairs;
        let bank_chunks = (banks.b1_bytes.len() as u64).div_ceil(STAGING)
            + (banks.b2_bytes.len() as u64).div_ceil(STAGING);
        let copies = 3 * (4 + u64::from(reduce)) * pairs;
        let expected_tx = 4 + bank_chunks + copies;
        let expected_rx = 8 + 4 * bank_chunks + copies;
        if counts != [expected_compute, expected_tx, expected_rx] {
            return Err(format!(
                "unexpected {label} CGs {counts:?}, expected {:?}",
                [expected_compute, expected_tx, expected_rx]
            )
            .into());
        }
        compute::report_distribution(&format!("{label} staged summed"), stage_summed);
        compute::report_distribution(&format!("{label} staged wall"), stage_wall);
        compute::report_distribution(&format!("{label} per-node"), single);
        compute::report_distribution(&format!("{label} grouped"), grouped_times);
        let [single_db, grouped_db] = doorbells;
        compute::report_distribution(&format!("{label} per-node doorbell"), single_db);
        compute::report_distribution(&format!("{label} grouped doorbell"), grouped_db);
        println!(
            "PASS {label} exact BF16 8->1->8 + intermediates + guards, SOBs {expected_sobs:?}/{group_sobs:?} + six zeros per DAG, compute/TX/RX {counts:?}, cumulative {:?}",
            s.counts()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{kernel::Kernel, packets::SyncPool, tpc::BF16_PAIR};
    use g2cf_proto::crypto::sha384;

    #[test]
    fn slice_fixture_plans_both_placements_with_exact_reference() {
        assert_eq!((BIAS_INT as f32).to_bits() >> 16, BIAS_BF16);
        assert_eq!(sign_bf16(-1), bf16_bytes(-1));
        assert_eq!(sign_bf16(0), bf16_bytes(0));
        assert_eq!(sign_bf16(1), bf16_bytes(1));
        let banks = Banks::new();
        let t1 = banks.reference(1);
        let t2 = banks.reference(2);
        assert_ne!(t1.a, t2.a);
        assert_ne!(t1.mid1_expected, t2.mid1_expected);
        assert_ne!(t1.mid2_expected, t2.mid2_expected);
        assert_ne!(t1.out_expected, t2.out_expected);
        for buf in [
            &t1.a,
            &t1.mid1_expected,
            &t1.mid2_expected,
            &t1.out_expected,
            &banks.b1_bytes,
            &banks.b2_bytes,
        ] {
            assert_eq!(buf[..GUARD], [0xa5; GUARD]);
            assert_eq!(buf[buf.len() - GUARD..], [0xa5; GUARD]);
        }
        // Verify no -0.0 (0x8000) in any expected payload.
        for buf in [&t1.mid1_expected, &t1.mid2_expected, &t1.out_expected] {
            assert!(
                buf[GUARD..buf.len() - GUARD]
                    .chunks_exact(2)
                    .all(|b| b != [0x00, 0x80])
            );
        }
        let text = [0u8; 32];
        let mut spec = BF16_PAIR;
        spec.text_sha384 = sha384(&text);
        let kernel = spec.authenticate(Kernel::binary(&text).unwrap()).unwrap();
        let pool = SyncPool::new(0x1000_007f_fc50_0000, 512, 8, 640, 24).unwrap();
        for b1_mem in [Memory::Sram, Memory::Hbm] {
            let mut s = Arena::sram(SRAM_BYTES).unwrap();
            let mut h = Arena::hbm(0x1001_6000_4000_0000, HBM_POOL).unwrap();
            let specs = buffer_specs(&banks, &t1, b1_mem, false);
            let spans: Vec<_> = specs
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
            let table = nodes(&spans, code, &kernel).unwrap();
            assert_eq!(table.len(), 17);
            let commands = shared.persistent(35 * 4096, 4096).unwrap();
            let graph = Dag::new(&table, &spans, commands, &[(code, &kernel)], &pool).unwrap();
            assert_eq!(graph.image().0, commands);
            assert_eq!(graph.counters(), [32, 24]);
            assert_eq!(graph.increments(), 35);
            let serial_span = shared.persistent(17 * 4096, 4096).unwrap();
            let (_, _, jobs) =
                Dag::serial(&table, &spans, serial_span, &[(code, &kernel)]).unwrap();
            assert_eq!(jobs.len(), 17);
            let grouped =
                Dag::new_grouped(&table, &spans, commands, &[(code, &kernel)], &pool).unwrap();
            assert_eq!((grouped.counters(), grouped.increments()), ([2, 24], 20));
            let mut full = spans;
            full.push(h.persistent(t1.reduced_init.len() as u64, 128).unwrap());
            let mut table = nodes(&full, code, &kernel).unwrap();
            let space = shared.persistent(38 * 4096, 4096).unwrap();
            let build =
                |nodes: &[Node]| Dag::new_grouped(nodes, &full, space, &[(code, &kernel)], &pool);
            let grouped = build(&table).unwrap();
            assert_eq!((grouped.counters(), grouped.increments()), ([4, 24], 23));
            table[17].after.pop();
            assert!(build(&table).is_err());
        }
    }
}
