// SPDX-License-Identifier: MIT OR Apache-2.0
//! Compile persistent direct jobs. Programs, contexts and lists live together
//! in hbm_shared and are read back before the first compute submission.

use super::*;
pub(crate) mod bf16_silu;
mod chain;
pub(super) mod fp32;
mod geometry;
pub(crate) mod lookup;
pub(crate) mod mixed;
pub(crate) mod mme;
pub(crate) mod native;
mod overlap;
pub(crate) mod special;
mod tpc_live;
pub(crate) mod vlm;
use crate::golden::Golden;
use crate::packets::{self, Group, Job};
use g2cf_mme_desc::{CMD_COMMIT, Gemm, Input, MAX_M, N};
use std::time::Duration;

const PAGE: u64 = 4096;
const MME_PAGES: u64 = 4;
const GUARD: u64 = 2 * N as u64;
const OUTPUT: u64 = GUARD * MAX_M as u64;
const POISON: u8 = 0xa5;

struct Matrices {
    a: Span,
    b: Span,
    c: Span,
    guarded: Span,
}

impl Matrices {
    fn new(pool: Span, gold: &Golden) -> Result<Self> {
        let a = pool.subspan(0, gold.a.len() as u64)?;
        let b = pool.subspan(a.bytes(), gold.b.len() as u64)?;
        let guarded = pool.subspan(a.bytes() + b.bytes(), OUTPUT + 2 * GUARD)?;
        let c = guarded.subspan(GUARD, OUTPUT)?;
        Ok(Self { a, b, c, guarded })
    }

    fn check(&self, rows: u32, gold: &Golden, actual: &[u8]) -> Result<()> {
        let start = GUARD as usize;
        let end = start + rows as usize * GUARD as usize;
        if actual.len() != self.guarded.bytes() as usize
            || end > actual.len()
            || actual[..start]
                .iter()
                .chain(&actual[end..])
                .any(|&v| v != POISON)
        {
            return Err(format!("output guard changed at M={rows}").into());
        }
        gold.check(rows, &actual[start..end])?;
        Ok(())
    }
}

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|v| v.to_le_bytes()).collect()
}

// The three disjoint regions fit one aligned shared page.
fn pack(
    page: Span,
    group: Group,
    completions: u32,
    program: &[u32],
    context: &[u32],
    ecb: &[u32],
) -> Result<(Job, Vec<u8>)> {
    let per_engine = group == Group::Mme;
    let expected = if per_engine {
        (368, 9, 192)
    } else {
        (program.len(), 22, 128)
    };
    if !page.address().is_multiple_of(PAGE)
        || page.bytes() != PAGE
        || completions == 0
        || (program.len(), context.len(), ecb.len()) != expected
        || program.is_empty()
        || program.len() > 512
    {
        return Err("invalid persistent command page".into());
    }
    let mut image = vec![0; PAGE as usize];
    for (offset, data) in [(0, program), (2048, context), (2304, ecb)] {
        let payload = bytes(data);
        page.subspan(offset as u64, payload.len() as u64)?;
        image[offset..offset + payload.len()].copy_from_slice(&payload);
    }
    let job = Job {
        group,
        program: page.address(),
        program_bytes: (program.len() * if per_engine { 2 } else { 4 }) as u32,
        context: Some(page.address() + 2048),
        ecb: (page.address() + 2304) as u32,
        per_engine,
        completions,
    };
    Ok((job, image))
}

impl Session {
    fn put_page(
        &mut self,
        index: u64,
        group: Group,
        program: &[u32],
        context: &[u32],
        ecb: &[u32],
    ) -> Result<Job> {
        let page = self.shared_span()?.subspan(
            index.checked_mul(PAGE).ok_or("command page overflow")?,
            PAGE,
        )?;
        let completions = match group {
            Group::Mme => self.mme.num_completions,
            Group::Tpc => self.tpc.num_completions,
            Group::Edma => return Err("eDMA requires a checked ranked DAG".into()),
        };
        let (job, image) = pack(page, group, completions, program, context, ecb)?;
        self.upload(page, &image)?;
        if self.download(page)? != image {
            return Err("shared command readback mismatch".into());
        }
        Ok(job)
    }

    fn prepare_mme(&mut self, matrices: &Matrices, rows: u32, input: Input) -> Result<Vec<Job>> {
        let plan = Gemm::new(
            rows,
            input,
            matrices.a.address(),
            matrices.b.address(),
            matrices.c.address(),
        )?;
        if u64::from(plan.tile_count()) > MME_PAGES {
            return Err("too many MME tiles".into());
        }
        let mut jobs = Vec::new();
        for tile in 0..plan.tile_count() {
            let mut program = Vec::with_capacity(368);
            for engine in 0..2 {
                let desc = plan.descriptor(tile, engine, 0)?;
                program.extend(packets::mme_program(desc.words())?);
            }
            jobs.push(self.put_page(
                tile.into(),
                Group::Mme,
                &program,
                &packets::mme_context(CMD_COMMIT),
                &packets::mme_ecb(736, true)?,
            )?);
        }
        Ok(jobs)
    }

    pub(super) fn gemms(&mut self, smoke: bool) -> Result<()> {
        let mut latencies = Vec::new();
        let poison = vec![POISON; (OUTPUT + GUARD * 2) as usize];
        for input in [
            Input::Bf16,
            Input::Fp8_143 {
                bias_a: 7,
                bias_b: 7,
            },
            Input::Fp8_143 {
                bias_a: 7,
                bias_b: 11,
            },
            Input::Fp8_143 {
                bias_a: 3,
                bias_b: 7,
            },
        ] {
            let gold = Golden::new(input);
            for (name, pool) in [("HBM", self.hbm), ("SRAM", self.sram)] {
                let m = Matrices::new(pool, &gold)?;
                self.upload(m.a, &gold.a)?;
                self.upload(m.b, &gold.b)?;
                let shapes = (1..=16).chain([64, 65, 128, 255, 256, 512, 513, 1024, 2047, 2048]);
                for rows in shapes.filter(|r| !smoke || *r == 16) {
                    let jobs = self.prepare_mme(&m, rows, input)?;
                    self.upload(m.guarded, &poison)?;
                    eprintln!("checking {name} {input:?} M={rows}, {} tiles", jobs.len());
                    let mut elapsed = Duration::ZERO;
                    for job in &jobs {
                        let timing = self.execute(&[*job])?;
                        latencies.push(timing.doorbell);
                        elapsed += timing.drained;
                    }
                    m.check(rows, &gold, &self.download(m.guarded)?)?;
                    println!(
                        "PASS {name} {input:?} M={rows} exact + guards, {:.3} us submit+drain, compute CG={}",
                        elapsed.as_secs_f64() * 1e6,
                        self.compute.state.current_value
                    );
                    if smoke {
                        return Ok(());
                    }
                }
            }
        }
        report_distribution("SCAL doorbell", latencies);
        Ok(())
    }
}

pub(super) fn report_distribution(label: &str, mut samples: Vec<Duration>) {
    samples.sort_unstable();
    let n = samples.len();
    let us = |i: usize| samples[i].as_secs_f64() * 1e6;
    println!(
        "{label} n={n} p50={:.3} p95={:.3} max={:.3} us",
        (us((n - 1) / 2) + us(n / 2)) * 0.5,
        us((n * 95).div_ceil(100) - 1),
        us(n - 1)
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn separate_command_regions_and_tile_limit() {
        let pool = Arena::hbm(0x1001_6000_5000_0000, PAGE).unwrap().backing();
        let (job, data) = pack(pool, Group::Mme, 4, &[1; 368], &[2; 9], &[3; 192]).unwrap();
        assert_eq!(job.program_bytes, 736);
        assert_eq!(job.context, Some(pool.address() + 2048));
        assert_eq!(job.ecb, 0x5000_0900);
        assert_eq!(
            (data[1468], data[1472], data[2048], data[2304], data[3072]),
            (1, 0, 2, 3, 0)
        );
        assert!(pack(pool, Group::Mme, 4, &[1; 367], &[2; 9], &[3; 192]).is_err());
        assert!(pack(pool, Group::Tpc, 24, &[1; 513], &[2; 22], &[3; 128]).is_err());
    }
}
