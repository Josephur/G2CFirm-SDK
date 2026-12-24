// SPDX-License-Identifier: MIT OR Apache-2.0
use super::plans::{Arm, Case, Data, Result, checked, offline, reference, shuffled, tiles, timed};
use g2cf_exec::{
    packets::dag::Node,
    runtime::dag::{DagConfig, DagSession, PreparedDag, ResidentBuffer},
};

pub const PAD: usize = 4096;
const POOL: u64 = 256 << 20;
const SRAM: u64 = 32 << 20;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Series {
    Pilot,
    Check,
    Timed,
}

/// Noise that no product stores. Every byte depends on the seed.
pub fn noise(bytes: usize, seed: u32) -> Vec<u8> {
    let mut rng = super::plans::Rng(seed | 1);
    let words = (0..bytes.div_ceil(4)).flat_map(|_| rng.next().to_le_bytes());
    words.take(bytes).collect()
}

pub fn same(got: &[u8], want: &[u8], label: &str) -> Result<()> {
    if got == want {
        return Ok(());
    }
    let differ = got.iter().zip(want).filter(|(a, b)| a != b).count();
    let first = got.iter().zip(want).position(|(a, b)| a != b);
    Err(format!("{label}: {differ} bytes differ, first {first:?}").into())
}

/// One submission with its completion and descriptor counts.
pub fn call(s: &mut DagSession, p: &PreparedDag, descriptors: u32) -> Result<u128> {
    let before = s.completions();
    let r = s.run(p)?;
    if r.compute_increments != p.increments()
        || r.sobs[..2] != p.counters()
        || r.sobs[2..] != [0; 6]
        || s.completions()
            != [
                before[0] + u64::from(r.compute_increments),
                before[1],
                before[2],
            ]
        || (r.mme_patched, r.mme_skipped, r.mme_passthrough) != (0, 0, descriptors)
    {
        return Err(format!("unexpected completion {r:?}").into());
    }
    Ok(r.submit_to_drain.as_nanos())
}

/// Buffers of A, B and C with the offset of each guarded matrix.
struct Place([(ResidentBuffer, u64); 3]);

impl Place {
    /// Upload with patterned guards on both sides, then read it back.
    fn put(&self, s: &mut DagSession, i: usize, bytes: &[u8]) -> Result<()> {
        let (buffer, offset) = self.0[i];
        let mut image = noise(bytes.len() + 2 * PAD, 0x7e57 + i as u32);
        image[PAD..PAD + bytes.len()].copy_from_slice(bytes);
        s.upload_range(buffer, offset, &image)?;
        same(
            &s.download_range(buffer, offset, image.len() as u64)?,
            &image,
            "input",
        )
    }

    /// Fill C and its guards with noise, run once and return the product.
    fn output(
        &self,
        s: &mut DagSession,
        b: &Bound,
        bytes: usize,
        seed: u32,
        label: &str,
    ) -> Result<Vec<u8>> {
        let (buffer, offset) = self.0[2];
        let mut want = noise(bytes + 2 * PAD, seed);
        s.upload_range(buffer, offset, &want)?;
        call(s, &b.program, b.descriptors)?;
        let mut got = s.download_range(buffer, offset, want.len() as u64)?;
        let active = PAD..PAD + bytes;
        want[active.clone()].copy_from_slice(&got[active.clone()]);
        same(&got, &want, &format!("{label}: guards"))?;
        got.truncate(active.end);
        Ok(got.split_off(PAD))
    }
}

struct Bound {
    arm: Arm,
    program: PreparedDag,
    descriptors: u32,
}

fn sweep(
    s: &mut DagSession,
    series: Series,
    bias: [u8; 2],
    rounds: usize,
    reverse: bool,
) -> Result<()> {
    let hbm = s.alloc_hbm_aligned(POOL, PAD as u64)?;
    let sram = s.alloc_sram_aligned(SRAM, PAD as u64)?;
    let pages = s.free_command_pages();
    let cases = match series {
        Series::Pilot => checked()[..4].to_vec(),
        Series::Check => checked(),
        Series::Timed => timed(),
    };
    let cases = cases.into_iter().map(|c| Case { bias, ..c });
    let mut cases: Vec<_> = cases.enumerate().collect();
    if reverse {
        cases.reverse();
    }
    let (mut calls, mut compared) = (0u64, 0u64);
    for (id, case) in cases {
        let sizes = case.bytes();
        let mut next = 0;
        let place = Place(sizes.map(|bytes| {
            let offset = next;
            next += (bytes as u64 + 2 * PAD as u64).next_multiple_of(PAD as u64);
            (if case.sram { sram } else { hbm }, offset)
        }));
        if next > if case.sram { SRAM } else { POOL } {
            return Err(format!("{case:?} needs {next} bytes").into());
        }
        let bases = place.0.map(|(b, at)| b.address() + at + PAD as u64);
        let mut arms = vec![];
        for arm in case.arms(series != Series::Timed) {
            let ops = case.product(arm, bases)?;
            let descriptors = ops.iter().map(tiles).sum();
            let nodes: Vec<_> = ops
                .into_iter()
                .map(|op| Node { op, after: vec![] })
                .collect();
            let program = s.prepare_tiled_windows(|b| b.with_tiled_dependencies(nodes))?;
            s.verify_program(&program)?;
            arms.push(Bound {
                arm,
                program,
                descriptors,
            });
        }
        let [_, k, _] = case.shape;
        let elements = u64::from(case.shape[0] * case.shape[2]);
        let seed = 0x0134_0001 + 977 * id as u32;
        let order = shuffled(k, seed ^ 0x3333);
        for data in [Data::Mixed, Data::Cancel, Data::Exact] {
            let inputs = data.operands(case.shape, &order, seed);
            place.put(s, 0, &inputs[0])?;
            place.put(s, 1, &inputs[1])?;
            let mut control = (data == Data::Exact).then(|| reference(&case, &inputs));
            for (i, b) in arms.iter().enumerate() {
                let label = format!("{case:?} {data:?} {:?}", b.arm);
                let got = place.output(s, b, sizes[2], seed + i as u32, &label)?;
                same(&got, control.get_or_insert_with(|| got.clone()), &label)?;
                calls += 1;
                compared += elements;
            }
            for (i, v) in inputs.iter().enumerate() {
                let (buffer, at) = place.0[i];
                let got = s.download_range(buffer, at + PAD as u64, v.len() as u64)?;
                same(&got, v, "input after the runs")?;
            }
            if data == Data::Exact {
                continue;
            }
            // The same terms in another order. This shows how many outputs
            // a different accumulation order would have changed.
            let other = data.operands(case.shape, &shuffled(k, seed ^ 0x4444), seed);
            place.put(s, 0, &other[0])?;
            place.put(s, 1, &other[1])?;
            let got = place.output(s, &arms[0], sizes[2], seed + 90, "shuffled")?;
            calls += 1;
            let width = case.out_bytes() as usize;
            let was = control.ok_or("no control")?;
            let moved = got.chunks(width).zip(was.chunks(width));
            println!(
                "ORDER,{id},{:?},{},{data:?},{},{elements}",
                case.shape,
                case.out_bytes(),
                moved.filter(|(a, b)| a != b).count()
            );
        }
        // The timed calls use the exact operands, which are uploaded last.
        let mut times = vec![vec![]; arms.len()];
        for round in 0..if rounds == 0 { 0 } else { rounds + 2 } {
            for pos in 0..arms.len() {
                let turn = (pos + round / 2) % arms.len();
                let i = if reverse ^ (round % 2 != 0) {
                    arms.len() - 1 - turn
                } else {
                    turn
                };
                let ns = call(s, &arms[i].program, arms[i].descriptors)?;
                calls += 1;
                // Two warmup rounds.
                if round >= 2 {
                    times[i].push(ns.to_string());
                }
            }
        }
        if rounds != 0 {
            let want = reference(&case, &Data::Exact.operands(case.shape, &order, seed));
            for (i, b) in arms.iter().enumerate() {
                let label = format!("{case:?} {:?} after timing", b.arm);
                let got = place.output(s, b, sizes[2], seed + 40 + i as u32, &label)?;
                same(&got, &want, &label)?;
                calls += 1;
                compared += elements;
            }
        }
        for (b, t) in arms.into_iter().zip(times) {
            let [m, k, n] = case.shape;
            println!(
                "ROW,{},{id},{m},{k},{n},{},{},{:?},{},{},{},{}",
                if reverse { "reverse" } else { "forward" },
                if case.fp32 { "FP32" } else { "BF16" },
                if case.sram { "SRAM" } else { "HBM" },
                b.arm,
                b.descriptors,
                b.program.increments(),
                b.program.command_pages(),
                t.join(" ")
            );
            s.verify_program(&b.program)?;
            s.release(b.program)?;
        }
        if s.free_command_pages() != pages {
            return Err("command pages retained".into());
        }
    }
    println!("PASS rounds={rounds} reverse={reverse} calls={calls} outputs={compared}");
    Ok(())
}

/// Row blocks of up to 2048 rows under all three list policies, against
/// the 64-row tiles in stock windows.
fn lists(s: &mut DagSession) -> Result<()> {
    let hbm = s.alloc_hbm_aligned(POOL, PAD as u64)?;
    let mut calls = 0;
    for (id, shape) in [
        [256, 256, 4096],
        [256, 1024, 256],
        [800, 512, 4096],
        [2048, 1024, 512],
        [2048, 256, 4096],
    ]
    .into_iter()
    .enumerate()
    {
        for fp32 in [false, true] {
            let case = Case {
                shape,
                fp32,
                sram: false,
                bias: [7; 2],
            };
            let place = Place([0, 16, 32].map(|v| (hbm, v << 20)));
            let bases = place.0.map(|(b, at)| b.address() + at + PAD as u64);
            let seed = 0x0134_5001 + 977 * id as u32;
            let order = shuffled(shape[1], seed);
            for (i, v) in Data::Cancel
                .operands(shape, &order, seed)
                .iter()
                .enumerate()
            {
                place.put(s, i, v)?;
            }
            let mut control = None;
            for arm in [Arm::Std, Arm::Block(128), Arm::Block(256), Arm::Block(512)] {
                for policy in ["windows", "lists", "tiles"] {
                    let ops = case.product(arm, bases)?;
                    let descriptors = ops.iter().map(tiles).sum();
                    let nodes: Vec<_> = ops
                        .into_iter()
                        .map(|op| Node { op, after: vec![] })
                        .collect();
                    let bind = |b: &g2cf_exec::runtime::dag::DagBinder<'_>| {
                        b.with_tiled_dependencies(nodes)
                    };
                    let program = match policy {
                        "windows" => s.prepare_tiled_windows(bind),
                        "lists" => s.prepare_tiled_mixed_pipeline(bind),
                        _ => s.prepare_mixed_pipeline(bind),
                    }?;
                    s.verify_program(&program)?;
                    let b = Bound {
                        arm,
                        program,
                        descriptors,
                    };
                    let label = format!("{case:?} {arm:?} {policy}");
                    let got = place.output(s, &b, case.bytes()[2], seed + calls, &label)?;
                    same(&got, control.get_or_insert_with(|| got.clone()), &label)?;
                    calls += 1;
                    println!(
                        "LIST,{shape:?},{},{arm:?},{policy},{descriptors},{}",
                        if fp32 { "FP32" } else { "BF16" },
                        b.program.increments()
                    );
                    s.release(b.program)?;
                }
            }
        }
    }
    println!("PASS lists calls={calls}");
    Ok(())
}

pub fn run_lists() -> Result<()> {
    offline()?;
    let mut s = DagSession::open(DagConfig {
        hbm_bytes: POOL + (16 << 20),
        shared_bytes: 32 << 20,
    })?;
    let result = lists(&mut s);
    s.close()?;
    result
}

pub fn run(series: Series, bias: [u8; 2], rounds: usize, reverse: bool) -> Result<()> {
    offline()?;
    let mut s = DagSession::open(DagConfig {
        hbm_bytes: POOL + (16 << 20),
        shared_bytes: 32 << 20,
    })?;
    let result = sweep(&mut s, series, bias, rounds, reverse);
    s.close()?;
    result
}
