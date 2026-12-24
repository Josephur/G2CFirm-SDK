// SPDX-License-Identifier: MIT OR Apache-2.0
use crate::code::{self, Case, FILLS, LANES, NEW, Place, ROWS, Result, TPCS};
use g2cf_exec::{
    arena::Arena,
    runtime::TpcContext,
    tpc::{IndexSpace, Tensor},
};

const VECTOR: usize = 4 * LANES;
/// Instruction windows of one open context.
const WINDOWS: usize = 12;

/// A different vector for every TPC and place.
fn fill(tpc: usize, place: usize) -> [u32; LANES] {
    std::array::from_fn(|i| 0xc000_0000 | (tpc << 20 | place << 12 | i) as u32)
}

fn words(bytes: &[u8]) -> [u32; LANES] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()))
}

#[derive(Default)]
struct Count {
    new: u32,
    old: u32,
    other: u32,
    /// Register content long after the pair, in every sample.
    late: Vec<u32>,
}

fn count(case: Case, out: &[u8], fills: &[[u32; LANES]], n: &mut Count) {
    let got = [words(out), words(&out[VECTOR..])];
    if got == case.result(case.written(), fills) {
        n.new += 1;
    } else if got == case.result(case.kept(), fills) {
        n.old += 1;
    } else {
        if n.other == 0 {
            eprintln!(
                "other {} {:x?} {:x?}",
                case.label(),
                &got[0][..2],
                &got[1][..2]
            );
        }
        n.other += 1;
    }
    let late = words(&out[2 * VECTOR..]);
    for v in late {
        if !n.late.contains(&v) {
            n.late.push(v);
        }
    }
}

pub fn run(runs: usize) -> Result<()> {
    let programs = code::programs()?;
    let space = IndexSpace {
        base: [0; 5],
        grid: [1, 1, TPCS as u32, 1, 1],
        box_size: [1; 5],
        first_tpc: 0,
    };
    let fills: Vec<Vec<_>> = (0..TPCS)
        .map(|t| {
            (0..FILLS)
                .map(|k| fill(t, k))
                .chain([[NEW; LANES]])
                .collect()
        })
        .collect();
    let input: Vec<u8> = fills
        .iter()
        .flatten()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    println!("writer,reader,register,place,beside,refused,samples,new,old,other,late");
    let mut wrong = 0;
    for batch in programs.chunks(WINDOWS) {
        let mut ctx = TpcContext::open()?;
        let data = ctx.data();
        let mut arena = Arena::hbm(data.address(), data.bytes())?;
        let source = arena.persistent(input.len() as u64, 128)?;
        ctx.upload(source, &input)?;
        for p in batch {
            let rows = p.cases.len() * ROWS;
            let mut local = Arena::hbm(arena.backing().address() + (1 << 20), 8 << 20)?;
            let sink = local.persistent((rows * TPCS * VECTOR) as u64, 128)?;
            let tensors = [
                Tensor::dense(source, &[LANES as u32, FILLS as u32 + 1, TPCS as u32])?,
                Tensor::dense(sink, &[LANES as u32, rows as u32, TPCS as u32])?,
            ];
            let kernel = p.authenticate()?;
            let mut job = ctx.prepare(&kernel, &tensors, &[], space)?;
            let mut counts: Vec<Count> = p.cases.iter().map(|_| Count::default()).collect();
            for _ in 0..runs {
                job.upload(sink, &vec![0xa5; sink.bytes() as usize])?;
                job.run()?;
                let out = job.download(sink)?;
                for (t, out) in out.chunks_exact(rows * VECTOR).enumerate() {
                    for ((&c, out), n) in p
                        .cases
                        .iter()
                        .zip(out.chunks_exact(ROWS * VECTOR))
                        .zip(&mut counts)
                    {
                        count(c, out, &fills[t], n);
                    }
                }
            }
            let offsets = p.offsets()?;
            for ((c, n), range) in p.cases.iter().zip(&counts).zip(offsets) {
                let refused = p.stale.iter().any(|s| range.contains(&s.writer));
                let samples = (runs * TPCS) as u32;
                let right = n.new == samples;
                wrong += u32::from(match (c.settles(), c.place) {
                    (Some(gap), Place::Gap(n)) => refused || (n >= gap && !right),
                    _ if c.undecided() => !right,
                    _ => refused == right || (refused && n.old != samples),
                });
                println!(
                    "{},{},{samples},{},{},{},{}",
                    c.label(),
                    u8::from(refused),
                    n.new,
                    n.old,
                    n.other,
                    n.late
                        .iter()
                        .map(|v| format!("{v:#x}"))
                        .collect::<Vec<_>>()
                        .join(" ")
                );
            }
        }
        ctx.close()?;
    }
    if wrong != 0 {
        return Err(format!("{wrong} cases disagree with the check").into());
    }
    println!("PASS the check refuses exactly the cases that read a stale register");
    Ok(())
}
