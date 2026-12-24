// SPDX-License-Identifier: MIT OR Apache-2.0
use super::plans::{Arm, Case, PRODUCTS, Result};
use g2cf_exec::{
    packets::dag::{Node, Operation},
    runtime::dag::{DagConfig, DagSession, PreparedDag, ResidentBuffer},
};
use g2cf_mme_desc::BLayout;

const PAD: usize = 4096;

fn bf16(x: f32) -> [u8; 2] {
    let u = x.to_bits();
    (((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16).to_le_bytes()
}

struct Rng(u32);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
}

/// Encode q/4 for q in -4..=4.
fn push_quarter(out: &mut Vec<u8>, q: i32, fp8: bool) {
    if fp8 {
        let magnitude = [0, 0x28, 0x30, 0x34, 0x38][q.unsigned_abs() as usize];
        out.push(magnitude | if q < 0 { 0x80 } else { 0 });
    } else {
        out.extend(bf16(q as f32 * 0.25));
    }
}

struct Data {
    inputs: [Vec<u8>; 2],
    sums: Vec<i32>,
}

/// Quarters keep every partial sum an integer multiple of 1/16 below 2^24,
/// exact in any reduction order.
fn exact(case: &Case, seed: u32) -> Data {
    let [m, k, _] = case.shape.map(|v| v as usize);
    let n = case.columns() as usize;
    let mut rng = Rng(seed);
    let mut draw =
        |len| -> Vec<i32> { (0..len).map(|_| (rng.next() >> 8) as i32 % 9 - 4).collect() };
    let (a, b) = (draw(m * k), draw(k * n));
    let mut sums = vec![0; m * n];
    for (row, out) in a.chunks_exact(k).zip(sums.chunks_exact_mut(n)) {
        for (&q, line) in row.iter().zip(b.chunks_exact(n)) {
            for (s, &v) in out.iter_mut().zip(line) {
                *s += q * v;
            }
        }
    }
    let mut inputs = [vec![], vec![]];
    for &q in &a {
        push_quarter(&mut inputs[0], q, case.fp8);
    }
    for i in 0..k * n {
        let q = if case.layout == BLayout::Nk {
            b[i % k * n + i / k]
        } else {
            b[i]
        };
        push_quarter(&mut inputs[1], q, case.fp8);
    }
    Data { inputs, sums }
}

/// Finite operands with full mantissas. The sums depend on the order.
fn arbitrary(case: &Case, seed: u32) -> [Vec<u8>; 2] {
    let [m, k, _] = case.shape;
    let mut rng = Rng(seed);
    [m * k, k * case.columns()].map(|len| {
        let mut v = vec![];
        for _ in 0..len {
            let r = rng.next();
            if case.fp8 {
                v.push((r & 0x87) as u8 | ((4 + (r >> 8) % 7) << 3) as u8);
            } else {
                let x = (r & 0x807f) | (120 + (r >> 16) % 11) << 7;
                v.extend((x as u16).to_le_bytes());
            }
        }
        v
    })
}

struct Bound {
    arm: Arm,
    program: PreparedDag,
    descriptors: u32,
    slot: usize,
    active: usize,
}

struct Placement {
    buffer: ResidentBuffer,
    offset: u64,
}

fn check(s: &mut DagSession, at: &Placement, want: &[u8], what: &str) -> Result<()> {
    let got = s.download_range(at.buffer, at.offset, want.len() as u64)?;
    match got.iter().zip(want).position(|(a, b)| a != b) {
        None if got.len() == want.len() => Ok(()),
        at => Err(format!("{what}: first bad byte {at:?} of {}", want.len()).into()),
    }
}

/// Guarded output image. Slots hold equal products with a gap between.
fn image(b: &Bound, active: &[u8]) -> Vec<u8> {
    let mut v = vec![0xa5; 2 * PAD + b.slot * PRODUCTS as usize];
    for i in 0..PRODUCTS as usize {
        let at = PAD + i * b.slot;
        v[at..at + b.active].copy_from_slice(active);
    }
    v
}

fn call(s: &mut DagSession, b: &Bound) -> Result<u128> {
    let before = s.completions();
    let r = s.run(&b.program)?;
    if r.compute_increments != b.program.increments()
        || r.sobs[..2] != b.program.counters()
        || r.sobs[2..] != [0; 6]
        || s.completions()
            != [
                before[0] + u64::from(r.compute_increments),
                before[1],
                before[2],
            ]
        || (r.mme_patched, r.mme_skipped, r.mme_passthrough) != (0, 0, b.descriptors)
    {
        return Err("unexpected completion or engine count".into());
    }
    Ok(r.submit_to_drain.as_nanos())
}

fn sweep(s: &mut DagSession, cases: Vec<Case>, rounds: usize, reverse: bool) -> Result<()> {
    const POOLS: [u64; 2] = [192 << 20, 47 << 20];
    let pools = [s.alloc_hbm(POOLS[0])?, s.alloc_sram(POOLS[1])?];
    let pages = s.free_command_pages();
    let mut all: Vec<_> = cases.into_iter().enumerate().collect();
    if reverse {
        all.reverse();
    }
    let (mut calls, mut values) = (0u64, 0u64);
    for (id, case) in all {
        let [m, k, n] = case.shape;
        let wide = case.columns();
        let slot = |c: u32| (m * c * case.out_bytes()) as usize + 128;
        let sizes = [
            (m * k * case.in_bytes()) as usize,
            (k * wide * case.in_bytes()) as usize,
            slot(wide) * PRODUCTS as usize,
        ];
        let mut used = [0u64; 2];
        let place: Vec<_> = (0..3)
            .map(|i| {
                let pool = usize::from(case.sram[i]);
                let offset = used[pool];
                used[pool] += (sizes[i] as u64 + 2 * PAD as u64).next_multiple_of(PAD as u64);
                Placement {
                    buffer: pools[pool],
                    offset,
                }
            })
            .collect();
        if used[0] > POOLS[0] || used[1] > POOLS[1] {
            return Err(format!("{case:?} needs {used:?} bytes").into());
        }
        let base: Vec<_> = place
            .iter()
            .map(|p| p.buffer.address() + p.offset + PAD as u64)
            .collect();
        let mut arms = vec![];
        for &arm in case.arms {
            let slot = slot(case.out_columns(arm));
            let mut nodes = vec![];
            for i in 0..u64::from(PRODUCTS) {
                for op in case.product(arm, [base[0], base[1], base[2] + i * slot as u64])? {
                    nodes.push(Node { op, after: vec![] });
                }
            }
            let descriptors = nodes
                .iter()
                .map(|n| match &n.op {
                    g2cf_exec::packets::dag::Operation::Gemm(g) => g.tile_count(),
                    g2cf_exec::packets::dag::Operation::Fp32(g) => g.tile_count(),
                    _ => 0,
                })
                .sum();
            let program = s.prepare_tiled_windows(|b| b.with_tiled_dependencies(nodes))?;
            s.verify_program(&program)?;
            arms.push(Bound {
                arm,
                program,
                descriptors,
                slot,
                active: slot - 128,
            });
        }
        let upload = |s: &mut DagSession, inputs: &[Vec<u8>; 2]| -> Result<()> {
            for (p, v) in place.iter().zip(inputs) {
                let mut image = vec![0x7e; v.len() + 2 * PAD];
                image[PAD..PAD + v.len()].copy_from_slice(v);
                s.upload_range(p.buffer, p.offset, &image)?;
                check(s, p, &image, "input")?;
            }
            Ok(())
        };
        // Bits first: every mapping must match the 64-row control.
        let seed = 0x95_0001 + 977 * id as u32;
        let inputs = arbitrary(&case, seed);
        upload(s, &inputs)?;
        let mut control = vec![];
        for b in &arms {
            let poison = image(b, &vec![0x5a; b.active]);
            s.upload_range(place[2].buffer, place[2].offset, &poison)?;
            call(s, b)?;
            calls += 1;
            let got = s.download_range(place[2].buffer, place[2].offset, poison.len() as u64)?;
            let mut active = got[PAD..PAD + b.active].to_vec();
            if got != image(b, &active) {
                return Err(format!("{case:?} {:?}: products or guards differ", b.arm).into());
            }
            if b.arm == Arm::Pad {
                let row = (512 * case.out_bytes()) as usize;
                let keep = (n * case.out_bytes()) as usize;
                active = active
                    .chunks_exact(row)
                    .flat_map(|r| &r[..keep])
                    .copied()
                    .collect();
            }
            if control.is_empty() {
                control = active;
            } else if control != active {
                let differ = control.iter().zip(&active).filter(|(a, b)| a != b).count();
                return Err(format!("{case:?} {:?}: {differ} bytes differ", b.arm).into());
            }
            values += u64::from(m * n * PRODUCTS);
        }
        let data = exact(&case, seed ^ 0x5555);
        upload(s, &data.inputs)?;
        // The operands are encoded for bias 7. A lower bias makes them larger.
        let scale = 2f32.powi(10 - i32::from(case.biases[0]) - i32::from(case.biases[1]));
        let images: Vec<_> = arms
            .iter()
            .map(|b| {
                let cols = case.out_columns(b.arm) as usize;
                let mut bytes = Vec::with_capacity(b.active);
                for row in data.sums.chunks_exact(wide as usize) {
                    for &x in &row[..cols] {
                        let x = x as f32 * scale;
                        if case.fp32 {
                            bytes.extend(x.to_le_bytes());
                        } else {
                            bytes.extend(bf16(x));
                        }
                    }
                }
                let inverted: Vec<_> = bytes.iter().map(|b| !b).collect();
                [image(b, &bytes), image(b, &inverted)]
            })
            .collect();
        let mut times = vec![vec![]; arms.len()];
        for round in 0..rounds + 2 {
            let boundary = round == 0 || round == rounds + 1;
            for pos in 0..arms.len() {
                let turn = (pos + round / 2) % arms.len();
                let i = if reverse ^ (round % 2 != 0) {
                    arms.len() - 1 - turn
                } else {
                    turn
                };
                if boundary {
                    s.upload_range(place[2].buffer, place[2].offset, &images[i][1])?;
                    check(s, &place[2], &images[i][1], "poison")?;
                }
                let ns = call(s, &arms[i])?;
                calls += 1;
                if boundary {
                    let what = format!("{case:?} {:?}", arms[i].arm);
                    check(s, &place[2], &images[i][0], &what)?;
                    values += u64::from(m * case.out_columns(arms[i].arm) * PRODUCTS);
                } else {
                    times[i].push(ns);
                }
            }
        }
        for (p, v) in place.iter().zip(&data.inputs) {
            let inner = Placement {
                buffer: p.buffer,
                offset: p.offset + PAD as u64,
            };
            check(s, &inner, v, "input after the runs")?;
        }
        let memory: String = case
            .sram
            .map(|x| if x { 'S' } else { 'H' })
            .iter()
            .collect();
        for (b, t) in arms.into_iter().zip(&times) {
            let samples: Vec<_> = t.iter().map(ToString::to_string).collect();
            println!(
                "ROW,{id},{m},{k},{n},{:?},{},{},{memory},{:?},{},{},{}",
                case.layout,
                if case.fp8 { "FP8" } else { "BF16" },
                if case.fp32 { "FP32" } else { "BF16" },
                b.arm,
                b.descriptors,
                b.program.increments(),
                samples.join(" ")
            );
            s.verify_program(&b.program)?;
            s.release(b.program)?;
        }
        if s.free_command_pages() != pages {
            return Err("command pages retained".into());
        }
    }
    println!("PASS rounds={rounds} reverse={reverse} calls={calls} values={values}");
    Ok(())
}

/// Row tiles of `Gemm::bf16_nk` in shared lists against one dispatch per
/// tile, on operands with full mantissas. Each graph has equal products on shared inputs.
fn lists(s: &mut DagSession, reverse: bool) -> Result<()> {
    let pool = s.alloc_hbm(64 << 20)?;
    let place = |mib: u64| Placement {
        buffer: pool,
        offset: mib << 20,
    };
    let at = [place(0), place(8), place(16)];
    let mut shapes = vec![];
    for n in [128, 256] {
        for k in [128, 1024] {
            for (m, arm) in [
                (128, Arm::Std),
                (192, Arm::Std),
                (192, Arm::Block(128)),
                (256, Arm::Std),
                (256, Arm::Block(128)),
                (1024, Arm::Block(128)),
                (1024, Arm::Block(256)),
            ] {
                shapes.push(([m, k, n], arm));
            }
        }
    }
    if reverse {
        shapes.reverse();
    }
    let mut calls = 0;
    for (id, (shape, arm)) in shapes.into_iter().enumerate() {
        let case = Case {
            shape,
            layout: BLayout::Nk,
            fp8: false,
            fp32: false,
            biases: [7; 2],
            sram: [false; 3],
            arms: &[],
        };
        let [m, _, n] = shape;
        let active = (2 * m * n) as usize;
        let slot = active + 128;
        for (p, v) in at
            .iter()
            .zip(&arbitrary(&case, 0x113_0001 + 977 * id as u32))
        {
            let mut image = vec![0x7e; v.len() + 2 * PAD];
            image[PAD..PAD + v.len()].copy_from_slice(v);
            s.upload_range(p.buffer, p.offset, &image)?;
            check(s, p, &image, "input")?;
        }
        let base = [0, 1, 2].map(|i| at[i].buffer.address() + at[i].offset + PAD as u64);
        for chained in [false, true] {
            let mut nodes = vec![];
            for i in 0..PRODUCTS as usize {
                for op in case.product(arm, [base[0], base[1], base[2] + (i * slot) as u64])? {
                    let after = (i > 0 && chained).then(|| i - 1).into_iter().collect();
                    nodes.push(Node { op, after });
                }
            }
            let tiles: u32 = nodes
                .iter()
                .map(|n| match &n.op {
                    Operation::Gemm(g) => g.tile_count(),
                    _ => 0,
                })
                .sum();
            let bind = |b: &g2cf_exec::runtime::dag::DagBinder<'_>| {
                b.with_tiled_dependencies(nodes.clone())
            };
            // Products above 256 rows share lists in stock windows only.
            let mut programs = vec![
                ("Separate", tiles, s.prepare_mixed_pipeline(bind)?),
                ("Windows", 1, s.prepare_tiled_windows(bind)?),
            ];
            if m <= 256 {
                programs.push(("Packed", 1, s.prepare_tiled_mixed_pipeline(bind)?));
            }
            if reverse {
                programs.reverse();
            }
            let mut first: Option<Vec<u8>> = None;
            for (name, credits, program) in programs {
                s.verify_program(&program)?;
                if program.increments() != credits {
                    let got = program.increments();
                    return Err(format!("{shape:?} {arm:?} {name}: {got} credits").into());
                }
                let b = Bound {
                    arm,
                    program,
                    descriptors: tiles,
                    slot,
                    active,
                };
                // Two poisons, so an unwritten byte cannot match twice.
                for poison in [0x5a, 0xa5] {
                    let filled = image(&b, &vec![poison; active]);
                    s.upload_range(at[2].buffer, at[2].offset, &filled)?;
                    call(s, &b)?;
                    let got = s.download_range(at[2].buffer, at[2].offset, filled.len() as u64)?;
                    if got != image(&b, &got[PAD..PAD + active]) {
                        return Err(format!("{shape:?} {arm:?} {name}: guards differ").into());
                    }
                    if first.get_or_insert_with(|| got.clone()) != &got {
                        return Err(format!("{shape:?} {arm:?} {name}: outputs differ").into());
                    }
                    calls += 1;
                }
                println!("LIST {shape:?} {arm:?} chained={chained} {name} {tiles} {credits}");
                s.release(b.program)?;
            }
        }
    }
    println!("PASS lists reverse={reverse} calls={calls}");
    Ok(())
}

pub fn run_lists(reverse: bool) -> Result<()> {
    let mut s = DagSession::open(DagConfig {
        hbm_bytes: 128 << 20,
        shared_bytes: 32 << 20,
    })?;
    let result = lists(&mut s, reverse);
    s.close()?;
    result
}

pub fn run(cases: Vec<Case>, rounds: usize, reverse: bool) -> Result<()> {
    super::plans::offline()?;
    let mut s = DagSession::open(DagConfig {
        hbm_bytes: 256 << 20,
        shared_bytes: 64 << 20,
    })?;
    let result = sweep(&mut s, cases, rounds, reverse);
    s.close()?;
    result
}
