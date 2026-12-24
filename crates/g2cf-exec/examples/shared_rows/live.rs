// SPDX-License-Identifier: MIT OR Apache-2.0
use super::plans::{
    JOINT, PAGE_ROWS, PROMPT, Product, Result, Rng, Shape, Walk, formats, gather, offline, tiles,
};
use g2cf_exec::{
    packets::dag::{Node, Operation},
    runtime::dag::{DagConfig, DagSession, PreparedDag, ResidentBuffer},
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Gemm};

const PAD: u64 = 4096;
const MIB: u64 = 1 << 20;
const POOL: u64 = 640 * MIB;
const SRAM: u64 = 32 * MIB;
/// Offsets in HBM: A, the shared rows of B, dense A and B of single heads, C.
const A_AT: u64 = 0;
const B_AT: u64 = 64 * MIB;
const HEAD_A: u64 = 256 * MIB;
const HEAD_B: u64 = 320 * MIB;
const C_AT: u64 = 512 * MIB;
const ROUNDS: usize = 20;

pub struct Card {
    s: DagSession,
    hbm: ResidentBuffer,
    sram: ResidentBuffer,
    calls: u64,
    compared: u64,
}

fn same(got: &[u8], want: &[u8], label: &str) -> Result<()> {
    if got == want {
        return Ok(());
    }
    let differ = got.iter().zip(want).filter(|(a, b)| a != b).count();
    let first = got.iter().zip(want).position(|(a, b)| a != b);
    Err(format!("{label}: {differ} bytes differ, first {first:?}").into())
}

impl Card {
    fn put(&mut self, offset: u64, bytes: &[u8]) -> Result<()> {
        self.s.upload_range(self.hbm, offset, bytes)?;
        let back = self
            .s
            .download_range(self.hbm, offset, bytes.len() as u64)?;
        same(&back, bytes, "input")
    }

    fn prepare(&mut self, ops: Vec<Operation>) -> Result<(PreparedDag, u32)> {
        let wds = ops.iter().map(tiles).sum();
        let node = |op| Node { op, after: vec![] };
        let nodes: Vec<_> = ops.into_iter().map(node).collect();
        let p = self
            .s
            .prepare_tiled_windows(|b| b.with_tiled_dependencies(nodes))?;
        self.s.verify_program(&p)?;
        Ok((p, wds))
    }

    /// One submission with its completion and descriptor counts.
    fn call(&mut self, p: &PreparedDag, wds: u32) -> Result<u128> {
        let before = self.s.completions();
        let r = self.s.run(p)?;
        let done = before[0] + u64::from(r.compute_increments);
        if r.compute_increments != p.increments()
            || r.sobs[..2] != p.counters()
            || r.sobs[2..] != [0; 6]
            || self.s.completions() != [done, before[1], before[2]]
            || (r.mme_patched, r.mme_skipped, r.mme_passthrough) != (0, 0, wds)
        {
            return Err(format!("unexpected completion {r:?}").into());
        }
        self.calls += 1;
        Ok(r.submit_to_drain.as_nanos())
    }

    /// Fill C and 4 KiB on both sides with noise and run once. Returns the
    /// output and the noise it replaced.
    fn output(
        &mut self,
        ops: Vec<Operation>,
        c: (ResidentBuffer, u64),
        bytes: usize,
        label: &str,
    ) -> Result<[Vec<u8>; 2]> {
        let (p, wds) = self.prepare(ops)?;
        let pad = PAD as usize;
        let seed = 0x0141_0001 + 2 * self.calls as u32;
        let noise = Rng(seed).bytes(bytes + 2 * pad);
        self.s.upload_range(c.0, c.1, &noise)?;
        self.call(&p, wds)?;
        let got = self.s.download_range(c.0, c.1, noise.len() as u64)?;
        same(&got[..pad], &noise[..pad], &format!("{label}: before C"))?;
        let end = pad + bytes;
        same(&got[end..], &noise[end..], &format!("{label}: after C"))?;
        self.s.verify_program(&p)?;
        self.s.release(p)?;
        Ok([got[pad..end].to_vec(), noise[pad..end].to_vec()])
    }
}

pub fn run(body: impl FnOnce(&mut Card) -> Result<()>) -> Result<()> {
    offline()?;
    let mut s = DagSession::open(DagConfig {
        hbm_bytes: POOL + 16 * MIB,
        shared_bytes: 32 << 20,
    })?;
    let result = (|| {
        let hbm = s.alloc_hbm_aligned(POOL, PAD)?;
        let sram = s.alloc_sram_aligned(SRAM, PAD)?;
        Ok::<_, Box<dyn std::error::Error>>((hbm, sram))
    })();
    let (hbm, sram) = match result {
        Ok(v) => v,
        Err(e) => {
            s.close()?;
            return Err(e);
        }
    };
    let mut card = Card {
        s,
        hbm,
        sram,
        calls: 0,
        compared: 0,
    };
    let result = body(&mut card);
    println!("calls={} outputs={}", card.calls, card.compared);
    card.s.close()?;
    result?;
    println!("PASS");
    Ok(())
}

/// Products of one head each, over dense or shared rows. Head h stores its
/// rows after those of the heads before it.
fn heads(s: Shape, base: Product, dense: bool, walk: Walk) -> Result<Vec<Operation>> {
    let el = base.element();
    let [a, b, c] = base.at;
    let store = if base.fp32 { 4 } else { 2 };
    let scores = base.layout == BLayout::Nk;
    let mut ops = vec![];
    for h in 0..u64::from(s.heads) {
        let (k, n) = if scores {
            (s.width, PAGE_ROWS)
        } else {
            (PAGE_ROWS, s.width)
        };
        let rows = u64::from(s.rows);
        let p = Product {
            shape: [s.rows, k, n],
            ldb: if dense { s.width } else { s.pitch },
            at: [
                a + h * rows * u64::from(k) * el,
                b + h * u64::from(s.width) * el * if dense { u64::from(PAGE_ROWS) } else { 1 },
                c + h * rows * u64::from(n) * store,
            ],
            ..base
        };
        ops.push(p.plan(walk)?.ok_or("walk refused")?);
    }
    Ok(ops)
}

/// The rows and columns of every head in the output of a joint value
/// product, in the order of the products of one head.
fn own_columns(out: &[u8], s: Shape) -> Vec<u8> {
    let (row, part) = (s.columns() as usize * 4, s.width as usize * 4);
    let rows = out.chunks_exact(row * s.rows as usize);
    rows.enumerate()
        .flat_map(|(h, rows)| gather(rows, row, h * part, part))
        .collect()
}

struct Inputs {
    base: Product,
    /// One product a head, with dense A and dense rows of B.
    head: Product,
}

/// Upload both forms of the operands of one shape.
fn load(
    card: &mut Card,
    s: Shape,
    scores: bool,
    (fp8, bias): (bool, [u8; 2]),
    seed: u32,
) -> Result<Inputs> {
    let mut rng = Rng(seed);
    let el = if fp8 { 1 } else { 2 };
    let pitch = s.pitch as usize * el;
    let part = s.width as usize * el;
    let cache = rng.values((PAGE_ROWS * s.pitch) as usize, fp8);
    card.put(B_AT, &cache)?;
    let mut split = vec![];
    for h in 0..s.heads as usize {
        split.extend(gather(&cache, pitch, h * part, part));
    }
    card.put(HEAD_B, &split)?;
    let width = if scores { s.width } else { PAGE_ROWS };
    let single = rng.values((s.height() * width) as usize, fp8);
    card.put(HEAD_A, &single)?;
    // A row of scores holds its head's values and zeros elsewhere.
    let joint = if scores {
        let row = s.columns() as usize * el;
        let mut joint = vec![0; s.height() as usize * row];
        let rows = joint.chunks_exact_mut(row).zip(single.chunks_exact(part));
        for (i, (row, own)) in rows.enumerate() {
            let at = i / s.rows as usize * part;
            row[at..at + part].copy_from_slice(own);
        }
        joint
    } else {
        single
    };
    card.put(A_AT, &joint)?;
    let hbm = card.hbm.address();
    let base = Product {
        shape: if scores {
            [s.height(), s.columns(), PAGE_ROWS]
        } else {
            [s.height(), PAGE_ROWS, s.columns()]
        },
        layout: if scores { BLayout::Nk } else { BLayout::Kn },
        fp8,
        bias,
        fp32: true,
        ldb: s.pitch,
        at: [hbm + A_AT, hbm + B_AT, 0],
    };
    let head = Product {
        at: [hbm + HEAD_A, hbm + HEAD_B, 0],
        ..base
    };
    Ok(Inputs { base, head })
}

pub fn check(card: &mut Card) -> Result<()> {
    let mut seed = 0x0141_1111;
    let mut checks = 0;
    let shapes = JOINT.iter().chain(&PROMPT);
    let cases = shapes.flat_map(|s| [true, false].map(|scores| (s, scores)));
    for (&s, scores, (fp8, bias)) in
        cases.flat_map(|(s, scores)| formats().map(move |f| (s, scores, f)))
    {
        // A joint value product takes 512 or 1024 columns.
        if !scores && s.columns() > 1024 {
            continue;
        }
        seed += 2;
        let inputs = load(card, s, scores, (fp8, bias), seed)?;
        for (fp32, sram) in [(false, false), (false, true), (true, false), (true, true)] {
            // Longer BF16 reductions with a BF16 store keep C in HBM.
            let long = scores && !fp8 && !fp32 && s.columns() > 1024;
            if (!scores && !fp32) || (long && sram) {
                continue;
            }
            let c = if sram {
                (card.sram, 0)
            } else {
                (card.hbm, C_AT)
            };
            let store = if fp32 { 4 } else { 2 };
            let place = |p: Product| Product {
                fp32,
                at: [p.at[0], p.at[1], c.0.address() + c.1 + PAD],
                ..p
            };
            let (base, head) = (place(inputs.base), place(inputs.head));
            let wide = if scores { PAGE_ROWS } else { s.width };
            let bytes = (s.height() * wide * store) as usize;
            let name =
                format!("{s:?} scores={scores} fp8={fp8} bias={bias:?} fp32={fp32} sram={sram}");
            // The reference: every head's own dense product.
            let [want, _] = card.output(heads(s, head, true, Walk::Std)?, c, bytes, &name)?;
            let shared = Product {
                at: [head.at[0], base.at[1], head.at[2]],
                ..base
            };
            let walks = if s.heads > 1 {
                vec![Walk::Std]
            } else if scores {
                let mut w = vec![Walk::Std];
                w.extend([128, 256, 512].map(Walk::Block));
                w.extend((s.rows > 512).then_some(Walk::Loop));
                w
            } else if bias != [7; 2] {
                // Split rows take biases of 7 only.
                vec![Walk::Std]
            } else {
                let mut w = vec![Walk::Std, Walk::Split];
                w.extend((s.rows > 512).then_some(Walk::SplitLoop(false)));
                w.extend((s.rows > 512 && fp8).then_some(Walk::SplitLoop(true)));
                w
            };
            for walk in walks {
                // Dense rows too, for every walk but the reference.
                for (dense, p) in [(true, head), (false, shared)] {
                    if dense && walk == Walk::Std {
                        continue;
                    }
                    let label = format!("{name} head dense={dense} {walk:?}");
                    let ops = heads(s, p, dense, walk)?;
                    let [got, _] = card.output(ops, c, bytes, &label)?;
                    same(&got, &want, &label)?;
                    checks += 1;
                    println!("CHECK,{label},{bytes}");
                }
            }
            if s.heads == 1 {
                continue;
            }
            let joint = if scores {
                bytes
            } else {
                bytes * s.heads as usize
            };
            let mut walks = vec![Walk::Std, Walk::Halves];
            if scores {
                walks.extend([128, 256, 512].map(Walk::Block));
            }
            for walk in walks {
                // Row blocks need a multiple of 32 rows from 96 and K <= 1024.
                let Some(op) = base.plan(walk)? else {
                    if walk == Walk::Halves {
                        return Err(format!("{name}: halves refused").into());
                    }
                    continue;
                };
                let label = format!("{name} joint {walk:?}");
                let [got, before] = card.output(vec![op], c, joint, &label)?;
                if scores {
                    same(&got, &want, &label)?;
                } else {
                    same(&own_columns(&got, s), &want, &label)?;
                    if walk == Walk::Halves {
                        // The other half of each row keeps the noise.
                        let row = s.columns() as usize * 4;
                        let half = joint / 2;
                        for (i, at) in [(0, row / 2), (1, 0)] {
                            let rest = |v: &[u8]| gather(&v[i * half..][..half], row, at, row / 2);
                            same(&rest(&got), &rest(&before), &format!("{label}: unwritten"))?;
                        }
                    }
                }
                checks += 1;
                println!("CHECK,{label},{bytes}");
            }
            card.compared += (s.height() * wide) as u64;
        }
    }
    println!("checks={checks}");
    Ok(())
}

/// Two products write the shared rows densely, 2048 rows each. Strided
/// readers follow in the same program and must match the same readers in a
/// program of their own, which starts after the writers drained.
pub fn graph(card: &mut Card) -> Result<()> {
    const K: u32 = 128;
    let hbm = card.hbm.address();
    let mut rng = Rng(0x0141_7777);
    let el = 2u64;
    let row = 1024u64;
    let half = u64::from(PAGE_ROWS / 2);
    card.put(HEAD_A, &rng.values((PAGE_ROWS * K) as usize, false))?;
    card.put(HEAD_B, &rng.values((K * 1024) as usize, false))?;
    let writers = (0..2u64).map(|i| {
        let a = hbm + HEAD_A + i * half * u64::from(K) * el;
        let c = hbm + B_AT + i * half * row * el;
        let b = Bf16Matrix::new(hbm + HEAD_B, u64::from(K) * row * el, 1024);
        let a = Bf16Matrix::new(a, half * u64::from(K) * el, K);
        let c = Bf16Matrix::new(c, half * row * el, 1024);
        Gemm::bf16(PAGE_ROWS / 2, K, 1024, a, b, c).map(Operation::Gemm)
    });
    let writers = writers.collect::<std::result::Result<Vec<_>, _>>()?;
    let s = Shape {
        heads: 8,
        width: 128,
        rows: 32,
        pitch: 1024,
    };
    // Any A serves here. Scores of the joint product use all its columns.
    card.put(A_AT, &rng.values((256 * PAGE_ROWS) as usize, false))?;
    let c = hbm + C_AT + PAD;
    let base = Product {
        shape: [256, 1024, PAGE_ROWS],
        layout: BLayout::Nk,
        fp8: false,
        bias: [7; 2],
        fp32: true,
        ldb: 1024,
        at: [hbm + A_AT, hbm + B_AT, c],
    };
    let step = 16 * MIB;
    let mut readers = heads(s, base, false, Walk::Std)?;
    let mut push = |i: u64, p: Product, walk| -> Result<()> {
        let at = [p.at[0], p.at[1], c + i * step];
        readers.push(Product { at, ..p }.plan(walk)?.ok_or("walk refused")?);
        Ok(())
    };
    push(1, base, Walk::Halves)?;
    let values = Product {
        shape: [256, PAGE_ROWS, 512],
        layout: BLayout::Kn,
        ..base
    };
    // Heads four to eight, out of the rows of all eight.
    let right = Product {
        at: [base.at[0], base.at[1] + 512 * el, 0],
        ..values
    };
    push(2, right, Walk::Halves)?;
    let own = Product {
        shape: [256, PAGE_ROWS, 128],
        at: [base.at[0], base.at[1] + 384 * el, 0],
        ..values
    };
    push(3, own, Walk::Split)?;
    let output = (card.hbm, C_AT);
    let bytes = 4 * step as usize;
    // Start from noise in the shared rows, so an early read cannot match.
    let poison = Rng(0x0141_7979).values((PAGE_ROWS * 1024) as usize, false);
    let pages = (PAGE_ROWS * 1024) as u64 * el;
    let mut control: Option<Vec<u8>> = None;
    let mut rows: Option<Vec<u8>> = None;
    for round in 0..12 {
        card.put(B_AT, &poison)?;
        let split = round == 0;
        let ops = if split {
            let (p, wds) = card.prepare(writers.clone())?;
            card.call(&p, wds)?;
            card.s.release(p)?;
            readers.clone()
        } else {
            writers.iter().chain(&readers).cloned().collect()
        };
        let [mut got, before] = card.output(ops, output, bytes, "graph")?;
        // The noise differs per call. Clear what no reader stored.
        let kept = got.iter().zip(&before).filter(|(a, b)| a == b).count();
        let stored = 256 * 4096 * 4 * 2 + 256 * 512 * 2 + 256 * 128 * 4;
        if bytes - kept > stored {
            return Err("a reader wrote outside its output".into());
        }
        clear(&mut got, &before, step as usize)?;
        same(&got, control.get_or_insert_with(|| got.clone()), "graph")?;
        let now = card.s.download_range(card.hbm, B_AT, pages)?;
        same(&now, rows.get_or_insert_with(|| now.clone()), "shared rows")?;
        if now == poison {
            return Err("the writers did not run".into());
        }
        card.compared += stored as u64 / 4;
        println!(
            "GRAPH,{round},{},{stored}",
            if split { "two" } else { "one" }
        );
    }
    Ok(())
}

/// Zero the parts of each output region that no product stores, after
/// checking that they kept their noise.
fn clear(got: &mut [u8], before: &[u8], step: usize) -> Result<()> {
    let scores = 256 * 4096 * 4;
    let row = 512 * 4;
    let mut idle = vec![(scores, step), (step + scores, 2 * step)];
    for r in 0..256 {
        let at = 2 * step + r * row + if r < 128 { row / 2 } else { 0 };
        idle.push((at, at + row / 2));
    }
    idle.push((2 * step + 256 * row, 3 * step));
    idle.push((3 * step + 256 * 128 * 4, 4 * step));
    for (from, to) in idle {
        same(&got[from..to], &before[from..to], "bytes without a writer")?;
        got[from..to].fill(0);
    }
    Ok(())
}

/// Eight independent pages of one shape. Each arm computes all its heads.
/// The scores are stored in SRAM as BF16, the values in HBM as FP32.
pub fn timed(card: &mut Card, reverse: bool) -> Result<()> {
    const PAGES: u64 = 8;
    let leg = if reverse { "reverse" } else { "forward" };
    // The same bytes for all pages. The results are not compared here.
    let page = Rng(0x0141_5555).values((8 * MIB) as usize / 2, false);
    for at in (B_AT..HEAD_A)
        .step_by(8 << 20)
        .chain((HEAD_B..HEAD_B + 64 * MIB).step_by(8 << 20))
    {
        card.put(at, &page)?;
    }
    card.put(A_AT, &page)?;
    card.put(HEAD_A, &page)?;
    let mut cases = vec![];
    for s in JOINT
        .iter()
        .chain(&PROMPT[..2])
        .filter(|s| s.columns() <= 1024)
    {
        for scores in [true, false] {
            for fp8 in [false, true] {
                cases.push((*s, scores, fp8));
            }
        }
    }
    if reverse {
        cases.reverse();
    }
    let hbm = card.hbm.address();
    for (s, scores, fp8) in cases {
        let el = if fp8 { 1 } else { 2 };
        let base = |i: u64, dense: bool| {
            let store = if scores { 2 } else { 4 };
            let wide = u64::from(if scores { PAGE_ROWS } else { s.columns() });
            let out = (u64::from(s.height()) * wide * store).next_multiple_of(PAD);
            let b = i * u64::from(PAGE_ROWS * s.pitch) * el;
            Product {
                shape: if scores {
                    [s.height(), s.columns(), PAGE_ROWS]
                } else {
                    [s.height(), PAGE_ROWS, s.columns()]
                },
                layout: if scores { BLayout::Nk } else { BLayout::Kn },
                fp8,
                bias: [7; 2],
                fp32: !scores,
                ldb: s.pitch,
                at: [
                    hbm + if dense { HEAD_A } else { A_AT },
                    hbm + if dense { HEAD_B } else { B_AT } + b,
                    i * out
                        + if scores {
                            card.sram.address()
                        } else {
                            hbm + C_AT
                        },
                ],
            }
        };
        let walk = match (s.heads, scores) {
            (1, true) => Walk::Block(512),
            (1, false) => Walk::Split,
            _ => Walk::Std,
        };
        let mut arms = vec![("heads", vec![]), ("strided", vec![])];
        if s.heads > 1 {
            arms.extend([("joint", vec![]), ("halves", vec![])]);
        }
        for i in 0..PAGES {
            for (name, ops) in &mut arms {
                match *name {
                    "heads" => ops.extend(heads(s, base(i, true), true, walk)?),
                    "strided" => ops.extend(heads(s, base(i, false), false, walk)?),
                    "joint" => ops.extend(base(i, false).plan(Walk::Std)?),
                    _ => ops.extend(base(i, false).plan(Walk::Halves)?),
                }
            }
        }
        let mut bound = vec![];
        for (name, ops) in arms {
            let (p, wds) = card.prepare(ops)?;
            bound.push((name, p, wds, vec![]));
        }
        for round in 0..ROUNDS + 2 {
            for pos in 0..bound.len() {
                let turn = (pos + round / 2) % bound.len();
                let i = if reverse ^ (round % 2 != 0) {
                    bound.len() - 1 - turn
                } else {
                    turn
                };
                let ns = card.call(&bound[i].1, bound[i].2)?;
                // Two warmup rounds.
                if round >= 2 {
                    bound[i].3.push(ns.to_string());
                }
            }
        }
        for (name, p, wds, times) in bound {
            println!(
                "ROW,{leg},{},{},{},{},{},{},{PAGES},{name},{wds},{},{}",
                if scores { "scores" } else { "values" },
                if fp8 { "FP8" } else { "BF16" },
                s.heads,
                s.width,
                s.rows,
                s.pitch,
                p.increments(),
                times.join(" ")
            );
            card.s.release(p)?;
        }
    }
    Ok(())
}
