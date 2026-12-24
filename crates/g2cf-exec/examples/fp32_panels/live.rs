// SPDX-License-Identifier: MIT OR Apache-2.0
use super::plans::{
    Arm, Case, Data, Result, Rng, Walk, checked, decode_f32, joined, offline, reference, round,
    shuffled, size, tiles, timed as timed_cases, transposed,
};
use g2cf_exec::{
    packets::dag::{Node, Operation},
    runtime::{
        self,
        dag::{DagConfig, DagSession, PreparedDag, ResidentBuffer},
    },
};
use g2cf_mme_desc::{BLayout, DenseF32Batch, Fp32Matrix};

const PAD: u64 = 4096;
const MIB: u64 = 1 << 20;
const POOL: u64 = 2048 * MIB;
const SRAM: u64 = 44 * MIB;
const ROUNDS: usize = 20;

pub struct Card {
    s: DagSession,
    hbm: ResidentBuffer,
    sram: ResidentBuffer,
    calls: u32,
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

/// Noise that differs for every seed. A block of odd length repeats.
fn noise(bytes: usize, seed: u32) -> Vec<u8> {
    let mut rng = Rng(seed | 1);
    let block: Vec<u8> = (0..(1 << 18) + 1)
        .flat_map(|_| rng.next().to_le_bytes())
        .collect();
    let mut out = Vec::with_capacity(bytes + block.len());
    while out.len() < bytes {
        out.extend_from_slice(&block);
    }
    out.truncate(bytes);
    out
}

pub fn run(owner: &str, body: impl FnOnce(&mut Card) -> Result<()>) -> Result<()> {
    offline()?;
    let config = DagConfig {
        hbm_bytes: POOL + 16 * MIB,
        shared_bytes: 32 * MIB,
    };
    let mut s = match owner {
        "stock" => {
            runtime::preflight()?;
            DagSession::open(config)?
        }
        "compact" => {
            runtime::dag_report_preflight()?;
            DagSession::open_compact_mme_reports(config)?
        }
        _ => return Err("OWNER is stock or compact".into()),
    };
    let buffers = (|| {
        let hbm = s.alloc_hbm_aligned(POOL, PAD)?;
        Ok::<_, Box<dyn std::error::Error>>((hbm, s.alloc_sram_aligned(SRAM, PAD)?))
    })();
    let (hbm, sram) = match buffers {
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
    println!("PASS {owner}");
    Ok(())
}

struct Bound {
    p: PreparedDag,
    descriptors: u32,
}

/// Offsets with 4 KiB before and after every matrix.
struct Layout(u64);
impl Layout {
    fn take(&mut self, bytes: u64) -> Result<u64> {
        let at = self.0 + PAD;
        self.0 = (at + bytes + PAD).next_multiple_of(PAD);
        if self.0 > POOL {
            return Err("the pool is too small".into());
        }
        Ok(at)
    }
}

impl Card {
    fn put(&mut self, buffer: ResidentBuffer, offset: u64, bytes: &[u8]) -> Result<()> {
        self.s.upload_range(buffer, offset, bytes)?;
        self.kept(buffer, offset, bytes, "upload")
    }

    fn kept(&mut self, buffer: ResidentBuffer, at: u64, bytes: &[u8], label: &str) -> Result<()> {
        let back = self.s.download_range(buffer, at, bytes.len() as u64)?;
        same(&back, bytes, label)
    }

    fn prepare(&mut self, ops: Vec<Operation>, policy: &str) -> Result<Bound> {
        let descriptors = ops.iter().map(tiles).sum();
        let node = |op| Node { op, after: vec![] };
        let nodes: Vec<_> = ops.into_iter().map(node).collect();
        let bind = |b: &g2cf_exec::runtime::dag::DagBinder<'_>| b.with_tiled_dependencies(nodes);
        let p = match policy {
            "windows" => self.s.prepare_tiled_windows(bind),
            "lists" => self.s.prepare_tiled_mixed_pipeline(bind),
            _ => self.s.prepare_mixed_pipeline(bind),
        }?;
        self.s.verify_program(&p)?;
        Ok(Bound { p, descriptors })
    }

    /// One submission with its completion and descriptor counts.
    fn call(&mut self, b: &Bound) -> Result<u128> {
        let before = self.s.completions();
        let r = self.s.run(&b.p)?;
        let done = before[0] + u64::from(r.compute_increments);
        if r.compute_increments != b.p.increments()
            || r.sobs[..2] != b.p.counters()
            || r.sobs[2..] != [0; 6]
            || self.s.completions() != [done, before[1], before[2]]
            || (r.mme_patched, r.mme_skipped, r.mme_passthrough) != (0, 0, b.descriptors)
        {
            return Err(format!("unexpected completion {r:?}").into());
        }
        self.calls += 1;
        Ok(r.submit_to_drain.as_nanos())
    }

    /// Fill C and 4 KiB on both sides with noise, run once and return C.
    fn output(
        &mut self,
        ops: Vec<Operation>,
        policy: &str,
        at: u64,
        bytes: u64,
        label: &str,
    ) -> Result<Vec<u8>> {
        let b = self.prepare(ops, policy)?;
        let pad = PAD as usize;
        let before = noise(bytes as usize + 2 * pad, 0x0150_0001 + 2 * self.calls);
        self.s.upload_range(self.hbm, at - PAD, &before)?;
        self.call(&b)?;
        let mut got = self
            .s
            .download_range(self.hbm, at - PAD, before.len() as u64)?;
        let end = pad + bytes as usize;
        same(&got[..pad], &before[..pad], &format!("{label}: before C"))?;
        same(&got[end..], &before[end..], &format!("{label}: after C"))?;
        self.s.verify_program(&b.p)?;
        self.s.release(b.p)?;
        got.truncate(end);
        got.drain(..pad);
        Ok(got)
    }
}

/// Bytes of the output with a BF16 or an FP32 store.
fn stored(case: &Case, arm: Arm) -> u64 {
    case.bytes()[2] / if matches!(arm, Arm::Bf16(_)) { 2 } else { 1 }
}

pub fn check(card: &mut Card, cases: &[Case]) -> Result<()> {
    let mut checks = 0;
    for (id, case) in cases.iter().enumerate() {
        let [m, k, n] = case.shape;
        let sizes = case.bytes();
        let mut layout = Layout(0);
        let a = layout.take(sizes[0])?;
        let b = layout.take(sizes[1])?;
        // The control of a longer BF16 reduction reads B as K rows of N.
        let sliced = !case.tiled() && !case.fp8;
        let t = layout.take(if sliced { sizes[1] } else { 0 })?;
        let c = layout.take(sizes[2])?;
        let hbm = card.hbm.address();
        let own = if case.sram {
            (card.sram, PAD)
        } else {
            (card.hbm, a)
        };
        let at = [own.0.address() + own.1, hbm + b, hbm + c];
        let seed = 0x0150_1001 + 977 * id as u32;
        let order = shuffled(k, seed ^ 0x3333);
        for data in [Data::Mixed, Data::Cancel, Data::Exact] {
            let inputs = data.operands(case, &order, seed);
            card.put(card.hbm, a, &inputs[0])?;
            card.put(own.0, own.1, &inputs[0])?;
            card.put(card.hbm, b, &inputs[1])?;
            let name = format!("{case:?} {data:?}");
            let mut control: Vec<(&str, Vec<u8>)> = vec![];
            if case.tiled() {
                // The tiles keep A in HBM, the qualified place.
                let at = [hbm + a, at[1], at[2]];
                let op = case.product(Arm::Tiles, at)?;
                control.push((
                    "tiles",
                    card.output(vec![op], "windows", c, sizes[2], &name)?,
                ));
            }
            if sliced {
                card.put(card.hbm, t, &transposed(&inputs[1], case.shape))?;
                let ops = case.slices([hbm + a, hbm + t, hbm + c])?;
                let got = card.output(ops, "windows", c, sizes[2], &name)?;
                control.push(("slices", joined(&got, case.shape)));
            }
            if data == Data::Exact {
                control.extend(reference(case, &inputs).map(|v| ("host", v)));
            }
            let mut first: Option<Vec<u8>> = None;
            for walk in case.walks() {
                let label = format!("{name} {walk:?}");
                let op = case.product(Arm::Fp32(walk), at)?;
                let got = card.output(vec![op], "windows", c, sizes[2], &label)?;
                for (what, want) in &control {
                    same(&got, want, &format!("{label} against {what}"))?;
                    checks += 1;
                }
                if let Some(first) = &first {
                    same(&got, first, &format!("{label} against the first walk"))?;
                    checks += 1;
                }
                first.get_or_insert(got);
                card.compared += u64::from(m) * u64::from(n);
            }
            let first = first.ok_or("no walk")?;
            let rounded = round(&first);
            let start = case.walks()[0];
            for walk in [start, case.best()] {
                let arm = Arm::Bf16(walk);
                let label = format!("{name} BF16 {walk:?}");
                let op = case.product(arm, at)?;
                let got = card.output(vec![op], "windows", c, stored(case, arm), &label)?;
                same(&got, &rounded, &label)?;
                checks += 1;
            }
            card.kept(own.0, own.1, &inputs[0], "A after the runs")?;
            card.kept(card.hbm, b, &inputs[1], "B after the runs")?;
            let against: Vec<_> = control.iter().map(|v| v.0).collect();
            println!(
                "CHECK,{id},{m},{k},{n},{},{},{data:?},{},{}",
                if case.fp8 { "FP8" } else { "BF16" },
                if case.sram { "SRAM" } else { "HBM" },
                case.walks().len(),
                against.join("+")
            );
            if data == Data::Exact || size(1, m, n) > 1 << 24 {
                continue;
            }
            // The same terms in another order of K.
            let other = data.operands(case, &shuffled(k, seed ^ 0x4444), seed);
            card.put(own.0, own.1, &other[0])?;
            card.put(card.hbm, b, &other[1])?;
            let op = case.product(Arm::Fp32(case.best()), at)?;
            let got = card.output(vec![op], "windows", c, sizes[2], "reordered")?;
            let pairs = decode_f32(&got).into_iter().zip(decode_f32(&first));
            let moved = pairs.filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            println!("ORDER,{id},{data:?},{moved},{}", m * n);
        }
    }
    println!("checks={checks}");
    Ok(())
}

/// Every list policy of plans that do not need the stock windows, and the
/// refusal of those that do.
pub fn lists(card: &mut Card) -> Result<()> {
    for case in checked() {
        let [m, k, n] = case.shape;
        if case.sram || !case.tiled() || n > 9216 {
            continue;
        }
        let sizes = case.bytes();
        let mut layout = Layout(0);
        let [a, b, c] = [
            layout.take(sizes[0])?,
            layout.take(sizes[1])?,
            layout.take(sizes[2])?,
        ];
        let inputs = Data::Cancel.operands(&case, &shuffled(k, 0x0150_2222), 0x0150_3333);
        card.put(card.hbm, a, &inputs[0])?;
        card.put(card.hbm, b, &inputs[1])?;
        let at = [a, b, c].map(|v| card.hbm.address() + v);
        let op = case.product(Arm::Tiles, at)?;
        let want = card.output(vec![op], "windows", c, sizes[2], "tiles")?;
        for walk in case.walks() {
            for policy in ["windows", "lists", "tiles"] {
                let op = case.product(Arm::Fp32(walk), at)?;
                let count = tiles(&op);
                let label = format!("{case:?} {walk:?} {policy}");
                if policy != "windows" && walk.width > 8192 {
                    if card.prepare(vec![op], policy).is_ok() {
                        return Err(format!("{label}: accepted").into());
                    }
                    println!("REFUSED,{m},{k},{n},{walk:?},{policy}");
                    continue;
                }
                let got = card.output(vec![op], policy, c, sizes[2], &label)?;
                same(&got, &want, &label)?;
                card.compared += u64::from(m) * u64::from(n);
                println!("LIST,{m},{k},{n},{walk:?},{policy},{count}");
            }
        }
    }
    Ok(())
}

/// A panel seeds an output that native FP32 batches then add to, and a
/// last batch reads the sum. Compared with separate programs and host adds.
pub fn graph(card: &mut Card) -> Result<()> {
    const STACK: u64 = 8 * 128 * 128 * 4;
    for (fp8, k) in [(false, 1152), (true, 1152), (false, 8704)] {
        let case = Case {
            shape: [256, k, 1024],
            fp8,
            sram: false,
            bias: [7; 2],
        };
        let sizes = case.bytes();
        let mut layout = Layout(0);
        let [a, b, x, y, p, z, c] = [
            layout.take(sizes[0])?,
            layout.take(sizes[1])?,
            layout.take(2 * STACK)?,
            layout.take(STACK)?,
            layout.take(2 * STACK)?,
            layout.take(2 * STACK)?,
            layout.take(sizes[2])?,
        ];
        assert_eq!(sizes[2], 2 * STACK);
        let inputs = Data::Mixed.operands(&case, &shuffled(k, 0x0150_4444), 0x0150_5555);
        card.put(card.hbm, a, &inputs[0])?;
        card.put(card.hbm, b, &inputs[1])?;
        // Small FP32 factors of the second product.
        let mut rng = Rng(0x0150_6666);
        let mut words = |bytes: u64| -> Vec<u8> {
            let word = |r: u32| (r & 0x807f_ffff) | (122 + (r >> 23 & 7)) << 23;
            (0..bytes / 4)
                .flat_map(|_| word(rng.next()).to_le_bytes())
                .collect()
        };
        card.put(card.hbm, x, &words(2 * STACK))?;
        card.put(card.hbm, y, &words(STACK))?;
        let hbm = card.hbm.address();
        let batch = |from: u64, by: u64, to: u64| {
            let view = |at| Fp32Matrix::new(hbm + at, STACK, 128);
            DenseF32Batch::new(8, [128; 3], BLayout::Kn, view(from), view(by), view(to))
        };
        for walk in case.walks() {
            let seed = case.product(Arm::Fp32(walk), [hbm + a, hbm + b, hbm + c])?;
            let mut adds = vec![];
            let mut plain = vec![];
            let mut last = vec![];
            for i in 0..2 {
                let at = i * STACK;
                adds.push(Operation::DenseF32(
                    batch(x + at, y, c + at)?.add_to_output()?,
                ));
                plain.push(Operation::DenseF32(batch(x + at, y, p + at)?));
                last.push(Operation::DenseF32(batch(c + at, y, z + at)?));
            }
            let label = format!("graph {case:?} {walk:?}");
            let alone = card.output(vec![seed.clone()], "windows", c, 2 * STACK, &label)?;
            let part = card.output(plain, "windows", p, 2 * STACK, &label)?;
            let sums = decode_f32(&alone).into_iter().zip(decode_f32(&part));
            let want: Vec<u8> = sums.flat_map(|(a, b)| (a + b).to_le_bytes()).collect();
            if want == alone {
                return Err("the second product is lost in the first".into());
            }
            // All in one program, then the reader alone on its result.
            let mut ops = vec![seed];
            ops.extend(adds);
            ops.extend(last.clone());
            let read = card.output(ops, "windows", z, 2 * STACK, &label)?;
            card.kept(card.hbm, c, &want, &format!("{label}: sum"))?;
            let again = card.output(last, "windows", z, 2 * STACK, &label)?;
            same(&read, &again, &format!("{label}: reader"))?;
            card.compared += 2 * (2 * STACK) / 4;
            println!("GRAPH,{fp8},{k},{walk:?}");
        }
    }
    Ok(())
}

/// One product a call, then three independent ones that share A and B.
pub fn timed(card: &mut Card, reverse: bool) -> Result<()> {
    let leg = if reverse { "reverse" } else { "forward" };
    let mut cases = timed_cases();
    if reverse {
        cases.reverse();
    }
    for case in cases {
        let [m, k, n] = case.shape;
        let sizes = case.bytes();
        let mut layout = Layout(0);
        let (a, b) = (layout.take(sizes[0])?, layout.take(sizes[1])?);
        let own = if case.sram {
            (card.sram, PAD)
        } else {
            (card.hbm, a)
        };
        let inputs = Data::Mixed.operands(&case, &shuffled(k, 0x0150_7777), 0x0150_8888);
        card.put(own.0, own.1, &inputs[0])?;
        card.put(card.hbm, b, &inputs[1])?;
        let outs = [
            layout.take(sizes[2])?,
            layout.take(sizes[2])?,
            layout.take(sizes[2])?,
        ];
        let best = case.best();
        let first = Walk {
            height: 256,
            width: 512,
            hold: false,
        };
        let mut arms = vec![
            ("bf16", Arm::Bf16(best)),
            ("fp32", Arm::Fp32(best)),
            ("fp32-256x512", Arm::Fp32(first)),
        ];
        if case.tiled() {
            arms.push(("tiles", Arm::Tiles));
        }
        let mut bound = vec![];
        for (name, arm) in arms {
            for count in [1, 3] {
                let hbm = card.hbm.address();
                let ops = outs[..count]
                    .iter()
                    .map(|c| case.product(arm, [own.0.address() + own.1, hbm + b, hbm + c]))
                    .collect::<Result<Vec<_>>>()?;
                bound.push((name, count, card.prepare(ops, "windows")?, vec![]));
            }
        }
        for round in 0..ROUNDS + 2 {
            for pos in 0..bound.len() {
                let turn = (pos + round / 2) % bound.len();
                let i = if reverse ^ (round % 2 != 0) {
                    bound.len() - 1 - turn
                } else {
                    turn
                };
                let ns = card.call(&bound[i].2)?;
                // Two warmup rounds.
                if round >= 2 {
                    bound[i].3.push(ns.to_string());
                }
            }
        }
        for (name, count, b, times) in bound {
            println!(
                "ROW,{leg},{m},{k},{n},{},{},{name},{count},{},{},{}",
                if case.fp8 { "FP8" } else { "BF16" },
                if case.sram { "SRAM" } else { "HBM" },
                b.descriptors,
                b.p.increments(),
                times.join(" ")
            );
            card.s.release(b.p)?;
        }
    }
    Ok(())
}
