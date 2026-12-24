// SPDX-License-Identifier: MIT OR Apache-2.0
//! The strict FP32 type against a host chain of fused multiply-adds in
//! ascending K order, flushed after every step.
use super::{
    live::verify,
    panels::{PAD, Result, guard, mix},
};
use BLayout::{Kn, Nk};
use g2cf_exec::{
    packets::dag::{Node, Operation},
    runtime::dag::{DagConfig, DagSession, PreparedDag, ResidentBuffer},
};
use g2cf_mme_desc::{BLayout, DenseF32Batch, Fp32Matrix, KHalf};

/// A, B, C, then two more outputs or a second pair of inputs.
const STACKS: usize = 5;
const SPACE: usize = 2 * PAD + 1024 * 128 * 128 * 4;
const LAYOUTS: [(bool, BLayout); 4] = [(false, Kn), (false, Nk), (true, Kn), (true, Nk)];
const ROUNDS: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Data {
    /// Full significands over 25 binades with random signs.
    Wide,
    /// The second half of K cancels the first exactly. Only rounding
    /// errors remain, so every change of order or grouping shows.
    Cancel,
    /// Products around the smallest normal value.
    Tiny,
    /// Every pair of 64 special values, see [special].
    Special,
}
const DATA: [Data; 4] = [Data::Wide, Data::Cancel, Data::Tiny, Data::Special];

/// Zeros, subnormals, the normal limits, infinities and NaNs. The negative
/// of each entry is 32 places later.
fn special(i: usize) -> f32 {
    const BITS: [u32; 32] = [
        0x0000_0000, // zero
        0x0000_0001, // subnormals
        0x0000_0002,
        0x0040_0000,
        0x0055_5555,
        0x007f_ffff,
        0x0080_0000, // smallest normal values
        0x0080_0001,
        0x0080_0002,
        0x0100_0000,
        0x00ff_ffff,
        0x1fff_ffff, // about 2^-63, whose square is the smallest normal
        0x2000_0000,
        0x2000_0001,
        0x1f80_0000,
        0x3f7f_ffff, // about 1
        0x3f80_0000,
        0x3f80_0001,
        0x3f7f_fffe,
        0x3f00_0000,
        0x3f00_0001,
        0x4000_0000,
        0x4b80_0000, // 2^24
        0x3380_0000, // 2^-24
        0x5f00_0000, // 2^63
        0x5f7f_ffff,
        0x7f00_0000, // 2^127
        0x7f7f_ffff,
        0x7f80_0000, // infinity
        0x7fc0_0000, // quiet and signaling NaN
        0x7fc1_2345,
        0x7f80_0001,
    ];
    f32::from_bits(BITS[i % 32] | ((i as u32 / 32 % 2) << 31))
}

/// The one NaN that the device stores.
const NAN: u32 = 0x7fff_ffff;

/// Zero for a subnormal input.
#[inline(always)]
fn read(v: f32) -> f32 {
    if v.abs() < f32::MIN_POSITIVE { 0.0 } else { v }
}

/// One fused step. A result whose 24-bit rounding lies below the normal
/// range becomes +0. The host rounds such a result in the coarser subnormal
/// format, which can reach the smallest normal value, so decide on a copy
/// scaled by 2^64. Scaling the smaller factor cannot overflow a tiny result.
#[inline(always)]
fn step(x: f32, y: f32, sum: f32, flushed: bool) -> f32 {
    const SCALE: f32 = (1_u64 << 32) as f32 * (1_u64 << 32) as f32;
    let (x, y) = (read(x), read(y));
    let (p, q) = if x.abs() < y.abs() { (x, y) } else { (y, x) };
    let scaled = (p * SCALE).mul_add(q, sum * SCALE);
    if flushed && scaled.abs() < f32::MIN_POSITIVE * SCALE {
        0.0
    } else {
        x.mul_add(y, sum)
    }
}

/// One FP32 add in memory. Unlike a step of the chain, it keeps the sign
/// of a sum that it flushes.
fn stored_sum(x: f32, y: f32) -> f32 {
    let v = x + y;
    if v.is_nan() {
        f32::from_bits(NAN)
    } else {
        read(v).copysign(v)
    }
}

#[inline(always)]
fn chain_with(a: &[f32], b: &[f32], c: &mut [f32], k: usize, flushed: bool) {
    let n = b.len() / k;
    for (row, out) in a.chunks_exact(k).zip(c.chunks_exact_mut(n)) {
        out.fill(0.0);
        for (&x, ys) in row.iter().zip(b.chunks_exact(n)) {
            for (sum, &y) in out.iter_mut().zip(ys) {
                *sum = step(x, y, *sum, flushed);
            }
        }
        for v in out {
            if v.is_nan() {
                *v = f32::from_bits(NAN);
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
fn chain_fma(a: &[f32], b: &[f32], c: &mut [f32], k: usize, flushed: bool) {
    if flushed {
        chain_with(a, b, c, k, true);
    } else {
        chain_with(a, b, c, k, false);
    }
}

/// `f32::mul_add` rounds once with or without the vector instructions.
fn chain(a: &[f32], b: &[f32], c: &mut [f32], k: usize, flushed: bool) {
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: both features were just detected.
        unsafe { chain_fma(a, b, c, k, flushed) }
    } else {
        chain_with(a, b, c, k, flushed);
    }
}

fn random(seed: u32, data: Data) -> f32 {
    let bits = mix(seed);
    let e = mix(!seed) % 25;
    let e = match data {
        Data::Tiny => 127 - 63 - 6 + e % 12,
        _ => 127 - 12 + e,
    };
    f32::from_bits(bits & 0x807f_ffff | e << 23)
}

/// Logical M×K and K×N inputs with the K-ordered result.
#[derive(Clone)]
struct Product {
    shape: [usize; 3],
    a: Vec<f32>,
    b: Vec<f32>,
    c: Vec<f32>,
}

impl Product {
    fn new(shape: [usize; 3], count: usize, data: Data, seed: u32) -> Self {
        let [m, k, n] = shape;
        let [mut a, mut b] = [m * k * count, k * n * count].map(|v| vec![0.0_f32; v]);
        let threads = std::thread::available_parallelism().map_or(1, |v| v.get().min(16));
        let per = count.div_ceil(threads);
        std::thread::scope(|s| {
            let parts = a.chunks_mut(m * k * per).zip(b.chunks_mut(k * n * per));
            for (part, (a, b)) in parts.enumerate() {
                s.spawn(move || {
                    let members = a.chunks_exact_mut(m * k).zip(b.chunks_exact_mut(k * n));
                    for (i, (a, b)) in members.enumerate() {
                        fill(shape, data, a, b, part * per + i, seed);
                    }
                });
            }
        });
        let c = vec![0.0; m * n * count];
        let mut p = Self { shape, a, b, c };
        p.c = p.reduce(0..k, true);
        p
    }

    /// Chain over a part of K, with or without the flush.
    fn reduce(&self, rows: std::ops::Range<usize>, flushed: bool) -> Vec<f32> {
        let [m, k, n] = self.shape;
        let mut c = vec![0.0; self.c.len()];
        let count = c.len() / (m * n);
        let threads = std::thread::available_parallelism().map_or(1, |v| v.get().min(16));
        let per = count.div_ceil(threads);
        std::thread::scope(|s| {
            let parts = (c.chunks_mut(m * n * per))
                .zip(self.a.chunks(m * k * per))
                .zip(self.b.chunks(k * n * per));
            for ((c, a), b) in parts {
                let rows = rows.clone();
                s.spawn(move || {
                    for ((c, a), b) in (c.chunks_exact_mut(m * n))
                        .zip(a.chunks_exact(m * k))
                        .zip(b.chunks_exact(k * n))
                    {
                        let a: Vec<_> = (a.chunks_exact(k))
                            .flat_map(|v| v[rows.clone()].iter().copied())
                            .collect();
                        let b = &b[rows.start * n..rows.end * n];
                        chain(&a, b, c, rows.len(), flushed);
                    }
                });
            }
        });
        c
    }

    /// Physical inputs for one storage order.
    fn stored(&self, at: bool, layout: BLayout) -> [Vec<f32>; 2] {
        let [m, k, n] = self.shape;
        [
            if at {
                transpose(&self.a, m, k)
            } else {
                self.a.clone()
            },
            if layout == Nk {
                transpose(&self.b, k, n)
            } else {
                self.b.clone()
            },
        ]
    }
}

fn transpose(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; data.len()];
    for (src, dst) in data
        .chunks_exact(rows * cols)
        .zip(out.chunks_exact_mut(rows * cols))
    {
        for (i, row) in src.chunks_exact(cols).enumerate() {
            for (j, &x) in row.iter().enumerate() {
                dst[j * rows + i] = x;
            }
        }
    }
    out
}

fn fill([m, k, n]: [usize; 3], data: Data, a: &mut [f32], b: &mut [f32], h: usize, seed: u32) {
    if data == Data::Special {
        // Members cycle through four places: a lone product in the first
        // or last K row, and a sum of two values in the first or last two.
        a.fill(0.0);
        b.fill(0.0);
        let z = if h.is_multiple_of(2) { 0 } else { k - 2 };
        let pair = h / 2 % 2 == 1;
        let lone = if h.is_multiple_of(2) { 0 } else { k - 1 };
        for (i, row) in a.chunks_exact_mut(k).enumerate() {
            if pair {
                [row[z], row[z + 1]] = [special(i), 1.0];
            } else {
                row[lone] = special(i);
            }
        }
        for j in 0..n {
            if pair {
                [b[z * n + j], b[(z + 1) * n + j]] = [1.0, special(j)];
            } else {
                b[lone * n + j] = special(j);
            }
        }
        return;
    }
    let seed = mix(seed ^ (h as u32).wrapping_mul(0x9e37_79b9));
    for (i, x) in a.iter_mut().enumerate() {
        *x = random(seed ^ i as u32, data);
    }
    for (i, x) in b.iter_mut().enumerate() {
        *x = random(!seed ^ i as u32, data);
    }
    if data == Data::Cancel {
        let half = k / 2;
        for row in a.chunks_exact_mut(k) {
            let (first, rest) = row.split_at_mut(half);
            for (x, y) in first.iter().zip(rest) {
                *y = -x;
            }
        }
        let (first, rest) = b.split_at_mut(half * n);
        rest.copy_from_slice(first);
    }
    debug_assert_eq!(a.len(), m * k);
}

fn plan(
    shape: [usize; 3],
    count: usize,
    (at, layout): (bool, BLayout),
    [a, b, c]: [ResidentBuffer; 3],
) -> Result<DenseF32Batch> {
    let [m, k, n] = shape;
    let view = |buf: ResidentBuffer, plane: usize, pitch: usize| {
        let address = buf.address() + PAD as u64;
        Fp32Matrix::new(address, (4 * plane * count) as u64, pitch as u32)
    };
    let bind = if at {
        DenseF32Batch::transposed_a
    } else {
        DenseF32Batch::new
    };
    Ok(bind(
        count as u32,
        shape.map(|v| v as u32),
        layout,
        view(a, m * k, if at { m } else { k }),
        view(b, k * n, if layout == Kn { n } else { k }),
        view(c, m * n, n),
    )?)
}

fn prepare(s: &mut DagSession, plans: &[DenseF32Batch]) -> Result<PreparedDag> {
    let nodes = (plans.iter())
        .map(|&g| Node {
            op: Operation::DenseF32(g),
            after: vec![],
        })
        .collect();
    let p = s.prepare_tiled_windows(|b| b.with_tiled_dependencies(nodes))?;
    s.verify_program(&p)?;
    Ok(p)
}

/// Run and check the engine counts. Returns submit to drain in ns.
fn run(s: &mut DagSession, p: &PreparedDag, products: usize) -> Result<u128> {
    let before = s.completions();
    let r = s.run(p)?;
    if r.compute_increments != p.increments()
        || r.sobs[..2] != p.counters()
        || r.sobs[2..] != [0; 6]
        || s.completions() != [before[0] + u64::from(p.increments()), before[1], before[2]]
        || (r.mme_patched, r.mme_skipped, r.mme_passthrough) != (0, 0, products as u32)
    {
        return Err("unexpected stock completion or engine count".into());
    }
    Ok(r.submit_to_drain.as_nanos())
}

fn differ(a: &[f32], b: &[f32]) -> usize {
    a.iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count()
}

/// Active words with guards, and the same with the active words inverted.
fn image(data: &[f32], count: usize, at: usize) -> Vec<u8> {
    guard(data, count, 0x7a31_0c55 ^ at as u32)
}

fn inverted(mut bytes: Vec<u8>, words: usize) -> Vec<u8> {
    for x in &mut bytes[PAD..PAD + 4 * words] {
        *x = !*x;
    }
    bytes
}

struct Bench {
    s: DagSession,
    stacks: [ResidentBuffer; STACKS],
    words: usize,
    calls: usize,
}

impl Bench {
    fn open() -> Result<Self> {
        let mut s = DagSession::open(DagConfig {
            hbm_bytes: 512 << 20,
            shared_bytes: 8 << 20,
        })?;
        let mut stacks = vec![];
        for _ in 0..STACKS {
            stacks.push(s.alloc_hbm_aligned(SPACE as u64, PAD as u64)?);
        }
        Ok(Self {
            s,
            stacks: stacks.try_into().map_err(|_| "stack count")?,
            words: 0,
            calls: 0,
        })
    }

    fn put(&mut self, at: usize, bytes: &[u8]) -> Result<()> {
        self.s.upload_range(self.stacks[at], 0, bytes)?;
        verify(&mut self.s, self.stacks[at], bytes, "upload")
    }

    fn inputs(&mut self, first: usize, stored: &[Vec<f32>; 2], count: usize) -> Result<()> {
        for (i, data) in stored.iter().enumerate() {
            self.put(first + i, &image(data, count, first + i))?;
        }
        Ok(())
    }

    /// The output words, after a check of both guards against `like`.
    fn words(&mut self, at: usize, like: &[u8], words: usize) -> Result<Vec<f32>> {
        let got = (self.s).download_range(self.stacks[at], 0, like.len() as u64)?;
        let end = PAD + 4 * words;
        if got[..PAD] != like[..PAD] || got[end..] != like[end..] {
            return Err("output guard changed".into());
        }
        let word = |v: &[u8]| f32::from_le_bytes(v.try_into().unwrap());
        Ok(got[PAD..end].chunks_exact(4).map(word).collect())
    }

    /// Run one graph over inverted outputs. Every `(stack, words)` pair must
    /// come back exact. Returns the outputs without an expectation.
    fn trial(
        &mut self,
        plans: &[DenseF32Batch],
        exact: &[(usize, &[f32])],
        open: &[(usize, usize)],
    ) -> Result<Vec<Vec<f32>>> {
        let count = plans[0].count() as usize;
        let mut wanted = vec![];
        for &(at, data) in exact {
            let bytes = image(data, count, at);
            self.put(at, &inverted(bytes.clone(), data.len()))?;
            wanted.push((at, bytes));
            self.words += data.len();
        }
        let mut poisons = vec![];
        for &(at, words) in open {
            let bytes = image(&vec![-7.25; words], count, at);
            self.put(at, &bytes)?;
            poisons.push((at, bytes, words));
        }
        let p = prepare(&mut self.s, plans)?;
        run(&mut self.s, &p, plans.len())?;
        self.s.verify_program(&p)?;
        self.s.release(p)?;
        self.calls += 1;
        for (at, bytes) in &wanted {
            verify(&mut self.s, self.stacks[*at], bytes, "strict output")?;
        }
        poisons
            .iter()
            .map(|(at, bytes, words)| self.words(*at, bytes, *words))
            .collect()
    }

    fn at(&self, ids: [usize; 3]) -> [ResidentBuffer; 3] {
        ids.map(|i| self.stacks[i])
    }

    /// One product in every storage order. The ordinary type runs on the
    /// same inputs to show that the data tell the two apart.
    fn orders(&mut self, p: &Product, count: usize, label: &str) -> Result<()> {
        let mut other = [0; 4];
        for (i, order) in LAYOUTS.into_iter().enumerate() {
            let stored = p.stored(order.0, order.1);
            self.inputs(0, &stored, count)?;
            let g = plan(p.shape, count, order, self.at([0, 1, 2]))?;
            self.trial(&[g.strict()], &[(2, &p.c)], &[])?;
            let got = self.trial(&[g], &[], &[(2, p.c.len())])?;
            other[i] = differ(&got[0], &p.c);
            for (at, data) in stored.iter().enumerate() {
                let bytes = image(data, count, at);
                verify(&mut self.s, self.stacks[at], &bytes, "input after run")?;
            }
        }
        let late = differ(
            &(p.reduce(0..p.shape[1], false).into_iter())
                .map(read)
                .collect::<Vec<_>>(),
            &p.c,
        );
        println!(
            "CASE {label} {:?} x{count} words={} ordinary_differs={other:?} flush_only_at_end_differs={late}",
            p.shape,
            p.c.len()
        );
        Ok(())
    }

    /// Strict K halves, strict sums in memory, and neighbours of both types.
    fn selections(&mut self, data: Data) -> Result<()> {
        for count in [8, 192] {
            let shape = [128; 3];
            let p = Product::new(shape, count, data, 77);
            let order = (true, Kn);
            self.inputs(0, &p.stored(order.0, order.1), count)?;
            let g = plan(shape, count, order, self.at([0, 1, 2]))?.strict();
            for (half, rows) in [(KHalf::Lower, 0..64), (KHalf::Upper, 64..128)] {
                let c = p.reduce(rows, true);
                self.trial(&[g.k_half(half)?], &[(2, &c)], &[])?;
            }
            println!("HALF {data:?} x{count}");
        }
        for (shape, order, count) in [
            ([128; 3], LAYOUTS[0], 48),
            ([128; 3], LAYOUTS[3], 384),
            ([64; 3], LAYOUTS[2], 384),
            ([64, 128, 128], LAYOUTS[1], 8),
        ] {
            let p = Product::new(shape, count, data, 5);
            let q = Product::new(shape, count, data, 6);
            self.inputs(0, &p.stored(order.0, order.1), count)?;
            self.inputs(3, &q.stored(order.0, order.1), count)?;
            let sum: Vec<_> = (p.c.iter().zip(&q.c))
                .map(|(&x, &y)| stored_sum(x, y))
                .collect();
            let first = plan(shape, count, order, self.at([0, 1, 2]))?.strict();
            let second = plan(shape, count, order, self.at([3, 4, 2]))?.strict();
            self.trial(&[first, second.add_to_output()?], &[(2, &sum)], &[])?;
            println!("ADD {data:?} {shape:?} x{count}");
        }
        // One list alternates the types over the same inputs.
        for (shape, count) in [([128; 3], 48), ([64; 3], 264)] {
            let p = Product::new(shape, count, data, 9);
            for order in LAYOUTS {
                self.inputs(0, &p.stored(order.0, order.1), count)?;
                let [x, y, z] = [2, 3, 4].map(|c| plan(shape, count, order, self.at([0, 1, c])));
                let [x, y, z] = [x?, y?, z?];
                let alone = self.trial(&[x], &[], &[(2, p.c.len())])?.remove(0);
                self.trial(
                    &[x.strict(), y, z.strict()],
                    &[(2, &p.c), (3, &alone), (4, &p.c)],
                    &[],
                )?;
                self.trial(
                    &[x, y.strict(), z],
                    &[(2, &alone), (3, &p.c), (4, &alone)],
                    &[],
                )?;
            }
            println!("LIST {data:?} {shape:?} x{count}");
        }
        Ok(())
    }

    /// A and B share one allocation.
    fn gram(&mut self, shape: [usize; 3], count: usize) -> Result<()> {
        let mut p = Product::new(shape, count, Data::Wide, 21);
        p.b = transpose(&p.a, shape[0], shape[1]);
        p.c = p.reduce(0..shape[1], true);
        let a = p.a.clone();
        self.put(0, &image(&a, count, 0))?;
        let g = plan(shape, count, (false, Nk), self.at([0, 0, 2]))?;
        self.trial(&[g.strict()], &[(2, &p.c)], &[])?;
        println!("GRAM {shape:?} x{count}");
        Ok(())
    }

    /// Alternating pairs of the two types on the same stacks.
    fn timing(&mut self, reversed: bool) -> Result<()> {
        // A blocking wait adds the interrupt path of a busy host, about
        // 100 µs, to some runs of either type. Poll instead.
        self.s
            .set_completion_spin_limit(std::time::Duration::from_millis(2))?;
        let mut cases = vec![
            ([128; 3], 1, LAYOUTS[0]),
            ([128; 3], 32, LAYOUTS[0]),
            ([128; 3], 64, LAYOUTS[0]),
            ([128; 3], 128, LAYOUTS[0]),
            ([128; 3], 128, LAYOUTS[3]),
            ([64, 128, 64], 128, LAYOUTS[0]),
            ([64, 64, 128], 256, LAYOUTS[0]),
            ([64, 64, 64], 1024, LAYOUTS[0]),
            ([128; 3], 1024, LAYOUTS[0]),
        ];
        if reversed {
            cases.reverse();
        }
        for (shape, count, order) in cases {
            let p = Product::new(shape, count, Data::Wide, 31);
            self.inputs(0, &p.stored(order.0, order.1), count)?;
            let g = plan(shape, count, order, self.at([0, 1, 2]))?;
            let ordinary = self.trial(&[g], &[], &[(2, p.c.len())])?.remove(0);
            let programs = [
                prepare(&mut self.s, &[g])?,
                prepare(&mut self.s, &[g.strict()])?,
            ];
            let wanted = [&ordinary, &p.c].map(|c| image(c, count, 2));
            for round in 0..ROUNDS {
                let first = usize::from(reversed) ^ (round % 2);
                for pos in 0..2 {
                    let arm = first ^ pos;
                    self.put(2, &inverted(wanted[arm].clone(), p.c.len()))?;
                    let ns = run(&mut self.s, &programs[arm], 1)?;
                    verify(&mut self.s, self.stacks[2], &wanted[arm], "timed output")?;
                    self.calls += 1;
                    self.words += p.c.len();
                    let [m, k, n] = shape;
                    println!(
                        "ROW {m} {k} {n} {count} {} {:?} {round} {pos} {} {ns}",
                        if order.0 { "km" } else { "mk" },
                        order.1,
                        ["ordinary", "strict"][arm]
                    );
                }
            }
            for p in programs {
                self.s.release(p)?;
            }
        }
        Ok(())
    }

    fn sweep(&mut self, pilot: bool) -> Result<()> {
        for data in DATA {
            self.selections(data)?;
        }
        for shape in [[64, 128, 64], [128; 3]] {
            self.gram(shape, 48)?;
        }
        let counts: &[usize] = if pilot {
            &[1, 9]
        } else {
            &[1, 5, 8, 48, 255, 256, 264, 1024]
        };
        for bits in 0..8 {
            let shape = std::array::from_fn(|i| 64 << ((bits >> i) & 1));
            for &count in counts {
                for data in DATA {
                    let p = Product::new(shape, count, data, bits * 8 + 3);
                    self.orders(&p, count, &format!("{data:?}"))?;
                }
            }
        }
        Ok(())
    }
}

pub fn main(mode: &str) -> Result<()> {
    let mut bench = Bench::open()?;
    let result = match mode {
        "strict-forward" => bench.timing(false),
        "strict-reverse" => bench.timing(true),
        _ => bench.sweep(mode == "strict-pilot"),
    };
    let Bench {
        s, words, calls, ..
    } = bench;
    s.close()?;
    result?;
    println!("CHECKED mode={mode} calls={calls} exact_words={words}");
    println!("PASS FP32 mode={mode}");
    Ok(())
}

/// The same step from 53-bit arithmetic with an unbounded exponent, as a
/// second opinion on [step]. Rounding to odd keeps the result of one FP64
/// addition exact enough for the final rounding to 24 bits.
fn exact_step(x: f32, y: f32, sum: f64) -> f64 {
    let product = f64::from(read(x)) * f64::from(read(y));
    let near = product + sum;
    if !near.is_finite() {
        return near;
    }
    // Two-sum gives the exact error of the FP64 addition.
    let back = near - product;
    let error = (product - (near - back)) + (sum - back);
    let odd = if error != 0.0 && near.to_bits() & 1 == 0 {
        let away = (error > 0.0) == (near > 0.0);
        f64::from_bits(if away {
            near.to_bits() + 1
        } else {
            near.to_bits() - 1
        })
    } else {
        near
    };
    // Round to 24 bits near the exponent of one, where FP32 has no limits.
    let e = ((odd.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    if odd == 0.0 {
        return 0.0;
    }
    let one = f64::from_bits(odd.to_bits() & !(0x7ff << 52) | 1023 << 52);
    let v = f64::from(one as f32) * 2.0_f64.powi(e);
    if v.abs() < f64::from(f32::MIN_POSITIVE) {
        0.0
    } else if v.abs() > f64::from(f32::MAX) {
        f64::INFINITY.copysign(v)
    } else {
        v
    }
}

/// The host chain against plain scalar arithmetic, and the power of the data.
pub fn offline() -> Result<()> {
    let mut separated = [0; 3];
    for shape in [[64; 3], [128, 64, 128], [64, 128, 64]] {
        let [m, k, n] = shape;
        for data in [Data::Wide, Data::Cancel, Data::Tiny, Data::Special] {
            let p = Product::new(shape, 3, data, 4);
            for (t, &c) in p.c.iter().enumerate() {
                let (h, i, j) = (t / (m * n), t / n % m, t % n);
                let sum = (0..k).fold(0.0_f64, |sum, z| {
                    let (x, y) = (p.a[(h * m + i) * k + z], p.b[(h * k + z) * n + j]);
                    exact_step(x, y, sum)
                });
                let bits = if sum.is_nan() {
                    NAN
                } else {
                    (sum as f32).to_bits()
                };
                assert_eq!(c.to_bits(), bits, "{shape:?} {data:?} {h} {i} {j}");
            }
            for order in LAYOUTS {
                let [a, b] = p.stored(order.0, order.1);
                assert_eq!((a.len(), b.len()), (p.a.len(), p.b.len()));
            }
            // A chain of rounded products, the reverse order and a single
            // flush at the end must all be visible in the random data.
            if data != Data::Special {
                let late: Vec<_> = p.reduce(0..k, false).into_iter().map(read).collect();
                separated[2] += differ(&late, &p.c);
                for (t, &c) in p.c.iter().enumerate() {
                    let (h, i, j) = (t / (m * n), t / n % m, t % n);
                    let term = |z: usize| (p.a[(h * m + i) * k + z], p.b[(h * k + z) * n + j]);
                    let back = (0..k).rev().fold(0.0_f32, |s, z| {
                        let (x, y) = term(z);
                        step(x, y, s, true)
                    });
                    let split = (0..k).fold(0.0_f32, |s, z| {
                        let (x, y) = term(z);
                        read(x * y + s)
                    });
                    separated[0] += usize::from(back.to_bits() != c.to_bits());
                    separated[1] += usize::from(split.to_bits() != c.to_bits());
                }
            }
        }
    }
    assert!(separated.iter().all(|&v| v > 1000), "{separated:?}");
    println!(
        "PASS strict chain, words separated from [reverse, unfused, late flush]={separated:?}"
    );
    Ok(())
}
