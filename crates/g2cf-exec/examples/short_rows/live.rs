// SPDX-License-Identifier: MIT OR Apache-2.0
use g2cf_exec::{
    packets::dag::{Node, Operation},
    runtime::dag::{DagConfig, DagSession, PreparedDag, ResidentBuffer},
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp8Matrix, Fp32Gemm, Fp32Matrix};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const PAD: usize = 4096;
/// Distinct A and B pairs. Every product in a chain has its own C.
const SETS: usize = 4;
const CHAIN: usize = 16;
const M: usize = 128;
const K: usize = 4096;

#[derive(Clone, Copy, Debug)]
struct Case {
    n: usize,
    fp8: bool,
    /// Put A and B in SRAM, with two distinct pairs to fit the pool.
    sram: bool,
}

const CASES: [Case; 8] = {
    let mut out = [Case {
        n: 1024,
        fp8: false,
        sram: false,
    }; 8];
    let mut i = 0;
    while i < 8 {
        out[i] = Case {
            n: 1024 << (i >> 1 & 1),
            fp8: i & 1 == 1,
            sram: i >= 4,
        };
        i += 1;
    }
    out
};

/// The 64-row tiles, then the single activation selected by default.
const ARMS: [&str; 2] = ["tiles", "short"];

fn mix(mut v: u32) -> u32 {
    v = v.wrapping_add(0x9e37_79b9);
    v ^= v >> 16;
    v = v.wrapping_mul(0x7feb_352d);
    v ^= v >> 15;
    v = v.wrapping_mul(0x846c_a68b);
    v ^ (v >> 16)
}

/// Integers of magnitude 0 through 15 are exact in BF16 and FP8-143. Even
/// the sum of 8192 absolute products stays below 2^24, so each FP32
/// accumulation order gives the same bits.
fn integer(i: usize, salt: u32) -> i32 {
    let v = mix(i as u32 ^ salt);
    let mag = (v & 15) as i32;
    if v & 0x100 == 0 { mag } else { -mag }
}

fn put(out: &mut Vec<u8>, value: i32, fp8: bool) {
    let bits = (value as f32).to_bits();
    if !fp8 {
        out.extend(((bits >> 16) as u16).to_le_bytes());
    } else if value == 0 {
        out.push(0);
    } else {
        // Exponent bias 7, three fraction bits. All values are normal.
        let exp = (bits >> 23 & 0xff) - 127 + 7;
        out.push(((bits >> 24 & 0x80) | exp << 3 | (bits >> 20 & 7)) as u8);
    }
}

/// Finite values with every fraction bit in use. Rounding then depends on
/// the accumulation order, which a remapping of whole rows must preserve.
fn rich(out: &mut Vec<u8>, i: usize, salt: u32, fp8: bool) {
    let v = mix(i as u32 ^ salt);
    if fp8 {
        out.push(((v & 0x87) | (4 + (v >> 8) % 6) << 3) as u8);
    } else {
        out.extend((((v & 0x807f) | (122 + (v >> 16) % 10) << 7) as u16).to_le_bytes());
    }
}

fn guarded(body: &[u8], seed: u32) -> Vec<u8> {
    let edge = |s: u32| (0..PAD / 4).flat_map(move |i| mix(i as u32 ^ s).to_le_bytes());
    edge(seed)
        .chain(body.iter().copied())
        .chain(edge(!seed))
        .collect()
}

impl Case {
    fn sizes(self) -> [usize; 3] {
        let bytes = if self.fp8 { 1 } else { 2 };
        [M * K * bytes, K * self.n * bytes, M * self.n * 4]
    }

    fn inputs(self, set: usize, exact: bool) -> [Vec<u8>; 2] {
        [M * K, K * self.n].map(|len| {
            let salt = mix((set * 2) as u32 + u32::from(len == K * self.n) + 77);
            let mut out = Vec::with_capacity(len * 2);
            for i in 0..len {
                if exact {
                    put(&mut out, integer(i, salt), self.fp8);
                } else {
                    rich(&mut out, i, salt, self.fp8);
                }
            }
            out
        })
    }

    fn reference(self, set: usize) -> Vec<u8> {
        let salt = |b: u32| mix((set * 2) as u32 + b + 77);
        let a: Vec<_> = (0..M * K).map(|i| integer(i, salt(0))).collect();
        let b: Vec<_> = (0..K * self.n).map(|i| integer(i, salt(1))).collect();
        let mut out = Vec::with_capacity(M * self.n * 4);
        for row in a.chunks_exact(K) {
            let mut sums = vec![0i32; self.n];
            for (&x, ys) in row.iter().zip(b.chunks_exact(self.n)) {
                for (sum, &y) in sums.iter_mut().zip(ys) {
                    *sum += x * y;
                }
            }
            out.extend(sums.iter().flat_map(|&v| (v as f32).to_le_bytes()));
        }
        out
    }

    fn plan(self, [a, b, c]: [u64; 3], arm: usize) -> Result<Fp32Gemm> {
        let [m, k, n] = [M, K, self.n].map(|v| v as u32);
        let [sa, sb, sc] = self.sizes().map(|v| v as u64);
        let c = Fp32Matrix::new(c, sc, n);
        let g = if self.fp8 {
            Fp32Gemm::fp8_143(
                m,
                k,
                n,
                BLayout::Kn,
                Fp8Matrix::new(a, sa, k, 7),
                Fp8Matrix::new(b, sb, n, 7),
                c,
            )
        } else {
            Fp32Gemm::new(
                m,
                k,
                n,
                BLayout::Kn,
                Bf16Matrix::new(a, sa, k),
                Bf16Matrix::new(b, sb, n),
                c,
            )
        }?;
        let g = if arm == 0 { g.without_short_rows() } else { g };
        if g.is_short_rows() != (arm == 1) {
            return Err("unexpected row mapping".into());
        }
        Ok(g)
    }
}

pub fn offline() -> Result<()> {
    let base = 0x1001_6000_0000_0000;
    for case in CASES.into_iter().filter(|c| !c.sram) {
        let g = case.plan([base, base + (1 << 28), base + (2 << 28)], 1)?;
        let old = case.plan([base, base + (1 << 28), base + (2 << 28)], 0)?;
        if [g, old].map(|p| p.tile_count()) != [1, case.n as u32 / 512] {
            return Err("unexpected tile count".into());
        }
    }
    println!("PASS offline plans");
    Ok(())
}

fn check(got: &[u8], want: &[u8], label: &str) -> Result<()> {
    if got == want {
        return Ok(());
    }
    let bad = got.iter().zip(want).filter(|(a, b)| a != b).count();
    let at = got.iter().zip(want).position(|(a, b)| a != b);
    Err(format!("{label}: {bad} bytes differ, first {at:?}").into())
}

struct Buffers {
    a: Vec<ResidentBuffer>,
    b: Vec<ResidentBuffer>,
    c: Vec<ResidentBuffer>,
}

fn prepare(
    s: &mut DagSession,
    case: Case,
    arm: usize,
    chain: usize,
    data: &Buffers,
) -> Result<PreparedDag> {
    let sets = data.a.len();
    let mut nodes = vec![];
    for i in 0..chain {
        let base = [data.a[i % sets], data.b[i % sets], data.c[i]];
        nodes.push(Node {
            op: Operation::Fp32(case.plan(base.map(|v| v.address() + PAD as u64), arm)?),
            after: vec![],
        });
    }
    let p = s.prepare_tiled_windows(|q| q.with_tiled_dependencies(nodes))?;
    s.verify_program(&p)?;
    if arm == 1 && p.increments() != 1 {
        return Err("short rows did not share one list".into());
    }
    Ok(p)
}

pub fn run(rounds: usize, reverse: bool) -> Result<()> {
    // Finish the host sums before taking the device.
    let [narrow, wide] = std::thread::scope(|scope| {
        [CASES[0], CASES[2]]
            .map(|case| {
                [0, 1, 2, 3].map(|i| scope.spawn(move || guarded(&case.reference(i), i as u32)))
            })
            .map(|work| work.map(|w| w.join().unwrap()))
    });
    let mut s = DagSession::open(DagConfig {
        hbm_bytes: 192 << 20,
        shared_bytes: 16 << 20,
    })?;
    let result = trials(&mut s, [&narrow, &wide], rounds, reverse);
    s.close()?;
    result?;
    println!("PASS rounds={rounds} reverse={reverse}");
    Ok(())
}

fn trials(
    s: &mut DagSession,
    references: [&[Vec<u8>; SETS]; 2],
    rounds: usize,
    reverse: bool,
) -> Result<()> {
    let sizes = [M * K * 2, K * 2048 * 2, M * 2048 * 4].map(|v| (v + 2 * PAD) as u64);
    let mut hbm = |count: usize, bytes: u64| -> Result<Vec<ResidentBuffer>> {
        (0..count)
            .map(|_| s.alloc_hbm_aligned(bytes, PAD as u64))
            .collect()
    };
    let c = hbm(CHAIN, sizes[2])?;
    let mut data = [
        Buffers {
            a: hbm(SETS, sizes[0])?,
            b: hbm(SETS, sizes[1])?,
            c: c.clone(),
        },
        Buffers {
            a: vec![],
            b: vec![],
            c,
        },
    ];
    for _ in 0..2 {
        data[1].a.push(s.alloc_sram_aligned(sizes[0], PAD as u64)?);
        data[1].b.push(s.alloc_sram_aligned(sizes[1], PAD as u64)?);
    }
    let mut cases = CASES;
    if reverse {
        cases.reverse();
    }
    let pages = s.free_command_pages();
    let mut calls = 0;
    let mut words = 0;
    for case in cases {
        let Case { n, fp8, sram } = case;
        let data = &data[usize::from(sram)];
        let sets = data.a.len();
        let sums = references[usize::from(n == 2048)];
        let size = sums[0].len() as u64;
        // The chain runs first and records the control of the second pass.
        let mut plans = vec![];
        for chain in [CHAIN, 1] {
            let pair = [
                prepare(s, case, 0, chain, data)?,
                prepare(s, case, 1, chain, data)?,
            ];
            plans.push((chain, pair));
        }
        for exact in [true, false] {
            let mut inputs = vec![];
            for i in 0..sets {
                let [x, y] = case.inputs(i, exact).map(|v| guarded(&v, i as u32 + 9));
                s.upload_range(data.a[i], 0, &x)?;
                s.upload_range(data.b[i], 0, &y)?;
                inputs.push([x, y]);
            }
            // Without an exact host sum, the 64-row tiles are the reference.
            let mut want = if exact { sums.to_vec() } else { vec![] };
            for round in 0..if exact { rounds } else { 1 } {
                for (chain, pair) in &plans {
                    for pos in 0..2 {
                        let arm = pos ^ usize::from(exact && (reverse ^ (round % 2 == 1)));
                        let p = &pair[arm];
                        for (j, dst) in data.c.iter().enumerate().take(*chain) {
                            let mut bad = sums[j % sets].clone();
                            let end = bad.len() - PAD;
                            bad[PAD..end].iter_mut().for_each(|v| *v = !*v);
                            s.upload_range(*dst, 0, &bad)?;
                        }
                        let r = s.run(p)?;
                        if r.compute_increments != p.increments()
                            || r.sobs[..2] != p.counters()
                            || r.sobs[2..] != [0; 6]
                        {
                            return Err("unexpected completion count".into());
                        }
                        for (j, src) in data.c.iter().enumerate().take(*chain) {
                            let got = s.download_range(*src, 0, size)?;
                            if want.len() < sets {
                                want.push(got);
                                continue;
                            }
                            let label = format!("{case:?} {} exact={exact} {j}", ARMS[arm]);
                            check(&got, &want[j % sets], &label)?;
                            words += M * n;
                        }
                        calls += 1;
                        println!(
                            "ROW {n} {fp8} {sram} {exact} {chain} {round} {pos} {} {} {} {}",
                            ARMS[arm],
                            p.increments(),
                            p.command_pages(),
                            r.submit_to_drain.as_nanos()
                        );
                    }
                }
            }
            for (i, [x, y]) in inputs.iter().enumerate() {
                check(&s.download_range(data.a[i], 0, x.len() as u64)?, x, "A")?;
                check(&s.download_range(data.b[i], 0, y.len() as u64)?, y, "B")?;
            }
        }
        for p in plans.into_iter().flat_map(|(_, pair)| pair) {
            s.verify_program(&p)?;
            s.release(p)?;
        }
        if s.free_command_pages() != pages {
            return Err("command pages retained".into());
        }
    }
    println!("CHECKED calls={calls} words={words}");
    Ok(())
}
