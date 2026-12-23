// SPDX-License-Identifier: MIT OR Apache-2.0
use g2cf_exec::{
    arena::{Arena, Span},
    packets::dag::{CompactTrain, Node, Operation},
    runtime::{
        dag::{DagConfig, DagSession, PreparedDag, ResidentBuffer, RunReport},
        dag_sram_b_preflight,
    },
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix};
use std::time::Instant;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const PAD: usize = 4096;
/// Products in the longer timed graph. They share B.
const CHAIN: usize = 4;
const ROUNDS: usize = 50;

#[derive(Clone, Copy, Debug)]
struct Case {
    m: usize,
    k: usize,
    n: usize,
    lda: usize,
    ldc: usize,
    /// Expected column tiles and tile shape.
    tiles: [usize; 3],
}

const CASES: [Case; 3] = [
    // C rows as long as the largest pitch: 4 row blocks of 16 tiles.
    Case {
        m: 256,
        k: 128,
        n: 65536,
        lda: 128,
        ldc: 65536,
        tiles: [16, 64, 4096],
    },
    // Gaps between the rows of A and C, which select narrower tiles.
    Case {
        m: 128,
        k: 128,
        n: 12288,
        lda: 192,
        ldc: 20000,
        tiles: [12, 64, 1024],
    },
    // A longer reduction in tiles of 1024 columns.
    Case {
        m: 128,
        k: 2048,
        n: 2048,
        lda: 2048,
        ldc: 4096,
        tiles: [2, 64, 1024],
    },
];

fn mix(mut v: u32) -> u32 {
    v = v.wrapping_add(0x9e37_79b9);
    v ^= v >> 16;
    v = v.wrapping_mul(0x7feb_352d);
    v ^= v >> 15;
    v = v.wrapping_mul(0x846c_a68b);
    v ^ (v >> 16)
}

/// Magnitudes 0 through 15 keep every partial FP32 sum exact.
fn integer(i: usize, salt: u32) -> i32 {
    let v = mix(i as u32 ^ mix(salt));
    let mag = (v & 15) as i32;
    if v & 0x100 == 0 { mag } else { -mag }
}

/// One BF16 element, an exact integer or a finite value with all fraction
/// bits in use, where the result depends on the accumulation order.
fn element(i: usize, salt: u32, exact: bool) -> [u8; 2] {
    if exact {
        (((integer(i, salt) as f32).to_bits() >> 16) as u16).to_le_bytes()
    } else {
        let v = mix(i as u32 ^ mix(salt));
        (((v & 0x807f) | (122 + (v >> 16) % 10) << 7) as u16).to_le_bytes()
    }
}

fn noise(bytes: usize, seed: u32) -> Vec<u8> {
    (0..bytes.div_ceil(4))
        .flat_map(|i| mix(i as u32 ^ mix(seed)).to_le_bytes())
        .take(bytes)
        .collect()
}

impl Case {
    fn slots(self) -> usize {
        self.m / self.tiles[1] * self.tiles[0]
    }

    /// Bytes of A, B and C, including gaps between rows.
    fn sizes(self) -> [usize; 3] {
        [
            2 * ((self.m - 1) * self.lda + self.k),
            2 * self.n * self.k,
            4 * ((self.m - 1) * self.ldc + self.n),
        ]
    }

    fn a(self, seed: u32, exact: bool) -> Vec<u8> {
        let mut out = noise(self.sizes()[0] + 2 * PAD, seed + 50);
        for row in 0..self.m {
            for p in 0..self.k {
                let at = PAD + 2 * (row * self.lda + p);
                out[at..at + 2].copy_from_slice(&element(row * self.k + p, seed, exact));
            }
        }
        out
    }

    fn b(self, seed: u32, exact: bool) -> Vec<u8> {
        let mut out = noise(self.sizes()[1] + 2 * PAD, seed + 50);
        for (i, v) in out[PAD..PAD + self.sizes()[1]]
            .chunks_exact_mut(2)
            .enumerate()
        {
            v.copy_from_slice(&element(i, seed, exact));
        }
        out
    }

    /// Exact integer products, without gaps between rows.
    fn reference(self, seeds: [u32; 2]) -> Vec<f32> {
        let [a, b]: [Vec<i32>; 2] = [(self.m * self.k, seeds[0]), (self.n * self.k, seeds[1])]
            .map(|(len, seed)| (0..len).map(|i| integer(i, seed)).collect());
        let mut out = vec![0.0; self.m * self.n];
        std::thread::scope(|scope| {
            for (rows, a) in out
                .chunks_mut(self.n * self.m / 8)
                .zip(a.chunks(self.k * self.m / 8))
            {
                let b = &b;
                scope.spawn(move || {
                    for (row, a) in rows.chunks_exact_mut(self.n).zip(a.chunks_exact(self.k)) {
                        for (v, b) in row.iter_mut().zip(b.chunks_exact(self.k)) {
                            *v = a.iter().zip(b).map(|(x, y)| x * y).sum::<i32>() as f32;
                        }
                    }
                });
            }
        });
        out
    }

    fn plan(self, [a, b, c]: [u64; 3]) -> Result<Fp32Gemm> {
        let [sa, sb, sc] = self.sizes().map(|v| v as u64);
        let [m, k, n, lda, ldc] = [self.m, self.k, self.n, self.lda, self.ldc].map(|v| v as u32);
        Ok(Fp32Gemm::new(
            m,
            k,
            n,
            BLayout::Nk,
            Bf16Matrix::new(a, sa, lda),
            Bf16Matrix::new(b, sb, k),
            Fp32Matrix::new(c, sc, ldc),
        )?)
    }

    fn train(self, bases: [u64; 3], routes: Span) -> Result<CompactTrain> {
        let train = CompactTrain::from_fp32(self.plan(bases)?, routes)?;
        let shape = [train.count(), train.rows(), train.n()].map(|v| v as usize);
        if shape != self.tiles || train.slots() as usize != self.slots() {
            return Err(format!("unexpected tile grid {shape:?}").into());
        }
        Ok(train)
    }

    /// Rows with work in each slot.
    fn patterns(self) -> [(&'static str, Vec<usize>); 6] {
        let [columns, rows, _] = self.tiles;
        let grid = |f: &dyn Fn(usize, usize) -> usize| {
            (0..self.slots())
                .map(|s| f(s / columns, s % columns))
                .collect::<Vec<_>>()
        };
        [
            ("all", grid(&|_, _| rows)),
            // Live, partial and empty tiles in one list.
            (
                "mixed",
                grid(&|r, c| [rows, 1, 0, rows - 1, 0, 17, 0][(3 * r + c) % 7]),
            ),
            ("empty", grid(&|_, _| 0)),
            // The front of a long index.
            ("front", grid(&|_, c| if c < 2 { rows } else { 0 })),
            (
                "last",
                grid(&|r, c| {
                    if r * columns + c + 1 == self.slots() {
                        33
                    } else {
                        0
                    }
                }),
            ),
            (
                "random",
                grid(&|r, c| {
                    let v = mix((r * columns + c) as u32 + 7) as usize;
                    if v & 1 == 0 { 0 } else { 1 + (v >> 8) % rows }
                }),
            ),
        ]
    }

    fn words(self, live: &[usize]) -> Vec<u8> {
        live.iter()
            .enumerate()
            .flat_map(|(slot, &rows)| {
                let word = if rows == 0 {
                    0
                } else {
                    rows << 16 | (slot % self.tiles[0])
                };
                (word as u32).to_le_bytes()
            })
            .collect()
    }

    /// Visit the byte range of each stored row of a routed list.
    fn stored(self, live: &[usize], mut f: impl FnMut(std::ops::Range<usize>)) {
        let [columns, rows, width] = self.tiles;
        for (slot, &active) in live.iter().enumerate() {
            for row in 0..active {
                let row = slot / columns * rows + row;
                let start = PAD + 4 * (row * self.ldc + slot % columns * width);
                f(start..start + 4 * width);
            }
        }
    }
}

pub fn offline() -> Result<()> {
    let base = 0x1001_6000_0000_0000;
    for case in CASES {
        let routes = Arena::hbm(base, 4 * case.slots() as u64)?.backing();
        case.train([1, 2, 3].map(|i| base + (i << 28)), routes)?;
        for (name, live) in case.patterns() {
            let mut bytes = 0;
            case.stored(&live, |r| bytes += r.len());
            let rows: usize = live.iter().sum();
            if live.len() != case.slots() || bytes != 4 * rows * case.tiles[2] {
                return Err(format!("bad pattern {name}").into());
            }
        }
        let [(_, all), (_, mixed), ..] = case.patterns();
        let kinds = [0, case.tiles[1]].map(|v| mixed.iter().filter(|&&r| r == v).count());
        if all.contains(&0) || kinds.contains(&0) || kinds[0] + kinds[1] == mixed.len() {
            return Err("the mixed list lacks a kind of tile".into());
        }
    }
    println!("PASS offline plans");
    Ok(())
}

/// Check the image and the SCAL override without opening the device.
pub fn preflight() -> Result<()> {
    dag_sram_b_preflight()?;
    println!("PASS preflight");
    Ok(())
}

fn same(got: &[u8], want: &[u8], label: &str) -> Result<()> {
    if got == want {
        return Ok(());
    }
    let bad = got.iter().zip(want).filter(|(a, b)| a != b).count();
    let at = got.iter().zip(want).position(|(a, b)| a != b);
    Err(format!("{label}: {bad} bytes differ, first {at:?}").into())
}

struct Buffers {
    a: Vec<ResidentBuffer>,
    b: ResidentBuffer,
    c: Vec<ResidentBuffer>,
    routes: ResidentBuffer,
}

impl Buffers {
    fn bases(&self, i: usize) -> [u64; 3] {
        [self.a[i], self.b, self.c[i]].map(|v| v.address() + PAD as u64)
    }

    fn stock(&self, case: Case, products: usize) -> Result<Vec<Node>> {
        (0..products)
            .map(|i| {
                Ok(Node {
                    op: Operation::Fp32(case.plan(self.bases(i))?),
                    after: vec![],
                })
            })
            .collect()
    }

    fn trains(&self, case: Case, products: usize) -> Result<Vec<Node>> {
        let bytes = 4 * case.slots() as u64;
        (0..products)
            .map(|i| {
                let routes = self.routes.subspan(i as u64 * bytes, bytes)?;
                Ok(Node {
                    op: Operation::CompactMme(case.train(self.bases(i), routes)?),
                    after: vec![],
                })
            })
            .collect()
    }
}

/// Run once and compare the counters of both MME cores with the route list.
fn run_counted(
    s: &mut DagSession,
    p: &PreparedDag,
    want: [usize; 3],
    label: &str,
) -> Result<RunReport> {
    let before = s.mme_counters()?.ok_or("no Compact MME pair")?;
    let r = s.run(p)?;
    let after = s.mme_counters()?.ok_or("no Compact MME pair")?;
    let want = want.map(|v| v as u32);
    for (x, y) in before.iter().zip(&after) {
        let got = [
            y.patched_count.wrapping_sub(x.patched_count),
            y.skipped_count.wrapping_sub(x.skipped_count),
            y.passthrough_count.wrapping_sub(x.passthrough_count),
        ];
        if got != want || y.fault_code != 0 {
            return Err(format!(
                "{label}: ARC {} counted {got:?}, expected {want:?}, fault {}",
                y.arc_num, y.fault_code
            )
            .into());
        }
    }
    if [r.mme_patched, r.mme_skipped, r.mme_passthrough] != want
        || r.compute_increments != p.increments()
    {
        return Err(format!("{label}: unexpected completion {r:?}").into());
    }
    Ok(r)
}

/// Compare every pattern with the stock product, over the whole buffer.
fn check_case(s: &mut DagSession, data: &Buffers, case: Case, sums: &[f32]) -> Result<()> {
    let slots = case.slots();
    let list = 4 * slots as u64;
    let size = case.sizes()[2] + 2 * PAD;
    let stock = s.prepare_short_programs(|_| data.stock(case, 1))?;
    let train = s.prepare(|_| data.trains(case, 1))?;
    let mut compared = 0;
    for exact in [true, false] {
        let (a, b) = (case.a(1, exact), case.b(2, exact));
        s.upload_range(data.a[0], 0, &a)?;
        s.upload_range(data.b, 0, &b)?;
        // The stock product over noise, with untouched gaps and guards.
        let mut want = noise(size, 3);
        s.upload_range(data.c[0], 0, &want)?;
        run_counted(s, &stock, [0, 0, slots], "stock")?;
        let product = s.download_range(data.c[0], 0, size as u64)?;
        for row in 0..case.m {
            let start = PAD + 4 * row * case.ldc;
            let at = start..start + 4 * case.n;
            if exact {
                let sums = &sums[row * case.n..][..case.n];
                let bytes: Vec<_> = sums.iter().flat_map(|v| v.to_le_bytes()).collect();
                same(&product[at.clone()], &bytes, "stock product")?;
            }
            want[at.clone()].copy_from_slice(&product[at]);
        }
        same(&product, &want, "stock gaps and guards")?;
        let canary: Vec<_> = product.iter().map(|v| !v).collect();
        // One prepared program. Only the route words change.
        for (name, live) in case.patterns() {
            let label = format!("{case:?} exact={exact} {name}");
            let words = case.words(&live);
            s.upload_range(data.routes, 0, &words)?;
            s.upload_range(data.c[0], 0, &canary)?;
            let active = live.iter().filter(|&&r| r != 0).count();
            run_counted(s, &train, [active, slots - active, 0], &label)?;
            let mut want = canary.clone();
            let mut stored = 0;
            case.stored(&live, |r| {
                stored += r.len();
                want[r.clone()].copy_from_slice(&product[r]);
            });
            same(&s.download_range(data.c[0], 0, size as u64)?, &want, &label)?;
            same(&s.download_range(data.routes, 0, list)?, &words, "routes")?;
            compared += size;
            println!(
                "CHECK {}x{}x{} pitch={} exact={exact} {name} patched={active} skipped={} stored={stored} untouched={}",
                case.m,
                case.k,
                case.n,
                case.ldc,
                slots - active,
                size - stored
            );
        }
        same(&s.download_range(data.a[0], 0, a.len() as u64)?, &a, "A")?;
        same(&s.download_range(data.b, 0, b.len() as u64)?, &b, "B")?;
    }
    s.verify_program(&train)?;
    s.release(train)?;
    s.release(stock)?;
    println!("CHECKED {compared} bytes of C");
    Ok(())
}

/// The stock product with one dispatch per tile and as complete lists, then
/// one routed program with three route lists. The chain skips the first:
/// its 256 dispatches exceed the 128 credits of one submission.
const ARMS: [&str; 5] = ["tiles", "list", "all", "front", "empty"];

fn time_case(s: &mut DagSession, data: &Buffers, case: Case, reverse: bool) -> Result<()> {
    let slots = case.slots();
    let size = case.sizes()[2] + 2 * PAD;
    let patterns = case.patterns();
    let live = |arm: usize| {
        let (_, live) = patterns.iter().find(|(n, _)| *n == ARMS[arm]).unwrap();
        live
    };
    for (seed, &a) in (10..).zip(&data.a) {
        s.upload_range(a, 0, &case.a(seed, false))?;
    }
    s.upload_range(data.b, 0, &case.b(2, false))?;
    for products in [1, CHAIN] {
        let first = usize::from(products > 1);
        let plans = [
            s.prepare_fast_sync(|_| data.stock(case, 1))?,
            s.prepare_short_programs(|_| data.stock(case, products))?,
            s.prepare_fast_sync(|_| data.trains(case, products))?,
        ];
        let routed = |s: &mut DagSession, arm: usize| -> Result<[usize; 3]> {
            if arm < 2 {
                return Ok([0, 0, slots * products]);
            }
            let words = case.words(live(arm)).repeat(products);
            s.upload_range(data.routes, 0, &words)?;
            let active = products * live(arm).iter().filter(|&&r| r != 0).count();
            Ok([active, products * slots - active, 0])
        };
        for round in 0..ROUNDS {
            for pos in 0..ARMS.len() - first {
                let backward = reverse ^ (round % 2 == 1);
                let arm = if backward {
                    ARMS.len() - 1 - pos
                } else {
                    first + pos
                };
                let p = &plans[arm.min(2)];
                let want = routed(s, arm)?.map(|v| v as u32);
                // The first call may install a run table. Time the second.
                s.run(p)?;
                let start = Instant::now();
                let r = s.run(p)?;
                let wall = start.elapsed();
                if [r.mme_patched, r.mme_skipped, r.mme_passthrough] != want {
                    return Err(format!("{} counted {r:?}", ARMS[arm]).into());
                }
                println!(
                    "ROW {},{products},{round},{pos},{},{},{},{},{}",
                    if reverse { "reverse" } else { "forward" },
                    ARMS[arm],
                    p.increments(),
                    p.command_pages(),
                    r.submit_to_drain.as_nanos(),
                    wall.as_nanos()
                );
            }
        }
        // The timed programs, checked against each other over all of C.
        let mut product: Vec<Vec<u8>> = vec![];
        for arm in first..ARMS.len() {
            let want = routed(s, arm)?;
            for i in 0..products {
                let fill: Vec<u8> = if arm == first {
                    noise(size, 90)
                } else {
                    product[i].iter().map(|v| !v).collect()
                };
                s.upload_range(data.c[i], 0, &fill)?;
            }
            run_counted(s, &plans[arm.min(2)], want, ARMS[arm])?;
            for i in 0..products {
                let got = s.download_range(data.c[i], 0, size as u64)?;
                if arm == first {
                    product.push(got);
                    continue;
                }
                let mut want: Vec<u8> = product[i].iter().map(|v| !v).collect();
                let all = &patterns[0].1;
                case.stored(if arm < 2 { all } else { live(arm) }, |r| {
                    want[r.clone()].copy_from_slice(&product[i][r]);
                });
                same(&got, &want, ARMS[arm])?;
            }
        }
        for p in plans {
            s.verify_program(&p)?;
            s.release(p)?;
        }
        println!("TIMED products={products} outputs match");
    }
    Ok(())
}

/// Check every case, then optionally time the widest one in either order.
pub fn run(reverse: Option<bool>) -> Result<()> {
    // Finish the host sums before taking the device.
    let sums = CASES.map(|case| case.reference([1, 2]));
    preflight()?;
    let mut s = DagSession::open_compact_mme_sram_b(DagConfig {
        hbm_bytes: 320 << 20,
        shared_bytes: 8 << 20,
    })?;
    let result = trials(&mut s, &sums, reverse);
    s.close()?;
    result?;
    println!("PASS reverse={reverse:?}");
    Ok(())
}

fn trials(s: &mut DagSession, sums: &[Vec<f32>], reverse: Option<bool>) -> Result<()> {
    let largest = |i: usize| {
        let bytes = CASES.map(|c| c.sizes()[i] + 2 * PAD);
        bytes.into_iter().max().unwrap() as u64
    };
    let mut hbm = |i| s.alloc_hbm_aligned(largest(i), PAD as u64);
    let data = Buffers {
        a: (0..CHAIN).map(|_| hbm(0)).collect::<Result<_>>()?,
        b: hbm(1)?,
        c: (0..CHAIN).map(|_| hbm(2)).collect::<Result<_>>()?,
        routes: s.alloc_compact_routes(4 * 64 * CHAIN as u64)?,
    };
    let pages = s.free_command_pages();
    if reverse.is_none() {
        for (case, sums) in CASES.into_iter().zip(sums) {
            check_case(s, &data, case, sums)?;
        }
    }
    if let Some(reverse) = reverse {
        check_case(s, &data, CASES[0], &sums[0])?;
        time_case(s, &data, CASES[0], reverse)?;
    }
    if s.free_command_pages() != pages {
        return Err("command pages retained".into());
    }
    s.restore_mme_passthrough()?;
    Ok(())
}
