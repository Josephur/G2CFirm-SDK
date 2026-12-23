// SPDX-License-Identifier: MIT OR Apache-2.0
use super::cases::{Data, ROWS, Result, fp8};
use g2cf_exec::{
    kernel::Kernel,
    packets::dag::{Node, Operation},
    runtime::dag::{DagBinder, DagConfig, DagSession, PreparedDag, ResidentBuffer, StagedKernel},
    tpc::{Authenticated, BF16_ADD, Cache, IndexSpace, Tensor},
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp8Matrix, Gemm};

const PAD: usize = 4096;
const CHUNK: usize = 32 << 20;

/// Which work shares the graph with the product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Graph {
    /// One product.
    One,
    /// Four products without edges.
    Four,
    /// Four products in sequence, then a TPC copy of the last output.
    Chain,
    /// One product, then a TPC copy of its output.
    Tail,
}
impl Graph {
    fn products(self) -> usize {
        if matches!(self, Self::One | Self::Tail) {
            1
        } else {
            4
        }
    }
    fn copies(self) -> bool {
        matches!(self, Self::Chain | Self::Tail)
    }
}

/// First A row of product `i`. Tall products share some of the rows.
fn first_row(m: usize, i: usize) -> usize {
    i * m.min((ROWS - m) / 3)
}

/// How the tiles are dispatched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    Separate,
    Packed,
    Windows,
}

struct Case {
    k: usize,
    n: usize,
    bias: [u8; 2],
    rows: Vec<usize>,
    graphs: Vec<Graph>,
}

fn cases(mode: &str) -> Vec<Case> {
    use Graph::*;
    let case = |k, n, bias, rows: &[usize], graphs: &[Graph]| Case {
        k,
        n,
        bias,
        rows: rows.to_vec(),
        graphs: graphs.to_vec(),
    };
    let all = [One, Four, Chain];
    match mode {
        "pilot" => vec![case(2048, 12288, [7, 7], &[1, 64], &all)],
        "check" => {
            let rows: Vec<_> = (1..=16).chain([31, 32, 33, 48, 63, 64]).collect();
            vec![
                case(2048, 12288, [7, 7], &rows, &all),
                case(2048, 8192, [7, 7], &rows, &all),
                case(2048, 12288, [11, 7], &[1, 5, 64], &all),
                case(128, 8192, [7, 11], &[1, 2, 17, 64], &all),
                case(1024, 4096 + 128, [7, 7], &[1, 7, 64], &all),
                case(3968, 2048 + 384, [7, 7], &[1, 7, 64], &all),
                case(8192, 1024 + 128, [7, 7], &[1, 7, 64], &all),
                // A tail inside a cache line, and a list with 64 tiles.
                case(256, 4096 + 1, [7, 7], &[1, 3, 64], &[One, Four]),
                case(128, 63 * 4096 + 128, [7, 7], &[1, 4], &[One]),
            ]
        }
        // More than 64 rows, and more tiles than one list holds.
        "tall-check" => vec![
            case(2048, 2560, [7, 7], &[65, 100, 128, 200, 256], &all),
            case(1536, 1536, [7, 7], &[65, 128, 256], &all),
            case(128, 640, [7, 7], &[65, 128, 256], &all),
            case(3840, 3840, [7, 7], &[128, 256], &all),
            case(4096, 1152, [7, 7], &[1, 65, 256], &all),
            case(2048, 2560, [11, 7], &[128], &all),
            case(1536, 17 * 1024, [7, 7], &[256], &[One, Tail]),
            case(128, 64 * 4096 + 128, [7, 7], &[1, 4], &[One, Tail]),
        ],
        "tall-forward" | "tall-reverse" => {
            let mut v = vec![
                case(2048, 2560, [7, 7], &[128, 256], &all),
                case(1536, 1536, [7, 7], &[128, 256], &all),
                case(3840, 3840, [7, 7], &[128, 256], &all),
                case(1536, 17 * 1024, [7, 7], &[256], &[One, Tail]),
                case(128, 64 * 4096 + 128, [7, 7], &[1], &[One, Tail]),
            ];
            if mode == "tall-reverse" {
                v.reverse();
            }
            v
        }
        _ => {
            let mut v = vec![
                case(2048, 12288, [7, 7], &[1, 4, 16, 64], &all),
                case(2048, 8192, [7, 7], &[1, 4, 16, 64], &all),
                case(1024, 8192, [7, 7], &[1, 16], &all),
                case(3968, 4096, [7, 7], &[1, 16], &all),
            ];
            if mode == "reverse" {
                v.reverse();
            }
            v
        }
    }
}

fn product([m, k, n]: [usize; 3], bias: [u8; 2], [a, b, c]: [u64; 3]) -> Result<Gemm> {
    let [mm, kk, nn] = [m, k, n].map(|x| x as u32);
    Ok(Gemm::fp8_143(
        mm,
        kk,
        nn,
        BLayout::Nk,
        Fp8Matrix::new(a, (m * k) as u64, kk, bias[0]),
        Fp8Matrix::new(b, (n * k) as u64, kk, bias[1]),
        Bf16Matrix::new(c, (2 * m * n) as u64, nn),
    )?)
}

/// Outputs in one buffer, each on a 128-byte line with guards around it.
fn slot(m: usize, n: usize, i: usize) -> usize {
    PAD + 128 + i * (2 * m * n + PAD).next_multiple_of(PAD)
}

struct Buffers {
    a: ResidentBuffer,
    b: ResidentBuffer,
    c: ResidentBuffer,
    y: ResidentBuffer,
}

struct Kernels<'a> {
    code: StagedKernel,
    auth: &'a Authenticated<'a>,
}

fn nodes(
    q: &DagBinder<'_>,
    kernel: &Kernels<'_>,
    x: &Buffers,
    case: &Case,
    m: usize,
    graph: Graph,
) -> Result<Vec<Node>> {
    let (k, n) = (case.k, case.n);
    let mut nodes = vec![];
    for i in 0..graph.products() {
        let at = [
            x.a.address() + (128 + first_row(m, i) * k) as u64,
            x.b.address() + 128,
            x.c.address() + slot(m, n, i) as u64,
        ];
        nodes.push(Node {
            op: Operation::Gemm(product([m, k, n], case.bias, at)?),
            after: i
                .checked_sub(1)
                .filter(|_| graph.copies())
                .into_iter()
                .collect(),
        });
    }
    if graph.copies() {
        // Adding zero copies the output, including the last tile.
        let lines = m * n / 128;
        let last = graph.products() - 1;
        let bytes = (2 * m * n) as u64;
        let views = [(x.c, slot(m, n, last)), (x.y, PAD)]
            .into_iter()
            .map(|(b, at)| {
                let span = b.subspan(at as u64, bytes)?;
                Ok(Tensor::dense(span, &[128, lines as u32])?)
            })
            .collect::<Result<Vec<_>>>()?;
        let space = IndexSpace {
            base: [0; 5],
            grid: [1, lines as u32, 1, 1, 1],
            box_size: [1, lines.div_ceil(24) as u32, 1, 1, 1],
            first_tpc: 0,
        };
        nodes.push(Node {
            op: Operation::Tpc(q.tpc_launch(
                kernel.code,
                kernel.auth,
                &views,
                &[0],
                space,
                Cache::Prefetch,
            )?),
            after: vec![last],
        });
    }
    q.with_data_dependencies(nodes)
}

fn pattern(len: usize) -> Vec<u8> {
    (0..len).map(|i| (i * 37 + i / 251 + 11) as u8).collect()
}

fn refill(
    s: &mut DagSession,
    b: ResidentBuffer,
    want: &[u8],
    active: &[(usize, usize)],
) -> Result<()> {
    let mut poison = want.to_vec();
    for &(at, len) in active {
        poison[at..at + len].iter_mut().for_each(|x| *x = !*x);
    }
    s.upload_range(b, 0, &poison)?;
    Ok(())
}

fn compare(s: &mut DagSession, b: ResidentBuffer, at: u64, want: &[u8], what: &str) -> Result<()> {
    let got = s.download_range(b, at, want.len() as u64)?;
    if let Some(i) = got.iter().zip(want).position(|(x, y)| x != y) {
        return Err(format!("{what}: first different byte {i} of {}", want.len()).into());
    }
    Ok(())
}

fn sweep(s: &mut DagSession, mode: &str, kernel: &Kernels<'_>) -> Result<()> {
    let timed = mode.ends_with("forward") || mode.ends_with("reverse");
    let reverse = mode.ends_with("reverse");
    let list = cases(mode);
    let largest = |f: &dyn Fn(&Case) -> usize| list.iter().map(f).max().unwrap() as u64;
    let rows = |c: &Case| c.rows.iter().max().copied().unwrap();
    let bytes = [
        largest(&|c| ROWS * c.k + 2 * PAD),
        largest(&|c| c.n * c.k + 2 * PAD),
        largest(&|c| slot(rows(c), c.n, 4) + PAD),
        largest(&|c| 2 * rows(c) * c.n + 2 * PAD),
    ];
    let mut buffers = vec![];
    for b in bytes {
        buffers.push(s.alloc_hbm_aligned(b.next_multiple_of(PAD as u64), PAD as u64)?);
    }
    let x = Buffers {
        a: buffers[0],
        b: buffers[1],
        c: buffers[2],
        y: buffers[3],
    };
    let free = s.free_command_pages();
    let (mut calls, mut values) = (0, 0);
    for (index, case) in list.iter().enumerate() {
        let (k, n) = (case.k, case.n);
        let d = Data::new(k, n, 0x1f35 + k as u32 + n as u32);
        let step = CHUNK / (2 * k);
        let mut inputs = vec![(x.a, 128, fp8(&d.a(ROWS, k), case.bias[0]))];
        for j in (0..n).step_by(step) {
            let part = fp8(&d.b(j, step.min(n - j), k), case.bias[1]);
            inputs.push((x.b, (128 + j * k) as u64, part));
        }
        for (b, at, v) in &inputs {
            s.upload_range(*b, *at, v)?;
            compare(s, *b, *at, v, "input upload")?;
        }
        let last = case.graphs.iter().map(|g| g.products() - 1).max().unwrap();
        let ends = case.rows.iter().map(|&m| first_row(m, last) + m);
        let most = ends.max().unwrap();
        let full = d.c(most, n);
        for &m in &case.rows {
            let block = 2 * m * n;
            for &graph in &case.graphs {
                let count = graph.products();
                let mut want = pattern(slot(m, n, count) + PAD);
                let active: Vec<_> = (0..count).map(|i| (slot(m, n, i), block)).collect();
                for (i, &(at, len)) in active.iter().enumerate() {
                    let first = first_row(m, i) * 2 * n;
                    want[at..at + len].copy_from_slice(&full[first..][..block]);
                }
                let mut copy = pattern(block + 2 * PAD);
                copy[PAD..PAD + block]
                    .copy_from_slice(&full[first_row(m, count - 1) * 2 * n..][..block]);
                let mut arms = vec![Arm::Separate, Arm::Packed];
                if !timed {
                    arms.push(Arm::Windows);
                }
                if reverse {
                    arms.reverse();
                }
                let mut programs: Vec<(Arm, PreparedDag)> = vec![];
                for arm in arms {
                    let bind = |q: &DagBinder<'_>| nodes(q, kernel, &x, case, m, graph);
                    let p = match arm {
                        Arm::Separate => s.prepare_mixed_pipeline(bind)?,
                        Arm::Packed => s.prepare_tiled_mixed_pipeline(bind)?,
                        Arm::Windows => s.prepare_tiled_windows(bind)?,
                    };
                    s.verify_program(&p)?;
                    programs.push((arm, p));
                }
                let tiles = product(
                    [m, k, n],
                    case.bias,
                    [
                        x.a.address() + 128,
                        x.b.address() + 128,
                        x.c.address() + slot(m, n, 0) as u64,
                    ],
                )?
                .tile_count();
                let wds = tiles * count as u32;
                for (arm, p) in &programs {
                    let expected = match arm {
                        Arm::Separate => p.increments() >= wds,
                        // One list per 64 tiles, then the copy's signals.
                        _ if tiles > 64 => {
                            let extra = p.increments() - tiles.div_ceil(64);
                            (extra != 0) == graph.copies() && extra <= 3
                        }
                        _ => p.increments() == wds.div_ceil(64 / tiles * tiles),
                    };
                    if !expected {
                        return Err(format!(
                            "{arm:?} {graph:?} {m} {k} {n}: {} credits for {wds} tiles",
                            p.increments()
                        )
                        .into());
                    }
                }
                for round in 0..if timed { 14 } else { 1 } {
                    let len = programs.len();
                    for pos in 0..len {
                        let flip = (round % 2 == 1) != reverse;
                        let (arm, p) = &programs[if flip { len - 1 - pos } else { pos }];
                        refill(s, x.c, &want, &active)?;
                        refill(s, x.y, &copy, &[(PAD, block)])?;
                        let before = s.completions();
                        let r = s.run(p)?;
                        let done = s.completions();
                        // One completion per credit and one descriptor per tile.
                        if r.compute_increments != p.increments()
                            || r.sobs[..2] != p.counters()
                            || r.sobs[2..] != [0; 6]
                            || done[0] != before[0] + u64::from(p.increments())
                            || done[1..] != before[1..]
                            || (r.mme_patched, r.mme_skipped, r.mme_passthrough) != (0, 0, wds)
                        {
                            return Err(format!("accounting {arm:?} {r:?}").into());
                        }
                        let what = format!("{arm:?} {graph:?} {m} {k} {n}");
                        compare(s, x.c, 0, &want, &what)?;
                        if graph.copies() {
                            compare(s, x.y, 0, &copy, &what)?;
                        }
                        calls += 1;
                        values += count * m * n;
                        println!(
                            "ROW {mode} {m} {k} {n} {}/{} {graph:?} {arm:?} {round} {pos} {wds} {} {} {}",
                            case.bias[0],
                            case.bias[1],
                            p.increments(),
                            p.command_pages(),
                            r.submit_to_drain.as_nanos(),
                        );
                    }
                }
                for (_, p) in programs {
                    s.verify_program(&p)?;
                    s.release(p)?;
                }
                if s.free_command_pages() != free {
                    return Err("command pages were not returned".into());
                }
            }
        }
        for (b, at, v) in &inputs {
            compare(s, *b, *at, v, "input after the runs")?;
        }
        eprintln!("case {} of {}", index + 1, list.len());
    }
    println!("CHECKED mode={mode} calls={calls} values={values}");
    Ok(())
}

pub fn run(mode: &str, add: &str) -> Result<()> {
    let bytes = std::fs::read(add)?;
    let auth = BF16_ADD.authenticate(Kernel::binary(&bytes)?)?;
    let mut s = DagSession::open(DagConfig {
        hbm_bytes: 512 << 20,
        shared_bytes: 32 << 20,
    })?;
    let result = s
        .stage_kernel(&auth)
        .and_then(|code| sweep(&mut s, mode, &Kernels { code, auth: &auth }));
    s.close()?;
    result?;
    println!("PASS mode={mode}");
    Ok(())
}

/// Compare the FP8 inputs and BF16 reference with direct FP64 products.
pub fn offline() -> Result<()> {
    let value = |v: u8, bias: u8| {
        let e = i32::from(v >> 3 & 15);
        let x = if e == 0 {
            0.0
        } else {
            f64::from(8 + (v & 7)) / 8.0 * f64::from(e - i32::from(bias)).exp2()
        };
        if v >> 7 == 0 { x } else { -x }
    };
    let mut values = 0;
    for (k, n, bias) in [
        (128, 130, [7, 7]),
        (2048, 256, [11, 7]),
        (3968, 128, [7, 11]),
    ] {
        let d = Data::new(k, n, 5);
        let (a, b, c) = (
            fp8(&d.a(5, k), bias[0]),
            fp8(&d.b(0, n, k), bias[1]),
            d.c(5, n),
        );
        for i in 0..5 {
            for j in 0..n {
                let sum: f64 = (0..k)
                    .map(|p| value(a[i * k + p], bias[0]) * value(b[j * k + p], bias[1]))
                    .sum();
                let bits = (sum as f32).to_bits();
                assert_eq!(f64::from(f32::from_bits(bits)), sum);
                let (q, rem) = (bits >> 16, bits & 0xffff);
                let want = q + u32::from(rem > 0x8000 || (rem == 0x8000 && q & 1 == 1));
                let at = 2 * (i * n + j);
                assert_eq!(u32::from(u16::from_le_bytes([c[at], c[at + 1]])), want);
                values += 1;
            }
        }
    }
    let mut plans = 0;
    for mode in ["pilot", "check", "forward", "tall-check", "tall-forward"] {
        for case in cases(mode) {
            for &m in &case.rows {
                let at = [0, 1 << 30, 2 << 30].map(|x| 0x1001_6000_0000_0000 + x);
                let g = product([m, case.k, case.n], case.bias, at)?;
                assert!(g.tile_count() > 1);
                plans += case.graphs.len();
            }
        }
    }
    println!("PASS offline values={values} graphs={plans}");
    Ok(())
}
