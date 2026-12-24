// SPDX-License-Identifier: MIT OR Apache-2.0
use g2cf_exec::{
    arena::{Arena, Span},
    packets::{
        PacketError, SyncPool,
        dag::{CompactOwner, CompactTrain, Dag, Node, Operation},
    },
    runtime::dag::{DagConfig, DagSession, ResidentBuffer},
};
use g2cf_mme_desc::{Gemm, Input};
use g2cf_proto::{crypto::sha384, mme_indirect::CAP_ALL};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const PAGE: u64 = 4096;
/// Square products. Each B is a rotation, so every output is one input.
const N: usize = 64;
const BANK: usize = 4;
const SLOTS: usize = 8;
const ROWS: usize = 4;
/// Rows and tiles of the tall products.
const TALL: usize = 2048;
const TILES: usize = TALL / N;
/// More route words than MME descriptors in any program here.
const ROUTE_WORDS: u64 = 1024;

const A: usize = 0;
const B: usize = 1;
const SMALL: usize = 2;
const TRAIN: usize = 3;
const WIDE: usize = 4;
const ROUTES: usize = 5;
/// Bytes of A, the B bank, the outputs of up to 8 BF16 products, 4 trains
/// and 4 tall products, and the route words.
const SIZES: [u64; 6] = [
    (TALL * N * 2) as u64,
    (BANK * N * N * 2) as u64,
    (8 * N * N * 2) as u64,
    (4 * SLOTS * ROWS * N * 2) as u64,
    (4 * TALL * N * 2) as u64,
    4 * ROUTE_WORDS,
];

/// The work of a program in order. Every step waits for the one before it.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Step {
    /// BF16 product into output `.0`.
    Product(usize),
    /// BF16 product of 32 tiles into output `.0`. More than 64 rows of K×N
    /// weights keep one completion per tile.
    Tall(usize),
    /// Routed product into output `.0`, with words where the host expects them.
    Train(usize),
}
use Step::{Product, Tall, Train};

impl Step {
    fn descriptors(self) -> u64 {
        match self {
            Product(_) => 1,
            Tall(_) => TILES as u64,
            Train(_) => SLOTS as u64,
        }
    }
}

const PROGRAMS: [(&str, &[Step]); 4] = [
    ("routed", &[Train(0), Train(1)]),
    ("ordinary", &[Product(0), Tall(0), Product(1)]),
    (
        "mixed",
        &[Product(0), Train(0), Product(1), Product(2), Train(1)],
    ),
    // More completions than one submission holds.
    (
        "windows",
        &[
            Product(0),
            Train(0),
            Tall(0),
            Tall(1),
            Train(1),
            Tall(2),
            Train(2),
            Tall(3),
        ],
    ),
];
const MIXED: usize = 2;

/// Word position of each step.
fn positions(steps: &[Step]) -> Vec<u64> {
    steps
        .iter()
        .scan(0, |at, s| {
            let start = *at;
            *at += s.descriptors();
            Some(start)
        })
        .collect()
}

/// Bind the steps, each train at the given word position.
fn bind(spans: &[Span], steps: &[Step], words: &[u64]) -> Result<Vec<Node>> {
    let n = N as u32;
    let part = |i: usize, index: usize, bytes: usize| {
        spans[i].subspan((index * bytes) as u64, bytes as u64)
    };
    steps
        .iter()
        .zip(words)
        .enumerate()
        .map(|(i, (&step, &word))| {
            let a = spans[A].address();
            let op = match step {
                Product(c) => Operation::Gemm(Gemm::contiguous(
                    n,
                    n,
                    n,
                    Input::Bf16,
                    a,
                    part(B, 1, N * N * 2)?.address(),
                    part(SMALL, c, N * N * 2)?.address(),
                )?),
                Tall(c) => {
                    let b = part(B, 1, N * N * 2)?.address();
                    let c = part(WIDE, c, TALL * N * 2)?.address();
                    let g = Gemm::contiguous(TALL as u32, n, n, Input::Bf16, a, b, c)?;
                    if g.tile_count() as usize != TILES {
                        return Err("unexpected tile count".into());
                    }
                    Operation::Gemm(g)
                }
                Train(c) => Operation::CompactMme(CompactTrain::packed(
                    n,
                    n,
                    ROWS as u32,
                    SLOTS as u32,
                    &[(SLOTS as u32, Input::Bf16)],
                    part(A, 0, SLOTS * ROWS * N * 2)?,
                    spans[B],
                    BANK as u32,
                    part(TRAIN, c, SLOTS * ROWS * N * 2)?,
                    spans[ROUTES].subspan(4 * word, 4 * SLOTS as u64)?,
                )?),
            };
            Ok(Node {
                op,
                after: i.checked_sub(1).into_iter().collect(),
            })
        })
        .collect()
}

/// The private counters and monitors that every session verifies at open.
fn pool() -> Result<SyncPool> {
    Ok(SyncPool::new(0x1000_007f_fc50_0000, 512, 8, 640, 24)?)
}

fn host(
    spans: &[Span],
    nodes: &[Node],
    commands: u64,
    owner: CompactOwner,
) -> Result<std::result::Result<Dag, PacketError>> {
    let bytes = Dag::command_pages_upper_bound(nodes)? as u64 * PAGE;
    let commands = Arena::hbm(commands, bytes)?.backing();
    Ok(Dag::new_tiled_mixed_routed(
        nodes,
        spans,
        commands,
        &[],
        &pool()?,
        owner,
    ))
}

/// Pages, completions of each submission and records.
type Budget = (usize, Vec<u32>, Option<u32>);

fn budget(dag: &Dag) -> Budget {
    (
        dag.command_pages(),
        dag.window_increments(),
        dag.compact_records(),
    )
}

/// The mixed program with its second pass moved ahead of two products, while
/// the pass keeps its words.
fn moved() -> (Vec<Step>, Vec<u64>) {
    let mut steps = PROGRAMS[MIXED].1.to_vec();
    let mut words = positions(&steps);
    let last = steps.len() - 1;
    steps[2..=last].rotate_right(1);
    words[2..=last].rotate_right(1);
    (steps, words)
}

/// Both refusals that need no device to find.
fn refusals() -> [(&'static str, Vec<Step>, Vec<u64>, PacketError); 2] {
    let (steps, words) = moved();
    let many = [Tall(0), Tall(1), Tall(2), Tall(3)];
    [
        ("moved pass", steps, words, PacketError::RouteBase),
        (
            "128 completions",
            many.to_vec(),
            positions(&many),
            PacketError::Tiles {
                node: 0,
                tiles: TILES as u32,
                completions: TILES as u32,
                total: 128,
                limit: 127,
            },
        ),
    ]
}

/// Compile everything on placeholder addresses.
fn placeholder() -> Result<Vec<Budget>> {
    let mut hbm = Arena::hbm(0x1001_6000_8000_0000, 64 << 20)?;
    let owner = CompactOwner {
        table: hbm.persistent(512 << 10, PAGE)?,
        depth: 128,
        caps: CAP_ALL,
    };
    let spans = SIZES
        .iter()
        .map(|&n| hbm.persistent(n, PAGE))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let commands = 0x1001_6000_5000_0000;
    let mut budgets = vec![];
    for (name, steps) in PROGRAMS {
        let nodes = bind(&spans, steps, &positions(steps))?;
        let dag = host(&spans, &nodes, commands, owner)??;
        let b = budget(&dag);
        println!(
            "HOST {name}: {} pages, completions {:?}, records {:?}",
            b.0, b.1, b.2
        );
        if b.1.iter().any(|&n| n >= owner.depth) {
            return Err("submission above the completion depth".into());
        }
        budgets.push(b);
    }
    if budgets[3].1.len() < 2 {
        return Err("the long program was not split".into());
    }
    for (name, steps, words, want) in refusals() {
        let nodes = bind(&spans, &steps, &words)?;
        let got = host(&spans, &nodes, commands, owner)?.err();
        println!("HOST {name}: {got:?}");
        if got != Some(want) {
            return Err(format!("expected {want:?}").into());
        }
    }
    Ok(budgets)
}

pub fn offline() -> Result<()> {
    placeholder()?;
    for (_, steps) in PROGRAMS {
        // The rotations and the skipped slots must be visible in the result.
        let want = expected(steps);
        if want.iter().flatten().all(|&v| v == 0) {
            return Err("trivial reference".into());
        }
    }
    println!("PASS offline");
    Ok(())
}

/// Small integers, exact in BF16.
fn input(row: usize, k: usize) -> i32 {
    ((row * 31 + k * 7 + row * k) % 255) as i32 - 127
}

fn bf16(v: i32) -> [u8; 2] {
    (((v as f32).to_bits() >> 16) as u16).to_le_bytes()
}

/// Matrix `id` maps column `j` of the output to column `j + 5 * id` of A.
fn source(id: usize, j: usize) -> usize {
    (j + 5 * id) % N
}

fn route(slot: usize) -> (usize, usize) {
    // Full, partial and empty slots over all matrices.
    ([ROWS, 1, 0, ROWS - 1][slot % 4], (slot * 3 + 1) % BANK)
}

const POISON: i32 = 99;

/// Integer contents of [SMALL, TRAIN, WIDE] after one run.
fn expected(steps: &[Step]) -> [Vec<i32>; 3] {
    let mut out = [SMALL, TRAIN, WIDE].map(|i| vec![POISON; SIZES[i] as usize / 2]);
    for &step in steps {
        let (i, base, rows) = match step {
            Product(c) => (0, c * N, N),
            Tall(c) => (2, c * TALL, TALL),
            Train(c) => (1, c * SLOTS * ROWS, SLOTS * ROWS),
        };
        for row in 0..rows {
            let id = match step {
                Train(_) => {
                    let (live, id) = route(row / ROWS);
                    if row % ROWS >= live {
                        continue;
                    }
                    id
                }
                _ => 1,
            };
            for j in 0..N {
                out[i][(base + row) * N + j] = input(row, source(id, j));
            }
        }
    }
    out
}

fn encode(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|&v| bf16(v)).collect()
}

fn words(steps: &[Step]) -> Vec<u8> {
    let mut out = vec![0u8; 4 * ROUTE_WORDS as usize];
    for (&step, at) in steps.iter().zip(positions(steps)) {
        if matches!(step, Train(_)) {
            for slot in 0..SLOTS {
                let (rows, id) = route(slot);
                let word = if rows == 0 { 0 } else { rows << 16 | id };
                let at = 4 * (at as usize + slot);
                out[at..at + 4].copy_from_slice(&(word as u32).to_le_bytes());
            }
        }
    }
    out
}

pub fn check() -> Result<()> {
    // Everything here finishes before the device is open.
    let budgets = placeholder()?;
    g2cf_exec::runtime::dag_report_preflight()?;
    let mut s = DagSession::open_compact_mme_reports(DagConfig {
        hbm_bytes: 16 << 20,
        shared_bytes: 4 << 20,
    })?;
    let result = compare(&mut s, &budgets);
    s.close()?;
    result?;
    println!("PASS live");
    Ok(())
}

fn compare(s: &mut DagSession, budgets: &[Budget]) -> Result<()> {
    let owner = s.compact_owner().ok_or("not a Compact owner")?;
    println!(
        "OWNER depth {} caps {:#x} table bytes {}",
        owner.depth,
        owner.caps,
        owner.table.bytes()
    );
    let mut buffers: Vec<ResidentBuffer> = SIZES[..ROUTES]
        .iter()
        .map(|&n| s.alloc_hbm_aligned(n, PAGE))
        .collect::<std::result::Result<_, _>>()?;
    buffers.push(s.alloc_compact_routes(SIZES[ROUTES])?);
    let spans: Vec<_> = buffers.iter().map(|b| b.span()).collect();

    let a: Vec<u8> = (0..TALL * N)
        .flat_map(|i| bf16(input(i / N, i % N)))
        .collect();
    let b: Vec<u8> = (0..BANK * N * N)
        .flat_map(|i| {
            let (id, k, j) = (i / (N * N), i / N % N, i % N);
            bf16(i32::from(k == source(id, j)))
        })
        .collect();
    s.upload_range(buffers[A], 0, &a)?;
    s.upload_range(buffers[B], 0, &b)?;

    let free = s.free_command_pages();
    let mut runs = 0;
    for ((name, steps), placeholder) in PROGRAMS.into_iter().zip(budgets) {
        let nodes = bind(&spans, steps, &positions(steps))?;
        // The words of ordinary products are zero and stay zero.
        s.upload_range(buffers[ROUTES], 0, &words(steps))?;
        let p = s.prepare_tiled_mixed_pipeline(|_| Ok(nodes.clone()))?;
        let dag = host(&spans, &nodes, p.command_span().address(), owner)??;
        let live = (
            p.command_pages(),
            p.window_increments(),
            p.compact_records(),
        );
        println!(
            "LIVE {name}: {} pages, completions {:?}, records {:?}",
            live.0, live.1, live.2
        );
        if live != budget(&dag)
            || p.counters() != dag.counters()
            || p.command_sha384() != sha384(dag.image().1)
        {
            return Err(format!("{name}: host and session differ").into());
        }
        if live != *placeholder {
            return Err(format!("{name}: placeholder budget differs").into());
        }
        let want = expected(steps);
        for _ in 0..2 {
            for i in [SMALL, TRAIN, WIDE] {
                let values = vec![POISON; SIZES[i] as usize / 2];
                s.upload_range(buffers[i], 0, &encode(&values))?;
            }
            s.run(&p)?;
            for (want, i) in want.iter().zip([SMALL, TRAIN, WIDE]) {
                if s.download_range(buffers[i], 0, SIZES[i])? != encode(want) {
                    return Err(format!("{name}: wrong output in buffer {i}").into());
                }
            }
            runs += 1;
        }
        s.verify_program(&p)?;
        s.release(p)?;
        println!("LIVE {name}: same image, budgets and exact outputs");
    }
    for (name, steps, words, want) in refusals() {
        let nodes = bind(&spans, &steps, &words)?;
        let got = s.prepare_tiled_mixed_pipeline(|_| Ok(nodes.clone())).err();
        let got = got.and_then(|e| e.downcast_ref::<PacketError>().copied());
        println!("LIVE {name}: {got:?}");
        if got != Some(want) {
            return Err(format!("expected {want:?}").into());
        }
    }
    if s.free_command_pages() != free {
        return Err("command pages retained".into());
    }
    println!("RUNS {runs}");
    s.restore_mme_passthrough()?;
    Ok(())
}
