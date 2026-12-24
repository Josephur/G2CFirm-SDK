// SPDX-License-Identifier: MIT OR Apache-2.0
use g2cf_exec::{
    arena::Span,
    kernel::Kernel,
    packets::dag::{CompactTrain, Node, Operation},
    runtime::{
        dag::{
            CompactSetupPolicy, DagBinder, DagConfig, DagSession, PreparedDag, ResidentBuffer,
            StagedKernel,
        },
        dag_report_preflight, dag_sram_b_preflight,
    },
    tpc::{
        Authenticated, Cache, IndexSpace, Tensor,
        native::{Plan, Pointwise},
    },
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Gemm, Input};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, Copy)]
pub enum Mode<'a> {
    Rows,
    Tails,
    Time(&'a str, bool),
    /// Lists between other work, as in the step of a model.
    Steps(&'a str, bool),
}

const PAD: usize = 4096;
const TALL: usize = 128;
const SHORT: usize = 64;
/// Tall slots of one list in the row check.
const SLOTS: usize = 8;
const EXPERTS: usize = 3;
/// Slots of a list that may end early.
const LIST: usize = 64;
const BF16: Input = Input::Bf16;
const FP8: Input = Input::Fp8_143 {
    bias_a: 7,
    bias_b: 7,
};

#[derive(Clone, Copy, Debug)]
struct Shape {
    k: usize,
    n: usize,
    input: Input,
    layout: BLayout,
    /// Unused elements after each row of A, B and C.
    gaps: [usize; 3],
}

const fn dense(k: usize, n: usize, input: Input) -> Shape {
    Shape {
        k,
        n,
        input,
        layout: BLayout::Kn,
        gaps: [0; 3],
    }
}

const fn pitched(k: usize, n: usize, input: Input, layout: BLayout, gaps: [usize; 3]) -> Shape {
    Shape {
        k,
        n,
        input,
        layout,
        gaps,
    }
}

const DENSE: [Shape; 13] = [
    dense(256, 256, BF16),
    dense(320, 700, BF16),
    dense(4096, 512, BF16),
    dense(2048, 1024, BF16),
    dense(4096, 1024, BF16),
    dense(8192, 1024, BF16),
    dense(1024, 4096, BF16),
    dense(256, 256, FP8),
    dense(384, 704, FP8),
    dense(8192, 512, FP8),
    dense(4096, 1024, FP8),
    dense(8192, 1024, FP8),
    dense(1024, 4096, FP8),
];

const PITCHED: [Shape; 9] = [
    pitched(1024, 1024, BF16, BLayout::Kn, [64, 0, 0]),
    pitched(2048, 512, BF16, BLayout::Kn, [0, 128, 256]),
    pitched(4096, 1024, BF16, BLayout::Kn, [64, 64, 64]),
    pitched(1024, 1024, FP8, BLayout::Nk, [0; 3]),
    pitched(4096, 512, FP8, BLayout::Nk, [0; 3]),
    pitched(4096, 1024, FP8, BLayout::Nk, [128, 0, 128]),
    pitched(2048, 700, FP8, BLayout::Nk, [128, 256, 4]),
    pitched(2048, 1024, FP8, BLayout::Kn, [128, 128, 0]),
    pitched(1024, 2048, FP8, BLayout::Nk, [0; 3]),
];

fn mix(mut v: u32) -> u32 {
    v = v.wrapping_add(0x9e37_79b9);
    v ^= v >> 16;
    v = v.wrapping_mul(0x7feb_352d);
    v ^= v >> 15;
    v = v.wrapping_mul(0x846c_a68b);
    v ^ (v >> 16)
}

/// Finite values with every fraction bit in use, so that a result depends on
/// the order of the sums.
fn values(bytes: usize, seed: u32, input: Input) -> Vec<u8> {
    let word = |i: usize| {
        let v = mix(i as u32 ^ mix(seed));
        if input.bytes() == 2 {
            let half = |v: u32| v & 0x807f | (122 + (v >> 8) % 10) << 7;
            half(v & 0xffff) | half(v >> 16) << 16
        } else {
            // Exponents 4 through 11 of 31.
            (v & 0x9f9f_9f9f) + 0x1010_1010
        }
    };
    (0..bytes.div_ceil(4))
        .flat_map(|i| word(i).to_le_bytes())
        .take(bytes)
        .collect()
}

impl Shape {
    fn pitches(self) -> [usize; 3] {
        let width = if self.layout == BLayout::Nk {
            self.k
        } else {
            self.n
        };
        [
            self.k + self.gaps[0],
            width + self.gaps[1],
            self.n + self.gaps[2],
        ]
    }

    /// Bytes of A and C with this many rows.
    fn rows_bytes(self, rows: usize) -> [usize; 2] {
        let [lda, _, ldc] = self.pitches();
        [
            ((rows - 1) * lda + self.k) * self.input.bytes() as usize,
            ((rows - 1) * ldc + self.n) * 2,
        ]
    }

    fn matrix_bytes(self) -> usize {
        let [_, ldb, _] = self.pitches();
        let rows = if self.layout == BLayout::Nk {
            self.n
        } else {
            self.k
        };
        rows * ldb * self.input.bytes() as usize
    }

    /// Two FP8 runs differ in their scales.
    fn runs(self, slots: usize) -> Vec<(u32, Input)> {
        let end = slots as u32;
        match self.input {
            Input::Bf16 => vec![(end, BF16)],
            Input::Fp8_143 { .. } => {
                let other = Input::Fp8_143 {
                    bias_a: 3,
                    bias_b: 11,
                };
                vec![(end / 2, FP8), (end, other)]
            }
        }
    }

    fn train(self, rows: usize, slots: usize, data: [Span; 4]) -> Result<CompactTrain> {
        let [a, b, c, routes] = data;
        let [a_bytes, c_bytes] = self.rows_bytes(rows * slots);
        Ok(CompactTrain::with_layout(
            self.k as u32,
            self.n as u32,
            rows as u32,
            slots as u32,
            &self.runs(slots),
            a.subspan(PAD as u64, a_bytes as u64)?,
            b.subspan(0, (EXPERTS * self.matrix_bytes()) as u64)?,
            EXPERTS as u32,
            self.matrix_bytes() as u32,
            c.subspan(PAD as u64, c_bytes as u64)?,
            routes.subspan(0, 4 * slots as u64)?,
            self.layout,
            self.pitches().map(|v| v as u32),
        )?)
    }
}

fn words(live: &[(usize, usize)]) -> Vec<u8> {
    live.iter()
        .flat_map(|&(rows, e)| (if rows == 0 { 0 } else { rows << 16 | e } as u32).to_le_bytes())
        .collect()
}

/// The same rows in twice as many slots of half the height.
fn halves(live: &[(usize, usize)]) -> Vec<(usize, usize)> {
    live.iter()
        .flat_map(|&(rows, e)| [(rows.min(SHORT), e), (rows.saturating_sub(SHORT), e)])
        .collect()
}

/// Every count from 1 through 128, the edges, full, empty and random lists.
fn row_lists() -> Vec<Vec<usize>> {
    let mut lists: Vec<Vec<usize>> = (0..TALL / SLOTS)
        .map(|i| (0..SLOTS).map(|s| 1 + i * SLOTS + s).collect())
        .collect();
    lists.extend([
        vec![1, 63, 64, 65, 127, 128, 0, 100],
        vec![TALL; SLOTS],
        vec![0; SLOTS],
        vec![128, 1, 0, 0, 0, 0, 0, 0],
        vec![0, 65, 0, 0, 0, 0, 0, 127],
    ]);
    for i in 0..4 {
        lists.push(
            (0..SLOTS)
                .map(|s| mix((100 * i + s) as u32) as usize % (TALL + 1))
                .collect(),
        );
    }
    lists
}

/// Live slots of a 64-slot list.
fn tail_lists() -> Vec<(String, Vec<usize>)> {
    let pick = |f: &dyn Fn(usize) -> bool| (0..LIST).filter(|&s| f(s)).collect::<Vec<_>>();
    let mut lists: Vec<_> = [0, 1, 2, 31, 32, 33, 58, 59, 60, 61, 62, 63, 64]
        .map(|n| (format!("first-{n}"), pick(&|s| s < n)))
        .into();
    lists.extend([
        ("last".into(), pick(&|s| s == LIST - 1)),
        ("scattered".into(), pick(&|s| [0, 5, 40].contains(&s))),
        ("second".into(), pick(&|s| s == 1)),
        ("every-third".into(), pick(&|s| s % 3 == 0)),
        ("random".into(), pick(&|s| mix(s as u32) & 3 == 0)),
    ]);
    lists
}

pub fn offline() -> Result<()> {
    use g2cf_exec::arena::Arena;
    let base = 0x1001_6000_0000_0000;
    for shape in DENSE.into_iter().chain(PITCHED) {
        let [a, b, c, routes] = [0, 1, 2, 3].map(|i| base + (i << 28));
        let span = |at| Arena::hbm(at, 256 << 20).map(|v| v.backing());
        let data = [span(a)?, span(b)?, span(c)?, span(routes)?];
        for (rows, slots) in [(TALL, SLOTS), (SHORT, 2 * SLOTS)] {
            let train = shape.train(rows, slots, data)?;
            if train.slots() as usize != slots || train.rows() as usize != rows {
                return Err(format!("{shape:?}: unexpected train").into());
            }
        }
    }
    let mut seen = [false; TALL + 1];
    for list in row_lists() {
        for &rows in &list {
            seen[rows] = true;
        }
        let live: Vec<_> = list.iter().map(|&r| (r, 0)).collect();
        let short = halves(&live);
        if short.iter().map(|s| s.0).sum::<usize>() != list.iter().sum::<usize>() {
            return Err("the short list loses rows".into());
        }
    }
    if seen.contains(&false) {
        return Err("a row count is missing".into());
    }
    let plan = copy_plan();
    plan.authenticate(Kernel::binary(&plan.emit()?)?)?;
    println!("PASS offline plans");
    Ok(())
}

/// Check the image and the SCAL override without opening the device.
pub fn preflight(pitched: bool) -> Result<()> {
    if pitched {
        dag_sram_b_preflight()?;
    } else {
        dag_report_preflight()?;
    }
    println!("PASS preflight");
    Ok(())
}

/// `(x ^ 0) + 0` on 64 words per row.
fn copy_plan() -> Plan {
    Plan {
        kernel: Pointwise::U32XorAdd,
        unroll: 1,
    }
}

fn same(got: &[u8], want: &[u8], label: &str) -> Result<()> {
    if got == want {
        return Ok(());
    }
    let bad = got.iter().zip(want).filter(|(a, b)| a != b).count();
    let at = got.iter().zip(want).position(|(a, b)| a != b);
    Err(format!("{label}: {bad} bytes differ, first {at:?}").into())
}

struct Fixture<'a> {
    kernel: &'a Authenticated<'a>,
    code: StagedKernel,
    a: ResidentBuffer,
    b: ResidentBuffer,
    sram: Option<ResidentBuffer>,
    c: [ResidentBuffer; 2],
    routes: ResidentBuffer,
    /// Route words for the TPC program to publish.
    next: ResidentBuffer,
}

const WORDS: usize = 4 * 2 * LIST;

impl<'a> Fixture<'a> {
    fn new(s: &mut DagSession, kernel: &'a Authenticated<'a>, pitched: bool) -> Result<Self> {
        let mut hbm = |mib: u64| s.alloc_hbm_aligned(mib << 20, PAD as u64);
        Ok(Self {
            a: hbm(40)?,
            b: hbm(64)?,
            c: [hbm(24)?, hbm(24)?],
            next: hbm(1)?,
            kernel,
            code: s.stage_kernel(kernel)?,
            sram: if pitched {
                Some(s.alloc_sram_aligned(16 << 20, PAD as u64)?)
            } else {
                None
            },
            routes: s.alloc_compact_routes((2 * WORDS).max(4 * LAYERS * LAYER_WORDS) as u64)?,
        })
    }

    /// Train `index` has its own routes and output.
    fn train(
        &self,
        shape: Shape,
        rows: usize,
        slots: usize,
        index: usize,
        b: ResidentBuffer,
    ) -> Result<Node> {
        let routes = self
            .routes
            .subspan((index * WORDS / 2) as u64, WORDS as u64 / 2)?;
        let data = [self.a.span(), b.span(), self.c[index].span(), routes];
        Ok(Node {
            op: Operation::CompactMme(shape.train(rows, slots, data)?),
            after: vec![],
        })
    }

    fn route(&self, s: &mut DagSession, index: usize, live: &[(usize, usize)]) -> Result<()> {
        s.upload_range(self.routes, (index * WORDS / 2) as u64, &words(live))
    }

    fn load(&self, s: &mut DagSession, shape: Shape, rows: usize) -> Result<()> {
        let bytes = PAD + shape.rows_bytes(rows)[0];
        s.upload_range(self.a, 0, &values(bytes, 1, shape.input))?;
        let b = values(EXPERTS * shape.matrix_bytes(), 2, shape.input);
        if let Some(sram) = self.sram.filter(|v| v.span().bytes() >= b.len() as u64) {
            s.upload_range(sram, 0, &b)?;
        }
        s.upload_range(self.b, 0, &b)
    }

    /// Copy the next route words over the live ones.
    fn publish(&self, b: &DagBinder<'_>) -> Result<Node> {
        let tensors = [self.next, self.routes]
            .iter()
            .map(|v| Ok(Tensor::dense(v.subspan(0, WORDS as u64)?, &[64, 2])?))
            .collect::<Result<Vec<_>>>()?;
        let space = IndexSpace {
            base: [0; 5],
            grid: [1, 2, 1, 1, 1],
            box_size: [1; 5],
            first_tpc: 0,
        };
        Ok(Node {
            op: Operation::Tpc(b.tpc_launch(
                self.code,
                self.kernel,
                &tensors,
                &[0, 0],
                space,
                Cache::Prefetch,
            )?),
            after: vec![],
        })
    }
}

/// Run once and compare the counters of both MME cores with the route list.
fn run_counted(s: &mut DagSession, p: &PreparedDag, want: [usize; 2], label: &str) -> Result<()> {
    let before = s.mme_counters()?.ok_or("no Compact MME pair")?;
    let r = s.run(p)?;
    let after = s.mme_counters()?.ok_or("no Compact MME pair")?;
    let want = want.map(|v| v as u32);
    for (x, y) in before.iter().zip(&after) {
        let got = [
            y.patched_count.wrapping_sub(x.patched_count),
            y.skipped_count.wrapping_sub(x.skipped_count),
        ];
        if got != want || y.passthrough_count != x.passthrough_count || y.fault_code != 0 {
            return Err(format!(
                "{label}: ARC {} counted {got:?}, expected {want:?}, fault {}",
                y.arc_num, y.fault_code
            )
            .into());
        }
    }
    if [r.mme_patched, r.mme_skipped] != want || r.compute_increments != p.increments() {
        return Err(format!("{label}: unexpected completion {r:?}").into());
    }
    Ok(())
}

/// One prepared pair of programs per shape. Only the route words change.
fn check_rows(s: &mut DagSession, f: &Fixture<'_>, shape: Shape) -> Result<()> {
    f.load(s, shape, SLOTS * TALL)?;
    let c_bytes = shape.rows_bytes(SLOTS * TALL)[1];
    let size = c_bytes + 2 * PAD;
    let banks = [
        Some(f.b),
        f.sram
            .filter(|v| v.span().bytes() >= (EXPERTS * shape.matrix_bytes()) as u64),
    ];
    for (bank, b) in banks.into_iter().enumerate() {
        let Some(b) = b else { continue };
        let tall = s.prepare(|_| Ok(vec![f.train(shape, TALL, SLOTS, 0, b)?]))?;
        let short = s.prepare(|_| Ok(vec![f.train(shape, SHORT, 2 * SLOTS, 1, b)?]))?;
        let mut stored = 0;
        for (i, list) in row_lists().iter().enumerate() {
            let label = format!("{shape:?} bank={bank} rows={list:?}");
            let live: Vec<_> = list
                .iter()
                .enumerate()
                .map(|(s, &r)| (r, (i + s) % EXPERTS))
                .collect();
            let split = halves(&live);
            f.route(s, 0, &live)?;
            f.route(s, 1, &split)?;
            let canary: Vec<u8> = (0..size.div_ceil(4))
                .flat_map(|v| mix(v as u32 ^ mix(i as u32 + 9)).to_le_bytes())
                .take(size)
                .collect();
            for c in f.c {
                s.upload_range(c, 0, &canary)?;
            }
            for (program, live) in [(&tall, &live), (&short, &split)] {
                let active = live.iter().filter(|v| v.0 != 0).count();
                run_counted(s, program, [active, live.len() - active], &label)?;
            }
            let [got, want] = [
                s.download_range(f.c[0], 0, size as u64)?,
                s.download_range(f.c[1], 0, size as u64)?,
            ];
            // Rows past the count, gaps between rows and both guards.
            let mut kept = canary.clone();
            let row = 2 * shape.pitches()[2];
            for (slot, &(rows, _)) in live.iter().enumerate() {
                for r in 0..rows {
                    let at = PAD + (slot * TALL + r) * row;
                    let at = at..at + 2 * shape.n;
                    if got[at.clone()] == canary[at.clone()] {
                        return Err(format!("{label}: slot {slot} row {r} not stored").into());
                    }
                    kept[at.clone()].copy_from_slice(&got[at]);
                    stored += 2 * shape.n;
                }
            }
            same(&got, &kept, &format!("{label} untouched"))?;
            same(&got, &want, &label)?;
        }
        s.verify_program(&tall)?;
        s.release(tall)?;
        s.release(short)?;
        println!(
            "CHECK {}x{} {} {:?} pitches={:?} {} lists={} stored={stored}",
            shape.k,
            shape.n,
            if shape.input.bytes() == 2 {
                "BF16"
            } else {
                "FP8"
            },
            shape.layout,
            shape.pitches(),
            ["HBM", "SRAM"][bank],
            row_lists().len()
        );
    }
    Ok(())
}

const GRAPHS: [&str; 7] = [
    "nodes",
    "pipelined",
    "short",
    "routed",
    "mixed",
    "tiled-mixed",
    "reused",
];

fn prepare(
    s: &mut DagSession,
    graph: &str,
    bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
) -> Result<PreparedDag> {
    match graph {
        "nodes" => s.prepare(bind),
        "pipelined" => s.prepare_pipelined(bind),
        "short" => s.prepare_pipelined_short(bind),
        "routed" => s.prepare_routed_pipeline(bind),
        "mixed" => s.prepare_mixed_pipeline(bind),
        "tiled-mixed" => s.prepare_tiled_mixed_pipeline(bind),
        _ => s.prepare_reused_contexts(bind),
    }
}

/// Two 64-slot lists with every combination of empty tails, without and with
/// a TPC program that writes the words in the same graph.
fn check_tails(s: &mut DagSession, f: &Fixture<'_>) -> Result<()> {
    let shape = dense(256, 256, FP8);
    const ROWS: usize = 8;
    f.load(s, shape, LIST * ROWS)?;
    let size = shape.rows_bytes(LIST * ROWS)[1] + 2 * PAD;
    let policy = CompactSetupPolicy::default();
    let mut graphs = vec![];
    for early in [false, true] {
        s.set_compact_setup_policy(CompactSetupPolicy {
            end_trains_early: early,
            // Also in programs where the default policy leaves it out.
            end_fused_trains_early: early,
            ..policy
        })?;
        for name in GRAPHS {
            for producer in [false, true] {
                let p = prepare(s, name, |b| {
                    let mut nodes = vec![];
                    if producer {
                        nodes.push(f.publish(b)?);
                    }
                    for i in 0..2 {
                        let mut node = f.train(shape, ROWS, LIST, i, f.b)?;
                        node.after = (0..nodes.len()).collect();
                        nodes.push(node);
                    }
                    Ok(nodes)
                });
                match p {
                    Ok(p) => {
                        graphs.push((format!("{name} producer={producer}"), early, producer, p))
                    }
                    Err(e) => println!("SKIP {name} producer={producer}: {e}"),
                }
            }
        }
    }
    s.set_compact_setup_policy(policy)?;
    let lists = tail_lists();
    let canary = vec![0xa5; size];
    for (i, (name, live)) in lists.iter().enumerate() {
        // The second list has another tail.
        let (other, second) = &lists[(3 * i + 5) % lists.len()];
        let live = [live, second].map(|live| {
            (0..LIST)
                .map(|slot| {
                    let v = mix((slot + 64 * i) as u32) as usize;
                    let rows = if live.contains(&slot) {
                        1 + v % ROWS
                    } else {
                        0
                    };
                    (rows, (v >> 8) % EXPERTS)
                })
                .collect::<Vec<_>>()
        });
        let list: Vec<u8> = live.iter().flat_map(|v| words(v)).collect();
        let active: usize = live.iter().flatten().filter(|v| v.0 != 0).count();
        let mut want: Option<[Vec<u8>; 2]> = None;
        for (graph, early, producer, p) in &graphs {
            let label = format!("{name}+{other} {graph} early={early}");
            s.upload_range(f.next, 0, &list)?;
            // Stale words full of work, which the producer replaces.
            let stale = words(&[(ROWS, 1); 2 * LIST]);
            s.upload_range(f.routes, 0, if *producer { &stale } else { &list })?;
            for c in f.c {
                s.upload_range(c, 0, &canary)?;
            }
            run_counted(s, p, [active, 2 * LIST - active], &label)?;
            let mut got = [vec![], vec![]];
            for (v, c) in got.iter_mut().zip(f.c) {
                *v = s.download_range(c, 0, size as u64)?;
            }
            match &want {
                None => want = Some(got),
                Some(want) => {
                    for (g, w) in got.iter().zip(want) {
                        same(g, w, &label)?;
                    }
                }
            }
        }
        // The profiled and marked paths, and a sequence of two programs.
        for early in [false, true] {
            let picks: Vec<_> = graphs
                .iter()
                .filter(|g| g.1 == early && g.0.starts_with("nodes"))
                .map(|g| &g.3)
                .collect();
            for traced in [false, true] {
                for c in f.c {
                    s.upload_range(c, 0, &canary)?;
                }
                if traced {
                    s.run_sequence_traced(&picks)?;
                } else {
                    s.run_sequence_profiled(&picks)?;
                }
                for (c, w) in f.c.iter().zip(want.as_ref().ok_or("no result")?) {
                    let got = s.download_range(*c, 0, size as u64)?;
                    same(&got, w, &format!("{name} early={early} traced={traced}"))?;
                }
            }
        }
        println!(
            "CHECK {name}+{other} patched={active} graphs={}",
            graphs.len()
        );
    }
    // Retained profiles select the same flag. The image without them is done.
    let profiles = s.supports_compact_profiles();
    let [plain, early]: [Vec<_>; 2] = [false, true].map(|early| {
        graphs
            .iter()
            .filter(|g| g.1 == early && !g.2 && g.0.starts_with("nodes"))
            .map(|g| &g.3)
            .collect()
    });
    if profiles {
        s.install_compact_profiles(&[plain[0], early[0]])?;
    }
    for (name, live) in lists.iter().filter(|_| profiles) {
        let live: Vec<_> = (0..LIST)
            .map(|slot| {
                (
                    if live.contains(&slot) {
                        1 + slot % ROWS
                    } else {
                        0
                    },
                    slot % EXPERTS,
                )
            })
            .collect();
        let active = live.iter().filter(|v| v.0 != 0).count();
        f.route(s, 0, &live)?;
        f.route(s, 1, &live)?;
        let mut results = vec![];
        for p in [plain[0], early[0]] {
            for c in f.c {
                s.upload_range(c, 0, &canary)?;
            }
            run_counted(s, p, [2 * active, 2 * (LIST - active)], name)?;
            results.push(s.download_range(f.c[0], 0, size as u64)?);
        }
        same(&results[1], &results[0], &format!("{name} profiles"))?;
    }
    if profiles {
        s.evict_compact_profiles()?;
    }
    println!("CHECK profiles={profiles} lists={}", lists.len());
    for (.., p) in graphs {
        s.verify_program(&p)?;
        s.release(p)?;
    }
    Ok(())
}

/// Name, program, and the rows and matrix of each slot.
type Arm<'a> = (String, &'a PreparedDag, Vec<(usize, usize)>);

/// Whether a slot of a list has work.
type HasWork = fn(usize) -> bool;

const WARMUPS: usize = 8;
const ROUNDS: usize = 200;

/// Run the arms in rotating order and print one line per sample.
fn measure(
    s: &mut DagSession,
    f: &Fixture<'_>,
    label: &str,
    reverse: bool,
    group: &str,
    arms: &[Arm<'_>],
) -> Result<()> {
    let order = if reverse { "reverse" } else { "forward" };
    for round in 0..WARMUPS + ROUNDS {
        for pos in 0..arms.len() {
            let turn = (round + pos) % arms.len();
            let (name, program, live) = &arms[if reverse { arms.len() - 1 - turn } else { turn }];
            f.route(s, 0, live)?;
            // An untimed run enters the program and its table.
            s.run(program)?;
            let r = s.run(program)?;
            let active = live.iter().filter(|v| v.0 != 0).count() as u32;
            if [r.mme_patched, r.mme_skipped] != [active, live.len() as u32 - active] {
                return Err(format!("{group} {name}: {r:?}").into());
            }
            if round >= WARMUPS {
                println!(
                    "ROW {label},{order},{group},{name},{},{pos},{}",
                    round - WARMUPS,
                    r.submit_to_drain.as_nanos()
                );
            }
        }
    }
    Ok(())
}

fn timing(
    s: &mut DagSession,
    f: &Fixture<'_>,
    label: &str,
    reverse: bool,
    pitches: bool,
) -> Result<()> {
    s.set_mme_completion_reports(true)?;
    const TALL_SLOTS: usize = 32;
    let shapes: &[(&str, Shape)] = if pitches {
        &[(
            "nk-fp8-2048x1024",
            pitched(2048, 1024, FP8, BLayout::Nk, [0; 3]),
        )]
    } else {
        &[
            ("bf16-2048x1024", dense(2048, 1024, BF16)),
            ("bf16-1024x512", dense(1024, 512, BF16)),
            ("fp8-2048x1024", dense(2048, 1024, FP8)),
            ("fp8-4096x1024", dense(4096, 1024, FP8)),
        ]
    };
    for &(name, shape) in shapes {
        f.load(s, shape, TALL * TALL_SLOTS)?;
        let short = s.prepare(|_| Ok(vec![f.train(shape, SHORT, LIST, 0, f.b)?]))?;
        // Images before the 128-row views refuse taller pitched slots.
        let tall = match s.prepare(|_| Ok(vec![f.train(shape, TALL, TALL_SLOTS, 0, f.b)?])) {
            Ok(p) => Some(p),
            Err(e) => {
                println!("SKIP {name} 128 rows: {e}");
                None
            }
        };
        for rows in [128, 100, 64] {
            let live: Vec<_> = (0..TALL_SLOTS).map(|i| (rows, i % EXPERTS)).collect();
            let mut arms = vec![("64".to_string(), &short, halves(&live))];
            if let Some(tall) = &tall {
                arms.push(("128".into(), tall, live));
            }
            measure(s, f, label, reverse, &format!("{name}-rows{rows}"), &arms)?;
        }
        if let Some(tall) = tall {
            s.release(tall)?;
        }
        s.release(short)?;
    }
    // Lists of 64 slots with empty slots in different places.
    for (name, shape) in [
        ("tail-bf16-1024", dense(1024, 1024, BF16)),
        ("tail-fp8-256", dense(256, 256, FP8)),
    ] {
        f.load(s, shape, SHORT * LIST)?;
        let policy = CompactSetupPolicy::default();
        let mut programs = vec![];
        for early in [false, true] {
            s.set_compact_setup_policy(CompactSetupPolicy {
                end_trains_early: early,
                ..policy
            })?;
            programs.push(s.prepare(|_| Ok(vec![f.train(shape, SHORT, LIST, 0, f.b)?]))?);
        }
        s.set_compact_setup_policy(policy)?;
        // The last two lists keep work up to the end, so nothing is saved.
        let lists: [(&str, HasWork); 6] = [
            ("live0", |_| false),
            ("live1", |i| i < 1),
            ("live32", |i| i < LIST / 2),
            ("live64", |_| true),
            ("every-second", |i| i % 2 == 0),
            ("only-last", |i| i == LIST - 1),
        ];
        for (live, has_work) in lists {
            let list: Vec<_> = (0..LIST)
                .map(|i| (if has_work(i) { SHORT } else { 0 }, i % EXPERTS))
                .collect();
            let arms: Vec<_> = programs
                .iter()
                .zip(["every-slot", "early-end"])
                .map(|(p, arm)| (arm.to_string(), p, list.clone()))
                .collect();
            measure(s, f, label, reverse, &format!("{name}-{live}"), &arms)?;
        }
        for p in programs {
            s.release(p)?;
        }
    }
    Ok(())
}

/// Layers of one program in [`Mode::Steps`].
const LAYERS: usize = 4;
/// Routed lists of a layer, and tiles of its stock product.
const LISTS: usize = 6;
const STOCK_TILES: usize = 32;
const LAYER_WORDS: usize = LISTS * LIST + STOCK_TILES;
/// Rows of a slot there.
const STEP_ROWS: usize = 8;
const STEP_ROUNDS: usize = 60;

/// Work around the routed lists of a program. A layer has six routed lists: three side by
/// side and three that follow them, each with its own copy of the route words.
#[derive(Clone, Copy, PartialEq)]
enum Beside {
    /// Host route words and nothing but routed lists.
    Nothing,
    /// A TPC program writes the route words of each layer first.
    Producer,
    /// A TPC copy of its own for each list, right in front of it.
    Copies,
    /// Like `Producer`, with a stock product and a TPC copy before the lists and beside them.
    Work,
}

fn layers(b: &DagBinder<'_>, f: &Fixture<'_>, input: Input, beside: Beside) -> Result<Vec<Node>> {
    let one = |v: usize| v as u32;
    // Copy lists of route words. All of them are equal in `next`.
    let copy = |dst: Span, lists: usize| -> Result<Operation> {
        let src = f.next.subspan(0, 4 * (LIST * lists) as u64)?;
        let space = IndexSpace {
            base: [0; 5],
            grid: [1, one(lists), 1, 1, 1],
            box_size: [1; 5],
            first_tpc: 0,
        };
        let dims = [one(LIST), one(lists)];
        let tensors = [Tensor::dense(src, &dims)?, Tensor::dense(dst, &dims)?];
        let launch = b.tpc_launch(f.code, f.kernel, &tensors, &[0, 0], space, Cache::Prefetch)?;
        Ok(Operation::Tpc(launch))
    };
    let mut nodes: Vec<Node> = vec![];
    let mut done: Vec<usize> = vec![];
    // Work descriptors so far. The words of a list are at its own position.
    let mut position = 0;
    for layer in 0..LAYERS {
        let mut before = done.clone();
        if beside == Beside::Work {
            // A stock product and a small copy.
            let at = |v: ResidentBuffer, i: usize| v.span().address() + (i << 20) as u64;
            let g = Gemm::bf16(
                64 * one(STOCK_TILES),
                256,
                1024,
                Bf16Matrix::new(at(f.a, 0), 64 * STOCK_TILES as u64 * 512, 256),
                Bf16Matrix::new(at(f.b, 0), 256 * 2048, 1024),
                Bf16Matrix::new(at(f.c[1], 4 * layer), 64 * STOCK_TILES as u64 * 2048, 1024),
            )?;
            if g.tile_count() as usize != STOCK_TILES {
                return Err(format!("{} stock tiles", g.tile_count()).into());
            }
            position += STOCK_TILES;
            nodes.push(Node {
                op: Operation::Gemm(g),
                after: before,
            });
            before = vec![nodes.len() - 1];
        }
        let words = |i: usize, lists: usize| {
            let at = 4 * (position + i * LIST) as u64;
            f.routes.subspan(at, 4 * (LIST * lists) as u64)
        };
        if matches!(beside, Beside::Producer | Beside::Work) {
            nodes.push(Node {
                op: copy(words(0, LISTS)?, LISTS)?,
                after: before,
            });
            before = vec![nodes.len() - 1];
        }
        if beside == Beside::Work {
            let dst = f.c[1].subspan((16 << 20) + 4096 * layer as u64, 256)?;
            nodes.push(Node {
                op: copy(dst, 1)?,
                after: before.clone(),
            });
        }
        let mut trains = vec![];
        for i in 0..LISTS {
            let shape = dense(if i < LISTS / 2 { 2304 } else { 1152 }, 768, input);
            let mut after = if i < LISTS / 2 {
                before.clone()
            } else {
                trains[..LISTS / 2].to_vec()
            };
            if beside == Beside::Copies {
                nodes.push(Node {
                    op: copy(words(i, 1)?, 1)?,
                    after: before.clone(),
                });
                after.push(nodes.len() - 1);
            }
            let [a_bytes, c_bytes] = shape.rows_bytes(STEP_ROWS * LIST);
            let at = (LISTS * layer + i) as u64 * c_bytes as u64;
            let train = CompactTrain::with_layout(
                one(shape.k),
                one(shape.n),
                one(STEP_ROWS),
                one(LIST),
                &[(one(LIST), input)],
                f.a.subspan(PAD as u64, a_bytes as u64)?,
                f.b.subspan(0, (EXPERTS * shape.matrix_bytes()) as u64)?,
                one(EXPERTS),
                one(shape.matrix_bytes()),
                f.c[0].subspan(at, c_bytes as u64)?,
                words(i, 1)?,
                shape.layout,
                shape.pitches().map(one),
            )?;
            nodes.push(Node {
                op: Operation::CompactMme(train),
                after,
            });
            trains.push(nodes.len() - 1);
        }
        done = trains[LISTS / 2..].to_vec();
        position += LISTS * LIST;
    }
    Ok(nodes)
}

/// Name of an arm, `end_trains_early` and `end_fused_trains_early`.
const STEP_ARMS: [(&str, bool, bool); 3] = [
    ("every-slot", false, false),
    ("early-end", true, true),
    ("default", true, false),
];

/// Whole programs of [`layers`] with every slot completed, with the early
/// end, and as the default policy chooses, for lists whose live slots stand
/// first.
fn steps(s: &mut DagSession, f: &Fixture<'_>, label: &str, reverse: bool) -> Result<()> {
    let order = if reverse { "reverse" } else { "forward" };
    let policy = CompactSetupPolicy::default();
    for (name, input) in [("fp8", FP8), ("bf16", BF16)] {
        f.load(s, dense(2304, 768, input), STEP_ROWS * LIST)?;
        for (kind, beside) in [
            ("lists", Beside::Nothing),
            ("producer", Beside::Producer),
            ("work", Beside::Work),
            ("copies", Beside::Copies),
        ] {
            let mut programs = vec![];
            for (_, early, fused) in STEP_ARMS {
                s.set_compact_setup_policy(CompactSetupPolicy {
                    end_trains_early: early,
                    end_fused_trains_early: fused,
                    ..policy
                })?;
                programs.push(s.prepare_tiled_mixed_pipeline(|b| layers(b, f, input, beside))?);
            }
            s.set_compact_setup_policy(policy)?;
            for live in [64, 60, 56, 48, 40, 32, 16, 4, 0] {
                let list: Vec<_> = (0..LIST)
                    .map(|i| {
                        let rows = 1 + mix(i as u32) as usize % 2;
                        (if i < live { rows } else { 0 }, i % EXPERTS)
                    })
                    .collect();
                s.upload_range(f.next, 0, &words(&list).repeat(LISTS))?;
                if beside == Beside::Nothing {
                    s.upload_range(f.routes, 0, &words(&list).repeat(LISTS * LAYERS))?;
                }
                let mut want: Option<Vec<u8>> = None;
                for round in 0..WARMUPS + STEP_ROUNDS {
                    for pos in 0..STEP_ARMS.len() {
                        let turn = (round + pos) % STEP_ARMS.len();
                        let arm = if reverse {
                            STEP_ARMS.len() - 1 - turn
                        } else {
                            turn
                        };
                        s.run(&programs[arm])?;
                        let r = s.run(&programs[arm])?;
                        let slots = [live, LIST - live].map(|v| (LISTS * LAYERS * v) as u32);
                        if [r.mme_patched, r.mme_skipped] != slots {
                            return Err(format!("{name} {kind} {live}: {r:?}").into());
                        }
                        if round >= WARMUPS {
                            println!(
                                "ROW {label},{order},step-{name}-{kind}-live{live},{},{},{pos},{}",
                                STEP_ARMS[arm].0,
                                round - WARMUPS,
                                r.submit_to_drain.as_nanos()
                            );
                        } else if round < 2 {
                            let got = s.download_range(f.c[0], 0, 20 << 20)?;
                            match &want {
                                None => want = Some(got),
                                Some(want) => same(&got, want, &format!("{name} {kind} {live}"))?,
                            }
                        }
                    }
                }
            }
            for p in programs {
                s.release(p)?;
            }
        }
    }
    Ok(())
}

pub fn run(pitches: bool, mode: Mode<'_>) -> Result<()> {
    offline()?;
    preflight(pitches)?;
    let plan = copy_plan();
    let text = plan.emit()?;
    let kernel = plan.authenticate(Kernel::binary(&text)?)?;
    let config = DagConfig {
        hbm_bytes: 192 << 20,
        shared_bytes: 16 << 20,
    };
    let mut s = if pitches {
        DagSession::open_compact_mme_sram_b(config)?
    } else {
        DagSession::open_compact_mme_reports(config)?
    };
    let result = Fixture::new(&mut s, &kernel, pitches).and_then(|f| match mode {
        Mode::Rows => {
            let shapes: &[Shape] = if pitches { &PITCHED } else { &DENSE };
            shapes.iter().try_for_each(|&v| check_rows(&mut s, &f, v))
        }
        Mode::Tails => check_tails(&mut s, &f),
        Mode::Time(label, reverse) => timing(&mut s, &f, label, reverse, pitches),
        Mode::Steps(label, reverse) => {
            s.set_mme_completion_reports(true)?;
            steps(&mut s, &f, label, reverse)
        }
    });
    s.close()?;
    result?;
    println!("PASS");
    Ok(())
}
