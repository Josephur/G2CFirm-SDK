// SPDX-License-Identifier: MIT OR Apache-2.0
//! Dependent SRAM arithmetic alternating with a fork and join.
use super::*;
use crate::{
    runtime::dag::fusion::{
        Matchup,
        branches::{BranchStage, shifted_bank},
    },
    tpc::BF16_ADD,
};
mod fast_sync;

const STAGES: usize = 11;
const SIZE: usize = 8 * 512;
const SMALL: usize = SIZE * 2;
const BIG: usize = SMALL * 4;
const PITCH: usize = BIG + 2 * GUARD;
const FIELDS: usize = 9;
const MAX_READERS: usize = 8;
const ORIGIN: usize = GUARD + 28 * 4;

struct Fixture<'a> {
    fusion: bool,
    independent: bool,
    planned: bool,
    shifted: Option<ResidentBuffer>,
    readers: usize,
    writer: Writer<'a>,
    add: (StagedKernel, &'a Authenticated<'a>),
    input: ResidentBuffer,
    identity: ResidentBuffer,
    bank: ResidentBuffer,
    scratch: ResidentBuffer,
}

fn offset(i: usize, field: usize) -> usize {
    let slot = if field < FIELDS {
        i * FIELDS + field
    } else {
        // Keep the standard layout and append guarded branch outputs.
        STAGES * FIELDS + (MAX_READERS - 1) * i + (field - FIELDS)
    };
    slot * PITCH + GUARD
}

impl Fixture<'_> {
    fn stride(&self) -> usize {
        // Stock prefix, sixteen routed products and one readout.
        if self.shifted.is_some() {
            20 + self.readers
        } else {
            19
        }
    }

    fn publication(&self, i: usize) -> usize {
        ORIGIN + (self.stride() * (i + 1) - 17) * 4
    }

    fn bind(&self, b: &DagBinder<'_>, n: usize) -> Result<Vec<Node>> {
        let mut nodes = Vec::new();
        let mut current = self.input.span();
        for i in 0..n {
            let field = |f| self.scratch.subspan(offset(i, f) as u64, SMALL as u64);
            let base = nodes.len();
            let product = |src: Span, dst: Span| -> Result<Operation> {
                Ok(Operation::Gemm(Gemm::contiguous(
                    8,
                    512,
                    512,
                    Input::Bf16,
                    src.address(),
                    self.identity.address(),
                    dst.address(),
                )?))
            };
            let add = |from, to, integer: i32| -> Result<Operation> {
                let bias = u16::from_le_bytes(bf16_exact_i32(integer));
                let tensors = [
                    Tensor::dense(field(from)?, &[128, 32])?,
                    Tensor::dense(field(to)?, &[128, 32])?,
                ];
                Ok(Operation::Tpc(b.tpc_launch(
                    self.add.0,
                    self.add.1,
                    &tensors,
                    &[u32::from(bias)],
                    IndexSpace {
                        grid: [1, 32, 1, 1, 1],
                        box_size: [1, 2, 1, 1, 1],
                        ..POINT
                    },
                    Cache::Prefetch,
                )?))
            };
            // Even stages form a chain. Odd stages fan out after the first
            // add and join both producers at the following stock product.
            let fork = i % 2 == 1;
            let short = self.fusion && !fork;
            let mut after: Vec<_> = base.checked_sub(1).into_iter().collect();
            if short && base != 0 {
                // Exercise both MME and TPC incoming gates. The previous
                // stage ends in a product, four nodes after its publisher.
                after.push(base - 5);
            }
            let independent = self.independent && fork;
            if let Some(other) = self.shifted {
                let wide = |f| self.scratch.subspan(offset(i, f) as u64, 2 * SMALL as u64);
                BranchStage {
                    input: current,
                    constant: self.input.span(),
                    outputs: [
                        field(0)?,
                        field(1)?,
                        wide(2)?,
                        wide(3)?,
                        wide(4)?,
                        wide(FIELDS)?,
                        field(FIELDS + 1)?,
                    ],
                    banks: [self.identity, other],
                    add: self.add,
                }
                .append(b, &mut nodes, after, true)?;
                // Leave the control-only sibling first in caller order.
                // Every complete reader and this sibling wait on the join.
                nodes[base + 5..base + 8].rotate_right(1);
                if self.readers == 2 {
                    nodes.pop();
                }
                for j in 3..self.readers {
                    let bank = if j % 2 == 0 { other } else { self.identity };
                    nodes.push(Node {
                        op: Operation::Gemm(Gemm::contiguous(
                            16,
                            512,
                            512,
                            Input::Bf16,
                            wide(3)?.address(),
                            bank.address(),
                            wide(FIELDS + j - 1)?.address(),
                        )?),
                        after: vec![base + 4],
                    });
                }
            } else {
                nodes.push(Node {
                    op: product(current, field(0)?)?,
                    after,
                });
                if short {
                    nodes.push(Node {
                        op: add(0, 3, 6)?,
                        after: vec![base],
                    });
                } else {
                    let from = if fork { 1 } else { 2 };
                    nodes.extend([
                        Node {
                            op: add(0, 1, 1)?,
                            after: vec![base],
                        },
                        Node {
                            op: add(1, 2, 2)?,
                            after: vec![base + 1],
                        },
                        Node {
                            op: add(from, 3, 3)?,
                            after: vec![base + from],
                        },
                    ]);
                }
                nodes.push(Node {
                    op: product(field(3)?, field(4)?)?,
                    after: if fork {
                        vec![base + 2, base + 3]
                    } else {
                        vec![nodes.len() - 1]
                    },
                });
                if independent {
                    // The two siblings read the first add. Run the third
                    // add before its product, then the second add alongside
                    // that product. Join both branches at the publisher.
                    nodes[base + 2..base + 5].rotate_left(1);
                    nodes[base + 3].after = vec![base + 2];
                }
            }
            let routes = self.writer.routes.subspan(self.publication(i) as u64, 64)?;
            let writer = nodes.len();
            nodes.push(Node {
                op: self.writer.publish(b, routes, i as u32)?,
                after: if self.shifted.is_some() {
                    (writer - self.readers..writer).collect()
                } else if independent {
                    vec![writer - 2, writer - 1]
                } else {
                    vec![writer - 1]
                },
            });
            for j in 0..2 {
                if j == 1 {
                    nodes.push(Node {
                        op: add(5, 6, 1)?,
                        after: vec![writer + 1],
                    });
                }
                let train = b.compact_train(
                    512,
                    2048,
                    1,
                    8,
                    &[(8, Input::Bf16)],
                    field(4 + 2 * j)?,
                    self.bank.span(),
                    16,
                    SHAPE.matrix_bytes() as u32,
                    self.scratch
                        .subspan(offset(i, 5 + 2 * j) as u64, BIG as u64)?,
                    routes.subspan(j as u64 * 32, 32)?,
                )?;
                nodes.push(Node {
                    op: Operation::CompactMme(train),
                    after: if j == 0 {
                        vec![writer]
                    } else {
                        vec![writer, writer + 2]
                    },
                });
            }
            nodes.push(Node {
                op: product(field(7)?, field(8)?)?,
                after: vec![nodes.len() - 1],
            });
            if self.planned && base != 0 {
                // The previous stock readout and the new input projection
                // both consume the last routed output. Join both branches
                // at this publisher. Interleave the readout with the chain
                // or the add list, preserving all indices in the bindings.
                let readout = base - 1;
                let position = base + usize::from(fork);
                nodes[base].after[0] = base - 2;
                nodes[readout..=position].rotate_left(1);
                for node in &mut nodes[readout..] {
                    for dep in &mut node.after {
                        if *dep == readout {
                            *dep = position;
                        } else if (base..=position).contains(dep) {
                            *dep -= 1;
                        }
                    }
                }
                nodes[writer].after.push(position);
            }
            current = field(if self.planned { 7 } else { 8 })?;
        }
        Ok(nodes)
    }

    fn check(
        &self,
        s: &mut DagSession,
        n: usize,
        src: &[G2cfMmeCompactSlot],
        values: &[i32],
    ) -> Result<()> {
        let mut expected = vec![POISON; self.scratch.bytes() as usize];
        let mut routes = vec![POISON; BYTES];
        routes[ORIGIN..ORIGIN + self.stride() * STAGES * 4].fill(0);
        let mut x = values.to_vec();
        for i in 0..n {
            let words = transform_routes(&src[..16], i as u32, 15);
            let pos = self.publication(i);
            routes[pos..pos + 64].copy_from_slice(&encode_slots(&words));
            let mut save = |f: usize, values: &[i32]| {
                for (v, dst) in values
                    .iter()
                    .zip(expected[offset(i, f)..].chunks_exact_mut(2))
                {
                    dst.copy_from_slice(&bf16_exact_i32(*v));
                }
            };
            save(0, &x);
            if self.shifted.is_some() {
                let shift = |v: &[i32]| -> Vec<_> {
                    v.chunks_exact(512)
                        .flat_map(|row| row[3..].iter().chain(&row[..3]))
                        .copied()
                        .collect()
                };
                let plus = x.iter().map(|v| v + 1).collect::<Vec<_>>();
                save(1, &plus);
                let mut both = plus.clone();
                both.extend(shift(&plus));
                save(2, &both);
                for v in &mut both {
                    *v += 2;
                }
                save(3, &both);
                save(4, &both);
                let rotated = shift(&both);
                if self.readers >= 3 {
                    save(FIELDS, &rotated);
                }
                for j in 3..self.readers {
                    save(FIELDS + j - 1, if j % 2 == 0 { &rotated } else { &both });
                }
                save(FIELDS + 1, &shift(values));
                x.copy_from_slice(&both[..SIZE]);
            } else {
                for (f, bias) in [(1, 1), (2, 3), (3, if i % 2 == 1 { 4 } else { 6 })] {
                    let y: Vec<_> = x.iter().map(|v| v + bias).collect();
                    if !self.fusion || i % 2 == 1 || f == 3 {
                        save(f, &y);
                    }
                    if f == 3 {
                        x = y;
                    }
                }
                save(4, &x);
            }
            for j in 0..2 {
                let mut output = Vec::with_capacity(4 * SIZE);
                for (row, word) in words[j * 8..j * 8 + 8].iter().enumerate() {
                    for col in 0..2048 {
                        output.push(x[row * 512 + (col + word.expert_id as usize) % 512]);
                    }
                }
                save(5 + 2 * j, &output);
                x.copy_from_slice(&output[..SIZE]);
                if j == 0 {
                    for v in &mut x {
                        *v += 1;
                    }
                    save(6, &x);
                }
            }
            save(8, &x);
        }
        if s.download(self.writer.source)? != encode_slots(src)
            || s.download(self.writer.routes)? != routes
        {
            return Err("publisher input, output or bypass zero changed".into());
        }
        let got = s.download(self.scratch)?;
        if let Some(pos) = got.iter().zip(&expected).position(|(a, b)| a != b) {
            let slot = pos / PITCH;
            let (stage, field) = match slot.checked_sub(STAGES * FIELDS) {
                Some(side) => (side / (MAX_READERS - 1), FIELDS + side % (MAX_READERS - 1)),
                None => (slot / FIELDS, slot % FIELDS),
            };
            return Err(format!(
                "relay stage {stage} field {field} byte {} got {} expected {}",
                pos % PITCH,
                got[pos],
                expected[pos]
            )
            .into());
        }
        Ok(())
    }
}

/// Compare scheduler dispatch counts while retaining all signal and relay jobs.
pub fn relay_sweep(path: &Path, add: &Path) -> Result<()> {
    sweep(path, add, Trial::Relays, false)
}

/// Compare windowed and automatically fused plans on identical joins,
/// stock chains and device-published routes in the same checked owner.
pub fn compact_fusion_sweep(path: &Path, add: &Path, reverse: bool) -> Result<()> {
    sweep(path, add, Trial::Fusion, reverse)
}

/// Compare the same three independent or dependent add WDs in separate
/// lists and a TPC train. Keep both Compact route fences in each stage.
pub fn compact_train_sweep(path: &Path, add: &Path, reverse: bool) -> Result<()> {
    sweep(path, add, Trial::Trains, reverse)
}

/// Compare paired siblings and separate lists in the same windowed
/// Compact graph, interleaved with chains, trains and routed work.
pub fn compact_independent_sweep(path: &Path, add: &Path, reverse: bool) -> Result<()> {
    sweep(path, add, Trial::Independent, reverse)
}

/// Compare adjacent vs non-adjacent matches on a mixed graph with
/// interleaved readouts, device publications and guarded G2R1 reports.
pub fn compact_planned_sweep(path: &Path, add: &Path, reverse: bool) -> Result<()> {
    sweep(path, add, Trial::Planned, reverse)
}

/// Isolate reordering when both arms already elide redundant signals.
pub fn compact_planned_sync_sweep(path: &Path, add: &Path, reverse: bool) -> Result<()> {
    sweep(path, add, Trial::PlannedSync, reverse)
}

/// Compare a complete mixed fork/join schedule to the train policy
/// and to each of the two individual scheduling optimizations.
pub fn compact_branch_sweep(path: &Path, add: &Path, reverse: bool) -> Result<()> {
    sweep(path, add, Trial::Branches, reverse)
}

/// Compare fast synchronization with both existing schedulers on the
/// same workloads, including a checked report from each ARC per window.
pub fn compact_fast_sync_sweep(path: &Path, add: &Path, reverse: bool) -> Result<()> {
    sweep(path, add, Trial::FastSync, reverse)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Trial {
    FastSync,
    PlannedSync,
    Branches,
    Relays,
    Fusion,
    Trains,
    Independent,
    Planned,
}

fn sweep(path: &Path, add: &Path, trial: Trial, reverse: bool) -> Result<()> {
    let planned = matches!(trial, Trial::Planned | Trial::PlannedSync);
    let branches = trial == Trial::Branches;
    let audited = planned || branches;
    let fusion = planned || matches!(trial, Trial::Fusion | Trial::Independent);
    let paired = trial != Trial::Relays;
    let raw = fs::read(path)?;
    let kernel = SPEC.authenticate_u32_slice(Kernel::binary(&raw)?, SLICE)?;
    let add = fs::read(add)?;
    let auth = BF16_ADD.authenticate(Kernel::binary(&add)?)?;
    let config = DagConfig {
        hbm_bytes: 64 << 20,
        shared_bytes: 12 << 20,
    };
    let mut s = if audited || trial == Trial::FastSync {
        let mut owner = DagSession::open_compact_mme_reports(config)?;
        owner.configure_reports(true, audited)?;
        owner
    } else {
        DagSession::open_compact_mme(config)?
    };
    let writer = Writer {
        kernel: &kernel,
        code: s.stage_kernel(&kernel)?,
        source: s.alloc_hbm(256)?,
        routes: s.alloc_compact_routes(BYTES as u64)?,
    };
    let add = (s.stage_kernel(&auth)?, &auth);
    let free = s.free_command_pages();
    check_offsets(&mut s, &writer)?;
    let shifted = branches.then(|| shifted_bank(&mut s)).transpose()?;
    let fields = FIELDS + (MAX_READERS - 1) * usize::from(branches);
    let mut f = Fixture {
        fusion,
        independent: trial == Trial::Independent,
        planned,
        readers: 3,
        shifted: shifted.as_ref().map(|&(bank, _)| bank),
        writer,
        add,
        input: s.alloc_sram(SMALL as u64)?,
        identity: s.alloc_hbm(512 * 512 * 2)?,
        bank: s.alloc_hbm(16 * SHAPE.matrix_bytes() as u64)?,
        scratch: s.alloc_sram((STAGES * fields * PITCH) as u64)?,
    };
    // Identity for stock products and four copies of a cyclic permutation
    // for each bank. Every result is a small, exactly representable integer.
    let bank_matrix = |id: usize| {
        let mut matrix = vec![0; SHAPE.matrix_bytes()];
        for c in 0..2048 {
            let idx = ((c + id) % 512 * 2048 + c) * 2;
            matrix[idx..idx + 2].copy_from_slice(&bf16_exact_i32(1));
        }
        matrix
    };
    for id in 0..16 {
        s.upload_range(f.bank, (id * SHAPE.matrix_bytes()) as u64, &bank_matrix(id))?;
    }
    let mut identity = vec![0; 512 * 512 * 2];
    for i in 0..512 {
        identity[1026 * i..1026 * i + 2].copy_from_slice(&bf16_exact_i32(1));
    }
    s.upload(f.identity, &identity)?;
    let pi = s.compute_pi();
    // Smoke test, one-window control and longer multi-window schedule.
    let sizes: &[usize] = if trial == Trial::FastSync {
        &[1, 4, 9, STAGES]
    } else {
        &[1, 4, STAGES]
    };
    let mut cases = Vec::new();
    for &n in sizes {
        if branches {
            for readers in 2..=MAX_READERS {
                if n > 1 && !matches!(readers, 3 | 5) {
                    continue;
                }
                for baseline in [Matchup::VsTrains, Matchup::VsFast, Matchup::VsPlanned] {
                    if n == 1 && baseline != Matchup::VsFast {
                        continue;
                    }
                    cases.push((n, readers, baseline));
                }
            }
        } else {
            cases.push((n, 3, Matchup::VsFast));
        }
    }
    for (n, readers, baseline) in cases {
        f.readers = readers;
        let mut initial = vec![POISON; BYTES];
        initial[ORIGIN..ORIGIN + f.stride() * STAGES * 4].fill(0);
        s.upload(f.writer.routes, &initial)?;
        let bind = |b: &DagBinder<'_>| f.bind(b, n);
        let programs = match trial {
            Trial::FastSync => {
                fast_sync::compare(&mut s, &mut f, &initial, n, reverse)?;
                continue;
            }
            Trial::Relays => [s.prepare_windowed(bind)?, s.prepare_paired_relays(bind)?],
            Trial::Fusion => [s.prepare_windowed(bind)?, s.prepare_fused(bind)?],
            Trial::Trains => [s.prepare_fused(bind)?, s.prepare_tpc_trains(bind)?],
            Trial::Independent => [s.prepare_tpc_trains(bind)?, s.prepare_independent(bind)?],
            Trial::Planned => [s.prepare_independent(bind)?, s.prepare_planned(bind)?],
            Trial::Branches | Trial::PlannedSync => baseline.plans(&mut s, bind)?,
        };
        if audited {
            let report = programs[1]
                .schedule_report()
                .ok_or("missing mixed planner report")?;
            let publications = report
                .groups
                .iter()
                .filter(|group| group.kind == crate::packets::dag::WorkKind::Publication)
                .count();
            let (control, chains, trains) = if branches {
                (
                    if baseline == Matchup::VsPlanned {
                        2 * n
                    } else {
                        0
                    },
                    0,
                    vec![],
                )
            } else {
                (1, n.div_ceil(2), vec![3; n / 2])
            };
            if programs[0].fused_chains() != control
                || programs[1].fused_chains() != chains
                || programs[1].tpc_train_lengths() != trains
                || branches
                    && (report
                        .groups
                        .iter()
                        .filter(|g| {
                            g.kind == crate::packets::dag::WorkKind::MatrixRun
                                && g.nodes.len() == readers
                        })
                        .count()
                        != n
                        || report.branches.len() != 2 * n
                        || report
                            .branches
                            .iter()
                            .filter(|b| b.other_input.is_some())
                            .count()
                            != n
                        || !report.order().eq((0..n).flat_map(|i| {
                            let stride = 10 + readers;
                            (0..stride).map(move |j| {
                                stride * i
                                    + match j {
                                        5 => 6,
                                        6 => 5,
                                        _ => j,
                                    }
                            })
                        })))
                || branches
                    && baseline == Matchup::VsPlanned
                    && programs[0].schedule_report().is_none_or(|old| {
                        old.branches != report.branches || !old.order().eq(report.order())
                    })
                || programs[0].compact_records() != programs[1].compact_records()
                || publications != n
                || !branches && n > 1 && programs[1].increments() >= programs[0].increments()
                || branches
                    && report
                        .groups
                        .iter()
                        .filter(|g| {
                            matches!(g.kind, crate::packets::dag::WorkKind::MatrixToTpc { .. })
                        })
                        .count()
                        != 2 * n
            {
                return Err(format!("unexpected mixed plan, stages {n} {report:?}").into());
            }
            if trial != Trial::Planned {
                println!(
                    "mixed branches={branches} arms={:?} readers={readers}",
                    baseline.labels()
                );
            }
            println!(
                "mixed stages={n} CG={:?} windows={:?} chains={:?} trains={:?} pairs={:?} fenced={publications}",
                programs.each_ref().map(PreparedDag::increments),
                programs.each_ref().map(PreparedDag::window_increments),
                programs.each_ref().map(PreparedDag::fused_chains),
                programs.each_ref().map(PreparedDag::tpc_train_lengths),
                programs.each_ref().map(PreparedDag::independent_pairs)
            );
        } else if trial == Trial::Independent {
            if programs[0].independent_pairs() != 0
                || programs[1].independent_pairs() != n / 2
                || programs.iter().any(|p| {
                    p.fused_chains() != n.div_ceil(2) || p.tpc_train_lengths() != vec![2; n / 2]
                })
                || programs[0].increments() != programs[1].increments() + 2 * (n / 2) as u32
                || programs[0].compact_records() != programs[1].compact_records()
                || programs[0].counters() != programs[1].counters()
            {
                return Err("unexpected independent policy totals".into());
            }
        } else if trial == Trial::Trains {
            // Each serial stage saves two relays, dispatches and signals.
            // A fork already shared one signal in the control.
            if programs.iter().any(|p| p.fused_chains() != 0)
                || !programs[0].tpc_train_lengths().is_empty()
                || programs[1].tpc_train_lengths() != vec![3; n]
                || programs[0].increments() != (24 * n - n / 2) as u32
                || programs[1].increments() != 18 * n as u32
                || programs[0].compact_records() != programs[1].compact_records()
            {
                return Err("unexpected train policy totals".into());
            }
        } else if fusion {
            let count = n.div_ceil(2);
            if programs[0].fused_chains() != 0
                || programs[1].fused_chains() != count
                || programs[0].increments() != programs[1].increments() + 5 * count as u32
                || programs[0].compact_records() != programs[1].compact_records()
            {
                return Err("unexpected fusion policy totals".into());
            }
        } else if programs[0].counters() != programs[1].counters()
            || programs[0].increments() <= programs[1].increments()
        {
            return Err("unexpected relay policy totals".into());
        }
        let mut samples: [Samples; 2] = Default::default();
        let trials = if n == 1 { 2 } else { 52 + u32::from(paired) };
        for step in 0..trials {
            if audited && step == 0 {
                s.configure_reports(true, true)?;
            }
            if audited && step == 4 {
                s.set_mme_completion_reports(true)?;
            }
            // Switch tables on *every* paired run, reversing which table
            // comes first in the second lease. ABBA would compare a table
            // switch with a cached replay within individual pairs.
            let first = if paired {
                usize::from(reverse)
            } else {
                step as usize % 2
            };
            for arm in [first, 1 - first] {
                let seed = if paired {
                    s.upload(f.writer.routes, &initial)?;
                    step
                } else {
                    step + arm as u32 * 8
                };
                let src = source(seed);
                let values: Vec<_> = (0..SIZE)
                    .map(|i| ((i * 7 + seed as usize) % 32) as i32 + 1)
                    .collect();
                let input: Vec<_> = values.iter().flat_map(|&v| bf16_exact_i32(v)).collect();
                s.upload(f.input, &input)?;
                s.upload(f.writer.source, &encode_slots(&src))?;
                s.upload(f.scratch, &vec![POISON; f.scratch.bytes() as usize])?;
                let expected = Expected {
                    stages: n,
                    stock: if branches { (4 + readers) * n } else { 3 * n },
                    tpcs: if branches {
                        4 * n
                    } else if fusion {
                        5 * n - 2 * n.div_ceil(2)
                    } else {
                        5 * n
                    },
                };
                samples[arm].execute(&mut s, &programs[arm], expected, step, audited)?;
                f.check(&mut s, n, &src, &values)?;
                if s.download(f.input)? != input {
                    return Err("relay input changed".into());
                }
            }
        }
        if paired && n > 1 {
            let wins = samples[1]
                .host
                .iter()
                .zip(&samples[0].host)
                .filter(|(a, b)| a < b)
                .count();
            let drains = samples[1]
                .drains
                .iter()
                .zip(&samples[0].drains)
                .filter(|(a, b)| a < b)
                .count();
            let label = if branches || trial == Trial::PlannedSync {
                "PLANNED-SYNC"
            } else if planned {
                "PLANNED"
            } else if f.independent {
                "INDEPENDENT"
            } else if fusion {
                "FUSION"
            } else {
                "TRAINS"
            };
            println!("{label} {wins}/32 host wins, {drains}/32 drain wins");
        }
        for (arm, p) in programs.into_iter().enumerate() {
            if n > 1 {
                samples[arm].report(&p, arm);
            }
            s.verify_program(&p)?;
            s.release(p)?;
        }
        if f.independent {
            println!(
                "PASS stages={n} independent={} chains={}",
                n / 2,
                n.div_ceil(2)
            );
        } else if trial == Trial::Trains {
            println!("PASS stages={n} TPC trains={n}");
        } else {
            println!("PASS stages={n} chain_fusion={fusion}");
        }
    }
    if let Some((other, expected)) = shifted {
        if s.download(other)? != expected {
            return Err("secondary bank changed".into());
        }
    }
    if paired {
        s.check_kernel_image(f.add.0, &auth.image())?;
        s.check_kernel_image(f.writer.code, &kernel.image())?;
        if s.download(f.identity)? != identity {
            return Err("identity matrix changed".into());
        }
        for id in 0..16 {
            if s.download_range(
                f.bank,
                (id * SHAPE.matrix_bytes()) as u64,
                SHAPE.matrix_bytes() as u64,
            )? != bank_matrix(id)
            {
                return Err("routed matrix changed".into());
            }
        }
    }
    let bytes = s.compute_pi().wrapping_sub(pi);
    if audited {
        s.set_mme_completion_reports(false)?;
    } else if trial == Trial::FastSync {
        s.set_mme_completion_reports(false)?;
        println!("PASS Compact fast sync CG {:?}", s.completions());
    }
    s.restore_mme_passthrough()?;
    if u64::from(bytes) < 2 * CCB
        || s.free_command_pages() != free
        || s.mme_counters()?
            .ok_or("missing MME")?
            .iter()
            .any(|c| c.mode != 0 || c.flags != 0 || c.fault_code != 0)
    {
        return Err("relay cleanup or rollover failed".into());
    }
    println!("PASS relay CCB bytes={bytes}");
    s.close()
}

struct Expected {
    stages: usize,
    stock: usize,
    tpcs: usize,
}

#[derive(Default)]
struct Samples {
    host: Vec<Duration>,
    drains: Vec<Duration>,
    ticks: Vec<u64>,
}
impl Samples {
    fn execute(
        &mut self,
        s: &mut DagSession,
        p: &PreparedDag,
        expected: Expected,
        step: u32,
        reports: bool,
    ) -> Result<()> {
        let before = s.completions();
        let traced = step >= 36;
        let r = if step == 52 {
            let capture = s.run_sequence_queues(&[p])?;
            // Each stock triple replaces two MME lists with one. Count
            // every remaining rank, including both Compact train pairs.
            let saved = p
                .tpc_train_lengths()
                .iter()
                .map(|&w| usize::from(w) - 1)
                .sum::<usize>();
            let coalesced = p.schedule_report().map_or(0, |r| {
                r.groups
                    .iter()
                    .filter(|g| g.kind == crate::packets::dag::WorkKind::MatrixRun)
                    .map(|g| g.nodes.len() - 1)
                    .sum::<usize>()
            });
            let lists = expected.stock + 2 * expected.stages - p.fused_chains() - coalesced;
            let count = 2 * lists + (expected.tpcs - saved) * 24;
            if capture.workers.len() != count {
                return Err(format!(
                    "unexpected fused queue coverage {} vs {count}",
                    capture.workers.len()
                )
                .into());
            }
            capture.profile.runs[0].report
        } else if traced {
            let run = s.run_sequence_traced(&[p])?.runs[0];
            self.ticks
                .push(run.device.ok_or("missing marker")?.span_ticks);
            run.report
        } else {
            let start = Instant::now();
            let r = s.run(p)?;
            let elapsed = start.elapsed();
            if step >= 4 {
                self.host.push(elapsed);
                self.drains.push(r.submit_to_drain);
            }
            r
        };
        let tx = u64::from(traced);
        let rx = if reports {
            p.window_increments().len() as u64
        } else {
            0
        };
        if r.sobs[..2] != p.counters()
            || (r.mme_patched, r.mme_skipped, r.mme_passthrough)
                != (16 * expected.stages as u32, 0, expected.stock as u32)
            || !(p.increments()..=p.increments() + 1).contains(&r.compute_increments)
            || s.completions()
                != [
                    before[0] + u64::from(r.compute_increments),
                    before[1] + tx,
                    before[2] + 2 * tx + rx,
                ]
        {
            return Err(format!("relay accounting {r:?}").into());
        }
        Ok(())
    }
    fn report(&mut self, p: &PreparedDag, arm: usize) {
        self.ticks.sort_unstable();
        let span = (self.ticks[7] + self.ticks[8]) as f64 / 100.;
        println!(
            "RELAY arm={arm} CG={} windows={:?} SOB={:?} p50 us host={:.3} drain={:.3} marker={span:.3}",
            p.increments(),
            p.window_increments(),
            p.counters(),
            percentiles(&mut self.host).0,
            percentiles(&mut self.drains).0
        );
    }
}
