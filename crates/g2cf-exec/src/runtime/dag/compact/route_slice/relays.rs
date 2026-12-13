// SPDX-License-Identifier: MIT OR Apache-2.0
//! Dependent SRAM arithmetic alternating with a fork and join.
use super::*;
use crate::tpc::BF16_ADD;

const STAGES: usize = 11;
const SIZE: usize = 8 * 512;
const SMALL: usize = SIZE * 2;
const BIG: usize = SMALL * 4;
const PITCH: usize = BIG + 2 * GUARD;
const FIELDS: usize = 9;
const ORIGIN: usize = GUARD + 28 * 4;

struct Fixture<'a> {
    fusion: bool,
    independent: bool,
    writer: Writer<'a>,
    add: (StagedKernel, &'a Authenticated<'a>),
    input: ResidentBuffer,
    identity: ResidentBuffer,
    bank: ResidentBuffer,
    scratch: ResidentBuffer,
}

fn offset(i: usize, field: usize) -> usize {
    (i * FIELDS + field) * PITCH + GUARD
}

impl Fixture<'_> {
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
            let independent = self.independent && fork;
            if independent {
                // The two siblings read the first add. Run the third
                // add before its product, then the second add alongside
                // that product. Join both branches at the publisher.
                nodes[base + 2..base + 5].rotate_left(1);
                nodes[base + 3].after = vec![base + 2];
            }
            let routes = self
                .writer
                .routes
                .subspan((ORIGIN + (19 * i + 2) * 4) as u64, 64)?;
            let writer = nodes.len();
            nodes.push(Node {
                op: self.writer.publish(b, routes, i as u32)?,
                after: if independent {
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
            current = field(8)?;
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
        routes[ORIGIN..ORIGIN + 19 * STAGES * 4].fill(0);
        let mut x = values.to_vec();
        for i in 0..n {
            let words = transform_routes(&src[..16], i as u32, 15);
            let pos = ORIGIN + (19 * i + 2) * 4;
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
            return Err(format!(
                "relay stage {} field {} byte {} got {} expected {}",
                pos / PITCH / FIELDS,
                pos / PITCH % FIELDS,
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Trial {
    Relays,
    Fusion,
    Trains,
    Independent,
}

fn sweep(path: &Path, add: &Path, trial: Trial, reverse: bool) -> Result<()> {
    let fusion = matches!(trial, Trial::Fusion | Trial::Independent);
    let paired = trial != Trial::Relays;
    let raw = fs::read(path)?;
    let kernel = SPEC.authenticate_u32_slice(Kernel::binary(&raw)?, SLICE)?;
    let add = fs::read(add)?;
    let auth = BF16_ADD.authenticate(Kernel::binary(&add)?)?;
    let mut s = DagSession::open_compact_mme(DagConfig {
        hbm_bytes: 64 << 20,
        shared_bytes: 12 << 20,
    })?;
    let writer = Writer {
        kernel: &kernel,
        code: s.stage_kernel(&kernel)?,
        source: s.alloc_hbm(256)?,
        routes: s.alloc_compact_routes(BYTES as u64)?,
    };
    let add = (s.stage_kernel(&auth)?, &auth);
    let free = s.free_command_pages();
    check_offsets(&mut s, &writer)?;
    let mut initial = vec![POISON; BYTES];
    initial[ORIGIN..ORIGIN + 19 * STAGES * 4].fill(0);
    s.upload(writer.routes, &initial)?;
    let f = Fixture {
        fusion,
        independent: trial == Trial::Independent,
        writer,
        add,
        input: s.alloc_sram(SMALL as u64)?,
        identity: s.alloc_hbm(512 * 512 * 2)?,
        bank: s.alloc_hbm(16 * SHAPE.matrix_bytes() as u64)?,
        scratch: s.alloc_sram((STAGES * FIELDS * PITCH) as u64)?,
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
    for n in [1, 4, STAGES] {
        let bind = |b: &DagBinder<'_>| f.bind(b, n);
        let programs = match trial {
            Trial::Relays => [s.prepare_windowed(bind)?, s.prepare_paired_relays(bind)?],
            Trial::Fusion => [s.prepare_windowed(bind)?, s.prepare_fused(bind)?],
            Trial::Trains => [s.prepare_fused(bind)?, s.prepare_tpc_trains(bind)?],
            Trial::Independent => [s.prepare_tpc_trains(bind)?, s.prepare_independent(bind)?],
        };
        if trial == Trial::Independent {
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
                let short = if fusion { n.div_ceil(2) } else { 0 };
                samples[arm].execute(&mut s, &programs[arm], n, short, step)?;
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
            let label = if f.independent {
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
        n: usize,
        short: usize,
        step: u32,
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
            let count = n * (5 * 2 + 5 * 24) - (short * 2 + saved) * 24 - 2 * p.fused_chains();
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
        if r.sobs[..2] != p.counters()
            || (r.mme_patched, r.mme_skipped, r.mme_passthrough) != (16 * n as u32, 0, 3 * n as u32)
            || !(p.increments()..=p.increments() + 1).contains(&r.compute_increments)
            || s.completions()
                != [
                    before[0] + u64::from(r.compute_increments),
                    before[1] + tx,
                    before[2] + 2 * tx,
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
