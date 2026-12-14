// SPDX-License-Identifier: MIT OR Apache-2.0
//! Serial and independent HBM controls, serial staging and a shared barrier.
//! Inspect every destination per run. Keep the queue markers out of the
//! uninstrumented program and time the same sequence boundary in both.
use g2cf_exec::trace::Engine;
use g2cf_exec::{
    arena::Span,
    kernel::Kernel,
    packets::dag::{CompactTrain, EdmaTransfer, Node, Operation},
    runtime::dag::{DagBinder, DagConfig, DagSession, ResidentBuffer, StagedKernel},
    tpc::{Authenticated, BF16_ADD, Cache, Element, IndexSpace, Tensor},
};
use g2cf_mme_desc::{Gemm, Input};
use g2cf_proto::mme_indirect::G2cfMmeCompactSlot;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const M: u32 = 24;
const K: u32 = 2048;
const N: u32 = 2048;
const A: usize = (2 * M * K) as usize;
const B: usize = (2 * K * N) as usize;
const C: usize = (2 * M * N) as usize;
const PAD: usize = 4096;
const GUARD: u8 = 0xa5;

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Mode {
    Stock,
    Reports,
    SramB,
}

fn guarded(bytes: usize) -> Vec<u8> {
    vec![GUARD; bytes + 2 * PAD]
}
fn body(buf: ResidentBuffer) -> Result<Span> {
    Ok(buf.subspan(PAD as u64, buf.bytes() - (2 * PAD) as u64)?)
}

fn load(s: &mut DagSession, data: &[u8]) -> Result<ResidentBuffer> {
    let buf = s.alloc_hbm(data.len() as u64)?;
    s.upload(buf, data)?;
    Ok(buf)
}

fn check(s: &mut DagSession, buf: ResidentBuffer, data: &[u8], name: &str) -> Result<()> {
    let got = s.download(buf)?;
    if got != data {
        let at = got.iter().zip(data).position(|(x, y)| x != y);
        return Err(format!("{name} changed or incorrect, first differing byte {at:?}").into());
    }
    Ok(())
}

struct Data {
    mode: Mode,
    x: [ResidentBuffer; 2],
    w: [ResidentBuffer; 2],
    banks: [ResidentBuffer; 2],
    y: ResidentBuffer,
    c: [ResidentBuffer; 2],
    routes: Option<ResidentBuffer>,
}

#[path = "qualification.rs"]
mod qualification;
#[path = "residency.rs"]
pub(super) mod residency;
#[path = "staging.rs"]
pub(super) mod staging;

impl Data {
    fn new(
        s: &mut DagSession,
        mode: Mode,
        w: &[Vec<u8>; 2],
        size: u64,
        routes: Option<ResidentBuffer>,
    ) -> Result<Self> {
        Ok(Self {
            mode,
            x: [
                s.alloc_hbm((A + 2 * PAD) as u64)?,
                s.alloc_hbm((A + 2 * PAD) as u64)?,
            ],
            w: [load(s, &w[0])?, load(s, &w[1])?],
            y: s.alloc_hbm((A + 2 * PAD) as u64)?,
            banks: [s.alloc_sram(size)?, s.alloc_sram(size)?],
            c: [
                s.alloc_hbm((C + 2 * PAD) as u64)?,
                s.alloc_hbm((C + 2 * PAD) as u64)?,
            ],
            routes,
        })
    }

    fn graphs(
        &self,
        b: &DagBinder<'_>,
        code: StagedKernel,
        kernel: &Authenticated<'_>,
        arm: usize,
    ) -> Result<Vec<Node>> {
        let stage = matches!(arm, 1 | 2);
        let prefetch = |i: usize| {
            let source = if self.mode == Mode::Reports {
                self.x[i]
            } else {
                self.w[i]
            };
            let a = body(source)?;
            Ok::<_, Box<dyn std::error::Error>>(Operation::Edma(EdmaTransfer::linear(
                a,
                body(self.banks[i])?,
                a.bytes() as u32,
                Element::Bf16,
            )?))
        };
        let product = |i: usize| -> Result<Operation> {
            let a = body(if self.mode == Mode::Reports && stage {
                self.banks[i]
            } else if i == 1 && self.mode != Mode::Reports {
                self.y
            } else {
                self.x[i]
            })?;
            let w = body(if stage && self.mode != Mode::Reports {
                self.banks[i]
            } else {
                self.w[i]
            })?;
            let c = body(self.c[i])?;
            if let Some(r) = self.routes {
                Ok(Operation::CompactMme(CompactTrain::with_layout(
                    K,
                    N,
                    M,
                    1,
                    &[(1, Input::Bf16)],
                    a,
                    w,
                    1,
                    B as u32,
                    c,
                    r.subspan(4 * i as u64, 4)?,
                    g2cf_mme_desc::BLayout::Kn,
                    [K, N, N],
                )?))
            } else {
                Ok(Operation::Gemm(Gemm::contiguous(
                    M,
                    K,
                    N,
                    Input::Bf16,
                    a.address(),
                    w.address(),
                    c.address(),
                )?))
            }
        };
        let rows = M * K / 128;
        let add = b.tpc_launch(
            code,
            kernel,
            &[
                Tensor::dense(body(self.x[1])?, &[128, rows])?,
                Tensor::dense(body(self.y)?, &[128, rows])?,
            ],
            &[0x4000],
            IndexSpace {
                base: [0; 5],
                grid: [1, rows, 1, 1, 1],
                box_size: [1, rows / 24, 1, 1, 1],
                first_tpc: 0,
            },
            Cache::Prefetch,
        )?;
        let mut nodes = Vec::new();
        let mut push = |op| {
            let after = if arm < 2 && !nodes.is_empty() {
                vec![nodes.len() - 1]
            } else {
                vec![]
            };
            nodes.push(Node { op, after });
        };
        if stage {
            push(prefetch(0)?);
        }
        push(product(0)?);
        push(Operation::Tpc(add));
        if stage {
            push(prefetch(1)?);
        }
        push(product(1)?);
        b.with_data_dependencies(nodes)
    }
}

fn weights(i: usize) -> Vec<u8> {
    let mut bank = guarded(B);
    bank[PAD..PAD + B].fill(0);
    for n in 0..N as usize {
        let k = if i == 0 { n } else { K as usize - 1 - n };
        let byte = PAD + 2 * (k * N as usize + n);
        bank[byte..byte + 2].copy_from_slice(&[0x80, 0x3f]);
    }
    bank
}

fn inputs(i: usize, step: usize, add: usize, rev: bool) -> Vec<u8> {
    let mut v = guarded(A);
    for (j, out) in v[PAD..PAD + A].chunks_exact_mut(2).enumerate() {
        let col = if rev {
            K as usize - 1 - (j % K as usize)
        } else {
            j % K as usize
        };
        let x = ((col * 13 + j / K as usize * 17 + step * 7 + i * 31) % 107 + 1 + add) as f32;
        out.copy_from_slice(&x.to_le_bytes()[2..]);
    }
    v
}

pub(super) fn run(
    path: &str,
    mode: Mode,
    retained: bool,
    single: bool,
    reverse: bool,
    queues: bool,
    selective: bool,
) -> Result<()> {
    let text = std::fs::read(path)?;
    let kernel = BF16_ADD.authenticate(Kernel::binary(&text)?)?;
    let mut cfg = DagConfig::default();
    if single && mode == Mode::Stock {
        cfg.hbm_bytes += 20 << 20;
    }
    let mut s = match mode {
        Mode::Stock => DagSession::open(cfg)?,
        Mode::Reports => DagSession::open_compact_mme_reports(cfg)?,
        Mode::SramB => DagSession::open_compact_mme_sram_b(cfg)?,
    };
    s.set_selective_clear(selective)?;
    if s.selective_clear() != selective {
        return Err("unexpected SOB readback policy".into());
    }
    let code = s.stage_kernel(&kernel)?;
    let free = s.free_command_pages();
    let bank_len = if mode == Mode::Reports { A } else { B };
    let poison = guarded(bank_len);
    let w = [weights(0), weights(1)];
    let mut words = [GUARD; 128];
    let routes = if mode != Mode::Stock {
        s.set_mme_completion_reports(true)?;
        let r = s.alloc_compact_routes(128)?;
        for slot in words[..8].chunks_exact_mut(4) {
            slot.copy_from_slice(
                &G2cfMmeCompactSlot {
                    expert_id: 0,
                    m_rows: M as u16,
                }
                .to_le_bytes(),
            );
        }
        s.upload(r, &words)?;
        Some(r)
    } else {
        None
    };
    let size = poison.len() as u64;
    let d = Data::new(&mut s, mode, &w, size, routes)?;
    let programs = [
        s.prepare(|b| d.graphs(b, code, &kernel, 0))?,
        s.prepare(|b| d.graphs(b, code, &kernel, 1))?,
        s.prepare_independent(|b| d.graphs(b, code, &kernel, 2))?,
        s.prepare_independent(|b| d.graphs(b, code, &kernel, 3))?,
        s.prepare_edma_pipeline_host_clear(|b| d.graphs(b, code, &kernel, 2))?,
        s.prepare_edma_pipeline(|b| d.graphs(b, code, &kernel, 2))?,
        if mode == Mode::Stock {
            s.prepare_pipelined_short(|b| d.graphs(b, code, &kernel, 3))?
        } else {
            s.prepare_mixed_pipeline(|b| d.graphs(b, code, &kernel, 3))?
        },
    ];
    for (arm, p) in programs.iter().enumerate() {
        println!(
            "plan arm={arm} cg={} sobs={:?}+{:?} triples={}",
            p.increments(),
            p.counters(),
            p.edma_counters(),
            p.three_way_dispatches()
        );
        let (cg, sobs) = match (arm, mode) {
            (0, _) => (7, [4, 24]),
            (1, _) => (9, [4, 24]),
            (2, _) => (6, [4, 24]),
            (4..=6, Mode::Stock) => (1, [0, 0]),
            (4..=6, _) => (2, [2, 0]),
            (_, Mode::Stock) => (3, [0, 24]),
            (_, Mode::Reports) => (5, [4, 0]),
            (_, Mode::SramB) => (6, [4, 24]),
        };
        if p.counters() != sobs
            || p.increments() != cg
            || p.edma_workers()
                != match arm {
                    1 | 2 => 10,
                    4 | 5 => 5,
                    _ => 0,
                }
            || p.edma_counters()
                != match (arm, mode) {
                    (1 | 2, _) => [10, 0],
                    (5, Mode::Stock) => [0, 0],
                    (4 | 5, _) => [5, 5],
                    _ => [0, 0],
                }
            || p.three_way_dispatches() != usize::from(matches!(arm, 2 | 4 | 5))
        {
            return Err("unexpected pipeline graph".into());
        }
        s.verify_program(p)?;
    }
    if retained {
        s.install_compact_profiles(&programs.each_ref())?;
    }
    println!("retained={retained} reverse={reverse} queues={queues}");
    let mut times: [Vec<[u128; 2]>; 7] = std::array::from_fn(|_| Vec::new());
    let rounds = if single { 1 } else { 35 };
    for step in 0..rounds {
        let x = [inputs(0, step, 0, false), inputs(1, step, 0, false)];
        let y = inputs(1, step, 2, false);
        let c1 = inputs(1, step, if mode == Mode::Reports { 0 } else { 2 }, true);
        let c = [&x[0], &c1];
        // Rotate the seven conditions and reverse the whole order for
        // an independent second pass.
        for slot in 0..programs.len() {
            let arm = (step
                + if reverse {
                    programs.len() - 1 - slot
                } else {
                    slot
                })
                % programs.len();
            let p = &programs[arm];
            for (i, input) in x.iter().enumerate() {
                s.upload(d.x[i], input)?;
                s.upload(d.banks[i], &poison)?;
                s.upload(d.c[i], &guarded(C))?;
            }
            s.upload(d.y, &guarded(A))?;
            let before = s.completions();
            let profile = if queues {
                let q = s.run_sequence_queues(&[p])?;
                let mut ranks = [0u32; 3];
                for w in &q.workers {
                    *ranks
                        .get_mut(w.interval.engine as usize)
                        .ok_or("unexpected DMA worker")? += 1;
                }
                if ranks != [if arm >= 4 { 2 } else { 4 }, 24, p.edma_workers()] {
                    return Err(format!("missing queue markers, got {ranks:?}").into());
                }
                let c = &q.coverage;
                println!(
                    "QUEUE {mode:?} step={step} arm={arm} workers={} ticks={} mme={} tpc={} edma={} mt={} me={} te={} mte={} uncovered={}",
                    q.workers.len(),
                    c.span_ticks,
                    c.union_ticks(Engine::Mme),
                    c.union_ticks(Engine::Tpc),
                    c.union_ticks(Engine::Edma),
                    c.ticks[3],
                    c.ticks[5],
                    c.ticks[6],
                    c.ticks[7],
                    c.ticks[0]
                );
                q.profile
            } else {
                s.run_sequence_profiled(&[p])?
            };
            let wall = profile.wall.as_nanos();
            let r = profile.runs[0].report;
            let after = s.completions();
            let want = if routes.is_some() {
                (2, 0, 0)
            } else {
                (0, 0, 2)
            };
            let delta: [u64; 3] = std::array::from_fn(|i| after[i] - before[i]);
            if r.sobs
                != [
                    p.counters()[0],
                    p.counters()[1],
                    p.edma_counter(),
                    p.edma_counters()[1],
                    0,
                    0,
                    0,
                    0,
                ]
                || (r.mme_patched, r.mme_skipped, r.mme_passthrough) != want
                || r.compute_increments != p.increments()
                || delta
                    != [
                        u64::from(p.increments()),
                        u64::from(queues),
                        u64::from(routes.is_some()) + 2 * u64::from(queues),
                    ]
            {
                return Err(format!("unexpected {arm} progress {r:?} delta={delta:?}").into());
            }
            let drain = r.submit_to_drain.as_nanos();
            check(&mut s, d.y, &y, "TPC")?;
            for (i, output) in c.into_iter().enumerate() {
                check(&mut s, d.c[i], output, "MME")?;
                let expected = if matches!(arm, 0 | 3 | 6) {
                    &poison
                } else if mode == Mode::Reports {
                    &x[i]
                } else {
                    &w[i]
                };
                check(&mut s, d.banks[i], expected, "SRAM bank")?;
                check(&mut s, d.x[i], &x[i], "input")?;
            }
            println!(
                "PASS {mode:?} step={step} arm={arm} cg={delta:?} sobs={:?} wall_ns={wall} drain_ns={drain} exact guards",
                r.sobs
            );
            if step >= 4 {
                times[arm].push([wall, drain]);
            }
        }
    }
    if !single {
        for (arm, rows) in times.iter_mut().enumerate() {
            for metric in 0..2 {
                rows.sort_unstable_by_key(|v| v[metric]);
                println!(
                    "MEDIAN {mode:?} arm={arm} {}_ns={} n={}",
                    ["wall", "drain"][metric],
                    rows[rows.len() / 2][metric],
                    rows.len()
                );
            }
        }
    }
    for p in programs {
        s.verify_program(&p)?;
        s.release(p)?;
    }
    if single {
        qualification::bank_order(&mut s, &d, code, &kernel, &poison, &w)?;
        if mode == Mode::Stock {
            qualification::reduction(&mut s, &w)?;
        }
    }
    for (buf, weights) in d.w.into_iter().zip(w) {
        check(&mut s, buf, &weights, "HBM weights")?;
    }
    if let Some(r) = routes {
        check(&mut s, r, &words, "routes")?;
        s.restore_mme_passthrough()?;
        if s.mme_counters()?
            .ok_or("missing MME pair")?
            .iter()
            .any(|c| c.mode != 0 || c.fault_code != 0 || c.flags != 0)
        {
            return Err("MME restoration failed".into());
        }
    }
    if free != s.free_command_pages() {
        return Err("pipeline command pages leaked".into());
    }
    s.close()?;
    println!("PASS {mode:?} M={M} K={K} N={N} source, destination, guards, counters and teardown");
    Ok(())
}
