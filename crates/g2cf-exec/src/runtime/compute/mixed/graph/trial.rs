// SPDX-License-Identifier: MIT OR Apache-2.0
//! Independent integer oracle for exact BF16 dataflow, including the
//! raw feedback words, input seeds, inactive suffix and every guard.
use super::*;
use tpc::Tensor;

const SHARED: u64 = 8 << 20;
const SIDE: usize = 1024;
const ELEMENTS: usize = 3 * SIDE;
const WEIGHT: u64 = (SIDE * SIDE * 2) as u64;
const PAD: u64 = 128;
const STRIDE: u64 = 8192;
const FEEDBACK: u64 = 128;
const HEAD: u32 = 61;

#[derive(Clone, Copy, Debug)]
pub enum Trial {
    Audit,
    Stage,
    Single,
    Edges,
    Wrap,
    Bench { reverse: bool, refresh: Refresh },
    Ordered { reverse: bool },
    Legacy { reverse: bool, refresh: Refresh },
    Stress,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Work {
    Pipeline,
    Forward,
    Backward,
    Reuse,
    Stop,
}

#[derive(Clone, Copy)]
struct Arm {
    encoding: Encoding,
    refresh: Refresh,
    quota: u32,
    policy: CiPolicy,
    eos_at: usize,
}

struct Fixture {
    work: Work,
    data: Span,
    state: Span,
    initial: Vec<u8>,
    products: Vec<Gemm>,
    bindings: [TypedBinding; 2],
    order: Vec<u8>,
    scalars: Vec<u32>,
    inputs: Vec<Span>,
    outputs: [Span; 2],
    feedback: Feedback,
}

fn scalar(index: usize) -> u32 {
    (index % 3) as u32 + 1
}

fn lane(data: &mut [u8], i: usize, value: u32) {
    assert!(value <= 256);
    let v = ((value as f32).to_bits() >> 16) as u16;
    data[2 * i..2 * i + 2].copy_from_slice(&v.to_le_bytes());
}

fn seed(row: usize, slot: usize) -> u32 {
    1 + ((row * 31 + row / 19 + slot * 23) % 63) as u32
}

fn permute(matrix: usize, k: usize) -> usize {
    // Odd strides permute this power-of-two width. Exactly one nonzero
    // unit weight contributes to every output, in any accumulation order.
    let (scale, offset) = [(5, 17), (3, 31)][matrix];
    (k * scale + offset) % SIDE
}

fn read_word(data: &[u8]) -> u32 {
    u32::from_le_bytes(data[..4].try_into().unwrap())
}

impl Fixture {
    fn new(layout: Layout, work: Work, n: usize) -> Result<Self> {
        if !(1..=64).contains(&n) {
            return Err("invalid qualification length".into());
        }
        let data = layout.data();
        let mut arena = Arena::hbm(data.address(), data.bytes())?;
        let weights = arena.persistent(2 * WEIGHT, PAGE)?;
        let controls = arena.persistent((n as u64 * FEEDBACK).next_multiple_of(PAGE), PAGE)?;
        let bank = (n as u64 + 1) * STRIDE;
        let state = arena.persistent(bank * 2, PAGE)?;
        let x = state.subspan(0, bank)?;
        let y = state.subspan(bank, bank)?;
        let data = data.subspan(0, data.bytes() - arena.remaining())?;
        let mut initial = vec![POISON; data.bytes() as usize];
        initial[..weights.bytes() as usize].fill(0);
        for b in 0..2 {
            let base = b * WEIGHT as usize;
            for k in 0..SIDE {
                lane(&mut initial[base..], k * SIDE + permute(b, k), 1);
            }
        }
        let active = |s: Span, i: usize| -> Result<Span> {
            Ok(s.subspan(i as u64 * STRIDE + PAD, (ELEMENTS * 2) as u64)?)
        };
        for (slot, s) in [x, y].into_iter().enumerate() {
            let start = (active(s, 0)?.address() - data.address()) as usize;
            for i in 0..ELEMENTS {
                lane(&mut initial[start..], i, seed(i, slot));
            }
        }
        let inputs = vec![
            weights,
            controls,
            x.subspan(0, STRIDE)?,
            y.subspan(0, STRIDE)?,
        ];
        let outputs = [
            x.subspan(STRIDE, bank - STRIDE)?,
            y.subspan(STRIDE, bank - STRIDE)?,
        ];
        let reuse = work == Work::Reuse;
        let count = if reuse { 2 } else { n };
        let mut products = Vec::new();
        for i in 0..count {
            let a = if reuse {
                0
            } else {
                i + usize::from(work == Work::Backward)
            };
            let dst = if reuse { 1 } else { i + 1 };
            products.push(Gemm::contiguous(
                3,
                SIDE as u32,
                SIDE as u32,
                Input::Bf16,
                active(y, a)?.address(),
                weights.address() + (i % 2) as u64 * WEIGHT,
                active(x, dst)?.address(),
            )?);
        }
        let binding = |buf: Span, first: u64, step: u32| -> Result<TypedBinding> {
            let start = first * STRIDE + PAD;
            Ok(TypedBinding {
                tensor: Tensor::dense(buf.subspan(start, buf.bytes() - start)?, &[128, 24])?,
                step,
            })
        };
        let bindings = [
            binding(
                x,
                u64::from(reuse || work == Work::Forward),
                if reuse { 0 } else { STRIDE as u32 },
            )?,
            binding(y, 1, STRIDE as u32)?,
        ];
        let order = (0..n)
            .map(|i| {
                if reuse {
                    [1, 0, 1, 1, 0][i % 5]
                } else {
                    i as u8
                }
            })
            .collect();
        let scalars = (0..n).map(|i| (scalar(i) as f32).to_bits() >> 16).collect();
        let feedback = if work == Work::Stop {
            // An independent control packet tests STOP precedence over EOS
            // with a non-unit quota. Normal trials copy the actual GEMM.
            for i in 0..n {
                let off = (weights.bytes() + i as u64 * FEEDBACK) as usize;
                initial[off..off + 4].copy_from_slice(&(0x4010_0001 + i as u32).to_le_bytes());
                initial[off + 4..off + 8].copy_from_slice(&u32::from(i == 6).to_le_bytes());
            }
            Feedback {
                first: controls.subspan(0, FEEDBACK)?,
                advance: FEEDBACK as u32,
                payload: 0,
                stop: Some(4),
            }
        } else {
            Feedback {
                first: active(x, 1)?.subspan(0, FEEDBACK)?,
                advance: if reuse { 0 } else { STRIDE as u32 },
                payload: 0,
                stop: None,
            }
        };
        Ok(Self {
            work,
            data,
            state,
            initial,
            products,
            bindings,
            order,
            scalars,
            inputs,
            outputs,
            feedback,
        })
    }

    fn request(&self) -> Request<'_> {
        Request {
            inputs: &self.inputs,
            outputs: &self.outputs,
            products: &self.products,
            order: &self.order,
            kernel: native::Plan {
                kernel: native::Pointwise::Bf16Add,
                unroll: 1,
            },
            rows_per_rank: 1,
            bindings: &self.bindings,
            scalars: Scalars::PerDispatch {
                width: 1,
                words: &self.scalars,
            },
            refresh: Refresh::Resident,
            feedback: self.feedback,
        }
    }

    fn compile(&self, layout: Layout, refresh: Refresh) -> Result<Program> {
        let p = layout.compile(Request {
            refresh,
            ..self.request()
        })?;
        let expected = match self.work {
            Work::Forward | Work::Reuse => Edge::MmeToTpc,
            Work::Backward => Edge::TpcToMme,
            Work::Pipeline | Work::Stop => Edge::Parallel,
        };
        if p.data() != self.data || p.waves().iter().any(|w| w.edge != expected) {
            return Err("unexpected lowering of graph fixture".into());
        }
        Ok(p)
    }

    fn initial_state(&self) -> &[u8] {
        &self.initial[(self.state.address() - self.data.address()) as usize..]
    }

    fn oracle(&self, n: usize) -> (Vec<u8>, Vec<u32>) {
        let mut state = self.initial_state().to_vec();
        let bank = state.len() / 2;
        let mut x: Vec<_> = (0..ELEMENTS).map(|j| seed(j, 0)).collect();
        let mut y: Vec<_> = (0..ELEMENTS).map(|j| seed(j, 1)).collect();
        let mut tokens = Vec::new();
        for i in 0..n {
            let mut next = vec![0; ELEMENTS];
            let dst = if self.work == Work::Reuse { 1 } else { i + 1 };
            let a = dst * STRIDE as usize + PAD as usize;
            let b = bank + (i + 1) * STRIDE as usize + PAD as usize;
            for j in 0..ELEMENTS {
                let input = match self.work {
                    Work::Reuse => seed(j, 1),
                    Work::Backward => x[j] + scalar(i),
                    _ => y[j],
                };
                let k = j / SIDE * SIDE + permute(usize::from(self.order[i]) % 2, j % SIDE);
                next[k] = input;
                lane(&mut state[a..], k, input);
            }
            for j in 0..ELEMENTS {
                let value = match self.work {
                    Work::Forward | Work::Reuse => next[j],
                    _ => x[j],
                };
                y[j] = value + scalar(i);
                lane(&mut state[b..], j, y[j]);
            }
            tokens.push(if self.work == Work::Stop {
                0x4010_0001 + i as u32
            } else {
                read_word(&state[a..])
            });
            x = next;
        }
        (state, tokens)
    }

    fn run(&self, owner: &mut Owner<'_>, arm: Arm, round: usize) -> Result<()> {
        let limit = self.order.len();
        let n = if self.work == Work::Stop {
            7
        } else if arm.eos_at > 0 {
            arm.eos_at
        } else {
            limit
        };
        let (state, tokens) = self.oracle(n);
        let reason = if self.work == Work::Stop {
            abi::STOP
        } else if arm.eos_at > 0 {
            abi::EOS
        } else {
            abi::LIMIT
        };
        let eos = if arm.eos_at > 0 {
            tokens[arm.eos_at - 1]
        } else {
            u32::MAX
        };
        if tokens[..n - 1].contains(&eos) {
            return Err("ambiguous fixture EOS".into());
        }
        owner.write(self.state, self.initial_state())?;
        let start = std::time::Instant::now();
        let report = owner.run(Options {
            encoding: arm.encoding,
            policy: arm.policy,
            quota: arm.quota,
            head: HEAD,
            eos,
        })?;
        let run = start.elapsed();
        let actual = owner.read(self.state)?;
        if let Some(i) = actual.iter().zip(&state).position(|(a, b)| a != b) {
            return Err(format!(
                "graph output, seed or guard byte {i} got {:#04x}, expected {:#04x}",
                actual[i], state[i]
            )
            .into());
        }
        let c = report.control;
        if report.tokens != tokens || c.reason != reason || c.flag != u32::from(reason == abi::STOP)
        {
            return Err(format!("unexpected graph stream or reason {c:?}").into());
        }
        let t = report.trace;
        println!(
            "PASS work={:?} round={round} encoding={:?} refresh={:?} policy={:?} limit={limit} quota={} n={n} reason={reason} publications={} gap_mean_us={:.3} gap_p95_us={:.3} span_us={:.3} host_us={:.3} dispatch_us={:.3} run_us={:.3} total={} mme_ci={} tpc_ci={} credits={}/{} credit_ci={} exact+guards",
            self.work,
            arm.encoding,
            arm.refresh,
            arm.policy,
            arm.quota,
            report.publications,
            report.gap_mean_us,
            report.gap_p95_us,
            f64::from(c.span) / report.mhz,
            report.mailbox.as_secs_f64() * 1e6,
            report.dispatch.as_secs_f64() * 1e6,
            run.as_secs_f64() * 1e6,
            t.total,
            t.ci[0],
            t.ci[2],
            t.mme_credits,
            t.tpc_credits,
            t.credit_ci
        );
        Ok(())
    }
}

fn exercise(owner: &mut Owner<'_>, work: Work, n: usize, trial: Trial) -> Result<()> {
    let f = Fixture::new(owner.layout(), work, n)?;
    let refresh = match trial {
        Trial::Bench { refresh, .. } | Trial::Legacy { refresh, .. } => refresh,
        _ => Refresh::Resident,
    };
    let p = f.compile(owner.layout(), refresh)?;
    let limit = n as u32;
    let graph = Arm {
        encoding: Encoding::Graph,
        refresh,
        policy: CiPolicy::Drain,
        quota: limit,
        eos_at: 0,
    };
    let mixed = Arm {
        encoding: Encoding::Mixed,
        ..graph
    };
    let mut sequence = Vec::new();
    match trial {
        Trial::Bench { reverse, .. }
        | Trial::Legacy { reverse, .. }
        | Trial::Ordered { reverse } => {
            let mut arms = Vec::new();
            if !matches!(trial, Trial::Ordered { .. }) {
                arms.extend([Arm { quota: 1, ..mixed }, mixed]);
            }
            if !matches!(trial, Trial::Legacy { .. }) {
                arms.extend([Arm { quota: 1, ..graph }, graph]);
            }
            if reverse {
                arms.reverse();
            }
            let rounds = if matches!(trial, Trial::Ordered { .. }) {
                6
            } else {
                12
            };
            for round in 0..=rounds {
                sequence.extend(arms.iter().map(|&a| (round, a)));
            }
        }
        Trial::Wrap if work == Work::Stop => {
            sequence.push((
                0,
                Arm {
                    quota: 3,
                    eos_at: 7,
                    ..graph
                },
            ));
        }
        Trial::Wrap => {
            sequence.extend([
                (
                    0,
                    Arm {
                        policy: CiPolicy::Each,
                        ..graph
                    },
                ),
                (1, graph),
                (2, Arm { eos_at: 5, ..graph }),
            ]);
        }
        Trial::Stress => sequence.extend((0..126).map(|i| (i, graph))),
        _ => sequence.push((0, graph)),
    }
    for &(_, arm) in &sequence {
        p.commands(
            1,
            Options {
                encoding: arm.encoding,
                policy: arm.policy,
                quota: arm.quota,
                head: HEAD,
                eos: u32::MAX,
            },
        )?;
    }
    owner.install(p, &f.initial)?;
    for (round, arm) in sequence {
        f.run(owner, arm, round)?;
    }
    let prefix = f.state.address() - f.data.address();
    if owner.read(f.data.subspan(0, prefix)?)? != f.initial[..prefix as usize] {
        return Err("graph weight or control input changed".into());
    }
    Ok(())
}

/// Validate both control encodings and the generated workloads without
/// acquiring hardware. Optionally check the libraries and private image pins.
pub fn preflight(images: Option<Encoding>) -> Result<()> {
    if let Some(encoding) = images {
        validate_environment(match encoding {
            Encoding::Mixed => Images::MixedTyped,
            Encoding::Graph => Images::SchedulerGraph,
        })?;
        check_libraries()?;
    }
    let layout = Layout::new(Arena::hbm(0x1001_6000_5000_0000, SHARED)?.backing())?;
    for work in [
        Work::Pipeline,
        Work::Forward,
        Work::Backward,
        Work::Reuse,
        Work::Stop,
    ] {
        for n in [1, 8, 16, 64] {
            let f = Fixture::new(layout, work, n)?;
            let p = f.compile(layout, Refresh::Resident)?;
            if work == Work::Pipeline {
                let full = f.compile(layout, Refresh::Full)?;
                if full.pages != p.pages || full.waves() != p.waves() || full.code != p.code {
                    return Err("refresh changed graph work".into());
                }
            }
            let (_, tokens) = f.oracle(n);
            if work == Work::Pipeline && n >= 5 && tokens[..4].contains(&tokens[4]) {
                return Err("ambiguous early exit token".into());
            }
            for encoding in [Encoding::Mixed, Encoding::Graph] {
                for quota in [1, n as u32] {
                    let opts = Options {
                        encoding,
                        policy: CiPolicy::Drain,
                        quota,
                        head: HEAD,
                        eos: u32::MAX,
                    };
                    let ok =
                        encoding == Encoding::Graph || matches!(work, Work::Pipeline | Work::Stop);
                    if p.commands(1, opts).is_ok() != ok {
                        return Err("incorrect graph encoding eligibility".into());
                    }
                }
            }
        }
    }
    println!("PASS offline graph lowering, native code, feedback, controls and exact oracle");
    Ok(())
}

/// Fixed qualification trials. All data is synthetic. Only [preflight]
/// can run without an exclusive lease.
pub fn qualify(trial: Trial) -> Result<()> {
    let legacy = matches!(trial, Trial::Legacy { .. });
    preflight(Some(if legacy {
        Encoding::Mixed
    } else {
        Encoding::Graph
    }))?;
    owner::with_image(SHARED, legacy, |owner| {
        match trial {
            Trial::Audit => {}
            Trial::Stage => owner.check_staging()?,
            Trial::Single => exercise(owner, Work::Pipeline, 1, trial)?,
            Trial::Edges | Trial::Ordered { .. } => {
                let n = if matches!(trial, Trial::Edges) { 8 } else { 64 };
                for work in [Work::Forward, Work::Backward, Work::Reuse] {
                    exercise(owner, work, n, trial)?;
                }
            }
            Trial::Wrap => {
                exercise(owner, Work::Pipeline, 64, trial)?;
                exercise(owner, Work::Stop, 16, trial)?;
            }
            Trial::Stress => exercise(owner, Work::Reuse, 64, trial)?,
            _ => exercise(owner, Work::Pipeline, 64, trial)?,
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests;
