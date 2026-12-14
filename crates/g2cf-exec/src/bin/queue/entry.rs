// SPDX-License-Identifier: MIT OR Apache-2.0
//! Compare an unmarked recipe, its resident two-marker list and a list with an
//! additional timestamp after a statically verified queue entry gate.
#![forbid(unsafe_code)]
use g2cf_exec::{
    arena::Span,
    kernel::Kernel,
    packets::dag::{EdmaTransfer, Node, Operation},
    runtime::dag::{
        DagBinder, DagConfig, DagSession, PreparedDag, ResidentBuffer, SplitWorkerInterval,
        StagedKernel,
    },
    tpc::{Authenticated, BF16_ADD, Cache, Element, IndexSpace, Tensor},
    trace::{self, Coverage, Engine},
};
use g2cf_mme_desc::{Gemm, Input};
use std::{
    collections::BTreeSet,
    time::{Duration, Instant},
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const K: u32 = 2048;
const M: u32 = 24;
const A: usize = (M * K * 2) as usize;
const B: usize = (K * K * 2) as usize;
const PAD: usize = 4096;
const POISON: u8 = 0xa5;
const WARM: usize = 6;
const ROUNDS: usize = WARM + 30;
const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
    [1, 0, 2],
    [0, 2, 1],
];
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
enum Case {
    Serial,
    One,
    Host,
    Independent,
}
impl Case {
    fn progress(self) -> (u32, [u32; 2], [u32; 2]) {
        match self {
            Self::Serial => (10, [6, 24], [5, 0]),
            Self::Host => (1, [0, 0], [5, 0]),
            Self::One => (1, [0; 2], [0; 2]),
            Self::Independent => (3, [2, 24], [5, 0]),
        }
    }
    fn stages(self) -> usize {
        match self {
            Self::Serial => 0,
            Self::One | Self::Host | Self::Independent => 1,
        }
    }
    fn buffers(self) -> usize {
        match self {
            Self::Serial => 5,
            Self::Independent => 2,
            Self::One | Self::Host => 1,
        }
    }
    fn wds(self) -> u32 {
        if self == Self::Serial { 3 } else { 1 }
    }
    fn fences(self) -> usize {
        match self {
            Self::Serial => 33,
            Self::Independent => 0,
            Self::One | Self::Host => 2,
        }
    }
    fn ranks(self) -> [usize; 3] {
        match self {
            Self::Serial => [6, 24, 5],
            Self::Independent => [2, 24, 5],
            Self::One | Self::Host => [2, 0, 5],
        }
    }
    fn want(self, i: usize) -> (usize, bool) {
        match self {
            Self::Serial => (usize::from(i > 0) * 2, i == 2 || i == 3),
            Self::One | Self::Host => (0, false),
            Self::Independent => (if i == 1 { 2 } else { 0 }, i == 0),
        }
    }
}
fn guarded(n: usize) -> Vec<u8> {
    vec![POISON; n + 2 * PAD]
}
fn weights(rev: bool) -> Vec<u8> {
    let mut v = guarded(B);
    let n = K as usize;
    v[PAD..PAD + B].fill(0);
    for i in 0..n {
        let j = if rev { n - i - 1 } else { i };
        let at = PAD + 2 * (i * n + j);
        v[at..at + 2].copy_from_slice(&0x3f80u16.to_le_bytes());
    }
    v
}
fn data(seed: usize, add: usize, rev: bool) -> Vec<u8> {
    let mut v = guarded(A);
    let n = K as usize;
    for (i, b) in v[PAD..PAD + A].chunks_exact_mut(2).enumerate() {
        let j = if rev { n - 1 - i % n } else { i % n };
        let x = ((i / n * 23 + j * 37 + seed * 17) % 113 + 1 + add) as f32;
        b.copy_from_slice(&x.to_le_bytes()[2..]);
    }
    v
}
fn body(buf: ResidentBuffer) -> Result<Span> {
    Ok(buf.subspan(PAD as u64, buf.bytes() - (2 * PAD) as u64)?)
}
fn gemm(x: Span, w: Span, y: Span) -> Result<Node> {
    if x.bytes() != A as u64 || y.bytes() != A as u64 || w.bytes() != B as u64 {
        return Err("GEMM geometry".into());
    }
    Ok(Node {
        op: Operation::Gemm(Gemm::contiguous(
            M,
            K,
            K,
            Input::Bf16,
            x.address(),
            w.address(),
            y.address(),
        )?),
        after: vec![],
    })
}
fn copy(x: Span, y: Span) -> Result<Node> {
    if x.bytes() != y.bytes() {
        return Err("copy length".into());
    }
    Ok(Node {
        op: Operation::Edma(EdmaTransfer::linear(
            x,
            y,
            u32::try_from(x.bytes())?,
            Element::Bf16,
        )?),
        after: vec![],
    })
}
// No edges. The MME reverses columns, the TPC adds two to the same
// read-only input, and eDMA copies a different matrix to an unused bank.
fn independent(
    x: Span,
    weights: [Span; 2],
    y: Span,
    bank: Span,
    tpc: Operation,
) -> Result<Vec<Node>> {
    Ok(vec![
        gemm(x, weights[1], y)?,
        Node {
            op: tpc,
            after: vec![],
        },
        copy(weights[0], bank)?,
    ])
}
struct Layout {
    input: ResidentBuffer,
    outputs: Vec<ResidentBuffer>,
    weights: [ResidentBuffer; 2],
    banks: [ResidentBuffer; 2],
}
impl Layout {
    fn alloc(s: &mut DagSession, weight_data: &[Vec<u8>; 2]) -> Result<Self> {
        let mut alloc = |n: usize| s.alloc_hbm((n + 2 * PAD) as u64);
        let input = alloc(A)?;
        let outputs = (0..5).map(|_| alloc(A)).collect::<Result<_>>()?;
        let weights = [alloc(B)?, alloc(B)?];
        let banks = [
            s.alloc_sram((B + 2 * PAD) as u64)?,
            s.alloc_sram((B + 2 * PAD) as u64)?,
        ];
        for i in 0..2 {
            s.upload(weights[i], &weight_data[i])?;
        }
        Ok(Self {
            input,
            outputs,
            weights,
            banks,
        })
    }
    fn prepare(
        &self,
        s: &mut DagSession,
        case: Case,
        code: StagedKernel,
        k: &Authenticated<'_>,
    ) -> Result<PreparedDag> {
        let x = body(self.input)?;
        let [w0, w1] = [body(self.weights[0])?, body(self.weights[1])?];
        let outs = self
            .outputs
            .iter()
            .copied()
            .map(body)
            .collect::<Result<Vec<_>>>()?;
        let mixed = |b: &DagBinder<'_>, case: Case| -> Result<Vec<Node>> {
            let rows = M * K / 128;
            let t = b.tpc_launch(
                code,
                k,
                &[
                    Tensor::dense(
                        if case == Case::Independent {
                            x
                        } else {
                            outs[0]
                        },
                        &[128, rows],
                    )?,
                    Tensor::dense(outs[1], &[128, rows])?,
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
            if case == Case::Independent {
                let nodes = b.with_data_dependencies(independent(
                    x,
                    [w0, w1],
                    outs[0],
                    body(self.banks[0])?,
                    Operation::Tpc(t),
                )?)?;
                if nodes.iter().any(|n| !n.after.is_empty()) {
                    return Err("unexpected dependency".into());
                }
                return Ok(nodes);
            }
            let nodes = b.with_data_dependencies(vec![
                gemm(x, w0, outs[0])?,
                Node {
                    op: Operation::Tpc(t),
                    after: vec![],
                },
                gemm(outs[1], w1, outs[2])?,
                copy(outs[2], outs[3])?,
                gemm(outs[3], w1, outs[4])?,
            ])?;
            for (i, node) in nodes.iter().enumerate() {
                if node.after != i.checked_sub(1).into_iter().collect::<Vec<_>>() {
                    return Err("serial dependency".into());
                }
            }
            Ok(nodes)
        };
        let piped = |b: &DagBinder<'_>| -> Result<Vec<Node>> {
            let mut nodes = Vec::new();
            for i in 0..case.stages() {
                nodes.push(copy(body(self.weights[i])?, body(self.banks[i])?)?);
            }
            for (i, &out) in outs.iter().take(case.stages()).enumerate() {
                nodes.push(gemm(x, body(self.banks[i])?, out)?);
            }
            let nodes = b.with_data_dependencies(nodes)?;
            for i in 0..case.stages() {
                if !nodes[i].after.is_empty() || nodes[case.stages() + i].after != [i] {
                    return Err("bank dependency".into());
                }
            }
            Ok(nodes)
        };
        let p = if case == Case::Serial {
            s.prepare(|b| mixed(b, case))?
        } else if case == Case::Independent {
            // Reuse the first three serial operations as one fused chain.
            // Its virtual synchronization takes place after static setup.
            let chain = s.prepare_chains(|b| {
                let mut nodes = mixed(b, Case::Serial)?;
                nodes.truncate(3);
                Ok(nodes)
            })?;
            check_refusal(s, chain, "VIRTUAL")?;
            s.prepare_independent(|b| mixed(b, case))?
        } else if case == Case::Host {
            s.prepare_edma_pipeline_host_clear(piped)?
        } else {
            s.prepare_edma_pipeline(piped)?
        };
        s.verify_program(&p)?;
        let issues = p.edma_issues()?;
        let bytes: u64 = issues.iter().map(|i| u64::from(i.bytes)).sum();
        if bytes
            != if case == Case::Serial {
                A as u64
            } else {
                (B * case.stages()) as u64
            }
            || p.three_way_dispatches() != usize::from(case == Case::Independent)
            || p.edma_workers() != 5
            || issues.iter().any(|i| i.bytes == 0)
            || issues.len() != case.stages().max(1) * 5
            || (p.increments(), p.counters(), p.edma_counters()) != case.progress()
        {
            return Err(format!(
                "plan {case:?} CG={} SOB={:?}/{:?} issue_bytes={bytes}",
                p.increments(),
                p.counters(),
                p.edma_counters()
            )
            .into());
        }
        println!(
            "PLAN {case:?} copies={} bytes={bytes} increments={} sobs={:?} edma={:?} pages={} split={}",
            issues.len(),
            p.increments(),
            p.counters(),
            p.edma_counters(),
            p.resident_queue_trace_pages(),
            p.split_queue_trace_pages()?
        );
        Ok(p)
    }
}
fn check(s: &mut DagSession, b: ResidentBuffer, want: &[u8], name: &str) -> Result<()> {
    let have = s.download(b)?;
    if have != want {
        let index = have.iter().zip(want).position(|(x, y)| x != y);
        return Err(format!("{name} mismatch at {index:?}").into());
    }
    Ok(())
}
fn overlap(c: &Coverage) -> u64 {
    c.ticks[3] + c.ticks[5] + c.ticks[6] + c.ticks[7]
}
fn verify_split(
    case: Case,
    ws: &[SplitWorkerInterval],
    full: &Coverage,
    post: &Coverage,
) -> Result<()> {
    let mut seen = BTreeSet::new();
    let mut counts = [0usize; 3];
    for w in ws {
        let e = w.envelope.engine as usize;
        let ranks = [2, 24, 5];
        if e >= 3
            || w.program != 0
            || w.rank >= ranks[e]
            || !seen.insert((w.dispatch, e, w.rank))
            || w.post_fence_interval.start != w.post_fence.unwrap_or(w.envelope.start)
            || w.post_fence_interval.end != w.envelope.end
            || w.post_fence_interval.engine != w.envelope.engine
            || w.wait_ticks + w.post_fence_ticks != w.envelope.end.wrapping_sub(w.envelope.start)
            || w.post_fence_ticks == 0
        {
            return Err(format!("bad split rank {w:?}").into());
        }
        counts[e] += 1;
    }
    if counts != case.ranks()
        || ws.iter().filter(|w| w.post_fence.is_some()).count() != case.fences()
        || overlap(post) > overlap(full)
        || post.span_ticks > full.span_ticks
    {
        return Err(format!(
            "split rank totals {case:?}: {counts:?}, gates={}",
            ws.iter().filter(|w| w.post_fence.is_some()).count()
        )
        .into());
    }
    if case == Case::Independent {
        // Removing no gates must preserve the complete coverage, including
        // every simultaneous mask and every gap, even if a run serializes.
        if full != post || ws.iter().any(|w| w.dispatch != 0 || w.wait_ticks != 0) {
            return Err("independent queue coverage changed".into());
        }
        return Ok(());
    }
    let mut groups = Vec::new();
    for w in ws {
        groups.push((
            w.dispatch,
            w.envelope.engine as usize,
            w.post_fence.is_some(),
        ));
    }
    groups.sort_unstable();
    groups.dedup();
    let actual: Vec<_> = groups.iter().map(|&(_, e, g)| (e, g)).collect();
    let want = if case == Case::Serial {
        vec![(0, false), (1, true), (0, true), (2, true), (0, true)]
    } else {
        vec![(0, true), (2, false)]
    };
    if actual != want {
        return Err(format!("worker dispatch {groups:?}").into());
    }
    if overlap(full) == 0 {
        return Err("missing positive control for overlap before the entry gate".into());
    }
    if case == Case::One {
        // CP0 observes both the five rank signals and CP1's acknowledgement.
        let after = |cp| {
            ws.iter()
                .find(|w| w.rank == cp && w.envelope.engine == Engine::Mme)
                .and_then(|w| w.post_fence)
                .ok_or("missing MME entry timestamp")
        };
        if !(1..1 << 31).contains(&after(0)?.wrapping_sub(after(1)?)) {
            return Err("unexpected MME retirement order".into());
        }
    }
    if overlap(post) != 0 {
        return Err(format!("overlapping post-fence control {case:?}: {post:?}").into());
    }
    Ok(())
}

fn check_refusal(s: &mut DagSession, program: PreparedDag, label: &str) -> Result<()> {
    let pages = s.free_command_pages();
    let before = s.completions();
    let refusal = s
        .prepare_split_queue_trace(&[&program])
        .err()
        .ok_or("unsupported entry trace accepted")?;
    if refusal.downcast_ref::<g2cf_exec::packets::PacketError>()
        != Some(&g2cf_exec::packets::PacketError::Sync)
        || pages != s.free_command_pages()
        || before != s.completions()
    {
        return Err("unexpected entry trace refusal or queue progress".into());
    }
    s.release(program)?;
    println!("{label} REFUSAL PASS");
    Ok(())
}

// Out of band. A second occurrence gets separate marker slots even when
// the owner, recipe, addresses and data are identical.
fn check_occurrences(
    s: &mut DagSession,
    p: &PreparedDag,
    d: &Layout,
    weights: &[Vec<u8>; 2],
) -> Result<()> {
    let mut plan = s.prepare_split_queue_trace(&[p, p])?;
    if plan.command_pages() != 2 * p.split_queue_trace_pages()? {
        return Err("occurrence page count".into());
    }
    let small = guarded(A);
    for seed in [ROUNDS, ROUNDS + 1] {
        let input = data(seed, 0, false);
        s.upload(d.input, &input)?;
        for &out in &d.outputs {
            s.upload(out, &small)?;
        }
        s.upload(d.banks[0], &guarded(B))?;
        let before = s.completions();
        let q = s.run_prepared_split_queues(&mut plan)?.queues;
        if q.profile.runs.len() != 2
            || q.profile.runs.iter().any(|r| {
                r.report.compute_increments != p.increments()
                    || r.report.sobs != [2, 24, 5, 0, 0, 0, 0, 0]
                    || (
                        r.report.mme_patched,
                        r.report.mme_skipped,
                        r.report.mme_passthrough,
                    ) != (0, 0, 1)
            })
            || q.workers.len() != 62
            || q.envelope_coverage != q.post_fence_coverage
            || s.completions()
                != [
                    before[0] + 2 * u64::from(p.increments()),
                    before[1],
                    before[2] + 1,
                ]
        {
            return Err("repeated trace progress".into());
        }
        let mut seen = BTreeSet::new();
        let mut last = 0;
        for i in 0..2 {
            for w in q.workers.iter().filter(|w| w.program == i) {
                let e = w.envelope.engine as usize;
                let start = w.envelope.start.wrapping_sub(q.envelope_coverage.origin);
                let end = w.envelope.end.wrapping_sub(q.envelope_coverage.origin);
                if w.dispatch != 0
                    || e >= 3
                    || w.rank as usize >= Case::Independent.ranks()[e]
                    || !seen.insert((i, e, w.rank))
                    || w.wait_ticks != 0
                    || w.post_fence.is_some()
                    || start >= end
                    || end > q.envelope_coverage.span_ticks
                    || (i == 1 && start < last)
                {
                    return Err("overlapping or duplicate occurrence".into());
                }
                if i == 0 {
                    last = last.max(end);
                }
            }
        }
        if seen.len() != 62 {
            return Err("missing occurrence".into());
        }
        check(s, d.input, &input, "repeated input")?;
        check(s, d.outputs[0], &data(seed, 0, true), "repeated MME")?;
        check(s, d.outputs[1], &data(seed, 2, false), "repeated TPC")?;
        for &out in &d.outputs[2..] {
            check(s, out, &small, "unused output")?;
        }
        check(s, d.banks[0], &weights[0], "repeated bank")?;
        for (i, w) in weights.iter().enumerate() {
            check(s, d.weights[i], w, "repeated source")?;
        }
    }
    s.release_split_queue_trace(plan)?;
    println!("OCCURRENCES PASS 2 replays of 2 programs, 62 ranks each");
    Ok(())
}

fn exercise(
    s: &mut DagSession,
    k: &Authenticated<'_>,
    reverse: bool,
    single: bool,
    independent_only: bool,
) -> Result<()> {
    let weights = [weights(false), weights(true)];
    let d = Layout::alloc(s, &weights)?;
    let code = s.stage_kernel(k)?;
    // A one-line transfer leaves four idle ranks. It is a valid graph but
    // cannot be timed by this API. Staging the rejected trace must consume
    // no command pages and make no DMA submission. Exercise normal execution
    // immediately afterwards on this same owner.
    let padded = s.prepare(|binder| {
        binder.with_data_dependencies(vec![Node {
            op: Operation::Edma(EdmaTransfer::linear(
                body(d.input)?,
                body(d.outputs[0])?,
                128,
                Element::Bf16,
            )?),
            after: vec![],
        }])
    })?;
    check_refusal(s, padded, "PADDED")?;
    let small = guarded(A);
    let large = guarded(B);
    let mut first = None;
    let mut last = None;
    let cases: &[Case] = if independent_only {
        &[Case::Independent]
    } else {
        &[Case::Serial, Case::One, Case::Host]
    };
    for &case in cases {
        let mut concurrent = [0usize; 2];
        println!("START {case:?}");
        let free = s.free_command_pages();
        let p = d.prepare(s, case, code, k)?;
        let f = s.free_command_pages();
        let before = s.completions();
        let mut two = s.prepare_queue_trace(&[&p])?;
        let mut three = s.prepare_split_queue_trace(&[&p])?;
        if two.command_pages() != p.resident_queue_trace_pages()
            || three.command_pages() != p.split_queue_trace_pages()?
            || s.free_command_pages() + two.command_pages() + three.command_pages() != f
            || s.completions() != [before[0], before[1] + 2, before[2] + 2]
        {
            return Err("staging progress".into());
        }
        let rounds = if single { 2 } else { ROUNDS };
        for round in 0..rounds {
            let input = data(round, 0, false);
            let expected: Vec<_> = (0..case.buffers())
                .map(|i| {
                    let (add, rev) = case.want(i);
                    data(round, add, rev)
                })
                .collect();
            let mut order = ORDERS[round % 6];
            if reverse {
                order.reverse();
            }
            for (pos, arm) in order.into_iter().enumerate() {
                s.upload(d.input, &input)?;
                for &y in &d.outputs {
                    s.upload(y, &small)?;
                }
                for &bank in &d.banks[..case.stages()] {
                    s.upload(bank, &large)?;
                }
                let prev = s.completions();
                let mut values = [0u64; 11];
                let mut samples = Vec::new();
                let mut clock = None;
                // Include both clock reads, marker readback and validation in
                // call time. Exclude sample formatting and output checks.
                let call;
                let start = Instant::now();
                let profile = match arm {
                    0 => {
                        let prof = s.run_sequence_profiled(&[&p])?;
                        call = start.elapsed();
                        prof
                    }
                    1 => {
                        let cap = s.run_prepared_queues(&mut two)?;
                        call = start.elapsed();
                        let q = cap.queues;
                        let c = &q.coverage;
                        if q.workers.len() != case.ranks().iter().sum::<usize>()
                            || (case != Case::Independent && overlap(c) == 0)
                        {
                            return Err("two-marker rank count or overlap control".into());
                        }
                        values[..5].copy_from_slice(&[
                            c.span_ticks,
                            overlap(c),
                            c.union_ticks(Engine::Mme),
                            c.union_ticks(Engine::Tpc),
                            c.union_ticks(Engine::Edma),
                        ]);
                        clock = Some((cap.device_ticks, cap.host_ns));
                        samples.extend(q.workers.iter().map(|w| {
                            (
                                w.dispatch,
                                w.interval.engine as usize,
                                w.rank,
                                w.interval.start,
                                None,
                                w.interval.end,
                            )
                        }));
                        q.profile
                    }
                    2 => {
                        let cap = s.run_prepared_split_queues(&mut three)?;
                        call = start.elapsed();
                        let q = cap.queues;
                        let c = &q.envelope_coverage;
                        let u = &q.post_fence_coverage;
                        verify_split(case, &q.workers, c, u)?;
                        values = [
                            c.span_ticks,
                            overlap(c),
                            c.union_ticks(Engine::Mme),
                            c.union_ticks(Engine::Tpc),
                            c.union_ticks(Engine::Edma),
                            u.span_ticks,
                            overlap(u),
                            u.union_ticks(Engine::Mme),
                            u.union_ticks(Engine::Tpc),
                            u.union_ticks(Engine::Edma),
                            q.workers
                                .iter()
                                .map(|w| w.wait_ticks)
                                .max()
                                .unwrap_or_default(),
                        ];
                        clock = Some((cap.device_ticks, cap.host_ns));
                        samples.extend(q.workers.iter().map(|w| {
                            (
                                w.dispatch,
                                w.envelope.engine as usize,
                                w.rank,
                                w.envelope.start,
                                w.post_fence,
                                w.envelope.end,
                            )
                        }));
                        q.profile
                    }
                    _ => return Err("arm".into()),
                };
                if case == Case::Independent && round >= WARM && arm != 0 && values[1] > 0 {
                    concurrent[arm - 1] += 1;
                }
                let now = s.completions();
                if profile.runs.len() != 1 {
                    return Err("profile length".into());
                }
                let r = profile.runs[0].report;
                let [m, t] = p.counters();
                let [e0, e1] = p.edma_counters();
                if now
                    != [
                        prev[0] + u64::from(p.increments()),
                        prev[1],
                        prev[2] + u64::from(arm != 0),
                    ]
                    || r.compute_increments != p.increments()
                    || r.sobs != [m, t, e0, e1, 0, 0, 0, 0]
                    || (r.mme_patched, r.mme_skipped, r.mme_passthrough) != (0, 0, case.wds())
                {
                    return Err(format!("progress {prev:?} -> {now:?} {r:?}").into());
                }
                check(s, d.input, &input, "input")?;
                for (i, &out) in d.outputs.iter().enumerate() {
                    check(s, out, expected.get(i).unwrap_or(&small), "output")?;
                }
                for (i, w) in weights.iter().take(case.stages()).enumerate() {
                    check(s, d.banks[i], w, "bank")?;
                }
                let (device, host) = clock.unwrap_or_default();
                if clock.is_some() {
                    first.get_or_insert((device[0], host[0]));
                    last = Some((device[1], host[1]));
                }
                print!(
                    "ROW {case:?} {round} {pos} {arm} {} {} {} {} {} {}",
                    profile.wall.as_nanos(),
                    r.submit_to_drain.as_nanos(),
                    device[0],
                    device[1],
                    host[0],
                    host[1]
                );
                if case == Case::Independent {
                    print!(" {}", call.as_nanos());
                }
                for x in values {
                    print!(" {x}");
                }
                println!();
                if !samples.is_empty() {
                    print!("RANKS");
                    for (dispatch, engine, rank, start, mid, end) in samples {
                        print!(
                            " {dispatch},{engine},{rank},{start},{},{end}",
                            mid.unwrap_or(0)
                        );
                    }
                    println!();
                }
            }
        }
        for (i, w) in weights.iter().enumerate() {
            check(s, d.weights[i], w, "source")?;
        }
        s.release_split_queue_trace(three)?;
        s.release_queue_trace(two)?;
        if case == Case::Independent {
            check_occurrences(s, &p, &d, &weights)?;
        }
        s.verify_program(&p)?;
        s.release(p)?;
        if s.free_command_pages() != free {
            return Err("command pages not released".into());
        }
        if case == Case::Independent {
            if concurrent.contains(&0) {
                return Err("no concurrent queue interval in positive control".into());
            }
            println!("OVERLAP two={} split={}", concurrent[0], concurrent[1]);
        }
        println!("CASE {case:?} PASS");
    }
    let (t0, h0) = first.ok_or("first clock")?;
    let (t1, h1) = last.ok_or("last clock")?;
    let hz = trace::calibrate(
        t0,
        t1,
        Duration::from_nanos(h1.checked_sub(h0).ok_or("clock")?),
    )?;
    println!("RATE {t0} {t1} {h0} {h1} {hz}");
    if h1 - h0 < 50_000_000 || !(49_500_000..=50_500_000).contains(&hz) {
        return Err("clock rate".into());
    }
    Ok(())
}
fn offline(k: &Authenticated<'_>) -> Result<()> {
    use g2cf_exec::{
        arena::{Arena, SRAM_BYTES},
        packets::{SyncPool, dag::Dag},
    };
    let mut h = Arena::hbm(0x1001_6000_1000_0000, 64 << 20)?;
    let mut s = Arena::sram(SRAM_BYTES)?;
    let cmd = Arena::hbm(0x1001_6000_5000_0000, 2 << 20)?.backing();
    let code = Arena::hbm(0x1001_6000_5800_0000, 64 << 10)?.backing();
    let pool = SyncPool::new(0x1000_007f_fc50_0000, 512, 8, 640, 24)?;
    let mut buf = |n: usize| -> Result<Span> {
        Ok(h.persistent((n + 2 * PAD) as u64, PAD as u64)?
            .subspan(PAD as u64, n as u64)?)
    };
    let x = buf(A)?;
    let y = (0..5).map(|_| buf(A)).collect::<Result<Vec<_>>>()?;
    let w = [buf(B)?, buf(B)?];
    let bank = s
        .pair((B + 2 * PAD) as u64, PAD as u64)?
        .map(|b| b.subspan(PAD as u64, B as u64));
    let [a, b] = bank;
    let bank = [a?, b?];
    let buffers = [h.backing(), s.backing()];
    for case in [Case::Serial, Case::One, Case::Host, Case::Independent] {
        let dag = if matches!(case, Case::Serial | Case::Independent) {
            let rows = M * K / 128;
            let t = k.launch(
                &[h.backing(), s.backing(), code],
                code,
                &[
                    Tensor::dense(
                        if case == Case::Independent { x } else { y[0] },
                        &[128, rows],
                    )?,
                    Tensor::dense(y[1], &[128, rows])?,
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
            if case == Case::Independent {
                let v = Dag::with_data_dependencies(
                    independent(x, w, y[0], bank[0], Operation::Tpc(t))?,
                    &buffers,
                )?;
                if v.iter().any(|n| !n.after.is_empty()) {
                    return Err("unexpected independent edge".into());
                }
                Dag::new_independent(&v, &buffers, cmd, &[(code, k)], &pool)?
            } else {
                let v = Dag::with_data_dependencies(
                    vec![
                        gemm(x, w[0], y[0])?,
                        Node {
                            op: Operation::Tpc(t),
                            after: vec![],
                        },
                        gemm(y[1], w[1], y[2])?,
                        copy(y[2], y[3])?,
                        gemm(y[3], w[1], y[4])?,
                    ],
                    &buffers,
                )?;
                for (i, node) in v.iter().enumerate() {
                    if node.after != i.checked_sub(1).into_iter().collect::<Vec<_>>() {
                        return Err("serial edge".into());
                    }
                }
                let chain = Dag::new_chains(&v[..3], &buffers, cmd, &[(code, k)], &pool, 1)?;
                if !matches!(
                    chain.split_queue_trace_pages(),
                    Err(g2cf_exec::packets::PacketError::Sync)
                ) {
                    return Err("unexpected virtual wait admission".into());
                }
                Dag::new(&v, &buffers, cmd, &[(code, k)], &pool)?
            }
        } else {
            let mut v = vec![];
            for i in 0..case.stages() {
                v.push(copy(w[i], bank[i])?);
            }
            for i in 0..case.stages() {
                v.push(gemm(x, bank[i], y[i])?);
            }
            let v = Dag::with_data_dependencies(v, &buffers)?;
            if case == Case::Host {
                Dag::new_edma_pipeline(&v, &buffers, cmd, &[], &pool)?
            } else {
                Dag::new_edma_retiring(&v, &buffers, cmd, &[], &pool)?
            }
        };
        let expected_pages = match case {
            Case::Serial => 6,
            Case::Independent => 4,
            Case::One | Case::Host => 2,
        };
        if dag.split_queue_trace_pages()? != expected_pages
            || (dag.increments(), dag.counters(), dag.edma_counters()) != case.progress()
            || dag.three_way_dispatches() != usize::from(case == Case::Independent)
            || dag.edma_workers() != 5
            || dag.edma_issues()?.len() != case.stages().max(1) * 5
        {
            return Err(format!(
                "offline progress {case:?} pages={} cg={} sobs={:?}/{:?}",
                dag.split_queue_trace_pages()?,
                dag.increments(),
                dag.counters(),
                dag.edma_counters()
            )
            .into());
        }
        println!(
            "OFFLINE {case:?} cg={} sobs={:?} edma={:?} workers={} issues={}",
            dag.increments(),
            dag.counters(),
            dag.edma_counters(),
            dag.edma_workers(),
            dag.edma_issues()?.len()
        );
    }
    Ok(())
}
pub(super) fn run(path: &str, mode: &str) -> Result<()> {
    if path.starts_with('-')
        || path.is_empty()
        || !matches!(
            mode,
            "--verify-offline"
                | "--single"
                | "--forward"
                | "--reverse"
                | "--independent"
                | "--independent-reverse"
        )
    {
        return Err(
            "expected --entry ADD.bin [--verify-offline|--single|--forward|--reverse|--independent|--independent-reverse]".into(),
        );
    }
    let text = std::fs::read(path)?;
    let k = BF16_ADD.authenticate(Kernel::binary(&text)?)?;
    offline(&k)?;
    if mode == "--verify-offline" {
        return Ok(());
    }
    let mut s = DagSession::open(DagConfig {
        hbm_bytes: 64 << 20,
        shared_bytes: 2 << 20,
    })?;
    let result = exercise(
        &mut s,
        &k,
        matches!(mode, "--reverse" | "--independent-reverse"),
        mode == "--single",
        matches!(mode, "--independent" | "--independent-reverse"),
    );
    let close = s.close();
    result?;
    close?;
    println!("PASS {}", mode);
    Ok(())
}
