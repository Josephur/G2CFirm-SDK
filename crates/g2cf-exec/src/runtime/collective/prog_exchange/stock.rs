// SPDX-License-Identifier: MIT OR Apache-2.0
//! Opt-in TPC, stock MME and Compact reader qualification on the joined owner.
use super::*;
use super::session::{ExchangeGraph, ExchangeLayout, ExchangeMemory, ExchangeSession};
use crate::{arena::{Arena, Span}, kernel::Kernel,
    runtime::dag::{DagConfig, DagSession, PreparedDag, ResidentBuffer, StagedKernel},
    packets::dag::{CompactOwner, ExchangePlan, ExchangeStepSpec, ExchangeWaiter, MAX_EXCHANGE_BYTES, Node, Operation},
    tpc::{Authenticated, Cache, IndexSpace, KERNEL_BYTES, Tensor, native::{Plan, Pointwise}}};

mod chain;
mod collectives;
mod mme;
mod waiter;
mod endurance;
pub use chain::{CHAIN_DEFAULT_SIZES, CHAIN_DEFAULT_STEPS, ChainOptions, run_chain};
pub use collectives::{COLLECTIVES_DEFAULT_SIZES, COLLECTIVES_DEFAULT_STEPS, CollectivePattern, run_collectives};
pub use endurance::run_endurance;

#[derive(Clone,Copy,PartialEq,Eq)]
enum Reader { Tpc, Edma, MmePlain, MmeTiled, CompactPlain, CompactTiled }

impl Reader {
    fn name(self) -> &'static str {
        if self == Self::Edma { return "dag-edma"; }
        if self == Self::Tpc { "tpc" } else if self.compact() { "compact" } else { "mme" }
    }

    fn products(self) -> bool { !matches!(self,Self::Tpc|Self::Edma) }

    fn compact(self) -> bool { matches!(self,Self::CompactPlain|Self::CompactTiled) }

    fn tiled(self) -> bool { matches!(self,Self::MmeTiled|Self::CompactTiled) }

    fn layout(self) -> ExchangeLayout {
        if self.tiled() { ExchangeLayout::Tiled } else { ExchangeLayout::Plain }
    }

    fn pattern(self, card: usize, step: usize, bytes: usize, loaded: bool) -> Vec<u8> {
        match self {
            Self::Tpc | Self::Edma => pattern(card,step,bytes),
            _ => mme::pattern(card,step,bytes,loaded),
        }
    }
}

/// Opt-in host phase reporting and 50 MHz MME CP0 entry/exit span capture for
/// joined `g2cf-net prog-exchange` reader runs (`--report`, `--device-span`,
/// `--steady-runs`). Defaults leave all existing CLI output and device commands unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JoinedReportOptions {
    /// Print `REPORT ...` host phase durations from [`ExchangeSession::run_report`].
    pub print_report: bool,
    /// Enable opt-in 50 MHz MME CP0 entry/exit timestamps via
    /// [`ExchangeSession::set_device_span_timestamps`] and print `DEVICE_SPAN ...`.
    pub device_span: bool,
    /// Number of consecutive verified launches per case (`1..=16`, default `1`).
    /// Run `0` executes the full audit; runs `1..steady_runs` exercise the steady-state
    /// clean audit without an intervening `run_local()` (with PDMA re-poisoning and
    /// full byte verification on every run).
    pub steady_runs: u32,
}

impl Default for JoinedReportOptions {
    fn default() -> Self {
        Self {
            print_report: false,
            device_span: false,
            steady_runs: 1,
        }
    }
}

#[derive(Clone,Copy)]
struct Trial {
    reader: Reader,
    paired: bool,
    load: bool,
    trace: CopyTrace,
    report: JoinedReportOptions,
}

#[derive(Clone,Copy,PartialEq,Eq)]
enum CopyTrace { Off, Workers, Gates(u64) }

impl CopyTrace {
    fn bytes(self) -> u64 {
        if let Self::Gates(bytes)=self {bytes} else {LOAD_BYTES}
    }

    fn gates(self) -> bool { matches!(self,Self::Gates(_)) }
}

const LOAD_BYTES: u64 = 8 << 20;
const COPY: Plan = Plan {kernel: Pointwise::Bf16Copy, unroll:1};

#[derive(Clone, Copy)]
struct Placement {
    wire: ExchangeMemory,
    data: Span,
    code: Span,
}

// Up to 512 steps x (8 transmit + 24 receive) x 4 B. The optional
// extra stock product is confined to runs of at most 12 steps.
const ROUTE_BYTES: u64 = 65536;

fn offline_owner(routes: Span) -> Result<CompactOwner> {
    Ok(CompactOwner {
        table:Arena::hbm((routes.address() & !0xfff_ffff) + (64<<20),512<<10)?.backing(),
        depth:128,caps:crate::runtime::compute::mme::pair::PROFILE_CAPS
            | g2cf_proto::mme_indirect::CAP_COMPACT_EARLY_END,
    })
}

const LOCAL_BYTES: u64 = 64 << 10;

/// Ordinary single-card work prepared before the join. The same prepared
/// program must still run and stay exact between the exchange programs.
struct Local {
    code: StagedKernel,
    input: ResidentBuffer,
    output: ResidentBuffer,
    program: PreparedDag,
    module: u8,
    runs: u32,
}

impl Local {
    fn prepare(card: &mut DagSession, module: u8, kernel: &Authenticated<'_>) -> Result<Self> {
        let code = card.stage_kernel(kernel)?;
        let input = card.alloc_hbm(LOCAL_BYTES)?;
        let output = card.alloc_hbm(LOCAL_BYTES)?;
        let rows = u32::try_from(LOCAL_BYTES/256)?;
        let program = card.prepare(|bind| Ok(vec![Node {
            op: Operation::Tpc(bind.tpc_launch(code,kernel,
                &[Tensor::dense(input.span(),&[128,rows])?,Tensor::dense(output.span(),&[128,rows])?],&[],
                IndexSpace {base:[0;5],grid:[1,rows,1,1,1],box_size:[1,rows.div_ceil(24),1,1,1],first_tpc:0},
                Cache::Prefetch)?),
            after: vec![],
        }]))?;
        Ok(Self {code,input,output,program,module,runs:0})
    }

    // A different byte per card and run, never the output poison.
    fn next(&mut self) -> Vec<u8> {
        self.runs = self.runs.wrapping_add(1);
        vec![(self.module << 5) | (self.runs % 31) as u8; LOCAL_BYTES as usize]
    }

    fn check(&self, got: &[u8], want: &[u8]) -> Result<()> {
        if got != want {
            return Err(format!("local TPC mismatch on module {} run {}",self.module,self.runs).into());
        }
        Ok(())
    }

    fn run_alone(&mut self, card: &mut DagSession) -> Result<()> {
        let want = self.next();
        card.exchange_upload(self.input.span(),&want)?;
        card.exchange_upload(self.output.span(),&vec![0xff;LOCAL_BYTES as usize])?;
        card.run(&self.program)?;
        self.check(&card.exchange_download(self.output.span())?,&want)
    }

    fn run_joined(&mut self, group: &mut ExchangeSession, card: usize) -> Result<()> {
        let want = self.next();
        group.upload(card,self.input.span(),&want)?;
        group.upload(card,self.output.span(),&vec![0xff;LOCAL_BYTES as usize])?;
        group.run_local(card,&self.program)?;
        self.check(&group.download(card,self.output.span())?,&want)
    }
}

struct Layout {
    code: Span,
    reader: Reader,
    routes: Option<Span>,
    identity: Option<Span>,
    mme_load: Option<Span>,
    input: Span,
    tx: Span,
    rx: Span,
    output: Span,
    ticks: Span,
    load: Option<(Span,Span)>,
}

fn at(s: Span, index: usize, bytes: u64) -> Result<Span> {
    Ok(s.subspan(index as u64 * bytes,bytes)?)
}

impl Layout {
    fn new(p: Placement, bytes: u32, steps: u32, peers: usize, trial: Trial) -> Result<Self> {
        let mut h = Arena::hbm(p.data.address(),p.data.bytes())?;
        let mut wire = Arena::hbm(p.wire.hbm.address(),p.wire.hbm.bytes())?;
        let load_bytes = trial.trace.bytes();
        let send = u64::from(bytes)*u64::from(steps);
        let recv = send * peers as u64;
        Ok(Self {
            code:p.code,
            reader:trial.reader,
            routes:None,
            identity: if (trial.load && trial.trace==CopyTrace::Off) || trial.reader.products() { Some(h.persistent(if trial.reader.compact() {2*mme::TILE} else {mme::TILE},128)?) } else {None},
            mme_load: if trial.load && trial.trace==CopyTrace::Off {Some(h.persistent(mme::TILE*u64::from(steps),128)?)} else {None},
            input:h.persistent(send,128)?, tx:wire.persistent(send,128)?,
            rx:wire.persistent(recv,128)?, output:h.persistent(recv,128)?,
            ticks:h.persistent(u64::from(steps)*256,128)?,
            load: if trial.load {
                Some((h.persistent(load_bytes,128)?,h.persistent(load_bytes*u64::from(steps),128)?))
            } else {None},
        })
    }
}

fn schedule(modules: &[u8], memory: &[ExchangeMemory], layouts: &[Layout],
    bytes: u32, steps: u32, paired: bool) -> Result<ExchangePlan> {
    schedule_on(modules,memory,layouts,bytes,steps,paired,ExchangeWaiter::Mme0)
}

fn schedule_on(modules: &[u8], memory: &[ExchangeMemory], layouts: &[Layout],
    bytes: u32, steps: u32, paired: bool, queue: ExchangeWaiter) -> Result<ExchangePlan> {
    let n = modules.len();
    let mut specs = vec![];
    for k in 0..steps as usize {
        let mut tx = vec![];
        let mut rx = vec![vec![None;n];n];
        for (c,l) in layouts.iter().enumerate() {
            tx.push(at(l.tx,k,u64::from(bytes))?);
            for (i,src) in (0..n).filter(|&p| p != c).enumerate() {
                rx[c][src] = Some(at(l.rx,k*(n-1)+i,u64::from(bytes))?);
            }
        }
        specs.push(ExchangeStepSpec::all_gather(tx,rx).with_active_lanes(7).with_waiter(queue));
    }
    let tx: Vec<_> = memory.iter().map(|m| m.dummy_tx).collect();
    let rx: Vec<_> = memory.iter().map(|m| m.dummy_rx).collect();
    let plan = ExchangePlan::build(modules,&specs,&tx,&rx,0)?.with_inter_step_barrier(true);
    Ok(if paired { plan.with_two_in_flight()? } else { plan })
}

fn graph<'a>(plan: &'a ExchangePlan, card: usize, l: &Layout, kernel: &'a Authenticated<'a>,
    loaded: bool) -> Result<(ExchangeGraph<'a>,Vec<u8>)> {
    let steps = plan.user_exchange_count();
    let paired = plan.is_two_in_flight();
    let mut buffers = vec![l.input,l.tx,l.rx,l.output,l.ticks];
    if let Some((src,dst)) = l.load { buffers.extend([src,dst]); }
    if l.reader.compact()!=l.routes.is_some() { return Err("missing or extraneous Compact routes".into()); }
    let mut routes = mme::Routes::new(l.routes,steps>12);
    buffers.extend(l.routes);
    buffers.extend(l.identity);
    buffers.extend(l.mme_load);
    let tile = |src: Span, dst: Span| -> Result<Operation> {
        let rows = u32::try_from(src.bytes()/256)?;
        Ok(Operation::Tpc(kernel.launch(&[src,dst,l.code],l.code,
            &[Tensor::dense(src,&[128,rows])?,Tensor::dense(dst,&[128,rows])?],&[],
            IndexSpace {base:[0;5],grid:[1,rows,1,1,1],box_size:[1,rows.div_ceil(24),1,1,1],first_tpc:0},
            Cache::Prefetch)?))
    };
    let copy = |src: Span,dst: Span| -> Result<Operation> {
        Ok(Operation::Edma(crate::packets::dag::EdmaTransfer::linear(
            src,dst,u32::try_from(src.bytes())?,crate::tpc::Element::Bf16)?))
    };
    let mut nodes = vec![];
    if l.reader == Reader::Tpc {
        nodes.push(Node {op:tile(l.input,l.tx)?,after:vec![]});
    }
    let signal = |k| -> Result<Operation> {
        Ok(Operation::ExternalSignal(plan.signal_op(card,k)?.with_timestamp(at(l.ticks,2*k,128)?)))
    };
    let wait = |k| -> Result<Operation> {
        Ok(Operation::ExternalWait(plan.wait_op(card,k)?.with_timestamp(at(l.ticks,2*k+1,128)?)))
    };
    let mut prev: Vec<_> = (0..nodes.len()).collect();
    let shard = l.tx.bytes()/steps as u64;
    let stride = l.rx.bytes()/steps as u64;
    for k in 0..steps {
        if l.reader == Reader::Edma {
            nodes.push(Node {op:copy(at(l.input,k,shard)?,at(l.tx,k,shard)?)?,after:prev});
            prev = vec![nodes.len()-1];
        } else if l.reader.products() {
            prev = routes.append(&mut nodes,at(l.input,k,shard)?,l.identity.ok_or("missing identity")?,
                at(l.tx,k,shard)?,&prev)?;
        }
        if !paired || k == 0 {
            nodes.push(Node {op:signal(k)?,after:prev});
            prev = vec![nodes.len()-1];
            if paired {
                nodes.push(Node {op:signal(1)?,after:prev});
                prev = vec![nodes.len()-1];
            }
        }
        if loaded {
            // Keep identical sibling order for both waiters. Only the eDMA
            // arrival can share the barrier with the independent product.
            let (src,dst) = l.load.ok_or("missing load buffers")?;
            if let Some(out) = l.mme_load {
                let bank = l.identity.ok_or("missing identity")?;
                routes.stock_load();
                mme::products(&mut nodes,src.subspan(0,mme::TILE)?,bank.subspan(bank.bytes()-mme::TILE,mme::TILE)?,
                    at(out,k,mme::TILE)?,&prev)?;
            }
            nodes.push(Node {op:tile(src,at(dst,k,src.bytes())?)?,after:prev.clone()});
        }
        nodes.push(Node {op:wait(k)?,after:prev});
        prev = vec![nodes.len()-1];
        if l.reader == Reader::Edma {
            nodes.push(Node {op:copy(at(l.rx,k,stride)?,at(l.output,k,stride)?)?,after:prev});
            prev = vec![nodes.len()-1];
        } else if l.reader.products() {
            prev = routes.append(&mut nodes,at(l.rx,k,stride)?,l.identity.ok_or("missing identity")?,
                at(l.output,k,stride)?,&prev)?;
        } else {
            // Exercise a real consumer on every step, including at cuts.
            nodes.push(Node {op:tile(at(l.rx,k,stride)?,at(l.output,k,stride)?)?,after:prev.clone()});
            if !paired { prev = vec![nodes.len()-1]; }
        }
    }
    plan.append_closing_nodes(card,&mut nodes,prev)?;
    Ok((ExchangeGraph {plan,nodes,buffers,reuse:vec![],kernels:vec![(l.code,kernel)]},routes.words))
}

fn pattern(src: usize, k: usize, bytes: usize) -> Vec<u8> {
    // Base 255 leaves the poison byte unavailable. Include both digits of
    // the sender/step in each word and vary the word with the byte offset.
    // Keep the original tags for the first four cards. Assign the
    // second group a separate 2048-step range.
    let tag = k * 4 + src%4 + (src/4)*2048;
    (0..bytes).map(|i| {
        let digit = if i & 1 == 0 { tag % 255 } else { tag / 255 };
        let offset = (i as u32).wrapping_mul(0x9e37_79b1).rotate_left(11);
        0xa5 ^ (1 + ((offset as usize + digit) % 255) as u8)
    }).collect()
}

fn check_time(deadline: Instant) -> Result<()> {
    check_not_stopped()?;
    if Instant::now() >= deadline { return Err("joined exchange deadline".into()); }
    Ok(())
}

fn prepare(s: &mut ExchangeSession, layouts: &[Layout], bytes: usize, steps: usize,
    loaded: bool, deadline: Instant) -> Result<()> {
    for (c,l) in layouts.iter().enumerate() {
        for k in 0..steps {
            check_time(deadline)?;
            s.upload(c,at(l.input,k,bytes as u64)?,&l.reader.pattern(c,k,bytes,loaded))?;
        }
        if let Some(b) = l.identity { s.upload(c,b,&mme::banks(l.reader.compact()))?; }
        for buf in [l.tx,l.rx,l.output] {
            let mut off = 0;
            while off < buf.bytes() {
                check_time(deadline)?;
                let len = (buf.bytes()-off).min(8<<20);
                s.upload(c,buf.subspan(off,len)?,&vec![0xa5;len as usize])?;
                off += len;
            }
        }
        s.upload(c,l.ticks,&vec![0xa5;l.ticks.bytes() as usize])?;
        if loaded {
            let (src,dst) = l.load.ok_or("missing load arena")?;
            if let Some(mme) = l.mme_load { s.upload(c,mme,&vec![0xd3;mme.bytes() as usize])?; }
            let load_bytes = src.bytes();
            s.upload(c,src,&vec![0x37;load_bytes as usize])?;
            for k in 0..steps {
                check_time(deadline)?;
                s.upload(c,at(dst,k,load_bytes)?,&vec![0xd3;load_bytes as usize])?;
            }
        }
    }
    Ok(())
}

fn repoison_outputs(
    s: &mut ExchangeSession,
    layouts: &[Layout],
    steps: usize,
    loaded: bool,
    deadline: Instant,
) -> Result<()> {
    for (c, l) in layouts.iter().enumerate() {
        for buf in [l.tx, l.rx, l.output] {
            let mut off = 0;
            while off < buf.bytes() {
                check_time(deadline)?;
                let len = (buf.bytes() - off).min(8 << 20);
                s.upload(c, buf.subspan(off, len)?, &vec![0xa5; len as usize])?;
                off += len;
            }
        }
        s.upload(c, l.ticks, &vec![0xa5; l.ticks.bytes() as usize])?;
        if loaded {
            let (src, dst) = l.load.ok_or("missing load arena")?;
            if let Some(mme) = l.mme_load {
                s.upload(c, mme, &vec![0xd3; mme.bytes() as usize])?;
            }
            let load_bytes = src.bytes();
            for k in 0..steps {
                check_time(deadline)?;
                s.upload(c, at(dst, k, load_bytes)?, &vec![0xd3; load_bytes as usize])?;
            }
        }
    }
    Ok(())
}

type MeasuredSteps = (Vec<CardClockStats>, Vec<(u32, u32)>);

fn measure(s: &mut ExchangeSession, layouts: &[Layout], cfg: &ProgExchangeConfig,
    bytes: usize, paired: bool, loaded: bool, deadline: Instant) -> Result<MeasuredSteps> {
    let mut stats = vec![];
    let mut sig_wait = vec![];
    let count = cfg.steps as usize;
    for (c,l) in layouts.iter().enumerate() {
        for k in 0..count {
            for (slot,src) in (0..layouts.len()).filter(|&src| src!=c).enumerate() {
                check_time(deadline)?;
                let pos = k*(layouts.len()-1)+slot;
                let got = s.download(c,at(l.output,pos,bytes as u64)?)?;
                let want = l.reader.pattern(src,k,bytes,loaded);
                if let Some(i) = got.iter().zip(&want).position(|(a,b)| a!=b) {
                    return Err(format!("{} mismatch card={c} peer={src} exchange={k} byte={i}",l.reader.name()).into());
                }
            }
            if loaded && let Some((src,dst)) = l.load
                && s.download(c,at(dst,k,src.bytes())?)?.iter().any(|&b| b!=0x37) {
                return Err(format!("TPC load mismatch on card {c} exchange {k}").into());
            }
        }
        if loaded && let Some(buf) = l.mme_load
            && s.download(c,buf)?.iter().any(|&b| b!=0x37) {
            return Err(format!("MME load mismatch on card {c}").into());
        }
        let raw = s.download(c,l.ticks)?;
        let (deltas,gaps) = if paired {
            let ticks = raw.chunks_exact(256).map(|pair| {
                decode_card_clock_samples_with_gaps(pair,1).map(|(v,_)|v[0])
            }).collect::<Result<Vec<_>>>()?;
            (ticks,vec![])
        } else { decode_card_clock_samples_with_gaps(&raw,count)? };
        let summary = CardClockStats::from_samples(&deltas,&gaps)?;
        let start = u32::from_le_bytes(raw[..4].try_into().unwrap());
        let end = u32::from_le_bytes(raw[(count-1)*256+128..][..4].try_into().unwrap());
        let span = end.wrapping_sub(start);
        if span == 0 || span > 50_000_000 { return Err("invalid chain duration".into()); }
        let rate = bytes as f64 * count as f64 / (f64::from(span)*20.0);
        let label = format!("mod{}_{}_{}B_{}",cfg.modules[c],l.reader.name(),bytes,if loaded {"loaded"} else {"idle"});
        println!("{}",summary.format_lines(&label));
        println!("CASE {label} steps={count} per_peer_GB_s={rate:.3} chain_ticks={span} mismatches=0");
        stats.push(summary);
        sig_wait.push((start, end));
    }
    Ok((stats, sig_wait))
}

fn case(cfg: &ProgExchangeConfig, bytes: u32, trial: Trial, queue: ExchangeWaiter,
    placement: &[Placement], mut session: Option<&mut ExchangeSession>, deadline: Instant) -> Result<Vec<(usize,usize)>> {
    let mut reservations = vec![];
    let Trial { reader,paired,load,trace,report: report_opts } = trial;
    let load_bytes = trace.bytes();
    let trace_copy = trace!=CopyTrace::Off;
    let name = reader.name();
    let tiled = reader.tiled();
    let memory: Vec<_> = placement.iter().map(|p| p.wire).collect();
    let mut layouts = placement.iter().map(|&p| Layout::new(p,bytes,cfg.steps,memory.len()-1,trial))
        .collect::<Result<Vec<_>>>()?;
    if reader.compact() {
        for (c,l) in layouts.iter_mut().enumerate() {
            l.routes = Some(match session.as_deref_mut() {
                Some(s) => s.alloc_compact_routes(c,ROUTE_BYTES)?.span(),
                None => Arena::hbm(0x1001_6003_8010_0000,ROUTE_BYTES)?.backing(),
            });
        }
    }
    let plan = schedule_on(&cfg.modules,&memory,&layouts,bytes,cfg.steps,paired,queue)?;
    let text = COPY.emit()?;
    let kernel = COPY.authenticate(Kernel::binary(&text)?)?;
    let mut idle = vec![];
    for &loaded in if load { &[false,true][..] } else { &[false][..] } {
        let (graphs,words): (Vec<_>,Vec<_>) = layouts.iter().enumerate().map(|(c,l)| graph(&plan,c,l,&kernel,loaded))
            .collect::<Result<Vec<_>>>()?.into_iter().unzip();
        let Some(s) = session.as_deref_mut() else {
            let cmd = session::model::commands(memory.len())?;
            let mut needed = (0,0);
            for (c,g) in graphs.iter().enumerate() {
                let dag = if let Some(r) = layouts[c].routes {
                    g.compile_routed(c,memory[c],cmd,offline_owner(r)?,reader.layout())?
                } else {
                    g.compile_in(c,memory[c],cmd,placement[c].data,placement[c].code,tiled)?
                };
                needed.0 = needed.0.max(dag.command_pages());
                if trace_copy && loaded {
                    session::trace::preflight(&dag,cfg.steps as usize,trace.gates())?;
                    let extra = if trace.gates() {2 * cfg.steps as usize} else {0};
                    needed.1 = needed.1.max(dag.worker_pages()+extra);
                }
                if report_opts.device_span {
                    let scratch = Arena::hbm(
                        0x1001_6000_57f0_0000,
                        crate::packets::dag::Dag::EXCHANGE_SPAN_PAGES as u64 * 4096,
                    )?
                    .backing();
                    let marked = dag.exchange_span_markers(scratch)?;
                    marked.exchange_window_increments(128)?;
                    needed.1 = needed.1.max(crate::packets::dag::Dag::EXCHANGE_SPAN_PAGES);
                }
                if cfg.dry_run {
                    let windows = dag.exchange_window_increments(128)?.len();
                    let pages = dag.command_pages();
                    println!("DRY_RUN waiter={name} card={} bytes={bytes} steps={} paired={paired} loaded={loaded} credits={} digest={:016x} tiled={tiled} windows={windows} pages={pages}",
                        cfg.modules[c],cfg.steps,dag.increments(),plan.schedule_digest());
                }
            }
            if cfg.dry_run
                && (report_opts.print_report || report_opts.device_span || report_opts.steady_runs > 1)
            {
                println!(
                    "DRY_RUN report={} device_span={} steady_runs={}",
                    report_opts.print_report, report_opts.device_span, report_opts.steady_runs
                );
            }
            reservations.push(needed);
            continue;
        };
        prepare(s,&layouts,bytes as usize,cfg.steps as usize,loaded,deadline)?;
        check_time(deadline)?;
        for (c,l) in layouts.iter().enumerate() {
            if let Some(r) = l.routes {
                let span = r.subspan(0,words[c].len() as u64)?;
                s.upload(c,span,&words[c])?;
                if s.download(c,span)?!=words[c] { return Err("Compact route readback mismatch".into()); }
            }
        }
        if tiled { s.register_tiled(0,&graphs)?; } else { s.register(0,&graphs)?; }
        check_time(deadline)?;
        if report_opts.device_span {
            s.set_device_span_timestamps(true)?;
        }
        let mut last_results = vec![];
        for iter in 0..report_opts.steady_runs {
            if iter > 0 {
                repoison_outputs(s, &layouts, cfg.steps as usize, loaded, deadline)?;
                check_time(deadline)?;
            }
            let maybe_report = if trace_copy && loaded {
                s.run_copy_trace(0,&layouts.iter().map(|l| l.ticks).collect::<Vec<_>>(),trace.gates())?;
                None
            } else if report_opts.print_report || report_opts.device_span {
                Some(s.run_report(0)?)
            } else {
                s.run(0)?;
                None
            };
            for (module,stats) in cfg.modules.iter().zip(s.queue_stats()) {
                println!("QUEUE mod={module} windows={} empty_refills={} peak_credits={} peak_bytes={}",
                    stats.submissions,stats.empty_refills,stats.peak_credits,stats.peak_ring_bytes);
            }
            if let Some(ref rep) = maybe_report {
                let audit = if iter == 0 { "full" } else { "steady" };
                println!("REPORT iter={iter} audit={audit} {}", rep.format_host_line());
            }
            let (results, sig_wait) = measure(s,&layouts,cfg,bytes as usize,paired,loaded,deadline)?;
            if let Some(ref rep) = maybe_report
                && let (Some(spans), Some(pairs)) =
                    (&rep.device_span_ticks, &rep.device_entry_exit_ticks)
            {
                for (((&module, &span_ticks), &(entry_tick, exit_tick)), &(sig0, wait_last)) in cfg
                    .modules
                    .iter()
                    .zip(spans)
                    .zip(pairs)
                    .zip(&sig_wait)
                {
                    let entry_to_sig0_us = f64::from(sig0.wrapping_sub(entry_tick)) / 50.0;
                    let wait_last_to_exit_us = f64::from(exit_tick.wrapping_sub(wait_last)) / 50.0;
                    println!(
                        "DEVICE_SPAN iter={iter} mod={module} entry_tick={entry_tick} exit_tick={exit_tick} span_ticks={span_ticks} span_us={:.2} entry_to_sig0_us={entry_to_sig0_us:.2} wait_last_to_exit_us={wait_last_to_exit_us:.2}",
                        span_ticks as f64 / 50.0
                    );
                }
            }
            last_results = results;
        }
        if report_opts.device_span {
            s.set_device_span_timestamps(false)?;
        }
        if !loaded { idle = last_results; continue; }
        for ((a,b),module) in idle.iter().zip(last_results).zip(&cfg.modules) {
            let mme_bytes = if trace_copy {0} else {mme::TILE};
            println!("LOAD mod={module} bytes={bytes} idle_p50_p99_max_us={:.2}/{:.2}/{:.2} loaded_p50_p99_max_us={:.2}/{:.2}/{:.2} load_copy_B={load_bytes} mme_output_B={mme_bytes}",
                a.p50_us(),a.p99_us(),a.max_us(),b.p50_us(),b.p99_us(),b.max_us());
        }
    }
    Ok(reservations)
}

/// Joined compute eDMA writes the send buffers, then reads each arrival
/// into a separate output. The legacy standalone wire test is unchanged.
pub fn run_dag_edma_exchange(cfg: ProgExchangeConfig, load: bool) -> Result<u8> {
    ExchangeScale::Standard.run_dag_edma_exchange(cfg,load)
}

/// TPC qualification. Symmetric traffic, no fault injection. Dry mode lowers
/// each graph on synthetic allocations before returning without device access.
pub fn run_tpc_exchange(cfg: ProgExchangeConfig, paired: bool, load: bool) -> Result<u8> {
    ExchangeScale::Standard.run_tpc_exchange(cfg,paired,load)
}

/// Compare idle with only an 8 MiB TPC copy per wait. Record all
/// 24 rank intervals on the same clock as the trigger and arrival.
pub fn run_tpc_load_trace(cfg: ProgExchangeConfig) -> Result<u8> {
    ExchangeScale::Standard.run_tpc_load_trace(cfg)
}

/// Add CP0 queue timestamps bracketing the TPC relay and the already-ready
/// dependency gate just before the arrival arm. Compare 2 and 8 MiB copies.
pub fn run_arrival_trace(cfg: ProgExchangeConfig, mib: u32) -> Result<u8> {
    ExchangeScale::Standard.run_arrival_trace(cfg,mib)
}

/// Stock MME qualification. Each step uses paired BF16 identity products
/// for all send and receive tiles. Select either ordinary or tiled lists.
/// Loaded runs include an independent MME product and TPC HBM traffic.
pub fn run_mme_exchange(cfg: ProgExchangeConfig, tiled: bool, load: bool) -> Result<u8> {
    ExchangeScale::Standard.run_mme_exchange(cfg,tiled,load)
}

/// Routed BF16 producer and reader trains. Requires the verified Compact
/// and network images together. The loaded case includes stock passthrough.
pub fn run_compact_exchange(cfg: ProgExchangeConfig, tiled: bool, load: bool) -> Result<u8> {
    ExchangeScale::Standard.run_compact_exchange(cfg,tiled,load)
}

impl ExchangeScale {
    /// Joined compute eDMA writes the send buffers, then reads each arrival
    /// into a separate output. The legacy standalone wire test is unchanged.
    pub fn run_dag_edma_exchange(self, cfg: ProgExchangeConfig, load: bool) -> Result<u8> {
        run(self,cfg,Trial {reader:Reader::Edma,paired:false,load,trace:CopyTrace::Off,report:JoinedReportOptions::default()})
    }

    /// TPC qualification. Symmetric traffic, no fault injection. Dry mode lowers
    /// each graph on synthetic allocations before returning without device access.
    pub fn run_tpc_exchange(self, cfg: ProgExchangeConfig, paired: bool, load: bool) -> Result<u8> {
        run(self,cfg,Trial {reader:Reader::Tpc,paired,load,trace:CopyTrace::Off,report:JoinedReportOptions::default()})
    }

    /// Compare idle with only an 8 MiB TPC copy per wait. Record all
    /// 24 rank intervals on the same clock as the trigger and arrival.
    pub fn run_tpc_load_trace(self, cfg: ProgExchangeConfig) -> Result<u8> {
        run(self,cfg,Trial {reader:Reader::Tpc,paired:false,load:true,trace:CopyTrace::Workers,report:JoinedReportOptions::default()})
    }

    /// Add CP0 queue timestamps bracketing the TPC relay and the already-ready
    /// dependency gate just before the arrival arm. Compare 2 and 8 MiB copies.
    pub fn run_arrival_trace(self, cfg: ProgExchangeConfig, mib: u32) -> Result<u8> {
        if !matches!(mib,2|8) {return Err("arrival trace copy must be 2 or 8 MiB".into());}
        run(self,cfg,Trial {reader:Reader::Tpc,paired:false,load:true,trace:CopyTrace::Gates(u64::from(mib)<<20),report:JoinedReportOptions::default()})
    }

    /// Stock MME qualification. Each step uses paired BF16 identity products
    /// for all send and receive tiles. Select either ordinary or tiled lists.
    /// Loaded runs include an independent MME product and TPC HBM traffic.
    pub fn run_mme_exchange(self, cfg: ProgExchangeConfig, tiled: bool, load: bool) -> Result<u8> {
        run(self,cfg,Trial { reader:if tiled {Reader::MmeTiled} else {Reader::MmePlain},paired:false,load,trace:CopyTrace::Off,report:JoinedReportOptions::default() })
    }

    /// Routed BF16 producer and reader trains. Requires the verified Compact
    /// and network images together. The loaded case includes stock passthrough.
    pub fn run_compact_exchange(self, cfg: ProgExchangeConfig, tiled: bool, load: bool) -> Result<u8> {
        run(self,cfg,Trial {reader:if tiled {Reader::CompactTiled} else {Reader::CompactPlain},paired:false,load,trace:CopyTrace::Off,report:JoinedReportOptions::default()})
    }

    /// Opt-in joined reader entry point with [`JoinedReportOptions`] (`--report`,
    /// `--device-span`, `--steady-runs`).
    pub fn run_joined_exchange_reported(
        self,
        cfg: ProgExchangeConfig,
        waiter: &str,
        mme_plain: bool,
        paired: bool,
        load: bool,
        report: JoinedReportOptions,
    ) -> Result<u8> {
        run(self,cfg,waiter::trial(waiter,mme_plain,paired,load,report)?)
    }
}

fn run(scale: ExchangeScale, cfg: ProgExchangeConfig, trial: Trial) -> Result<u8> {
    run_on(scale,cfg,trial,ExchangeWaiter::Mme0)
}

fn run_on(scale: ExchangeScale, cfg: ProgExchangeConfig, trial: Trial, queue: ExchangeWaiter) -> Result<u8> {
    let Trial { reader,paired,load,trace,report: _ } = trial;
    let load_bytes = trace.bytes();
    let trace_copy = trace!=CopyTrace::Off;
    let name = reader.name();
    if reader.products() && cfg.sizes.iter().any(|&b| b>65536) {
        return Err("MME qualification supports at most 65536 bytes per peer".into());
    }
    if !matches!(cfg.mode, ExchangeMode::BothWays|ExchangeMode::AllToAll)
        || !cfg.wait_armed || cfg.pace_us != 0 || cfg.prog_sha.is_some() {
        return Err("joined reader requires both-ways or all-to-all, pre-arm, pinned firmware and zero pacing".into());
    }
    if (paired && (cfg.steps != 2 || load)) || (load && cfg.steps > 12) {
        return Err("paired runs require exactly two steps and no load, load runs at most 12 steps".into());
    }
    if cfg.sizes.is_empty() || cfg.sizes.iter().any(|&b| !(256..=MAX_EXCHANGE_BYTES).contains(&b) || !b.is_multiple_of(256)) {
        return Err("joined reader sizes must be positive 256-byte multiples up to the reader limit".into());
    }
    // Reuse exactly the topology and lease admission of the wire test.
    ProgExchangePlan::build_for_scale(&ProgExchangeConfig {sizes:vec![4096],..cfg.clone()},scale)?;
    let max = u64::from(*cfg.sizes.iter().max().unwrap());
    // Only TX and RX need a NIC lease. Keep the producer input, TPC
    // outputs, timestamps and load traffic in ordinary resident storage.
    let wire = (max * u64::from(cfg.steps) * cfg.modules.len() as u64).next_multiple_of(4096);
    let data = (wire + 256*u64::from(cfg.steps)
        + if reader.compact() {2*mme::TILE} else if reader.products() || (load && !trace_copy) {mme::TILE} else {0}
        + if load && !trace_copy {mme::TILE*u64::from(cfg.steps)} else {0}
        + if load {load_bytes*(u64::from(cfg.steps)+1)} else {0}).next_multiple_of(1<<20);
    let budget = u32::try_from(wire).map_err(|_|"wire buffers exceed 32-bit per-card lease")?;
    let config = DagConfig {hbm_bytes:data+(1<<20),..Default::default()};
    DagSession::check_exchange_capacity(config,budget,reader.compact(),scale)?;
    let deadline = Instant::now()+Duration::from_secs(cfg.timeout_secs);
    {
        // Reject over-credit and oversized command images before opening a card.
        let p = Placement {
            wire: ExchangeMemory::offline_for_cards(
                Arena::hbm(0x1001_6001_8000_0000,wire+session::PREFIX)?.backing(),cfg.modules.len())?,
            data: Arena::hbm(0x1001_6004_8000_0000,data)?.backing(),
            code: Arena::hbm(0x1001_6000_5400_0000,KERNEL_BYTES)?.backing(),
        };
        let mut pages = vec![];
        for &bytes in &cfg.sizes {
            pages.extend(case(&cfg,bytes,trial,queue,&vec![p;cfg.modules.len()],None,deadline)?);
        }
        DagSession::check_qualification_pages(config,&pages)?;
        if cfg.dry_run {
            println!("DRY_RUN tables_MiB={} command_pool_MiB={} lease_B={} resident_pages=checked",
                scale.table_bytes()>>20,session::COMMAND_POOL>>20,wire+session::PREFIX);
            return Ok(EXIT_PASS);
        }
    }
    joined(&cfg,name,budget,(config,scale),deadline,reader.compact(),|session,local| {
        let mut placement = vec![];
        for (c,work) in local.iter().enumerate() {
            placement.push(Placement {wire:session.memory()[c],
                data:session.alloc_hbm(c,data)?.span(),code:work.code.span()});
        }
        // Switch between ordinary and exchange programs around every case.
        for &bytes in &cfg.sizes {
            for (c,work) in local.iter_mut().enumerate() { work.run_joined(session,c)?; }
            case(&cfg,bytes,trial,queue,&placement,Some(session),deadline)?;
            check_time(deadline)?;
        }
        for (c,work) in local.iter_mut().enumerate() { work.run_joined(session,c)?; }
        println!("LOCAL cards={} runs_per_card={} mismatches=0",local.len(),local[0].runs);
        Ok(())
    })
}

fn joined(cfg: &ProgExchangeConfig, name: &str, budget: u32, (config,scale): (DagConfig,ExchangeScale),
    deadline: Instant, compact: bool,
    execute: impl FnOnce(&mut ExchangeSession,&mut [Local]) -> Result<()>) -> Result<u8> {
    let text = COPY.emit()?;
    let kernel = COPY.authenticate(Kernel::binary(&text)?)?;
    verify_reader_images(cfg.modules.len(),compact)?;
    let opened = (|| -> Result<_> {
        // A long job must not extend the time allowed for opening the cards.
        let deadline = deadline.min(Instant::now()+Duration::from_secs(cfg.timeout_secs));
        let mut cards = vec![];
        let mut local = vec![];
        for &module in &cfg.modules {
            check_time(deadline)?;
            cards.push(DagSession::open_exchange_for_scale(module,config,budget,scale)?);
        }
        for (&module,card) in cfg.modules.iter().zip(&mut cards) {
            check_time(deadline)?;
            let work = card.qualify_before_join(deadline.saturating_duration_since(Instant::now()), |card| {
                let mut work = Local::prepare(card,module,&kernel)?;
                check_time(deadline)?;
                work.run_alone(card)?;
                Ok(work)
            })?;
            local.push(work);
        }
        check_time(deadline)?;
        Ok((ExchangeSession::join(cards,cfg.timeout_secs)?,local))
    })();
    let (mut session,mut local) = match opened {
        Ok(opened) => opened,
        Err(e) => {
            eprintln!("{name} open failed: {e}");
            return Ok(if e.to_string().contains("NOT_DRAINED") {EXIT_NOT_DRAINED} else {EXIT_HW_ERROR});
        }
    };
    session.limit_deadline(deadline);
    let result = execute(&mut session,&mut local);
    if let Err(e) = &result { eprintln!("{name} exchange failed: {e}"); }
    let closed = session.close();
    if let Err(e) = closed {
        eprintln!("{name} close failed: {e}");
        return Ok(if e.to_string().contains("NOT_DRAINED") {EXIT_NOT_DRAINED} else {EXIT_HW_ERROR});
    }
    if let Err(e) = result {
        // A spent time budget ends between launches, with nothing armed.
        if e.to_string().starts_with("INCOMPLETE") {
            println!("DRAIN status=DRAINED\nVERDICT status=INCOMPLETE waiter={name}");
            return Ok(EXIT_INCOMPLETE);
        }
        return Ok(if e.to_string().contains("NOT_DRAINED") {EXIT_NOT_DRAINED}
            else if e.to_string().contains("mismatch") {EXIT_FAIL} else {EXIT_HW_ERROR});
    }
    println!("DRAIN status=DRAINED\nVERDICT status=PASS waiter={name} mismatches=0");
    Ok(EXIT_PASS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qualified_layout_preserves_small_group_schedule_digests() -> Result<()> {
        let trial = Trial {reader:Reader::Tpc,paired:false,load:false,trace:CopyTrace::Off,report:JoinedReportOptions::default()};
        for (n,digests) in [(2,[0xc3c3fa631353e3cc,0x4f419d1e283b4b8a]),
            (3,[0xefbcb36e7dcc67bf,0x34d559385cf3c207]),(4,[0x293c6b75af17613b,0x5ad5f6ee2d4b537a])] {
            let modules = (0..n as u8).collect::<Vec<_>>();
            let allocation = Arena::hbm(0x1001_6001_8000_0000,session::PREFIX+57344*8*n as u64)?.backing();
            let wire = ExchangeMemory::offline_for_cards(allocation,n)?;
            assert_eq!(wire.dummy_rx,ExchangeMemory::offline(allocation)?.dummy_rx);
            let placement = Placement {wire,data:Arena::hbm(0x1001_6004_8000_0000,8<<20)?.backing(),
                code:Arena::hbm(0x1001_6000_5400_0000,KERNEL_BYTES)?.backing()};
            for (bytes,digest) in [14336,57344].into_iter().zip(digests) {
                let layouts = (0..n).map(|_| Layout::new(placement,bytes,8,n-1,trial)).collect::<Result<Vec<_>>>()?;
                assert_eq!(schedule(&modules,&vec![wire;n],&layouts,bytes,8,false)?.schedule_digest(),digest);
            }
        }
        Ok(())
    }

    #[test]
    fn all_sender_step_tags_are_distinct_and_never_poison() {
        let mut tags = std::collections::BTreeSet::new();
        let mut products = std::collections::BTreeSet::new();
        for src in 0..8 {
            for k in 0..512 {
                let bytes = pattern(src,k,256);
                assert!(!bytes.contains(&0xa5));
                assert!(tags.insert([bytes[0],bytes[1]]));
                for load in [false,true] {
                    assert!(products.insert(mme::pattern(src,k,2,load)));
                }
            }
        }
    }

    #[test]
    fn load_packet_order_for_tpc_and_mme_readers() -> Result<()> {
        use crate::packets::Group;
        let text = COPY.emit()?;
        let kernel = COPY.authenticate(Kernel::binary(&text)?)?;
        let cmd = Arena::hbm(0x1001_6000_5000_0000,1<<20)?.backing();
        let wire = ExchangeMemory::offline(Arena::hbm(0x1001_6001_8000_0000,8<<20)?.backing())?;
        let placement = Placement {wire,data:Arena::hbm(0x1001_6004_8000_0000,128<<20)?.backing(),
            code:Arena::hbm(0x1001_6000_5400_0000,KERNEL_BYTES)?.backing()};
        for reader in [Reader::Tpc,Reader::MmePlain,Reader::MmeTiled] {
            for bytes in [14336,57344] {
                let trial = Trial { reader, paired:false,load:true,trace:CopyTrace::Off,report:JoinedReportOptions::default() };
                let layouts = (0..4).map(|_| Layout::new(placement,bytes,2,3,trial)).collect::<Result<Vec<_>>>()?;
                let plan = schedule(&[0,1,2,3],&[wire;4],&layouts,bytes,2,false)?;
                let (mut g,_) = graph(&plan,0,&layouts[0],&kernel,true)?;
                for previous in [false,true] {
                    let waits: Vec<_> = g.nodes.iter().enumerate().filter_map(|(i,n)|
                        matches!(n.op,Operation::ExternalWait(_)).then_some(i)).collect();
                    if previous {
                        // The original loaded order put the copy first. Both
                        // nodes are siblings and have no later readers.
                        for &i in &waits { g.nodes.swap(i-1,i-2); }
                    }
                    let d = g.compile_in(0,wire,cmd,placement.data,placement.code,reader.tiled())?;
                    for (k,&wait) in waits.iter().enumerate() {
                        let pos = |node| (0..d.increments() as usize).find(|&i|
                            d.dispatch_nodes(i).is_some_and(|ids| ids.contains(&node))).unwrap();
                        let product = pos(wait-if previous {1} else {2});
                        let copy = pos(wait-if previous {2} else {1});
                        let arrival = pos(wait);
                        let lists = d.exchange_lists(arrival)?;
                        let gate = lists.iter().find(|l| l.group==Group::Mme).unwrap();
                        assert!(gate.contexts.is_empty());
                        let addr = layouts[0].ticks.address()+256*k as u64+128;
                        assert!(gate.programs[0][0].windows(3).any(|w|
                            w==[PKT_TS_MB_CTL,addr as u32,(addr>>32) as u32]));
                        assert!(d.exchange_lists(product)?.iter().any(|l| l.group==Group::Mme && !l.contexts.is_empty()));
                        assert!(d.exchange_lists(copy)?.iter().any(|l| l.group==Group::Tpc && !l.contexts.is_empty()));
                        assert!(product<arrival);
                        if previous && reader.tiled() {
                            assert_eq!(copy,product);
                            assert_eq!(arrival,product+1);
                        } else if previous {
                            assert_eq!((copy+2,product+2),(product,arrival));
                        } else {
                            assert_eq!(copy,arrival);
                        }
                        println!("{} tiled={} old={previous} bytes={bytes} step={k} copy={copy} product={product} wait={arrival}",
                            reader.name(),reader.tiled());
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn stock_qualification_replays_the_live_graphs() -> Result<()> {
        use Reader::*;
        replay_readers(&[
            (Edma,5,3,256,false,false), (Tpc,6,2,256,false,false), (MmeTiled,7,2,256,false,false),
            (Edma,8,512,256,false,false), (Tpc,8,2,256,true,false), (MmeTiled,8,3,256,false,false),
            (Edma,2,512,256,false,false), (MmeTiled,2,145,256,false,false),
            (MmePlain,2,133,256,false,false), (CompactTiled,4,145,256,false,false),
            (CompactPlain,2,133,256,false,false),
            (Edma,2,3,256,false,false), (Edma,4,3,57344,false,false), (Edma,2,2,14336,false,true),
            (Tpc,2,2,14336,false,true), (Tpc,2,2,57344,false,true), (Tpc,2,2,256,true,false), (Tpc,4,3,256,false,false),
            (Tpc,2,512,256,false,false), (Tpc,2,2,256,false,true),
            (MmePlain,2,3,14336,false,false), (MmePlain,2,2,4096,false,true),
            (CompactPlain,2,3,14336,false,false), (CompactPlain,2,2,4096,false,true),
            (CompactTiled,4,3,57344,false,false), (CompactTiled,2,2,14336,false,true),
            (MmeTiled,4,3,57344,false,false), (MmeTiled,2,2,14336,false,true),
        ], ExchangeWaiter::Mme0)
    }

    pub(super) fn replay_readers(cases: &[(Reader,usize,u32,u32,bool,bool)], queue: ExchangeWaiter) -> Result<()> {
        use Reader::*;
        let text = COPY.emit()?;
        let kernel = COPY.authenticate(Kernel::binary(&text)?)?;
        for &(reader,n,steps,bytes,paired,loaded) in cases {
            let modules: Vec<_> = (0..n as u8).collect();
            let size = if loaded {32 << 20} else if n>4 {5 << 20} else {4 << 20};
            let m = ExchangeMemory::offline_for_cards(Arena::hbm(0x1001_6001_8000_0000,size)?.backing(),n)?;
            let memory = vec![m;n];
            let p = Placement {
                wire: ExchangeMemory::offline_for_cards(
                    Arena::hbm(m.hbm.address()-session::PREFIX,2<<20)?.backing(),n)?,
                code: m.hbm.subspan(1<<20,KERNEL_BYTES)?,
                data: m.hbm.subspan(2<<20,m.hbm.bytes()-(2<<20))?,
            };
            let trace_copy = reader==Tpc && loaded && bytes>=14336;
            let trace = if trace_copy {CopyTrace::Gates(if bytes==14336 {8<<20} else {2<<20})} else {CopyTrace::Off};
            let mut layouts = (0..n).map(|_| Layout::new(p,bytes,steps,n-1,Trial {reader,paired,load:loaded,trace,report:JoinedReportOptions::default()}))
                .collect::<Result<Vec<_>>>()?;
            let routes = m.hbm.subspan((2<<20)-ROUTE_BYTES,ROUTE_BYTES)?;
            if reader.compact() { for l in &mut layouts { l.routes=Some(routes); } }
            let plan = schedule_on(&modules,&memory,&layouts,bytes,steps,paired,queue)?;
            let (graphs,words): (Vec<_>,Vec<_>) = layouts.iter().enumerate().map(|(c,l)| graph(&plan,c,l,&kernel,loaded))
                .collect::<Result<Vec<_>>>()?.into_iter().unzip();
            let mut data = vec![vec![0xa5;m.hbm.bytes() as usize];n];
            let range = |s: Span| {
                let start = (s.address()-m.hbm.address()) as usize;
                start..start+s.bytes() as usize
            };
            for (c,l) in layouts.iter().enumerate() {
                for k in 0..steps as usize {
                    let src = at(l.input,k,u64::from(bytes))?;
                    data[c][range(src)].copy_from_slice(&reader.pattern(c,k,bytes as usize,loaded));
                }
                if let Some((src,_)) = l.load { data[c][range(src)].fill(0x37); }
                if let Some(b) = l.identity { data[c][range(b)].copy_from_slice(&mme::banks(reader.compact())); }
                if let Some(r) = l.routes {
                    data[c][range(r)][..words[c].len()].copy_from_slice(&words[c]);
                }
            }
            if steps>=133 {
                let cmd = session::model::commands(n)?;
                let dag = if reader.compact() {
                    graphs[0].compile_routed(0,m,cmd,offline_owner(routes)?,reader.layout())?
                } else {
                    graphs[0].compile_in(0,m,cmd,m.hbm,m.hbm,reader.tiled())?
                };
                assert!(dag.command_pages()>256);
                if queue == ExchangeWaiter::ComputeEdma(0) {
                    assert_eq!(dag.edma_counters()[1], steps);
                    assert!(dag.exchange_window_increments(128)?.len()>1);
                    let budget = plan.sob_budget(reader==Edma);
                    assert_eq!(budget.compute_monitors_used,7);
                    assert_eq!(budget.max_compute_edma_sob_value, dag.edma_counter());
                    assert!(budget.is_valid());
                }
                if reader==CompactTiled { assert!(dag.windows.len()>1); }
                session::model::stop_in_window(&dag,&graphs[0],m,data[0].clone(),kernel.digest())?;
            }
            if trace_copy {
                session::model::stalled_copy(&graphs[0],m,layouts[0].ticks,kernel.digest(),
                    &mut data[0].clone(),steps as usize)?;
            }
            if reader.compact() {
                ExchangeGraph::replay_routed(&graphs,&memory,&mut data,&vec![offline_owner(routes)?;n],reader.layout())?;
            } else if reader==Edma && n==8 && steps==512 {
                let commands = session::model::commands(n)?;
                let dags = graphs.iter().enumerate().map(|(c,g)| g.compile_in(c,m,commands,m.hbm,m.hbm,false))
                    .collect::<Result<Vec<_>>>()?;
                let mut history = session::model::History::default();
                ExchangeGraph::replay_session(&graphs,&memory,&mut data,&dags,&mut vec![vec![];n],&mut history)?;
                history.audit(168,512)?;
                assert_eq!(history.peak,[0,5120,32,1,21]);
            } else if reader==MmeTiled {
                ExchangeGraph::replay_tiled(&graphs,&memory,&mut data)?;
            } else {
                ExchangeGraph::replay(&graphs,&memory,&mut data)?;
            }
            for (c,l) in layouts.iter().enumerate() {
                for k in 0..steps as usize {
                    for (i,src) in (0..n).filter(|&src| src!=c).enumerate() {
                        let dst = at(l.output,k*(n-1)+i,u64::from(bytes))?;
                        assert_eq!(data[c][range(dst)],reader.pattern(src,k,bytes as usize,loaded));
                    }
                }
                if let Some((_,dst)) = l.load {
                    assert!(data[c][range(dst)].iter().all(|&x| x==0x37));
                    if let Some(out) = l.mme_load {
                        assert!(data[c][range(out)].iter().all(|&x| x==0x37));
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn long_matrix_trains_fit_the_joined_graph_and_route_budgets() -> Result<()> {
        let cfg = ProgExchangeConfig {mode:ExchangeMode::AllToAll,modules:vec![0,1,2,3],
            sizes:vec![14336,57344],steps:145,dry_run:true,..Default::default()};
        assert_eq!(run_compact_exchange(cfg.clone(),true,false)?,EXIT_PASS);
        assert_eq!(run_mme_exchange(cfg,true,false)?,EXIT_PASS);
        Ok(())
    }

    #[test]
    fn stock_qualification_refuses_unsupported_inputs_offline() {
        let cfg = ProgExchangeConfig {
            mode: ExchangeMode::AllToAll, modules: vec![0,1], sizes: vec![4096],
            dry_run: true, steps: 3, ..Default::default()
        };
        for n in 5..=8 {
            let only_offline = ProgExchangeConfig {modules:(0..n).collect(),..cfg.clone()};
            assert!(run_tpc_exchange(only_offline,false,false).is_err());
        }
        assert!(run_mme_exchange(ProgExchangeConfig {steps:513,..cfg.clone()},true,false).is_err());
        assert!(run_mme_exchange(ProgExchangeConfig {sizes:vec![65536+256],..cfg.clone()},true,false).is_err());
        assert!(run_mme_exchange(ProgExchangeConfig {steps:8,sizes:vec![57344],..cfg.clone()},false,false).is_ok());
        assert!(run_tpc_exchange(cfg.clone(),true,false).is_err());
        assert!(run_tpc_exchange(ProgExchangeConfig {steps: 13,..cfg.clone()},false,true).is_err());
        assert!(run_tpc_exchange(ProgExchangeConfig {sizes: vec![257],..cfg.clone()},false,false).is_err());
        assert!(run_tpc_exchange(ProgExchangeConfig {mode: ExchangeMode::OneWay,..cfg},false,false).is_err());
    }

    #[test]
    fn joined_exchange_reported_dry_run_validates_all_readers_and_rejects_bad_options() -> Result<()> {
        let cfg = ProgExchangeConfig {
            mode: ExchangeMode::AllToAll,
            modules: vec![0, 1],
            sizes: vec![4096],
            dry_run: true,
            steps: 4,
            ..Default::default()
        };
        let opts = JoinedReportOptions {
            print_report: true,
            device_span: true,
            steady_runs: 3,
        };
        for (waiter, plain) in [
            ("tpc", false),
            ("dag-edma", false),
            ("mme", false),
            ("mme", true),
            ("compact", false),
            ("compact", true),
        ] {
            assert_eq!(
                ExchangeScale::Standard.run_joined_exchange_reported(
                    cfg.clone(),
                    waiter,
                    plain,
                    false,
                    false,
                    opts,
                )?,
                EXIT_PASS
            );
        }
        // Invalid steady_runs (0 or >16) and unknown waiter names are rejected.
        for bad_runs in [0, 17] {
            assert!(ExchangeScale::Standard
                .run_joined_exchange_reported(
                    cfg.clone(),
                    "tpc",
                    false,
                    false,
                    false,
                    JoinedReportOptions {
                        steady_runs: bad_runs,
                        ..opts
                    },
                )
                .is_err());
        }
        assert!(ExchangeScale::Standard
            .run_joined_exchange_reported(cfg, "edma", false, false, false, opts)
            .is_err());
        Ok(())
    }
}
