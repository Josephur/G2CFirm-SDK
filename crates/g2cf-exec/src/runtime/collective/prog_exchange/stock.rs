// SPDX-License-Identifier: MIT OR Apache-2.0
//! Opt-in stock TPC and MME reader qualification using only the public exchange owner.
use super::*;
use super::session::{ExchangeGraph, ExchangeMemory, ExchangeSession};
use crate::{arena::{Arena, Span}, kernel::Kernel,
    runtime::dag::{DagConfig, DagSession, PreparedDag, ResidentBuffer, StagedKernel},
    packets::dag::{ExchangePlan, ExchangeStepSpec, MAX_EXCHANGE_BYTES, Node, Operation},
    tpc::{Authenticated, Cache, IndexSpace, KERNEL_BYTES, Tensor, native::{Plan, Pointwise}}};

mod mme;

#[derive(Clone,Copy,PartialEq,Eq)]
enum Reader { Tpc, MmePlain, MmeTiled }

impl Reader {
    fn name(self) -> &'static str {
        if self == Self::Tpc { "tpc" } else { "mme" }
    }

    fn pattern(self, card: usize, step: usize, bytes: usize, loaded: bool) -> Vec<u8> {
        match self {
            Self::Tpc => pattern(card,step,bytes),
            _ => mme::pattern(card,step,bytes,loaded),
        }
    }
}

#[derive(Clone,Copy)]
struct Trial {
    reader: Reader,
    paired: bool,
    load: bool,
}

const LOAD_BYTES: u64 = 8 << 20;
const COPY: Plan = Plan {kernel: Pointwise::Bf16Copy, unroll:1};

#[derive(Clone, Copy)]
struct Placement {
    wire: ExchangeMemory,
    data: Span,
    code: Span,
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
    runs: u8,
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
        vec![(self.module << 5) | (self.runs % 31); LOCAL_BYTES as usize]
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
        let send = u64::from(bytes)*u64::from(steps);
        let recv = send * peers as u64;
        Ok(Self {
            code:p.code,
            reader:trial.reader,
            identity: if trial.load || trial.reader!=Reader::Tpc { Some(h.persistent(mme::TILE,128)?) } else {None},
            mme_load: if trial.load {Some(h.persistent(mme::TILE*u64::from(steps),128)?)} else {None},
            input:h.persistent(send,128)?, tx:wire.persistent(send,128)?,
            rx:wire.persistent(recv,128)?, output:h.persistent(recv,128)?,
            ticks:h.persistent(u64::from(steps)*256,128)?,
            load: if trial.load {
                Some((h.persistent(LOAD_BYTES,128)?,h.persistent(LOAD_BYTES*u64::from(steps),128)?))
            } else {None},
        })
    }
}

fn schedule(modules: &[u8], memory: &[ExchangeMemory], layouts: &[Layout],
    bytes: u32, steps: u32, paired: bool) -> Result<ExchangePlan> {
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
        specs.push(ExchangeStepSpec::all_gather(tx,rx).with_active_lanes(7));
    }
    let tx: Vec<_> = memory.iter().map(|m| m.dummy_tx).collect();
    let rx: Vec<_> = memory.iter().map(|m| m.dummy_rx).collect();
    let plan = ExchangePlan::build(modules,&specs,&tx,&rx,0)?.with_inter_step_barrier(true);
    Ok(if paired { plan.with_two_in_flight()? } else { plan })
}

fn graph<'a>(plan: &'a ExchangePlan, card: usize, l: &Layout, kernel: &'a Authenticated<'a>,
    loaded: bool) -> Result<ExchangeGraph<'a>> {
    let steps = plan.user_exchange_count();
    let paired = plan.is_two_in_flight();
    let mut buffers = vec![l.input,l.tx,l.rx,l.output,l.ticks];
    if let Some((src,dst)) = l.load { buffers.extend([src,dst]); }
    buffers.extend(l.identity);
    buffers.extend(l.mme_load);
    let tile = |src: Span, dst: Span| -> Result<Operation> {
        let rows = u32::try_from(src.bytes()/256)?;
        Ok(Operation::Tpc(kernel.launch(&[src,dst,l.code],l.code,
            &[Tensor::dense(src,&[128,rows])?,Tensor::dense(dst,&[128,rows])?],&[],
            IndexSpace {base:[0;5],grid:[1,rows,1,1,1],box_size:[1,rows.div_ceil(24),1,1,1],first_tpc:0},
            Cache::Prefetch)?))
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
    let mut read_start = 0;
    let shard = l.tx.bytes()/steps as u64;
    let stride = l.rx.bytes()/steps as u64;
    for k in 0..steps {
        if l.reader != Reader::Tpc {
            prev = mme::products(&mut nodes,at(l.input,k,shard)?,l.identity.ok_or("missing identity")?,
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
            // Submit independent work before parking the MME queues. The
            // separate TPC HBM copy does not gate this arrival wait.
            let (src,dst) = l.load.ok_or("missing load buffers")?;
            nodes.push(Node {op:tile(src,at(dst,k,LOAD_BYTES)?)?,after:prev.clone()});
            mme::products(&mut nodes,src.subspan(0,mme::TILE)?,l.identity.ok_or("missing identity")?,
                at(l.mme_load.ok_or("missing MME load")?,k,mme::TILE)?,&prev)?;
        }
        nodes.push(Node {op:wait(k)?,after:prev});
        prev = vec![nodes.len()-1];
        if l.reader != Reader::Tpc {
            prev = mme::products(&mut nodes,at(l.rx,k,stride)?,l.identity.ok_or("missing identity")?,
                at(l.output,k,stride)?,&prev)?;
        } else if steps <= 16 || (k+1).is_multiple_of(64) || k+1 == steps {
            // Distinct receive storage. Long TPC trains share one reader
            // per block so they fit in a single completion group.
            let view = |s: Span| s.subspan(read_start as u64*stride,(k+1-read_start) as u64*stride);
            nodes.push(Node {op:tile(view(l.rx)?,view(l.output)?)?,after:prev.clone()});
            if !paired { prev = vec![nodes.len()-1]; }
            read_start = k+1;
        }
    }
    plan.append_closing_nodes(card,&mut nodes,prev)?;
    Ok(ExchangeGraph {plan,nodes,buffers,reuse:vec![],kernels:vec![(l.code,kernel)]})
}

fn pattern(src: usize, k: usize, bytes: usize) -> Vec<u8> {
    // Base 255 leaves the poison byte unavailable. Include both digits of
    // the sender/step in each word and vary the word with the byte offset.
    let tag = k * 4 + src;
    (0..bytes).map(|i| {
        let digit = if i & 1 == 0 { tag % 255 } else { tag / 255 };
        let offset = (i as u32).wrapping_mul(0x9e37_79b1).rotate_left(11);
        0xa5 ^ (1 + ((offset as usize + digit) % 255) as u8)
    }).collect()
}

fn check_time(deadline: Instant) -> Result<()> {
    check_not_stopped()?;
    if Instant::now() >= deadline { return Err("stock exchange deadline".into()); }
    Ok(())
}

fn prepare(s: &mut ExchangeSession, layouts: &[Layout], bytes: usize, steps: usize,
    loaded: bool, deadline: Instant) -> Result<()> {
    for (c,l) in layouts.iter().enumerate() {
        for k in 0..steps {
            check_time(deadline)?;
            s.upload(c,at(l.input,k,bytes as u64)?,&l.reader.pattern(c,k,bytes,loaded))?;
        }
        if let Some(b) = l.identity { s.upload(c,b,&mme::identity())?; }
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
            let mme = l.mme_load.ok_or("missing MME load")?;
            s.upload(c,mme,&vec![0xd3;mme.bytes() as usize])?;
            s.upload(c,src,&vec![0x37;LOAD_BYTES as usize])?;
            for k in 0..steps {
                check_time(deadline)?;
                s.upload(c,at(dst,k,LOAD_BYTES)?,&vec![0xd3;LOAD_BYTES as usize])?;
            }
        }
    }
    Ok(())
}

fn measure(s: &mut ExchangeSession, layouts: &[Layout], cfg: &ProgExchangeConfig,
    bytes: usize, paired: bool, loaded: bool, deadline: Instant) -> Result<Vec<CardClockStats>> {
    let mut stats = vec![];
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
            if loaded && let Some((_,dst)) = l.load
                && s.download(c,at(dst,k,LOAD_BYTES)?)?.iter().any(|&b| b!=0x37) {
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
    }
    Ok(stats)
}

fn case(cfg: &ProgExchangeConfig, bytes: u32, trial: Trial,
    placement: &[Placement], mut session: Option<&mut ExchangeSession>, deadline: Instant) -> Result<()> {
    let Trial { reader,paired,load } = trial;
    let name = reader.name();
    let tiled = reader == Reader::MmeTiled;
    let memory: Vec<_> = placement.iter().map(|p| p.wire).collect();
    let layouts = placement.iter().map(|&p| Layout::new(p,bytes,cfg.steps,memory.len()-1,trial))
        .collect::<Result<Vec<_>>>()?;
    let plan = schedule(&cfg.modules,&memory,&layouts,bytes,cfg.steps,paired)?;
    let text = COPY.emit()?;
    let kernel = COPY.authenticate(Kernel::binary(&text)?)?;
    let mut idle = vec![];
    for &loaded in if load { &[false,true][..] } else { &[false][..] } {
        let graphs = layouts.iter().enumerate().map(|(c,l)| graph(&plan,c,l,&kernel,loaded))
            .collect::<Result<Vec<_>>>()?;
        let Some(s) = session.as_deref_mut() else {
            let cmd = Arena::hbm(0x1001_6000_5000_0000,1<<20)?.backing();
            for (c,g) in graphs.iter().enumerate() {
                let dag = g.compile_in(c,memory[c],cmd,placement[c].data,placement[c].code,tiled)?;
                if cfg.dry_run {
                    println!("DRY_RUN waiter={name} card={} bytes={bytes} steps={} paired={paired} loaded={loaded} credits={} digest={:016x} tiled={tiled}",
                        cfg.modules[c],cfg.steps,dag.increments(),plan.schedule_digest());
                }
            }
            continue;
        };
        prepare(s,&layouts,bytes as usize,cfg.steps as usize,loaded,deadline)?;
        check_time(deadline)?;
        if tiled { s.register_tiled(0,&graphs)?; } else { s.register(0,&graphs)?; }
        check_time(deadline)?;
        s.run(0)?;
        let results = measure(s,&layouts,cfg,bytes as usize,paired,loaded,deadline)?;
        if !loaded { idle = results; continue; }
        for ((a,b),module) in idle.iter().zip(results).zip(&cfg.modules) {
            println!("LOAD mod={module} bytes={bytes} idle_p50_p99_max_us={:.2}/{:.2}/{:.2} loaded_p50_p99_max_us={:.2}/{:.2}/{:.2} load_copy_B={LOAD_BYTES} mme_output_B=8192",
                a.p50_us(),a.p99_us(),a.max_us(),b.p50_us(),b.p99_us(),b.max_us());
        }
    }
    Ok(())
}

/// TPC qualification. Symmetric traffic, no fault injection. Dry mode lowers
/// each graph on synthetic allocations before returning without device access.
pub fn run_tpc_exchange(cfg: ProgExchangeConfig, paired: bool, load: bool) -> Result<u8> {
    run(cfg,Trial {reader:Reader::Tpc,paired,load})
}

/// Stock MME qualification. Each step uses paired BF16 identity products
/// for all send and receive tiles. Select either ordinary or tiled lists.
/// Loaded runs include an independent MME product and TPC HBM traffic.
pub fn run_mme_exchange(cfg: ProgExchangeConfig, tiled: bool, load: bool) -> Result<u8> {
    run(cfg,Trial { reader:if tiled {Reader::MmeTiled} else {Reader::MmePlain},paired:false,load })
}

fn run(cfg: ProgExchangeConfig, trial: Trial) -> Result<u8> {
    let Trial { reader,paired,load } = trial;
    let name = reader.name();
    if reader!=Reader::Tpc && (cfg.steps>12 || cfg.sizes.iter().any(|&b| b>65536)) {
        return Err("MME qualification supports at most 12 steps and 65536 bytes per peer".into());
    }
    if !matches!(cfg.mode, ExchangeMode::BothWays|ExchangeMode::AllToAll)
        || !cfg.wait_armed || cfg.pace_us != 0 || cfg.prog_sha.is_some() {
        return Err("stock reader requires both-ways or all-to-all, pre-arm, pinned firmware and zero pacing".into());
    }
    if (paired && (cfg.steps != 2 || load)) || (load && cfg.steps > 12) {
        return Err("paired runs require exactly two steps and no load, load runs at most 12 steps".into());
    }
    if cfg.sizes.is_empty() || cfg.sizes.iter().any(|&b| !(256..=MAX_EXCHANGE_BYTES).contains(&b) || !b.is_multiple_of(256)) {
        return Err("stock reader sizes must be positive 256-byte multiples up to the reader limit".into());
    }
    // Reuse exactly the topology and lease admission of the wire test.
    ProgExchangePlan::build(&ProgExchangeConfig {sizes:vec![4096],..cfg.clone()})?;
    let max = u64::from(*cfg.sizes.iter().max().unwrap());
    // Only TX and RX need a NIC lease. Keep the producer input, TPC
    // outputs, timestamps and load traffic in ordinary resident storage.
    let wire = (max * u64::from(cfg.steps) * cfg.modules.len() as u64).next_multiple_of(4096);
    let data = (wire + 256*u64::from(cfg.steps)
        + if reader!=Reader::Tpc || load {mme::TILE} else {0}
        + if load {mme::TILE*u64::from(cfg.steps)} else {0}
        + if load {LOAD_BYTES*(u64::from(cfg.steps)+1)} else {0}).next_multiple_of(1<<20);
    let budget = u32::try_from(wire).map_err(|_|"wire buffers exceed 32-bit per-card lease")?;
    let deadline = Instant::now()+Duration::from_secs(cfg.timeout_secs);
    {
        // Reject over-credit and oversized command images before opening a card.
        let p = Placement {
            wire: ExchangeMemory::offline(Arena::hbm(0x1001_6001_8000_0000,wire+session::PREFIX)?.backing())?,
            data: Arena::hbm(0x1001_6004_8000_0000,data)?.backing(),
            code: Arena::hbm(0x1001_6000_5400_0000,KERNEL_BYTES)?.backing(),
        };
        for &bytes in &cfg.sizes {
            case(&cfg,bytes,trial,&vec![p;cfg.modules.len()],None,deadline)?;
        }
        if cfg.dry_run { return Ok(EXIT_PASS); }
    }
    let text = COPY.emit()?;
    let kernel = COPY.authenticate(Kernel::binary(&text)?)?;
    // One extra MiB holds the buffers of the ordinary local program.
    let config = DagConfig {hbm_bytes:data+(1<<20),..Default::default()};
    let opened = (|| -> Result<_> {
        let mut cards = vec![];
        let mut local = vec![];
        for &module in &cfg.modules {
            check_time(deadline)?;
            let mut card = DagSession::open_exchange(module,config,budget)?;
            check_time(deadline)?;
            let work = card.qualify_before_join(deadline.saturating_duration_since(Instant::now()), |card| {
                let mut work = Local::prepare(card,module,&kernel)?;
                check_time(deadline)?;
                work.run_alone(card)?;
                Ok(work)
            })?;
            local.push(work);
            cards.push(card);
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
    let result = (|| -> Result<()> {
        let mut placement = vec![];
        for (c,work) in local.iter().enumerate() {
            placement.push(Placement {wire:session.memory()[c],
                data:session.alloc_hbm(c,data)?.span(),code:work.code.span()});
        }
        // Switch between ordinary and exchange programs around every case.
        for &bytes in &cfg.sizes {
            for (c,work) in local.iter_mut().enumerate() { work.run_joined(&mut session,c)?; }
            case(&cfg,bytes,trial,&placement,Some(&mut session),deadline)?;
            check_time(deadline)?;
        }
        for (c,work) in local.iter_mut().enumerate() { work.run_joined(&mut session,c)?; }
        println!("LOCAL cards={} runs_per_card={} mismatches=0",local.len(),local[0].runs);
        Ok(())
    })();
    if let Err(e) = &result { eprintln!("{name} exchange failed: {e}"); }
    let closed = session.close();
    if let Err(e) = closed {
        eprintln!("{name} close failed: {e}");
        return Ok(if e.to_string().contains("NOT_DRAINED") {EXIT_NOT_DRAINED} else {EXIT_HW_ERROR});
    }
    if let Err(e) = result {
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
    fn all_sender_step_tags_are_distinct_and_never_poison() {
        let mut tags = std::collections::BTreeSet::new();
        for src in 0..4 {
            for k in 0..512 {
                let bytes = pattern(src,k,256);
                assert!(!bytes.contains(&0xa5));
                assert!(tags.insert([bytes[0],bytes[1]]));
            }
        }
    }

    #[test]
    fn stock_qualification_replays_the_live_graphs() -> Result<()> {
        let text = COPY.emit()?;
        let kernel = COPY.authenticate(Kernel::binary(&text)?)?;
        use Reader::*;
        for (reader,n,steps,bytes,paired,loaded) in [
            (Tpc,2,2,256,true,false), (Tpc,4,3,256,false,false),
            (Tpc,2,512,256,false,false), (Tpc,2,2,256,false,true),
            (MmePlain,2,3,14336,false,false), (MmePlain,2,2,4096,false,true),
            (MmeTiled,4,3,57344,false,false), (MmeTiled,2,2,14336,false,true),
        ] {
            let modules: Vec<_> = (0..n as u8).collect();
            let size = if loaded {32 << 20} else {4 << 20};
            let m = ExchangeMemory::offline(Arena::hbm(0x1001_6001_8000_0000,size)?.backing())?;
            let memory = vec![m;n];
            let p = Placement {
                wire: ExchangeMemory::offline(Arena::hbm(m.hbm.address()-session::PREFIX,2<<20)?.backing())?,
                code: m.hbm.subspan(1<<20,KERNEL_BYTES)?,
                data: m.hbm.subspan(2<<20,m.hbm.bytes()-(2<<20))?,
            };
            let layouts = (0..n).map(|_| Layout::new(p,bytes,steps,n-1,Trial {reader,paired,load:loaded}))
                .collect::<Result<Vec<_>>>()?;
            let plan = schedule(&modules,&memory,&layouts,bytes,steps,paired)?;
            let graphs = layouts.iter().enumerate().map(|(c,l)| graph(&plan,c,l,&kernel,loaded))
                .collect::<Result<Vec<_>>>()?;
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
                if let Some(b) = l.identity { data[c][range(b)].copy_from_slice(&mme::identity()); }
            }
            if reader==MmeTiled {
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
                    assert!(data[c][range(l.mme_load.unwrap())].iter().all(|&x| x==0x37));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn stock_qualification_refuses_unsupported_inputs_offline() {
        let cfg = ProgExchangeConfig {
            mode: ExchangeMode::AllToAll, modules: vec![0,1], sizes: vec![4096],
            dry_run: true, steps: 3, ..Default::default()
        };
        assert!(run_mme_exchange(ProgExchangeConfig {steps:13,..cfg.clone()},true,false).is_err());
        assert!(run_mme_exchange(ProgExchangeConfig {sizes:vec![65536+256],..cfg.clone()},true,false).is_err());
        assert!(run_mme_exchange(ProgExchangeConfig {steps:8,sizes:vec![57344],..cfg.clone()},false,false).is_err());
        assert!(run_tpc_exchange(cfg.clone(),true,false).is_err());
        assert!(run_tpc_exchange(ProgExchangeConfig {steps: 13,..cfg.clone()},false,true).is_err());
        assert!(run_tpc_exchange(ProgExchangeConfig {sizes: vec![257],..cfg.clone()},false,false).is_err());
        assert!(run_tpc_exchange(ProgExchangeConfig {mode: ExchangeMode::OneWay,..cfg},false,false).is_err());
    }
}
