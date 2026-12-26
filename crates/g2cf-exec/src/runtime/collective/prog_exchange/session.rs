// SPDX-License-Identifier: MIT OR Apache-2.0
//! One owner for all participating cards. The owner verifies each card's plan
//! and prepares one compute submission per card. No host action releases a step.
//!
//! # Publishing a shard and consuming the gather
//!
//! Build an [ExchangePlan] with each card's send span and each peer's receive
//! span. Add `Operation::ExternalSignal(plan.signal_op(card, k)?)` after the
//! producer, then `Operation::ExternalWait(plan.wait_op(card, k)?)` after the
//! signal. Make every MME and TPC reader depend on that wait. The MME0 command
//! processor waits for the whole gather and wakes MME1. A dependent TPC list
//! consumes all 24 relay fences. Place independent work between the signal and
//! wait, since the wait holds both MME queues and any later TPC relay. There
//! is no NIC reduction. Sum in a fixed card order in a following compute node.
//!
//! Register all cards together with [ExchangeSession::register]. Each of 24
//! slots holds up to 512 exchanges, including an extra closing exchange on
//! odd counts. Use the session's HBM or SRAM (excluding the top 2 KiB), up to
//! 8 MiB per shard, with addresses and lengths divisible by 16. TPC views need
//! 128-byte alignment. Keep sends immutable through the next wait (through drain for the
//! last send). Finish receive readers before the signal preceding reuse.
//! Explicitly enable the inter-step barrier for reuse across program tails.
//! A two-in-flight pair uses distinct destinations, immutable sends and
//! a barrier after both. Call [ExchangeSession::arm] early for independent
//! work before [ExchangeSession::submit], or use [ExchangeSession::run].
//!
//! Compute owns SM2 SOBs 512..519 and monitors 640..663. Rows 640/641 are
//! rearmed in order. Network monitors 768..791 track their port. Each trigger
//! 792..800 peaks at one and is cleared by the following wait, or at drain.
//! The wait subtracts at most nine arrivals from 801/802. Port ACKs 768..791
//! peak at 32. Compute SOBs peak at 32766 (MME) and 32760 (TPC). Exact completion,
//! marker, ACK and counter checks precede host clearing and slot reuse.
//!
//! Use [ExchangeSession::prepare_exchange] for plain lists or
//! [ExchangeSession::prepare_tiled_exchange] for stock tiled mixed lists.
//! Both accept GEMM, FP32 stores, dense FP32 batches and paired reductions.
//! [ExchangeSession::register_tiled] takes explicit scratch reuse spans.
//!
//! # Joining normal stock sessions
//!
//! Open the explicit modules under the normal exclusive lease. Keep local
//! programs and allocators, join once and switch programs only after drain.
//! Only wire data needs the additional NIC allocation. The example uses
//! 8 GiB per card for ordinary data and 1 MiB per card for exchanges.
//!
//! ```no_run
//! use g2cf_exec::{
//!     arena::Span, kernel::Kernel,
//!     packets::dag::{ExchangePlan, ExchangeStepSpec, Node, Operation},
//!     runtime::{collective::ExchangeSession, dag::{DagConfig, DagSession}},
//!     tpc::{Cache, IndexSpace, Tensor, native::{Plan, Pointwise}},
//! };
//! type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
//! # fn main() -> Result<()> {
//! let copy = Plan { kernel: Pointwise::Bf16Copy, unroll: 1 };
//! let text = copy.emit()?;
//! let kernel = copy.authenticate(Kernel::binary(&text)?)?;
//! let cfg = DagConfig { hbm_bytes: 8 << 30, ..Default::default() };
//! let mut cards = vec![];
//! let mut work = vec![];
//! for id in [0, 1] {
//!     let mut card = DagSession::open_exchange(id, cfg, 1 << 20)?;
//!     let input = card.alloc_hbm(256)?;
//!     let output = card.alloc_hbm(256)?;
//!     card.upload(input, &[id + 1; 256])?;
//!     work.push((card.stage_kernel(&kernel)?, input.span(), output.span()));
//!     cards.push(card);
//! }
//! let mut group = ExchangeSession::join(cards, 30)?;
//! let m = group.memory();
//! let tx = [m[0].hbm.subspan(0,256)?, m[1].hbm.subspan(0,256)?];
//! let rx = [m[0].hbm.subspan(256,256)?, m[1].hbm.subspan(256,256)?];
//! let step = ExchangeStepSpec::all_gather(tx.to_vec(),
//!     vec![vec![None,Some(rx[0])], vec![Some(rx[1]),None]]);
//! let plan = ExchangePlan::build(&[0,1], &[step],
//!     &[m[0].dummy_tx,m[1].dummy_tx], &[m[0].dummy_rx,m[1].dummy_rx], 0)?
//!     .with_inter_step_barrier(true);
//! group.prepare_exchange(0, &[&plan, &plan], |c, bind| {
//!     let (code, input, output) = work[c];
//!     let tile = |a: Span, b: Span| -> Result<Operation> {
//!         Ok(Operation::Tpc(bind.tpc_launch(code, &kernel,
//!             &[Tensor::dense(a,&[128,1])?, Tensor::dense(b,&[128,1])?], &[],
//!             IndexSpace { base:[0;5], grid:[1;5], box_size:[1;5], first_tpc:0 },
//!             Cache::Prefetch)?))
//!     };
//!     let mut nodes = vec![
//!         Node { op:tile(input,tx[c])?, after:vec![] },
//!         Node { op:Operation::ExternalSignal(plan.signal_op(c,0)?), after:vec![0] },
//!         Node { op:Operation::ExternalWait(plan.wait_op(c,0)?), after:vec![1] },
//!         Node { op:tile(rx[c],output)?, after:vec![2] },
//!     ];
//!     plan.append_closing_nodes(c, &mut nodes, vec![3])?;
//!     Ok(nodes)
//! })?;
//! group.arm(0)?;
//! group.submit()?;
//! assert_eq!(group.download(0, work[0].2)?, [2;256]);
//! assert_eq!(group.download(1, work[1].2)?, [1;256]);
//! group.close()?;
//! # Ok(())
//! # }
//! ```
//!
//! [ExchangeSession::run_local] accepts an ordinary program prepared before
//! joining. [ExchangeSession::prepare_local] binds new ordinary work while
//! idle. Any device failure makes the group terminal. If one card's drain
//! is uncertain, all cards retain their counters.

use super::*;
use crate::{
    arena::{Arena, Span, SRAM_BYTES, SCAL_BARRIER_BYTES},
    packets::{Ccb, SyncPool, dag::{
        Dag, ExchangeError, ExchangePlan, MAX_RESIDENT_PROGRAMS, Node, PlanPort,
        ProgramBoundarySpans, validate_cross_step_receive_reuse, verify_matching_schedule_digests,
    }},
    runtime::dag::{DagBinder, DagConfig, DagSession, PreparedDag, ResidentBuffer, RunReport, StagedKernel},
    tpc::Authenticated,
};
use g2cf_proto::network::sm2::SM2_BASE_64;

pub(in crate::runtime) const PREFIX: u64 = 1 << 20;
const COMMAND_BASE: u64 = 8 << 20;
const COMMAND_STRIDE: u64 = 1 << 20;
pub(in crate::runtime) const SHARED: u64 = COMMAND_BASE + COMMAND_STRIDE * MAX_RESIDENT_PROGRAMS as u64;
const PORTS: usize = 9;
const _: () = assert!(SHARED_TABLE_STRIDE * PORTS as u64 * MAX_RESIDENT_PROGRAMS as u64 <= COMMAND_BASE);

/// Card-local application arenas and two private empty-shard reservations.
/// The prefix for the wiring proof and the command arena are excluded.
#[derive(Clone, Copy, Debug)]
pub struct ExchangeMemory {
    /// Application HBM in the NIC lease. Live kernels use staged code windows.
    pub hbm: Span,
    /// Usable SRAM, excluding the upper barrier reservation.
    pub sram: Span,
    /// Pass this to [ExchangePlan::build]. No application accesses.
    pub dummy_tx: Span,
    /// Pass this to [ExchangePlan::build]. No application accesses.
    pub dummy_rx: Span,
}

impl ExchangeMemory {
    /// Mirror the live partition on a synthetic HBM span without device access.
    pub fn offline(allocation: Span) -> Result<Self> {
        let addr = allocation.address();
        if allocation.bytes() <= PREFIX || !addr.is_multiple_of(4096)
            || !safe_hbm_pool(addr as u32, (addr >> 32) as u32, u32::try_from(allocation.bytes())?)
        {
            return Err(ExchangeError::BadBufferSpan.into());
        }
        Ok(Self {
            hbm: allocation.subspan(PREFIX, allocation.bytes()-PREFIX)?,
            sram: Arena::sram(SRAM_BYTES - SCAL_BARRIER_BYTES)?.backing(),
            dummy_tx: allocation.subspan(8192, 64)?,
            dummy_rx: allocation.subspan(12288, ExchangePlan::dummy_sink_bytes(4))?,
        })
    }

    fn owns(self, span: Span) -> bool {
        self.hbm.contains(span) || self.sram.contains(span)
    }
}

/// One independently bound card graph. Order graphs by the plan's module
/// list. Registration owns the compiled images and retains no caller borrow.
pub struct ExchangeGraph<'a> {
    /// Complete schedule as agreed by this card, including peer addresses.
    pub plan: &'a ExchangePlan,
    /// Stock mixed DAG, including closing nodes for an odd count.
    pub nodes: Vec<Node>,
    /// Disjoint data ranges, excluding code, command tables and dummy spans.
    pub buffers: Vec<Span>,
    /// Ordered scratch subranges in the data ranges.
    pub reuse: Vec<Span>,
    /// Offline code windows, or staged kernel attestations for live use.
    /// Live registration always resolves launches against the session's
    /// immutable kernels. No code is uploaded during registration.
    pub kernels: Vec<(Span, &'a Authenticated<'a>)>,
}

impl ExchangeGraph<'_> {
    /// Lower an offline graph with one synthetic application arena.
    /// Live registration instead verifies the resident ranges of each session.
    pub fn compile(&self, card: usize, memory: ExchangeMemory, commands: Span) -> Result<Dag> {
        self.compile_in(card,memory,commands,memory.hbm,memory.hbm,false)
    }

    /// As [Self::compile], packing ordinary work between exchanges into
    /// stock tiled MME/TPC lists with the same checked scratch reuse.
    pub fn compile_tiled(&self, card: usize, memory: ExchangeMemory, commands: Span) -> Result<Dag> {
        self.compile_in(card,memory,commands,memory.hbm,memory.hbm,true)
    }

    pub(super) fn compile_in(&self, card: usize, memory: ExchangeMemory, commands: Span,
        data: Span, code: Span, tiled: bool) -> Result<Dag> {
        self.validate(card,memory)?;
        if self.buffers.iter().any(|&b| !memory.owns(b) && !data.contains(b))
            || self.kernels.iter().any(|(window, _)| !code.contains(*window))
        {
            return Err(ExchangeError::BadBufferSpan.into());
        }
        let pool = SyncPool::new(SM2_BASE_64, 512, 8, 640, 24)?;
        let compile = if tiled { Dag::new_tiled_mixed_pipeline_reusing } else { Dag::new_reusing };
        let dag = compile(&self.nodes, &self.buffers, &self.reuse, commands, &self.kernels, &pool)?;
        Self::check_limits(dag)
    }

    // Only externally visible accesses need a NIC lease. The resident
    // compiler separately proves ownership of all compute operands.
    pub(in crate::runtime) fn validate(&self, card: usize, memory: ExchangeMemory) -> Result<()> {
        self.plan.validate_dag(card, &self.nodes)?;
        if self.plan.scratch(card) != Some([memory.dummy_tx, memory.dummy_rx]) {
            return Err(ExchangeError::BadBufferSpan.into());
        }
        for step in self.plan.steps() {
            for &span in step.send_spans[card].iter().chain(step.recv_spans[card].iter().flatten()) {
                if !memory.owns(span) || !self.buffers.iter().any(|b| b.contains(span)) {
                    return Err(ExchangeError::BadBufferSpan.into());
                }
            }
        }
        if self.nodes.iter().any(|n| matches!(&n.op, crate::packets::dag::Operation::Tpc(t)
            if t.cache != crate::tpc::Cache::Prefetch)) {
            return Err("exchange programs require TPC instruction prefetch".into());
        }
        Ok(())
    }

    pub(in crate::runtime) fn check_limits(dag: Dag) -> Result<Dag> {
        if dag.external_exchanges() == 0 || dag.increments() >= 128 {
            return Err("exchange graph needs 1..512 wire steps and fewer than 128 compute credits".into());
        }
        Ok(dag)
    }
}

struct CardProgram {
    dag: Dag,
    boundary: ProgramBoundarySpans,
    digest: u64,
}

struct PortProgram {
    port: PlanPort,
    entry: ProgDirEntry,
    before: u64,
}

struct Program {
    cards: Vec<CardProgram>,
    ports: Vec<PortProgram>,
    expected_triggers: [u32; 9],
}

fn residual_triggers(plan: &ExchangePlan) -> [u32; 9] {
    let mut expected_triggers = [0;9];
    for step in plan.steps().iter().rev().take(if plan.is_two_in_flight() {2} else {1}) {
        for (lane, bank) in step.trig_banks.iter().enumerate() {
            if step.active_lanes & (1 << lane) != 0 {
                expected_triggers[3*lane + usize::from(*bank)] = 1;
            }
        }
    }
    expected_triggers
}

struct Armed {
    slot: usize,
    ccbs: Vec<Ccb>,
    deadline: Instant,
}

/// Exclusive live owner. Call [Self::close] to see post-close reset checks.
/// A failed launch, submit or drain ends the session. No QP or slot is reused.
pub struct ExchangeSession {
    fabric: Option<LiveProgExchangeFabric>,
    health: Vec<CardHealthSnapshot>,
    topology: ProgExchangePlan,
    bindings: Bindings,
    memory: Vec<ExchangeMemory>,
    sequences: BTreeMap<(usize, u8), u32>,
    slots: Vec<Option<Program>>,
    armed: Option<Armed>,
    active: Vec<Option<u64>>,
    failed: Option<DrainState>,
    job_deadline: Option<Instant>,
}

impl ExchangeSession {
    /// Verify the pinned environment, connect all three links per pair and
    /// perform the isolated wiring proof. `hbm_bytes` excludes private storage.
    /// Install the CLI stop handlers separately if desired.
    pub fn open(modules: &[u8], hbm_bytes: u32, timeout_secs: u64) -> Result<Self> {
        Self::topology(modules, timeout_secs)?;
        let cards = modules.iter().map(|&m| DagSession::open_exchange(m, DagConfig::default(), hbm_bytes))
            .collect::<Result<Vec<_>>>()?;
        Self::join(cards, timeout_secs)
    }

    fn topology(modules: &[u8], timeout_secs: u64) -> Result<ProgExchangePlan> {
        let mut plan = ProgExchangePlan::build(&ProgExchangeConfig {
            modules: modules.to_vec(), mode: ExchangeMode::AllToAll,
            steps: PROG_MAX_EXCHANGES, sizes: vec![4096], timeout_secs,
            ..Default::default()
        })?;
        // The wiring proof needs only the prefix. Each card supplies its own
        // full lease length, independently checked when building descriptors.
        plan.hbm_layout.total_hbm_bytes = PREFIX as u32;
        Ok(plan)
    }

    /// Consume two to four [DagSession::open_exchange] sessions in plan order.
    /// Keep one owner thread and one submitter for the group's whole lifetime.
    /// Join settles pending uploads. Drop any borrowed upload buffers first.
    /// Ordinary prepared DAGs and allocations remain valid across a join.
    pub fn join(mut sessions: Vec<DagSession>, timeout_secs: u64) -> Result<Self> {
        let modules = sessions.iter().map(|d| Ok(d.exchange_info()?.0.module_id))
            .collect::<Result<Vec<_>>>()?;
        let topology = Self::topology(&modules,timeout_secs)?;
        verify_prog_environment_for_cards(modules.len(), None)?;
        let current = discover_cards_sysfs()?;
        for dag in &mut sessions {
            dag.join_ready(Duration::from_secs(timeout_secs))?;
            let (id,_,_) = dag.exchange_info()?;
            if current.get(&id.module_id) != Some(id) {
                return Err("exchange module identity changed".into());
            }
        }
        let health = sessions.iter_mut().map(DagSession::take_exchange_health)
            .collect::<Result<Vec<_>>>()?;
        let deadline = Instant::now() + Duration::from_secs(timeout_secs);
        let fab = match LiveProgExchangeFabric::join(&topology,sessions) {
            Ok(fab) => fab,
            Err(e) => { check_closed(&health)?; return Err(e); }
        };
        let mut session = Self {
            fabric: Some(fab), health, topology, bindings: Bindings::new(),
            memory: vec![], sequences: BTreeMap::new(),
            slots: (0..MAX_RESIDENT_PROGRAMS).map(|_| None).collect(),
            armed: None, active: vec![None; modules.len()], failed: None, job_deadline: None,
        };
        let setup = (|| -> Result<()> {
            let fab = session.fabric.as_mut().unwrap();
            for c in 0..fab.card_count() {
                let memory = ExchangeMemory::offline(fab.cards[c].dag()?.exchange_info()?.1)?;
                fab.upload(c,memory.dummy_tx.address(), &[0;64])?;
                session.memory.push(memory);
            }
            session.bindings = bind_and_probe(&session.topology, fab, deadline, &mut 0, false)
                .map_err(|(_, err)| err)?;
            Ok(())
        })();
        if let Err(e) = setup {
            // An incomplete wiring proof may still have a WTD write in flight.
            session.active.fill(Some(CG_TARGET_UNKNOWN));
            session.abort();
            let close = session.close().err().map(|v| v.to_string()).unwrap_or_default();
            return Err(format!("exchange setup failed: {e} {close}").into());
        }
        Ok(session)
    }

    /// Memory indexed by position in the module list.
    pub fn memory(&self) -> &[ExchangeMemory] { &self.memory }

    // A multi-case qualification has one budget across all program launches.
    pub(super) fn limit_deadline(&mut self, deadline: Instant) {
        self.job_deadline = Some(deadline);
    }

    fn operation_deadline(&self) -> Instant {
        let end = Instant::now() + Duration::from_secs(self.topology.timeout_secs);
        self.job_deadline.map_or(end, |deadline| end.min(deadline))
    }

    fn idle(&self) -> Result<()> {
        if self.failed.is_some() || self.armed.is_some() {
            return Err(ExchangeError::BusyWhileRunning.into());
        }
        if self.job_deadline.is_some_and(|end| Instant::now() >= end) {
            return Err("exchange job deadline".into());
        }
        check_not_stopped()
    }

    fn card(&self, index: usize) -> Result<&DagSession> {
        self.fabric.as_ref().unwrap().cards.get(index).ok_or("card index out of range")?.dag()
    }

    // Never lend out a replaceable DagSession. Its descriptor also owns the
    // verbs mappings, private sync pools and immutable program directory.
    fn local<T>(&mut self, index: usize, f: impl FnOnce(&mut DagSession) -> Result<T>) -> Result<T> {
        self.idle()?;
        let fab = self.fabric.as_mut().unwrap();
        let card = fab.cards.get_mut(index).ok_or("card index out of range")?.dag_mut()?;
        let result = f(card);
        if card.exchange_info().is_err() {
            // An uncertain local submission cannot be released with a
            // network arrival. Suppress clearing on *all* peers.
            self.active[index] = Some(CG_TARGET_UNKNOWN);
            self.abort();
            return Err(format!("card {index} failed: {} (NOT_DRAINED)",
                result.err().map_or_else(|| "tainted session".into(), |e| e.to_string())).into());
        }
        result
    }

    /// Get the leased buffer for an ordinary program or an exchange graph.
    pub fn exchange_buffer(&self, card: usize) -> Result<ResidentBuffer> {
        self.idle()?;
        self.card(card)?.exchange_buffer()
    }

    /// Allocate ordinary 64-bit data outside the exchange lease.
    pub fn alloc_hbm(&mut self, card: usize, bytes: u64) -> Result<ResidentBuffer> {
        self.local(card,|d| d.alloc_hbm(bytes))
    }

    /// Allocate resident SRAM. Only the range in [ExchangeMemory] is valid for NIC traffic.
    pub fn alloc_sram(&mut self, card: usize, bytes: u64) -> Result<ResidentBuffer> {
        self.local(card,|d| d.alloc_sram(bytes))
    }

    /// Stage one authenticated kernel in the session's private code pool.
    pub fn stage_kernel(&mut self, card: usize, kernel: &Authenticated<'_>) -> Result<StagedKernel> {
        self.local(card,|d| d.stage_kernel(kernel))
    }

    /// Prepare ordinary single-card work between drained exchanges.
    pub fn prepare_local(&mut self, card: usize, bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>)
        -> Result<PreparedDag> {
        self.local(card,|d| d.prepare(bind))
    }

    /// Run an ordinary program prepared before or after joining.
    pub fn run_local(&mut self, card: usize, program: &PreparedDag) -> Result<RunReport> {
        self.local(card,|d| d.run(program))
    }

    /// Release the command pages of a drained ordinary program.
    pub fn release_local(&mut self, card: usize, program: PreparedDag) -> Result<()> {
        self.local(card,|d| d.release(program))
    }

    /// Transfer a subspan of one resident data allocation while idle.
    pub fn upload(&mut self, card: usize, span: Span, bytes: &[u8]) -> Result<()> {
        self.local(card,|d| {
            if bytes.len() as u64 != span.bytes() || !d.exchange_binder()?.1.iter().any(|b| b.contains(span)) {
                return Err(ExchangeError::BadBufferSpan.into());
            }
            d.exchange_upload(span,bytes)
        })
    }

    /// Read resident data only after a successful all-card drain.
    pub fn download(&mut self, card: usize, span: Span) -> Result<Vec<u8>> {
        self.local(card,|d| {
            if !d.exchange_binder()?.1.iter().any(|b| b.contains(span)) {
                return Err(ExchangeError::BadBufferSpan.into());
            }
            d.exchange_download(span)
        })
    }

    /// Bind an exchange graph on each card with its own normal [DagBinder].
    /// Supply one schedule per card, in group order. For explicit scratch
    /// reuse supply [ExchangeGraph]s directly to [Self::register].
    pub fn prepare_exchange(&mut self, slot: u8, plans: &[&ExchangePlan],
        bind: impl FnMut(usize, &DagBinder<'_>) -> Result<Vec<Node>>) -> Result<()> {
        self.prepare_bound(slot, plans, bind, false)
    }

    /// Like [Self::prepare_exchange], packing stock TPC and MME lists on
    /// either side of each external node. Use [Self::register_tiled] with
    /// explicit graphs to declare ordered scratch reuse.
    pub fn prepare_tiled_exchange(&mut self, slot: u8, plans: &[&ExchangePlan],
        bind: impl FnMut(usize, &DagBinder<'_>) -> Result<Vec<Node>>) -> Result<()> {
        self.prepare_bound(slot, plans, bind, true)
    }

    fn prepare_bound(&mut self, slot: u8, plans: &[&ExchangePlan],
        mut bind: impl FnMut(usize, &DagBinder<'_>) -> Result<Vec<Node>>, tiled: bool) -> Result<()> {
        self.idle()?;
        if plans.len() != self.memory.len() { return Err(ExchangeError::BadModules.into()); }
        let graphs = plans.iter().enumerate().map(|(c,&plan)| {
            let (binder,data) = self.card(c)?.exchange_binder()?;
            Ok(ExchangeGraph {plan, nodes: bind(c,&binder)?, buffers:data.to_vec(),
                reuse:vec![], kernels:vec![]})
        }).collect::<Result<Vec<_>>>()?;
        self.register_bound(slot, &graphs, tiled)
    }

    /// Compile every card and check all leases, dependencies, schedule digests
    /// and cross-program aliases before uploading or publishing any REGISTER.
    /// Replaces an existing slot only when every card is idle.
    pub fn register(&mut self, slot: u8, graphs: &[ExchangeGraph<'_>]) -> Result<()> {
        self.register_bound(slot, graphs, false)
    }

    /// Like [Self::register], using stock tiled mixed lists. Each exchange
    /// ends the current lists. Dependencies within each list use virtual SOBs.
    pub fn register_tiled(&mut self, slot: u8, graphs: &[ExchangeGraph<'_>]) -> Result<()> {
        self.register_bound(slot, graphs, true)
    }

    fn register_bound(&mut self, slot: u8, graphs: &[ExchangeGraph<'_>], tiled: bool) -> Result<()> {
        self.idle()?;
        let deadline = self.operation_deadline();
        let ix = usize::from(slot);
        if ix >= self.slots.len() { return Err(ExchangeError::BadProgramSlot {slot}.into()); }
        if graphs.len() != self.memory.len() || graphs.iter().any(|g| g.plan.modules() != self.topology.modules) {
            return Err(ExchangeError::BadModules.into());
        }
        let plan = graphs[0].plan;
        let fab = self.fabric.as_mut().unwrap();
        let mut cards = vec![];
        for (c, graph) in graphs.iter().enumerate() {
            let base = fab.shared_device_va(c) + COMMAND_BASE + ix as u64 * COMMAND_STRIDE;
            graph.validate(c,self.memory[c])?;
            let commands = Arena::hbm(base, COMMAND_STRIDE)?.backing();
            let dag = ExchangeGraph::check_limits(fab.cards[c].dag()?.compile_exchange(graph, commands, tiled)?)?;
            let boundary = ProgramBoundarySpans::from_dag_nodes(
                &graph.nodes, &graph.buffers, graph.plan.inter_step_barrier())?;
            let mut boundaries = vec![boundary.clone()];
            for (i, old) in self.slots.iter().enumerate() {
                if let Some(old) = old.as_ref().filter(|_| i != ix) {
                    boundaries.push(old.cards[c].boundary.clone());
                }
            }
            validate_cross_step_receive_reuse(&boundaries)?;
            cards.push(CardProgram { dag, boundary,
                digest: graph.plan.schedule_digest() });
        }
        verify_matching_schedule_digests(&cards.iter().map(|p| p.digest).collect::<Vec<_>>())?;
        let mut tables = vec![];
        for (port, link) in plan.ports().iter().zip(&self.topology.active_ports) {
            if (port.src_card,port.dst_card,port.sub_nic,port.link) !=
                (link.src_card,link.dst_card,link.sub_nic,link.link) || link.src_table_slot >= PORTS {
                return Err(ExchangeError::BadModules.into());
            }
            if port.active_exchanges == 0 { continue; }
            let c = port.src_card;
            let hw = port.link.local_port;
            let (owner, lease, qpn) = &self.bindings[&(c,hw)];
            let (descs, crc) = plan.build_port_descs(c, port.dst_card, port.sub_nic)?;
            let trig = trig_base_for_lane(u32::from(port.sub_nic)).ok_or("bad lane")?;
            validate_desc_table(owner, lease, trig, &descs).map_err(|e| format!("invalid descriptor table {e:?}"))?;
            let off = (ix * PORTS + link.src_table_slot) as u64 * SHARED_TABLE_STRIDE;
            let lo = fab.shared_core_addr(c).checked_add(off as u32).ok_or("table overflow")?;
            let seq = next_seq(*self.sequences.get(&(c,hw)).unwrap_or(&0));
            let cmd = ProgCmd::register(seq, u32::from(slot), lo, port.active_exchanges, crc,
                NET_MON_BASE + u32::from(hw), trig, plan.steps()[0].waiter.pack());
            cmd.validate(owner, lease, *qpn, seq).map_err(|e| format!("invalid REGISTER {e:?}"))?;
            tables.push((*port, cmd, off, serialize_descs(&descs)));
        }
        let result = (|| -> Result<Vec<PortProgram>> {
            for (c, card) in cards.iter().enumerate() {
                fab.check_stop()?;
                if Instant::now() >= deadline { return Err("exchange job deadline".into()); }
                let (span, data) = card.dag.image();
                fab.upload(c, span.address(), data)?;
                if fab.download(c, span.address(), data.len())? != data { return Err("command readback mismatch".into()); }
            }
            let mut ports = vec![];
            for (port, cmd, off, table) in tables {
                fab.check_stop()?;
                if Instant::now() >= deadline { return Err("exchange job deadline".into()); }
                let c = port.src_card;
                let hw = port.link.local_port;
                fab.upload(c, fab.shared_device_va(c) + off, &table)?;
                let pc = fab.read_prog_ctrl(c,hw)?;
                if pc.state != PROG_STATE_IDLE || pc.arm != pc.complete { return Err("REGISTER while busy".into()); }
                self.sequences.insert((c,hw),cmd.seq);
                fab.write_prog_cmd(c,hw,cmd)?;
                fab.publish_prog_arm(c,hw,cmd.seq)?;
                let pc = wait_port_prog_idle(fab,c,hw,cmd.seq,deadline,"REGISTER")?;
                let entry = fab.read_prog_dir_entry(c,hw,u32::from(slot))?;
                if entry != (ProgDirEntry {
                    valid: 1, prog_gen: pc.last_reg_gen, count: cmd.count, hbm_lo: cmd.hbm_lo,
                    crc32: cmd.crc32, mon_row: cmd.mon_row, trig_sob_base: cmd.trig_sob_base,
                    waiter_packed: cmd.waiter_packed,
                }) || entry.prog_gen == 0 { return Err("REGISTER directory mismatch".into()); }
                ports.push(PortProgram {port, entry, before: 0});
            }
            Ok(ports)
        })();
        let ports = match result {
            Ok(ports) => ports,
            Err(e) => return Err(self.stop_on_error(e)),
        };
        let expected_triggers = residual_triggers(plan);
        self.slots[ix] = Some(Program {cards, ports, expected_triggers});
        Ok(())
    }

    /// Launch NIC programs early and wait for all first monitor arms. The
    /// deadline includes any host delay before [Self::submit]. Only independent
    /// work outside these allocations is safe while armed.
    pub fn arm(&mut self, slot: u8) -> Result<()> {
        self.idle()?;
        let ix = usize::from(slot);
        if self.slots.get(ix).and_then(Option::as_ref).is_none() {
            return Err(ExchangeError::BadProgramSlot {slot}.into());
        }
        self.arm_checked(slot,ix).map_err(|e| self.stop_on_error(e))
    }

    fn arm_checked(&mut self, slot: u8, ix: usize) -> Result<()> {
        let deadline = self.operation_deadline();
        let p = self.slots[ix].as_mut().unwrap();
        let fab = self.fabric.as_mut().unwrap();
        verify_matching_schedule_digests(&p.cards.iter().map(|card| card.digest).collect::<Vec<_>>())?;
        let mut ccbs = vec![];
        for (c, card) in p.cards.iter().enumerate() {
            // A failed pre-arm audit cannot establish that every queue and
            // counter is idle. Keep counters on all cards in that case.
            self.active[c] = Some(CG_TARGET_UNKNOWN);
            fab.check_async_errors(c)?;
            fab.audit_pool_monitors_idle(c)?;
            for i in 0..g2cf_proto::network::sm2::NET_SOB_COUNT {
                if fab.read_sob(c,i)? != 0 { return Err(format!("card {c} residual network counter {i}").into()); }
            }
            ccbs.push(fab.cards[c].dag_mut()?.exchange_ccb(&card.dag)?);
            self.active[c] = None;
        }
        let mut commands = vec![];
        for port in &mut p.ports {
            let c = port.port.src_card;
            let hw = port.port.link.local_port;
            let pc = fab.read_prog_ctrl(c,hw)?;
            let entry = fab.read_prog_dir_entry(c,hw,u32::from(slot))?;
            if entry != port.entry || pc.state != PROG_STATE_IDLE || pc.complete != pc.arm {
                return Err(format!("card {c} port {hw} busy or stale directory").into());
            }
            let seq = next_seq(self.sequences[&(c,hw)]);
            let cmd = ProgCmd::launch(seq, u32::from(slot), entry.prog_gen);
            let (owner,lease,qpn) = &self.bindings[&(c,hw)];
            cmd.validate(owner,lease,*qpn,seq).map_err(|e| format!("invalid LAUNCH {e:?}"))?;
            commands.push((c,hw,cmd));
            port.before = pc.pulses();
        }
        let launched = (|| -> Result<()> {
            for (c,hw,cmd) in commands {
                fab.check_stop()?;
                if Instant::now() >= deadline { return Err("exchange job deadline".into()); }
                self.sequences.insert((c,hw), cmd.seq);
                fab.write_prog_cmd(c,hw,cmd)?;
                fab.publish_prog_arm(c,hw,cmd.seq)?;
            }
            for port in &p.ports {
                let c = port.port.src_card;
                let hw = port.port.link.local_port;
                let id = NET_SOB_BASE + NET_TRIG_OFFSET + 3*u32::from(port.port.sub_nic);
                loop {
                    fab.check_stop()?;
                    fab.check_async_errors(c)?;
                    let ctrl = fab.read_ctrl(c,hw)?;
                    if ctrl.fault != 0 || Instant::now() >= deadline {
                        return Err(format!("card {c} port {hw} first arm failed, fault {}",ctrl.fault).into());
                    }
                    let pc = fab.read_prog_ctrl(c,hw)?;
                    if pc.issued == self.sequences[&(c,hw)] && pc.state == PROG_STATE_RUNNING
                        && is_mon_status_armed_for_id(fab.read_mon_status(c,u32::from(hw))?,id) {
                        break;
                    }
                    std::hint::spin_loop();
                }
            }
            Ok(())
        })();
        launched?;
        self.armed = Some(Armed {slot: ix, ccbs, deadline});
        Ok(())
    }

    /// Submit one compute CCB per card, then wait for exact compute and NIC
    /// completion. No host polling action is needed to advance an exchange.
    pub fn submit(&mut self) -> Result<()> {
        let armed = self.armed.take().ok_or("no armed exchange program")?;
        let p = self.slots[armed.slot].as_ref().unwrap();
        let fab = self.fabric.as_mut().unwrap();
        let result = (|| -> Result<()> {
            // An early arm may have been held while independent work ran.
            // Recheck all ports before the first compute submission.
            for pp in &p.ports {
                fab.check_stop()?;
                let c = pp.port.src_card;
                let hw = pp.port.link.local_port;
                fab.check_async_errors(c)?;
                let ctrl = fab.read_ctrl(c,hw)?;
                let pc = fab.read_prog_ctrl(c,hw)?;
                if ctrl.fault != 0 || ctrl.state != n::READY || pc.state != PROG_STATE_RUNNING
                    || pc.issued != self.sequences[&(c,hw)] || pc.active_gen != pp.entry.prog_gen
                    || pc.active_prog != armed.slot as u32 {
                    return Err(format!("card {c} port {hw} lost armed program before submit").into());
                }
            }
            for (c,ccb) in armed.ccbs.into_iter().enumerate() {
                fab.check_stop()?;
                if Instant::now() >= armed.deadline { return Err("armed program expired".into()); }
                self.active[c] = Some(CG_TARGET_UNKNOWN);
                self.active[c] = Some(fab.cards[c].dag_mut()?.submit_exchange(ccb,p.cards[c].dag.increments())?);
            }
            while self.active.iter().any(Option::is_some) {
                fab.check_stop()?;
                if Instant::now() >= armed.deadline { return Err("compute exchange deadline".into()); }
                for (c, target) in self.active.iter_mut().enumerate() {
                    fab.check_async_errors(c)?;
                    if let Some(t) = *target && fab.wait_compute_cg(c,t,Duration::ZERO)? {
                        *target = Some(CG_TARGET_UNKNOWN);
                        fab.cards[c].dag()?.verify_exchange(t,p.cards[c].dag.counters())?;
                        *target = None;
                    }
                }
                for pp in &p.ports {
                    let c = pp.port.src_card;
                    let hw = pp.port.link.local_port;
                    let ctrl = fab.read_ctrl(c,hw)?;
                    if ctrl.fault != 0 || ctrl.state != n::READY {
                        return Err(format!("card {c} port {hw} exchange fault {}",ctrl.fault).into());
                    }
                }
            }
            // Every compute queue retired. Retain evidence if the independent
            // marker, ACK, monitor or counter checks disagree on any peer.
            self.active.fill(Some(CG_TARGET_UNKNOWN));
            for pp in &p.ports {
                let c = pp.port.src_card;
                let hw = pp.port.link.local_port;
                let seq = self.sequences[&(c,hw)];
                let pc = wait_port_prog_idle(fab,c,hw,seq,armed.deadline,"exchange")?;
                if pc.completed_exchanges != pp.entry.count
                    || pc.pulses().wrapping_sub(pp.before) != u64::from(pp.entry.count)
                    || fab.read_prog_markers(c,hw)? != [0;8] {
                    return Err(format!("card {c} port {hw} completion mismatch").into());
                }
                loop {
                    fab.check_stop()?;
                    fab.check_async_errors(c)?;
                    let got = fab.read_sob(c,u32::from(hw))?;
                    if got == pp.port.expected_local_acks { break; }
                    if got > pp.port.expected_local_acks || Instant::now() >= armed.deadline {
                        return Err(format!("card {c} port {hw} ACK mismatch {got}").into());
                    }
                    std::hint::spin_loop();
                }
            }
            for c in 0..fab.card_count() {
                fab.audit_pool_monitors_idle(c)?;
                fab.check_async_errors(c)?;
                for i in 0..g2cf_proto::network::sm2::NET_SOB_COUNT {
                    let expected = if i < NET_TRIG_OFFSET {
                        p.ports.iter().find(|pp| pp.port.src_card == c && u32::from(pp.port.link.local_port) == i)
                            .map_or(0, |pp| pp.port.expected_local_acks)
                    } else if i < NET_ARR_OFFSET { p.expected_triggers[(i-NET_TRIG_OFFSET) as usize] } else { 0 };
                    if fab.read_sob(c,i)? != expected {
                        return Err(format!("card {c} SOB {} expected {expected}", NET_SOB_BASE+i).into());
                    }
                }
            }
            // All cards are drained. Leave the arrival banks untouched so
            // an unexpected late increment is visible at the next launch.
            for c in 0..fab.card_count() {
                for i in 0..NET_ARR_OFFSET {
                    if fab.read_sob(c,i)? != 0 { fab.clear_sob(c,i)?; }
                }
                fab.cards[c].dag()?.clear_exchange_compute()?;
            }
            self.active.fill(None);
            Ok(())
        })();
        result.map_err(|e| self.stop_on_error(e))
    }

    /// Equivalent to [Self::arm] immediately followed by [Self::submit].
    pub fn run(&mut self, slot: u8) -> Result<()> {
        self.arm(slot)?;
        self.submit()
    }

    fn stop_on_error(&mut self, error: Box<dyn std::error::Error>) -> Box<dyn std::error::Error> {
        let drain = self.abort();
        format!("{error} ({})", drain.as_str()).into()
    }

    /// Terminal abort on all cards. Never reuse a ring or expose outputs after
    /// abort. An uncertain submission or failed disarm preserves all counters.
    pub fn abort(&mut self) -> DrainState {
        if let Some(state) = self.failed { return state; }
        self.armed = None;
        for (c,card) in self.fabric.as_ref().unwrap().cards.iter().enumerate() {
            if card.dag().and_then(|d| d.exchange_info()).is_err() {
                self.active[c] = Some(CG_TARGET_UNKNOWN);
            }
        }
        let state = teardown_uncoordinated_all_cards(&self.topology,
            self.fabric.as_mut().unwrap(), &mut self.sequences, &self.active);
        self.failed = Some(state);
        state
    }

    /// Release QPs, SCAL and device descriptors, then compare health snapshots.
    pub fn close(mut self) -> Result<()> {
        if self.armed.is_some() { self.abort(); }
        disconnect(self.fabric.take().unwrap(), &self.health, self.failed == Some(DrainState::NotDrained))
    }
}

impl Drop for ExchangeSession {
    fn drop(&mut self) {
        if self.fabric.is_some() && (self.armed.is_some() || self.active.iter().any(Option::is_some)) {
            self.abort();
        }
        if let Some(fab) = self.fabric.take()
            && let Err(e) = disconnect(fab, &self.health, self.failed == Some(DrainState::NotDrained)) {
            eprintln!("exchange close failed: {e}");
        }
    }
}

mod model;
