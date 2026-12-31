// SPDX-License-Identifier: MIT OR Apache-2.0
//! Synchronous stock Direct-SCAL DAG executor. Only the final compute
//! target crosses back to the host. All staging and readback is explicit.
use super::*;
use crate::{
    packets::{
        Ccb, Job,
        dag::{Dag, Node},
    },
    tpc::{Authenticated, KERNEL_BYTES},
};
use submit::Timing;
use sync::Resources;
pub mod attribution;
pub(super) mod compact;
mod comparison;
mod fast_sync;
mod fixture;
mod fusion;
mod large;
mod resident;
mod session;
mod slices;
mod sram_placement;
mod tpc_trains;
pub use crate::packets::dag::{
    DynamicBaseLayout, DynamicBaseRef, DynamicBaseSlot, MAX_DYNAMIC_BASE_SLOTS, MmeContextDmaStats,
    SramFootprint,
};
pub use crate::runtime::compute::mme::pair::{
    MME_REPORT_LIMIT, MmeReportPending, RouteFault, RouteRefusal,
};
pub use crate::runtime::pinned::UploadBuffer;
pub use crate::runtime::submit::{MAX_COMPLETION_SPIN, StreamStats, UploadError};
pub use compact::{
    AlternatingConfig, ArenaImage, capacity_sweep, compact_alternating_sweep, compact_arena_check, compact_arena_edge_check, compact_branch_sweep,
    compact_fast_sync_sweep, compact_fusion_sweep, compact_independent_sweep,
    compact_mixed_links_sweep, compact_mixed_pipeline_sweep, compact_pipeline_sweep,
    compact_planned_sweep, compact_planned_sync_sweep, compact_profiles_sweep,
    compact_report_mixed, compact_reused_contexts_sweep, compact_routed_pipeline_sweep,
    compact_setup_sweep, compact_short_sweep, compact_sweep, compact_sync_sweep,
    compact_train_sweep, compact_wide_sweep, grouped_sweep, queue_replay_sweep, queue_sweep,
    reduction_sweep, relay_sweep, report_sweep, route_slice_sweep, snapshot_sweep, stream_sweep,
    window_sweep,
};
pub use fusion::{
    adjacent_sweep, branch_sweep, fast_sync_sweep, fusion_sweep, independent_sweep,
    long_pipeline_sweep, long_run_sweep, matrix_run_sweep, pipeline_sweep, planned_sweep,
    planned_sync_sweep, reduction_pipeline_sweep, short_program_sweep, wide_pair_sweep,
};
pub use large::large_sweep;
pub use resident::resident_sweep;
pub use session::{
    CommandFootprint, CompactSetupPolicy, CoreSightRun, DagBinder, DagConfig, DagSession,
    DeviceMarkers, DynamicDagBinder, Flight,
    FlightBank, FlightProfile, FlightQueue, FlightReport, HBM_APERTURE_BYTES, MAX_HBM_BYTES,
    MAX_COMPACT_SHARED_BYTES, MAX_COMPACT_WIDE_SHARED_BYTES, MAX_SHARED_BYTES,
    MAX_STOCK_SHARED_BYTES,
    MAX_STOCK_WIDE_SHARED_BYTES, MIN_HBM_BYTES, MIN_SHARED_BYTES, PrefetchSession,
    PreparedDag, PreparedFlight, PreparedPrefetch, PreparedQueueTrace, PreparedSplitQueueTrace,
    ProfiledRun, QueueCapture, QueueProfile, ResidentBuffer, RunProfile, RunReport,
    SequenceProfile, SplitQueueCapture, SplitQueueProfile, SplitWorkerInterval, StagedKernel,
    StockCommandPlan, WeightPlacement, WeightSchedule, WeightStaging, WindowTimeline, WindowTiming,
    WorkerInterval,
};
pub use session::{
    DagBreakdown, DagCandidate, DagLimits, DagOwnerIdExhausted, DagProfile, DagReservation, PoolFree,
};
pub(super) use session::{Request, Storage, first_fit};
pub use slices::chain_sweep;
pub use sram_placement::{SramPlacement, sram_placement_sweep};
pub use tpc_trains::{
    tpc_coverage_sweep, tpc_fast_sync_sweep, tpc_fetch_sweep, tpc_packing_sweep, tpc_train_sweep,
    tpc_window_sweep,
};

/// Check the pinned Compact override and time-sync entry point offline.
pub fn queue_trace_preflight() -> Result<()> {
    validate_environment(Images::DagCompactMme)?;
    let api = libraries()?;
    api.check_time_sync_symbol()?;
    after_unload(api, Ok(()))
}

/// Read-only G2R1 port qualification, optionally followed by a guarded
/// mode-zero request. No compute work is submitted by this probe.
pub fn report_probe(request: bool) -> Result<()> {
    let mut owner = DagSession::open_compact_mme_reports(DagConfig::default())?;
    let before = owner.completions();
    if request {
        owner.set_mme_completion_reports(true)?;
        owner.set_mme_completion_reports(false)?;
        owner.set_mme_completion_reports(true)?;
        owner.set_mme_completion_reports(false)?;
    }
    let expected = if request { [0, 1, 2] } else { [0; 3] };
    if delta(owner.completions(), before) != expected
        || owner
            .mme_counters()?
            .ok_or("missing report ARCs")?
            .iter()
            .any(|c| c.mode != 0 || c.flags != 0 || c.wd_seq != 0 || c.fault_code != 0)
    {
        return Err("unexpected probe counters or MME state".into());
    }
    owner.close()?;
    println!("PASS G2R1 boot ports, window and mode zero, request={request}, credits={expected:?}");
    Ok(())
}

/// One complete allocation, including any guards. Supply expected final
/// bytes for every buffer (the initial bytes again for read-only inputs).
pub struct Buffer<'a> {
    pub memory: Memory,
    pub initial: &'a [u8],
    pub expected: &'a [u8],
}

pub struct Report {
    pub buffers: Vec<Vec<u8>>,
    pub sobs: [u32; 8],
    /// Compute, TX and RX credit deltas.
    pub increments: [u64; 3],
    pub submit_to_drain: std::time::Duration,
}

/// Acquire a fresh leased session. Bind nodes against the supplied data
/// and code spans in caller order. Authenticate text before calling this.
/// The first use of each kernel (and each change) must request prefetch.
pub fn execute(
    buffers: &[Buffer<'_>],
    kernels: &[&Authenticated<'_>],
    bind: impl FnOnce(&[Span], &[Span]) -> Result<Vec<Node>>,
) -> Result<Report> {
    with_session(|s| {
        let start = s.counts();
        let prepared = s.prepare(buffers, kernels, bind, false)?;
        let (timing, outputs, sobs) = prepared.trial(s, buffers, Some(&prepared.graph))?;
        prepared.check_images(s)?;
        Ok(Report {
            buffers: outputs,
            sobs,
            increments: delta(s.counts(), start),
            submit_to_drain: timing.drained,
        })
    })
}

/// Run paired serial and single-publication qualification under one lease.
pub fn sweep(path: &Path) -> Result<()> {
    with_add(path, false, fixture::run)
}

/// Run paired 3-publication and single-publication fan-in / fan-out slice DAG
/// qualification under one lease.
pub fn slices(path: &Path) -> Result<()> {
    with_pair(path, |pair| {
        with_hbm_session(slices::HBM_POOL, |s| slices::run(s, pair))
    })
}

fn with_pair(path: &Path, run: impl FnOnce(&Authenticated<'_>) -> Result<()>) -> Result<()> {
    use crate::{kernel::Kernel, tpc::BF16_PAIR};
    let data = fs::read(path)?;
    let kernel = if data.starts_with(b"\x7fELF") {
        Kernel::elf(&data, ".text")?
    } else {
        Kernel::binary(&data)?
    };
    let pair = BF16_PAIR.authenticate(kernel)?;
    run(&pair)
}

fn delta(end: [u64; 3], start: [u64; 3]) -> [u64; 3] {
    std::array::from_fn(|i| end[i] - start[i])
}

struct Prepared {
    buffers: Vec<Span>,
    images: Vec<(Span, Vec<u8>)>,
    graph: Dag,
    grouped: Option<Dag>,
    serial: Vec<Job>,
    sync: Resources,
}

impl Session {
    fn counts(&self) -> [u64; 3] {
        [
            self.compute.state.current_value,
            self.tx.state.current_value,
            self.rx.state.current_value,
        ]
    }

    fn preflight_graph(&self, graph: &Dag) -> Result<()> {
        self.compute
            .state
            .current_value
            .checked_add(u64::from(graph.increments()))
            .ok_or("DAG target overflow")?;
        Ok(graph.preflight(
            self.compute.builder()?,
            self.compute.info.index,
            self.compute.completion(),
            [self.mme.num_completions, self.tpc.num_completions],
            self.compute.state.sos_num,
        )?)
    }

    // Encode every window before publishing the first. The single-CCB
    // path allocates only its builder.
    fn encode_graph(&self, graph: &Dag) -> Result<(Ccb, Vec<Ccb>)> {
        if graph.windows.is_empty() {
            Ok((self.dag_ccb(graph)?, Vec::new()))
        } else {
            let mut ccbs = self.dag_windows(graph)?;
            let last = ccbs.pop().ok_or("missing final DAG window")?;
            Ok((last, ccbs))
        }
    }

    fn dag_windows(&self, graph: &Dag) -> Result<Vec<Ccb>> {
        self.compute
            .state
            .current_value
            .checked_add(u64::from(graph.increments()))
            .ok_or("DAG target overflow")?;
        Ok(graph.window_ccbs(
            self.compute.builder()?,
            self.compute.info.index,
            self.compute.completion(),
            [self.mme.num_completions, self.tpc.num_completions],
            self.compute.state.sos_num,
        )?)
    }

    fn dag_ccb(&self, graph: &Dag) -> Result<Ccb> {
        self.compute
            .state
            .current_value
            .checked_add(u64::from(graph.increments()))
            .ok_or("DAG target overflow")?;
        Ok(graph.enqueue(
            self.compute.builder()?,
            self.compute.info.index,
            self.compute.completion(),
            [self.mme.num_completions, self.tpc.num_completions],
            self.compute.state.sos_num,
        )?)
    }

    fn prepare(
        &mut self,
        buffers: &[Buffer<'_>],
        kernels: &[&Authenticated<'_>],
        bind: impl FnOnce(&[Span], &[Span]) -> Result<Vec<Node>>,
        benchmark: bool,
    ) -> Result<Prepared> {
        let shared = self.shared_span()?;
        if !Span::disjoint(&[shared, self.hbm, self.sram]) {
            return Err("overlapping live pools".into());
        }
        let mut h = Arena::hbm(self.hbm.address(), self.hbm.bytes())?;
        let mut s = Arena::sram(self.sram.bytes())?;
        let mut cmd = Arena::hbm(shared.address(), shared.bytes())?;
        let mut spans = Vec::new();
        for b in buffers {
            if b.initial.len() != b.expected.len() {
                return Err("invalid DAG reference length".into());
            }
            let arena = match b.memory {
                Memory::Hbm => &mut h,
                Memory::Sram => &mut s,
            };
            spans.push(arena.persistent(b.initial.len() as u64, 128)?);
        }
        let code = kernels
            .iter()
            .map(|_| cmd.persistent(KERNEL_BYTES, KERNEL_BYTES))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let bindings: Vec<_> = code.iter().copied().zip(kernels.iter().copied()).collect();
        let nodes = bind(&spans, &code)?;
        let used = code
            .last()
            .map_or(0, |c| c.address() + c.bytes() - shared.address());
        let commands = shared.subspan(used, shared.bytes() - used)?;
        let sync = Resources::discover(&self.dev)?;
        if sync.all_counters() != [0; 8] {
            return Err("private DAG counters already in use".into());
        }
        let graph = Dag::new(&nodes, &spans, commands, &bindings, &sync.pool)?;
        self.dag_ccb(&graph)?;
        let mut images: Vec<_> = bindings
            .iter()
            .map(|(span, k)| (*span, k.image()))
            .collect();
        let (serial, grouped) = if benchmark {
            let offset = graph.image().0.bytes();
            let control = commands.subspan(offset, commands.bytes() - offset)?;
            let (dest, image, jobs) = Dag::serial(&nodes, &spans, control, &bindings)?;
            images.push((dest, image));
            let offset = offset + dest.bytes();
            let space = commands.subspan(offset, commands.bytes() - offset)?;
            let grouped = Dag::new_grouped(&nodes, &spans, space, &bindings, &sync.pool)?;
            self.dag_ccb(&grouped)?;
            if grouped.configuration() != graph.configuration() {
                return Err("grouped DAG changed monitor configuration".into());
            }
            (jobs, Some(grouped))
        } else {
            (vec![], None)
        };
        let p = Prepared {
            buffers: spans,
            images,
            graph,
            grouped,
            serial,
            sync,
        };
        for (span, image) in p.images() {
            self.upload(span, image)?;
        }
        p.check_images(self)?;
        p.sync.configure(&self.dev.api, p.graph.configuration())?;
        Ok(p)
    }
}

impl Prepared {
    fn images(&self) -> impl Iterator<Item = (Span, &[u8])> {
        self.images
            .iter()
            .map(|(s, b)| (*s, b.as_slice()))
            .chain([self.graph.image()])
            .chain(self.grouped.iter().map(Dag::image))
    }

    fn check_images(&self, s: &mut Session) -> Result<()> {
        for (span, image) in self.images() {
            if s.download(span)? != image {
                return Err("DAG command or kernel image mismatch".into());
            }
        }
        Ok(())
    }

    fn trial(
        &self,
        s: &mut Session,
        buffers: &[Buffer<'_>],
        graph: Option<&Dag>,
    ) -> Result<(Timing, Vec<Vec<u8>>, [u32; 8])> {
        if self.sync.all_counters() != [0; 8] || buffers.len() != self.buffers.len() {
            return Err("invalid DAG initial state".into());
        }
        for (&span, b) in self.buffers.iter().zip(buffers) {
            s.upload(span, b.initial)?;
        }
        let mut expected = [0; 8];
        let timing = if let Some(graph) = graph {
            expected[..2].copy_from_slice(&graph.counters());
            let ccb = s.dag_ccb(graph)?;
            s.compute.submit(&s.dev, ccb, graph.increments())?
        } else {
            let mut total: Option<Timing> = None;
            for job in &self.serial {
                let mut ccb = s.compute.builder()?;
                ccb.compute(
                    s.compute.info.index,
                    s.compute.completion(),
                    std::slice::from_ref(job),
                )?;
                let next = s.compute.submit(&s.dev, ccb, 1)?;
                if let Some(t) = &mut total {
                    t.completed = next.completed;
                    t.drained = next.completed - t.submitted;
                    t.doorbell += next.doorbell;
                } else {
                    total = Some(next);
                }
            }
            total.ok_or("missing serial control")?
        };
        let sobs = self.sync.all_counters();
        if sobs != expected {
            return Err(format!("DAG SOBs {sobs:?}, expected {expected:?}").into());
        }
        let mut outputs = Vec::new();
        for (i, (&span, b)) in self.buffers.iter().zip(buffers).enumerate() {
            let data = s.download(span)?;
            if data != b.expected {
                let at = data.iter().zip(b.expected).position(|(x, y)| x != y);
                return Err(format!("DAG buffer {i} differs at byte {at:?}").into());
            }
            outputs.push(data);
        }
        if graph.is_some() {
            self.sync.clear_pair(&s.dev.api)?;
        }
        Ok((timing, outputs, sobs))
    }
}
