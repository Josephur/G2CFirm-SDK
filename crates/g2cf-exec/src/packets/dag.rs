// SPDX-License-Identifier: MIT OR Apache-2.0
//! Checked Direct-SCAL compute DAGs. Node numbers are indices in the input slice.
//! A single CCB holds multiple fenced lists. No host wait occurs between them.

use super::*;
use crate::{
    arena::{Arena, Span},
    packets::train::Train,
    tpc::{Authenticated, Cache, Element, Launch},
};
use g2cf_mme_desc::{BLayout, CMD_COMMIT, DenseF32Batch, Fp32Gemm, Gemm, Input, PairedReduction};

mod branches;
mod chains;
pub use branches::Branch;
mod compact;
mod dispatch_map;
pub use dispatch_map::DispatchInfo;
pub(crate) mod dynamic_bases;
pub use dynamic_bases::{
    DynamicBaseLayout, DynamicBasePlan, DynamicBaseRef, DynamicBaseSlot, MAX_DYNAMIC_BASE_SLOTS,
    QmanReplayState, ReplayOp, final_register_state, replay_qman_program, replayed_edma_copies,
};
mod edma;
mod edma_issues;
mod edma_pipeline;
pub use edma::EdmaTransfer;
pub use edma_issues::EdmaIssue;
mod exchange;
mod exchange_waiter;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod exchange_lists;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) use exchange_lists::ExchangeList;
pub use exchange::{
    COMPUTE_MON_BASE, COMPUTE_MON_COUNT, COMPUTE_SOB_BASE, COMPUTE_SOB_COUNT,
    DEFAULT_ACKREQ_STRIDE, DEFAULT_STRIPE_CUTOFF_BYTES, DirectedTransfer, EXTERNAL_CALLER_SOBS,
    ExchangeError, ExchangePlan, ExchangeStepSpec, ExchangeWaiter, ExternalSignal, ExternalWait, HwReduction,
    MAX_EXCHANGE_BYTES, MAX_RESIDENT_PROGRAMS, PlanPort, PlannedExchange, ProgramBoundarySpans,
    SIGNAL_ONLY_DUMMY_BYTES, SobBudget, validate_cross_step_receive_reuse,
    verify_matching_schedule_digests,
};
mod fast_sync;
mod independent;
mod mme_replay;
mod mme_run;
mod owner;
pub use owner::CompactOwner;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) use owner::{OwnerPlan, needs_table};
mod parallel;
pub(crate) use parallel::GraphNodes;
pub use parallel::ParallelGemm;
mod pipeline;
mod planning;
pub use planning::{ChainBlock, PairBlock, ScheduleReport, WorkGroup, WorkKind};
#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
mod markers;
#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
pub use markers::MmeContextDmaStats;
#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
mod workers;
#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
pub(crate) use workers::WorkerSlot;
#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
mod split_workers;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) use split_workers::{SPLIT_CANARY, SplitWorkerSlot};
mod sram_footprint;
pub use sram_footprint::SramFootprint;
#[cfg(test)]
mod tests;
mod tpc_train;
mod validate;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) use validate::{Access, accesses, flight_accesses, graph_accesses};
mod wide_compact;
mod window_pages;
mod windows;
use fast_sync::Signals;
use windows::{Partition, Window};

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) use compact::share_hbm2_window;
pub use compact::{CompactTrain, MAX_COMPACT_ROWS};
pub(crate) use compact::{DagCompactPlan, EarlyEnd};

const PAGE: usize = 4096;
const CONTEXT: usize = 3072;
const ECB: usize = 3328;
const RING: usize = 65536;

/// Work is always encoded from checked descriptors. No raw QMAN input.
#[derive(Clone)]
pub enum Operation {
    Gemm(Gemm),
    Fp32(Fp32Gemm),
    /// Native FP32 operands and store. One work descriptor per engine.
    /// Supported in stock tiled windows and stock exchange graphs.
    ///
    /// A [DenseF32Batch::k_half] selection is an ordinary store of that
    /// partial product. An [DenseF32Batch::add_to_output] selection updates
    /// a seed, an earlier dense FP32 store in the same graph, which every
    /// run rewrites first. The seed must contain the destination, have no
    /// reader before the update, and precede it. Disjoint updates may share
    /// one seed. No byte is updated twice. A graph with an update may contain
    /// ordinary GEMMs, FP32 batches and TPC launches. It refuses marker, worker
    /// and split queue trace images. Use [Dag::with_tiled_dependencies].
    DenseF32(DenseF32Batch),
    /// Two ordered MME activations with a single final store and completion.
    Reduction(PairedReduction),
    Tpc(Launch),
    /// A checked compute eDMA transfer, striped across the five compute ranks.
    Edma(EdmaTransfer),
    CompactMme(CompactTrain),
    /// Raise the per-lane SM2 network trigger SOBs for card-started exchange `k`
    /// after all `after` predecessors have finished.
    ExternalSignal(ExternalSignal),
    /// Hold only dependants until all peer arrivals for card-started exchange `k`
    /// have landed on SM2 `arr[k & 1]`.
    ExternalWait(ExternalWait),
}

#[derive(Clone)]
pub struct Node {
    pub op: Operation,
    /// Distinct direct predecessors, in any order. Control edges are allowed.
    pub after: Vec<usize>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct KernelBinding {
    pub(crate) window: Span,
    pub(crate) digest: [u8; 48],
    pub(crate) needs_h6: bool,
}

impl KernelBinding {
    pub(crate) fn from_authenticated(window: Span, kernel: &Authenticated<'_>) -> Self {
        Self {
            window,
            digest: kernel.digest(),
            needs_h6: kernel.needs_h6(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Dispatch {
    Single(Job, u32, u32),
    Fused([(Job, u32, u32); 2]),
    Independent([(Job, u32, u32); 2]),
    // Both lists can have internal and opposite-engine dependencies.
    Pipeline([(Job, u32, u32); 2]),
    // Starts on both groups, with a virtual TPC wait on MME WD 1.
    Prefixed([(Job, u32, u32); 2]),
    // MME -> TPC. The next fenced TPC list signals all readers.
    Forward([(Job, u32, u32); 2]),
    Three([(Job, u32, u32); 3]),
    // Paired static MME page raising network trigger SOBs for ExternalSignal.
    ExternalSignal(Job),
    // Paired static MME page arming row 640 on arr[k & 1], waiting, subtracting, clearing prev trig, waking CP1.
    ExternalWait(Job),
}

// A few policies in these two enums are selected only by the live DAG
// owner or tests. Keep their lowering in the portable planner as well.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Fusion {
    Chains,
    Trains,
    Independent,
    EdmaPipeline,
    EdmaRetire,
    Planned,
    PlannedFastSync,
    WidePairs,
    #[cfg_attr(
        not(any(test, all(target_os = "linux", target_arch = "x86_64"))),
        expect(dead_code)
    )]
    RoutedSync,
    LongRuns,
    Pipelined,
    PipelinedShort,
    ReductionPipeline,
    LongPipeline,
    #[cfg_attr(
        not(any(test, all(target_os = "linux", target_arch = "x86_64"))),
        expect(dead_code)
    )]
    RoutedPipeline,
    MixedPipeline,
    #[cfg_attr(
        not(any(test, all(target_os = "linux", target_arch = "x86_64"))),
        expect(dead_code)
    )]
    BalancedMixed,
    MixedThroughput,
    TiledMixed,
    WindowedTiled,
    ReusedContexts,
    ShortPrograms,
    FastSync,
}

// Compact graphs keep all train boundaries, including the static MME
// dispatch that resets the firmware cursor in a single-train graph.
#[derive(Clone, Copy)]
pub(crate) enum Signaling {
    PerNode,
    Grouped,
    Fused {
        table: Option<Span>,
        depth: u32,
        policy: Fusion,
    },
    Chains,
    Compact(Span),
    CompactGrouped(Span),
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    Windowed(WindowPolicy),
    #[cfg_attr(
        not(any(test, all(target_os = "linux", target_arch = "x86_64"))),
        expect(dead_code)
    )]
    CompactWindowed(Span, WindowPolicy),
}

impl Signaling {
    /// Stock tiled windows below a completion group of `depth` credits.
    /// The owning session and the offline page count both encode with this.
    pub(crate) fn tiled_windows(depth: u32) -> Self {
        Self::Fused {
            table: None,
            depth,
            policy: Fusion::WindowedTiled,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct WindowPolicy {
    pub depth: u32,
    pub pair_relays: bool,
}

/// Resident pages and immutable monitor configuration for a checked schedule.
/// Keep the data, code, command allocation and private SM pools exclusive
/// through the last CG increment.
pub struct Dag {
    storage: Span,
    image: Vec<u8>,
    dispatches: Vec<Dispatch>,
    pub(crate) windows: Vec<Window>,
    configuration: Vec<(usize, u32)>,
    counters: [u32; 2],
    edma_counter: u32,
    edma_bank_counter: u32,
    edma_retired: bool,
    // Preserve the validated order, including contracted TPC/Compact pairs,
    // when projecting a copy graph onto a subset of its root transfers.
    pub(crate) copy_order: Box<[usize]>,
    needs_h6: bool,
    compact: Option<DagCompactPlan>,
    stock_mme_wds: u32,
    short_mme_programs: bool,
    parallel: parallel::Plan,
    issued_mme_wds: u32,
    tpc_train_lengths: Vec<u8>,
    report: Option<Box<ScheduleReport>>,
    dispatch_map: Box<[DispatchInfo]>,
    linear: dispatch_map::LinearGroups,
    widest: Option<dispatch_map::WideProduct>,
    updates_outputs: bool,
    external_exchanges: u32,
    compile_bases: Option<DynamicBaseLayout>,
    dynamic_active_groups: u8,
    dynamic_bases: Option<DynamicBasePlan>,
    sram_footprint: SramFootprint,
}

impl Dag {
    /// Data, command capacity and authenticated code windows must be separate
    /// live suballocations. Upload and verify all images before submission.
    ///
    /// Table-free, stock-MME offline constructor: rejects any H6-requiring TPC
    /// kernel and any Compact MME train. Mixed H6 and Compact MME DAGs must be
    /// prepared through an owning live runtime session with verified capabilities.
    /// [Self::new_tiled_mixed_routed] compiles Compact trains offline.
    pub fn new(
        nodes: &[Node],
        buffers: &[Span],
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
    ) -> Result<Self> {
        Self::stock(nodes, buffers, commands, kernels, pool, Signaling::PerNode)
    }

    /// Like [`Self::new`], admitting ordered scratch and receive-buffer rewrites
    /// inside `reuse` spans in the plain mixed DAG.
    pub fn new_reusing(
        nodes: &[Node],
        buffers: &[Span],
        reuse: &[Span],
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
    ) -> Result<Self> {
        Self::stock_reusing(
            nodes,
            buffers,
            reuse,
            commands,
            kernels,
            pool,
            Signaling::PerNode,
        )
    }

    /// Same validation and work order as [`Self::new`]. Consecutive independent
    /// producers on one group share a signal. Sinks drain through the CG.
    pub fn new_grouped(
        nodes: &[Node],
        buffers: &[Span],
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
    ) -> Result<Self> {
        Self::stock(nodes, buffers, commands, kernels, pool, Signaling::Grouped)
    }

    /// Like [`Self::new`], compiling tensor references to `dynamic` template
    /// spans into `PACKET_WREG_64_SHORT` / `PACKET_WREG_64_LONG` packets
    /// relative to `QMAN_WR64_BASE_ADDR0..K-1`.
    pub fn new_dynamic(
        nodes: &[Node],
        buffers: &[Span],
        dynamic: &DynamicBaseLayout,
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
    ) -> Result<Self> {
        Self::stock_dynamic(
            nodes,
            buffers,
            &[],
            dynamic,
            commands,
            kernels,
            pool,
            Signaling::PerNode,
        )
    }

    /// Like [`Self::new_grouped`], with per-launch dynamic base slots.
    pub fn new_dynamic_grouped(
        nodes: &[Node],
        buffers: &[Span],
        dynamic: &DynamicBaseLayout,
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
    ) -> Result<Self> {
        Self::stock_dynamic(
            nodes,
            buffers,
            &[],
            dynamic,
            commands,
            kernels,
            pool,
            Signaling::Grouped,
        )
    }

    /// Like [`Self::new_short_programs`], with per-launch dynamic base slots.
    pub fn new_dynamic_short_programs(
        nodes: &[Node],
        buffers: &[Span],
        dynamic: &DynamicBaseLayout,
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
    ) -> Result<Self> {
        Self::stock_dynamic(
            nodes,
            buffers,
            &[],
            dynamic,
            commands,
            kernels,
            pool,
            Signaling::Fused {
                table: None,
                depth: 0,
                policy: Fusion::ShortPrograms,
            },
        )
    }

    /// Like [`Self::new_mixed_pipeline`], with per-launch dynamic base slots.
    pub fn new_dynamic_mixed_pipeline(
        nodes: &[Node],
        buffers: &[Span],
        reuse: &[Span],
        dynamic: &DynamicBaseLayout,
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
    ) -> Result<Self> {
        Self::stock_dynamic(
            nodes,
            buffers,
            reuse,
            dynamic,
            commands,
            kernels,
            pool,
            Signaling::Fused {
                table: None,
                depth: 0,
                policy: Fusion::MixedThroughput,
            },
        )
    }

    /// Offline stock tiled windows with per-launch dynamic base slots.
    #[allow(clippy::too_many_arguments)]
    pub fn new_dynamic_tiled_windows(
        nodes: &[Node],
        buffers: &[Span],
        reuse: &[Span],
        dynamic: &DynamicBaseLayout,
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
        depth: u32,
    ) -> Result<Self> {
        Self::stock_dynamic(
            nodes,
            buffers,
            reuse,
            dynamic,
            commands,
            kernels,
            pool,
            Signaling::tiled_windows(depth),
        )
    }

    /// Offline two-bank eDMA pipeline with per-launch dynamic base slots.
    pub fn new_dynamic_edma_pipeline(
        nodes: &[Node],
        buffers: &[Span],
        dynamic: &DynamicBaseLayout,
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
    ) -> Result<Self> {
        Self::stock_dynamic(
            nodes,
            buffers,
            &[],
            dynamic,
            commands,
            kernels,
            pool,
            Signaling::Fused {
                table: None,
                depth: 0,
                policy: Fusion::EdmaRetire,
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn stock_dynamic(
        nodes: &[Node],
        buffers: &[Span],
        reuse: &[Span],
        dynamic: &DynamicBaseLayout,
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
        signaling: Signaling,
    ) -> Result<Self> {
        let bindings: Vec<_> = kernels
            .iter()
            .map(|&(w, k)| KernelBinding::from_authenticated(w, k))
            .collect();
        Self::build_with_dynamic(
            &GraphNodes::plain(nodes).reusing(reuse),
            buffers,
            commands,
            &bindings,
            pool,
            None,
            signaling,
            Some(dynamic),
        )
    }

    fn stock(
        nodes: &[Node],
        buffers: &[Span],
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
        signaling: Signaling,
    ) -> Result<Self> {
        Self::stock_reusing(nodes, buffers, &[], commands, kernels, pool, signaling)
    }

    fn stock_reusing(
        nodes: &[Node],
        buffers: &[Span],
        reuse: &[Span],
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
        signaling: Signaling,
    ) -> Result<Self> {
        let bindings: Vec<_> = kernels
            .iter()
            .map(|&(w, k)| KernelBinding::from_authenticated(w, k))
            .collect();
        Self::build(
            &GraphNodes::plain(nodes).reusing(reuse),
            buffers,
            commands,
            &bindings,
            pool,
            None,
            signaling,
        )
        .inspect(|dag| dag.check_page_bound(nodes))
    }

    #[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
    #[allow(dead_code)]
    pub(crate) fn new_with_h6(
        nodes: &[Node],
        buffers: &[Span],
        commands: Span,
        kernels: &[KernelBinding],
        pool: &SyncPool,
        h6: Option<(&h6::VerifiedH6, Span)>,
    ) -> Result<Self> {
        Self::new_with_capabilities(
            nodes,
            buffers,
            commands,
            kernels,
            pool,
            h6,
            Signaling::PerNode,
        )
    }

    #[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
    pub(crate) fn new_with_capabilities(
        nodes: &[Node],
        buffers: &[Span],
        commands: Span,
        kernels: &[KernelBinding],
        pool: &SyncPool,
        h6: Option<(&h6::VerifiedH6, Span)>,
        signaling: Signaling,
    ) -> Result<Self> {
        Self::compile(
            &GraphNodes::plain(nodes),
            buffers,
            commands,
            kernels,
            pool,
            h6,
            signaling,
        )
    }

    #[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
    pub(crate) fn compile(
        graph: &GraphNodes<'_>,
        buffers: &[Span],
        commands: Span,
        kernels: &[KernelBinding],
        pool: &SyncPool,
        h6: Option<(&h6::VerifiedH6, Span)>,
        signaling: Signaling,
    ) -> Result<Self> {
        let verified_table = match h6 {
            Some((proof, table)) => {
                if !proof.matches(table) {
                    return Err(PacketError::Sync);
                }
                Some(table)
            }
            None => None,
        };
        Self::build(
            graph,
            buffers,
            commands,
            kernels,
            pool,
            verified_table,
            signaling,
        )
        .inspect(|dag| dag.check_page_bound(graph.nodes))
    }

    // An owning session never offers the encoder more than this bound.
    // Direct callers may, so a debug build checks the bound itself there.
    fn check_page_bound(&self, nodes: &[Node]) {
        if self.dynamic_bases.is_some() {
            debug_assert!(
                Self::command_pages_upper_bound_dynamic(nodes)
                    .is_ok_and(|n| self.reserved_bytes() <= (n * PAGE) as u64),
                "dynamic command page bound is too small"
            );
        } else {
            debug_assert!(
                Self::command_pages_upper_bound(nodes).is_ok_and(|n| self.image.len() <= n * PAGE),
                "command page bound is too small"
            );
        }
    }

    #[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
    pub(crate) fn page_count(nodes: &[Node]) -> Result<usize> {
        Self::command_pages_upper_bound(nodes)
    }

    #[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
    pub(crate) fn page_count_dynamic(nodes: &[Node]) -> Result<usize> {
        Self::command_pages_upper_bound_dynamic(nodes)
    }

    /// Upper bound on 4 KiB command pages for a dynamic-base DAG, including
    /// the dedicated per-launch `QMAN_WR64_BASE_ADDR` prefix page and
    /// `CORE_CTX`-encoded eDMA programs.
    pub fn command_pages_upper_bound_dynamic(nodes: &[Node]) -> Result<usize> {
        if nodes.is_empty() {
            return Err(PacketError::Empty);
        }
        let mut pages = 1usize; // dedicated 4 KiB dynamic base-load prefix page
        for node in nodes {
            let add = match &node.op {
                Operation::Gemm(g) => {
                    g.tile_count().checked_add(1).ok_or(PacketError::Length)? as usize
                }
                Operation::Fp32(g) => {
                    g.tile_count().checked_add(1).ok_or(PacketError::Length)? as usize
                }
                Operation::DenseF32(_) => 2,
                Operation::Reduction(_) => {
                    let gates = node.after.len().checked_mul(6).ok_or(PacketError::Length)?;
                    reduction_pages_dynamic(gates)? + 1
                }
                Operation::Tpc(_) => usize::from(!node.after.is_empty()) + 2,
                Operation::Edma(t) => t.dynamic_pages(node.after.len())?,
                Operation::CompactMme(t) => {
                    let gate_words = node.after.len().checked_mul(6).ok_or(PacketError::Length)?;
                    Train::pages_for(t.slots() as usize, t.full_reloads(), gate_words, true)?
                        .checked_add(1)
                        .ok_or(PacketError::Length)?
                }
                Operation::ExternalWait(w) if w.waiter == ExchangeWaiter::ComputeEdma(0) => {
                    exchange_waiter::pages(node.after.len())?
                }
                Operation::ExternalSignal(_) | Operation::ExternalWait(_) => 1,
            };
            pages = pages.checked_add(add).ok_or(PacketError::Length)?;
        }
        Ok(pages)
    }

    /// Command pages to reserve for one TPC node, whatever its predecessors.
    /// Use it for a kernel that needs H6. Such a launch can only be bound by
    /// an owning session, so it cannot be part of an offline node list.
    pub const TPC_NODE_PAGES: usize = 3;

    /// Upper bound on the 4 KiB command pages that preparing `nodes` as one
    /// program can use, under any policy. Opens no device and reads no memory,
    /// so a caller can size a command arena or drop optional programs first.
    ///
    /// Bind the nodes to placeholder [Arena] spans of the final shapes. The
    /// result depends on the operations and the length of each `after` list,
    /// not on addresses. Add [Self::TPC_NODE_PAGES] per kernel that needs H6.
    ///
    /// A free run of this many contiguous pages is always enough: the owning
    /// session never offers the encoder more. Packed, tiled, windowed and
    /// chained programs usually keep far fewer pages. Unused pages are free
    /// again once the program is prepared, so the sum over all programs is
    /// sufficient but not tight. Only the program being prepared needs its
    /// whole bound.
    ///
    /// For a program of [`DagSession::prepare_tiled_windows`] or its reusing
    /// variant, [Self::tiled_window_pages] gives the pages it really keeps.
    ///
    /// [`DagSession::prepare_tiled_windows`]: crate::runtime::dag::DagSession::prepare_tiled_windows
    ///
    /// The bound covers one command image. A prefetch plan prepares two to
    /// four, and its refill also holds the copies: add an [Operation::Edma]
    /// node per copy. Kernel windows, Compact run tables and trace scratch
    /// are separate. An empty list or a node beyond the encoder's limits is
    /// an error. Success does not prove that the graph is valid.
    ///
    /// ```
    /// use g2cf_exec::{arena::Arena, packets::dag::{Dag, Node, Operation}};
    /// use g2cf_mme_desc::{Gemm, Input};
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// // Placeholder addresses. No allocation exists yet.
    /// let mut hbm = Arena::hbm(0x1001_6000_8000_0000, 64 << 20)?;
    /// let a = hbm.persistent(64 * 1024 * 2, 128)?;
    /// let b = hbm.persistent(1024 * 512 * 2, 128)?;
    /// let c = hbm.persistent(64 * 512 * 2, 128)?;
    /// let product = Gemm::contiguous(
    ///     64, 1024, 512, Input::Bf16, a.address(), b.address(), c.address(),
    /// )?;
    /// let nodes = [Node { op: Operation::Gemm(product), after: vec![] }];
    /// let pages = Dag::command_pages_upper_bound(&nodes)?;
    /// assert_eq!(pages, product.tile_count() as usize + 1);
    /// # Ok(())
    /// # }
    /// ```
    pub fn command_pages_upper_bound(nodes: &[Node]) -> Result<usize> {
        if nodes.is_empty() {
            return Err(PacketError::Empty);
        }
        let mut pages = 0usize;
        for node in nodes {
            let add = match &node.op {
                Operation::Gemm(g) => {
                    g.tile_count().checked_add(1).ok_or(PacketError::Length)? as usize
                }
                Operation::Fp32(g) => {
                    g.tile_count().checked_add(1).ok_or(PacketError::Length)? as usize
                }
                Operation::DenseF32(_) => 2,
                // Four full programs, two contexts and three ECB chunks,
                // plus up to 64 monitor gates per engine and one signal page.
                Operation::Reduction(_) => {
                    let gates = node.after.len().checked_mul(6).ok_or(PacketError::Length)?;
                    reduction_pages(gates)? + 1
                }
                Operation::Tpc(_) => usize::from(!node.after.is_empty()) + 2,
                Operation::Edma(t) => t.pages(node.after.len())?,
                Operation::CompactMme(t) => {
                    let gate_words = node.after.len().checked_mul(6).ok_or(PacketError::Length)?;
                    Train::pages_for(t.slots() as usize, t.full_reloads(), gate_words, true)?
                        .checked_add(1)
                        .ok_or(PacketError::Length)?
                }
                Operation::ExternalWait(w) if w.waiter == ExchangeWaiter::ComputeEdma(0) => {
                    exchange_waiter::pages(node.after.len())?
                }
                Operation::ExternalSignal(_) | Operation::ExternalWait(_) => 1,
            };
            pages = pages.checked_add(add).ok_or(PacketError::Length)?;
        }
        Ok(pages)
    }

    fn build(
        graph: &GraphNodes<'_>,
        buffers: &[Span],
        commands: Span,
        kernels: &[KernelBinding],
        pool: &SyncPool,
        verified_h6_table: Option<Span>,
        signaling: Signaling,
    ) -> Result<Self> {
        Self::build_with_dynamic(
            graph,
            buffers,
            commands,
            kernels,
            pool,
            verified_h6_table,
            signaling,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_with_dynamic(
        graph: &GraphNodes<'_>,
        buffers: &[Span],
        commands: Span,
        kernels: &[KernelBinding],
        pool: &SyncPool,
        verified_h6_table: Option<Span>,
        signaling: Signaling,
        dynamic_bases: Option<&DynamicBaseLayout>,
    ) -> Result<Self> {
        Self::build_with_options(
            graph,
            buffers,
            commands,
            kernels,
            pool,
            verified_h6_table,
            signaling,
            dynamic_bases,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_with_options(
        graph: &GraphNodes<'_>,
        buffers: &[Span],
        commands: Span,
        kernels: &[KernelBinding],
        pool: &SyncPool,
        verified_h6_table: Option<Span>,
        signaling: Signaling,
        dynamic_bases: Option<&DynamicBaseLayout>,
        sram_capacity: Option<u64>,
    ) -> Result<Self> {
        let Some(layout) = dynamic_bases else {
            return Self::build_inner(
                graph,
                buffers,
                commands,
                kernels,
                pool,
                verified_h6_table,
                signaling,
                None,
                sram_capacity,
            );
        };
        if layout.overlaps_any(commands) || buffers.iter().any(|&b| layout.overlaps_any(b)) {
            return Err(PacketError::Address);
        }
        for node in graph.nodes {
            match &node.op {
                Operation::CompactMme(t) => {
                    for s in [t.a(), t.b_accessed(), t.c(), t.routes()] {
                        if layout.overlaps_any(s) {
                            return Err(PacketError::Job);
                        }
                    }
                }
                Operation::ExternalSignal(_) | Operation::ExternalWait(_) => {
                    return Err(PacketError::UnsupportedExchangePath);
                }
                Operation::Tpc(t) if layout.overlaps_any(t.code) => {
                    return Err(PacketError::Address);
                }
                _ => {}
            }
        }
        let mut all_buffers = Vec::with_capacity(buffers.len() + layout.slot_count());
        all_buffers.extend_from_slice(buffers);
        all_buffers.extend_from_slice(layout.template_spans());
        let mut dag = Self::build_inner(
            graph,
            &all_buffers,
            commands,
            kernels,
            pool,
            verified_h6_table,
            signaling,
            Some(layout),
            sram_capacity,
        )?;
        dag.compile_bases = None;
        let prefix_page = dag
            .storage
            .subspan(dag.image.len() as u64, PAGE as u64)
            .map_err(|_| PacketError::CommandSpace)?;
        let all_accesses = validate::graph_accesses(graph, &all_buffers)?;
        let plan =
            DynamicBasePlan::build(layout, &all_accesses, dag.dynamic_active_groups, prefix_page)?;
        plan.audit_no_template_leaks(&dag.image)?;
        dag.dynamic_bases = Some(plan);
        Ok(dag)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_inner(
        graph: &GraphNodes<'_>,
        buffers: &[Span],
        commands: Span,
        kernels: &[KernelBinding],
        pool: &SyncPool,
        verified_h6_table: Option<Span>,
        signaling: Signaling,
        dynamic_bases: Option<&DynamicBaseLayout>,
        sram_capacity: Option<u64>,
    ) -> Result<Self> {
        let nodes = graph.nodes;
        let has_exchange = nodes.iter().any(|n| {
            matches!(
                n.op,
                Operation::ExternalSignal(_) | Operation::ExternalWait(_)
            )
        });
        if has_exchange {
            // Signals use the fixed MME rows. Waiters also require SM2. Keep the stock
            // and routed partitions in topological order across each cut.
            if pool.sm_base() != g2cf_proto::network::sm2::SM2_BASE_64
                || pool.first_sob() != COMPUTE_SOB_BASE || pool.first_monitor() != COMPUTE_MON_BASE
            {
                return Err(PacketError::Sync);
            }
            if !matches!(signaling, Signaling::PerNode | Signaling::Compact(_) | Signaling::Fused {
                policy: Fusion::TiledMixed | Fusion::MixedThroughput | Fusion::MixedPipeline, ..
            }) || !graph.parallel.is_empty() {
                return Err(PacketError::UnsupportedExchangePath);
            }
            if nodes.iter().any(|n| {
                !matches!(
                    n.op,
                    Operation::Tpc(_)
                        | Operation::Edma(_)
                        | Operation::CompactMme(_)
                        | Operation::Gemm(_)
                        | Operation::Fp32(_)
                        | Operation::DenseF32(_)
                        | Operation::Reduction(_)
                        | Operation::ExternalSignal(_)
                        | Operation::ExternalWait(_)
                )
            }) {
                return Err(PacketError::UnsupportedExchangePath);
            }
        }
        // Partition ordinary stock work only when the owner requested it.
        // Keep the same work matcher and the same physical WD accounting.
        let stock_depth = match signaling {
            Signaling::Fused {
                table,
                depth,
                policy: Fusion::WindowedTiled,
            } => {
                if table.is_some()
                    || !graph.parallel.is_empty()
                    || nodes
                        .iter()
                        .any(|n| matches!(n.op, Operation::Edma(_) | Operation::CompactMme(_)))
                {
                    return Err(PacketError::Sync);
                }
                if depth <= 4 {
                    return Err(PacketError::Completion);
                }
                Some(depth)
            }
            _ => None,
        };
        // A loop can look like an ordinary one-tile product to other
        // matchers. Admit it only under the measured stock list policy.
        if stock_depth.is_none()
            && nodes.iter().any(|n| match &n.op {
                // A dense batch is one complete WD per engine on either
                // exchange path. Keep loop walks on stock windows only.
                Operation::DenseF32(_) => !has_exchange,
                Operation::Gemm(g) => g.requires_stock_tiling(),
                Operation::Fp32(g) => g.requires_stock_tiling(),
                _ => false,
            })
        {
            return Err(PacketError::Sync);
        }
        // Only stock lists with ordinary matrix and TPC neighbours.
        // Unlike a reduction pair, each neighbour has one store per tile.
        let updates_outputs = nodes.iter().any(|n| validate::updates_output(&n.op));
        if updates_outputs
            && nodes.iter().any(|n| {
                !matches!(
                    n.op,
                    Operation::DenseF32(_)
                        | Operation::Tpc(_)
                        | Operation::Gemm(_)
                        | Operation::Fp32(_)
                        | Operation::ExternalSignal(_)
                        | Operation::ExternalWait(_)
                )
            })
        {
            return Err(PacketError::Job);
        }
        // Use exactly the mixed policy for validation, order and signal
        // lowering. The optional second layout changes only list boundaries.
        let (signaling, balance) = match signaling {
            Signaling::Fused {
                table,
                depth,
                policy:
                    policy @ (Fusion::BalancedMixed
                    | Fusion::MixedThroughput
                    | Fusion::TiledMixed
                    | Fusion::WindowedTiled),
            } => (
                Signaling::Fused {
                    table,
                    depth,
                    policy: Fusion::MixedPipeline,
                },
                Some(if stock_depth.is_some() {
                    Fusion::TiledMixed
                } else {
                    policy
                }),
            ),
            other => (other, None),
        };
        let compact_table = match signaling {
            Signaling::Compact(table) | Signaling::CompactGrouped(table) => Some(table),
            Signaling::Fused {
                table: Some(table),
                depth,
                ..
            } if depth > 1 => Some(table),
            Signaling::Fused { table: Some(_), .. } => return Err(PacketError::Sync),
            Signaling::CompactWindowed(table, policy) if policy.depth > 1 => Some(table),
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            Signaling::Windowed(_) => return Err(PacketError::Sync),
            Signaling::CompactWindowed(..) => return Err(PacketError::Sync),
            _ => None,
        };
        let has_edma = nodes.iter().any(|n| n.op.uses_compute_edma());
        if !graph.parallel.is_empty()
            && (has_edma
                || !matches!(
                    signaling,
                    Signaling::Fused {
                        policy: Fusion::MixedPipeline,
                        ..
                    }
                ))
        {
            return Err(PacketError::Job);
        }
        let edma_pipeline = matches!(
            signaling,
            Signaling::Fused {
                policy: Fusion::EdmaPipeline | Fusion::EdmaRetire,
                ..
            }
        );
        if edma_pipeline && !has_edma {
            return Err(PacketError::Job);
        }
        let background = has_edma
            && matches!(
                signaling,
                Signaling::Fused {
                    table: None,
                    policy: Fusion::PipelinedShort,
                    ..
                }
            );
        if has_exchange && background {
            return Err(PacketError::UnsupportedExchangePath);
        }
        let pair_copies = has_edma
            && matches!(
                signaling,
                Signaling::Fused {
                    policy: Fusion::Independent | Fusion::FastSync,
                    ..
                }
            );
        // Keep the requested CG depth and synchronization policy. A copy
        // has five separate physical gates and its own completion counter.
        // Only the two-group work matcher is replaced for a graph with copies.
        let mut partition = match stock_depth {
            Some(depth) => Partition::stock_only(depth),
            // Use the stock tile matcher without creating host windows.
            None if has_exchange && compact_table.is_none() && balance == Some(Fusion::TiledMixed) => Partition::stock_only(0),
            None => Partition::new(signaling),
        }
        .with_first_window_reserve(u32::from(dynamic_bases.is_some()));
        let windowed = matches!(
            signaling,
            Signaling::CompactWindowed(..) | Signaling::Fused { table: Some(_), .. }
        );
        let signal_policy = signaling;
        let signaling = if has_edma && !has_exchange && !background && !edma_pipeline {
            if !pair_copies
                && !matches!(
                    signaling,
                    Signaling::PerNode | Signaling::Compact(_) | Signaling::CompactWindowed(..)
                )
            {
                return Err(PacketError::Job);
            }
            compact_table.map_or(Signaling::PerNode, Signaling::Compact)
        } else {
            signaling
        };
        let mut validated = validate::order(
            graph,
            buffers,
            commands,
            kernels,
            verified_h6_table,
            compact_table,
            windowed || has_exchange || (balance == Some(Fusion::TiledMixed) && !has_edma),
            sram_capacity,
        )?;
        let mut dag = Self::empty(
            commands,
            validated.needs_h6,
            validated.compact.take(),
            validated.stock_mme_wds,
        );
        dag.sram_footprint = validated.sram_footprint;
        dag.compile_bases = dynamic_bases.cloned();
        dag.external_exchanges = validated.exchange_sigs.len() as u32;
        dag.parallel = graph.parallel.clone();
        dag.updates_outputs = updates_outputs;
        dag.short_mme_programs = matches!(
            signaling,
            Signaling::Fused {
                policy: Fusion::ShortPrograms
                    | Fusion::PipelinedShort
                    | Fusion::ReductionPipeline
                    | Fusion::LongPipeline
                    | Fusion::RoutedPipeline
                    | Fusion::MixedPipeline
                    | Fusion::ReusedContexts
                    | Fusion::EdmaPipeline
                    | Fusion::EdmaRetire,
                ..
            }
        );
        // The two fixed rows can watch either counter without changing
        // MSB_SID. Configure while idle. Only the owning CP writes MON_ARM.
        let config = pool.monitor_plan(0, 0, 1, Group::Mme, None)?;
        if pool
            .monitor_plan(1, 0, 1, Group::Mme, None)?
            .configuration()
            != config.configuration()
        {
            return Err(PacketError::Sync);
        }
        dag.configuration.extend_from_slice(config.configuration());
        if has_edma {
            let mut order = Vec::with_capacity(nodes.len());
            for step in &validated.schedule {
                match *step {
                    validate::ScheduleStep::Single(id) => order.push(id),
                    validate::ScheduleStep::FusedTpcCompact { tpc, compact } => {
                        order.extend([tpc, compact]);
                    }
                }
            }
            dag.copy_order = order.into_boxed_slice();
            dag.configure_edma(pool)?;
            if has_exchange && nodes.iter().any(|n| n.op.is_edma_wait()) {
                dag.verify_edma_secondary_sob(pool)?;
            }
        }
        if edma_pipeline {
            let mut signals = Signals::new(nodes, &validated.schedule, signal_policy);
            let retire = matches!(
                signal_policy,
                Signaling::Fused {
                    policy: Fusion::EdmaRetire,
                    ..
                }
            );
            dag.edma_pipeline(
                nodes,
                &validated.schedule,
                pool,
                &mut signals,
                &mut partition,
                retire,
            )?;
            partition.finish(&mut dag)?;
            let expected_wds = dag
                .compact
                .as_ref()
                .map_or(dag.stock_mme_wds, |plan| plan.total_mme_wds);
            if dag.issued_mme_wds != expected_wds {
                return Err(PacketError::Sync);
            }
            dag.index_linear(nodes)?;
            return Ok(dag);
        }
        if matches!(signaling, Signaling::Chains) {
            dag.independent_chains(nodes, buffers)?;
            for index in (0..nodes.len()).step_by(3) {
                dag.linear.push(index..index + 3);
            }
            dag.index_linear(nodes)?;
            return Ok(dag);
        }
        let grouped = matches!(
            signaling,
            Signaling::Grouped
                | Signaling::CompactGrouped(_)
                | Signaling::CompactWindowed(..)
                | Signaling::Fused { .. }
        )
        .then(|| {
            let mut consumers = vec![0usize; nodes.len()];
            // Edges crossing a train boundary also require a real signal.
            for node in nodes {
                for &dep in &node.after {
                    consumers[dep] += 1;
                }
            }
            if dag.compact.is_some() {
                // Preserve the trailing static list, including a stock tail.
                if let Some(&validate::ScheduleStep::Single(last)) = validated.schedule.last() {
                    consumers[last] += 1;
                }
            }
            chains::Grouped {
                nodes,
                consumers,
                allow_branches: matches!(
                    signaling,
                    Signaling::Fused {
                        policy: Fusion::Planned
                            | Fusion::PlannedFastSync
                            | Fusion::WidePairs
                            | Fusion::RoutedSync
                            | Fusion::LongRuns
                            | Fusion::ShortPrograms,
                        ..
                    }
                ),
                fusion: match signaling {
                    Signaling::Fused {
                        policy: Fusion::Planned | Fusion::PlannedFastSync,
                        ..
                    } => Some((Fusion::Independent, buffers)),
                    Signaling::Fused {
                        policy: Fusion::RoutedSync,
                        ..
                    } => Some((Fusion::WidePairs, buffers)),
                    Signaling::Fused { policy, .. } => Some((policy, buffers)),
                    _ => None,
                },
            }
        });
        if matches!(
            signaling,
            Signaling::Fused {
                policy: Fusion::Planned
                    | Fusion::PlannedFastSync
                    | Fusion::WidePairs
                    | Fusion::RoutedSync
                    | Fusion::LongRuns
                    | Fusion::ShortPrograms,
                ..
            }
        ) {
            dag.report = Some(planning::plan(
                grouped.as_ref().ok_or(PacketError::Job)?,
                &mut validated.schedule,
                commands,
                &partition,
            )?);
        }
        // Rank after reordering. Pin each join's other input before
        // lowering its producer, including across a Compact window.
        let mut signals = Signals::new(nodes, &validated.schedule, signal_policy);
        if matches!(
            signaling,
            Signaling::Fused {
                policy: Fusion::PlannedFastSync
                    | Fusion::WidePairs
                    | Fusion::RoutedSync
                    | Fusion::LongRuns
                    | Fusion::ShortPrograms,
                ..
            }
        ) {
            let groups = grouped.as_ref().ok_or(PacketError::Job)?;
            signals.protect_joins(groups, &validated.schedule, commands)?;
        }
        // Pipelined background copies are terminal side work with no
        // ordering edges. Validate the complete graph before separating
        // the two compute lanes and the independently striped copy list.
        let mut compute = Vec::new();
        let mut copies = Vec::new();
        let mut schedule = validated.schedule.as_slice();
        if background {
            if nodes.iter().any(|node| {
                matches!(node.op, Operation::Edma(_)) && !node.after.is_empty()
                    || node
                        .after
                        .iter()
                        .any(|&i| matches!(nodes[i].op, Operation::Edma(_)))
            }) {
                return Err(PacketError::Sync);
            }
            for &step in schedule {
                let validate::ScheduleStep::Single(i) = step else {
                    return Err(PacketError::Job);
                };
                if let Operation::Edma(t) = nodes[i].op {
                    copies.push(t);
                } else {
                    compute.push(step);
                }
            }
            schedule = &compute;
        }
        while let Some((&step, rest)) = schedule.split_first() {
            if has_exchange {
                let used = dag.stage_edma_wait(nodes, schedule, &validated, pool, &mut signals)?;
                if used != 0 {
                    dag.linear.push(planning::ids(&schedule[..used]));
                    for id in planning::ids(&schedule[..used]) {
                        partition.stock(&nodes[id].op);
                    }
                    partition.boundary(&mut dag, 0)?;
                    schedule = &schedule[used..];
                    continue;
                }
                // A TPC sibling of a wait has no edge to the arrival. Keep
                // both lists in one scheduler barrier, including on paths
                // where the TPC normally emits a separate trailing signal.
                if dag.stage_arrival_with_tpc(nodes,schedule,&validated,pool,&mut signals)? {
                    dag.linear.push(planning::ids(&schedule[..2]));
                    partition.boundary(&mut dag,0)?;
                    schedule = &schedule[2..];
                    continue;
                }
                let used = dag.stage_exchange_run(nodes, schedule, &validated, pool, &mut signals)?;
                if used != 0 {
                    dag.linear.push(planning::ids(&schedule[..used]));
                    // A static page consumes one CG credit and no route words.
                    partition.boundary(&mut dag, 0)?;
                    schedule = &schedule[used..];
                    continue;
                }
            }
            if has_edma && !background {
                let used = dag.copy_group(nodes, schedule, pool, &mut signals, pair_copies)?;
                if used != 0 {
                    let mut routed = 0;
                    for id in planning::ids(&schedule[..used]) {
                        let op = &nodes[id].op;
                        if let Operation::CompactMme(train) = op {
                            routed += train.slots();
                        } else {
                            partition.stock(op);
                        }
                    }
                    // Never split the dispatch from the signals that follow it.
                    partition.boundary(&mut dag, routed)?;
                    schedule = &schedule[used..];
                    continue;
                }
            }
            if let Some(plan) = &grouped {
                // Keep the final TPC sibling available for the arrival.
                // Otherwise a mixed prefix can fold it into earlier work.
                let work = if has_exchange {
                    let cut = schedule.iter().position(|s| matches!(s,
                        validate::ScheduleStep::Single(i) if matches!(nodes[*i].op,
                            Operation::ExternalSignal(_) | Operation::ExternalWait(_))));
                    match cut {
                        Some(i) if i>1 && Self::arrival_siblings(nodes,&schedule[i-1..]).is_some()
                            => &schedule[..i-1],
                        _ => schedule,
                    }
                } else { schedule };
                // A five-rank copy has its own monitor rows. Never fold it
                // into a two-engine list, even between two external cuts.
                let work = if has_exchange && has_edma {
                    let end = work.iter().position(|s| matches!(s,
                        validate::ScheduleStep::Single(i) if matches!(nodes[*i].op, Operation::Edma(_))));
                    &work[..end.unwrap_or(work.len())]
                } else { work };
                // Each step retains its exact order. A mixed list may
                // contain complete train steps and their later consumers.
                let mixed = matches!(
                    plan.fusion,
                    Some((Fusion::MixedPipeline | Fusion::ReusedContexts, _))
                );
                if mixed && partition.fits_group(4) {
                    let used = dag.mixed_prefix(
                        plan,
                        work,
                        pool,
                        &mut signals,
                        &mut partition,
                        balance == Some(Fusion::TiledMixed),
                    )?;
                    if used != 0 {
                        schedule = &schedule[used..];
                        continue;
                    }
                }
                // No node can move across a train. A checked pipeline
                // may end with the intact train and its writer. The wide
                // policy can share a barrier with an independent neighbor.
                let len = work
                    .iter()
                    .take_while(|step| match step {
                        validate::ScheduleStep::Single(i) => !matches!(
                            nodes[*i].op,
                            Operation::CompactMme(_)
                                | Operation::ExternalSignal(_)
                                | Operation::ExternalWait(_)
                        ),
                        validate::ScheduleStep::FusedTpcCompact { .. } => false,
                    })
                    .count();
                if len != 0 {
                    if matches!(
                        plan.fusion,
                        Some((
                            Fusion::Pipelined
                                | Fusion::PipelinedShort
                                | Fusion::ReductionPipeline
                                | Fusion::LongPipeline
                                | Fusion::RoutedPipeline
                                | Fusion::MixedPipeline
                                | Fusion::ReusedContexts,
                            _
                        ))
                    ) {
                        let used_train = dag.pipeline_section(
                            plan,
                            work,
                            len,
                            pool,
                            &mut signals,
                            &mut partition,
                        )?;
                        schedule = &schedule[len + usize::from(used_train)..];
                        continue;
                    }
                    let used_next = dag.grouped(
                        plan,
                        &work[..len],
                        work.get(len).copied(),
                        pool,
                        &mut signals,
                        &mut partition,
                    )?;
                    schedule = &schedule[len + usize::from(used_next)..];
                    continue;
                }
                if plan.wide() {
                    let report = dag.report.as_deref_mut().ok_or(PacketError::Job)?;
                    let compact = match step {
                        validate::ScheduleStep::Single(id) => {
                            if let Some(overlap) =
                                plan.after_compact(id, rest, commands, &partition, report)?
                            {
                                let len = overlap.len();
                                let (compact, kind) = dag.stage_overlap(
                                    plan,
                                    overlap,
                                    pool,
                                    &mut signals,
                                    &mut partition,
                                )?;
                                dag.report
                                    .as_deref_mut()
                                    .ok_or(PacketError::Job)?
                                    .record_overlap(&schedule[..len], compact, kind);
                                schedule = &schedule[len..];
                                continue;
                            }
                            id
                        }
                        validate::ScheduleStep::FusedTpcCompact { compact, .. } => compact,
                    };
                    report.unpaired_compact(compact);
                }
            }
            if let Some(report) = &mut dag.report {
                report.record(
                    &schedule[..1],
                    match step {
                        validate::ScheduleStep::Single(_) => WorkKind::Matrix,
                        validate::ScheduleStep::FusedTpcCompact { .. } => WorkKind::Publication,
                    },
                );
            } else {
                dag.linear.push(planning::ids(&schedule[..1]));
            }
            schedule = rest;
            match step {
                validate::ScheduleStep::Single(id) => {
                    let node = &nodes[id];
                    let consumer = if matches!(node.op, Operation::Tpc(_)) {
                        Group::Tpc
                    } else {
                        Group::Mme
                    };
                    let gates = signals.gates(pool, consumer, &node.after, None)?;
                    let group = dag.work(&node.op, gates)?;
                    if let Operation::CompactMme(train) = &node.op {
                        dag.route_signals(pool, &mut signals, id, None, None)?;
                        partition.boundary(&mut dag, train.slots())?;
                    } else {
                        dag.emit_signal(pool, group, id, &mut signals.targets)?;
                        partition.stock(&node.op);
                        partition.boundary(&mut dag, 0)?;
                    }
                }
                validate::ScheduleStep::FusedTpcCompact { tpc, compact } => {
                    let Operation::CompactMme(train) = &nodes[compact].op else {
                        return Err(PacketError::Job);
                    };
                    partition.before_tpc(&dag, &nodes[tpc].after, &signals.targets);
                    let jobs = dag.publication(nodes, tpc, compact, pool, &mut signals)?;
                    dag.dispatches.push(Dispatch::Fused(jobs));
                    dag.route_signals(pool, &mut signals, compact, Some(tpc), None)?;
                    partition.boundary(&mut dag, train.slots())?;
                }
            }
        }
        if background {
            dag.attach_prefetch(&validated.schedule, &copies, pool, &signals)?;
        }
        partition.finish(&mut dag)?;
        let expected_wds = dag
            .compact
            .as_ref()
            .map_or(dag.stock_mme_wds, |plan| plan.total_mme_wds);
        if dag.issued_mme_wds != expected_wds {
            return Err(PacketError::Sync);
        }
        if let Some(report) = &dag.report {
            report.verify(&validated.schedule, nodes)?;
            dag.dispatch_map = report.index_dispatches(nodes, &dag.dispatches)?;
            dag.widest = dag.widest_product(nodes);
        } else {
            dag.index_linear(nodes)?;
        }
        dag.parallel.finish()?;
        if !has_edma && !has_exchange {
            if let (Some(plan), Some(policy)) = (&grouped, balance) {
                return Ok(dag.balance_mixed(
                    plan,
                    &validated.schedule,
                    pool,
                    signaling,
                    policy,
                    &graph.parallel,
                ));
            }
        }
        Ok(dag)
    }

    fn grouped(
        &mut self,
        plan: &chains::Grouped<'_>,
        mut schedule: &[validate::ScheduleStep],
        next_step: Option<validate::ScheduleStep>,
        pool: &SyncPool,
        signals: &mut Signals,
        partition: &mut Partition,
    ) -> Result<bool> {
        // A new chain or train ends an ordinary signal group. Otherwise
        // an edge inside the current run (including a control edge) must
        // end it before the consumer. The validated order is topological.
        let mut pending = Vec::new();
        let mut group = None;
        while let Some((&step, rest)) = schedule.split_first() {
            let chain = plan.candidate(schedule, self.storage);
            let pair = plan.independent(schedule, self.storage, partition);
            let train = if pair.is_none() {
                plan.tpc_run(schedule)
            } else {
                None
            };
            let overlap = match next_step {
                Some(next)
                    if plan.wide()
                        && chain.is_none()
                        && pair.is_none()
                        && schedule.len() <= tpc_train::SLOTS =>
                {
                    plan.before_compact(
                        schedule,
                        next,
                        partition,
                        self.report.as_deref_mut().ok_or(PacketError::Job)?,
                    )?
                }
                _ => None,
            };
            let special = chain.is_some() || train.is_some() || pair.is_some() || overlap.is_some();
            let mut matrices = if special {
                Vec::new()
            } else {
                plan.matrix_run(schedule, self.storage, partition)
            };
            // Reserve the last product only when it can really overlap
            // a publisher. A writer gated by all siblings keeps the list.
            if matrices.len() == schedule.len() && matrices.len() > 1 {
                if let Some(next @ validate::ScheduleStep::FusedTpcCompact { .. }) = next_step {
                    let report = self.report.as_deref_mut().ok_or(PacketError::Job)?;
                    if plan
                        .before_compact(&schedule[schedule.len() - 1..], next, partition, report)?
                        .is_some()
                    {
                        matrices.pop();
                        let wds: u32 = matrices
                            .iter()
                            .map(|&id| validate::stock_counts(&plan.nodes[id].op).0)
                            .sum();
                        if wds < 2 {
                            matrices.clear();
                        }
                    }
                }
            }
            if special || !matrices.is_empty() {
                if let Some(prev) = group.take() {
                    self.flush_group(pool, prev, &mut pending, signals)?;
                    partition.boundary(self, 0)?;
                }
            }
            if !matrices.is_empty() {
                let used = matrices.len();
                self.report
                    .as_deref_mut()
                    .ok_or(PacketError::Job)?
                    .record(&schedule[..used], WorkKind::MatrixRun);
                let after = &plan.nodes[matrices[0]].after;
                let gates = signals.gates(pool, Group::Mme, after, None)?;
                self.issue_matrix_run(plan, matrices, &gates, pool, signals, partition)?;
                schedule = &schedule[used..];
                continue;
            }
            if let Some(overlap) = overlap {
                let (compact, kind) =
                    self.stage_overlap(plan, overlap, pool, signals, partition)?;
                let mut steps = schedule.to_vec();
                steps.push(next_step.ok_or(PacketError::Job)?);
                self.report
                    .as_deref_mut()
                    .ok_or(PacketError::Job)?
                    .record_overlap(&steps, compact, kind);
                return Ok(true);
            }
            if let Some(pair) = pair {
                let used = pair.len();
                if let Some(report) = &mut self.report {
                    report.record(&schedule[..used], pair.kind(plan));
                } else {
                    self.linear.push(planning::ids(&schedule[..used]));
                }
                self.stage_independent(plan, pair, pool, signals, partition)?;
                schedule = &schedule[used..];
                continue;
            }
            if let Some(mut run) = train {
                if let Some(report) = &mut self.report {
                    report.record_tpc(plan, schedule, self.storage, partition)?;
                } else {
                    self.linear.push(planning::ids(&schedule[..run.work.len()]));
                }
                let gates = signals.gates(pool, Group::Tpc, &run.incoming, None)?;
                let prefix = self.tpc_prefix(gates)?;
                let job = self.stage_tpc_run(&run.work, prefix)?;
                self.dispatches.push(Dispatch::Single(job, 1, 1));
                self.flush_group(pool, Group::Tpc, &mut run.outgoing, signals)?;
                partition.boundary(self, 0)?;
                schedule = &schedule[run.work.len()..];
                continue;
            }
            if let Some(chain) = chain {
                let incoming = &plan.nodes[chain.first].after;
                let mut waits = std::borrow::Cow::Borrowed(incoming);
                let mut shared = None;
                if let Some(branch) = chain.branch {
                    if let Some(extra) = branch.other_input {
                        // The first half's real signal must precede the
                        // emitting product. The TPC waits for that product.
                        waits.to_mut().push(extra);
                    }
                    if !branch.other_consumers.is_empty() {
                        shared = Some(branch.tpc);
                    }
                    let report = self.report.as_mut().ok_or(PacketError::Job)?;
                    report.blocked_chains.retain(|&(id, _)| id != branch.tpc);
                    report.branches.push(branch);
                }
                let gates = signals.gates(pool, Group::Mme, &waits, None)?;
                if let Some(tpc) = shared.filter(|_| signals.combined() && self.compact.is_some()) {
                    // Compact firmware also polls TPC-dependent MME WDs
                    // for route words. In a stock fork only the ordinary
                    // data dependency applies. Keep a real TPC signal and
                    // both CP gates ahead of the first reader.
                    self.report.as_mut().ok_or(PacketError::Job)?.record(
                        &schedule[..2],
                        WorkKind::MatrixToTpc {
                            first_reader: chain.last,
                        },
                    );
                    let op = &plan.nodes[chain.first].op;
                    self.stage_forward(op, chain.tpc, &gates)?;
                    partition.stock(op);
                    self.emit_signal(pool, Group::Tpc, tpc, &mut signals.targets)?;
                    partition.boundary(self, 0)?;
                    schedule = &schedule[2..];
                    // Wide pairing handles these readers in the ordinary
                    // matrix matcher, including the publisher lookahead.
                    // The first MME list still acquires the TPC signal.
                    if plan.wide() {
                        continue;
                    }
                    let readers = plan.sibling_run(schedule, tpc, self.storage, partition);
                    if readers.len() >= 2 {
                        self.report
                            .as_mut()
                            .ok_or(PacketError::Job)?
                            .record(&schedule[..readers.len()], WorkKind::MatrixRun);
                        let gates = signals.gates(pool, Group::Mme, &[tpc], None)?;
                        if gates.iter().any(|g| g.len() != 6) {
                            return Err(PacketError::Sync);
                        }
                        schedule = &schedule[readers.len()..];
                        self.issue_matrix_run(plan, readers, &gates, pool, signals, partition)?;
                    }
                    continue;
                }
                if let Some(report) = &mut self.report {
                    report.record(&schedule[..3], WorkKind::Chain);
                } else {
                    self.linear.push(planning::ids(&schedule[..3]));
                }
                self.stage_chain(chain.a, chain.tpc, chain.b, &gates, signals.combined())?;
                partition.stock(&plan.nodes[chain.first].op);
                partition.stock(&plan.nodes[chain.last].op);
                if (plan.consumers[chain.last] != 0 && signals.publish(chain.last))
                    || shared.is_some()
                {
                    // The consumer waited on the TPC virtual target. Its
                    // fenced MME signal proves both results available.
                    self.emit_signal(pool, Group::Mme, chain.last, &mut signals.targets)?;
                    if let Some(tpc) = shared {
                        signals.share_fork(tpc, chain.last)?;
                    }
                }
                partition.boundary(self, 0)?;
                schedule = &schedule[3..];
                continue;
            }
            let validate::ScheduleStep::Single(id) = step else {
                return Err(PacketError::Job);
            };
            let node = &plan.nodes[id];
            let next = match node.op {
                Operation::Tpc(_) => Group::Tpc,
                Operation::Gemm(_)
                | Operation::Fp32(_)
                | Operation::DenseF32(_)
                | Operation::Reduction(_) => Group::Mme,
                Operation::Edma(_)
                | Operation::CompactMme(_)
                | Operation::ExternalSignal(_)
                | Operation::ExternalWait(_) => return Err(PacketError::Job),
            };
            if let Some(report) = &mut self.report {
                if next == Group::Tpc {
                    report.record_tpc(plan, schedule, self.storage, partition)?;
                } else {
                    report.record(&schedule[..1], WorkKind::Matrix);
                }
            } else {
                self.linear.push(std::iter::once(id));
            }
            schedule = rest;
            if let Some(prev) = group {
                if prev != next || node.after.iter().any(|&dep| signals.targets[dep].1 == 0) {
                    // Every preceding list on this group has a physical
                    // B2B fence. A single signal after its last tile covers
                    // the entire run. Sinks never need a monitor target.
                    self.flush_group(pool, prev, &mut pending, signals)?;
                    partition.boundary(self, 0)?;
                    group = None;
                }
            }
            // All predecessors have been lowered. Form the gates once
            // before checking capacity so a coalesced release costs zero.
            let gates = signals.gates(pool, next, &node.after, None)?;
            let publish = plan.consumers[id] != 0 && signals.publish(id);
            if group.is_some()
                && !partition.fits_work(
                    self,
                    &node.op,
                    !gates[0].is_empty(),
                    !pending.is_empty() || publish,
                )
            {
                self.flush_group(pool, next, &mut pending, signals)?;
                partition.boundary(self, 0)?;
            }
            partition.check_product(self, id, &node.op, publish)?;
            if next == Group::Tpc {
                partition.before_tpc(self, &node.after, &signals.targets);
            }
            self.work(&node.op, gates)?;
            partition.stock(&node.op);
            if publish {
                pending.push(id);
            }
            group = Some(next);
        }
        if let Some(last) = group {
            self.flush_group(pool, last, &mut pending, signals)?;
            partition.boundary(self, 0)?;
        }
        Ok(false)
    }

    fn flush_group(
        &mut self,
        pool: &SyncPool,
        group: Group,
        pending: &mut Vec<usize>,
        signals: &mut Signals,
    ) -> Result<()> {
        pending.retain(|&i| signals.publish(i));
        if let Some(&first) = pending.first() {
            self.emit_signal(pool, group, first, &mut signals.targets)?;
            for producer in pending.drain(..) {
                signals.targets[producer] = signals.targets[first];
            }
        }
        Ok(())
    }

    fn emit_signal(
        &mut self,
        pool: &SyncPool,
        group: Group,
        id: usize,
        signals: &mut [(u32, u32)],
    ) -> Result<()> {
        // A WD's static descriptor precedes the dynamic commit. Signal
        // from a subsequent B2B-fenced list on the SAME producer group.
        let sob = group as u32;
        let total = &mut self.counters[sob as usize];
        *total = advance(*total, group)?;
        signals[id] = (sob, *total);
        self.page(group, &pool.signal(sob)?, false, None)
    }

    fn empty(
        storage: Span,
        needs_h6: bool,
        compact: Option<DagCompactPlan>,
        stock_mme_wds: u32,
    ) -> Self {
        Self {
            storage,
            image: Vec::new(),
            dispatches: Vec::new(),
            windows: Vec::new(),
            configuration: vec![],
            counters: [0; 2],
            edma_counter: 0,
            edma_bank_counter: 0,
            edma_retired: false,
            copy_order: Box::default(),
            needs_h6,
            compact,
            stock_mme_wds,
            short_mme_programs: false,
            parallel: parallel::Plan::default(),
            issued_mme_wds: 0,
            report: None,
            dispatch_map: Box::default(),
            linear: Default::default(),
            widest: None,
            tpc_train_lengths: vec![],
            updates_outputs: false,
            external_exchanges: 0,
            compile_bases: None,
            dynamic_active_groups: 0,
            dynamic_bases: None,
            sram_footprint: SramFootprint::default(),
        }
    }

    /// Authoritative SRAM footprint computed from all validated SRAM operand
    /// accesses in this DAG.
    pub const fn sram_footprint(&self) -> SramFootprint {
        self.sram_footprint
    }

    /// Sealed dynamic-base plan when this DAG was compiled with a
    /// [`DynamicBaseLayout`], or `None` for static-address DAGs.
    pub fn dynamic_bases(&self) -> Option<&DynamicBasePlan> {
        self.dynamic_bases.as_ref()
    }

    /// Extra compute increments consumed by the per-launch dynamic base-load
    /// prefix dispatch (`1` when any engine group uses dynamic bases, `0` otherwise).
    pub(crate) fn dynamic_prefix_increments(&self) -> u32 {
        self.dynamic_bases
            .as_ref()
            .map_or(0, DynamicBasePlan::prefix_increments)
    }

    fn dynamic_prefix_dispatch(&self) -> Result<Option<Dispatch>> {
        match &self.dynamic_bases {
            Some(plan) => plan.prefix_dispatch(),
            None => Ok(None),
        }
    }

    /// Total shared-HBM bytes reserved by this DAG (`image` plus the dedicated
    /// 4 KiB per-launch prefix page when dynamic bases are enabled).
    pub(crate) fn reserved_bytes(&self) -> u64 {
        (self.image.len() + usize::from(self.dynamic_bases.is_some()) * PAGE) as u64
    }

    /// Validate concrete launch-time HBM `Span`s against this DAG's declared
    /// dynamic base slots and build the `(target_span, bytes)` upload for its
    /// per-launch `QMAN_WR64_BASE_ADDR` prefix page.
    pub fn build_dynamic_prefix_upload(&self, bindings: &[Span]) -> Result<(Span, Vec<u8>)> {
        let plan = self.dynamic_bases.as_ref().ok_or(PacketError::Job)?;
        let addrs = plan.validate_launch_bindings(bindings, None)?;
        plan.build_prefix_upload(&addrs)
    }

    /// Number of card-started external exchanges (`ExternalSignal`/`ExternalWait`
    /// pairs) compiled into this program (`0..=512`).
    pub fn external_exchanges(&self) -> u32 {
        self.external_exchanges
    }

    /// True if an operation adds to an output initialized earlier in this
    /// graph. Each run executes the complete graph, seeds first. Replays of
    /// marked, worker or split queue images are refused.
    pub fn updates_outputs(&self) -> bool {
        self.updates_outputs
    }

    /// True if any TPC node in this DAG uses an H6-requiring lookup kernel.
    pub fn needs_h6(&self) -> bool {
        self.needs_h6
    }

    /// True if any node in this DAG uses Compact MME Mode 3.
    pub fn uses_compact_mme(&self) -> bool {
        self.compact.is_some()
    }

    #[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
    pub(crate) fn compact_plan(&self) -> Option<&DagCompactPlan> {
        self.compact.as_ref()
    }

    /// Let the firmware complete the empty slots at the end of a train with
    /// one packet. All route words are final once the first slot of a train
    /// passes its wait: validate::order accepts no writer beside or after it.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn end_trains_early(&mut self, when: compact::EarlyEnd) {
        use compact::EarlyEnd::{Always, WhereFaster};
        if let Some(plan) = &mut self.compact {
            if when != Always && (when != WhereFaster || !plan.early_end_pays()) {
                return;
            }
            plan.cfg.flags |= g2cf_proto::mme_indirect::CTRL_FLAG_COMPACT_EARLY_END;
        }
    }

    // Only the control block names the table. After coalescing stock intervals,
    // place its exact bytes inside the same validated, disjoint HBM2 pool.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn place_compact_table(&mut self, pool: Span, table: Span) -> Result<()> {
        use g2cf_proto::mme_indirect::validate_ctrl_config;
        let plan = self.compact.as_mut().ok_or(PacketError::Sync)?;
        if !compact::in_single_hbm2_window(pool.address(), pool.bytes())
            || !pool.contains(table)
            || plan.table_span.address() != pool.address()
            || table.bytes() != plan.table_span.bytes()
        {
            return Err(PacketError::Address);
        }
        let mut cfg = plan.cfg;
        cfg.table_hbm_addr_lo = table.address() as u32;
        cfg.table_hbm_addr_hi = (table.address() >> 32) as u32;
        validate_ctrl_config(&cfg).map_err(|_| PacketError::Address)?;
        plan.cfg = cfg;
        plan.table_span = table;
        Ok(())
    }

    #[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
    pub(crate) fn stock_mme_wds(&self) -> u32 {
        self.stock_mme_wds
    }

    /// Read back all of these SM word offsets after configuration. The
    /// static programs perform the arms and consume every credit.
    pub fn configuration(&self) -> &[(usize, u32)] {
        &self.configuration
    }

    /// Final short SOB values at pool offsets [MME, TPC], starting at zero.
    pub fn counters(&self) -> [u32; 2] {
        self.counters
    }

    /// Number of eDMA worker intervals, including lists whose physical
    /// receipts are consumed on the device. Also used for cluster checks.
    pub fn edma_workers(&self) -> u32 {
        self.edma_counter
    }

    /// Expected terminal private SM2 counter at offset 2.
    pub fn edma_counter(&self) -> u32 {
        self.edma_counters()[0]
    }

    /// Private SM2 compute eDMA counters at pool offsets `[2, 3]`.
    /// Offset 3 counts secondary pipeline receipts or compute eDMA arrival releases.
    pub fn edma_counters(&self) -> [u32; 2] {
        if self.edma_retired {
            [0, 0]
        } else {
            [self.edma_counter, self.edma_bank_counter]
        }
    }

    /// Shared MME, TPC and eDMA barriers, excluding later signal dispatches.
    pub fn three_way_dispatches(&self) -> usize {
        self.dispatches
            .iter()
            .filter(|d| matches!(d, Dispatch::Three(_)))
            .count()
    }

    pub fn increments(&self) -> u32 {
        self.dispatches.len() as u32 + self.dynamic_prefix_increments()
    }

    pub fn image(&self) -> (Span, &[u8]) {
        (
            self.storage
                .subspan(0, self.image.len() as u64)
                .expect("checked pages"),
            &self.image,
        )
    }

    /// Pass a fresh builder at the current byte PI, live completion counts
    /// [MME, TPC] and CG depth. Reserve one fetch and one CG slot.
    pub fn enqueue(
        &self,
        ccb: Ccb,
        stream: u32,
        cg: Completion,
        counts: [u32; 2],
        depth: u32,
    ) -> Result<Ccb> {
        let mut combined;
        let lists = if let Some(prefix) = self.dynamic_prefix_dispatch()? {
            combined = Vec::with_capacity(self.dispatches.len() + 1);
            combined.push(prefix);
            combined.extend_from_slice(&self.dispatches);
            combined.as_slice()
        } else {
            self.dispatches.as_slice()
        };
        Self::encode(lists, ccb, stream, cg, counts, depth).map_err(|e| {
            match self.widest {
                Some(product) if e == PacketError::Completion && self.increments() >= depth => {
                    product.exceeds(self.increments(), depth)
                }
                _ => e,
            }
        })
    }

    fn encode(
        lists: &[Dispatch],
        mut ccb: Ccb,
        stream: u32,
        cg: Completion,
        counts: [u32; 2],
        depth: u32,
    ) -> Result<Ccb> {
        if !ccb.words.is_empty() || ccb.requires_drain {
            return Err(PacketError::Sync);
        }
        if cg.force_order_inc != 1
            || counts != [4, 24]
            || lists.is_empty()
            || lists.len() >= depth as usize
        {
            return Err(PacketError::Completion);
        }
        for dispatch in lists {
            match dispatch {
                Dispatch::Single(job, dyn_c, st_c) => {
                    ccb.compute_lists_dispatch(stream, cg, &[(*job, *dyn_c, *st_c)])?;
                }
                Dispatch::ExternalSignal(job) | Dispatch::ExternalWait(job) => {
                    ccb.compute_lists_dispatch(stream, cg, &[(*job, 1, 1)])?;
                }
                Dispatch::Three(jobs) => ccb.compute_lists_dispatch(stream, cg, jobs)?,
                Dispatch::Fused(pair)
                | Dispatch::Independent(pair)
                | Dispatch::Pipeline(pair)
                | Dispatch::Prefixed(pair)
                | Dispatch::Forward(pair) => {
                    ccb.compute_lists_dispatch(stream, cg, pair)?;
                }
            }
        }
        if (ccb.words.len() * 4).next_multiple_of(ccb.quantum as usize) > RING - 256 {
            return Err(PacketError::Length);
        }
        ccb.requires_drain = true;
        Ok(ccb)
    }

    fn tpc_prefix(&mut self, gates: [Vec<u32>; 2]) -> Result<Vec<u32>> {
        let prefix = Self::tpc_fence(&gates);
        if !prefix.is_empty() {
            self.page(Group::Mme, &gates.concat(), true, None)?;
        }
        Ok(prefix)
    }

    fn tpc_fence(gates: &[Vec<u32>; 2]) -> Vec<u32> {
        if gates[0].is_empty() {
            return vec![];
        }
        qman_fence3().to_vec()
    }

    fn work(&mut self, op: &Operation, gates: [Vec<u32>; 2]) -> Result<Group> {
        let tiles = match op {
            Operation::Edma(_)
            | Operation::ExternalSignal(_)
            | Operation::ExternalWait(_) => return Err(PacketError::Job),
            Operation::Gemm(g) => g.tile_count(),
            Operation::Fp32(g) => g.tile_count(),
            Operation::DenseF32(g) => g.tile_count(),
            Operation::Reduction(plan) => {
                let (job, d, s) = self.stage_reduction(*plan, &gates)?;
                self.dispatches.push(Dispatch::Single(job, d, s));
                return Ok(Group::Mme);
            }
            Operation::CompactMme(t) => {
                let (job, dyn_c, st_c) = self.stage_train(t, &gates, false)?;
                self.dispatches.push(Dispatch::Single(job, dyn_c, st_c));
                return Ok(Group::Mme);
            }
            Operation::Tpc(t) => {
                let prefix = self.tpc_prefix(gates)?;
                let job = self.stage_tpc_run(&[t], prefix)?;
                self.dispatches.push(Dispatch::Single(job, 1, 1));
                return Ok(Group::Tpc);
            }
        };
        for tile in 0..tiles {
            let job = self.stage_tile(op, tile, &gates)?;
            self.dispatches.push(Dispatch::Single(job, 1, 1));
        }
        Ok(Group::Mme)
    }

    fn stage_reduction(
        &mut self,
        plan: PairedReduction,
        gates: &[Vec<u32>; 2],
    ) -> Result<(Job, u32, u32)> {
        let offset = self.image.len();
        let bytes = if self.compile_bases.is_some() {
            reduction_pages_dynamic(gates[0].len())? * PAGE
        } else {
            reduction_pages(gates[0].len())? * PAGE
        };
        let space = self
            .storage
            .subspan(offset as u64, bytes as u64)
            .map_err(|_| PacketError::CommandSpace)?;
        let (encoded, used) =
            Train::reduction_with_bases(space, plan, gates, self.compile_bases.as_ref())?;
        if used {
            self.dynamic_active_groups |= dynamic_bases::GROUP_BIT_MME;
        }
        let (job, d, s) = encoded.dispatch();
        self.image.resize(offset + bytes, 0);
        self.image[offset..offset + encoded.image.len()].copy_from_slice(&encoded.image);
        self.issued_mme_wds = self
            .issued_mme_wds
            .checked_add(2)
            .ok_or(PacketError::Length)?;
        Ok((job, d, s))
    }

    fn stage_tile(&mut self, op: &Operation, tile: u32, gates: &[Vec<u32>; 2]) -> Result<Job> {
        let mut programs = Vec::new();
        for (engine, gate) in gates.iter().enumerate() {
            if tile == 0 {
                programs.extend_from_slice(gate);
            }
            let desc = match op {
                Operation::Gemm(g) => self.parallel.descriptor(g, tile, engine),
                // Validated stock selection.
                Operation::DenseF32(g) => g
                    .selected_descriptor(tile, engine as u32, 0)
                    .map_err(|_| PacketError::Job),
                Operation::Fp32(g) => g
                    .descriptor(tile, engine as u32, 0)
                    .map_err(|_| PacketError::Job),
                Operation::Edma(_)
                | Operation::Tpc(_)
                | Operation::CompactMme(_)
                | Operation::Reduction(_)
                | Operation::ExternalSignal(_)
                | Operation::ExternalWait(_) => {
                    return Err(PacketError::Job);
                }
            }?;
            let (encoded, used) =
                engine::mme_program_with_bases(desc.words(), self.compile_bases.as_ref())?;
            if used {
                self.dynamic_active_groups |= dynamic_bases::GROUP_BIT_MME;
            }
            programs.extend(encoded);
        }
        let job = self.stage_page(Group::Mme, &programs, true, Some(&mme_context(CMD_COMMIT)))?;
        self.issued_mme_wds = self
            .issued_mme_wds
            .checked_add(1)
            .ok_or(PacketError::Length)?;
        Ok(job)
    }

    fn publication(
        &mut self,
        nodes: &[Node],
        tpc: usize,
        compact: usize,
        pool: &SyncPool,
        signals: &mut Signals,
    ) -> Result<[(Job, u32, u32); 2]> {
        let Operation::Tpc(tpc_launch) = &nodes[tpc].op else {
            return Err(PacketError::Job);
        };
        let Operation::CompactMme(train) = &nodes[compact].op else {
            return Err(PacketError::Job);
        };
        // Emit any incoming SM2 relay for the TPC producer first.
        let tpc_gates = signals.gates(pool, Group::Tpc, &nodes[tpc].after, None)?;
        let mut tpc_program = self.tpc_prefix(tpc_gates)?;
        let (encoded, used) = tpc_launch.program_with_bases(self.compile_bases.as_ref())?;
        if used {
            self.dynamic_active_groups |= dynamic_bases::GROUP_BIT_TPC;
        }
        tpc_program.extend(encoded);
        let tpc_job =
            self.stage_page(Group::Tpc, &tpc_program, false, Some(tpc_launch.context()))?;
        // Compact MME waits on the fused TPC via VIRTUAL_SOB_INDEX_TPC,
        // and on any other predecessors via SM2 monitors + CP_FENCE3.
        let mme_gates = signals.gates(pool, Group::Mme, &nodes[compact].after, Some(tpc))?;
        let mme_dispatch = self.stage_train(train, &mme_gates, true)?;
        Ok([(tpc_job, 1, 1), mme_dispatch])
    }

    fn stage_train(
        &mut self,
        train: &CompactTrain,
        gates: &[Vec<u32>; 2],
        wait_virt_tpc_sob: bool,
    ) -> Result<(Job, u32, u32)> {
        let offset = self.image.len();
        let pages = Train::pages_for(
            train.slots() as usize,
            train.full_reloads(),
            gates[0].len(),
            wait_virt_tpc_sob,
        )?;
        let span = self
            .storage
            .subspan(offset as u64, (pages * PAGE) as u64)
            .map_err(|_| PacketError::CommandSpace)?;
        let encoded = Train::new_fenced(span, train.plans(), None, gates, wait_virt_tpc_sob)?;
        self.image.resize(offset + pages * PAGE, 0);
        self.image[offset..offset + encoded.image.len()].copy_from_slice(&encoded.image);
        self.issued_mme_wds = self
            .issued_mme_wds
            .checked_add(train.slots())
            .ok_or(PacketError::Length)?;
        Ok(encoded.dispatch())
    }

    fn stage_page(
        &mut self,
        group: Group,
        words: &[u32],
        paired: bool,
        context: Option<&[u32]>,
    ) -> Result<Job> {
        if std::mem::size_of_val(words) > CONTEXT {
            return Err(PacketError::Length);
        }
        let offset = self.image.len();
        let span = self
            .storage
            .subspan(offset as u64, PAGE as u64)
            .map_err(|_| PacketError::CommandSpace)?;
        let base = span.address();
        let bytes = std::mem::size_of_val(words) as u32 / if paired { 2 } else { 1 };
        let job = Job {
            group,
            program: base,
            program_bytes: bytes,
            per_engine: paired,
            context: context.map(|_| base + CONTEXT as u64),
            ecb: (base + ECB as u64) as u32,
            completions: group.expected_completions(),
        };
        job.validate()?;
        let lists = engine::lists(bytes, context.map(|_| group), paired)?;
        self.image.resize(offset + PAGE, 0);
        let page = &mut self.image[offset..];
        chain::write_words(&mut page[..CONTEXT], words)?;
        chain::write_words(&mut page[CONTEXT..ECB], context.unwrap_or_default())?;
        chain::write_words(&mut page[ECB..], &lists)?;
        Ok(job)
    }

    fn arrival_siblings(nodes: &[Node], schedule: &[validate::ScheduleStep]) -> Option<(usize,usize)> {
        use validate::ScheduleStep::Single;
        let [Single(tpc),Single(wait),..] = *schedule else { return None; };
        let [signal] = *nodes[tpc].after.as_slice() else { return None; };
        (matches!(nodes[tpc].op,Operation::Tpc(_))
            && matches!(nodes[signal].op,Operation::ExternalSignal(_))
            && matches!(&nodes[wait].op,Operation::ExternalWait(w) if w.waiter == ExchangeWaiter::Mme0)
            && nodes[wait].after == [signal]).then_some((tpc,signal))
    }

    // Tier B, gaudi2_arc_sched_packets.h, sched_arc_cmd_alloc_barrier_v2_t.
    // Separate lists under successive barriers can incur a B2B idle fence.
    // Do not disable it: the relay must precede the copy and the subsequent
    // TPC signal must follow the copy. Pair only exact siblings. Both MME
    // lists still run their original monitor/fence words and consume no WD.
    fn stage_arrival_with_tpc(
        &mut self,
        nodes: &[Node],
        schedule: &[validate::ScheduleStep],
        validated: &validate::ValidatedGraph,
        pool: &SyncPool,
        signals: &mut Signals,
    ) -> Result<bool> {
        let Some((tpc,signal)) = Self::arrival_siblings(nodes,schedule) else { return Ok(false); };
        let gates = signals.gates(pool,Group::Tpc,&[signal],None)?;
        let group = self.work(&nodes[tpc].op,gates)?;
        let Some(Dispatch::Single(worker,d,s)) = self.dispatches.pop() else {
            return Err(PacketError::Job);
        };
        self.stage_exchange_run(nodes,&schedule[1..2],validated,pool,signals)?;
        let Some(Dispatch::ExternalWait(arrival)) = self.dispatches.pop() else {
            return Err(PacketError::Job);
        };
        self.dispatches.push(Dispatch::Independent([(worker,d,s),(arrival,1,1)]));
        self.emit_signal(pool,group,tpc,&mut signals.targets)?;
        Ok(true)
    }

    // Consecutive static exchanges need no dynamic WD commit. Publish each
    // node from both CPs in the same page and retain its original gates.
    // Any ordinary work ends the page, retaining its physical list fence.
    fn stage_exchange_run(
        &mut self,
        nodes: &[Node],
        schedule: &[validate::ScheduleStep],
        validated: &validate::ValidatedGraph,
        pool: &SyncPool,
        signals: &mut Signals,
    ) -> Result<usize> {
        let mut pair = [Vec::new(), Vec::new()];
        let mut used = 0;
        for &step in schedule {
            let validate::ScheduleStep::Single(id) = step else { break };
            let node = &nodes[id];
            let gates = || build_gates(pool, &node.after, &signals.targets, None);
            let words = match &node.op {
                Operation::ExternalSignal(sig) => Self::external_signal(sig, gates()?)?,
                Operation::ExternalWait(wait) if wait.waiter == ExchangeWaiter::Mme0 => {
                    let previous = wait.exchange_id.checked_sub(1)
                        .filter(|_| !validated.two_in_flight)
                        .map(|k| validated.exchange_sigs[usize::from(k)]);
                    Self::external_wait(wait, previous, gates()?, pool)?
                }
                _ => break,
            };
            if (pair[0].len() + words[0].len() + 4) * 8 > CONTEXT {
                if used == 0 { return Err(PacketError::Length); }
                break;
            }
            for (dst, src) in pair.iter_mut().zip(words) {
                dst.extend(src);
                dst.extend(pool.signal(0)?);
            }
            self.counters[0] = advance(self.counters[0], Group::Mme)?;
            signals.targets[id] = (0, self.counters[0]);
            used += 1;
        }
        if used != 0 {
            let job = self.stage_page(Group::Mme, &pair.concat(), true, None)?;
            let first = planning::ids(&schedule[..1]).next().ok_or(PacketError::Job)?;
            self.dispatches.push(if matches!(nodes[first].op, Operation::ExternalSignal(_)) {
                Dispatch::ExternalSignal(job)
            } else {
                Dispatch::ExternalWait(job)
            });
        }
        Ok(used)
    }

    fn external_signal(
        sig: &ExternalSignal,
        mut gates: [Vec<u32>; 2],
    ) -> Result<[Vec<u32>; 2]> {
        use g2cf_proto::network::sm2::{NET_SOB_BASE, NET_TRIG_OFFSET, SM2_BASE_64, SOB_ADD_ONE};
        if let Some(ts) = sig.timestamp {
            gates[0].extend(engine::qman_timestamp(ts.address(), true)?);
        }
        for lane in 0..3u32 {
            if (sig.active_lanes & (1u8 << lane)) != 0 {
                let bank = u32::from(sig.trig_banks[lane as usize]);
                let trig_addr =
                    SM2_BASE_64 + 4 * u64::from(NET_SOB_BASE + NET_TRIG_OFFSET + lane * 3 + bank);
                gates[0].extend(sync::message(trig_addr, SOB_ADD_ONE));
            }
        }
        while gates[1].len() < gates[0].len() {
            gates[1].extend(qman_nop());
        }
        if gates[0].len() != gates[1].len() {
            return Err(PacketError::Length);
        }
        Ok(gates)
    }

    fn external_wait(
        wait: &ExternalWait,
        prev_sig: Option<(u8, [u8; 3])>,
        mut gates: [Vec<u32>; 2],
        pool: &SyncPool,
    ) -> Result<[Vec<u32>; 2]> {
        Self::arrival(&mut gates[0], wait, prev_sig, pool, pool.first_monitor())?;
        gates[0].extend(sync::message_nowait(sync::fence_address(Group::Mme, 1), 1));

        // MME CP1: stall on CP_FENCE3 until MME CP0 releases it, padded to equal length.
        gates[1].extend(qman_fence3());
        while gates[1].len() < gates[0].len() {
            gates[1].extend(qman_nop());
        }
        if gates[0].len() != gates[1].len() {
            return Err(PacketError::Length);
        }
        Ok(gates)
    }

    // Both waiter queues own an already configured private row. Consume
    // exactly one fence credit before subtracting the expected arrivals.
    fn arrival(
        program: &mut Vec<u32>,
        wait: &ExternalWait,
        prev_sig: Option<(u8, [u8; 3])>,
        pool: &SyncPool,
        mon_row: u32,
    ) -> Result<()> {
        use g2cf_proto::network::sm2::{
            NET_ARR_OFFSET, NET_SOB_BASE, NET_TRIG_OFFSET, SM2_BASE_64, sob_set, sob_sub,
        };
        let arr_sob_id = NET_SOB_BASE + NET_ARR_OFFSET + u32::from(wait.arr_bank);
        // Verify SM2 and matching MSB_SID before arming on arr[k & 1].
        if pool.sm_base() != SM2_BASE_64 || (pool.first_sob() >> 11) != (arr_sob_id >> 11) {
            return Err(PacketError::Sync);
        }
        let arm_addr = SM2_BASE_64 + 0xe000 + 4 * u64::from(mon_row);
        let mask = 0xffu32 ^ (1u32 << (arr_sob_id & 7));
        let arm_val =
            ((arr_sob_id >> 3) & 0xff) | (mask << 8) | (u32::from(wait.expected_arrivals) << 17);
        let arr_addr = SM2_BASE_64 + 4 * u64::from(arr_sob_id);
        let sub_word = sob_sub(wait.expected_arrivals).map_err(|_| PacketError::Sync)?;

        program.extend(sync::message(arm_addr, arm_val));
        program.extend(qman_fence3());
        if let Some(ts) = wait.timestamp {
            program.extend(engine::qman_timestamp(ts.address(), false)?);
        }
        program.extend(sync::message_nowait(arr_addr, sub_word));
        if let Some((prev_lanes, prev_banks)) = prev_sig {
            for lane in 0..3u32 {
                if (prev_lanes & (1u8 << lane)) != 0 {
                    let bank = u32::from(prev_banks[lane as usize]);
                    let prev_trig_addr = SM2_BASE_64
                        + 4 * u64::from(NET_SOB_BASE + NET_TRIG_OFFSET + lane * 3 + bank);
                    let clear = sob_set(0).map_err(|_| PacketError::Sync)?;
                    program.extend(sync::message_nowait(prev_trig_addr, clear));
                }
            }
        }
        Ok(())
    }

    fn page(
        &mut self,
        group: Group,
        words: &[u32],
        paired: bool,
        context: Option<&[u32]>,
    ) -> Result<()> {
        let job = self.stage_page(group, words, paired, context)?;
        self.dispatches.push(Dispatch::Single(job, 1, 1));
        Ok(())
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn serial(
        nodes: &[Node],
        buffers: &[Span],
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
    ) -> Result<(Span, Vec<u8>, Vec<Job>)> {
        let bindings: Vec<_> = kernels
            .iter()
            .map(|&(w, k)| KernelBinding::from_authenticated(w, k))
            .collect();
        let validated = validate::order(
            &GraphNodes::plain(nodes),
            buffers,
            commands,
            &bindings,
            None,
            None,
            false,
            None,
        )?;
        let mut plan = Self::empty(commands, validated.needs_h6, None, validated.stock_mme_wds);
        plan.sram_footprint = validated.sram_footprint;
        for step in validated.schedule {
            let validate::ScheduleStep::Single(id) = step else {
                return Err(PacketError::Job);
            };
            if matches!(
                nodes[id].op,
                Operation::ExternalSignal(_) | Operation::ExternalWait(_)
            ) {
                return Err(PacketError::UnsupportedExchangePath);
            }
            plan.work(&nodes[id].op, [vec![], vec![]])?;
        }
        let span = plan.image().0;
        let jobs = plan
            .dispatches
            .into_iter()
            .map(|d| match d {
                Dispatch::Single(job, 1, 1) => Ok(job),
                _ => Err(PacketError::Job),
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((span, plan.image, jobs))
    }
}

// Two 736-byte programs per engine plus both 36-byte contexts, rounded
// up to a 256-byte boundary before the dynamic and two static ECB chunks.
fn reduction_pages(gate_words: usize) -> Result<usize> {
    if gate_words > CONTEXT / 8 {
        return Err(PacketError::Length);
    }
    Ok(((4 * 736 + 72 + 8 * gate_words).next_multiple_of(256) + 3 * 256).div_ceil(PAGE))
}

fn reduction_pages_dynamic(gate_words: usize) -> Result<usize> {
    if gate_words > CONTEXT / 8 {
        return Err(PacketError::Length);
    }
    // Dynamic MME descriptor with all 3 operands using WREG64_LONG is at most 768 bytes.
    Ok(((4 * 768 + 72 + 8 * gate_words).next_multiple_of(256) + 3 * 256).div_ceil(PAGE))
}

fn build_gates(
    pool: &SyncPool,
    after: &[usize],
    signals: &[(u32, u32)],
    skip: Option<usize>,
) -> Result<[Vec<u32>; 2]> {
    let mut gates = [Vec::new(), Vec::new()];
    let mut armed = Vec::new();
    for &dep in after {
        if skip == Some(dep) {
            continue;
        }
        let (sob, target) = signals[dep];
        // Only identical thresholds within this consumer share a wait.
        // Each fan-out consumer re-arms its own pair of rows.
        if armed.contains(&(sob, target)) {
            continue;
        }
        armed.push((sob, target));
        let plan = pool.monitor_plan(sob, 0, target, Group::Mme, None)?;
        for (engine, gate) in gates.iter_mut().enumerate() {
            gate.extend(pool.arm_message(&plan, engine));
            gate.extend(qman_fence3());
        }
    }
    Ok(gates)
}

fn advance(total: u32, group: Group) -> Result<u32> {
    total
        .checked_add(group.engines())
        .filter(|&n| n <= 0x7fff)
        .ok_or(PacketError::Sync)
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl Dag {
    pub(crate) fn exchange_fence(group: Group, rank: u32) -> u64 {
        sync::fence_address(group, rank)
    }
}
