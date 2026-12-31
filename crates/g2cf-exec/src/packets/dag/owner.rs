// SPDX-License-Identifier: MIT OR Apache-2.0
//! Compilation of a graph against the resources of its owner. A live session
//! and the host-only constructor both run this code, so a program that
//! compiles on the host meets the same checks on the device.
use super::*;

/// What a Compact owner contributes to a program besides its nodes, buffers
/// and kernels. An open session reports its own values with
/// [`DagSession::compact_owner`].
///
/// [`DagSession::compact_owner`]: crate::runtime::dag::DagSession::compact_owner
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactOwner {
    /// The private pool for run tables, 512 KiB in a session. It shares one
    /// 256 MiB HBM window with all route words and overlaps nothing else.
    /// Its address does not appear in the command pages.
    pub table: Span,
    /// Credits of the compute completion group, 128 in the stock SCAL
    /// configuration.
    pub depth: u32,
    /// Capability word of the MME image, for example
    /// [`CAP_ALL`](g2cf_proto::mme_indirect::CAP_ALL). Trains with B in SRAM
    /// or with row pitches need further bits.
    pub caps: u32,
}

/// One graph with everything that decides its command image, apart from the
/// address of the command pages.
pub(crate) struct OwnerPlan<'a> {
    graph: &'a GraphNodes<'a>,
    buffers: &'a [Span],
    kernels: Vec<KernelBinding>,
    pool: &'a SyncPool,
    h6_table: Option<Span>,
    signaling: Signaling,
    dynamic_bases: Option<&'a DynamicBaseLayout>,
    sram_capacity: Option<u64>,
}

/// True if a graph needs the run-table pool of a Compact owner.
pub(crate) fn needs_table(nodes: &[Node]) -> bool {
    nodes
        .iter()
        .any(|n| matches!(n.op, Operation::CompactMme(_)))
}

impl<'a> OwnerPlan<'a> {
    /// `staged` lists every kernel of the owner and `table` its run-table
    /// pool, if it has one. A graph without routed products uses neither
    /// that pool nor completion windows.
    pub(crate) fn new(
        graph: &'a GraphNodes<'a>,
        buffers: &'a [Span],
        staged: &[KernelBinding],
        pool: &'a SyncPool,
        table: Option<Span>,
        signaling: Signaling,
    ) -> Result<Self> {
        // Pass only kernels that the TPC nodes reference, so a graph without
        // lookups works beside a staged H6 kernel before H6 is installed. A
        // referenced H6 kernel still fails closed.
        let mut kernels: Vec<KernelBinding> = Vec::new();
        for node in graph.nodes {
            if let Operation::Tpc(t) = &node.op {
                if let Some(&k) = staged
                    .iter()
                    .find(|k| k.window == t.code && k.digest == t.digest)
                {
                    if !kernels.iter().any(|u| u.window == k.window) {
                        kernels.push(k);
                    }
                }
            }
        }
        let signaling = match (table.filter(|_| needs_table(graph.nodes)), signaling) {
            // Independent chains are a stock layout.
            (Some(_), Signaling::Chains) => return Err(PacketError::Sync),
            (Some(table), Signaling::Fused { depth, policy, .. }) => Signaling::Fused {
                table: Some(table),
                depth,
                policy,
            },
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            (Some(table), Signaling::Windowed(policy)) => Signaling::CompactWindowed(table, policy),
            (Some(table), Signaling::Grouped) => Signaling::CompactGrouped(table),
            (Some(table), _) => Signaling::Compact(table),
            (None, _) => signaling,
        };
        Ok(Self {
            graph,
            buffers,
            kernels,
            pool,
            h6_table: None,
            signaling,
            dynamic_bases: None,
            sram_capacity: None,
        })
    }

    /// Pin the owning session's backing SRAM capacity (`SRAM_BYTES` or
    /// `SRAM_BYTES - SCAL_BARRIER_BYTES`) for authoritative footprint reporting.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn with_sram_capacity(mut self, capacity_bytes: u64) -> Self {
        self.sram_capacity = Some(capacity_bytes);
        self
    }

    /// Attach a prepare-time [`DynamicBaseLayout`] so references to its
    /// template spans compile into `PACKET_WREG_64_SHORT` / `LONG` packets.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn with_dynamic_bases(
        mut self,
        layout: Option<&'a DynamicBaseLayout>,
    ) -> Self {
        self.dynamic_bases = layout;
        self
    }

    /// Admit lookup kernels with the proof of an installed table.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn with_h6(mut self, h6: Option<(&h6::VerifiedH6, Span)>) -> Result<Self> {
        self.h6_table = match h6 {
            Some((proof, table)) if proof.matches(table) => Some(table),
            Some(_) => return Err(PacketError::Sync),
            None => None,
        };
        Ok(self)
    }

    pub(crate) fn compile(&self, commands: Span) -> Result<Dag> {
        let dag = Dag::build_with_options(
            self.graph,
            self.buffers,
            commands,
            &self.kernels,
            self.pool,
            self.h6_table,
            self.signaling,
            self.dynamic_bases,
            self.sram_capacity,
        )
        .inspect(|dag| dag.check_page_bound(self.graph.nodes))?;
        let mut expected = self
            .pool
            .monitor_plan(0, 0, 1, Group::Mme, None)?
            .configuration()
            .to_vec();
        if dag.edma_workers() != 0 {
            expected.extend_from_slice(
                self.pool
                    .monitor_plan(2, 2, 1, Group::Edma, None)?
                    .configuration(),
            );
        }
        if dag.configuration() != expected {
            return Err(PacketError::Sync);
        }
        Ok(dag)
    }
}

impl Dag {
    /// Compile `nodes` as [`DagSession::prepare_tiled_mixed_pipeline`] of a
    /// Compact owner would, without a device. The graph may contain
    /// [`Operation::CompactMme`] nodes. The session runs the same code up to
    /// its first upload, so a graph with an error here cannot be prepared
    /// there. For example:
    ///
    /// - [`PacketError::RouteBase`] if the words of a routed product are not
    ///   at `route_base + 4 * n`, where `n` counts the MME work descriptors
    ///   that run before it
    /// - [`PacketError::Completion`] if a submission needs `depth` or more
    ///   completions, or [`PacketError::Tiles`] if a product of several tiles
    ///   takes more than one of them. A graph with a routed product is split
    ///   into windows. A local graph without one is a single submission.
    ///   For joined graphs use [Self::exchange_window_increments].
    /// - [`PacketError::Job`] if a train needs a capability missing in `caps`.
    ///   A session names this one in text.
    ///
    /// Use [Self::window_increments], [Self::command_pages] and
    /// [Self::compact_records] to budget completions, pages and run-table
    /// records. The command image is byte for byte that of the session if
    /// `nodes`, `commands` and `pool` have the same addresses. With
    /// placeholder addresses the page count is an estimate, as for
    /// [Self::tiled_window_pages].
    ///
    /// **Not checked.** The result does not prove that a session has free
    /// command pages and run-table pages, or that the route words of ordinary
    /// products are zero. A kernel that needs H6 is refused, because only an
    /// owning session can bind it.
    ///
    /// ```
    /// use g2cf_exec::{
    ///     arena::Arena,
    ///     packets::{PacketError, SyncPool, dag::{CompactOwner, CompactTrain, Dag, Node, Operation}},
    /// };
    /// use g2cf_mme_desc::{Gemm, Input};
    /// use g2cf_proto::mme_indirect::CAP_ALL;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// // Placeholder addresses. The table pool and the routes share a window.
    /// let mut hbm = Arena::hbm(0x1001_6000_8000_0000, 64 << 20)?;
    /// let owner = CompactOwner {
    ///     table: hbm.persistent(512 << 10, 4096)?,
    ///     depth: 128,
    ///     caps: CAP_ALL,
    /// };
    /// let routes = hbm.persistent(4096, 4096)?;
    /// let data = hbm.persistent(1 << 20, 4096)?;
    /// // Private counters and monitors of every session.
    /// let pool = SyncPool::new(0x1000_007f_fc50_0000, 512, 8, 640, 24)?;
    ///
    /// let [a, b, x] = [0, 1, 2].map(|i| data.address() + i * 8192);
    /// let product = Gemm::contiguous(64, 64, 64, Input::Bf16, a, b, x)?;
    /// // The product takes the first word, so the train starts at the second.
    /// let train = |word: u64| -> Result<_, Box<dyn std::error::Error>> {
    ///     Ok(CompactTrain::packed(
    ///         64, 64, 1, 2, &[(2, Input::Bf16)],
    ///         data.subspan(3 * 8192, 256)?,
    ///         data.subspan(8192, 8192)?, 1,
    ///         data.subspan(4 * 8192, 256)?,
    ///         routes.subspan(4 * word, 8)?,
    ///     )?)
    /// };
    /// let compile = |train| {
    ///     let nodes = [
    ///         Node { op: Operation::Gemm(product), after: vec![] },
    ///         Node { op: Operation::CompactMme(train), after: vec![0] },
    ///     ];
    ///     let pages = Dag::command_pages_upper_bound(&nodes)? as u64;
    ///     let commands = Arena::hbm(0x1001_6000_5000_0000, pages * 4096)
    ///         .map_err(|_| PacketError::Address)?;
    ///     let buffers = [routes, data];
    ///     Dag::new_tiled_mixed_routed(&nodes, &buffers, commands.backing(), &[], &pool, owner)
    /// };
    /// let program = compile(train(1)?)?;
    /// assert!(program.window_increments().iter().all(|&n| n < owner.depth));
    /// assert_eq!(program.compact_records(), Some(2));
    /// assert!(program.command_pages() > 0);
    /// assert_eq!(compile(train(0)?).err(), Some(PacketError::RouteBase));
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// [`DagSession::prepare_tiled_mixed_pipeline`]: crate::runtime::dag::DagSession::prepare_tiled_mixed_pipeline
    pub fn new_tiled_mixed_routed(
        nodes: &[Node],
        buffers: &[Span],
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
        owner: CompactOwner,
    ) -> Result<Self> {
        Self::new_tiled_mixed_routed_reusing(nodes, buffers, &[], commands, kernels, pool, owner)
    }

    /// Like [Self::new_tiled_mixed_routed], admitting ordered rewrites inside
    /// `reuse` spans as [`DagSession::prepare_tiled_mixed_pipeline_reusing`]
    /// does. Every span in `reuse` must lie inside `buffers`, every rewrite
    /// must contain all earlier views it overlaps with explicit ancestor
    /// edges, and Compact MME outputs, route words, and routed FP32 products
    /// cannot overlap `reuse` ([`PacketError::RoutedReuse`]).
    ///
    /// [`DagSession::prepare_tiled_mixed_pipeline_reusing`]: crate::runtime::dag::DagSession::prepare_tiled_mixed_pipeline_reusing
    pub fn new_tiled_mixed_routed_reusing(
        nodes: &[Node],
        buffers: &[Span],
        reuse: &[Span],
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
        owner: CompactOwner,
    ) -> Result<Self> {
        let staged: Vec<_> = kernels
            .iter()
            .map(|&(w, k)| KernelBinding::from_authenticated(w, k))
            .collect();
        let graph = GraphNodes::plain(nodes).reusing(reuse);
        let signaling = Signaling::Fused {
            table: None,
            depth: owner.depth,
            policy: Fusion::TiledMixed,
        };
        let table = Some(owner.table);
        let dag =
            OwnerPlan::new(&graph, buffers, &staged, pool, table, signaling)?.compile(commands)?;
        // The scheduler ring is empty and a stock stream reports these
        // alignments, credits and worker counts. Dag::encode takes no others.
        let cg = Completion {
            index: 0,
            tdr: true,
            force_order_inc: 1,
        };
        let counts = [Group::Mme, Group::Tpc].map(Group::expected_completions);
        if let Some(plan) = &dag.compact {
            plan.validate_caps(owner.caps)?;
        }
        dag.preflight(Ccb::new(0, 256, 1)?, 0, cg, counts, owner.depth)?;
        Ok(dag)
    }

    /// Last check before the first upload: every publication fits the ring
    /// and the completion group.
    pub(crate) fn preflight(
        &self,
        first: Ccb,
        stream: u32,
        cg: Completion,
        counts: [u32; 2],
        depth: u32,
    ) -> Result<()> {
        if self.external_exchanges()!=0 {
            self.exchange_batches(first,stream,cg,counts,depth)?;
        } else if self.windows.is_empty() {
            self.enqueue(first, stream, cg, counts, depth)?;
        } else {
            self.window_ccbs(first, stream, cg, counts, depth)?;
        }
        Ok(())
    }

    /// For joined graphs use [Self::exchange_window_increments] instead.
    /// For local graphs, completions of each submission in order, all below the depth of the
    /// completion group. An owner may add one cursor reset before the graph.
    pub fn window_increments(&self) -> Vec<u32> {
        if self.windows.is_empty() {
            return vec![self.increments()];
        }
        let extra = self.dynamic_prefix_increments();
        let mut start = 0;
        self.windows
            .iter()
            .enumerate()
            .map(|(i, w)| {
                let n = w.end - start + if i == 0 { extra } else { 0 };
                start = w.end;
                n
            })
            .collect()
    }

    /// Number of 4 KiB command pages of this program (including the dedicated
    /// per-launch base-load prefix page when dynamic bases are active).
    pub fn command_pages(&self) -> usize {
        self.image.len() / PAGE + usize::from(self.dynamic_bases.is_some())
    }

    /// Number of 64-byte run-table records, or `None` without a routed product.
    pub fn compact_records(&self) -> Option<u32> {
        self.compact.as_ref().map(|plan| plan.cfg.table_entries)
    }
}
