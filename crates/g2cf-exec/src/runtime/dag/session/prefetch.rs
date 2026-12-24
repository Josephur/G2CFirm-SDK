// SPDX-License-Identifier: MIT OR Apache-2.0
//! Replay a checked graph with unchanged root HBM → SRAM inputs.
//! The resident variant has no public handle. A successful, fully drained
//! fill and an uninterrupted exclusive borrow are its only admission path.
use super::*;
use crate::{packets::dag::EdmaTransfer, tpc::Element};

mod staging;
pub use staging::{WeightSchedule, WeightStaging};

/// Checked full and resident command images. A banked plan additionally
/// holds an image for each individual root HBM → SRAM transfer.
pub struct PreparedPrefetch {
    fill: PreparedDag,
    resident: Option<PreparedDag>,
    single: Option<Box<[PreparedDag; 2]>>,
    protected: Box<[[Span; 2]]>,
}

/// One optional B placement measured on the caller's workload. All times
/// must cover the same wall boundary and completion policy as direct HBM.
/// The SRAM spans are scratch. Put mandatory copies in the DAG explicitly.
#[derive(Clone, Copy)]
pub struct WeightPlacement<'a> {
    /// Exact pairs of `[HBM B, SRAM scratch]`, including any pitch padding.
    pub bindings: &'a [[Span; 2]],
    /// Measured time to compute from HBM and prefetch the selected weights.
    pub fill: Duration,
    /// Measured time to compute with this set resident in SRAM.
    pub resident: Duration,
    /// Expected fills over the interval, including the first. Count a fill
    /// for any call preceded by edits to one or more of the selected pairs.
    pub fills: u32,
}

impl WeightPlacement<'_> {
    /// Pick the least total time across caller-supplied alternatives.
    /// Returns `None` for direct HBM, including a tie. A wrong estimate
    /// changes only placement, never the actual invalidation or copy checks.
    pub fn fastest(direct: Duration, calls: u32, choices: &[Self]) -> Result<Option<usize>> {
        if direct.is_zero() || calls == 0 {
            return Err("missing direct timing or call count".into());
        }
        // Even Duration::MAX in nanoseconds times u32::MAX fits u128.
        let mut best = direct.as_nanos() * u128::from(calls);
        let mut selected = None;
        for (i, c) in choices.iter().enumerate() {
            if c.bindings.is_empty()
                || c.fill.is_zero()
                || c.resident.is_zero()
                || !(1..=calls).contains(&c.fills)
            {
                return Err("invalid placement measurements or fill count".into());
            }
            let total = c.fill.as_nanos() * u128::from(c.fills)
                + c.resident.as_nanos() * u128::from(calls - c.fills);
            if total < best {
                selected = Some(i);
                best = total;
            }
        }
        Ok(selected)
    }
}

impl PreparedPrefetch {
    /// Exact input and scratch spans issued on a cold call. Empty when
    /// the cost comparison selected direct HBM.
    pub fn bindings(&self) -> &[[Span; 2]] {
        &self.protected
    }
}

/// An exclusive run of a [PreparedPrefetch]. Dropping it discards residency.
/// Every data write goes through the overlap check, and no other compute,
/// command-pool change or queue can intervene during the borrow.
pub struct PrefetchSession<'a> {
    owner: &'a mut DagSession,
    plan: &'a PreparedPrefetch,
    dirty: u8,
}

struct Roots {
    protected: Vec<[Span; 2]>,
    bank: Vec<Option<usize>>,
}

impl Roots {
    fn collect(nodes: &[Node], buffers: &[Span], sram: Span) -> Result<Self> {
        let mut protected = Vec::new();
        let mut bank = Vec::with_capacity(nodes.len());
        for node in nodes {
            if node.after.is_empty() && matches!(node.op, Operation::Edma(_)) {
                let views = packets::dag::accesses(&node.op, buffers)?;
                let [src, dst] = views.as_slice() else {
                    return Err("unexpected eDMA footprint".into());
                };
                if !src.write && dst.write && !sram.overlaps(src.span) && sram.contains(dst.span) {
                    // Protect the full extent including any inter-row padding.
                    bank.push(Some(protected.len()));
                    protected.push([src.span, dst.span]);
                    continue;
                }
            }
            bank.push(None);
        }
        if protected.is_empty() || protected.len() == nodes.len() {
            return Err("prefetch requires a root HBM to SRAM copy and remaining work".into());
        }
        Ok(Self { protected, bank })
    }

    // Called only after the original DAG has passed full validation. Single
    // assignment prohibits any other writer to a destination. A root read
    // has no writer ancestor, and write-after-read is forbidden. Consequently
    // no retained operation can change either endpoint. Removed nodes have
    // no incoming control edges, so all surviving edges map one-to-one.
    // Preserve validated order, including forward references. Stripping
    // an incoming edge before sorting could put a resident kernel before its
    // prefetch or move a Compact passthrough slot to a different WD offset.
    fn project(&self, nodes: &[Node], order: &[usize], keep: Option<usize>) -> Vec<Node> {
        let mut mapped = vec![None; nodes.len()];
        let mut out = Vec::with_capacity(nodes.len());
        for &id in order {
            if self.bank[id].is_some() && self.bank[id] != keep {
                continue;
            }
            mapped[id] = Some(out.len());
            out.push(Node {
                op: nodes[id].op.clone(),
                after: nodes[id].after.iter().filter_map(|&i| mapped[i]).collect(),
            });
        }
        out
    }
}

// A prefetch for a future dispatch preserves the entire physical image.
// A same-dispatch copy must match the exact consumer view so dataflow
// validation can prove which bytes are produced before the matrix read.
#[derive(Clone, Copy)]
enum CopyScope<'a> {
    Footprint,
    // One count per binding. Copy at dispatch, but leave the first
    // matching products on HBM so they can run during the transfer.
    Consumer(&'a [usize]),
}

fn weight_copies(
    nodes: &mut Vec<Node>,
    pairs: &[[Span; 2]],
    sram: Span,
    scope: CopyScope<'_>,
) -> Result<Vec<(usize, Operation)>> {
    if matches!(scope, CopyScope::Consumer(counts) if counts.len() != pairs.len()) {
        return Err("expected one direct-use count per staging binding".into());
    }
    if pairs.is_empty()
        || pairs.len() > nodes.len()
        || nodes.iter().any(|n| {
            matches!(
                n.op,
                Operation::Edma(_) | Operation::CompactMme(_) | Operation::Reduction(_)
            )
        })
    {
        return Err("expected ordinary compute and at least one B binding".into());
    }
    let mut replacements = Vec::new();
    let mut copies = Vec::new();
    for (i, &[src, dst]) in pairs.iter().enumerate() {
        if src.bytes() != dst.bytes()
            || !sram.contains(dst)
            || sram.overlaps(src)
            || pairs[..i]
                .iter()
                .any(|p| p[0].overlaps(src) || p[1].overlaps(dst))
        {
            return Err("invalid or duplicate prefetch binding".into());
        }
        let mut view = None;
        let mut direct = match scope {
            CopyScope::Footprint => 0,
            CopyScope::Consumer(counts) => counts[i],
        };
        let first = replacements.len();
        for (index, node) in nodes.iter().enumerate() {
            let (range, input, [_, k, n], layout, pitch) = match node.op {
                Operation::Gemm(g) => (
                    g.matrix_spans()[1],
                    g.input(),
                    g.dimensions(),
                    g.b_layout(),
                    g.row_strides()[1],
                ),
                Operation::Fp32(g) => (
                    g.matrix_spans()[1],
                    g.input(),
                    g.dimensions(),
                    g.b_layout(),
                    g.row_strides()[1],
                ),
                _ => continue,
            };
            if range != (src.address(), src.bytes()) {
                continue;
            }
            let kind = match input {
                Input::Bf16 => Element::Bf16,
                Input::Fp8_143 { .. } => Element::Fp8_143,
            };
            let (rows, cols) = match layout {
                g2cf_mme_desc::BLayout::Kn => (k, n),
                g2cf_mme_desc::BLayout::Nk => (n, k),
            };
            let pitched = if matches!(scope, CopyScope::Consumer(_)) && rows > 1 && cols != pitch {
                let bytes = |x: u32| {
                    x.checked_mul(input.bytes())
                        .ok_or("B row exceeds eDMA limits")
                };
                Some((rows, bytes(cols)?, bytes(pitch)?))
            } else {
                None
            };
            let current = (kind, pitched);
            if view
                .replace(current)
                .is_some_and(|previous| previous != current)
            {
                return Err("incompatible B aliases".into());
            }
            // Even a direct reader must agree with the copied view.
            if direct > 0 {
                direct -= 1;
                continue;
            }
            let op = match node.op {
                Operation::Gemm(g) => Operation::Gemm(g.with_b_address(dst.address())?),
                Operation::Fp32(g) => Operation::Fp32(g.with_b_address(dst.address())?),
                _ => unreachable!(),
            };
            replacements.push((index, op));
        }
        let (kind, pitched) = view.ok_or("prefetch source must match a complete B footprint")?;
        if replacements.len() == first {
            return Err("each staging binding needs at least one SRAM consumer".into());
        }
        let t = match pitched {
            Some((rows, width, pitch)) => {
                EdmaTransfer::pitched(src, dst, rows, width, [pitch; 2], kind)?
            }
            None => EdmaTransfer::linear(src, dst, src.bytes().try_into()?, kind)?,
        };
        copies.push(Node {
            op: Operation::Edma(t),
            after: Vec::new(),
        });
    }
    nodes.extend(copies);
    Ok(replacements)
}

impl DagSession {
    /// Choose between direct HBM and optional SRAM placements before any
    /// upload. Bind an ordinary HBM graph once. Only the chosen variant
    /// reserves command slots. With no winning placement the original
    /// pipeline runs with one command image and touches no scratch spans.
    /// This method never removes explicit eDMA nodes from an input graph.
    pub fn prepare_weight_placement(
        &mut self,
        direct: Duration,
        calls: u32,
        choices: &[WeightPlacement<'_>],
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedPrefetch> {
        match WeightPlacement::fastest(direct, calls, choices)? {
            Some(i) => self.prepare_weight_prefetch(choices[i].bindings, bind),
            None => Ok(PreparedPrefetch {
                fill: self.prepare_pipelined_short(bind)?,
                resident: None,
                single: None,
                protected: Box::default(),
            }),
        }
    }

    /// Run a stock MME/TPC pipeline from HBM while staging B inputs in
    /// parallel. Supply exact `[HBM B, SRAM destination]` pairs covering
    /// each physical footprint, including pitch padding. After a checked
    /// drain, all matching products consume the staged B on subsequent runs.
    /// Requires one ordinary pipeline dispatch and two sets of command pages.
    pub fn prepare_weight_prefetch(
        &mut self,
        pairs: &[[Span; 2]],
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedPrefetch> {
        self.state.check_healthy()?;
        self.session.dev.check_chain_pools()?;
        self.state.clear_carried_idle();
        let mut nodes = bind(&DagBinder { state: &self.state })?;
        let count = nodes.len();
        let replacements = weight_copies(
            &mut nodes,
            pairs,
            self.state.sram_backing,
            CopyScope::Footprint,
        )?;
        let signal = Signaling::Fused {
            table: None,
            depth: self.session.compute.state.sos_num,
            policy: Fusion::PipelinedShort,
        };
        let fill = self.prepare_nodes(&nodes, signal, None)?;
        nodes.truncate(count);
        for (index, op) in replacements {
            nodes[index].op = op;
        }
        self.prepare_resident_variant(fill, &nodes, signal, pairs.into())
    }

    /// Compile the original independent DAG and its resident variant from
    /// one binding. Pays for two sets of command pages. Use when staging
    /// reusable inputs, especially when the working set fits in SRAM.
    pub fn prepare_prefetched(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedPrefetch> {
        self.state.check_healthy()?;
        self.session.dev.check_chain_pools()?;
        self.state.clear_carried_idle();
        let nodes = bind(&DagBinder { state: &self.state })?;
        self.prepare_roots(&nodes, false)
    }

    /// Prepare a two-bank pipeline that refreshes each changed SRAM input
    /// independently. Requires exactly two root HBM → SRAM copies, a single
    /// dispatch for each refill, and space for four immutable command images.
    /// Use [Self::prepare_prefetched] to save command pages or when the graph
    /// needs multiple dispatches. Both methods charge the first full fill.
    pub fn prepare_banked_prefetch(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedPrefetch> {
        self.state.check_healthy()?;
        self.session.dev.check_chain_pools()?;
        self.state.clear_carried_idle();
        let nodes = bind(&DagBinder { state: &self.state })?;
        self.prepare_roots(&nodes, true)
    }

    fn prepare_roots(&mut self, nodes: &[Node], banked: bool) -> Result<PreparedPrefetch> {
        let roots = Roots::collect(nodes, &self.state.data_buffers, self.state.sram_backing)?;
        let depth = self.session.compute.state.sos_num;
        let pipeline = Signaling::Fused {
            table: None,
            depth,
            policy: Fusion::EdmaRetire,
        };
        if banked && roots.protected.len() != 2 {
            return Err("banked prefetch requires two root copies".into());
        }
        let fill = self.prepare_nodes(
            nodes,
            if banked {
                pipeline
            } else {
                flights::independent_signaling(depth)
            },
            None,
        )?;
        let remaining = roots.project(nodes, &fill.graph.copy_order, None);
        // Retain the refill lane's long lists, reductions, Compact trains
        // and short stock deltas when the last copy disappears. Keep the
        // fill-to-capacity policy across the refill and resident variants
        // so dropping a copy does not also switch the list planner.
        let signal = if remaining
            .iter()
            .any(|node| matches!(node.op, Operation::Edma(_)))
        {
            flights::independent_signaling(depth)
        } else {
            Signaling::Fused {
                table: None,
                depth,
                policy: Fusion::MixedPipeline,
            }
        };
        let mut plan = self.prepare_resident_variant(
            fill,
            &remaining,
            signal,
            roots.protected.clone().into(),
        )?;
        if banked {
            let mut one = |i| {
                let nodes = roots.project(nodes, &plan.fill.graph.copy_order, Some(i));
                self.prepare_nodes(&nodes, pipeline, None)
            };
            let a = match one(0) {
                Ok(a) => a,
                Err(e) => {
                    if self.state.check_healthy().is_ok() {
                        self.release_prefetched(plan)?;
                    }
                    return Err(e);
                }
            };
            let b = match one(1) {
                Ok(b) => b,
                Err(e) => {
                    if self.state.check_healthy().is_ok() {
                        self.release(a)?;
                        self.release_prefetched(plan)?;
                    }
                    return Err(e);
                }
            };
            plan.single = Some(Box::new([a, b]));
        }
        Ok(plan)
    }

    fn prepare_resident_variant(
        &mut self,
        fill: PreparedDag,
        remaining: &[Node],
        signal: Signaling,
        protected: Box<[[Span; 2]]>,
    ) -> Result<PreparedPrefetch> {
        let resident = match self.prepare_nodes(remaining, signal, None) {
            Ok(plan) => plan,
            Err(e) => {
                if self.state.check_healthy().is_ok() {
                    self.release(fill)?;
                }
                return Err(e);
            }
        };
        Ok(PreparedPrefetch {
            fill,
            resident: Some(resident),
            single: None,
            protected,
        })
    }

    /// Begin a new residency interval. The first execution always includes
    /// all original transfers, even when reusing a previously executed plan.
    pub fn prefetch<'a>(&'a mut self, plan: &'a PreparedPrefetch) -> Result<PrefetchSession<'a>> {
        self.validate_prefetched(plan)?;
        Ok(PrefetchSession {
            owner: self,
            plan,
            dirty: if plan.resident.is_some() { BOTH } else { 0 },
        })
    }

    fn validate_prefetched(&self, plan: &PreparedPrefetch) -> Result<()> {
        self.state.validate_prepared(&plan.fill)?;
        if let Some(p) = &plan.resident {
            self.state.validate_prepared(p)?;
        }
        if let Some(p) = &plan.single {
            self.state.validate_sequence(&[&p[0], &p[1]])?;
        }
        Ok(())
    }

    /// Compare every command image and any Compact tables with device memory.
    pub fn verify_prefetched(&mut self, plan: &PreparedPrefetch) -> Result<()> {
        self.validate_prefetched(plan)?;
        self.verify_program(&plan.fill)?;
        if let Some(p) = &plan.single {
            for image in p.iter() {
                self.verify_program(image)?;
            }
        }
        if let Some(p) = &plan.resident {
            self.verify_program(p)?;
        }
        Ok(())
    }

    /// Reclaim all command slots and release their Compact table references.
    pub fn release_prefetched(&mut self, plan: PreparedPrefetch) -> Result<()> {
        self.validate_prefetched(&plan)?;
        if let Some(p) = plan.single {
            for image in *p {
                self.release(image)?;
            }
        }
        if let Some(p) = plan.resident {
            self.release(p)?;
        }
        self.release(plan.fill)
    }
}

const BOTH: u8 = 3;

fn changed(protected: &[[Span; 2]], target: Span, banked: bool) -> u8 {
    let mut dirty = 0;
    for (i, pair) in protected.iter().enumerate() {
        if pair.iter().any(|s| s.overlaps(target)) {
            if !banked {
                return BOTH;
            }
            dirty |= 1 << i;
        }
    }
    dirty
}

impl PrefetchSession<'_> {
    /// Whether the next execution includes any of the cached root transfers.
    pub fn needs_fill(&self) -> bool {
        self.dirty != 0
    }

    /// Number of cached root transfers included in the next execution.
    pub fn pending_copies(&self) -> usize {
        match self.dirty {
            0 => 0,
            BOTH => self.plan.protected.len(),
            _ => 1,
        }
    }

    /// Force a full refresh on the next execution.
    pub fn invalidate(&mut self) {
        if self.plan.resident.is_some() {
            self.dirty = BOTH;
        }
    }

    /// Write an input, conservatively invalidating on any overlap with
    /// either endpoint, including a one-line edit inside a pitched view.
    pub fn upload_range(&mut self, dst: ResidentBuffer, offset: u64, bytes: &[u8]) -> Result<()> {
        let target = self
            .owner
            .state
            .check_data_transfer(dst, offset, bytes.len() as u64)?;
        self.dirty |= changed(&self.plan.protected, target, self.plan.single.is_some());
        self.owner.upload_range(dst, offset, bytes)
    }

    /// Write an input at offset zero.
    pub fn upload(&mut self, dst: ResidentBuffer, bytes: &[u8]) -> Result<()> {
        self.upload_range(dst, 0, bytes)
    }

    /// Read a drained result.
    pub fn download(&mut self, src: ResidentBuffer) -> Result<Vec<u8>> {
        self.owner.download(src)
    }

    /// Read a drained result subrange.
    pub fn download_range(
        &mut self,
        src: ResidentBuffer,
        offset: u64,
        bytes: u64,
    ) -> Result<Vec<u8>> {
        self.owner.download_range(src, offset, bytes)
    }

    /// Read a drained result subrange in place. Reads keep residency, as
    /// with [Self::download_range]. See [DagSession::consume_range].
    pub fn consume_range(
        &mut self,
        src: ResidentBuffer,
        offset: u64,
        bytes: u64,
        consume: impl FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        self.owner.consume_range(src, offset, bytes, consume)
    }

    /// Cumulative compute, TX and RX progress.
    pub fn completions(&self) -> [u64; 3] {
        self.owner.completions()
    }

    fn execute<T>(
        &mut self,
        run: impl FnOnce(&mut DagSession, &PreparedDag) -> Result<T>,
    ) -> Result<T> {
        let plan = match (self.dirty, &self.plan.single) {
            (0, _) => self.plan.resident.as_ref().unwrap_or(&self.plan.fill),
            (1, Some(p)) => &p[0],
            (2, Some(p)) => &p[1],
            _ => &self.plan.fill,
        };
        self.invalidate();
        let result = run(self.owner, plan)?;
        self.dirty = 0;
        Ok(result)
    }

    /// Execute the selected plan with exact per-plan completion checks.
    pub fn run(&mut self) -> Result<RunReport> {
        self.execute(DagSession::run)
    }

    /// Profile the same checked execution as [Self::run].
    pub fn run_profiled(&mut self) -> Result<SequenceProfile> {
        self.execute(|s, p| s.run_sequence_profiled(&[p]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{packets::dag::EdmaTransfer, tpc::Element};

    fn spans() -> (Span, Span) {
        let h = Arena::hbm(0x1001_6000_5000_0000, 16384).unwrap().backing();
        let s = Arena::sram(crate::arena::SRAM_BYTES).unwrap().backing();
        (h, s)
    }

    #[test]
    fn placement_accounts_for_first_fill_every_refresh_ties_and_overflow() {
        let (h, s) = spans();
        let pairs = [[h, s]];
        let baseline = Duration::from_nanos(10);
        let cached = WeightPlacement {
            bindings: &pairs,
            fill: Duration::from_nanos(16),
            resident: Duration::from_nanos(8),
            fills: 1,
        };
        let choose = |n, p: &[WeightPlacement<'_>]| WeightPlacement::fastest(baseline, n, p);
        assert_eq!(choose(1, &[cached]).unwrap(), None);
        assert_eq!(choose(4, &[cached]).unwrap(), None);
        assert_eq!(choose(5, &[cached]).unwrap(), Some(0));
        let rotating = WeightPlacement { fills: 5, ..cached };
        assert_eq!(choose(5, &[rotating, cached]).unwrap(), Some(1));
        assert_eq!(choose(5, &[rotating]).unwrap(), None);
        assert_eq!(choose(5, &[]).unwrap(), None);
        assert!(choose(0, &[]).is_err());
        assert!(choose(4, &[rotating]).is_err());
        assert!(choose(5, &[WeightPlacement { fills: 0, ..cached }]).is_err());
        assert!(
            choose(
                5,
                &[WeightPlacement {
                    bindings: &[],
                    ..cached
                }]
            )
            .is_err()
        );
        assert!(
            choose(
                5,
                &[WeightPlacement {
                    fill: Duration::ZERO,
                    ..cached
                }]
            )
            .is_err()
        );
        let largest = WeightPlacement {
            fill: Duration::MAX,
            resident: Duration::MAX,
            ..cached
        };
        assert_eq!(
            WeightPlacement::fastest(Duration::MAX, u32::MAX, &[largest]).unwrap(),
            None
        );
    }

    fn copy(src: Span, dst: Span, after: Vec<usize>) -> Node {
        Node {
            op: Operation::Edma(EdmaTransfer::linear(src, dst, 128, Element::U8).unwrap()),
            after,
        }
    }

    #[test]
    fn removes_only_root_fills_preserving_forward_references_and_control() {
        let (h, s) = spans();
        let src = |i| h.subspan(i * 128u64, 128).unwrap();
        let dst = |i| s.subspan(i * 128u64, 128).unwrap();
        let nodes = vec![
            copy(src(0), dst(0), vec![]),
            copy(src(1), dst(1), vec![0, 4]),
            copy(dst(2), src(2), vec![3]),
            copy(src(3), dst(2), vec![]),
            copy(src(4), src(5), vec![]),
        ];
        let roots = Roots::collect(&nodes, &[h, s], s).unwrap();
        assert_eq!(roots.protected, [[src(0), dst(0)], [src(3), dst(2)]]);
        let order = [0, 3, 2, 4, 1];
        let rest = roots.project(&nodes, &order, None);
        assert_eq!(rest.len(), 3);
        assert!(rest[0].after.is_empty() && rest[1].after.is_empty());
        assert_eq!(rest[2].after, [1]);
        let only_first = roots.project(&nodes, &order, Some(0));
        assert_eq!(only_first.len(), 4);
        assert_eq!(only_first[3].after, [0, 2]);
        assert!(only_first[1].after.is_empty());
        let only_second = roots.project(&nodes, &order, Some(1));
        assert_eq!(only_second.len(), 4);
        assert_eq!(only_second[1].after, [0]);
        assert_eq!(only_second[3].after, [2]);
        assert_eq!(changed(&roots.protected, src(0), true), 1);
        assert_eq!(changed(&roots.protected, dst(2), true), 2);
        assert_eq!(changed(&roots.protected, src(3), false), BOTH);
        assert_eq!(changed(&roots.protected, h, true), BOTH);
        assert_eq!(changed(&roots.protected, src(1), true), 0);
    }

    #[test]
    fn invalidates_on_edits_to_either_endpoint_and_pitched_padding_only_in_range() {
        let (h, s) = spans();
        let start = |p: Span| p.subspan(128, 1024).unwrap();
        let first = Node {
            op: Operation::Edma(
                EdmaTransfer::pitched(start(h), start(s), 3, 128, [256, 384], Element::U8).unwrap(),
            ),
            after: vec![],
        };
        let other = copy(
            h.subspan(2048, 128).unwrap(),
            h.subspan(4096, 128).unwrap(),
            vec![],
        );
        let roots = Roots::collect(&[first, other], &[h, s], s).unwrap();
        for (p, end) in [(h, 768), (s, 1024)] {
            for off in 0..1152 {
                assert_eq!(
                    changed(&roots.protected, p.subspan(off, 1).unwrap(), false) != 0,
                    (128..end).contains(&off)
                );
            }
        }
    }

    #[test]
    fn rejects_missing_work_wrong_direction_and_unowned_inputs() {
        let (h, s) = spans();
        let one = copy(h, s, vec![]);
        let sink = copy(s, h.subspan(128, 128).unwrap(), vec![0]);
        assert!(Roots::collect(&[], &[h, s], s).is_err());
        assert!(Roots::collect(std::slice::from_ref(&one), &[h, s], s).is_err());
        assert!(Roots::collect(std::slice::from_ref(&sink), &[h, s], s).is_err());
        assert!(Roots::collect(&[one, sink], &[s], s).is_err());
    }
}
