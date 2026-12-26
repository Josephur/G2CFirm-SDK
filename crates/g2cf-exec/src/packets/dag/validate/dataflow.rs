// SPDX-License-Identifier: MIT OR Apache-2.0
//! Optional dependency construction for an ordered list of pure operations.
use super::*;
mod pairs;

impl Dag {
    /// Add dependencies for declared reads of previously written data.
    /// Supply operations in execution order and list all mandatory control
    /// dependencies explicitly. Each existing edge is kept in its original
    /// order. Only inferred edges already covered by a path may be omitted.
    ///
    /// The input must be single assignment, except for an ordered reuse:
    /// a plain write may cover bytes that earlier operations read or wrote
    /// when each of those views lies inside the write and its operation is
    /// already an ancestor through explicit edges. Reuse edges are never
    /// inferred. Later readers depend only on the newest writer. All tensor
    /// effects must be declared in the checked operations. A read with no
    /// earlier writer refers to caller-initialized storage. This helper
    /// neither authorizes a launch nor replaces normal verification in the
    /// DAG constructor.
    pub fn with_data_dependencies(nodes: Vec<Node>, buffers: &[Span]) -> Result<Vec<Node>> {
        Self::with_parallel_dependencies(nodes, &[], buffers)
    }

    /// Infer data dependencies for both products of each [ParallelGemm].
    /// Bind exactly the same companions when compiling the returned nodes.
    /// All ordering and single-assignment rules of [Self::with_data_dependencies]
    /// apply to both sets of operands.
    pub fn with_parallel_dependencies(
        nodes: Vec<Node>,
        pairs: &[ParallelGemm],
        buffers: &[Span],
    ) -> Result<Vec<Node>> {
        Self::infer_dependencies(nodes, pairs, buffers, false, &[])
    }

    /// Like [Self::with_data_dependencies] for [Self::new_tiled_mixed_pipeline].
    /// A local graph may have up to 4096 logical nodes and a joined graph
    /// up to 8192. Multiple nodes can
    /// share one compute credit. The actual dispatches must still fit
    /// the completion credits and command ring for each submission.
    pub fn with_tiled_dependencies(nodes: Vec<Node>, buffers: &[Span]) -> Result<Vec<Node>> {
        Self::infer_dependencies(nodes, &[], buffers, true, &[])
    }

    /// Like [Self::with_tiled_dependencies], but a plain write inside one of
    /// the `reuse` spans may rewrite bytes that earlier operations read or
    /// wrote. Each such earlier view must lie inside the new write and its
    /// operation must already be an ancestor through explicit edges, for
    /// example a write-after-read edge from the last reader of a scratch
    /// slot to its next writer. These edges are never inferred.
    ///
    /// Compact MME trains may read `A` or `B` from a reused span, while
    /// Compact outputs (`C`), route words, and routed FP32 products
    /// ([CompactTrain::from_fp32]) cannot overlap a reused span and fail with
    /// [PacketError::RoutedReuse]. Prepare the graph with the same spans via
    /// [crate::runtime::dag::DagSession::prepare_tiled_windows_reusing],
    /// [crate::runtime::dag::DagSession::prepare_tiled_mixed_pipeline_reusing],
    /// [crate::runtime::dag::DagSession::prepare_mixed_pipeline_reusing], or
    /// [Self::new_tiled_mixed_routed_reusing], so the DAG constructor admits
    /// the same rewrites.
    pub fn with_tiled_reuse(
        nodes: Vec<Node>,
        buffers: &[Span],
        reuse: &[Span],
    ) -> Result<Vec<Node>> {
        check_reuse_spans(reuse, buffers)?;
        Self::infer_dependencies(nodes, &[], buffers, true, reuse)
    }

    fn infer_dependencies(
        mut nodes: Vec<Node>,
        pairs: &[ParallelGemm],
        buffers: &[Span],
        tiled: bool,
        reuse: &[Span],
    ) -> Result<Vec<Node>> {
        if nodes.is_empty() {
            return Err(PacketError::Empty);
        }
        // Dependency construction can precede the caller's choice of
        // window policy. The encoder still applies its own stricter bound.
        if nodes.len() > window_limit(&nodes)
            || nodes.len() > MAX_NODES
                && (!tiled || nodes.iter().any(|n| matches!(n.op, Operation::Edma(_))))
                && !nodes.iter().any(|n| {
                    matches!(
                        n.op,
                        Operation::CompactMme(_)
                            | Operation::ExternalSignal(_)
                            | Operation::ExternalWait(_)
                    )
                })
        {
            return Err(PacketError::Length);
        }
        if !Span::disjoint(buffers) {
            return Err(PacketError::Address);
        }
        let parallel = parallel::Plan::new(&nodes, pairs)?;
        // Views of a node that fails are reported when its turn comes.
        let views: Vec<_> = nodes
            .iter()
            .map(|node| parallel.accesses(&node.op, buffers))
            .collect();
        let mut live = Live::new(views.iter().map(|v| v.as_deref().unwrap_or_default()));
        let mut known = Ancestors::new(nodes.len());
        for (id, (node, views)) in nodes.iter_mut().zip(&views).enumerate() {
            if node.after.len() > MAX_EDGES {
                return Err(PacketError::Length);
            }
            for (i, &parent) in node.after.iter().enumerate() {
                if parent >= id || node.after[..i].contains(&parent) {
                    return Err(PacketError::Job);
                }
                known.include(id, parent);
            }
            let views = views.as_ref().map_err(|e| *e)?;
            check_reuse_op(&node.op, reuse)?;
            // An output update also waits for its seed. Only the tiled
            // inference admits one, for the plain stock tiled windows.
            let update = updates_output(&node.op);
            if update {
                if !tiled {
                    return Err(PacketError::Job);
                }
                for view in views.iter().filter(|v| v.write) {
                    check_seed(view, &live)?;
                }
            }
            // A plain write over earlier bytes is an ordered reuse. Its
            // ordering must already be explicit (checked below).
            let mut producers: Vec<usize> = views
                .iter()
                .filter(|view| !view.write || update)
                .flat_map(|view| live.writers(view.span).map(|(producer, _)| producer))
                .collect();
            producers.sort_unstable();
            // Newest first. Including a writer also covers all earlier
            // ancestors, so there is no duplicate or redundant wait.
            let mut inferred = Vec::new();
            for producer in producers.into_iter().rev() {
                if !known.has(id, producer) {
                    if node.after.len() + inferred.len() >= MAX_EDGES {
                        return Err(PacketError::Length);
                    }
                    inferred.push(producer);
                    known.include(id, producer);
                }
            }
            let ancestor = |node| known.has(id, node);
            for view in views {
                if !view.write {
                    check_read(view, &ancestor, &live)?;
                } else if !update {
                    check_reuse(view, views, &ancestor, &live, reuse)?;
                }
            }
            node.after.extend(inferred.into_iter().rev());
            if !update {
                live.retire(id);
            }
            live.add(id);
        }
        Ok(nodes)
    }
}
