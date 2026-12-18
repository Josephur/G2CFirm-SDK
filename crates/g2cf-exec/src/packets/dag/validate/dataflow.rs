// SPDX-License-Identifier: MIT OR Apache-2.0
//! Optional dependency construction for an ordered list of pure operations.
use super::*;
mod pairs;

fn include(parent: usize, known: &[Vec<bool>], covered: &mut [bool]) {
    covered[parent] = true;
    for (flag, &inherited) in covered.iter_mut().zip(&known[parent]) {
        *flag |= inherited;
    }
}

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
    /// A compute graph may have up to 4096 logical nodes. Multiple nodes can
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
    /// slot to its next writer. These edges are never inferred. Prepare the
    /// graph with [crate::runtime::dag::DagSession::prepare_tiled_windows_reusing]
    /// and the same spans, so the DAG constructor admits the same rewrites.
    pub fn with_tiled_reuse(
        nodes: Vec<Node>,
        buffers: &[Span],
        reuse: &[Span],
    ) -> Result<Vec<Node>> {
        if !reuse.iter().all(|r| buffers.iter().any(|b| b.contains(*r))) {
            return Err(PacketError::Address);
        }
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
        if nodes.len() > MAX_WINDOWED_NODES
            || nodes.len() > MAX_NODES
                && (!tiled || nodes.iter().any(|n| matches!(n.op, Operation::Edma(_))))
                && !nodes
                    .iter()
                    .any(|n| matches!(n.op, Operation::CompactMme(_)))
        {
            return Err(PacketError::Length);
        }
        if !Span::disjoint(buffers) {
            return Err(PacketError::Address);
        }
        let parallel = parallel::Plan::new(&nodes, pairs)?;
        let mut known = Vec::with_capacity(nodes.len());
        let mut previous: Vec<(usize, Access)> = Vec::new();
        for (id, node) in nodes.iter_mut().enumerate() {
            if node.after.len() > MAX_EDGES {
                return Err(PacketError::Length);
            }
            let mut covered = vec![false; id];
            for (i, &parent) in node.after.iter().enumerate() {
                if parent >= id || node.after[..i].contains(&parent) {
                    return Err(PacketError::Job);
                }
                include(parent, &known, &mut covered);
            }
            let views = parallel.accesses(&node.op, buffers)?;
            // An output update also waits for its seed. Only the tiled
            // inference admits one, for the plain stock tiled windows.
            let update = updates_output(&node.op);
            if update {
                if !tiled {
                    return Err(PacketError::Job);
                }
                for view in views.iter().filter(|v| v.write) {
                    check_seed(view, &previous)?;
                }
            }
            let mut inferred = Vec::new();
            // Newest first. Including a writer also covers all earlier
            // ancestors, so there is no duplicate or redundant wait.
            for (producer, old) in previous.iter().rev() {
                for view in &views {
                    // A plain write over earlier bytes is an ordered reuse.
                    // Its ordering must already be explicit (checked below).
                    if !old.span.overlaps(view.span) || view.write && !update {
                        continue;
                    }
                    if old.write && !covered[*producer] {
                        if node.after.len() + inferred.len() >= MAX_EDGES {
                            return Err(PacketError::Length);
                        }
                        inferred.push(*producer);
                        include(*producer, &known, &mut covered);
                    }
                }
            }
            for view in &views {
                if !view.write {
                    check_read(view, &covered, &previous)?;
                } else if !update {
                    check_reuse(view, &views, &covered, &previous, reuse)?;
                }
            }
            node.after.extend(inferred.into_iter().rev());
            if !update {
                retire(&views, &mut previous);
            }
            previous.extend(views.into_iter().map(|v| (id, v)));
            known.push(covered);
        }
        Ok(nodes)
    }
}
