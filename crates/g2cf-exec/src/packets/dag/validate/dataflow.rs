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
    /// The input must be single assignment. All tensor effects must be
    /// declared in the checked operations. A read with no earlier writer
    /// refers to caller-initialized storage. This helper neither authorizes
    /// a launch nor replaces normal verification in the DAG constructor.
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
        Self::infer_dependencies(nodes, pairs, buffers, false)
    }

    /// Like [Self::with_data_dependencies] for [Self::new_tiled_mixed_pipeline].
    /// A compute graph may have up to 4096 logical nodes. Multiple nodes can
    /// share one compute credit. The actual dispatches must still fit
    /// the completion credits and command ring for each submission.
    pub fn with_tiled_dependencies(nodes: Vec<Node>, buffers: &[Span]) -> Result<Vec<Node>> {
        Self::infer_dependencies(nodes, &[], buffers, true)
    }

    fn infer_dependencies(
        mut nodes: Vec<Node>,
        pairs: &[ParallelGemm],
        buffers: &[Span],
        tiled: bool,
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
            let mut inferred = Vec::new();
            // Newest first. Including a writer also covers all earlier
            // ancestors, so there is no duplicate or redundant wait.
            for (producer, old) in previous.iter().rev() {
                for view in &views {
                    if !old.span.overlaps(view.span) {
                        continue;
                    }
                    if view.write {
                        return Err(PacketError::Address);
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
            for view in views.iter().filter(|v| !v.write) {
                check_read(view, &covered, &previous)?;
            }
            node.after.extend(inferred.into_iter().rev());
            previous.extend(views.into_iter().map(|v| (id, v)));
            known.push(covered);
        }
        Ok(nodes)
    }
}
