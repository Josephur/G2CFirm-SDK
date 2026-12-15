// SPDX-License-Identifier: MIT OR Apache-2.0
//! Replace *optional* serialization with a fork and a join. All explicit
//! edges stay mandatory, including an edge between potential partners.
use super::*;

impl Dag {
    /// Infer data edges and allow independent neighboring TPC and GEMM
    /// operations to run side by side. This is an opt-in scheduling hint.
    /// It can increase fan-in and contention. Time the resulting schedule.
    /// Both the serialized graph (including the hints) and the resulting
    /// fork and join edges must fit the parent limit per node. A legal graph
    /// can return [PacketError::Length] after adding hints.
    ///
    /// Each index `i` in `ordered` asks for the ordering implied by an
    /// extra edge from `i - 1` to `i`, except that those two operations may
    /// overlap if they are independent. All *other* ancestor relationships
    /// implied by those extra edges are retained. Candidates must be in
    /// increasing order. The first eligible pair wins a shared endpoint.
    ///
    /// Keep all mandatory dependencies in `Node::after`. They are never
    /// removed, even if also requested in `ordered`. Only use with pure
    /// operations reporting all reads and writes, under the same contract
    /// as [Self::with_data_dependencies]. All ordinary DAG checks still apply.
    pub fn with_adjacent_pairs(
        mut nodes: Vec<Node>,
        buffers: &[Span],
        ordered: &[usize],
    ) -> Result<Vec<Node>> {
        if nodes.len() > MAX_WINDOWED_NODES {
            return Err(PacketError::Length);
        }
        let mut optional = vec![false; nodes.len()];
        let mut last = 0;
        for &i in ordered {
            if i <= last || i >= nodes.len() {
                return Err(PacketError::Job);
            }
            last = i;
            if !nodes[i].after.contains(&(i - 1)) {
                nodes[i].after.push(i - 1);
                optional[i] = true;
            }
        }
        let mut nodes = Self::with_data_dependencies(nodes, buffers)?;
        for &i in ordered {
            if !optional[i] {
                continue;
            }
            optional[i] = !optional[i - 1] && independent(&nodes[i - 1].op, &nodes[i].op, buffers)?;
        }
        if optional.contains(&true) {
            fork_join(&mut nodes, &optional)?;
        }
        Ok(nodes)
    }
}

fn independent(left: &Operation, right: &Operation, buffers: &[Span]) -> Result<bool> {
    if !matches!(
        (left, right),
        (Operation::Gemm(_), Operation::Tpc(_)) | (Operation::Tpc(_), Operation::Gemm(_))
    ) {
        return Ok(false);
    }
    let a = accesses(left, buffers)?;
    let b = accesses(right, buffers)?;
    Ok(!a.iter().any(|x| {
        b.iter()
            .any(|y| (x.write || y.write) && x.span.overlaps(y.span))
    }))
}

// For each new pair L,R, give R all predecessors of L and join L at
// every direct successor of R. Together these substitutions preserve
// every path through L->R except that one edge. No new path is created.
// Prune redundant joins using the *new* prefix, including earlier pairs.
fn fork_join(nodes: &mut [Node], paired: &[bool]) -> Result<()> {
    let mut known = Vec::with_capacity(nodes.len());
    for i in 0..nodes.len() {
        let (past, current) = nodes.split_at_mut(i);
        let edges = &mut current[0].after;
        let mut joins = Vec::new();
        if paired[i] {
            edges.retain(|&p| p != i - 1);
            joins.extend_from_slice(&past[i - 1].after);
        }
        let mut covered = vec![false; i];
        for &p in edges.iter() {
            include(p, &known, &mut covered);
            if paired[p] {
                joins.push(p - 1);
            }
        }
        joins.sort_unstable();
        for p in joins.into_iter().rev() {
            if !covered[p] {
                if edges.len() >= MAX_EDGES {
                    return Err(PacketError::Length);
                }
                edges.push(p);
                include(p, &known, &mut covered);
            }
        }
        known.push(covered);
    }
    Ok(())
}
