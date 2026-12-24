// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use g2cf_proto::mme_indirect::{
    COMPACT_MAX_RUNS, COMPACT_PASSTHROUGH, COMPACT_RUN_BYTES, COMPACT_SLOT_BYTES,
    CTRL_FLAG_COMPACT_BUCKETS, CTRL_FLAG_RESET_ON_DISPATCH_ECB, CTRL_FLAG_WAIT_VIRT_TPC_SOB,
    G2cfMmeCompactRun, G2cfMmeCtrlV1, MODE_BUCKET_V2, validate_compact_runs_with_caps,
    validate_ctrl_config,
};

mod dataflow;

const MAX_NODES: usize = (RING - 256) / 56;
pub(super) const MAX_WINDOWED_NODES: usize = 4096;
const MAX_EDGES: usize = CONTEXT / (2 * 24);

#[derive(Clone)]
pub(crate) struct Access {
    pub(crate) span: Span,
    pub(crate) write: bool,
    pub(crate) kind: Element,
    pub(crate) dense: bool,
    // Merge contiguous dimensions so dense edges can reshape, while
    // preserving every physical gap of a strided view.
    pub(crate) axes: Vec<(u32, u32)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ScheduleStep {
    Single(usize),
    FusedTpcCompact { tpc: usize, compact: usize },
}

pub(super) struct ValidatedGraph {
    pub(super) schedule: Vec<ScheduleStep>,
    pub(super) needs_h6: bool,
    pub(super) compact: Option<DagCompactPlan>,
    pub(super) stock_mme_wds: u32,
}

fn axes(dims: impl IntoIterator<Item = (u32, u32)>) -> Vec<(u32, u32)> {
    let mut result: Vec<(u32, u32)> = Vec::new();
    for (size, stride) in dims {
        if size == 1 {
            continue;
        }
        if let Some((n, step)) = result.last_mut() {
            if n.checked_mul(*step) == Some(stride) && n.checked_mul(size).is_some() {
                *n *= size;
                continue;
            }
        }
        result.push((size, stride));
    }
    result
}

// (Cursor positions, MME work dispatches). Both K slices must bypass
// Compact patching, even though they share one scheduler barrier.
pub(super) fn stock_counts(op: &Operation) -> (u32, u32) {
    match op {
        Operation::Gemm(g) => (g.tile_count(), g.tile_count()),
        Operation::Fp32(g) => (g.tile_count(), g.tile_count()),
        Operation::DenseF32(_) => (1, 1),
        Operation::Reduction(_) => (2, 1),
        Operation::Tpc(_) | Operation::CompactMme(_) | Operation::Edma(_) => (0, 0),
    }
}

pub(crate) fn accesses(op: &Operation, buffers: &[Span]) -> Result<Vec<Access>> {
    let (spans, [m, k, n], pitches, input, output, layout) = match op {
        Operation::Gemm(g) => (
            g.matrix_spans(),
            g.dimensions(),
            g.row_strides(),
            match g.input() {
                Input::Bf16 => Element::Bf16,
                Input::Fp8_143 { .. } => Element::Fp8_143,
            },
            Element::Bf16,
            g.b_layout(),
        ),
        Operation::DenseF32(g) => (
            g.matrix_spans(),
            g.dimensions(),
            g.row_strides(),
            Element::F32,
            Element::F32,
            g.b_layout(),
        ),
        Operation::Fp32(g) => (
            g.matrix_spans(),
            g.dimensions(),
            g.row_strides(),
            match g.input() {
                Input::Bf16 => Element::Bf16,
                Input::Fp8_143 { .. } => Element::Fp8_143,
            },
            Element::F32,
            g.b_layout(),
        ),
        Operation::Reduction(r) => {
            let [m, k, n] = r.dimensions();
            (
                r.matrix_spans(),
                [m, k, n],
                [k, n, n],
                Element::Bf16,
                if r.stores_fp32() {
                    Element::F32
                } else {
                    Element::Bf16
                },
                BLayout::Kn,
            )
        }
        Operation::CompactMme(t) => {
            let a = t.a();
            let b = t.b_accessed();
            let c = t.c();
            let routes = t.routes();
            for s in [a, b, c, routes] {
                if !buffers.iter().any(|buf| buf.contains(s)) {
                    return Err(PacketError::Address);
                }
            }
            if let Some(product) = t.product() {
                let mut views = accesses(&Operation::Fp32(*product), buffers)?;
                views.push(Access {
                    span: routes,
                    write: false,
                    kind: Element::U32,
                    dense: true,
                    axes: axes([(t.slots(), 1)]),
                });
                return Ok(views);
            }
            let kind = t.input_element();
            let [lda, ldb, ldc] = t.row_strides();
            let (b_rows, b_width) = if t.b_layout() == BLayout::Nk {
                (t.n(), t.k())
            } else {
                (t.k(), t.n())
            };
            let matrix_bytes = u64::from(t.k()) * u64::from(t.n()) * u64::from(t.input_width());
            let b_dense = b.bytes() == u64::from(t.count()) * matrix_bytes;
            let b_stride_elems = t.stride_bytes() / t.input_width();
            let rows = t.slots() * t.rows();
            return Ok(vec![
                Access {
                    span: a,
                    write: false,
                    kind,
                    dense: rows == 1 || lda == t.k(),
                    axes: axes([(t.k(), 1), (rows, lda)]),
                },
                Access {
                    span: b,
                    write: false,
                    kind,
                    dense: b_dense,
                    axes: axes([(b_width, 1), (b_rows, ldb), (t.count(), b_stride_elems)]),
                },
                Access {
                    span: routes,
                    write: false,
                    kind: Element::U32,
                    dense: true,
                    axes: axes([(t.slots(), 1)]),
                },
                Access {
                    span: c,
                    write: true,
                    kind: Element::Bf16,
                    dense: rows == 1 || ldc == t.n(),
                    axes: axes([(t.n(), 1), (rows, ldc)]),
                },
            ]);
        }
        Operation::Edma(t) => {
            return t
                .views()
                .into_iter()
                .enumerate()
                .map(|(i, (span, rows, width, pitch))| {
                    if !buffers.iter().any(|b| b.contains(span)) {
                        return Err(PacketError::Address);
                    }
                    Ok(Access {
                        span,
                        write: i == 1,
                        kind: t.element(),
                        dense: rows == 1 || width == pitch,
                        axes: axes([(width, 1), (rows, pitch)]),
                    })
                })
                .collect();
        }
        Operation::Tpc(t) => {
            return t
                .views
                .iter()
                .map(|v| {
                    if !buffers.iter().any(|b| b.contains(v.descriptor.buffer)) {
                        return Err(PacketError::Address);
                    }
                    let kind = v.operand.element();
                    let elements = v
                        .tensor
                        .size
                        .into_iter()
                        .try_fold(1u64, |acc, d| acc.checked_mul(u64::from(d)));
                    Ok(Access {
                        span: v.span,
                        write: v.operand.writes(),
                        kind,
                        dense: elements.and_then(|e| e.checked_mul(kind.bytes()))
                            == Some(v.span.bytes()),
                        axes: axes(v.tensor.size.into_iter().zip(v.tensor.stride)),
                    })
                })
                .collect();
        }
    };
    let b = if layout == BLayout::Nk {
        (n, k)
    } else {
        (k, n)
    };
    let (a, batches) = match op {
        Operation::DenseF32(g) if g.transposes_a() => ((k, m), g.count()),
        Operation::DenseF32(g) => ((m, k), g.count()),
        _ => ((m, k), 1),
    };
    [a, b, (m, n)]
        .into_iter()
        .enumerate()
        .map(|(i, (rows, cols))| {
            let (base, len) = spans[i];
            let span = buffers
                .iter()
                .find_map(|b| b.subspan(base.checked_sub(b.address())?, len).ok())
                .ok_or(PacketError::Address)?;
            let kind = if i == 2 { output } else { input };
            let elements = u64::from(rows) * u64::from(cols) * u64::from(batches);
            Ok(Access {
                span,
                write: i == 2,
                kind,
                dense: elements.checked_mul(kind.bytes()) == Some(span.bytes()),
                axes: if batches == 1 {
                    axes([(cols, 1), (rows, pitches[i])])
                } else {
                    // Dense stacks are bounded to 128×128×1024 elements.
                    axes([(cols, 1), (rows, pitches[i]), (batches, rows * cols)])
                },
            })
        })
        .collect()
}

/// A native FP32 batch that adds to its initialized output.
pub(super) fn updates_output(op: &Operation) -> bool {
    matches!(op, Operation::DenseF32(g) if g.adds_to_output())
}

// The destination of an output update must lie inside a single earlier
// dense FP32 store in the same graph, its seed. Nothing else may overlap
// it yet: no reader of the seed, no other seed (a recomposed region) and
// no earlier update. Disjoint updates can slice one seed. Returns the seed.
pub(super) fn check_seed(v: &Access, previous: &[(usize, Access)]) -> Result<usize> {
    let mut hits = previous.iter().filter(|(_, a)| v.span.overlaps(a.span));
    let Some((id, old)) = hits.next() else {
        return Err(PacketError::Address);
    };
    if hits.next().is_some()
        || !old.write
        || !old.dense
        || !v.write
        || !v.dense
        || old.kind != Element::F32
        || v.kind != Element::F32
        || !old.span.contains(v.span)
    {
        return Err(PacketError::Address);
    }
    Ok(*id)
}

// Single assignment per byte: a plain write may not cover bytes that an
// earlier operation of the same graph read or wrote. The only exception is
// an ordered reuse inside a span the caller declared for it: each earlier
// view of those bytes lies entirely inside this write and belongs to an
// ancestor, so all of its reads and writes complete first. The operation
// must not also read the bytes it rewrites.
pub(super) fn check_reuse(
    v: &Access,
    own: &[Access],
    ancestors: &[bool],
    previous: &[(usize, Access)],
    reuse: &[Span],
) -> Result<()> {
    let mut earlier = previous.iter().filter(|(_, old)| old.span.overlaps(v.span));
    if earlier.clone().next().is_none() {
        return Ok(());
    }
    if !reuse.iter().any(|r| r.contains(v.span))
        || own.iter().any(|r| !r.write && r.span.overlaps(v.span))
        || earlier.any(|(id, old)| !ancestors[*id] || !v.span.contains(old.span))
    {
        return Err(PacketError::Address);
    }
    Ok(())
}

// After an ordered reuse, later operations see only the new contents. Drop
// the superseded views that lie inside the operation's plain writes.
pub(super) fn retire(views: &[Access], previous: &mut Vec<(usize, Access)>) {
    let writes: Vec<Span> = views.iter().filter(|v| v.write).map(|v| v.span).collect();
    if !writes.is_empty() {
        previous.retain(|(_, old)| !writes.iter().any(|w| w.overlaps(old.span)));
    }
}

fn check_read(v: &Access, ancestors: &[bool], previous: &[(usize, Access)]) -> Result<()> {
    let mut writers: Vec<(usize, &Access)> = previous
        .iter()
        .filter(|(_, old)| old.write && v.span.overlaps(old.span))
        .map(|(id, old)| (*id, old))
        .collect();
    if writers.is_empty() {
        return Ok(());
    }
    if writers.len() == 1 && writers[0].1.span == v.span {
        let (id, old) = writers[0];
        if !ancestors[id] || old.kind != v.kind || (!(old.dense && v.dense) && old.axes != v.axes) {
            return Err(PacketError::Address);
        }
        return Ok(());
    }
    // Dense subviews (fan-out) and adjacent disjoint partitions (fan-in):
    // every contributing writer must be dense, ordered before the reader,
    // use the same element format on aligned boundaries, and leave no holes.
    let elem = v.kind.bytes();
    let start = v.span.address();
    let end = start + v.span.bytes();
    if !v.dense || !start.is_multiple_of(elem) || !v.span.bytes().is_multiple_of(elem) {
        return Err(PacketError::Address);
    }
    for &(id, old) in &writers {
        if !ancestors[id]
            || !old.dense
            || old.kind != v.kind
            || !old.span.address().is_multiple_of(elem)
            || !old.span.bytes().is_multiple_of(elem)
        {
            return Err(PacketError::Address);
        }
    }
    writers.sort_unstable_by_key(|(_, old)| old.span.address());
    let mut covered = start;
    for (_, old) in writers {
        let o_start = old.span.address();
        let o_end = o_start + old.span.bytes();
        if o_start > covered {
            return Err(PacketError::Address);
        }
        covered = covered.max(o_end);
    }
    if covered < end {
        return Err(PacketError::Address);
    }
    Ok(())
}

// Collect checked access footprints for opt-in flight admission. Keep all
// possible Compact banks and strided padding, including read-only aliases.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn flight_accesses(nodes: &[Node], buffers: &[Span]) -> Result<Vec<(Span, bool)>> {
    graph_accesses(&GraphNodes::plain(nodes), buffers)
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn graph_accesses(
    graph: &GraphNodes<'_>,
    buffers: &[Span],
) -> Result<Vec<(Span, bool)>> {
    let mut out = Vec::new();
    for n in graph.nodes {
        out.extend(
            graph
                .parallel
                .accesses(&n.op, buffers)?
                .into_iter()
                .map(|a| (a.span, a.write)),
        );
    }
    Ok(out)
}

// Pairing a train is deliberately stricter than ordinary DAG validation.
// Even overlapping reads refuse this optimization. Use the exact checked
// U32 slice and all possible banks, including the gaps in a pitched view.
pub(super) fn disjoint(a: &Operation, b: &Operation, buffers: &[Span]) -> Result<bool> {
    let left = accesses(a, buffers)?;
    let right = accesses(b, buffers)?;
    Ok(!left
        .iter()
        .any(|x| right.iter().any(|y| x.span.overlaps(y.span))))
}

pub(super) fn order(
    graph: &GraphNodes<'_>,
    buffers: &[Span],
    commands: Span,
    kernels: &[KernelBinding],
    verified_h6_table: Option<Span>,
    compact_table: Option<Span>,
    large_closure: bool,
) -> Result<ValidatedGraph> {
    let nodes = graph.nodes;
    // Bound the quadratic ancestor matrix before allocating it. Windowed
    // Compact and tiled compute graphs may use up to 16 MiB. In either
    // case every CCB must still fit the ring at its actual producer index.
    let limit = if large_closure {
        MAX_WINDOWED_NODES
    } else {
        MAX_NODES
    };
    let n = nodes.len();
    if n == 0 {
        return Err(PacketError::Empty);
    }
    // Shared lists can hold dozens of nodes per page, so the node count
    // says little about the footprint. Each encoder checks its own pages
    // against `commands` and reports PacketError::CommandSpace.
    if n > limit {
        return Err(PacketError::Length);
    }
    for &KernelBinding {
        window, needs_h6, ..
    } in kernels
    {
        if needs_h6 && verified_h6_table.is_none() {
            return Err(PacketError::Sync);
        }
        let size = crate::tpc::KERNEL_BYTES;
        if !window.address().is_multiple_of(size) || window.bytes() != size {
            return Err(PacketError::Address);
        }
        Arena::hbm(window.address(), size).map_err(|_| PacketError::Address)?;
    }
    if let Some(tbl) = compact_table {
        if !tbl.address().is_multiple_of(COMPACT_RUN_BYTES as u64)
            || !compact::in_single_hbm2_window(tbl.address(), tbl.bytes())
        {
            return Err(PacketError::Address);
        }
    }
    let base = commands.address();
    let mut owned = buffers.to_vec();
    owned.extend(kernels.iter().map(|k| k.window));
    owned.push(commands);
    if let Some(table) = verified_h6_table {
        owned.push(table);
    }
    if let Some(table) = compact_table {
        owned.push(table);
    }
    if !Span::disjoint(&owned)
        || !base.is_multiple_of(PAGE as u64)
        || base as u32 >> 28 != 5
        || !core_span(
            base as u32,
            u32::try_from(commands.bytes()).map_err(|_| PacketError::Length)?,
        )
    {
        return Err(PacketError::Address);
    }
    Arena::hbm(base, commands.bytes()).map_err(|_| PacketError::Address)?;
    let mut parents = vec![vec![false; n]; n];
    for (i, node) in nodes.iter().enumerate() {
        // Each edge costs at least one MSG_LONG and one FENCE on each
        // of two CPs. Reject impossible fan-in before traversing the graph.
        if node.after.len() > MAX_EDGES {
            return Err(PacketError::Length);
        }
        for &p in &node.after {
            if p >= n || std::mem::replace(&mut parents[i][p], true) {
                return Err(PacketError::Job);
            }
        }
    }
    let mut order = Vec::with_capacity(n);
    let mut done = vec![false; n];
    let mut graph_needs_h6 = false;
    let mut has_compact = false;
    let mut previous: Vec<(usize, Access)> = Vec::new();
    let mut route_writers: Vec<Vec<usize>> = vec![Vec::new(); n];
    while order.len() < n {
        let i = (0..n)
            .find(|&i| !done[i] && nodes[i].after.iter().all(|&p| done[p]))
            .ok_or(PacketError::Job)?;
        let node = &nodes[i];
        for &p in &node.after {
            let [child, ancestor] = parents
                .get_disjoint_mut([i, p])
                .map_err(|_| PacketError::Job)?;
            for (flag, inherited) in child.iter_mut().zip(ancestor) {
                *flag |= *inherited;
            }
        }
        match &node.op {
            Operation::Tpc(t) => {
                if t.needs_h6 && verified_h6_table.is_none() {
                    return Err(PacketError::Sync);
                }
                if !kernels
                    .iter()
                    .any(|k| k.window == t.code && k.digest == t.digest && k.needs_h6 == t.needs_h6)
                {
                    return Err(PacketError::Job);
                }
                graph_needs_h6 |= t.needs_h6;
            }
            Operation::CompactMme(_) => {
                if compact_table.is_none() {
                    return Err(PacketError::Sync);
                }
                has_compact = true;
            }
            Operation::Gemm(_)
            | Operation::Fp32(_)
            | Operation::DenseF32(_)
            | Operation::Reduction(_)
            | Operation::Edma(_) => {}
        }
        let views = graph.parallel.accesses(&node.op, buffers)?;
        let update = updates_output(&node.op);
        for v in &views {
            if v.write && update {
                // The only second write of a byte: a single update ordered
                // after the store that initialized it in this graph.
                if !parents[i][check_seed(v, &previous)?] {
                    return Err(PacketError::Address);
                }
            } else if v.write {
                // Single assignment per byte, or an ordered reuse of it.
                check_reuse(v, &views, &parents[i], &previous, graph.reuse)?;
            } else {
                check_read(v, &parents[i], &previous)?;
            }
        }
        if let Operation::CompactMme(t) = &node.op {
            for (writer_id, old) in &previous {
                if old.write && old.span.overlaps(t.routes()) {
                    if !matches!(nodes[*writer_id].op, Operation::Tpc(_)) {
                        return Err(PacketError::Sync);
                    }
                    if !route_writers[i].contains(writer_id) {
                        route_writers[i].push(*writer_id);
                    }
                }
            }
        }
        if !update {
            retire(&views, &mut previous);
        }
        previous.extend(views.into_iter().map(|v| (i, v)));
        done[i] = true;
        order.push(i);
    }

    // Determine fused (TPC route producer, Compact MME consumer) pairs so the
    // MME Engine ARC CPU blocks on VIRTUAL_SOB_INDEX_TPC before reading any
    // device-published route word.
    let mut pair_for_compact: Vec<Option<usize>> = vec![None; n];
    let mut pair_for_tpc: Vec<Option<usize>> = vec![None; n];
    let mut covered_by: Vec<Option<usize>> = vec![None; n];
    let mut extra_deps: Vec<Vec<usize>> = vec![Vec::new(); n];

    for &m in &order {
        if !matches!(nodes[m].op, Operation::CompactMme(_)) || route_writers[m].is_empty() {
            continue;
        }
        let uncovered: Vec<usize> = route_writers[m]
            .iter()
            .copied()
            .filter(|&w| covered_by[w].is_none())
            .collect();
        if uncovered.is_empty() {
            for &w in &route_writers[m] {
                if let Some(m_prev) = covered_by[w] {
                    if !extra_deps[m].contains(&m_prev) {
                        extra_deps[m].push(m_prev);
                    }
                }
            }
            continue;
        }
        // Find an unpaired TPC ancestor `t` covering all uncovered route
        // writers with no intermediate node `x` on any path `t -> x -> m`.
        let mut candidate = None;
        for &t in &order {
            if !matches!(nodes[t].op, Operation::Tpc(_))
                || !parents[m][t]
                || pair_for_tpc[t].is_some()
            {
                continue;
            }
            if !uncovered.iter().all(|&w| w == t || parents[t][w]) {
                continue;
            }
            let has_between = (0..n).any(|x| parents[x][t] && parents[m][x]);
            if !has_between {
                candidate = Some(t);
                // Prefer the exact route writer itself when there is a single direct writer.
                if uncovered.len() == 1 && uncovered[0] == t {
                    break;
                }
            }
        }
        let t = candidate.ok_or(PacketError::Sync)?;
        pair_for_compact[m] = Some(t);
        pair_for_tpc[t] = Some(m);
        for a in 0..n {
            if (a == t || parents[t][a]) && covered_by[a].is_none() {
                covered_by[a] = Some(m);
            }
        }
    }

    // Schedule units in deterministic topological order (contracting each fused
    // (tpc, compact) pair into one atomic step).
    let mut unit_of = vec![0usize; n];
    let mut units: Vec<ScheduleStep> = Vec::new();
    for i in 0..n {
        if let Some(m) = pair_for_tpc[i] {
            let idx = units.len();
            units.push(ScheduleStep::FusedTpcCompact { tpc: i, compact: m });
            unit_of[i] = idx;
            unit_of[m] = idx;
        } else if pair_for_compact[i].is_none() {
            let idx = units.len();
            units.push(ScheduleStep::Single(i));
            unit_of[i] = idx;
        }
    }
    let u = units.len();
    let mut unit_deps: Vec<Vec<usize>> = vec![Vec::new(); u];
    for (idx, &step) in units.iter().enumerate() {
        let members: &[usize] = match step {
            ScheduleStep::Single(i) => &[i][..],
            ScheduleStep::FusedTpcCompact { tpc, compact } => &[tpc, compact][..],
        };
        for &member in members {
            for &dep in nodes[member].after.iter().chain(&extra_deps[member]) {
                let dep_u = unit_of[dep];
                if dep_u != idx && !unit_deps[idx].contains(&dep_u) {
                    unit_deps[idx].push(dep_u);
                }
            }
        }
    }
    let mut schedule = Vec::with_capacity(u);
    let mut u_done = vec![false; u];
    while schedule.len() < u {
        let next = (0..u)
            .find(|&idx| !u_done[idx] && unit_deps[idx].iter().all(|&d| u_done[d]))
            .ok_or(PacketError::Job)?;
        u_done[next] = true;
        schedule.push(units[next]);
    }

    // Verify TPC Cache::Resident strictly against the actual execution order.
    let mut resident: Option<&Launch> = None;
    for &step in &schedule {
        let tpc_id = match step {
            ScheduleStep::Single(i) if matches!(nodes[i].op, Operation::Tpc(_)) => Some(i),
            ScheduleStep::FusedTpcCompact { tpc, .. } => Some(tpc),
            _ => None,
        };
        if let Some(id) = tpc_id {
            if let Operation::Tpc(t) = &nodes[id].op {
                if t.cache == Cache::Resident
                    && resident.is_none_or(|last| {
                        last.code != t.code
                            || last.digest != t.digest
                            || last.entry != t.entry
                            || t.requires_fresh_list(last)
                    })
                {
                    return Err(PacketError::Job);
                }
                resident = Some(t);
            }
        }
    }

    // Count stock MME WDs and build the checked Compact Mode 3 run table plan
    // if any CompactMme node is present.
    let mut stock_mme_wds = 0u32;
    let compact = if has_compact {
        let table_span = compact_table.ok_or(PacketError::Sync)?;
        let mut wd_offset = 0u32;
        let mut compact_wds = 0u32;
        let mut passthrough_wds = 0u32;
        let mut mme_wd_dispatches = 0u32;
        let mut any_tpc_wait = false;
        let mut route_base: Option<u64> = None;
        let mut runs: Vec<G2cfMmeCompactRun> = Vec::new();

        for &step in &schedule {
            let (id, fused) = match step {
                ScheduleStep::Single(i) => (i, false),
                ScheduleStep::FusedTpcCompact { compact, .. } => (compact, true),
            };
            match &nodes[id].op {
                op @ (Operation::Gemm(_) | Operation::Fp32(_) | Operation::Reduction(_)) => {
                    let (wds, dispatches) = stock_counts(op);
                    wd_offset = wd_offset.checked_add(wds).ok_or(PacketError::Length)?;
                    passthrough_wds = passthrough_wds
                        .checked_add(wds)
                        .ok_or(PacketError::Length)?;
                    stock_mme_wds = stock_mme_wds.checked_add(wds).ok_or(PacketError::Length)?;
                    mme_wd_dispatches = mme_wd_dispatches
                        .checked_add(dispatches)
                        .ok_or(PacketError::Length)?;
                    // TPC-only steps consume no MME positions. Extend the
                    // previous bypass interval until a routed train intervenes.
                    if let Some(last) = runs.last_mut().filter(|r| r.flags == COMPACT_PASSTHROUGH) {
                        last.end = wd_offset;
                    } else {
                        runs.push(G2cfMmeCompactRun::passthrough(wd_offset));
                    }
                }
                Operation::CompactMme(t) => {
                    any_tpc_wait |= fused;
                    let start = wd_offset;
                    let expected_base = t
                        .routes()
                        .address()
                        .checked_sub(u64::from(start) * COMPACT_SLOT_BYTES as u64)
                        .ok_or(PacketError::RouteBase)?;
                    match route_base {
                        None => route_base = Some(expected_base),
                        Some(prev) if prev == expected_base => {}
                        Some(_) => return Err(PacketError::RouteBase),
                    }
                    for &run in t.runs() {
                        let shifted_end = start.checked_add(run.end).ok_or(PacketError::Length)?;
                        runs.push(G2cfMmeCompactRun {
                            end: shifted_end,
                            ..run
                        });
                    }
                    wd_offset = wd_offset
                        .checked_add(t.slots())
                        .ok_or(PacketError::Length)?;
                    compact_wds = compact_wds
                        .checked_add(t.slots())
                        .ok_or(PacketError::Length)?;
                    mme_wd_dispatches = mme_wd_dispatches
                        .checked_add(1)
                        .ok_or(PacketError::Length)?;
                }
                Operation::DenseF32(_) => return Err(PacketError::Sync),
                Operation::Tpc(_) | Operation::Edma(_) => {}
            }
            if runs.len() > COMPACT_MAX_RUNS as usize {
                return Err(PacketError::Length);
            }
        }
        validate_compact_runs_with_caps(&runs, wd_offset, compact::KNOWN_CAPS)
            .map_err(|_| PacketError::Job)?;
        let route_base = route_base.ok_or(PacketError::Address)?;
        let total_route_bytes = u64::from(wd_offset) * COMPACT_SLOT_BYTES as u64;
        let route_span = buffers
            .iter()
            .find_map(|b| {
                let off = route_base.checked_sub(b.address())?;
                b.subspan(off, total_route_bytes).ok()
            })
            .ok_or(PacketError::RouteBase)?;
        if !compact::share_hbm2_window(table_span, route_span) {
            return Err(PacketError::Address);
        }

        // Derive the exact zero checks from the same validated exclusive
        // ends the firmware consumes, including a trailing stock interval.
        let mut passthrough_zero_spans = Vec::new();
        let mut start = 0;
        for run in &runs {
            let first = start;
            start = run.end;
            if run.flags != COMPACT_PASSTHROUGH {
                continue;
            }
            let p_span = route_span
                .subspan(
                    u64::from(first) * COMPACT_SLOT_BYTES as u64,
                    u64::from(run.end - first) * COMPACT_SLOT_BYTES as u64,
                )
                .map_err(|_| PacketError::Address)?;
            if previous
                .iter()
                .any(|(_, acc)| acc.write && acc.span.overlaps(p_span))
            {
                return Err(PacketError::Address);
            }
            passthrough_zero_spans.push(p_span);
        }

        let mut table_bytes = Vec::with_capacity(runs.len() * COMPACT_RUN_BYTES);
        for run in &runs {
            table_bytes.extend_from_slice(&run.to_le_bytes());
        }
        let used_table = table_span
            .subspan(0, table_bytes.len() as u64)
            .map_err(|_| PacketError::Length)?;

        let resets_wd_seq = mme_wd_dispatches == 1;
        let mut flags = CTRL_FLAG_COMPACT_BUCKETS;
        if resets_wd_seq {
            flags |= CTRL_FLAG_RESET_ON_DISPATCH_ECB;
        }
        if any_tpc_wait {
            flags |= CTRL_FLAG_WAIT_VIRT_TPC_SOB;
        }
        let cfg = G2cfMmeCtrlV1 {
            mode: MODE_BUCKET_V2,
            flags,
            table_hbm_addr_lo: used_table.address() as u32,
            table_hbm_addr_hi: (used_table.address() >> 32) as u32,
            table_entries: runs.len() as u32,
            router_hbm_off: DagCompactPlan::router_hbm_off(route_span.address()),
            router_entries: wd_offset,
            ..Default::default()
        };
        validate_ctrl_config(&cfg).map_err(|_| PacketError::Job)?;
        Some(DagCompactPlan {
            cfg,
            table_span: used_table,
            table_bytes,
            total_mme_wds: wd_offset,
            compact_wds,
            passthrough_wds,
            resets_wd_seq,
            passthrough_zero_spans,
        })
    } else {
        for &step in &schedule {
            if let ScheduleStep::Single(i) = step {
                stock_mme_wds = stock_mme_wds
                    .checked_add(stock_counts(&nodes[i].op).0)
                    .ok_or(PacketError::Length)?;
            }
        }
        None
    };

    Ok(ValidatedGraph {
        schedule,
        needs_h6: graph_needs_h6,
        compact,
        stock_mme_wds,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u64 = 0x1001_6000_5000_0000;

    fn dense_access(off: u64, bytes: u64, write: bool, kind: Element) -> Access {
        let span = Arena::hbm(BASE, 65536)
            .unwrap()
            .backing()
            .subspan(off, bytes)
            .unwrap();
        Access {
            span,
            write,
            kind,
            dense: true,
            axes: vec![],
        }
    }

    #[test]
    fn check_read_rejects_partial_element_alignment_and_length() {
        let writer = vec![(0, dense_access(0, 64, true, Element::F32))];
        let ancestors = [true, false];
        // Aligned 4-byte subview passes.
        assert!(
            check_read(
                &dense_access(4, 16, false, Element::F32),
                &ancestors,
                &writer
            )
            .is_ok()
        );
        // Half-element offset (+2 bytes into F32) fails.
        assert!(
            check_read(
                &dense_access(2, 16, false, Element::F32),
                &ancestors,
                &writer
            )
            .is_err()
        );
        // Non-multiple length (6 bytes for F32) fails.
        assert!(
            check_read(
                &dense_access(4, 6, false, Element::F32),
                &ancestors,
                &writer
            )
            .is_err()
        );
        // Odd-byte BF16 offset fails.
        let bf_writer = vec![(0, dense_access(0, 64, true, Element::Bf16))];
        assert!(
            check_read(
                &dense_access(1, 16, false, Element::Bf16),
                &ancestors,
                &bf_writer
            )
            .is_err()
        );
    }
}
